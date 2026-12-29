"""FLOP ledger shared by every row of the generation tables.

``Ledger`` wraps torch's ``FlopCounterMode`` (dispatch mode only, plus the flex-attention handler of
``src.utils.model_cost``) and adds what that mode cannot see or bills in a way that hides a convention:

  * component tags: every FLOP lands in the tag active when it was spent (``dit_gen``, ``vae_decode_output``,
    ...), so a table cell can be rebuilt from named parts;
  * kernels invisible to the dispatcher, billed from their real call shapes: ``flash_attn_func`` (the memory's
    read-pose cross-attention) and the fla GSA recurrence (``chunk_gsa`` / ``fused_recurrent_gsa``);
  * masked SDPA: the dispatcher bills a bool-masked call as dense over every key; the ledger also records the
    mask-effective cost (dense times the allowed fraction), so both conventions come out of one trace.

Self-test (needs a GPU):  python -m src.flops.counter
"""

from __future__ import annotations

import contextlib
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from src.utils.model_cost import _FlopCounterFlex

FLA_CHUNK = 64  # fla's default chunk width for chunk_gsa


def attn_flops(b: int, h: int, sq: int, sk: int, d: int, dv: int | None = None) -> int:
    """Return attention FLOPs, ``q @ k^T`` plus ``p @ v``: ``2*b*h*sq*sk*(d + dv)`` (torch's sdpa formula)."""
    return 2 * b * h * sq * sk * (d + (d if dv is None else dv))


def gsa_call_flops(q, s, v, chunked: bool) -> int:
    """Return the FLOPs of one GSA recurrence call: two stages (K x M, then M x V) per token of ``q``."""
    b, t, h, k = q.shape
    m, dv = s.shape[-1], v.shape[-1]
    if chunked:
        c = FLA_CHUNK
        per = (2 * c * (k + m) + 4 * k * m) + (2 * c * (m + dv) + 4 * m * dv)
    else:
        per = 5 * k * m + 5 * m * dv
    return int(b * t * h * per)


class Ledger:
    """Count FLOPs with component tags, extra kernels and masked-SDPA accounting.

    Use as a context manager around the traced call; ``tag(name)`` nests (the innermost tag wins).
    ``patch(obj, name, fn)`` replaces a function attribute by ``fn(original)`` until the ledger exits.
    """

    def __init__(self):
        self.fc = FlopCounterMode(display=False)
        self.mode = _FlopCounterFlex(self.fc)
        self.stack = ["other"]
        self.comp = defaultdict(int)  # tag -> FLOPs (aten + extra)
        self.extra = defaultdict(int)  # kind -> FLOPs the dispatcher cannot see
        self.mask_excess = defaultdict(int)  # tag -> dense-billed minus mask-effective SDPA FLOPs
        self.calls = defaultdict(int)  # tag -> number of tag entries
        self._last = 0
        self._undo: list = []

    def _flush(self) -> None:
        """Attribute the dispatcher FLOPs spent since the last flush to the active tag."""
        now = int(self.fc.get_total_flops())
        self.comp[self.stack[-1]] += now - self._last
        self._last = now

    @contextlib.contextmanager
    def tag(self, name: str):
        """Bill everything spent inside the block to ``name``."""
        self._flush()
        self.stack.append(name)
        self.calls[name] += 1
        try:
            yield
        finally:
            self._flush()
            self.stack.pop()

    def bill(self, kind: str, flops: int) -> None:
        """Add FLOPs of a kernel the dispatcher cannot see to the active tag."""
        self._flush()
        self.comp[self.stack[-1]] += int(flops)
        self.extra[kind] += int(flops)

    def patch(self, obj, name: str, fn) -> None:
        """Replace ``obj.name`` by ``fn(obj.name)`` until the ledger exits."""
        orig = getattr(obj, name)
        setattr(obj, name, fn(orig))
        self._undo.append((obj, name, orig))

    def tagged(self, obj, name: str, tag: str) -> None:
        """Run ``obj.name`` under ``tag``."""

        def wrap(orig):
            def f(*a, **k):
                with self.tag(tag):
                    return orig(*a, **k)

            return f

        self.patch(obj, name, wrap)

    def _install_kernels(self) -> None:
        """Route SDPA, flash attention and the GSA kernels through the ledger."""
        ledger = self

        def sdpa(orig):
            def f(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
                dense = attn_flops(
                    q.shape[0], q.shape[-3], q.shape[-2], k.shape[-2], q.shape[-1], v.shape[-1]
                )
                frac = 1.0
                if attn_mask is not None:
                    m = attn_mask
                    allowed = m if m.dtype == torch.bool else torch.isfinite(m) & (m > -1e30)
                    frac = float(allowed.float().mean())
                elif is_causal:
                    frac = 0.5
                ledger.mask_excess[ledger.stack[-1]] += int(dense * (1.0 - frac))
                return orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)

            return f

        self.patch(F, "scaled_dot_product_attention", sdpa)

        # flash_attn_func: (B, S, H, d) layout; never reaches the dispatcher.
        try:
            import src.model.memory.slot.slot_layer as rl

            if getattr(rl, "flash_attn_func", None) is not None:

                def fa(orig):
                    def f(q, k, v, *a, causal=False, **kw):
                        fl = attn_flops(
                            q.shape[0], q.shape[2], q.shape[1], k.shape[1], q.shape[-1], v.shape[-1]
                        )
                        ledger.bill("flash_attn_func", fl // 2 if causal else fl)
                        return orig(q, k, v, *a, causal=causal, **kw)

                    return f

                self.patch(rl, "flash_attn_func", fa)

            import src.model.memory.slot.coarse as rc

            for mod in (rl, rc):
                for nm, chunked in (("chunk_gsa", True), ("fused_recurrent_gsa", False)):
                    if hasattr(mod, nm):

                        def g(orig, _chunked=chunked, _nm=nm):
                            def f(*a, **kw):
                                q = kw.get("q", a[0] if a else None)
                                s = kw.get("s", a[3] if len(a) > 3 else None)
                                v = kw.get("v", a[2] if len(a) > 2 else None)
                                ledger.bill(_nm, gsa_call_flops(q, s, v, _chunked))
                                return orig(*a, **kw)

                            return f

                        self.patch(mod, nm, g)
        except ImportError:
            pass

    def __enter__(self):
        self._install_kernels()
        self.fc.flop_counts.clear()
        self.mode.__enter__()
        return self

    def __exit__(self, *exc):
        self._flush()
        self.mode.__exit__(*exc)
        for obj, name, orig in reversed(self._undo):
            setattr(obj, name, orig)
        self._undo.clear()
        return False

    def per_op(self) -> dict:
        """Return the dispatcher FLOPs per operator."""
        return {str(op): int(v) for op, v in self.fc.get_flop_counts().get("Global", {}).items()}

    def report(self) -> dict:
        """Return totals (dense and mask-effective), per-tag components and per-operator counts."""
        total = sum(self.comp.values())
        return {
            "total": int(total),
            "total_mask_effective": int(total - sum(self.mask_excess.values())),
            "components": {k: int(v) for k, v in sorted(self.comp.items()) if v},
            "mask_excess": {k: int(v) for k, v in sorted(self.mask_excess.items()) if v},
            "extra_kernels": dict(self.extra),
            "tag_calls": dict(self.calls),
            "per_op": self.per_op(),
        }


def _selftest() -> None:
    """Check the ledger against closed-form counts of a linear layer, SDPA, GSA and flash attention."""
    dev = "cuda"
    torch.manual_seed(0)
    ok = True

    def check(name, got, want, tol=0.01):
        nonlocal ok
        r = got / max(want, 1)
        flag = "OK" if abs(r - 1) <= tol else "FAIL"
        ok &= flag == "OK"
        print(f"[selftest] {name}\tgot {got:.4e}\twant {want:.4e}\tratio {r:.4f}\t{flag}")

    lin = torch.nn.Linear(1024, 6400, bias=False, device=dev, dtype=torch.bfloat16)
    x = torch.randn(1, 192, 1024, device=dev, dtype=torch.bfloat16)
    with Ledger() as L, L.tag("lin"), torch.no_grad():
        lin(x)
    check("linear 192x1024x6400", L.report()["components"]["lin"], 2 * 192 * 1024 * 6400)

    q = torch.randn(1, 8, 192, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 1856, 128, device=dev, dtype=torch.bfloat16)
    mask = torch.zeros(192, 1856, dtype=torch.bool, device=dev)
    mask[:, :640] = True
    with Ledger() as L, L.tag("attn"), torch.no_grad():
        F.scaled_dot_product_attention(q, k, k)
        F.scaled_dot_product_attention(q, k, k, attn_mask=mask[None, None])
    rep = L.report()
    dense = attn_flops(1, 8, 192, 1856, 128)
    check("sdpa unmasked + masked (dense billed)", rep["components"]["attn"], 2 * dense)
    check("sdpa mask-effective", rep["total_mask_effective"], dense + attn_flops(1, 8, 192, 640, 128))

    try:
        import src.model.memory.slot.slot_layer as rl

        B, T, H, K, M = 1, 256, 6, 64, 16
        qq = torch.randn(B, T, H, K, device=dev, dtype=torch.bfloat16)
        ss = torch.rand(B, T, H, M, device=dev, dtype=torch.bfloat16)
        gg = -torch.rand(B, T, H, M, device=dev, dtype=torch.bfloat16)
        with Ledger() as L, L.tag("gsa"), torch.no_grad():
            rl.fused_recurrent_gsa(q=qq, k=qq, v=qq, s=ss, g=gg, scale=1.0)
        check(
            "fused_recurrent_gsa billed",
            L.report()["extra_kernels"].get("fused_recurrent_gsa", 0),
            B * T * H * (5 * K * M + 5 * M * K),
        )
        if rl.flash_attn_func is not None:
            a = torch.randn(4, 16, 4, 64, device=dev, dtype=torch.bfloat16)
            with Ledger() as L, L.tag("fa"), torch.no_grad():
                rl.flash_attn_func(a, a, a)
            check(
                "flash_attn_func billed",
                L.report()["extra_kernels"].get("flash_attn_func", 0),
                attn_flops(4, 4, 16, 16, 64),
            )
    except ImportError as e:
        print(f"[selftest] fla / flash_attn not importable: {e}")
        ok = False

    print("[selftest] PASS" if ok else "[selftest] FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    _selftest()
