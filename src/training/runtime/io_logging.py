"""Mirror ``print(...)`` output into the Hydra run directory's log file."""

from __future__ import annotations

import sys
from pathlib import Path


class _Tee:
    """File-like stream that fans writes out to every underlying stream, flushing each write."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()

    def isatty(self) -> bool:
        return False


def tee_stdio_to_log_file(out_dir: Path, job_name: str) -> None:
    """Mirror ``sys.stdout`` and ``sys.stderr`` into ``out_dir/<job_name>.log``.

    The trainers print rather than log, so Hydra's own ``<job_name>.log`` would otherwise stay empty.
    Line-buffered on the file side, so ``tail -F`` follows it live.
    """
    log_path = out_dir / f"{job_name}.log"
    log_file = open(log_path, "a", buffering=1)
    sys.stdout = _Tee(sys.__stdout__, log_file)
    sys.stderr = _Tee(sys.__stderr__, log_file)
