"""The ``key=value`` command line of the shard-merge tasks."""


def parse_kv_args(argv: list[str], usage: str, required: tuple[str, ...] = ("run_dir",)) -> dict[str, str]:
    """Parse ``key=value`` arguments; assert the required keys are present, quoting ``usage`` if not."""
    kv = dict(a.split("=", 1) for a in argv)
    for key in required:
        assert key in kv, usage

    return kv
