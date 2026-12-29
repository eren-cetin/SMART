"""DFoT helpers, copied verbatim so the vendored metrics never import DFoT's top-level ``utils``.

That package name is generic enough to shadow (or be shadowed by) anything else on ``sys.path``, so
the symbols the metrics tree needs are reproduced here instead. Sources, all from
``src/external/dfot`` @ 530f8bf:

  * ``freeze_model``                                    -- ``utils/torch_utils.py``
  * ``cyan`` / ``suppress_print`` / ``suppress_warnings``
    / ``once_per_key`` / ``print_once``                 -- ``utils/print_utils.py``
  * ``rank_zero_print`` / ``rank_zero_print_once``      -- ``utils/distributed_utils.py``
  * ``download_from_hf``                                -- ``utils/huggingface_utils.py``

The bodies are upstream's. The one intentional difference is documented on ``download_from_hf``.
"""

import os
import sys
import warnings
from contextlib import contextmanager
from functools import wraps

import torch.nn as nn
from colorama import Fore
from huggingface_hub import hf_hub_download
from lightning.pytorch.utilities.rank_zero import rank_zero_only


def freeze_model(model: nn.Module) -> None:
    """Freeze the torch model"""
    model.eval()
    for param in model.parameters():
        param.requires_grad = False


def cyan(x: str) -> str:
    return f"{Fore.CYAN}{x}{Fore.RESET}"


@contextmanager
def suppress_print():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


class suppress_warnings:
    """
    A context manager to suppress warnings. This can be used as a decorator as well.
    Example:
    ```
    @suppress_warnings()
    def my_function():
        pass

    with suppress_warnings():
        another_function()
    ```
    """

    def __init__(self, category=Warning):
        self.category = category

    def __call__(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)

        return wrapper

    def __enter__(self):
        self.warnings_manager = warnings.catch_warnings()
        self.warnings_manager.__enter__()
        warnings.simplefilter("ignore", self.category)

    def __exit__(self, exc_type, exc_value, traceback):
        self.warnings_manager.__exit__(exc_type, exc_value, traceback)


def once_per_key():
    keys = set()

    def decorator(fn):
        def wrapper(*args, **kwargs):
            key = kwargs.get("key", args[0])
            if key not in keys:
                keys.add(key)
                fn(*args, **kwargs)

        return wrapper

    return decorator


@once_per_key()
def print_once(*args, **kwargs):
    print(*args, **kwargs)


rank_zero_print = rank_zero_only(print)
rank_zero_print_once = rank_zero_only(print_once)


def download_from_hf(
    filename: str,
) -> str:
    """
    Download a file from DFoT Hugging Face model hub.
    https://huggingface.co/kiwhansong/DFoT
    """
    # LOCAL EDIT: upstream pins cache_dir="./huggingface"; dropped so the default Hugging Face cache is
    # used. Same repo_id + filename + revision, so the bytes are identical -- only the cache path differs.
    return hf_hub_download(
        repo_id="kiwhansong/DFoT",
        filename=filename,
    )
