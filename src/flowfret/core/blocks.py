"""Work through long columns in blocks, on several threads."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import cache

BLOCK = 1 << 19


@cache
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(min(8, os.cpu_count() or 1), "blocks")


def map_blocks(fn: Callable[[slice], object], n: int) -> Iterator:
    """``fn(slice)`` for consecutive blocks of ``n`` rows, results in order.

    ``fn`` must not call map_blocks itself.
    """
    parts = [slice(a, min(a + BLOCK, n)) for a in range(0, n, BLOCK)]
    return map(fn, parts) if len(parts) < 3 else _pool().map(fn, parts)
