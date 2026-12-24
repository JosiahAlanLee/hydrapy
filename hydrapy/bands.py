"""Run per-pixel NumPy work in cache-sized bands of rows, several at once.

A whole-frame NumPy expression streams dozens of frame-sized temporaries through
main memory on one core. The same expression over a few thousand pixels at a time
stays in the cache, and NumPy releases the GIL, so bands also run side by side.
Each pixel sees the same operations in the same order, so the picture is the same.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import threading

import numpy as np

BAND = 32768            # pixels per band: smaller ones lose to thread hand-offs, larger ones to the cache
_local = threading.local()
_pool = None
_pool_lock = threading.Lock()


def _workers() -> int:
    """Half the cores this process may use, at most 8: more gains nothing here, and audio needs some.
    ``HYDRAPY_THREADS`` overrides (1 = no threads)."""
    try:
        asked = int(os.environ["HYDRAPY_THREADS"])
        if asked > 0:
            return asked
    except (KeyError, ValueError):
        pass
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:          # macOS, Windows
        cores = os.cpu_count() or 1
    return max(1, min(8, cores // 2))


def _executor():
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(_workers(), thread_name_prefix="hydrapy-bands", initializer=_enter)
        return _pool


def _enter():
    _local.inside = True            # work that is already in a band is never split again


def _forget_pool():
    global _pool, _pool_lock        # a forked child has the pool object but none of its threads
    _pool, _pool_lock = None, threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_pool)


def by_bands(fn, *arrays) -> np.ndarray:
    """``fn(*arrays)`` for a ``fn`` that treats every pixel alone.

    ``arrays`` share their first two axes, (H, W, ...); so does the result.
    """
    first = arrays[0]
    if first.ndim < 3 or getattr(_local, "inside", False):
        return fn(*arrays)
    height, width = first.shape[:2]
    rows = max(1, BAND // max(1, width))
    if height <= rows:
        return fn(*arrays)
    spans = [slice(y, y + rows) for y in range(0, height, rows)]
    run = lambda span: fn(*(a[span] for a in arrays))
    if _workers() == 1:
        return np.concatenate([run(s) for s in spans])
    return np.concatenate(list(_executor().map(run, spans)))
