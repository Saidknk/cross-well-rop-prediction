"""Console-only step timing (performance work on Predict well). One line per step on stderr:
"[rop-timing] <step>: <ms> ms". Nothing is shown in the app, written to a file or stored. Set the environment
variable ROP_APP_TIMING=0 to switch it off."""
from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

ENABLED = os.environ.get("ROP_APP_TIMING", "1") != "0"


def _out(name, ms):
    if ENABLED:  # wall clock (epoch ms) first, so a line can be matched to a click in a browser log
        print(f"[rop-timing] {time.time() * 1000:.0f} {name}: {ms:.1f} ms", file=sys.stderr, flush=True)


@contextmanager
def step(name: str) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _out(name, (time.perf_counter() - t0) * 1000)


def mark(name: str, ms: float) -> None:
    _out(name, ms)
