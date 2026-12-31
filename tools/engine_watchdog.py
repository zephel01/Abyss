"""tools/engine_watchdog.py - ends an engine that has gone silent, so a check over the --serve wire cannot hang.

The check tools read the engine's lines in a blocking loop.  A Watchdog kills the engine when no line has come for
`seconds` (any line counts: a long prompt's PP lines, tokens, notes); the loop then sees the end of the output, which
the tools already report as a failed answer.  Leaving the `with` block always ends and reaps the child."""
from __future__ import annotations

import math
import subprocess
import threading
import time

DEFAULT_SECONDS = 1800.0


def seconds_arg(text: str) -> float:
    """argparse type: a finite number of seconds above 0."""
    v = float(text)
    if not math.isfinite(v) or v <= 0:
        raise ValueError("a positive number of seconds")
    return v


class Watchdog:
    def __init__(self, proc, seconds: float = DEFAULT_SECONDS):
        self.proc, self.seconds, self.expired = proc, seconds, False
        self._last = time.monotonic()
        self._end = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def lines(self):
        """The engine's lines, each one a sign of life."""
        for line in self.proc.stdout:
            self._last = time.monotonic()
            yield line

    def feed(self):
        self._last = time.monotonic()

    def _run(self):
        while not self._end.wait(max(0.01, min(1.0, self._last + self.seconds - time.monotonic()))):
            if time.monotonic() - self._last >= self.seconds:
                self.expired = True
                self.proc.kill()
                return

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._end.set()
        self._thread.join()
        if exc[0] is not None or self.expired:
            self.proc.kill()
        try:
            self.proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=30)
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                f.close()
            except (AttributeError, OSError):   # (a pipe with unsent text to an ended engine)
                pass
        return False
