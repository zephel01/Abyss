#!/usr/bin/env python3
"""spec_exact_check.py <config.json> [--mtp DIR] [--dflash GGUF] [--reps N] [--max-new N] [--prompts a,b] [--no-det]
    [--startup-timeout SECONDS] [--gen-timeout SECONDS] [--quit-timeout SECONDS] [--log-dir DIR]
    Timeouts must be finite, positive, and <= 86400 seconds; each primitive wait is bounded.

Greedy decoding with drafts must give the token path's tokens: a draft only decides how many tokens a verify window
checks at once, never which token comes next.  One engine (--serve) a mode - "none" (no drafter: n-gram windows only,
if any), "mtp" (STRATA_Q4X_MTP=<dir>, the model's draft layer), "dflash" (STRATA_Q4X_DFLASH=<gguf>, DFlash 2) - each
prompt N greedy answers with the mode's drafts, then one GEN spec=0 (token by token, no windows).  Every answer must
equal its engine's spec=0 answer, and the spec=0 answers must be the same in every engine.  STRATA_DETERMINISTIC=1 by
default (the CPU / iGPU lanes and tier moves follow wall-clock timing and the CPU lane's experts round apart from the
GPU's, so without it two runs can part at a near-tie; --no-det checks the normal mode anyway).  Exit 0: all equal.

Qwen3.8-Flash-Next (2026-11-10): the verify window's dense GEMVs were gf::mvn - one warp a row where the token path's
mv() splits a small Q8_0 matrix four warps a row - so the windows parted from spec=0 at tokens 7 / 29; mvn_mv since.
The --serve GEN response framing requires the documented per-request
RESUME <n> acknowledgement after the complete GEN line and before T/DONE/PP/
REUSED output.  Only INFO/NOTE records may precede RESUME; response records
observed before it are fatal.  GEN lines up to a known actual PIPE_BUF are
published in one atomic write, including the newline, so no parent-side
partial-line or newline-absent state is visible.  Larger lines and lines whose
PIPE_BUF is unavailable use split payload/newline writes;
early-output rejection there is best-effort parent-observed ordering, assumes a
cooperative engine, and is not a security boundary.  Engines without RESUME are
unsupported; test fake engines mirror this acknowledgement.
"""
import argparse
import ctypes
import json
import math
import re
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import strata_tokenizer as ST  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

SWE = '''Here is a Python module with a bug:

```python
import re
from dataclasses import dataclass

@dataclass
class Version:
    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, s: str) -> "Version":
        m = re.match(r"(\\d+)\\.(\\d+)\\.(\\d+)", s)
        if not m:
            raise ValueError(f"bad version: {s}")
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(2)))

    def __lt__(self, other: "Version") -> bool:
        return (self.major, self.minor, self.patch) < (other.major, other.minor, other.patch)
```

Issue: `max([Version.parse("1.2.3"), Version.parse("1.2.10")])` gives 1.2.2. Find the bug, explain it in one sentence,
then output the corrected class.'''

PROMPTS = {
    "code": "Write a Python class implementing an LRU cache with get and put in O(1), with type hints, docstrings and a "
            "few unit tests using unittest.",
    "list": "List the 47 prefectures of Japan in order from north to south as a numbered markdown list, each line in "
            "the form `N. Name (Capital city)`.",
    "ja": "日本の四季の移り変わりと、それぞれの季節の行事や食べ物について、やさしい日本語で 600 字ほどの文章を書いてください。",
    "swe": SWE,
}


def first_diff(x, y):
    j = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), None)
    return min(len(x), len(y)) if j is None and len(x) != len(y) else j


def _done_info(done):
    """Return the numeric DONE fields, or a diagnostic for an unsuccessful/malformed terminal line."""
    if isinstance(done, (list, tuple)):
        done = " ".join(str(part) for part in done)
    if not isinstance(done, str) or not done.strip():
        return None, "EOF before DONE/ERR"
    fields = done.strip().split()
    if fields[0] == "ERR":
        return None, "ERR" + (": " + " ".join(fields[1:]) if len(fields) > 1 else "")
    if fields[0] != "DONE":
        return None, "malformed completion terminal"
    if len(fields) < 6:
        return None, "malformed DONE: expected generated, prompt, timing and finish fields"
    if any(not re.fullmatch(r"[0-9]+", value) for value in fields[1:3] + fields[6:]):
        return None, "malformed DONE integer field"
    if fields[5] not in ("stop", "length", "cancel"):
        return None, "malformed DONE finish field"
    if (not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", fields[3])
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", fields[4])):
        return None, "malformed DONE timing field"
    try:
        generated, prompt = int(fields[1]), int(fields[2])
        prompt_ms, decode_ms = float(fields[3]), float(fields[4])
        optional = [int(value) for value in fields[6:]]
    except (ValueError, OverflowError):
        return None, "malformed DONE numeric field"
    if (not math.isfinite(prompt_ms) or not math.isfinite(decode_ms)
            or prompt_ms < 0 or decode_ms < 0 or any(value < 0 for value in optional)):
        return None, "malformed DONE numeric field"
    return {"generated": generated, "prompt": prompt, "prompt_ms": prompt_ms,
            "decode_ms": decode_ms, "finish": fields[5]}, None


def completion_error(completion, prompt_len=None, token_limit=None, n_vocab=None):
    """Validate one completion, including request context when it is known."""
    if not isinstance(completion, dict):
        return "missing or malformed completion"
    if prompt_len is None:
        prompt_len = completion.get("prompt_len")
    if token_limit is None:
        token_limit = completion.get("token_limit")
    if n_vocab is None:
        n_vocab = completion.get("n_vocab")
    tokens = completion.get("tokens")
    if not isinstance(tokens, (list, tuple)) or any(
            isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in tokens):
        return "malformed token stream"
    if n_vocab is not None and (isinstance(n_vocab, bool) or not isinstance(n_vocab, int) or n_vocab <= 0):
        return "malformed tokenizer vocabulary size"
    if prompt_len is not None and (isinstance(prompt_len, bool)
                                   or not isinstance(prompt_len, int) or prompt_len <= 0):
        return "malformed prompt_len context; expected a positive integer"
    if token_limit is not None and (isinstance(token_limit, bool)
                                    or not isinstance(token_limit, int) or token_limit <= 0):
        return "malformed token_limit context; expected a positive integer"
    if completion.get("parse_error"):
        return str(completion["parse_error"])
    info, error = _done_info(completion.get("done"))
    if error:
        return error
    if info["finish"] == "cancel":
        return "cancelled completion is not parity"
    if info["generated"] != len(tokens):
        return (f"DONE generated count {info['generated']} does not match "
                f"{len(tokens)} streamed tokens")
    if token_limit is not None and len(tokens) > token_limit:
        return f"streamed token count {len(tokens)} exceeds token_limit {token_limit}"
    if prompt_len is not None and info["prompt"] != prompt_len:
        return (f"DONE prompt count {info['prompt']} does not match current request "
                f"prompt length {prompt_len}")
    if info["finish"] == "length" and token_limit is not None and info["generated"] != token_limit:
        return (f"DONE finish 'length' generated count {info['generated']} does not match "
                f"token limit {token_limit}")
    if n_vocab is not None:
        outside = next((token for token in tokens if token >= n_vocab), None)
        if outside is not None:
            return f"token id {outside} outside tokenizer vocabulary 0..{n_vocab - 1}"
    if completion.get("err"):
        return "completion marked as failed"
    return None


def _completion_diagnostic(completion):
    """Return validation detail without hiding an ERR behind an earlier parse error."""
    error = completion_error(completion)
    if not error:
        return None
    done = completion.get("done") if isinstance(completion, dict) else None
    if isinstance(done, (list, tuple)):
        done = " ".join(str(part) for part in done)
    fields = done.strip().split() if isinstance(done, str) else []
    if fields and fields[0] == "ERR":
        _, err_error = _done_info(done)
        if err_error and err_error not in error:
            error = f"{error}; {err_error}"
    return error


def _completion_diagnostics_text(diagnostics):
    """Format a bounded cross-request diagnostic summary for process-exit errors."""
    if not diagnostics:
        return ""
    text = "; ".join(f"generation {generation}: {error}"
                     for generation, error in diagnostics[:3])
    remaining = len(diagnostics) - 3
    if remaining > 0:
        text += f"; and {remaining} more invalid completion(s)"
    return text


def compare_completions(candidate, reference):
    """Return (first token difference, diagnostic); a diagnostic always forbids a parity claim."""
    errors = []
    if candidate is None or reference is None:
        missing = "candidate and reference" if candidate is None and reference is None else \
            ("candidate" if candidate is None else "reference")
        errors.append(f"one-sided comparison: missing {missing}")
    for side, completion in (("candidate", candidate), ("reference", reference)):
        if completion is not None:
            error = _completion_diagnostic(completion)
            if error:
                errors.append(f"{side}: {error}")
    if errors:
        return None, "; ".join(errors)
    return first_diff(candidate["tokens"], reference["tokens"]), None


STARTUP_TIMEOUT = 600.0
GEN_TIMEOUT = 600.0
QUIT_TIMEOUT = 30.0
MAX_TIMEOUT_SECONDS = 86400.0  # practical upper bound for every public timeout
MAX_WAIT_SECONDS = 60.0       # cap each primitive wait; absolute deadlines still apply
MAX_PROTOCOL_LINE = 1 << 20     # 1 MB: no legitimate READY/T/DONE/ERR line approaches this
MAX_STREAM_TOKENS = 4096        # hard bound even when a caller requests a larger max_new
MAX_PROTOCOL_QUEUE_ITEMS = MAX_STREAM_TOKENS + 16
MAX_PROTOCOL_QUEUE_BYTES = 4 << 20
MAX_STDERR_LINE = 1 << 16       # 64 KB: stderr is diagnostic; cap per-line read memory

# Documented informational wire records (src/program/generate.cpp, serve/server.py):
# INFO/NOTE remain free-form; structured records are discarded in startup/idle/
# active only after their generate.cpp grammar and numeric values validate.
# Only INFO/NOTE are documented before RESUME; PP/REUSED/STAT/QUEUED are
# response/session records and are fatal while awaiting that acknowledgement.
# Records observed during split GEN writing are pre-GEN output; small atomic
# writes expose no parent-side partial line.  Split-path detection is
# best-effort.  Blank lines are rejected as malformed everywhere (unsolicited
# outside a request, a parse error inside one).
INFORMATIONAL_PREFIXES = ("INFO", "NOTE", "PP", "STAT", "REUSED", "QUEUED")
PRE_ACK_INFORMATIONAL_PREFIXES = ("INFO", "NOTE")

_STRUCTURED_INFORMATIONAL_PREFIXES = ("PP", "STAT", "REUSED", "QUEUED")
_INFO_INT64_MAX = 2**63 - 1
_INFO_UINT64_MAX = 2**64 - 1
_INFO_INT_RE = re.compile(r"[0-9]+")
_INFO_FLOAT_RE = re.compile(
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
# The fixed STAT record emitted by src/program/generate.cpp:3566-3572.
_STAT_GRAMMAR = (
    ("tok_s", "float"), ("ms_tok", "float"), ("vram_hit", "float"),
    ("ram_fetch", "float"), ("disk", "float"), ("promo", "float"),
    ("vram_used", "int"), ("vram_slots", "int"),
    ("ram_used", "int"), ("ram_slots", "int"),
    ("ram_gb", "float"), ("vram_gb", "float"),
    ("disk_ms", "float"), ("disk_waits", "float"), ("miss_ms", "float"),
    ("lane", "float"), ("lane_ms", "float"), ("tail_skip", "float"),
    ("mirror_mb0", "float"), ("mirror_mb1", "float"),
    ("w_ms_tok", "float"), ("w_disk_ms", "float"), ("w_lane_ms", "float"),
    ("spec_acc", "uint"), ("spec_offered", "uint"), ("spec_rounds", "uint"),
)


def _info_integer(value, maximum):
    """Return whether value is an ASCII decimal integer within the wire type."""
    if not _INFO_INT_RE.fullmatch(value):
        return False
    digits = value.lstrip("0") or "0"
    if len(digits) > 20:
        return False
    return int(digits) <= maximum


def _info_float(value):
    """Return whether value is a nonnegative, finite decimal float."""
    if not _INFO_FLOAT_RE.fullmatch(value):
        return False
    try:
        return math.isfinite(float(value))
    except (ValueError, OverflowError):
        return False


def _informational_error(item):
    """Return a grammar diagnostic for a structured informational record."""
    if not isinstance(item, str):
        return None
    fields = item.split()
    if not fields:
        return None
    kind = fields[0]
    if kind not in _STRUCTURED_INFORMATIONAL_PREFIXES:
        return None                       # INFO/NOTE stay free-form; unknown records are handled elsewhere
    if kind in ("REUSED", "QUEUED"):
        maximum = _INFO_INT64_MAX if kind == "REUSED" else _INFO_UINT64_MAX
        if len(fields) != 2 or not _info_integer(fields[1], maximum):
            return f"malformed {kind} record; expected {kind} <nonnegative integer>"
        return None
    if kind == "PP":
        if len(fields) not in (5, 7):
            return ("malformed PP record; expected PP <position> <prompt_tokens> <ms> <tok/s> "
                    "[<reused> <disk_ms>]")
        maximum = _INFO_INT64_MAX if len(fields) == 5 else _INFO_UINT64_MAX
        integer_indexes = (1, 2) + ((5,) if len(fields) == 7 else ())
        float_indexes = (3, 4) + ((6,) if len(fields) == 7 else ())
        for index in integer_indexes:
            if not _info_integer(fields[index], maximum):
                return f"malformed PP integer field {fields[index]!r}"
        for index in float_indexes:
            if not _info_float(fields[index]):
                return f"malformed PP float field {fields[index]!r}; expected nonnegative and finite"
        return None
    if len(fields) != len(_STAT_GRAMMAR) + 1:
        return f"malformed STAT record; expected {len(_STAT_GRAMMAR)} key=value fields"
    for field, (name, value_kind) in zip(fields[1:], _STAT_GRAMMAR):
        key, separator, value = field.partition("=")
        if not separator or key != name:
            return f"malformed STAT record; expected the {name}=<value> field"
        if value_kind == "float":
            valid = _info_float(value)
        else:
            maximum = _INFO_INT64_MAX if value_kind == "int" else _INFO_UINT64_MAX
            valid = _info_integer(value, maximum)
        if not valid:
            return f"malformed STAT {name} value {value!r}"
    return None


class EngineTimeout(Exception):
    pass


class EngineFailure(Exception):
    pass


class EngineProtocolError(EngineFailure):
    """A protocol line that cannot be accepted: unterminated at EOF or over the length cap."""

    def __init__(self, message, fatal=False):
        super().__init__(message)
        self.fatal = fatal          # no further request is safe on this wire


def _bounded_lines(stream, cap):
    """Yield (line, error) from a stream, bounding per-line memory to about cap chars.

    error is None for a complete newline-terminated line within the cap, 'unterminated' for a
    final line EOF cut off, and 'too long' for a line over the cap (drained before yielding).
    Real pipes use bounded readline; plain iterators are checked post-hoc and over-long
    content is not retained."""
    readline = getattr(stream, "readline", None)
    if readline is None:
        for line in stream:
            if len(line) > cap:
                yield None, "too long"
            elif line and not line.endswith("\n"):
                yield line, "unterminated"
                return                     # an unterminated line is EOF's final chunk
            else:
                yield line, None
        return
    while True:
        line = readline(cap + 1)
        if not line:
            return                         # clean EOF
        if len(line) > cap:
            while line and not line.endswith("\n"):   # drain the rest of the over-long line
                line = readline(cap + 1)
            yield None, "too long"
            continue
        if line.endswith("\n"):
            yield line, None
            continue
        yield line, "unterminated"         # EOF cut the final line off
        return


def _validate_timeout(name, value):
    """Return a usable timeout, rejecting values that can overflow wait primitives."""
    valid = False
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        try:
            valid = math.isfinite(value) and value > 0 and value <= MAX_TIMEOUT_SECONDS
        except (OverflowError, TypeError, ValueError):
            valid = False
    if not valid:
        raise EngineFailure(
            f"invalid {name} timeout; timeouts must be finite, positive, and <= "
            f"{MAX_TIMEOUT_SECONDS:g} seconds")
    return float(value)


def _validate_timeouts(startup_timeout, gen_timeout, quit_timeout):
    for name, value in (("startup_timeout", startup_timeout), ("gen_timeout", gen_timeout),
                        ("quit_timeout", quit_timeout)):
        _validate_timeout(name, value)


def _remaining(deadline, what):
    """Return a finite positive remaining budget, or a controlled timeout error."""
    try:
        remaining = deadline - time.monotonic()
        if not math.isfinite(remaining):
            raise OverflowError
    except (OverflowError, TypeError, ValueError):
        raise EngineTimeout(f"{what} timed out") from None
    if remaining <= 0:
        raise EngineTimeout(f"{what} timed out")
    return remaining


def _wait_with_deadline(proc, deadline, what):
    """Wait in bounded slices without extending the caller's absolute deadline."""
    while True:
        remaining = _remaining(deadline, what)
        wait_timeout = min(remaining, MAX_WAIT_SECONDS)
        try:
            return proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            if wait_timeout >= remaining:
                raise EngineTimeout(f"{what} timed out") from None
            continue
        except OverflowError:
            raise EngineTimeout(f"{what} timed out") from None


class _ProtocolQueue(queue.Queue):
    """Bounded continuous-reader queue with explicit request generations.

    Startup accepts one READY line.  A GEN write remains in 'writing' until its
    complete payload and newline are committed, then enters 'awaiting_ack'; only
    a valid RESUME <n> acknowledgement activates the generation.  Output observed
    before that commit is fatal pre-GEN output.  Small atomic writes expose no
    parent-side partial line; for larger split writes this rejection is
    best-effort and assumes a cooperative engine, not a security guarantee.
    Only INFO/NOTE records may be discarded while awaiting RESUME;
    PP/REUSED/STAT/QUEUED, T, DONE, unknown, and blank records before it are fatal
    unsolicited output.  ERR remains a terminal failure.  Other live states
    discard validated informational records; malformed structured records fail
    the wire.  The reader never pauses at
    terminals and no timing-based post-write drain decides legitimacy.
    """

    def __init__(self, max_items, max_bytes):
        if (isinstance(max_items, bool) or not isinstance(max_items, int) or max_items <= 0
                or isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0):
            raise ValueError("protocol queue limits must be positive integers")
        super().__init__(maxsize=max_items)
        self.max_bytes = max_bytes
        self.retained_bytes = 0
        self.overflow = False
        self.done = False
        self.closed = False
        self.protocol_error = None
        self.defer_protocol_error = False  # drain pre-diagnostic lines in _get_line only
        self.ended = False
        self._accounting_lock = threading.RLock()
        self._state = "startup"
        self._generation = 0
        self._active_generation = None
        self._terminal_generation = None
        self._prompt_lens = {}          # generation -> prompt token count for RESUME validation

    @staticmethod
    def _item_size(item):
        if item is None:
            return 0
        if isinstance(item, str):
            return len(item.encode("utf-8", "replace"))
        if isinstance(item, tuple):
            return sum(_ProtocolQueue._item_size(part) for part in item)
        return len(str(item).encode("utf-8", "replace"))

    @staticmethod
    def _fields(item):
        return item.split() if isinstance(item, str) else []

    @classmethod
    def _ready(cls, item):
        fields = cls._fields(item)
        return bool(fields and fields[0] == "READY")

    @classmethod
    def _terminal(cls, item):
        fields = cls._fields(item)
        return bool(fields and (fields[0].startswith("DONE") or fields[0].startswith("ERR")))

    @classmethod
    def _resume(cls, item):
        fields = cls._fields(item)
        return bool(fields and fields[0] == "RESUME")

    def _valid_resume(self, item):
        """Validate the RESUME acknowledgement value against the active GEN prompt.

        The value must be exactly one ASCII decimal field of at most 19 digits
        (so it fits in an int64) and no larger than 2**63 - 1.  When the
        generation's positive prompt length n is known, the value must also be
        within 0..n-1.  RESUME is a prefix length that generate.cpp's
        starts_with helper rejects for L > n - 1 and never emits as n, so a
        full-prefix acknowledgement is not part of this tree's wire contract
        and remains invalid.  A missing prompt length falls back to the int64
        bounds only (legacy direct-queue test path).
        """
        fields = self._fields(item)
        if len(fields) != 2 or not fields[1].isascii() or not fields[1].isdigit():
            return False
        digits = fields[1]
        if len(digits) > 19:
            return False
        try:
            value = int(digits)
        except (ValueError, OverflowError):
            return False
        if value > 2**63 - 1:
            return False
        prompt_len = self._prompt_lens.get(self._active_generation)
        if prompt_len is None:
            return True                   # legacy path: int64 bounds only
        return 0 <= value <= prompt_len - 1

    @classmethod
    def _informational(cls, item):
        fields = cls._fields(item)
        return bool(fields and fields[0] in INFORMATIONAL_PREFIXES
                    and _informational_error(item) is None)

    @classmethod
    def _diagnostic(cls, item):
        """Return the specific wire diagnostic carried by a reader marker."""
        if not isinstance(item, tuple) or not item:
            return None
        if item[0] == "__partial__":
            return f"unterminated final line {item[1]!r}" if len(item) > 1 else "unterminated final line"
        if item[0] == "__toobig__":
            cap = item[1] if len(item) > 1 else "unknown"
            return f"protocol line exceeds {cap} chars"
        return None

    @staticmethod
    def _display(item):
        text = repr(item)
        return text if len(text) <= 180 else text[:177] + "..."

    def _wake(self):
        try:
            super().put_nowait(None)
        except queue.Full:
            pass                    # a full queue already has a readable item

    def _fail_locked(self, message):
        """Record the first fatal cause without masking earlier queued lines.

        Lines still queued arrived earlier on the wire, so a failure detected
        while they are undrained defers to them: _get_line classifies those
        lines first and raises this cause only afterwards.  An empty queue
        raises the failure immediately, as before.
        """
        if self.protocol_error is None:
            if not self.empty():
                self.defer_protocol_error = True
            self.protocol_error = message
        self.done = True
        self._state = "failed"
        self._active_generation = None

    def fail(self, message):
        """Permanently reject this wire and wake a consumer immediately."""
        with self._accounting_lock:
            self._fail_locked(message)
        self._wake()
        return False

    def raise_if_failed(self, what):
        error = getattr(self, "protocol_error", None)
        if error:
            raise EngineProtocolError(f"{what}: {error}", fatal=True)

    def _put_locked(self, item):
        size = self._item_size(item)
        if self.overflow or self.closed or self.protocol_error:
            return False
        if self.retained_bytes + size > self.max_bytes:
            self.overflow = True
            self._fail_locked("protocol queue overflow (bounded items/bytes)")
            return False
        try:
            super().put_nowait(item)
        except queue.Full:
            self.overflow = True
            self._fail_locked("protocol queue overflow (bounded items/bytes)")
            return False
        self.retained_bytes += size
        return True

    def put_protocol(self, item):
        """Low-level bounded enqueue, retained for queue helper users."""
        with self._accounting_lock:
            ok = self._put_locked(item)
        if not ok:
            self._wake()
        return ok

    def put_read(self, item):
        """Validate and enqueue one continuously-read wire line.

        Reader markers are classified before READY/unsolicited state handling so
        a partial or over-long line cannot be masked by a later protocol error.
        """
        with self._accounting_lock:
            if self._state == "partial":
                return False               # the first partial marker stays authoritative
            diagnostic = self._diagnostic(item)
            informational_error = _informational_error(item)
            if diagnostic is not None:
                if item[0] == "__partial__" and self._state == "active":
                    # EOF partials have historically been completion parse
                    # errors.  Queue the marker and stop the wire without
                    # letting a later record replace its diagnostic.
                    generation = self._active_generation
                    ok = self._put_locked((generation, item))
                    if ok:
                        self._state = "partial"
                        self.done = True
                else:
                    if self.protocol_error is None:
                        # Only reader diagnostics defer to already queued wire
                        # lines.  Unsolicited output remains an immediate barrier.
                        self.defer_protocol_error = True
                    self._fail_locked(diagnostic)
                    ok = False
            elif self.closed or self.protocol_error or self.overflow:
                return False
            elif informational_error is not None:
                if self._state == "active":
                    # Queue malformed structured records in active state so the
                    # generation loop classifies them in wire order as parse
                    # errors, preserving any earlier parse error as primary.
                    generation = self._active_generation
                    ok = self._put_locked((generation, item))
                else:
                    if self.protocol_error is None:
                        # Defer to already queued wire lines so earlier output
                        # is classified before this fatal diagnostic.
                        self.defer_protocol_error = True
                    self._fail_locked(f"{informational_error}: {self._display(item)}")
                    ok = False
            elif self._state == "startup":
                if self._informational(item):
                    ok = True                    # documented informational record: discard
                elif not self._ready(item):
                    fields = self._fields(item)
                    if fields and fields[0].startswith("READY"):
                        message = f"malformed READY line {self._display(item)}"
                    else:
                        message = f"startup expected READY, got {self._display(item)}"
                    self._fail_locked(message)
                    ok = False
                else:
                    ok = self._put_locked((0, item))
                    if ok:
                        self._state = "idle"
            elif self._state == "idle":
                if self._informational(item):
                    ok = True                    # documented informational record: discard
                else:
                    self._fail_locked(
                        f"unsolicited output while no request is active: {self._display(item)}")
                    ok = False
            elif self._state == "writing":
                self._fail_locked(
                    "unsolicited output before complete GEN line commit (pre-GEN): "
                    f"{self._display(item)}")
                ok = False
            elif self._state == "awaiting_ack":
                fields = self._fields(item)
                if self._resume(item):
                    if not self._valid_resume(item):
                        prompt_len = self._prompt_lens.get(self._active_generation)
                        bound = (f"0..{prompt_len - 1}" if prompt_len is not None
                                 else "0..2**63-1")
                        self._fail_locked(
                            f"invalid RESUME acknowledgement {self._display(item)} "
                            f"(expected decimal value in {bound})")
                        ok = False
                    else:
                        self._state = "active"   # RESUME itself is not a response line
                        ok = True
                elif fields and fields[0] in PRE_ACK_INFORMATIONAL_PREFIXES:
                    ok = True                    # only INFO/NOTE may precede the ack
                elif fields and fields[0].startswith("ERR"):
                    generation = self._active_generation
                    ok = self._put_locked((generation, item))
                    if ok:
                        self._terminal_generation = generation
                        self._active_generation = None
                        self._state = "idle"
                else:
                    self._fail_locked(
                        f"unsolicited output before RESUME acknowledgement: {self._display(item)}")
                    ok = False
            elif self._state == "active":
                if self._resume(item):
                    if self.protocol_error is None:
                        self.defer_protocol_error = True
                    self._fail_locked(f"duplicate RESUME acknowledgement {self._display(item)}")
                    ok = False
                elif self._informational(item):
                    ok = True                    # documented informational record: discard
                else:
                    generation = self._active_generation
                    ok = self._put_locked((generation, item))
                    if ok and self._terminal(item):
                        self._terminal_generation = generation
                        self._active_generation = None
                        self._state = "idle"
            else:
                self._fail_locked(f"output in invalid protocol state {self._state!r}")
                ok = False
        if not ok:
            self._wake()
        return ok

    def note_output(self):
        """Gate raw bytes before complete lines and reader markers reach put_read.

        Any byte observed while a split GEN payload is being written is pre-GEN
        output and fails the wire.  Small atomic writes exclude the pump until
        the full line and state flip are complete.  For split writes, detection
        is limited to parent-observed ordering and is not an absolute barrier.
        """
        with self._accounting_lock:
            if self.closed or self.protocol_error or self.overflow:
                return False
            if self._state == "partial":
                return False
            if self._state == "writing":
                self._fail_locked("unsolicited output before complete GEN line commit (pre-GEN)")
            elif self._state not in ("startup", "idle", "awaiting_ack", "active"):
                self._fail_locked(f"output in invalid protocol state {self._state!r}")
            else:
                return True
        self._wake()
        return False

    def _check_readable_pipe(self, stream):
        """Best-effort readable check for streams without the shared pipe pump.

        select() may not support Windows pipe handles; that case remains a
        documented fallback limitation rather than a claim of native parity.
        """
        if stream is None:
            return
        self.raise_if_failed("new GEN")
        try:
            import select
            readable, _, _ = select.select([stream], [], [], 0)
        except Exception:
            return                 # iterators and test streams may not have a fileno
        if readable:
            self.fail("unsolicited output before GEN (stdout is readable)")
            self.raise_if_failed("new GEN")

    def _begin_request_locked(self, prompt_len=None):
        self.raise_if_failed("new GEN")
        if prompt_len is not None and (isinstance(prompt_len, bool)
                                       or not isinstance(prompt_len, int) or prompt_len <= 0):
            raise EngineProtocolError(
                "new GEN: prompt length must be a positive integer", fatal=True)
        if self.closed:
            raise EngineProtocolError("new GEN: protocol queue is closed", fatal=True)
        if self.done:
            # Preserve per-request EOF diagnostics without writing GEN or
            # releasing any queued/stale line into this new generation.
            self._generation += 1
            self._active_generation = self._generation
            self._terminal_generation = None
            self._state = "ended"
            self.ended = True
            return self._generation
        if self._state != "idle":
            raise EngineProtocolError(
                f"new GEN: expected idle state, got {self._state!r}", fatal=True)
        self._generation += 1
        self._active_generation = self._generation
        self._terminal_generation = None
        if prompt_len is not None:
            self._prompt_lens[self._generation] = prompt_len
        self._state = "writing"
        return self._generation

    def begin_request(self, stream=None, prompt_len=None):
        """Drain old output and enter the pre-GEN writing state."""
        self._request_stream = stream
        pump = getattr(self, "_pump", None)
        if pump is not None:
            with pump.lock:
                pump.read_available()
                with self._accounting_lock:
                    buffered = getattr(pump, "buffer", None)
                    if (self._state == "idle" and buffered
                            and not getattr(pump, "discarding", False)):
                        # A partial line left over from idle output must not merge
                        # into this request's response after activation.
                        self._fail_locked(
                            "unsolicited partial output before GEN (unterminated line buffered)")
                    return self._begin_request_locked(prompt_len)
        self._check_readable_pipe(stream)
        with self._accounting_lock:
            return self._begin_request_locked(prompt_len)

    def _check_writing_locked(self, generation):
        self.raise_if_failed("GEN write")
        if self._state != "writing" or self._active_generation != generation:
            raise EngineProtocolError(
                f"stale or mismatched GEN write for request generation {generation}", fatal=True)

    def write_request(self, generation, writer, finalizer=None):
        """Write one GEN line and open the acknowledgement gate.

        writer writes and flushes the payload without its newline while the
        queue remains in writing; output observed in that phase is fatal.
        finalizer commits the newline under the pump/accounting locks and must
        be deadline-bounded by the caller.  The state becomes awaiting_ack only
        after it returns, while those locks still exclude the pump.  A small
        atomic finalizer publishes the full line including its newline, so no
        parent-side partial line exists.  A split payload/newline finalizer is
        only a best-effort early-output barrier: output arriving after the
        pre-drain can remain unread until awaiting_ack.  Without finalizer,
        writer is a legacy complete-line write and the transition follows its
        return.
        """
        with self._accounting_lock:
            if self.ended:
                return None
            self._check_writing_locked(generation)
        pump = getattr(self, "_pump", None)
        if pump is not None:
            with pump.lock:
                pump.read_available()
                with self._accounting_lock:
                    self._check_writing_locked(generation)
                    buffered = getattr(pump, "buffer", None)
                    if buffered and not getattr(pump, "discarding", False):
                        self._fail_locked(
                            "unsolicited partial output before GEN (unterminated line buffered)")
                    self.raise_if_failed("GEN write")
        else:
            self._check_readable_pipe(getattr(self, "_request_stream", None))
        try:
            result = writer()
            if finalizer is None:
                with self._accounting_lock:
                    self._check_writing_locked(generation)
                    self._state = "awaiting_ack"
            elif pump is not None:
                with pump.lock:
                    pump.read_available()
                    with self._accounting_lock:
                        self._check_writing_locked(generation)
                        # The pump lock serializes this commit and state flip
                        # with the reader.  Atomic full-line writers expose no
                        # parent-side partial line.  For split writers, output
                        # arriving after the pre-drain but before this commit can
                        # remain unread until awaiting_ack; rejection is thus
                        # best-effort, not an absolute early-emission barrier.
                        finalizer()
                        self._check_writing_locked(generation)
                        self._state = "awaiting_ack"
            else:
                with self._accounting_lock:
                    self._check_writing_locked(generation)
                    finalizer()
                    self._check_writing_locked(generation)
                    self._state = "awaiting_ack"
        except BaseException:
            # A protocol failure observed while a blocked writer was being
            # bounded is the first fatal cause, not a later timeout mask.
            self.raise_if_failed("GEN write")
            raise
        self.raise_if_failed("GEN write")
        return result


    def complete_request(self, generation):
        """Acknowledge the terminal line for this generation, never a stale one."""
        with self._accounting_lock:
            self.raise_if_failed("request completion")
            if self._state == "idle" and self._terminal_generation == generation:
                return
            if self._state == "active" and self._active_generation == generation:
                self._terminal_generation = generation
                self._active_generation = None
                self._state = "idle"
                return
            raise EngineProtocolError(
                f"stale or mismatched completion for request generation {generation}", fatal=True)

    def resume(self):
        """Compatibility no-op: continuous readers use begin_request instead."""
        return None

    def get(self, block=True, timeout=None):
        item = super().get(block=block, timeout=timeout)
        with self._accounting_lock:
            self.retained_bytes = max(0, self.retained_bytes - self._item_size(item))
        return item

    def finish(self):
        with self._accounting_lock:
            self.done = True
        self._wake()

    def close(self):
        with self._accounting_lock:
            self.closed = True
            self.done = True
        self._wake()



class _PosixLinePump:
    """Nonblocking bounded byte pump shared by the reader and GEN activation."""

    def __init__(self, owner, stream, cap):
        import select
        self.q = owner
        self.fd = stream.fileno()
        self.cap = cap
        self.lock = threading.Lock()
        self.buffer = bytearray()
        self.discarding = False
        self.eof = False
        self._select = select.select
        os.set_blocking(self.fd, False)

    def _emit(self, item):
        return self.q.put_read(item)

    def _consume(self, data):
        """Consume bytes without retaining more than one capped partial line."""
        pos = 0
        while pos < len(data):
            if not self.q.note_output():
                return False
            if self.discarding:
                end = data.find(b"\n", pos)
                if end < 0:
                    return True
                self.discarding = False
                pos = end + 1
                continue
            end = data.find(b"\n", pos)
            if end < 0:
                piece = data[pos:]
                if len(self.buffer) + len(piece) > self.cap:
                    self.buffer.clear()
                    self.discarding = True
                    return self._emit(("__toobig__", self.cap))
                self.buffer.extend(piece)
                return True
            piece = data[pos:end]
            pos = end + 1
            if len(self.buffer) + len(piece) + 1 > self.cap:
                self.buffer.clear()
                if not self._emit(("__toobig__", self.cap)):
                    return False
                continue
            self.buffer.extend(piece)
            self.buffer.append(10)
            line = bytes(self.buffer).decode("utf-8", "replace")
            self.buffer.clear()
            if not self._emit(line):
                return False
        return True

    def read_available(self):
        """Drain currently readable bytes; the caller holds self.lock."""
        found = False
        for _ in range(64):           # at most 4 MiB per activation/read turn
            if self.eof:
                return found
            try:
                readable, _, _ = self._select([self.fd], [], [], 0)
            except Exception as exc:
                self.q.fail(f"protocol pipe select failed: {exc}")
                return found
            if not readable:
                return found
            found = True
            try:
                chunk = os.read(self.fd, 65536)
            except BlockingIOError:
                return found
            except OSError as exc:
                self.q.fail(f"protocol pipe read failed: {exc}")
                return found
            if not chunk:
                self.eof = True
                if self.buffer and not self.discarding:
                    partial = bytes(self.buffer).decode("utf-8", "replace")
                    self.buffer.clear()
                    self._emit(("__partial__", partial))
                self.q.finish()
                return True
            if not self._consume(chunk):
                return True
            if self.q.closed or self.q.protocol_error:
                return True
        self.q.fail("protocol input flood exceeded the bounded read budget")
        return True

    def run(self):
        try:
            while not self.q.closed and not self.q.protocol_error and not self.eof:
                with self.lock:
                    self.read_available()
                if self.q.closed or self.q.protocol_error or self.eof:
                    break
                try:
                    self._select([self.fd], [], [], 0.05)
                except Exception as exc:
                    if not self.q.closed:
                        self.q.fail(f"protocol pipe wait failed: {exc}")
                    break
        except Exception as exc:
            self.q.fail(f"reader error {repr(exc)[:200]}")
        finally:
            self.q.finish()


def _line_queue(stream, cap=MAX_PROTOCOL_LINE, max_items=None, max_bytes=None):
    """Build a bounded line queue with explicit request activation.

    The non-POSIX fallback is line-oriented and cannot always observe a partial
    line before its newline; a pre-GEN partial line can therefore be completed
    after RESUME and be misclassified there.  Native Windows containment is
    mock-tested only, and job assignment occurs immediately after Popen, not in
    an atomically suspended process.  This fallback is not native Windows parity.
    """
    q = _ProtocolQueue(MAX_PROTOCOL_QUEUE_ITEMS if max_items is None else max_items,
                       MAX_PROTOCOL_QUEUE_BYTES if max_bytes is None else max_bytes)
    pump = None
    if os.name == "posix":
        try:
            pump = _PosixLinePump(q, stream, cap)
        except Exception:
            pump = None               # iterators/StringIO do not expose a usable fd
    if pump is not None:
        q._pump = pump
        reader = pump.run
    else:
        def reader():
            try:
                for line, error in _bounded_lines(stream, cap):
                    if error == "too long":
                        item = ("__toobig__", cap)
                    elif error == "unterminated":
                        item = ("__partial__", line)
                    else:
                        item = line
                    if not q.put_read(item):
                        return
                    if error == "unterminated":
                        return
            except Exception as exc:
                q.fail(f"reader error {repr(exc)[:200]}")
            finally:
                q.finish()

    q.thread = threading.Thread(target=reader, daemon=True)
    try:
        q.thread.start()
    except BaseException as exc:
        try:
            q.close()
        except BaseException as close_exc:
            if hasattr(exc, "add_note"):
                exc.add_note(f"protocol queue close failed: {close_exc}")
        raise
    return q


def _check_protocol(q, what):
    checker = getattr(q, "raise_if_failed", None)
    if checker is not None:
        checker(what)
    if getattr(q, "overflow", False):
        raise EngineProtocolError(
            f"{what}: protocol queue overflow (bounded items/bytes)", fatal=True)


def _overflow_error(q, what):
    _check_protocol(q, what)


def _check_read_protocol(q, what):
    # A recorded fatal cause wins over later state handling.  Queue overflow is
    # the exception: already queued tokens are drained so the token-limit
    # diagnostic retains its established wire ordering.
    error = getattr(q, "protocol_error", None)
    overflow = getattr(q, "overflow", False)
    if error and getattr(q, "defer_protocol_error", False) and not q.empty():
        return                         # lines queued before the diagnostic come first
    if overflow and not q.empty():
        if error and "protocol queue overflow" not in error:
            _check_protocol(q, what)
        return
    _check_protocol(q, what)


def _get_line(q, deadline, what, generation=None):
    """Get one line, rejecting protocol failures and stale request generations."""
    while True:
        _check_read_protocol(q, what)
        if getattr(q, "ended", False):
            return None
        if q.empty() and (getattr(q, "done", False) or getattr(q, "overflow", False)):
            return None
        remaining = _remaining(deadline, what)
        try:
            item = q.get(timeout=min(remaining, MAX_WAIT_SECONDS))
        except queue.Empty:
            continue                 # the next iteration checks the absolute deadline
        except OverflowError:
            raise EngineTimeout(f"{what} timed out") from None
        if item is None:
            _check_read_protocol(q, what)
            if q.empty() and (getattr(q, "done", False) or getattr(q, "overflow", False)):
                return None
            continue
        item_generation = None
        if isinstance(item, tuple) and len(item) == 2 and type(item[0]) is int:
            item_generation, line = item
        else:
            line = item
        if isinstance(line, tuple) and line:
            tag = line[0]
            if tag == "__error__":
                raise EngineFailure(f"{what}: reader error {line[1]}")
            if tag in ("__partial__", "__toobig__"):
                # Classify reader diagnostics before generation/state checks;
                # later DONE/BOGUS/READY lines must not mask the first cause.
                if tag == "__partial__":
                    message = f"{what}: unterminated final line {line[1]!r}"
                    if getattr(q, "_state", None) == "partial":
                        raise EngineProtocolError(message)
                else:
                    message = f"{what}: protocol line exceeds {line[1]} chars"
                fail = getattr(q, "fail", None)
                if fail is not None:
                    fail(message)
                raise EngineProtocolError(message, fatal=True)
        if generation is not None and item_generation != generation:
            if getattr(q, "protocol_error", None):
                _check_protocol(q, what)  # never replace the first fatal cause
            raise EngineProtocolError(
                f"{what}: stale response generation {item_generation!r}; "
                f"expected {generation}", fatal=True)
        return line



STDERR_DRAIN_TIMEOUT = 0.5


class _StderrTail(deque):
    def __init__(self):
        self._lock = threading.Lock()
        self.thread = None
        super().__init__(maxlen=5)

    def append(self, line):
        with self._lock:
            super().append(line)

    def snapshot(self):
        with self._lock:
            return list(self)


def _stderr_reader(proc):
    tail = _StderrTail()
    stream = getattr(proc, "stderr", None)
    try:
        proc._stderr_tail = tail
    except Exception:
        pass
    if stream is None:
        return tail

    def reader():
        try:
            for line, error in _bounded_lines(stream, MAX_STDERR_LINE):
                if error == "too long":
                    tail.append("<over-long stderr line truncated>")
                    continue
                if line is not None:
                    tail.append(line.rstrip()[:200])
                if error == "unterminated":
                    return
        except Exception:
            pass

    tail.thread = threading.Thread(target=reader, daemon=True)
    tail.thread.start()
    return tail


def _drain_stderr(tail):
    thread = getattr(tail, "thread", None)
    if thread is not None:
        try:
            thread.join(timeout=STDERR_DRAIN_TIMEOUT)
        except Exception:
            pass


def _tail_lines(tail):
    if tail is None:
        return []
    snapshot = getattr(tail, "snapshot", None)
    try:
        return list(snapshot() if callable(snapshot) else tail)
    except RuntimeError:
        return ["<stderr tail unavailable during concurrent mutation>"]


def _tail_text(tail):
    return " | ".join(_tail_lines(tail))


def _queued_exit_diagnostic(q):
    """Return the first specific diagnostic still queued at process exit."""
    mutex = getattr(q, "mutex", None)
    pending = getattr(q, "queue", None)
    if mutex is None or pending is None:
        return None
    with mutex:
        items = list(pending)
    fallback = None
    for item in items:
        if item is None:
            continue
        if isinstance(item, tuple) and len(item) == 2 and type(item[0]) is int:
            line = item[1]
        else:
            line = item
        if isinstance(line, tuple) and line:
            diagnostic = _ProtocolQueue._diagnostic(line)
            if diagnostic is not None:
                return diagnostic
            if line[0] == "__error__" and len(line) > 1:
                return f"reader error {line[1]}"
            continue
        if not isinstance(line, str):
            continue
        fields = line.split()
        if fields and fields[0].startswith("ERR"):
            _, error = _done_info(line)
            return error or "ERR"
        if fields and fields[0].startswith("DONE"):
            info, error = _done_info(line)
            if error:
                return error
            if info and info["finish"] == "cancel":
                return "cancelled completion is not parity"
        if fallback is None:
            fallback = f"unconsumed protocol output {line.strip()!r}"
    if fallback is not None and getattr(q, "protocol_error", None) is None:
        return fallback
    return None


def _exit_protocol_diagnostic(q, what):
    """Re-check recorded and queued wire diagnostics after the reader drain."""
    queued = _queued_exit_diagnostic(q)
    recorded = None
    try:
        _check_protocol(q, what)
    except EngineProtocolError as exc:
        recorded = str(exc)
    diagnostic = (queued or recorded or getattr(q, "protocol_error", None))
    if diagnostic is None:
        return None
    return diagnostic if diagnostic.startswith(f"{what}:") else f"{what}: {diagnostic}"


def _drain_exit_protocol(q, what="engine shutdown"):
    """Join the stdout reader within a bound, then snapshot wire diagnostics.

    The queue stays open during the join and classification.  A false drain
    result requires an explicit uncertainty diagnostic, never a valid-output
    claim.  Queued markers are inspected without consuming earlier wire lines.
    """
    if q is None:
        return True, None
    reader = getattr(q, "thread", None)
    drained = True
    if reader is not None:
        try:
            reader.join(timeout=STDERR_DRAIN_TIMEOUT)
            is_alive = getattr(reader, "is_alive", None)
            if callable(is_alive):
                drained = not is_alive()
        except Exception:
            drained = False
    return drained, _exit_protocol_diagnostic(q, what)


def _write_log(path, tail):
    if path is None or tail is None:
        return
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(_tail_lines(tail)) + "\n")
    except OSError:
        pass


STDIN_CLOSE_TIMEOUT = 1.0


def _group_kwargs():
    """Save a POSIX process group, or a Windows process group for job assignment.

    POSIX cleanup covers only descendants still in that saved group.  A descendant
    that calls setsid() or changes process group is deliberately outside the contract.
    """
    if os.name == "posix":
        return {"start_new_session": True}
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {}


# Injectable Windows containment layer.  Linux tests replace _job_backend with a
# fake; the default backend uses the Popen handle, not a PID, for assignment.
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32)]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _last_error():
    return getattr(ctypes, "get_last_error", lambda: 0)()


class _CtypesJobBackend:
    def __init__(self):
        self._kernel32 = None

    def _api(self):
        if self._kernel32 is None:
            api = ctypes.WinDLL("kernel32", use_last_error=True)
            api.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            api.CreateJobObjectW.restype = ctypes.c_void_p
            api.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                     ctypes.c_void_p, ctypes.c_uint32]
            api.SetInformationJobObject.restype = ctypes.c_int
            api.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            api.AssignProcessToJobObject.restype = ctypes.c_int
            api.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            api.TerminateJobObject.restype = ctypes.c_int
            api.CloseHandle.argtypes = [ctypes.c_void_p]
            api.CloseHandle.restype = ctypes.c_int
            self._kernel32 = api
        return self._kernel32

    def assign(self, proc):
        api = self._api()
        job = api.CreateJobObjectW(None, None)
        if not job:
            raise OSError(_last_error(), "CreateJobObjectW failed")
        try:
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not api.SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                               ctypes.byref(info), ctypes.sizeof(info)):
                raise OSError(_last_error(), "SetInformationJobObject failed")
            handle = getattr(proc, "_handle", None)
            if handle is None:
                raise OSError("Popen process handle is unavailable")
            if not api.AssignProcessToJobObject(job, handle):
                raise OSError(_last_error(), "AssignProcessToJobObject failed")
            return job
        except BaseException:
            try:
                api.CloseHandle(job)
            except Exception:
                pass
            raise

    def terminate(self, job):
        return bool(self._api().TerminateJobObject(job, 1))

    def close(self, job):
        return bool(self._api().CloseHandle(job))


_job_backend = _CtypesJobBackend()


def _assign_job(proc):
    """Assign immediately after Popen; return None when fallback is needed.

    Assignment is not atomic suspended creation.  Native Windows containment is
    mock-tested only; do not claim native Windows parity.
    """
    if os.name != "nt":
        return None
    backend = _job_backend
    if backend is None:
        return None
    handle = None
    try:
        handle = backend.assign(proc)
        if not handle:
            return None
        proc._job_handle = handle
        proc._job_backend = backend
        return handle
    except BaseException as exc:
        if handle:
            try:
                backend.close(handle)
            except Exception:
                pass
        if isinstance(exc, Exception):
            try:
                proc._job_error = str(exc)
            except Exception:
                pass
            return None
        raise


def _record_cleanup_error(proc, message):
    try:
        proc._cleanup_error = message
    except Exception:
        pass
    return False


def _terminate_job(proc):
    handle = getattr(proc, "_job_handle", None)
    backend = getattr(proc, "_job_backend", None)
    if handle is None or backend is None:
        return False
    try:
        result = backend.terminate(handle)
    except Exception as exc:
        return _record_cleanup_error(proc, f"Windows job terminate failed: {exc}")
    if result is not True:
        return _record_cleanup_error(
            proc, f"Windows job terminate returned {result!r}, not True")
    return True


def _close_job(proc):
    handle = getattr(proc, "_job_handle", None)
    backend = getattr(proc, "_job_backend", None)
    if handle is None:
        return True
    try:
        if backend is None:
            return _record_cleanup_error(proc, "Windows job backend is unavailable")
        result = backend.close(handle)
    except Exception as exc:
        return _record_cleanup_error(proc, f"Windows job close failed: {exc}")
    if result is not True:
        return _record_cleanup_error(proc, f"Windows job close returned {result!r}, not True")
    # Record confirmation before clearing the handle: an interrupted outer retry
    # can then distinguish a closed job from a job that was never assigned.
    try:
        proc._job_closed = True
        proc._job_handle = None
        proc._job_backend = None
    except Exception:
        pass
    return True


def _mark_leader_reaped(proc):
    try:
        proc._leader_reaped = True
    except Exception:
        pass


def _confirm_leader_reaped(proc, known=False):
    if known or getattr(proc, "_leader_reaped", False):
        return True
    poll = getattr(proc, "poll", None)
    if poll is None:
        return False
    try:
        rc = poll()
    except Exception:
        return False
    if rc is None:
        return False
    _mark_leader_reaped(proc)       # Popen.poll() has reaped the leader
    return True


def _taskkill_before_parent(proc):
    """Best-effort fallback, called only while the leader is still alive."""
    pid = getattr(proc, "pid", None)
    if pid is None:
        return False
    try:
        result = subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                                capture_output=True, timeout=5)
        ok = getattr(result, "returncode", 0) == 0
    except Exception:
        ok = False
    try:
        proc._fallback_used = True
        proc._fallback_ok = ok
    except Exception:
        pass
    return ok


def _signal_tree(proc, kill=False, leader_gone=False):
    """Signal the saved POSIX group or Windows job, then the leader if needed.

    POSIX containment includes only descendants still in the saved process group;
    setsid()/daemonized descendants in a new session or group are out of scope.
    A leader signal is best effort after a group failure, but never proves group
    containment.  Windows requires an explicit successful job result when a job
    is assigned; the taskkill fallback must run before the parent exits.
    """
    leader_gone = _confirm_leader_reaped(proc, leader_gone)
    pid = getattr(proc, "pid", None)
    if os.name == "posix":
        if pid is not None:
            try:
                # The saved pid remains the pgid after leader exit.  This does
                # not follow descendants that moved to another group/session.
                os.killpg(pid, signal.SIGKILL if kill else signal.SIGTERM)
                return True
            except ProcessLookupError:
                if leader_gone:
                    return True       # the saved group is confirmed absent
            except Exception as exc:
                _record_cleanup_error(proc, f"process-group signal failed: {exc}")
            if leader_gone:
                return False
        elif leader_gone:
            return True               # test doubles without a saved pgid
        # A group error/absence must not fall through to a successful leader
        # signal and be misreported as containment.  Still stop the leader.
        try:
            if kill:
                proc.kill()
            else:
                proc.terminate()
        except ProcessLookupError:
            return pid is None
        except Exception as exc:
            _record_cleanup_error(proc, f"engine leader signal failed: {exc}")
            return False
        return pid is None
    if os.name == "nt":
        if getattr(proc, "_job_handle", None) is not None:
            if kill:
                if _terminate_job(proc):
                    return True
                if not leader_gone:
                    try:
                        proc.kill()       # best effort; containment remains false
                    except ProcessLookupError:
                        pass
                    except Exception as exc:
                        _record_cleanup_error(proc, f"engine leader signal failed: {exc}")
                return False
            if leader_gone:
                return True
            try:
                proc.terminate()
                return True
            except Exception:
                pass
        if not leader_gone:
            # /T must run before the parent disappears; afterwards it cannot
            # reliably discover the descendants it was meant to contain.
            task_ok = _taskkill_before_parent(proc)
            try:
                if kill:
                    proc.kill()
                else:
                    proc.terminate()
                parent_ok = True
            except ProcessLookupError:
                parent_ok = True
            except Exception:
                parent_ok = False
            return task_ok and parent_ok
        # A post-reap taskkill is not a containment strategy.  A previous
        # pre-reap fallback can still be reported honestly; otherwise fail.
        return bool(getattr(proc, "_fallback_used", False)
                    and getattr(proc, "_fallback_ok", False))
    if leader_gone:
        return True
    try:
        if kill:
            proc.kill()
        else:
            proc.terminate()
        return True
    except Exception:
        return False


def _reap_group(proc):
    """Kill descendants still in the saved group/job after leader exit.

    Detached POSIX descendants are out of scope.  On Windows, no-job fallback
    cannot be applied reliably after the leader has been reaped, so report that
    limitation instead of claiming containment.
    """
    ok = _signal_tree(proc, kill=True, leader_gone=True)
    if ok:
        try:
            proc._containment_done = True
        except Exception:
            return False
    return ok


def _close_stdin(proc):
    """Close stdin on a daemon thread with a bounded join.

    A writer thread may hold the stream lock in a blocked write; a synchronous
    close could therefore hang cleanup indefinitely.
    """
    stream = getattr(proc, "stdin", None)
    if stream is None or not hasattr(stream, "close"):
        return

    def closer():
        try:
            stream.close()
        except Exception:
            pass

    try:
        thread = threading.Thread(target=closer, daemon=True)
        thread.start()
        thread.join(timeout=STDIN_CLOSE_TIMEOUT)
    except Exception:
        pass


def _terminate(proc, tail=None):
    """Bounded cleanup; return True only after leader reap and containment.

    Both phases signal the saved POSIX group or Windows job, including after
    leader exit.  Detached POSIX descendants are out of scope.  Failed waits or
    group/job operations leave _cleaned_up clear so a later call can retry.
    """
    if tail is None:
        tail = getattr(proc, "_stderr_tail", None)
    if getattr(proc, "_cleaned_up", False):
        return True
    leader_gone = _confirm_leader_reaped(proc)
    if (os.name == "nt" and leader_gone
            and getattr(proc, "_containment_done", False)
            and getattr(proc, "_job_handle", None) is None):
        # The previous attempt finished containment and close before being
        # interrupted; do not manufacture a new no-job containment failure.
        try:
            proc._cleaned_up = True
            proc._cleanup_error = None
        except Exception:
            return False
        return True
    cleanup_ok = True
    containment_ok = False
    job_ok = True
    wait_error = None
    try:
        _signal_tree(proc, kill=False, leader_gone=leader_gone)
        if not leader_gone:
            try:
                proc.wait(timeout=2)
                leader_gone = True
                _mark_leader_reaped(proc)
            except subprocess.TimeoutExpired:
                pass
            except OverflowError:
                cleanup_ok = False
                wait_error = "engine leader wait overflowed"
                _record_cleanup_error(proc, wait_error)
            except Exception as exc:
                cleanup_ok = False
                wait_error = f"engine leader wait raised {type(exc).__name__}: {exc}"
                _record_cleanup_error(proc, wait_error)
        containment_ok = _signal_tree(proc, kill=True, leader_gone=leader_gone)
        if not leader_gone:
            try:
                proc.wait(timeout=5)
                leader_gone = True
                _mark_leader_reaped(proc)
            except subprocess.TimeoutExpired:
                cleanup_ok = False
            except OverflowError:
                cleanup_ok = False
                wait_error = "engine leader wait overflowed"
                _record_cleanup_error(proc, wait_error)
            except Exception as exc:
                cleanup_ok = False
                wait_error = f"engine leader kill wait raised {type(exc).__name__}: {exc}"
                _record_cleanup_error(proc, wait_error)
        if not leader_gone:
            # wait() can fail after the leader actually exited; confirm once
            # more without adding another unbounded wait before reporting failure.
            leader_gone = _confirm_leader_reaped(proc)
        if wait_error is not None:
            # A wait fault prevents confirmation even if the kill was accepted.
            try:
                proc._containment_done = False
            except Exception:
                containment_ok = False
        elif containment_ok:
            try:
                proc._containment_done = True
            except Exception:
                containment_ok = False
    finally:
        try:
            _close_stdin(proc)
        finally:
            try:
                _drain_stderr(tail)
            finally:
                job_ok = _close_job(proc)
    if leader_gone and cleanup_ok and containment_ok and job_ok:
        try:
            proc._cleaned_up = True
            proc._cleanup_error = None
        except Exception:
            return False
        return True
    if wait_error is not None:
        error = wait_error
    elif not containment_ok:
        error = (getattr(proc, "_cleanup_error", None)
                 or "engine process-group/job cleanup could not be confirmed")
    elif not leader_gone:
        error = (getattr(proc, "_cleanup_error", None)
                 or "engine leader was not reaped after the kill wait")
    elif not cleanup_ok:
        error = (getattr(proc, "_cleanup_error", None)
                 or "engine leader wait did not complete cleanly")
    else:
        error = getattr(proc, "_cleanup_error", None) or "Windows job handle cleanup failed"
    _record_cleanup_error(proc, error)
    return False


def _write_with_timeout(proc, text, deadline, what, tail):
    """Write within the caller's absolute deadline using bounded queue waits."""
    q = queue.Queue()

    def writer():
        try:
            remaining = text
            while remaining:
                written = proc.stdin.write(remaining)
                if written is None:
                    break                 # text-stream convention: all accepted
                if (isinstance(written, bool) or not isinstance(written, int)
                        or written <= 0 or written > len(remaining)):
                    raise OSError(f"invalid partial write result {written!r}")
                remaining = remaining[written:]
            proc.stdin.flush()
            q.put(None)
        except Exception as exc:
            q.put(exc)

    threading.Thread(target=writer, daemon=True).start()
    while True:
        try:
            remaining = _remaining(deadline, f"{what} write")
        except EngineTimeout as exc:
            raise EngineTimeout(f"{exc} ({_tail_text(tail)})") from exc
        try:
            result = q.get(timeout=min(remaining, MAX_WAIT_SECONDS))
            break
        except queue.Empty:
            continue
        except OverflowError:
            raise EngineTimeout(f"{what} write timed out ({_tail_text(tail)})") from None
    if result is not None:
        rc = proc.poll() if hasattr(proc, "poll") else None
        if rc is not None and rc != 0:
            raise EngineFailure(f"{what}: engine exited {rc} ({_tail_text(tail)})")
        raise EngineFailure(f"{what}: could not write ({result}) ({_tail_text(tail)})")


def _write_newline(proc, deadline, what, tail):
    """Compatibility wrapper; even a newline uses the supervised deadline path."""
    return _write_with_timeout(proc, "\n", deadline, what, tail)


def _write_newline_direct(proc, deadline, what, tail, pump=None):
    """Direct bounded newline commit for the split GEN path; no thread spawn.

    The single newline byte is written with os.write on the stdin fd after a
    deadline-bounded select confirms writability, so a blocked pipe never
    performs an unbounded synchronous flush.  The fd is switched to nonblocking
    mode for the write and restored afterwards, so a select readiness race
    (another writer filling the pipe between select and os.write) raises
    BlockingIOError instead of blocking past the deadline.  The caller holds
    pump.lock for the write and subsequent awaiting_ack flip.  This serializes
    the reader but does not make early-output rejection absolute: bytes
    arriving after the pre-drain may be read only after the flip.  The split
    path assumes a cooperative engine and is not a security boundary.
    """
    import select
    fd = proc.stdin.fileno()
    data = b"\n"
    old_blocking = os.get_blocking(fd)
    try:
        os.set_blocking(fd, False)
        while data:
            remaining = _remaining(deadline, f"{what} write")
            wait = min(remaining, MAX_WAIT_SECONDS)
            try:
                _, writable, _ = select.select([], [fd], [], wait)
            except (OSError, ValueError):
                raise EngineTimeout(f"{what} write timed out ({_tail_text(tail)})") from None
            if not writable:
                continue               # select timed out; re-check the deadline
            try:
                written = os.write(fd, data)
            except BlockingIOError:
                continue               # lost the race; wait again
            except OSError as exc:
                rc = proc.poll() if hasattr(proc, "poll") else None
                if rc is not None and rc != 0:
                    raise EngineFailure(f"{what}: engine exited {rc} ({_tail_text(tail)})")
                raise EngineFailure(f"{what}: could not write ({exc}) ({_tail_text(tail)})")
            if written <= 0:
                raise EngineFailure(f"{what}: invalid write result {written!r}")
            data = data[written:]
    finally:
        try:
            os.set_blocking(fd, old_blocking)
        except OSError:
            pass



def _pipe_buf_size(fd):
    """Return the fd's actual PIPE_BUF, or None when it cannot be determined."""
    try:
        value = int(os.fpathconf(fd, "PC_PIPE_BUF"))
        if value <= 0:
            raise ValueError(f"invalid PIPE_BUF value {value}")
        return value
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _write_line_direct(proc, text, deadline, what, tail):
    """Publish one complete line, including newline, by one atomic os.write.

    The caller selects this path only at or below the fd's actual PIPE_BUF.
    There is no parent-side partial-line or newline-absent state for the engine
    to observe; this says nothing about an engine deliberately making short
    reads.  The absolute deadline bounds every wait and the write is nonblocking.
    """
    import select
    fd = proc.stdin.fileno()
    data = text.encode("utf-8")
    pipe_buf = _pipe_buf_size(fd)
    if pipe_buf is None:
        raise EngineFailure(f"{what}: PIPE_BUF is unavailable; use the split writer")
    if len(data) > pipe_buf:
        raise EngineFailure(f"{what}: internal atomic line exceeds PIPE_BUF")
    old_blocking = os.get_blocking(fd)
    try:
        os.set_blocking(fd, False)
        while True:
            remaining = _remaining(deadline, f"{what} write")
            wait = min(remaining, MAX_WAIT_SECONDS)
            try:
                _, writable, _ = select.select([], [fd], [], wait)
            except (OSError, ValueError):
                raise EngineTimeout(f"{what} write timed out ({_tail_text(tail)})") from None
            if not writable:
                continue
            try:
                written = os.write(fd, data)
            except BlockingIOError:
                continue
            except OSError as exc:
                rc = proc.poll() if hasattr(proc, "poll") else None
                if rc is not None and rc != 0:
                    raise EngineFailure(f"{what}: engine exited {rc} ({_tail_text(tail)})")
                raise EngineFailure(f"{what}: could not write ({exc}) ({_tail_text(tail)})")
            if written != len(data):
                raise EngineFailure(f"{what}: partial atomic write ({written}/{len(data)})")
            return
    finally:
        try:
            os.set_blocking(fd, old_blocking)
        except OSError:
            pass


def _write_gen_request(proc, q, generation, payload, deadline, tail):
    """Commit one GEN line and open its RESUME acknowledgement gate.

    At or below a known actual PIPE_BUF, one atomic os.write publishes the
    payload and newline together.  Above it, or when PIPE_BUF is unavailable,
    the payload and newline are separate bounded writes.  That split path rejects early output only when the parent
    observes it before commit; it assumes a cooperative engine and is not a
    security guarantee.
    """
    pump = getattr(q, "_pump", None)
    line_text = payload + "\n"
    pipe_buf = _pipe_buf_size(proc.stdin.fileno()) if pump is not None else None
    if pump is not None and pipe_buf is not None and len(line_text.encode("utf-8")) <= pipe_buf:
        q.write_request(
            generation,
            lambda: None,
            finalizer=lambda: _write_line_direct(
                proc, line_text, deadline, "GEN", tail))
        return
    if pump is not None:
        finalizer = lambda: _write_newline_direct(proc, deadline, "GEN newline", tail, pump)
    else:
        finalizer = lambda: _write_with_timeout(proc, "\n", deadline, "GEN newline", tail)
    q.write_request(
        generation,
        lambda: _write_with_timeout(proc, payload, deadline, "GEN", tail),
        finalizer=finalizer)


def run_engine(exe, args, cwd, env, ids, reps, max_new, log=None,
               startup_timeout=STARTUP_TIMEOUT, gen_timeout=GEN_TIMEOUT, quit_timeout=QUIT_TIMEOUT,
               n_vocab=None):
    _validate_timeouts(startup_timeout, gen_timeout, quit_timeout)
    if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new <= 0:
        raise EngineFailure("max_new must be a positive integer")
    if n_vocab is not None and (isinstance(n_vocab, bool) or not isinstance(n_vocab, int) or n_vocab <= 0):
        raise EngineFailure("n_vocab must be a positive integer")
    token_limit = min(max_new, MAX_STREAM_TOKENS)
    p = None
    tail = None
    q = None
    cleanup_attempted = False
    completion_diagnostics = []
    parse_error_completions = []
    shutdown_started = False
    try:
        p = subprocess.Popen([exe, "--serve", *args], cwd=cwd, env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
                             encoding="utf-8", errors="replace", **_group_kwargs())
        _assign_job(p)       # assign before any other post-Popen setup on Windows
        tail = _stderr_reader(p)
        q = _line_queue(p.stdout, max_items=min(MAX_PROTOCOL_QUEUE_ITEMS, token_limit + 16))
        startup_deadline = time.monotonic() + startup_timeout
        while True:
            line = _get_line(q, startup_deadline, "engine startup", generation=0)
            if line is None:
                raise EngineFailure(f"the engine ended before READY ({_tail_text(tail)})")
            fields = line.split()
            if fields and fields[0] == "READY":
                break
            raise EngineProtocolError(
                f"malformed startup line {line!r}; expected READY", fatal=True)

        def gen(i, k=""):
            deadline = time.monotonic() + gen_timeout
            if not i:
                raise EngineFailure("empty prompt token ids cannot be sent as GEN")
            generation = q.begin_request(p.stdout, prompt_len=len(i))
            payload = f"GEN {token_limit} temperature=0 {k}{','.join(map(str, i))}"
            _write_gen_request(p, q, generation, payload, deadline, tail)
            toks, done, parse_error = [], "", None
            fatal_protocol = False

            def remember_parse_error(message):
                nonlocal parse_error
                if not parse_error:
                    parse_error = message

            while True:
                try:
                    line = _get_line(q, deadline, "generation", generation=generation)
                except EngineTimeout as exc:
                    if parse_error:
                        # Preserve the first active parse error as the primary
                        # cause; route through the fatal cleanup path so the
                        # timeout detail is appended without replacing it.
                        parse_error = f"{parse_error}; then timeout: {exc}"
                        fatal_protocol = True
                        break
                    raise EngineTimeout(f"{exc} ({_tail_text(tail)})") from exc
                except EngineProtocolError as exc:
                    if exc.fatal:
                        if parse_error:
                            # Same preservation for a later fatal record,
                            # reader marker, or overflow: keep the first parse
                            # error primary and append the fatal detail.
                            parse_error = f"{parse_error}; then fatal: {exc}"
                            fatal_protocol = True
                            break
                        raise
                    remember_parse_error(str(exc))
                    break
                if line is None:
                    remember_parse_error("EOF before DONE/ERR")
                    break
                fields = line.split()
                if fields and fields[0] == "T":
                    if len(fields) != 2:
                        remember_parse_error("malformed T line")
                        continue
                    if not fields[1].isascii() or not fields[1].isdigit():
                        remember_parse_error("malformed T token id")
                        continue
                    try:
                        tok = int(fields[1])
                    except (ValueError, OverflowError):
                        remember_parse_error("malformed T token id")
                        continue
                    if len(toks) >= token_limit:
                        remember_parse_error(
                            f"too many streamed tokens (max_new/hard-cap limit {token_limit})")
                        fatal_protocol = True
                        break
                    toks.append(tok)
                elif fields and (fields[0].startswith("DONE") or fields[0].startswith("ERR")):
                    done = line.strip()
                    _, terminal_error = _done_info(done)
                    if terminal_error:
                        # Record the terminal diagnostic (valid ERR text or DONE/
                        # ERR-terminal syntax) before complete_request can raise a
                        # deferred later fatal, so the diagnostic keeps wire order.
                        # Valid DONE terminal accounting is unchanged.
                        if parse_error:
                            if terminal_error not in parse_error:
                                parse_error = f"{parse_error}; {terminal_error}"
                        else:
                            parse_error = terminal_error
                    try:
                        q.complete_request(generation)
                    except EngineProtocolError as exc:
                        if exc.fatal and parse_error:
                            # Keep the first wire/terminal error primary and retain the later fatal.
                            parse_error = f"{parse_error}; then fatal: {exc}"
                            fatal_protocol = True
                        else:
                            raise
                    break
                elif fields and fields[0] in INFORMATIONAL_PREFIXES:
                    informational_error = _informational_error(line)
                    if informational_error is not None:
                        remember_parse_error(f"{informational_error}: {line.strip()!r}")
                    continue                    # validated informational record: ignore
                else:
                    remember_parse_error(
                        f"unknown protocol line {line.strip()!r}" if fields else "blank protocol line")
                    continue
            result = {"tokens": toks, "done": done, "tps": 0.0, "err": False,
                      "prompt_len": len(i), "token_limit": token_limit}
            if n_vocab is not None:
                result["n_vocab"] = n_vocab
            if parse_error:
                result["parse_error"] = parse_error
                parse_error_completions.append(result)
            info, _ = _done_info(done)
            if info:
                dms = info["decode_ms"]
                result["tps"] = round(len(toks) / dms * 1000, 2) if dms else 0.0
            diagnostic = _completion_diagnostic(result)
            if diagnostic:
                completion_diagnostics.append((generation, diagnostic))
            result["err"] = bool(diagnostic)
            return result, fatal_protocol

        out = {k: {"on": [], "ref": None} for k in ids}
        fatal_protocol = False
        fatal_completion = None
        for _ in range(reps):
            for k, i in ids.items():
                result, fatal_protocol = gen(i)
                fatal_completion = result
                out[k]["on"].append(result)
                if fatal_protocol:
                    break
            if fatal_protocol:
                break
        if not fatal_protocol:
            for k, i in ids.items():
                result, fatal_protocol = gen(i, "spec=0 ")
                fatal_completion = result
                out[k]["ref"] = result
                if fatal_protocol:
                    break
        if fatal_protocol:
            # Terminate/reap, drain and classify trailing output, then close
            # the queue.  Preserve both the primary parse error and any
            # trailing diagnostic or drain uncertainty on that exact result.
            cleanup_ok = _terminate(p, tail)
            cleanup_attempted = True
            drained, protocol_diagnostic = _drain_exit_protocol(q)
            q.close()
            if not cleanup_ok:
                primary = (fatal_completion.get("parse_error")
                           if isinstance(fatal_completion, dict) else None)
                if not primary:
                    primary = next((completion.get("parse_error")
                                    for completion in parse_error_completions
                                    if completion.get("parse_error")), None)
                detail = f"; completion parse_error: {primary}" if primary else ""
                raise EngineFailure(
                    f"cleanup incomplete after protocol rejection{detail} ({_tail_text(tail)})")
            trailing = []
            primary = fatal_completion.get("parse_error")
            if protocol_diagnostic:
                recorded = getattr(q, "protocol_error", None)
                duplicate = bool(
                    recorded and primary and recorded in primary
                    and protocol_diagnostic == f"engine shutdown: {recorded}")
                if not duplicate:
                    trailing.append(protocol_diagnostic)
            if not drained:
                trailing.append(
                    "exit diagnostic uncertainty: stdout reader did not finish within "
                    f"{STDERR_DRAIN_TIMEOUT:g}s")
            if trailing:
                detail = "; ".join(trailing)
                fatal_completion["parse_error"] = (
                    f"{primary}; {detail}" if primary else detail)
                fatal_completion["err"] = True
            _write_log(log, tail)
            return out

        shutdown_started = True
        _check_protocol(q, "engine shutdown")
        rc = p.poll() if hasattr(p, "poll") else None
        if rc is not None:
            _mark_leader_reaped(p)       # poll() confirmed the leader exit
            cleanup_ok = _terminate(p, tail)
            cleanup_attempted = True
            drained, protocol_diagnostic = _drain_exit_protocol(q)
            if not cleanup_ok:
                raise EngineFailure(f"cleanup incomplete after engine exit ({_tail_text(tail)})")
            if not drained:
                raise EngineFailure(
                    f"engine exited {rc} before QUIT; exit diagnostic uncertainty: "
                    f"stdout reader did not finish within {STDERR_DRAIN_TIMEOUT:g}s "
                    f"({_tail_text(tail)})")
            if protocol_diagnostic:
                raise EngineProtocolError(
                    f"engine exited {rc} before QUIT with invalid completion output: "
                    f"{protocol_diagnostic} ({_tail_text(tail)})", fatal=True)
            diagnostic = _completion_diagnostics_text(completion_diagnostics)
            if diagnostic:
                raise EngineFailure(
                    f"engine exited {rc} before QUIT with invalid completion output: "
                    f"{diagnostic} ({_tail_text(tail)})")
            if rc != 0:
                raise EngineFailure(f"engine exited {rc} after valid output ({_tail_text(tail)})")
            raise EngineFailure(f"engine ended before QUIT ({_tail_text(tail)})")
        quit_deadline = time.monotonic() + quit_timeout
        _write_with_timeout(p, "QUIT\n", quit_deadline, "QUIT", tail)
        try:
            rc = _wait_with_deadline(p, quit_deadline, "engine exit after QUIT")
            _mark_leader_reaped(p)
        except EngineTimeout as exc:
            raise EngineTimeout(f"engine did not exit after QUIT ({_tail_text(tail)})") from exc
        if not _reap_group(p):
            raise EngineFailure(f"cleanup incomplete after engine exit ({_tail_text(tail)})")
        _close_stdin(p)
        _drain_stderr(tail)
        drained, protocol_diagnostic = _drain_exit_protocol(q)
        if not drained:
            raise EngineFailure(
                f"engine exited {rc} after QUIT; exit diagnostic uncertainty: "
                f"stdout reader did not finish within {STDERR_DRAIN_TIMEOUT:g}s "
                f"({_tail_text(tail)})")
        if protocol_diagnostic:
            raise EngineProtocolError(
                f"engine exited {rc} after QUIT with invalid completion output: "
                f"{protocol_diagnostic} ({_tail_text(tail)})", fatal=True)
        _check_protocol(q, "engine shutdown")
        if rc != 0:
            diagnostic = _completion_diagnostics_text(completion_diagnostics)
            if diagnostic:
                raise EngineFailure(
                    f"engine exited {rc} with invalid completion output: "
                    f"{diagnostic} ({_tail_text(tail)})")
            raise EngineFailure(f"engine exited {rc} after valid output ({_tail_text(tail)})")
        q.close()
        _overflow_error(q, "engine shutdown")
        if not _close_job(p):
            raise EngineFailure("Windows job handle cleanup failed")
        p._cleaned_up = True
        p._cleanup_error = None
        _write_log(log, tail)
        return out
    except BaseException as exc:
        cleanup_error = None
        cleanup_ok = False
        if p is not None and not cleanup_attempted:
            try:
                cleanup_ok = _terminate(p, tail)
            except BaseException as cleanup_exc:
                cleanup_error = cleanup_exc
                try:
                    cleanup_ok = _terminate(p, tail)
                except BaseException as retry_exc:
                    if hasattr(exc, "add_note"):
                        exc.add_note(f"cleanup retry failed: {retry_exc}")
        elif p is not None and getattr(p, "_cleaned_up", False):
            cleanup_ok = True
        stdout_drained = True
        protocol_diagnostic = None
        if q is not None and not getattr(q, "closed", False):
            try:
                if p is not None and (cleanup_ok or _confirm_leader_reaped(p)):
                    stdout_drained, protocol_diagnostic = _drain_exit_protocol(q)
                else:
                    stdout_drained = False
            except BaseException as drain_exc:
                stdout_drained = False
                if cleanup_error is None:
                    cleanup_error = drain_exc
            finally:
                try:
                    q.close()
                except BaseException as close_exc:
                    if cleanup_error is None:
                        cleanup_error = close_exc
        cleanup_problems = []
        if cleanup_error is not None:
            cleanup_problems.append(f"cleanup raised {type(cleanup_error).__name__}: {cleanup_error}")
        if p is not None and not cleanup_ok:
            cleanup_problems.append(getattr(p, "_cleanup_error", None) or "cleanup incomplete")
        cleanup_problem = " | ".join(cleanup_problems)
        if isinstance(exc, (EngineTimeout, EngineFailure)):
            message = str(exc)
            if shutdown_started and parse_error_completions:
                primary = next(
                    (str(completion["parse_error"]) for completion in parse_error_completions
                     if completion.get("parse_error")), None)
                if primary and not message.startswith(primary):
                    # Shutdown output is later than the recorded completion error.
                    message = f"{primary}; then fatal: {message}"
            if not stdout_drained:
                message = message.replace("after valid output", "with uncertain output classification")
                if "exit diagnostic uncertainty" not in message:
                    message = (f"{message} (exit diagnostic uncertainty: stdout reader did not "
                               f"finish within {STDERR_DRAIN_TIMEOUT:g}s)")
            if protocol_diagnostic:
                message = message.replace("after valid output", "after invalid completion output")
                if protocol_diagnostic not in message:
                    message = f"{message} (protocol diagnostic: {protocol_diagnostic})"
            diagnostic = _completion_diagnostics_text(completion_diagnostics)
            if diagnostic:
                message = message.replace("after valid output", "after invalid completion output")
                if diagnostic not in message:
                    message = f"{message} (completion diagnostics: {diagnostic})"
            exc.args = (message,)
            detail = _tail_text(tail)
            if cleanup_problem:
                detail = f"{cleanup_problem} | {detail}" if detail else cleanup_problem
            if detail and detail not in str(exc):
                exc.args = (f"{exc} ({detail})",)
        elif cleanup_problem and hasattr(exc, "add_note"):
            exc.add_note(cleanup_problem)
        try:
            _write_log(log, tail)
        except BaseException as log_exc:
            if hasattr(exc, "add_note"):
                exc.add_note(f"log write failed: {log_exc}")
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--exe")
    ap.add_argument("--mtp", help="the draft layer's directory (STRATA_Q4X_MTP)")
    ap.add_argument("--dflash", help="the DFlash 2 drafter GGUF (STRATA_Q4X_DFLASH)")
    ap.add_argument("--no-none", action="store_true", help="skip the no-drafter engine")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--startup-timeout", type=float, default=STARTUP_TIMEOUT,
                    help=f"seconds allowed for the engine READY handshake (<= {MAX_TIMEOUT_SECONDS:g})")
    ap.add_argument("--gen-timeout", type=float, default=GEN_TIMEOUT,
                    help=f"seconds shared by each GEN write and its response (<= {MAX_TIMEOUT_SECONDS:g})")
    ap.add_argument("--quit-timeout", type=float, default=QUIT_TIMEOUT,
                    help=f"seconds shared by the QUIT write and leader exit (<= {MAX_TIMEOUT_SECONDS:g})")
    ap.add_argument("--prompts", default=",".join(PROMPTS), help="names from the built-in set, or ids:<file>")
    ap.add_argument("--no-det", action="store_true", help="the normal (timing-driven) mode, no STRATA_DETERMINISTIC")
    ap.add_argument("--log-dir", default=None, help="directory for engine logs; default writes no log files")
    ap.add_argument("--out")
    a = ap.parse_args()
    prompt_keys = [k for k in a.prompts.split(",") if k]
    if a.max_new <= 0:
        print("no meaningful comparisons: --max-new must be positive", file=sys.stderr)
        return 1
    try:
        _validate_timeouts(a.startup_timeout, a.gen_timeout, a.quit_timeout)
    except (EngineFailure, OverflowError, ValueError) as exc:
        print(f"no meaningful comparisons: {exc}", file=sys.stderr)
        return 1
    if a.reps <= 0:
        print("no meaningful comparisons: --reps must be positive", file=sys.stderr)
        return 1
    if not prompt_keys:
        print("no meaningful comparisons: zero prompts", file=sys.stderr)
        return 1
    cfg = json.loads(Path(a.config).read_text())
    tdir = Path(cfg["tokenizer"])
    tok = ST.Tokenizer.from_dir(tdir)
    tpl = ChatTemplate(tdir / "chat_template.jinja")
    ids = {}
    for k in prompt_keys:
        if k.startswith("ids:"):
            ids[Path(k[4:]).stem] = [int(x) for x in Path(k[4:]).read_text().replace(",", " ").split()]
        else:
            ids[k] = tok.encode(tpl.render([{"role": "user", "content": PROMPTS[k]}], enable_thinking=False),
                                parse_special=True)
    if any(not prompt_ids for prompt_ids in ids.values()):
        print("no meaningful comparisons: empty prompt token ids", file=sys.stderr)
        return 1
    base = dict(os.environ)
    base.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    for k in ("STRATA_Q4X_MTP", "STRATA_Q4X_DFLASH", "STRATA_GLM_NO_MTP"):
        base.pop(k, None)
    if cfg.get("lib_dirs"):
        base["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [base.get("LD_LIBRARY_PATH", "")])
    base.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, cfg.get("gpu", [0]))))
    if not a.no_det:
        base["STRATA_DETERMINISTIC"] = "1"
    modes = [] if a.no_none else [("none", {})]
    if a.mtp:
        modes.append(("mtp", {"STRATA_Q4X_MTP": a.mtp}))
    if a.dflash:
        modes.append(("dflash", {"STRATA_Q4X_DFLASH": a.dflash}))
    if not ids:
        print("no meaningful comparisons: zero prompts", file=sys.stderr)
        return 1
    if not modes:
        print("no meaningful comparisons: zero modes", file=sys.stderr)
        return 1
    res = {}
    log_root = Path(a.log_dir) if a.log_dir else None
    if log_root is not None:
        log_root.mkdir(parents=True, exist_ok=True)
    for name, extra in modes:
        log = str(log_root / f"spec-exact-{name}.engine.log") if log_root is not None else None
        try:
            res[name] = run_engine(a.exe or cfg["exe"], cfg["args"], cfg.get("cwd"), dict(base, **extra),
                                   ids, a.reps, a.max_new, log, startup_timeout=a.startup_timeout,
                                   gen_timeout=a.gen_timeout, quit_timeout=a.quit_timeout,
                                   n_vocab=len(tok.tokens))
        except (EngineTimeout, EngineFailure) as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            return 1
    bad = 0
    comparisons = 0
    first_name = modes[0][0]

    def result_for(name, k):
        mode = res.get(name)
        return mode.get(k) if isinstance(mode, dict) else None

    def reference_for(name, k):
        result = result_for(name, k)
        return result.get("ref") if isinstance(result, dict) else None

    def number(value):
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return value if math.isfinite(value) else 0.0

    ref0 = {k: reference_for(first_name, k) for k in ids}
    for name, _ in modes:
        for k in ids:
            result = result_for(name, k)
            ref = result.get("ref") if isinstance(result, dict) else None
            on = result.get("on") if isinstance(result, dict) else None
            notes = []
            if not isinstance(on, (list, tuple)) or not on:
                bad += 1
                notes.append("no candidate completions")
                on = on if isinstance(on, (list, tuple)) else []
            ref_error = completion_error(ref)
            if ref_error:
                bad += 1
                notes.append(f"reference INVALID {ref_error}")
            for n, candidate in enumerate(on):
                if candidate is not None and ref is not None:
                    comparisons += 1
                j, error = compare_completions(candidate, ref)
                if error:
                    bad += 1
                    notes.append(f"rep {n}: INVALID {error}")
                elif j is not None:
                    bad += 1
                    notes.append(f"rep {n}: DIFF at {j}")
            if name != first_name:
                other = ref0.get(k)
                if ref is not None and other is not None:
                    comparisons += 1
                j, error = compare_completions(ref, other)
                if error:
                    bad += 1
                    notes.append(f"spec=0 INVALID {error}")
                elif j is not None:
                    bad += 1
                    notes.append(f"spec=0 parts from {first_name}'s at {j}")
            tps = sorted(number(candidate.get("tps", 0.0)) for candidate in on if isinstance(candidate, dict))
            median = tps[len(tps) // 2] if tps else 0.0
            ref_tps = number(ref.get("tps", 0.0)) if isinstance(ref, dict) else 0.0
            ref_tokens = ref.get("tokens", []) if isinstance(ref, dict) else []
            n_tokens = len(ref_tokens) if isinstance(ref_tokens, (list, tuple)) else 0
            print(f"{name:6s} {k[:12]:12s} n={n_tokens:4d}  {median:7.2f} tok/s (spec=0 {ref_tps:.2f})"
                  f"  {'same' if not notes else '; '.join(notes)}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res))
    if not comparisons:
        print("no meaningful comparisons (zero modes/reps/prompts or one-sided diagnostics)")
        return 1
    print("all answers equal the token path's" if bad == 0 else f"{bad} answers differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
