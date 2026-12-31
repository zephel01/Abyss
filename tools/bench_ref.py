#!/usr/bin/env python3
"""tools/bench_ref.py - the quality check's reference for one model: ./abyss.sh --bench scores the same tokens
on another PC and compares (KL) its log-probs with these.

    .venv/bin/python tools/bench_ref.py <config.json> [--tokens 512] [--k 32] [--check] [--variant <tag>] [--beta] [--timeout SECONDS]

Runs the config's engine on a known-good PC in the score mode (STRATA_GLM_SCORE, teacher-forced through the one-token
decode path), keeps each position's top-k log-probs and writes bench/ref/<model>.json (the token ids, the GGUF set's
size, the score) and bench/ref/<model>.topk (the engine's STRATA_GLM_SCORE_TOPK format: int32 k, then per scored
position k int32 ids, best first, and their k float32 log-probs).  <model> is the GGUF set's name without its shard
suffix (abyss.model_key), so a copy with other files - another quant - finds no reference.  --variant <tag> writes
bench/ref/<model>.<tag>.json / .topk instead, for a second copy under the same name (an overlay of the stock files):
the check picks the reference whose GGUF size matches.  --check scores once more
against the temporary new top-k reference before publication and requires a complete
vs-ref comparison with the expected token count.  KL is an informational comparison;
no automatic KL threshold is applied.  A failed run, missing comparison, or wrong
count removes the temporaries and, once rollback is confirmed, leaves either no new
reference or the previous .json/.topk pair; a rollback that cannot be confirmed can
leave a mixed pair and is reported by path.  --beta marks the model's support as beta:
--bench then asks for the report whatever the numbers.  --timeout bounds each scoring run and must be
finite, positive, and <= 86400 seconds.  --tokens and --k must be positive integers.
Scoring dumps are size-capped (1 GiB), aligned to float32 and matched exactly to the
tokenizer's vocabulary and scored-position count before use.  Scoring stdout is classified
through EOF before use: ERR, unterminated/over-long lines, duplicate SCORE, and non-INFO/NOTE
post-SCORE records are protocol errors.  Reference publication backs up and rolls back the
.json/.topk pair on failure; backup cleanup follows successful publication or confirmed rollback,
while rollback failures preserve and report surviving backups and name every destination whose new
file is still live.  The two renames are not atomic for concurrent readers, so no pair-atomic
replacement is claimed.

The text is the start of README.md and README.ja.md, English then Japanese; its token ids are stored, so later edits
of the READMEs do not change a reference."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

MAX_TIMEOUT_SECONDS = 86400.0  # practical upper bound for the public scoring timeout
MAX_WAIT_SECONDS = 60.0       # cap each primitive wait; the absolute deadline still applies
SCORE_TERM_TIMEOUT = 2.0
SCORE_KILL_TIMEOUT = 5.0
SCORE_DRAIN_TIMEOUT = 0.5
SCORE_STDERR_TAIL_LINES = 5
SCORE_STDERR_TAIL_CHARS = 200
SCORE_MAX_LINE = 1 << 20        # 1 MB: no legitimate SCORE/stderr line approaches this
SCORE_CANDIDATE_BYTES = SCORE_MAX_LINE
SCORE_OUTPUT_TAIL_LINES = 128
SCORE_OUTPUT_TAIL_BYTES = 32768
SCORE_OUTPUT_ITEM_BYTES = 4096
SCORE_INFORMATIONAL_PREFIXES = ("INFO", "NOTE")  # free-form records allowed around SCORE
# A dump is n_positions * n_vocab float32 values.  Refuse absurd or hostile
# files before numpy allocates/reads them; normal reference runs are far below
# this 1 GiB practical ceiling.
SCORE_DUMP_MAX_BYTES = 1 << 30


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
    """Assign immediately after Popen; return None when fallback is needed."""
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

    Detached POSIX descendants are out of scope.  Without a Windows job, a
    post-reap taskkill cannot reliably find descendants, so failure is reported.
    """
    ok = _signal_tree(proc, kill=True, leader_gone=True)
    if ok:
        try:
            proc._containment_done = True
        except Exception:
            return False
    return ok


def _terminate(proc):
    """Return True only after leader reap and contained-descendant cleanup.

    Both waits are bounded.  TimeoutExpired, OverflowError, and group/job
    failures leave _cleaned_up clear so the caller can retry.  Detached POSIX
    descendants are out of scope.
    """
    if getattr(proc, "_cleaned_up", False):
        return True
    leader_gone = _confirm_leader_reaped(proc)
    if (os.name == "nt" and leader_gone
            and getattr(proc, "_containment_done", False)
            and getattr(proc, "_job_handle", None) is None):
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
                proc.wait(timeout=SCORE_TERM_TIMEOUT)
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
                proc.wait(timeout=SCORE_KILL_TIMEOUT)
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


def _terminate_tree(proc):
    """Compatibility name for the bounded, status-returning cleanup operation."""
    return _terminate(proc)


def _bounded_lines(stream, cap):
    """Yield (line, error), bounding pipe reads by bytes before decoding.

    The cap is enforced on the UTF-8 byte length of every line, so multi-byte
    characters cannot bypass the bound: a line within the character cap but
    over the byte cap is still rejected as over-long.  Binary streams are read
    with a byte-bounded readline; text streams are encoded to bytes before the
    same check.  Lines are decoded to str only after the byte bound is enforced,
    and classification in _ScoreOutput.add() therefore always sees byte-bounded
    input.  An over-long prefix is retained for the diagnostic.
    """
    readline = getattr(stream, "readline", None)

    def _to_bytes(line):
        return line.encode("utf-8", "replace") if isinstance(line, str) else line

    def _to_str(raw):
        return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw

    if readline is None:
        for line in stream:
            raw = _to_bytes(line)
            if len(raw) > cap:
                yield _to_str(raw[:cap]), "too long"
            elif raw and not raw.endswith(b"\n"):
                yield _to_str(raw), "unterminated"
                return
            else:
                yield _to_str(raw), None
        return
    while True:
        line = readline(cap + 1)
        if not line:
            return
        raw = _to_bytes(line)
        if len(raw) > cap:
            prefix = raw[:cap]
            while raw and not raw.endswith(b"\n"):
                line = readline(cap + 1)
                raw = _to_bytes(line)
            yield _to_str(prefix), "too long"
            continue
        if raw.endswith(b"\n"):
            yield _to_str(raw), None
            continue
        yield _to_str(raw), "unterminated"
        return


def _close_pipe(stream):
    """Close a pipe on a daemon thread with a bounded join."""
    if stream is None:
        return

    def closer():
        try:
            stream.close()
        except Exception:
            pass

    thread = threading.Thread(target=closer, daemon=True)
    thread.start()
    thread.join(timeout=1.0)


class _ScoreOutput:
    """Retain a bounded diagnostic tail and validate the complete SCORE stream.

    ERR, unterminated or over-long output, additional SCORE candidates, and
    unsolicited post-SCORE records are protocol errors recorded before
    publication.  Only free-form INFO/NOTE records may follow SCORE.  Bounded
    pre-SCORE diagnostics remain available for the no-SCORE diagnostic path.

    Records are classified by their first parsed wire field, not by raw
    startswith, so a SCORE-shaped line with leading whitespace is still
    treated as a SCORE candidate and fails closed as malformed or duplicate
    rather than hiding as a pre-SCORE diagnostic.  All retained entries are
    kept in a single stream-ordered deque so text() preserves the original
    wire ordering instead of reordering the candidate ahead of earlier
    diagnostics.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._entries = deque()          # (data, is_candidate) in stream order
        self._tail_bytes = 0             # bytes of non-candidate entries only
        self._candidate_bytes = 0
        self._candidate = None
        self.candidate_seen = False
        self.protocol_error = None

    def _add_tail_locked(self, data):
        if len(data) > SCORE_OUTPUT_ITEM_BYTES:
            marker = b"<truncated>"
            ending = data.endswith(b"\n")
            keep = SCORE_OUTPUT_ITEM_BYTES - len(marker) - int(ending)
            data = data[:keep] + marker + (b"\n" if ending else b"")
        while True:
            non_candidate = [i for i, (_, is_c) in enumerate(self._entries) if not is_c]
            if (len(non_candidate) < SCORE_OUTPUT_TAIL_LINES
                    and self._tail_bytes + len(data) <= SCORE_OUTPUT_TAIL_BYTES):
                break
            if not non_candidate:
                break                    # only the pinned candidate remains
            oldest = non_candidate[0]
            self._tail_bytes -= len(self._entries[oldest][0])
            del self._entries[oldest]
        self._entries.append((data, False))
        self._tail_bytes += len(data)

    @staticmethod
    def _is_score_shaped(line, fields):
        """Classify by the first parsed wire field, tolerating leading space."""
        return bool(fields and fields[0] == "SCORE")

    def add(self, line, error):
        with self._lock:
            if self.protocol_error is not None:
                return                       # preserve the first complete-stream diagnostic
            if error == "too long":
                fields = line.split() if line else []
                if self._is_score_shaped(line, fields):
                    if not self.candidate_seen:
                        self.candidate_seen = True
                        self.protocol_error = "over-long SCORE line"
                    else:
                        self.protocol_error = "additional over-long SCORE candidate after the first"
                else:
                    self.protocol_error = "over-long scoring output line"
                self._add_tail_locked(b"<over-long line dropped>\n")
                return
            if line is None:
                return
            data = line.encode("utf-8", "replace")
            fields = line.split()
            is_score = self._is_score_shaped(line, fields)
            if error == "unterminated":
                if is_score:
                    if self.candidate_seen:
                        self.protocol_error = "additional unterminated SCORE candidate after the first"
                    else:
                        self.candidate_seen = True
                        self.protocol_error = "unterminated SCORE line"
                elif fields and fields[0] == "ERR":
                    self.protocol_error = f"unterminated ERR scoring record: {line.strip()}"
                else:
                    self.protocol_error = f"unterminated final scoring output line: {line.strip()!r}"
                self._add_tail_locked(data)
                return
            if is_score:
                if self.candidate_seen:
                    self.protocol_error = "additional complete SCORE candidate after the first"
                    self._add_tail_locked(b"<additional candidate line dropped>\n")
                    return
                self.candidate_seen = True
                if len(data) > SCORE_CANDIDATE_BYTES:
                    self.protocol_error = "SCORE line exceeds the retained-byte cap"
                    self._add_tail_locked(b"<over-long SCORE candidate dropped>\n")
                else:
                    self._candidate = data
                    self._candidate_bytes = len(data)
                    self._entries.append((data, True))
                return
            if fields and fields[0] == "ERR":
                detail = line.strip()[4:].strip()
                self.protocol_error = "ERR scoring record" + (f": {detail}" if detail else "")
                self._add_tail_locked(data)
                return
            if (self.candidate_seen
                    and not (fields and fields[0] in SCORE_INFORMATIONAL_PREFIXES)):
                self.protocol_error = f"unsolicited output after SCORE: {line.strip()!r}"
                self._add_tail_locked(data)
                return
            self._add_tail_locked(data)

    @property
    def retained_bytes(self):
        with self._lock:
            return self._tail_bytes + self._candidate_bytes

    def text(self):
        with self._lock:
            data = b"".join(entry for entry, _ in self._entries)
        return data.decode("utf-8", "replace")


class _ScoreStderrTail:
    """A bounded stderr tail whose snapshots exclude concurrent deque mutation."""

    def __init__(self):
        self._lock = threading.Lock()
        self._lines = deque(maxlen=SCORE_STDERR_TAIL_LINES)

    def append(self, line):
        with self._lock:
            self._lines.append(line)

    def snapshot(self):
        with self._lock:
            return list(self._lines)


class _ScoreReaderState:
    """Record clean EOF separately from a reader exception or early return."""

    def __init__(self):
        self._lock = threading.Lock()
        self._eof = False
        self._error = None

    def finish(self, error=None):
        with self._lock:
            if error is None:
                self._eof = True
            elif self._error is None:
                self._error = str(error)[:200]

    def snapshot(self):
        with self._lock:
            return self._eof, self._error


def _validate_timeout(timeout):
    valid = False
    if not isinstance(timeout, bool) and isinstance(timeout, (int, float)):
        try:
            valid = math.isfinite(timeout) and timeout > 0 and timeout <= MAX_TIMEOUT_SECONDS
        except (OverflowError, TypeError, ValueError):
            valid = False
    if not valid:
        raise ValueError(
            f"timeout must be finite, positive, and <= {MAX_TIMEOUT_SECONDS:g} seconds")
    return float(timeout)


def _remaining(deadline, argv, timeout):
    try:
        remaining = deadline - time.monotonic()
        if not math.isfinite(remaining):
            raise OverflowError
    except (OverflowError, TypeError, ValueError):
        raise subprocess.TimeoutExpired(argv, timeout) from None
    if remaining <= 0:
        raise subprocess.TimeoutExpired(argv, timeout)
    return remaining


def _wait_with_deadline(proc, deadline, argv, timeout):
    """Wait in bounded slices while preserving the absolute scoring deadline."""
    while True:
        remaining = _remaining(deadline, argv, timeout)
        wait_timeout = min(remaining, MAX_WAIT_SECONDS)
        try:
            return proc.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            if wait_timeout >= remaining:
                raise subprocess.TimeoutExpired(argv, timeout) from None
            continue
        except OverflowError:
            raise subprocess.TimeoutExpired(argv, timeout) from None


def _finish_score_readers(proc, threads, out_state, err_state):
    """Fail closed unless both readers finish and confirm EOF after pipe close."""
    problems = []
    for thread in threads:
        try:
            thread.join(timeout=SCORE_DRAIN_TIMEOUT)
        except Exception as exc:
            problems.append(f"initial reader join failed: {type(exc).__name__}: {exc}")
    _close_pipe(proc.stdout)
    _close_pipe(proc.stderr)
    for thread in threads:
        try:
            thread.join(timeout=SCORE_DRAIN_TIMEOUT)
        except Exception as exc:
            problems.append(f"final reader join failed: {type(exc).__name__}: {exc}")
    readers = zip(("stdout", "stderr"), threads, (out_state, err_state))
    for name, thread, state in readers:
        try:
            alive = thread.is_alive()
        except Exception as exc:
            problems.append(f"{name} reader liveness check failed: {type(exc).__name__}: {exc}")
            continue
        if alive:
            problems.append(
                f"{name} reader remained alive after the final post-close join "
                f"({SCORE_DRAIN_TIMEOUT:g}s bound)")
            continue
        eof, error = state.snapshot()
        if error is not None:
            problems.append(f"{name} reader failed before confirming EOF: {error}")
        elif not eof:
            problems.append(f"{name} reader did not confirm EOF")
    if problems:
        raise RuntimeError("scoring output classification uncertain: " + "; ".join(problems))


def run_score(argv, env, cwd, timeout):
    """Return (returncode, bounded stdout text, bounded stderr tail lines).

    The timeout covers setup and the leader wait and must be finite, positive, and
    no greater than MAX_TIMEOUT_SECONDS.  Every post-Popen operation is protected
    against BaseException.  Cleanup covers the leader and descendants still in its
    saved POSIX group or Windows job; detached POSIX descendants are explicitly out
    of scope.  TimeoutExpired is re-raised after bounded cleanup.
    """
    timeout = _validate_timeout(timeout)
    proc = None
    threads = []
    cleanup_attempted = False
    output = _ScoreOutput()
    err_tail = _ScoreStderrTail()
    out_state = _ScoreReaderState()
    err_state = _ScoreReaderState()
    deadline = time.monotonic() + timeout
    try:
        proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                **_group_kwargs())
        _assign_job(proc)       # first post-Popen operation: contain descendants immediately

        def read_out():
            try:
                for line, error in _bounded_lines(proc.stdout, SCORE_MAX_LINE):
                    output.add(line, error)
                # Generator exhaustion includes _bounded_lines' return after an
                # unterminated final line; only then is EOF confirmed.
                out_state.finish()
            except Exception as exc:
                out_state.finish(f"{type(exc).__name__}: {exc}")

        def read_err():
            try:
                for line, error in _bounded_lines(proc.stderr, SCORE_MAX_LINE):
                    if error == "too long":
                        err_tail.append("<over-long stderr line truncated>")
                        continue
                    if line is not None:
                        err_tail.append(line.rstrip()[:SCORE_STDERR_TAIL_CHARS])
                err_state.finish()               # bounded-line generator exhausted at EOF
            except Exception as exc:
                err_state.finish(f"{type(exc).__name__}: {exc}")

        for target in (read_out, read_err):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            threads.append(thread)
        rc = _wait_with_deadline(proc, deadline, argv, timeout)
        _mark_leader_reaped(proc)
        if not _reap_group(proc):
            if not _terminate_tree(proc):
                cleanup_attempted = True
                raise RuntimeError(getattr(proc, "_cleanup_error", None)
                                   or "scoring cleanup incomplete after engine exit")
        _finish_score_readers(proc, threads, out_state, err_state)
        if not _close_job(proc):
            raise RuntimeError("Windows job handle cleanup failed")
        proc._cleaned_up = True
        proc._cleanup_error = None
        if output.protocol_error:
            raise RuntimeError(output.protocol_error)
        return rc, output.text(), err_tail.snapshot()
    except BaseException as exc:
        cleanup_error = None
        cleanup_ok = False
        if proc is not None and not cleanup_attempted:
            try:
                cleanup_ok = _terminate_tree(proc)
            except BaseException as cleanup_exc:
                cleanup_error = cleanup_exc
                try:
                    cleanup_ok = _terminate_tree(proc)
                except BaseException as retry_exc:
                    if hasattr(exc, "add_note"):
                        exc.add_note(f"cleanup retry failed: {retry_exc}")
        elif proc is not None and getattr(proc, "_cleaned_up", False):
            cleanup_ok = True
        for thread in threads:
            try:
                thread.join(timeout=SCORE_DRAIN_TIMEOUT)
            except BaseException as join_exc:
                if cleanup_error is None:
                    cleanup_error = join_exc
        if proc is not None:
            for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
                try:
                    _close_pipe(stream)
                except BaseException as close_exc:
                    if cleanup_error is None:
                        cleanup_error = close_exc
        cleanup_problems = []
        if cleanup_error is not None:
            cleanup_problems.append(f"cleanup raised {type(cleanup_error).__name__}: {cleanup_error}")
        if proc is not None and not cleanup_ok:
            cleanup_problems.append(getattr(proc, "_cleanup_error", None) or "cleanup incomplete")
        cleanup_problem = " | ".join(cleanup_problems)
        if cleanup_problem:
            if hasattr(exc, "add_note"):
                exc.add_note(cleanup_problem)
            else:
                exc.args = (f"{exc} ({cleanup_problem})",)
        raise


class ScoreError(RuntimeError):
    """A controlled scoring-protocol diagnostic."""


class ReferencePublicationError(RuntimeError):
    """A controlled reference-publication or rollback diagnostic.

    published means the message already states the on-disk outcome (new files
    live, possibly live after an interrupt with a failed rollback, or the pair
    published) and must not be prefixed with a generic "could not publish
    references", which would misdescribe a mixed, uncertain, or fully published
    pair left behind by a failed cleanup or rollback.
    """

    def __init__(self, message, *, published=False):
        super().__init__(message)
        self.published = published


_SCORE_NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_SCORE_COMPARISON = (
    rf"KL (?P<kl>{_SCORE_NUMBER}) \(max (?P<max_kl>{_SCORE_NUMBER})\), "
    rf"same top token (?P<same_top>{_SCORE_NUMBER})%")
_SCORE_REF_COMPARISON = (
    rf"KL (?P<ref_kl>{_SCORE_NUMBER}) \(max (?P<ref_max_kl>{_SCORE_NUMBER})\), "
    rf"same top token (?P<ref_same_top>{_SCORE_NUMBER})%")
_SCORE_RE = re.compile(
    rf"SCORE (?P<tokens>[0-9]+) tokens: nll (?P<nll>{_SCORE_NUMBER}) "
    rf"(?:ppl (?P<ppl>{_SCORE_NUMBER}) )?top1 (?P<top1>{_SCORE_NUMBER})%"
    rf"(?: (?:{_SCORE_COMPARISON}|\| vs ref: {_SCORE_REF_COMPARISON}))?"
    rf"(?: \| (?P<ms_token>{_SCORE_NUMBER}) ms/token "
    rf"\(token path (?P<token_path>{_SCORE_NUMBER})\) "
    rf"\| cpu lane (?P<cpu_experts>[0-9]+) experts, "
    rf"vram hit (?P<vram_hit>{_SCORE_NUMBER})%)?")


def _parse_score(line):
    """Validate the complete SCORE line and every numeric field before use."""
    match = _SCORE_RE.fullmatch(line) if isinstance(line, str) else None
    if match is None:
        raise ScoreError(
            "malformed SCORE line; expected 'SCORE N tokens: nll X [ppl Y] top1 Z% ...'")
    try:
        tokens = int(match.group("tokens"))
        cpu_experts = (int(match.group("cpu_experts"))
                       if match.group("cpu_experts") is not None else None)
        values = {
            name: float(raw)
            for name, raw in match.groupdict().items()
            if raw is not None and name not in ("tokens", "cpu_experts")
        }
    except (ValueError, OverflowError):
        raise ScoreError("malformed SCORE numeric field") from None
    if tokens <= 0:
        raise ScoreError("SCORE token count must be positive")
    if cpu_experts is not None and cpu_experts < 0:
        raise ScoreError("SCORE cpu lane expert count must be nonnegative")
    for name, value in values.items():
        if not math.isfinite(value):
            raise ScoreError(f"SCORE {name} value must be finite")
    for name in ("nll", "kl", "max_kl", "ref_kl", "ref_max_kl",
                 "ms_token", "token_path"):
        if name in values and values[name] < 0:
            raise ScoreError(f"SCORE {name} must be nonnegative")
    if "ppl" in values and values["ppl"] <= 0:
        raise ScoreError("SCORE ppl must be positive")
    for name in ("top1", "same_top", "ref_same_top", "vram_hit"):
        if name in values and not 0 <= values[name] <= 100:
            raise ScoreError(f"SCORE {name} percentage must be between 0 and 100")
    parsed = {"tokens": tokens, "nll": values["nll"], "top1": values["top1"]}
    if "ref_kl" in values:
        # The full regular expression also requires ref_max_kl and ref_same_top;
        # retaining ref_kl records that a complete vs-ref comparison was present.
        parsed["ref_kl"] = values["ref_kl"]
    return parsed


def _positive_int(text):
    """argparse type for positive integer options (--tokens and --k)."""
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer: {text!r}")
    return value


def _load_score_dump(dump, n, k, n_vocab, np):
    """Return an exact (n, n_vocab) float32 dump or raise a controlled ScoreError."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ScoreError("SCORE token count must be positive")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ScoreError("--k must be a positive integer")
    if isinstance(n_vocab, bool) or not isinstance(n_vocab, int) or n_vocab <= 0:
        raise ScoreError("tokenizer vocabulary size must be a positive integer")
    if k > n_vocab:
        raise ScoreError(f"--k {k} exceeds tokenizer vocabulary size {n_vocab}")
    try:
        size = dump.stat().st_size
    except OSError as exc:
        raise ScoreError(f"could not read scoring dump: {exc}") from None
    if size <= 0:
        raise ScoreError("the scoring dump is empty")
    if size > SCORE_DUMP_MAX_BYTES:
        raise ScoreError(
            f"the scoring dump is {size} bytes, exceeding the {SCORE_DUMP_MAX_BYTES}-byte cap")
    if size % 4:
        raise ScoreError(f"the scoring dump size {size} is not a positive multiple of 4 bytes")
    if size % (n * 4):
        raise ScoreError(f"the dump holds {size // 4} floats, not a multiple of {n} positions")
    width = size // (n * 4)       # diagnostic only; acceptance uses n_vocab below
    expected_values = n * n_vocab
    expected_bytes = expected_values * 4
    if size != expected_bytes:
        if width < k:
            raise ScoreError(f"the dump holds {width} values per position, fewer than --k {k}")
        raise ScoreError(
            f"the dump holds {width} values per position, not tokenizer vocabulary size "
            f"{n_vocab}; expected exactly {n}x{n_vocab} float32 ({expected_bytes} bytes)")
    try:
        lp = np.fromfile(dump, dtype=np.float32, count=expected_values)
    except (OSError, ValueError, TypeError) as exc:
        raise ScoreError(f"could not read scoring dump: {exc}") from None
    if lp.size != expected_values or lp.nbytes != expected_bytes or expected_bytes != size:
        raise ScoreError(
            f"the scoring dump shape is not exactly {n}x{n_vocab} float32 "
            f"({expected_bytes} bytes): got {lp.size} values and {lp.nbytes} bytes")
    if not np.isfinite(lp).all():
        raise ScoreError("the scoring dump holds non-finite (NaN/Inf) log-probs")
    return lp.reshape(n, n_vocab)


def _unlink_checked(path, problems, label):
    """Unlink path, recording a diagnostic on failure instead of staying silent.

    Returns True when the path is gone (either unlinked or already missing).
    Every surviving path is reported through problems so cleanup failures are
    visible to the operator rather than silently leaving backups behind.
    """
    if path is None:
        return True
    path = Path(path)
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return True
    except OSError as exc:
        problems.append(f"{label} {path}: {type(exc).__name__}: {exc}")
        return False


def _append_cleanup_problems(exc, problems):
    """Append every checked-cleanup failure to an exception without replacing its type."""
    if not problems:
        return exc
    detail = "cleanup failures: " + "; ".join(problems)
    if detail in str(exc):
        return exc
    if isinstance(exc, SystemExit):
        exc.code = f"{exc.code}; {detail}"
    else:
        exc.args = (f"{exc}; {detail}" if str(exc) else detail,)
    return exc


def _restore_backup(backup, destination):
    """Restore saved bytes and return only after an atomic replace confirms it.

    The copy fallback never opens the live destination for writing: it copies
    to a same-directory temporary and atomically replaces the destination.
    Existence of either path is never treated as proof of restoration.
    """
    backup, destination = Path(backup), Path(destination)
    try:
        os.replace(backup, destination)
        return
    except BaseException as replace_exc:
        temporary = None
        fallback_exc = None
        try:
            fd, name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".rollback", dir=destination.parent)
            temporary = Path(name)
            os.close(fd)
            shutil.copyfile(backup, temporary)
            os.replace(temporary, destination)
        except BaseException as exc:
            fallback_exc = exc
        cleanup_problems = []
        _unlink_checked(temporary, cleanup_problems, "rollback cleanup failed for")
        if fallback_exc is not None:
            error = RuntimeError(
                f"restore rename failed ({type(replace_exc).__name__}: {replace_exc}); "
                f"copy fallback failed ({type(fallback_exc).__name__}: {fallback_exc})")
            _append_cleanup_problems(error, cleanup_problems)
            raise error from fallback_exc
        if cleanup_problems:
            error = ReferencePublicationError(
                f"restore rename failed ({type(replace_exc).__name__}: {replace_exc}); "
                "copy fallback succeeded but rollback cleanup failed")
            _append_cleanup_problems(error, cleanup_problems)
            raise error from replace_exc


def _publish_reference_pair(topk_tmp, json_tmp, topk, ref_path):
    """Publish a .topk/.json pair with explicit, backup-preserving rollback.

    Existing destinations are copied to same-directory backups before either
    replacement.  Backup removal follows confirmed successful publication or
    confirmed rollback and is checked: every cleanup failure is reported with
    the surviving path rather than silently leaving backups behind.  Any
    rollback failure preserves every surviving backup, reports its path, and
    names the destinations whose new file is still live or, when an interrupt
    makes placement uncertain, may be live: such a failure can leave a mixed
    old/new pair, so no pair-atomic replacement is claimed.
    The two publication renames remain sequential, and a concurrent reader can
    therefore briefly observe a mixed old/new pair even on success.
    """
    temporaries = (Path(topk_tmp), Path(json_tmp))
    destinations = (Path(topk), Path(ref_path))
    backups = {}
    backup_paths = []
    attempted = set()
    placed = set()
    rollback_errors = []
    rollback_failed = set()
    try:
        for destination in destinations:
            if not destination.exists():
                continue
            fd, name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".backup", dir=destination.parent)
            backup = Path(name)
            backup_paths.append(backup)
            os.close(fd)
            shutil.copyfile(destination, backup)
            backups[destination] = backup
        for temporary, destination in zip(temporaries, destinations):
            attempted.add(destination)       # also covers interrupt after rename
            os.replace(temporary, destination)
            placed.add(destination)
    except BaseException as exc:
        for index in range(len(destinations) - 1, -1, -1):
            destination = destinations[index]
            if destination not in attempted:
                continue
            backup = backups.get(destination)
            try:
                if backup is not None:
                    _restore_backup(backup, destination)
                elif destination in placed or not temporaries[index].exists():
                    # No pre-existing destination: remove only our possible new
                    # file.  A missing fresh destination is already cleaned up.
                    destination.unlink()
            except FileNotFoundError as rollback_exc:
                if backup is not None:
                    rollback_failed.add(destination)
                    rollback_errors.append(
                        f"{destination}: missing backup: {type(rollback_exc).__name__}: {rollback_exc}")
            except BaseException as rollback_exc:
                rollback_failed.add(destination)
                rollback_errors.append(
                    f"{destination}: {type(rollback_exc).__name__}: {rollback_exc}")
        cleanup_problems = []
        for path in temporaries:
            _unlink_checked(path, cleanup_problems, "temporary cleanup failed for")
        if rollback_errors:
            surviving = []
            for path in backup_paths:
                try:
                    if path.exists():
                        surviving.append(str(path))
                except OSError:
                    surviving.append(f"{path} (existence unknown)")
            backup_detail = ", ".join(surviving) if surviving else "none"
            live = [str(destination) for destination in destinations
                    if destination in placed and destination in rollback_failed]
            uncertain = [str(destination) for destination in destinations
                         if destination not in placed and destination in attempted
                         and destination in rollback_failed]
            detail = (f"reference publication failed ({type(exc).__name__}: {exc}); "
                      f"rollback also failed: {'; '.join(rollback_errors)}; "
                      f"surviving backups: {backup_detail}")
            if live:
                detail += ("; destination files left live by the failed publication and "
                           f"not rolled back: {', '.join(live)}")
            if uncertain:
                detail += ("; destination placement uncertain after the failed publication "
                           "and rollback, and may hold the new file: "
                           f"{', '.join(uncertain)}")
            if cleanup_problems:
                detail += f"; cleanup failures: {'; '.join(cleanup_problems)}"
            raise ReferencePublicationError(detail, published=bool(live or uncertain)) from exc
        # Attempted restores returned only after confirmation; unattempted
        # destinations were never replaced and still hold their original bytes.
        # Backup cleanup is checked: report every surviving path.
        for backup in backup_paths:
            _unlink_checked(backup, cleanup_problems, "backup cleanup failed for")
        if cleanup_problems:
            surviving = [str(p) for p in backup_paths if p.exists()]
            detail = "; ".join(cleanup_problems)
            if surviving:
                detail += f"; surviving backups: {', '.join(surviving)}"
            raise ReferencePublicationError(
                f"reference publication rolled back but {detail}; "
                f"original error: {type(exc).__name__}: {exc}") from exc
        raise
    else:
        # Successful publication: checked backup cleanup with reported survivors.
        cleanup_problems = []
        for backup in backup_paths:
            _unlink_checked(backup, cleanup_problems, "backup cleanup failed for")
        if cleanup_problems:
            surviving = [str(p) for p in backup_paths if p.exists()]
            detail = "; ".join(cleanup_problems)
            if surviving:
                detail += f"; surviving backups: {', '.join(surviving)}"
            raise ReferencePublicationError(
                f"references published but cleanup failed: {detail}", published=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--tokens", type=_positive_int, default=512)
    ap.add_argument("--k", type=_positive_int, default=32)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--variant", default="", help="write <model>.<variant>.json: another copy under the same name")
    ap.add_argument("--beta", action="store_true", help="mark the model's support as beta: --bench asks for the report")
    ap.add_argument("--timeout", type=float, default=600.0, help=f"seconds allowed for a scoring run (<= {MAX_TIMEOUT_SECONDS:g})")
    a = ap.parse_args()
    if isinstance(a.tokens, bool) or not isinstance(a.tokens, int) or a.tokens <= 0:
        # Direct guard before config, model, scoring, or file mutation.
        print(f"--tokens must be a positive integer, got {a.tokens!r}", file=sys.stderr)
        return 1
    if isinstance(a.k, bool) or not isinstance(a.k, int) or a.k <= 0:
        # Direct guard before any scoring or file write (the CLI type also rejects this).
        print(f"--k must be a positive integer, got {a.k!r}", file=sys.stderr)
        return 1
    try:
        a.timeout = _validate_timeout(a.timeout)
    except (ValueError, OverflowError) as exc:
        print(f"--timeout must be finite and positive (and <= {MAX_TIMEOUT_SECONDS:g}): {exc}",
              file=sys.stderr)
        return 1
    import numpy as np
    import abyss as A
    import serve.server as SV
    import strata_tokenizer as ST
    cfg = A.read_json(a.config)
    if cfg.get("backend") == "hip":
        A.select_build_backend("hip")
    args = cfg.get("args") or []
    pack = Path(args[args.index("--glm-pack") + 1]) if "--glm-pack" in args[:-1] else None
    name, size = A.model_key(pack)
    if not name:
        print("no GGUF set beside the config's pack", file=sys.stderr)
        return 1
    tok = ST.Tokenizer.from_dir(Path(cfg.get("tokenizer") or pack / "tokenizer"))
    n_vocab = len(tok.tokens)
    if n_vocab <= 0:
        sys.exit("tokenizer vocabulary size must be positive")
    if a.k > n_vocab:
        sys.exit(f"--k {a.k} exceeds tokenizer vocabulary size {n_vocab}; no scoring performed")
    en = (ROOT / "README.md").read_text(encoding="utf-8")
    ja = (ROOT / "README.ja.md").read_text(encoding="utf-8")
    ids = (tok.encode(en[:6000])[:a.tokens // 2] + tok.encode(ja[:6000]))[:a.tokens]
    out = ROOT / "bench" / "ref"
    out.mkdir(parents=True, exist_ok=True)
    cmd_args = list(SV.engine_args(cfg))
    if "--max-context" in cmd_args[:-1]:
        cmd_args[cmd_args.index("--max-context") + 1] = str(max(2048, len(ids) + 64))

    def score(extra: dict) -> tuple[str, dict]:
        env = {k: v for k, v in SV.child_env(cfg).items() if not k.startswith(A.BENCH_LOSSY)}
        env.update(STRATA_GLM_SCORE="0", **extra)
        try:
            rc, out, err_tail = run_score([cfg["exe"]] + cmd_args + ["--tokens", ",".join(map(str, ids))],
                                          env=env, cwd=cfg.get("cwd") or str(ROOT), timeout=a.timeout)
        except subprocess.TimeoutExpired as exc:
            notes = getattr(exc, "__notes__", [])
            detail = f": {'; '.join(notes)}" if notes else ""
            sys.exit(f"scoring run timed out after {a.timeout} s{detail}")
        except (RuntimeError, ValueError, OverflowError) as exc:
            sys.exit(f"scoring run failed: {exc}")
        last_err = next((x for x in reversed(err_tail) if x), "?")
        if rc != 0:
            sys.exit(f"scoring run exited {rc}: {last_err}")
        # run_score has already classified the complete stream.  Scan every
        # retained chunk too, so a mocked/alternate reader cannot reintroduce
        # early-SCORE acceptance or hide a trailing ERR/partial/duplicate.
        # Classification uses the first parsed wire field, matching
        # _ScoreOutput.add(), so leading-whitespace SCORE-shaped lines are
        # detected here as well and fail closed instead of hiding.
        score_lines = []
        for chunk in out.splitlines(keepends=True):
            fields = chunk.split()
            first = fields[0] if fields else ""
            if first == "ERR":
                sys.exit(f"scoring output contains {chunk.strip()!r}: {last_err}")
            if not chunk.endswith("\n"):
                kind = "SCORE" if first == "SCORE" else "scoring output"
                sys.exit(f"unterminated {kind} line (missing trailing newline): "
                         f"{chunk.strip()!r} ({last_err})")
            if chunk.startswith("<over-long line dropped>"):
                sys.exit(f"over-long scoring output line: {last_err}")
            if first == "SCORE":
                score_lines.append(chunk)
        if len(score_lines) > 1:
            sys.exit("additional complete SCORE candidate after the first; "
                     "references were not published")
        if not score_lines:
            sys.exit(f"no SCORE line: {last_err}")
        line = score_lines[0].rstrip("\r\n")
        try:
            fields = _parse_score(line)
        except ScoreError as exc:
            sys.exit(f"invalid SCORE line: {exc}")
        return line, fields

    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "dump.bin"
        line, fields = score({"STRATA_GLM_SCORE_DUMP": str(dump)})
        print(line)
        n = fields["tokens"]
        expected = max(0, len(ids) - 1)  # STRATA_GLM_SCORE=0 scores positions after the first
        if n != expected:
            sys.exit(f"SCORE reports {n} tokens, expected {expected} scored positions from {len(ids)} ids")
        try:
            lp = _load_score_dump(dump, n, a.k, n_vocab, np)
        except ScoreError as exc:
            sys.exit(str(exc))
        top = np.argsort(-lp, axis=1)[:, :a.k].astype(np.int32)
        if not bool(np.all((top >= 0) & (top < n_vocab))):
            sys.exit(f"internal error: top-k token ids outside 0..{n_vocab - 1}")
        val = np.take_along_axis(lp, top, axis=1).astype(np.float32)
        if top.shape != (n, a.k) or val.shape != (n, a.k):
            sys.exit(f"internal error: topk arrays are {top.shape} and {val.shape}, "
                     f"expected {(n, a.k)}")
    stem = f"{name}.{a.variant}" if a.variant else name
    topk = out / f"{stem}.topk"
    ref_path = out / f"{stem}.json"
    gpu = ", ".join(g["name"] for g in (A.hip_gpus(cfg) if cfg.get("backend") == "hip" else A.S.gpus())) or "?"
    dense = pack / "dense.bin"
    ref = {"model": name, "gguf_bytes": size, "dense_bytes": dense.stat().st_size if dense.exists() else 0, "skip": 0, "k": a.k, "topk": topk.name, "ids": ids,
           "nll": fields["nll"], "top1": fields["top1"],
           "made_with": f"Abyss v{(ROOT / 'VERSION').read_text().strip()}, {gpu}, {Path(a.config).name}"}
    if a.beta:
        ref["beta"] = True
    # Write same-directory temps and validate --check against the temporary
    # top-k before replacing either live destination.  Publication backs up any
    # old pair and rolls back every attempted replacement on failure.  Pair
    # visibility is best-effort, not a single atomic transaction for readers.
    topk_tmp = None
    json_tmp = None
    check_line = None
    try:
        fd, name = tempfile.mkstemp(prefix=f".{stem}.topk.", suffix=".tmp", dir=out)
        topk_tmp = Path(name)
        with os.fdopen(fd, "wb") as f:
            np.array([a.k], dtype=np.int32).tofile(f)
            for i in range(n):
                top[i].tofile(f)
                val[i].tofile(f)
        fd, name = tempfile.mkstemp(prefix=f".{stem}.json.", suffix=".tmp", dir=out)
        json_tmp = Path(name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(ref) + "\n")
        if a.check:
            check_line, check_fields = score({"STRATA_GLM_SCORE_TOPK": str(topk_tmp)})
            if "ref_kl" not in check_fields:
                sys.exit("--check SCORE line lacks a complete 'vs ref:' KL comparison; "
                         "references were not published")
            if check_fields["tokens"] != expected:
                sys.exit(f"--check SCORE reports {check_fields['tokens']} tokens, expected "
                         f"{expected} scored positions; references were not published")
        _publish_reference_pair(topk_tmp, json_tmp, topk, ref_path)
    except (OSError, ReferencePublicationError) as exc:
        cleanup_problems = []
        for path in (topk_tmp, json_tmp):
            _unlink_checked(path, cleanup_problems, "temporary cleanup failed for")
        _append_cleanup_problems(exc, cleanup_problems)
        if isinstance(exc, ReferencePublicationError) and exc.published:
            sys.exit(str(exc))
        sys.exit(f"could not publish references: {exc}")
    except BaseException as exc:
        cleanup_problems = []
        for path in (topk_tmp, json_tmp):
            _unlink_checked(path, cleanup_problems, "temporary cleanup failed for")
        _append_cleanup_problems(exc, cleanup_problems)
        raise
    print(f"written: {ref_path} and {topk.name} ({os.path.getsize(topk) / 1024:.0f} KB)")
    if check_line is not None:
        print("check: informational comparison; no automatic KL threshold")
        print("check:", check_line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
