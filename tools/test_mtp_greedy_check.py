"""Regression tests for failed/malformed completions in mtp_greedy_check."""
import contextlib
import io
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.mtp_greedy_check as check  # noqa: E402

TOKENS = [11, 12, 13]

VALID_STAT = (
    "STAT tok_s=10.0 ms_tok=100.0 vram_hit=0.5 ram_fetch=0.0 disk=0.0 promo=0.0 "
    "vram_used=1 vram_slots=2 ram_used=3 ram_slots=4 ram_gb=1.0 vram_gb=2.0 "
    "disk_ms=0.0 disk_waits=0.0 miss_ms=0.0 lane=0.0 lane_ms=0.0 tail_skip=0.0 "
    "mirror_mb0=0.0 mirror_mb1=0.0 w_ms_tok=1.0 w_disk_ms=0.0 w_lane_ms=0.0 "
    "spec_acc=1 spec_offered=2 spec_rounds=3"
)


def completion(tokens=None, done=None, **extra):
    tokens = list(TOKENS if tokens is None else tokens)
    if done is None:
        done = f"DONE {len(tokens)} 4 0.0 1.0 stop"
    result = {"tokens": tokens, "done": done, "secs": 0.1}
    result.update(extra)
    return result


class _Tokenizer:
    def __init__(self, vocab_size=128):
        self.tokens = [str(i) for i in range(vocab_size)]

    def encode(self, text, parse_special=True):
        return [1]

    def decode(self, tokens):
        return "decoded"


class _Template:
    def render(self, *args, **kwargs):
        return "prompt"


class _Stdin:
    def __init__(self):
        self.on_write = None

    def write(self, text):
        if getattr(self, "on_write", None) is not None:
            self.on_write(text)

    def flush(self):
        pass


class _RequestLines:
    """Preloaded wire lines released by GEN, like a request-driven engine."""

    def __init__(self, lines, stall=False):
        self.lines = list(lines)
        self.stall = stall
        self._condition = threading.Condition()
        self._gen = False
        self._gen_partial = False
        self._closed = False

    def notify(self, text):
        # The payload and its terminating newline may be separate writes.
        if text.startswith("GEN"):
            self._gen_partial = not text.endswith("\n")
        elif not self._gen_partial:
            return
        if text.endswith("\n"):
            self._gen_partial = False
            with self._condition:
                self._gen = True
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def __iter__(self):
        ready_seen = False
        ack_needed = False
        for line in self.lines:
            fields = line.split()
            if not ready_seen:
                ready_seen = bool(fields and fields[0] == "READY")
                yield line
                if ready_seen:
                    ack_needed = True
                continue
            with self._condition:
                while not self._gen and not self._closed:
                    self._condition.wait()
                if self._closed:
                    return
            if ack_needed and fields and fields[0] == "RESUME":
                ack_needed = False       # an explicit wire fixture supplies its own ack
            elif ack_needed and not (fields and fields[0] in check.PRE_ACK_INFORMATIONAL_PREFIXES):
                # Mirror the repository engine: every complete GEN gets one
                # acknowledgement before its first response outside pre-ack INFO/NOTE.
                ack_needed = False
                yield "RESUME 0\n"
            if fields and (fields[0].startswith("DONE") or fields[0].startswith("ERR")):
                with self._condition:
                    self._gen = False
                ack_needed = True
            yield line
        if self.stall and not self._closed:
            time.sleep(1)


class _Process:
    def __init__(self, lines):
        self.stdout = _RequestLines(lines)
        self.stdin = _Stdin()
        self.stdin.on_write = self.stdout.notify

    def wait(self, timeout=None):
        self.stdout.close()
        return 0

    def kill(self):
        self.stdout.close()


class _StallingStdout(_RequestLines):
    def __init__(self, lines):
        super().__init__(lines, stall=True)


class _TimeoutProcess:
    def __init__(self, lines, wait_timeout=False, exit_code=0, stdin=None, poll_value=None):
        self.stdout = _StallingStdout(lines)
        self.stdin = stdin or _Stdin()
        self.stdin.on_write = self.stdout.notify
        self.terminated = False
        self.killed = False
        self.wait_calls = 0
        self.wait_timeout = wait_timeout
        self.exit_code = exit_code
        self.poll_value = poll_value

    def poll(self):
        return self.poll_value

    def terminate(self):
        self.terminated = True
        self.stdout.close()

    def kill(self):
        self.killed = True
        self.stdout.close()

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.wait_timeout and self.wait_calls == 1:
            raise subprocess.TimeoutExpired("fake", timeout)
        return self.exit_code


class _HangWaitProcess:
    def __init__(self):
        self.stdin = _Stdin()
        self.stderr = None
        self.killed = False
        self.wait_timeouts = []

    def poll(self):
        return None

    def terminate(self):
        pass

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if timeout is None:
            raise AssertionError("unbounded wait")
        raise subprocess.TimeoutExpired("fake", timeout)


class _DelayedStderr:
    def __iter__(self):
        yield "early stderr\n"
        time.sleep(0.1)
        yield "final stderr detail\n"


class _BlockingStdin:
    def write(self, text):
        if getattr(self, "on_write", None) is not None:
            self.on_write(text)
        time.sleep(1)

    def flush(self):
        pass

    def close(self):
        pass


def _pid_running(pid):
    """True while the pid is a live process; a zombie holds no handles and counts as gone."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return f.read().rsplit(b")", 1)[1].split()[0] != b"Z"
    except OSError:
        return True


def _close_quietly(proc):
    """Close a real engine's pipes so the test leaves no ResourceWarning behind.

    Every close is bounded on a daemon thread: a descendant holding a pipe open
    must not block the test until it exits (a synchronous stderr close blocked
    60 s here and hid missing SIGKILL escalations).
    """
    def close(stream):
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass

    for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None),
                   getattr(proc, "stdin", None)):
        if stream is None:
            continue
        thread = threading.Thread(target=close, args=(stream,), daemon=True)
        thread.start()
        thread.join(timeout=2)


FAKE_STALL_ENGINE = '''#!{python}
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(sys.argv[2], "w") as f:
    f.write(str(child.pid))
print("READY", flush=True)
time.sleep(60)
'''

FAKE_UTF8_ENGINE = r'''#!{python}
import sys
print("READY", flush=True)
sys.stderr.buffer.write(b"\xff\xfe bad bytes\n")
sys.stderr.flush()
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        toks = line.split()[-1].split(",")
        for tok in toks:
            print(f"T {tok}", flush=True)
        print(f"DONE {len(toks)} {len(toks)} 0.0 1.0 stop", flush=True)
'''

# A descendant that ignores SIGTERM: only a group-directed SIGKILL can reap it.
# The child writes a readiness marker only after SIG_IGN is installed and the
# engine waits for that marker before READY, so a plain SIGTERM can never reap
# the child (the old fixture raced the handler installation).
FAKE_STUBBORN_CHILD_ENGINE = r'''#!{python}
import os, subprocess, sys, time
marker = sys.argv[2] + ".ready"
child = subprocess.Popen([sys.executable, "-c",
    "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
    " open(sys.argv[1], 'w').write('ready'); time.sleep(60)", marker])
with open(sys.argv[2], "w") as f:
    f.write(str(child.pid))
deadline = time.time() + 10
while not os.path.exists(marker) and time.time() < deadline:
    time.sleep(0.01)
print("READY", flush=True)
time.sleep(60)
'''

# Answers GEN then exits 0 on QUIT, leaving a SIGTERM-ignoring descendant behind.
# Same readiness-marker synchronization as FAKE_STUBBORN_CHILD_ENGINE.
FAKE_LINGER_ENGINE = r'''#!{python}
import os, subprocess, sys, time
marker = sys.argv[2] + ".ready"
child = subprocess.Popen([sys.executable, "-c",
    "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
    " open(sys.argv[1], 'w').write('ready'); time.sleep(60)", marker])
with open(sys.argv[2], "w") as f:
    f.write(str(child.pid))
deadline = time.time() + 10
while not os.path.exists(marker) and time.time() < deadline:
    time.sleep(0.01)
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        toks = line.split()[-1].split(",")
        for tok in toks:
            print(f"T {tok}", flush=True)
        print(f"DONE {len(toks)} {len(toks)} 0.0 1.0 stop", flush=True)
sys.exit(0)
'''

# READY with no trailing newline: EOF cuts the final protocol line off.
FAKE_UNTERMINATED_READY_ENGINE = r'''#!{python}
import sys
sys.stdout.write("READY")
sys.stdout.flush()
'''

# DONE with no trailing newline after a valid T line.
FAKE_UNTERMINATED_DONE_ENGINE = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print("T 11", flush=True)
        sys.stdout.write("DONE 1 1 0.0 1.0 stop")
        sys.stdout.flush()
        break
'''


FAKE_TOKEN_FLOOD_ENGINE = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        sys.stdout.write("".join(f"T {i}\n" for i in range(20000)))
        sys.stdout.write("DONE 20000 0 0 1 stop\n")
        sys.stdout.flush()
    elif line.startswith("QUIT"):
        break
'''


FAKE_PRE_GEN_BLOCKED_ENGINE = r'''#!{python}
import sys, time
print("READY", flush=True)
while True:
    first = sys.stdin.read(1)
    if not first:
        break
    if first == "Q":
        sys.stdin.readline()
        break
    print("T 99", flush=True)
    time.sleep(0.2)
    sys.stdin.readline()
    print("RESUME 0", flush=True)
    print("T 11", flush=True)
    print("DONE 2 1 0 1 stop", flush=True)
'''

# Reads only the first byte, then acknowledges and answers before the large GEN
# payload (much less its terminating newline) has been committed.
FAKE_PRE_COMMIT_RESUME_ENGINE = r'''#!{python}
import sys, time
print("READY", flush=True)
while True:
    first = sys.stdin.read(1)
    if not first:
        break
    if first == "Q":
        sys.stdin.readline()
        break
    print("RESUME 0", flush=True)
    print("T 11", flush=True)
    print("DONE 1 1 0 1 stop", flush=True)
    time.sleep(0.2)
    sys.stdin.readline()
'''


class _SlowWriteStdin:
    """A stdin whose write() blocks: gen_delay on GEN writes, quit_delay on the QUIT write."""

    def __init__(self, gen_delay=0.0, quit_delay=0.0):
        self.gen_delay = gen_delay
        self.quit_delay = quit_delay

    def write(self, text):
        if getattr(self, "on_write", None) is not None:
            self.on_write(text)
        time.sleep(self.quit_delay if text.startswith("QUIT") else self.gen_delay)

    def flush(self):
        pass

    def close(self):
        pass


class _SharedDeadlineProcess:
    def __init__(self, stdout, stdin, wait_raises=False):
        self.stdout = stdout if hasattr(stdout, "notify") else _RequestLines(stdout)
        self.stdin = stdin
        self.stdin.on_write = self.stdout.notify
        self.stderr = None
        self.wait_raises = wait_raises
        self.wait_timeouts = []
        self.terminated = False
        self.killed = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True
        self.stdout.close()

    def kill(self):
        self.killed = True
        self.stdout.close()

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self.wait_raises:
            raise subprocess.TimeoutExpired("fake", timeout)
        return 0


class CompletionTests(unittest.TestCase):
    def test_equal_valid_nonempty_streams(self):
        candidate = completion()
        reference = completion()
        self.assertIsNone(check.completion_error(candidate))
        self.assertIsNone(check.completion_error(reference))
        self.assertEqual(check.compare_completions(candidate, reference), (None, None))

    def test_first_token_difference(self):
        candidate = completion([99, 12, 13])
        reference = completion()
        self.assertEqual(check.compare_completions(candidate, reference), (0, None))

    def test_length_only_difference(self):
        candidate = completion([11, 12])
        reference = completion()
        self.assertEqual(check.compare_completions(candidate, reference), (2, None))

    def test_immediate_eos_done_is_valid(self):
        self.assertIsNone(check.completion_error(completion([])))

    def test_cancelled_done_is_not_parity(self):
        cancelled = completion(TOKENS, "DONE 3 4 0.0 1.0 cancel")
        self.assertEqual(check.completion_error(cancelled), "cancelled completion is not parity")
        for candidate, reference in ((cancelled, completion()), (completion(), cancelled)):
            with self.subTest(candidate=candidate, reference=reference):
                difference, error = check.compare_completions(candidate, reference)
                self.assertIsNone(difference)
                self.assertIn("cancelled completion is not parity", error)
        for finish in ("stop", "length"):
            done = f"DONE {len(TOKENS)} 4 0.0 1.0 {finish}"
            self.assertIsNone(check.completion_error(completion(TOKENS, done)))

    def test_both_err_empty_never_compare_equal(self):
        difference, error = check.compare_completions(
            completion([], "ERR candidate"), completion([], "ERR reference"))
        self.assertIsNone(difference)
        self.assertIn("candidate", error)
        self.assertIn("reference", error)
        self.assertIn("ERR", error)

    def test_reference_err_vs_empty_done_is_invalid(self):
        difference, error = check.compare_completions(completion([]), completion([], "ERR reference"))
        self.assertIsNone(difference)
        self.assertIn("reference", error)
        self.assertIn("ERR", error)

    def test_partial_tokens_plus_err_is_invalid(self):
        difference, error = check.compare_completions(
            completion(TOKENS, "ERR partial"), completion())
        self.assertIsNone(difference)
        self.assertIn("candidate", error)
        self.assertIn("ERR", error)

    def test_eof_and_missing_terminal_are_invalid(self):
        for candidate in (completion([11], ""), {"tokens": [11]}):
            with self.subTest(candidate=candidate):
                self.assertIsNotNone(check.completion_error(candidate))

    def test_malformed_done_and_completion_are_invalid(self):
        cases = [
            completion([11], "DONE"),
            completion([11], "DONE nope 0 0 1 stop"),
            completion([11], "DONE 2 1 0 1 stop"),
            completion([11], "DONE 1 1 nan 1 stop"),
            completion([11], "DONE 1 1 0 1 stop", parse_error="malformed T line"),
            {"tokens": ["11"], "done": "DONE 1 1 0 1 stop"},
            {"tokens": [-1], "done": "DONE 1 1 0 1 stop"},
            completion([11], "DONE 1 1 0 1 stop", err=True),
        ]
        for candidate in cases:
            with self.subTest(candidate=candidate):
                self.assertIsNotNone(check.completion_error(candidate))

    def test_cancelled_completion_is_invalid(self):
        cancelled = completion(done="DONE 3 4 0.0 1.0 cancel")
        self.assertIn("cancel", check.completion_error(cancelled))
        self.assertIsNone(check.completion_error(completion()))
        difference, error = check.compare_completions(cancelled, completion())
        self.assertIsNone(difference)
        self.assertIn("candidate", error)
        self.assertIn("cancel", error)
        difference, error = check.compare_completions(completion(), cancelled)
        self.assertIsNone(difference)
        self.assertIn("reference", error)
        self.assertIn("cancel", error)
        difference, error = check.compare_completions(cancelled, cancelled)
        self.assertIsNone(difference)
        self.assertIn("cancel", error)

    def test_one_sided_comparison_is_invalid(self):
        for candidate, reference in ((completion(), None), (None, completion()), (None, None)):
            with self.subTest(candidate=candidate, reference=reference):
                difference, error = check.compare_completions(candidate, reference)
                self.assertIsNone(difference)
                self.assertIn("one-sided", error)

    def test_known_request_context_is_validated(self):
        valid = completion(tokens=[11], done="DONE 1 4 0.0 1.0 stop")
        self.assertIsNone(check.completion_error(valid, prompt_len=4, token_limit=1))
        cases = (
            ("prompt_len", 0), ("prompt_len", True), ("prompt_len", 1.5),
            ("token_limit", 0), ("token_limit", False), ("token_limit", 1.5),
        )
        for name, value in cases:
            with self.subTest(name=name, value=value, carried=False):
                error = check.completion_error(valid, **{name: value})
                self.assertIsNotNone(error)
                self.assertIn(name, error)
            with self.subTest(name=name, value=value, carried=True):
                carried = completion(tokens=[11], done="DONE 1 4 0.0 1.0 stop", **{name: value})
                error = check.completion_error(carried)
                self.assertIsNotNone(error)
                self.assertIn(name, error)
        over = completion(tokens=[11, 12], done="DONE 2 4 0.0 1.0 stop")
        for carried in (False, True):
            with self.subTest(over_limit=True, carried=carried):
                if carried:
                    over["token_limit"] = 1
                    error = check.completion_error(over, prompt_len=4)
                else:
                    error = check.completion_error(over, prompt_len=4, token_limit=1)
                self.assertIsNotNone(error)
                self.assertIn("exceeds token_limit 1", error)



class MainTests(unittest.TestCase):
    def run_main(self, argv, engine_results, prompts=None):
        config = json.dumps({"exe": "unused", "tokenizer": "/unused", "args": []})
        with patch.object(check, "PROMPTS", ["q"] if prompts is None else prompts), \
                patch.object(check.sys, "argv", ["mtp_greedy_check.py", "config.json", *argv]), \
                patch.object(check.Path, "read_text", return_value=config), \
                patch.object(check.ST.Tokenizer, "from_dir", return_value=_Tokenizer()), \
                patch.object(check, "ChatTemplate", return_value=_Template()), \
                patch.object(check, "engine_run", side_effect=engine_results) as engine:
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = check.main()
        return rc, stdout.getvalue(), stderr.getvalue(), engine

    def test_main_accepts_equal_valid_nonempty_streams(self):
        rc, output, _, _ = self.run_main([], [[completion()], [completion()]])
        self.assertEqual(rc, 0, output)
        self.assertIn("same", output)

    def test_main_rejects_first_token_and_length_differences(self):
        for candidate in (completion([99, 12, 13]), completion([11, 12])):
            with self.subTest(candidate=candidate):
                rc, output, _, _ = self.run_main([], [[completion()], [candidate]])
                self.assertNotEqual(rc, 0)
                self.assertIn("DIFFER", output)

    def test_self_uses_and_validates_nested_reference(self):
        candidate = completion()
        candidate["ref"] = completion()
        rc, output, _, _ = self.run_main(["--self"], [[candidate]])
        self.assertEqual(rc, 0, output)
        self.assertIn("same", output)

        candidate = completion()
        candidate["ref"] = completion(TOKENS, "ERR reference")
        rc, output, _, _ = self.run_main(["--self"], [[candidate]])
        self.assertNotEqual(rc, 0)
        self.assertIn("INVALID", output)

    def test_self_cancelled_reference_is_failure(self):
        candidate = completion()
        candidate["ref"] = completion(TOKENS, "DONE 3 4 0.0 1.0 cancel")
        rc, output, _, _ = self.run_main(["--self"], [[candidate]])
        self.assertNotEqual(rc, 0)
        self.assertIn("cancelled completion is not parity", output)

    def test_cross_mode_cancel_is_failure(self):
        cancelled = completion(TOKENS, "DONE 3 4 0.0 1.0 cancel")
        for results in ([[cancelled], [completion()]], [[completion()], [cancelled]]):
            with self.subTest(results=results):
                rc, output, _, _ = self.run_main([], results)
                self.assertNotEqual(rc, 0)
                self.assertIn("cancelled completion is not parity", output)

    def test_one_sided_diagnostic_is_failure(self):
        rc, output, _, _ = self.run_main(["--only", "on"], [[completion()]])
        self.assertNotEqual(rc, 0)
        self.assertIn("one-sided", output)

    def test_zero_prompts_is_failure_without_engine_run(self):
        rc, _, error, engine = self.run_main([], [], prompts=[])
        self.assertNotEqual(rc, 0)
        self.assertIn("zero prompts", error)
        self.assertEqual(engine.call_count, 0)

    def test_explicit_zero_n_is_failure_without_engine_run(self):
        rc, _, error, engine = self.run_main(["--n", "0"], [])
        self.assertNotEqual(rc, 0)
        self.assertIn("zero prompts", error)
        self.assertEqual(engine.call_count, 0)

    def test_zero_comparisons_is_failure(self):
        rc, output, _, engine = self.run_main(["--only", "none"], [])
        self.assertNotEqual(rc, 0)
        self.assertIn("no meaningful comparisons", output)
        self.assertEqual(engine.call_count, 0)

    def test_zero_max_new_is_failure(self):
        rc, _, error, engine = self.run_main(["--max-new", "0"], [])
        self.assertNotEqual(rc, 0)
        self.assertIn("max-new", error)
        self.assertEqual(engine.call_count, 0)

    def test_invalid_timeout_is_failure(self):
        for value in ("nan", "1e20", str(10**1000)):
            with self.subTest(value=value[:30]):
                rc, _, error, engine = self.run_main(["--gen-timeout", value], [])
                self.assertNotEqual(rc, 0)
                self.assertIn("timeouts", error)
                self.assertNotIn("Traceback", error)
                self.assertEqual(engine.call_count, 0)


class WireTests(unittest.TestCase):
    def run_wire(self, lines):
        process = _Process(lines)
        with patch.object(check.subprocess, "Popen", return_value=process), \
                patch("builtins.open", mock_open()):
            return check.engine_run("unused", [], None, {}, [[1]], 8, "test")[0]

    def test_eof_is_recorded_and_rejected(self):
        result = self.run_wire(["READY\n", "T 11\n"])
        self.assertIn("EOF", result["parse_error"])
        self.assertIsNotNone(check.completion_error(result))

    def test_malformed_token_and_done_are_rejected(self):
        result = self.run_wire(["READY\n", "T nope\n", "DONE 0 1 0 1 stop\n"])
        self.assertIn("malformed T", result["parse_error"])
        self.assertIsNotNone(check.completion_error(result))

        result = self.run_wire(["READY\n", "T\n", "DONE 0 1 0 1 stop\n"])
        self.assertIn("malformed T", result["parse_error"])
        self.assertIsNotNone(check.completion_error(result))

        result = self.run_wire(["READY\n", "T ²\n", "DONE 0 1 0 1 stop\n"])
        self.assertIn("malformed T", result["parse_error"])
        self.assertIsNotNone(check.completion_error(result))

        result = self.run_wire(["READY\n", "T " + "9" * 5000 + "\n", "DONE 0 1 0 1 stop\n"])
        self.assertIn("malformed T", result["parse_error"])
        self.assertIsNotNone(check.completion_error(result))

        result = self.run_wire(["READY\n", "T 11\n", "DONE 1 1 nope 1 stop\n"])
        self.assertIsNotNone(check.completion_error(result))

    def test_compare_preserves_err_text_with_malformed_token(self):
        result = self.run_wire(["READY\n", "T nope\n", "ERR engine exploded\n"])
        difference, error = check.compare_completions(result, completion())
        self.assertIsNone(difference)
        self.assertIn("malformed T", error)
        self.assertIn("engine exploded", error)

    def test_unterminated_done_is_rejected(self):
        # EOF leaves a nonempty remainder: the final DONE has no trailing newline, so it
        # must be recorded as a partial-line parse error, not accepted as a valid terminal.
        result = self.run_wire(["READY\n", "T 11\n", "DONE 1 1 0 1 stop"])
        self.assertIn("unterminated", result["parse_error"])
        self.assertIsNotNone(check.completion_error(result))

    def test_unterminated_ready_is_rejected(self):
        process = _Process(["READY"])       # no trailing newline
        with patch.object(check.subprocess, "Popen", return_value=process), \
                patch("builtins.open", mock_open()):
            with self.assertRaises(check.EngineFailure):
                check.engine_run("unused", [], None, {}, [[1]], 8, "test")

    def test_overlong_protocol_line_is_rejected(self):
        huge = "T " + "1" * (check.MAX_PROTOCOL_LINE + 100) + "\n"
        with self.assertRaises(check.EngineProtocolError) as raised:
            self.run_wire(["READY\n", huge, "DONE 0 1 0 1 stop\n"])
        self.assertIn("exceeds", str(raised.exception))
        self.assertTrue(raised.exception.fatal)


class DeadlineTests(unittest.TestCase):
    def run_timeout(self, proc, startup=0.05, gen=0.05, quit=0.05):
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            with self.assertRaises((check.EngineTimeout, check.EngineFailure)):
                check.engine_run("unused", [], None, {}, [[1]], 8, "test",
                                 startup_timeout=startup, gen_timeout=gen, quit_timeout=quit)
        return proc

    def test_startup_timeout_terminates_process(self):
        proc = self.run_timeout(_TimeoutProcess([]))
        self.assertTrue(proc.terminated or proc.killed)
        self.assertGreaterEqual(proc.wait_calls, 1)

    def test_generation_timeout_terminates_process(self):
        proc = self.run_timeout(_TimeoutProcess(["READY\n", "T 11\n"]))
        self.assertTrue(proc.terminated or proc.killed)
        self.assertGreaterEqual(proc.wait_calls, 1)

    def test_quit_timeout_terminates_process(self):
        proc = self.run_timeout(_TimeoutProcess(["READY\n", "T 11\n", "DONE 1 1 0 1 stop\n"],
                                               wait_timeout=True))
        self.assertTrue(proc.terminated or proc.killed)
        self.assertGreaterEqual(proc.wait_calls, 2)

    def test_kill_wait_is_bounded(self):
        proc = _HangWaitProcess()
        check._terminate(proc)
        self.assertTrue(proc.killed)
        self.assertEqual(proc.wait_timeouts, [2, 5])

    def test_final_stderr_is_drained_before_timeout_error(self):
        proc = _TimeoutProcess(["READY\n", "T 11\n"])
        proc.stderr = _DelayedStderr()
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            with self.assertRaises(check.EngineTimeout) as raised:
                check.engine_run("unused", [], None, {}, [[1]], 8, "test",
                                 startup_timeout=1, gen_timeout=0.01, quit_timeout=0.05)
        self.assertIn("final stderr detail", str(raised.exception))

    def test_nonzero_exit_after_valid_output_fails(self):
        proc = _TimeoutProcess(["READY\n", "T 11\n", "DONE 1 1 0 1 stop\n"], exit_code=3)
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            with self.assertRaises(check.EngineFailure):
                check.engine_run("unused", [], None, {}, [[1]], 8, "test")
    def test_generation_write_timeout_terminates_process(self):
        proc = _TimeoutProcess(["READY\n", "T 11\n", "DONE 1 1 0 1 stop\n"], stdin=_BlockingStdin())
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            with self.assertRaises(check.EngineTimeout):
                check.engine_run("unused", [], None, {}, [[1]], 8, "test",
                                 startup_timeout=1, gen_timeout=0.05, quit_timeout=0.05)
        self.assertTrue(proc.terminated or proc.killed)

    def test_bad_exit_before_quit_fails_with_exit_code(self):
        proc = _TimeoutProcess(["READY\n", "T 11\n", "DONE 1 1 0 1 stop\n"], poll_value=3)
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            with self.assertRaises(check.EngineFailure):
                check.engine_run("unused", [], None, {}, [[1]], 8, "test")


class CleanupTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "needs a shebang script and POSIX process-group kill")
    def test_write_timeout_cleanup_is_bounded_and_kills_saved_group(self):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "fake_engine.py"
            pidfile = Path(t) / "child.pid"
            script.write_text(FAKE_STALL_ENGINE.replace("{python}", sys.executable))
            script.chmod(0o755)
            real_popen = check.subprocess.Popen
            procs = []

            def capturing(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                procs.append(proc)
                return proc

            big = list(range(30000))        # ~170 KB: fills the stdin pipe; the engine never reads
            start = time.monotonic()
            with patch.object(check.subprocess, "Popen", side_effect=capturing):
                with self.assertRaises(check.EngineTimeout):
                    check.engine_run(str(script), [str(pidfile)], None, dict(os.environ), [big], 8, "test",
                                     startup_timeout=10, gen_timeout=0.5, quit_timeout=0.5)
            self.assertLess(time.monotonic() - start, 15)   # the old synchronous close() hung here forever
            _close_quietly(procs[0])
            child = int(pidfile.read_text().strip())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and _pid_running(child):
                time.sleep(0.05)
            self.assertFalse(_pid_running(child), f"descendant {child} survived cleanup")

    def test_keyboardinterrupt_terminates_and_reraises(self):
        proc = _TimeoutProcess(["READY\n", "T 11\n"])
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()), \
                patch.object(check, "_get_line", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                check.engine_run("unused", [], None, {}, [[1]], 8, "test")
        self.assertTrue(proc.terminated or proc.killed)
        self.assertEqual(proc.wait_calls, 1)          # one bounded cleanup, not two

    @unittest.skipUnless(os.name == "posix", "needs a shebang script and POSIX process-group kill")
    def test_sigterm_ignoring_descendant_is_killed_on_timeout(self):
        # The leader dies on SIGTERM but the child ignores it; only the group-directed
        # SIGKILL escalation reaps the child.  The old code returned once the leader was
        # reaped and left the child running.
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "fake_engine.py"
            pidfile = Path(t) / "child.pid"
            script.write_text(FAKE_STUBBORN_CHILD_ENGINE.replace("{python}", sys.executable))
            script.chmod(0o755)
            real_popen = check.subprocess.Popen
            procs = []

            def capturing(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                procs.append(proc)
                return proc

            with patch.object(check.subprocess, "Popen", side_effect=capturing):
                with self.assertRaises(check.EngineTimeout):
                    check.engine_run(str(script), [str(pidfile)], None, dict(os.environ), [[1]], 8, "test",
                                     startup_timeout=10, gen_timeout=0.5, quit_timeout=0.5)
            _close_quietly(procs[0])
            child = int(pidfile.read_text().strip())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and _pid_running(child):
                time.sleep(0.05)
            self.assertFalse(_pid_running(child),
                             f"SIGTERM-ignoring descendant {child} survived cleanup")

    @unittest.skipUnless(os.name == "posix", "needs a shebang script and POSIX process-group kill")
    def test_success_path_reaps_lingering_descendant(self):
        # The engine answers GEN and exits 0 on QUIT, leaving a descendant behind; the
        # success path must reap the saved group, not just the leader.
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "fake_engine.py"
            pidfile = Path(t) / "child.pid"
            script.write_text(FAKE_LINGER_ENGINE.replace("{python}", sys.executable))
            script.chmod(0o755)
            real_popen = check.subprocess.Popen
            procs = []

            def capturing(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                procs.append(proc)
                return proc

            with patch.object(check.subprocess, "Popen", side_effect=capturing):
                outs = check.engine_run(str(script), [str(pidfile)], None, dict(os.environ), [[1, 2, 3]], 8,
                                        "test", startup_timeout=10, gen_timeout=5, quit_timeout=5)
            self.assertIsNone(check.completion_error(outs[0]))
            _close_quietly(procs[0])
            child = int(pidfile.read_text().strip())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and _pid_running(child):
                time.sleep(0.05)
            self.assertFalse(_pid_running(child),
                             f"lingering descendant {child} survived the success path")

    @unittest.skipUnless(os.name == "posix", "needs a real pipe-holding descendant")
    def test_close_quietly_is_bounded_while_descendant_holds_pipes(self):
        # A descendant holding the pipes must not block the test helper until it
        # exits; a synchronous stderr close blocked 60 s here and hid missing
        # SIGKILL escalations.
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "fake_engine.py"
            pidfile = Path(t) / "child.pid"
            script.write_text(FAKE_STUBBORN_CHILD_ENGINE.replace("{python}", sys.executable))
            script.chmod(0o755)
            proc = subprocess.Popen([str(script), "--serve", str(pidfile)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)
            check._stderr_reader(proc)          # reader thread blocked on stderr
            try:
                deadline = time.monotonic() + 10
                while not pidfile.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(pidfile.exists(), "engine never spawned its descendant")
                start = time.monotonic()
                _close_quietly(proc)
                self.assertLess(time.monotonic() - start, 5)
            finally:
                proc.kill()
                try:
                    os.kill(int(pidfile.read_text().strip()), signal.SIGKILL)
                except Exception:
                    pass
                proc.wait(timeout=5)

    def test_cleanup_without_sigkill_on_windows(self):
        # signal.SIGKILL does not exist on Windows; cleanup must not reference it
        # unconditionally, and must order taskkill /F /T before the parent kill.
        calls = []

        class _WinProcess:
            pid = 4321
            stdin = None
            stderr = None

            def poll(self):
                return None

            def terminate(self):
                calls.append("terminate")

            def kill(self):
                calls.append("kill")

            def wait(self, timeout=None):
                calls.append(("wait", timeout))
                if len([c for c in calls if isinstance(c, tuple)]) == 1:
                    raise subprocess.TimeoutExpired("fake", timeout)
                return 0

        def fake_run(cmd, **kwargs):
            calls.append("taskkill")
            return subprocess.CompletedProcess(cmd, 0)

        fake_signal = types.SimpleNamespace(SIGTERM=signal.SIGTERM)   # no SIGKILL, as on Windows
        proc = _WinProcess()
        with patch.object(check.os, "name", "nt"), \
                patch.object(check, "signal", fake_signal), \
                patch.object(check, "_job_backend", None), \
                patch.object(check.subprocess, "run", side_effect=fake_run):
            self.assertIsNone(check._assign_job(proc))
            check._terminate(proc)
        self.assertIn("terminate", calls)
        self.assertIn("taskkill", calls)
        self.assertIn("kill", calls)
        self.assertLess(calls.index("taskkill"), calls.index("terminate"),
                        "taskkill /F /T must run before the parent terminate")
        self.assertLess(calls.index("taskkill"), calls.index("kill"),
                        "taskkill /F /T must run before the parent kill")

    def test_cleaned_up_set_only_after_cleanup_completes(self):
        class _FlakyProcess:
            stdin = None
            stderr = None

            def __init__(self):
                self.wait_calls = 0
                self.fail_first = True

            def poll(self):
                return None

            def terminate(self):
                pass

            def kill(self):
                pass

            def wait(self, timeout=None):
                self.wait_calls += 1
                if self.fail_first:
                    self.fail_first = False
                    raise KeyboardInterrupt
                return 0

        proc = _FlakyProcess()
        with self.assertRaises(KeyboardInterrupt):
            check._terminate(proc)
        self.assertFalse(getattr(proc, "_cleaned_up", False),
                         "_cleaned_up must stay clear when cleanup is interrupted")
        check._terminate(proc)               # retry: must not return early
        self.assertEqual(proc.wait_calls, 2)
        self.assertTrue(getattr(proc, "_cleaned_up", False))

    def test_popen_uses_utf8_replace_and_a_process_group(self):
        proc = _Process(["READY\n", "T 11\n", "DONE 1 1 0 1 stop\n"])
        with patch.object(check.subprocess, "Popen", return_value=proc) as popen, \
                patch("builtins.open", mock_open()):
            check.engine_run("unused", [], None, {}, [[1]], 8, "test")
        kwargs = popen.call_args.kwargs
        self.assertEqual(kwargs.get("encoding"), "utf-8")
        self.assertEqual(kwargs.get("errors"), "replace")
        if os.name == "posix":
            self.assertTrue(kwargs.get("start_new_session"))

    @unittest.skipUnless(os.name == "posix", "needs a shebang script")
    def test_invalid_utf8_stderr_is_retained(self):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "fake_engine.py"
            script.write_text(FAKE_UTF8_ENGINE.replace("{python}", sys.executable))
            script.chmod(0o755)
            real_popen = check.subprocess.Popen
            procs = []

            def capturing(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                procs.append(proc)
                return proc

            with patch.object(check.subprocess, "Popen", side_effect=capturing):
                outs = check.engine_run(str(script), [], None, dict(os.environ), [[1, 2, 3]], 8, "test",
                                        startup_timeout=10, gen_timeout=5, quit_timeout=5)
            self.assertIsNone(check.completion_error(outs[0]))
            tail = getattr(procs[0], "_stderr_tail", [])
            self.assertTrue(any("\ufffd" in line for line in tail), list(tail))
            _close_quietly(procs[0])


class UnterminatedRealEngineTests(unittest.TestCase):
    """Real fake-engine tests: an unterminated final protocol line is never accepted."""

    def run_engine_script(self, text, args=()):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "fake_engine.py"
        script.write_text(text.replace("{python}", sys.executable))
        script.chmod(0o755)
        real_popen = check.subprocess.Popen
        procs = []

        def capturing(*a, **kw):
            proc = real_popen(*a, **kw)
            procs.append(proc)
            return proc

        with patch.object(check.subprocess, "Popen", side_effect=capturing):
            try:
                return check.engine_run(str(script), list(args), None, dict(os.environ), [[1]], 8, "test",
                                        startup_timeout=10, gen_timeout=5, quit_timeout=5), procs
            finally:
                for proc in procs:
                    _close_quietly(proc)

    @unittest.skipUnless(os.name == "posix", "needs a shebang script")
    def test_unterminated_ready_is_rejected(self):
        with self.assertRaises(check.EngineFailure):
            self.run_engine_script(FAKE_UNTERMINATED_READY_ENGINE)

    @unittest.skipUnless(os.name == "posix", "needs a shebang script")
    def test_unterminated_done_is_not_accepted_as_valid(self):
        # The engine prints T 11 then a DONE with no trailing newline and exits.  The run
        # must not come back with a valid completion: either a EngineFailure (the engine
        # ended before QUIT) or a result carrying a partial-line parse error.
        try:
            outs, _ = self.run_engine_script(FAKE_UNTERMINATED_DONE_ENGINE)
        except check.EngineFailure:
            return
        self.assertIsNotNone(check.completion_error(outs[0]),
                             "unterminated DONE was accepted as a valid completion")


class SharedDeadlineTests(unittest.TestCase):
    def test_gen_write_and_response_share_one_deadline(self):
        # the write alone fits the budget; write + response must not get two full budgets
        proc = _SharedDeadlineProcess(_StallingStdout(["READY\n", "T 11\n"]), _SlowWriteStdin(gen_delay=0.5))
        start = time.monotonic()
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            with self.assertRaises(check.EngineTimeout):
                check.engine_run("unused", [], None, {}, [[1]], 8, "test",
                                 startup_timeout=5, gen_timeout=0.6, quit_timeout=0.05)
        self.assertLess(time.monotonic() - start, 0.95)   # separate budgets would take ~1.1 s

    def test_quit_write_and_exit_wait_share_one_deadline(self):
        proc = _SharedDeadlineProcess(iter(["READY\n", "T 11\n", "DONE 1 1 0 1 stop\n"]),
                                      _SlowWriteStdin(quit_delay=0.5), wait_raises=True)
        start = time.monotonic()
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            with self.assertRaises(check.EngineTimeout):
                check.engine_run("unused", [], None, {}, [[1]], 8, "test",
                                 startup_timeout=5, gen_timeout=5, quit_timeout=0.6)
        self.assertLess(time.monotonic() - start, 0.95)
        self.assertLess(proc.wait_timeouts[0], 0.35)   # the exit wait got only the remaining budget


class ReviewRegressionTests(unittest.TestCase):
    def run_fake(self, lines, max_new=2):
        proc = _Process(lines)
        with patch.object(check.subprocess, "Popen", return_value=proc):
            return check.engine_run("unused", [], None, {}, [[1]], max_new, "test",
                                    startup_timeout=2, gen_timeout=2, quit_timeout=2)

    def test_invalid_timeouts_are_rejected_before_spawn(self):
        invalid = (True, False, 0, -1, float("nan"), float("inf"), 1e20, 10**1000,
                   check.MAX_TIMEOUT_SECONDS + 1)
        for value in invalid:
            for values in ((value, 1, 1), (1, value, 1), (1, 1, value)):
                with self.subTest(values=repr(values)[:100]):
                    with self.assertRaises(check.EngineFailure):
                        check._validate_timeouts(*values)
        for name in ("startup_timeout", "gen_timeout", "quit_timeout"):
            for value in invalid:
                options = {"startup_timeout": 1, "gen_timeout": 1, "quit_timeout": 1}
                options[name] = value
                with self.subTest(name=name, value=repr(value)[:60]),                         patch.object(check.subprocess, "Popen") as popen:
                    with self.assertRaises(check.EngineFailure):
                        check.engine_run("unused", [], None, {}, [[1]], 2, "test", **options)
                    popen.assert_not_called()

    def test_token_limit_accepts_exact_max_new(self):
        outs = self.run_fake(["READY\n", "T 0\n", "T 1\n", "DONE 2 1 0 1 stop\n"])
        self.assertEqual(outs[0]["tokens"], [0, 1])
        self.assertIsNone(check.completion_error(outs[0]))

    def test_token_limit_rejects_max_new_plus_one_before_append(self):
        outs = self.run_fake(["READY\n", "T 0\n", "T 1\n", "T 2\n", "DONE 3 0 0 1 stop\n"])
        self.assertEqual(outs[0]["tokens"], [0, 1])
        self.assertIn("too many streamed tokens", outs[0]["parse_error"])
        self.assertNotIn("fatal_protocol", outs[0])

    def test_token_limit_rejects_twenty_thousand_line_flood(self):
        lines = ["READY\n"] + [f"T {i}\n" for i in range(20000)] + ["DONE 20000 0 0 1 stop\n"]
        outs = self.run_fake(lines)
        self.assertEqual(outs[0]["tokens"], [0, 1])
        self.assertIn("too many streamed tokens", outs[0]["parse_error"])
        self.assertNotIn("fatal_protocol", outs[0])

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_real_pipe_twenty_thousand_token_flood(self):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "flood_engine.py"
            script.write_text(FAKE_TOKEN_FLOOD_ENGINE.replace("{python}", sys.executable))
            script.chmod(0o755)
            real_popen = check.subprocess.Popen
            procs = []

            def capturing(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                procs.append(proc)
                return proc

            with patch.object(check.subprocess, "Popen", side_effect=capturing):
                try:
                    outs = check.engine_run(str(script), [], None, dict(os.environ), [[1]], 2, "test",
                                            startup_timeout=5, gen_timeout=10, quit_timeout=2)
                finally:
                    for proc in procs:
                        _close_quietly(proc)
            result = outs[0]
            self.assertEqual(result["tokens"], [0, 1])
            self.assertIn("too many streamed tokens", result["parse_error"])
            self.assertIsNotNone(procs[0].poll())

    def test_blocked_consumer_queue_has_item_and_byte_bounds(self):
        for max_items, max_bytes in ((4, 10000), (100, 32)):
            with self.subTest(max_items=max_items, max_bytes=max_bytes):
                q = check._ProtocolQueue(max_items, max_bytes)
                for i in range(1000):
                    q.put_protocol(f"T {i}\n")
                q.finish()
                self.assertTrue(q.overflow)
                self.assertLessEqual(q.qsize(), max_items)
                self.assertLessEqual(q.retained_bytes, max_bytes)
                deadline = time.monotonic() + 1
                with self.assertRaises(check.EngineProtocolError) as raised:
                    while True:
                        check._get_line(q, deadline, "flood")
                self.assertIn("overflow", str(raised.exception))

    def test_unsolicited_output_stops_reader_with_blocked_consumer(self):
        q = check._line_queue(iter(["READY\n"] + ["T 1\n"] * 10000),
                              max_items=2, max_bytes=64)
        try:
            deadline = time.monotonic() + 1
            while q.qsize() == 0 and time.monotonic() < deadline:
                time.sleep(0.005)
            time.sleep(0.05)
            self.assertLessEqual(q.qsize(), 2)
            self.assertLessEqual(q.retained_bytes, 64)
            self.assertFalse(q.overflow)
            self.assertIn("unsolicited", q.protocol_error or "")
        finally:
            q.close()
            q.thread.join(timeout=1)
        self.assertFalse(q.thread.is_alive())

    @unittest.skipUnless(os.name == "posix", "POSIX leader-reap retry semantics")
    def test_post_kill_wait_timeout_reports_failure_and_allows_retry(self):
        class _FlakyProcess:
            stdin = None
            stderr = None

            def __init__(self):
                self.wait_timeouts = []

            def poll(self):
                return None

            def terminate(self):
                pass

            def kill(self):
                pass

            def wait(self, timeout=None):
                self.wait_timeouts.append(timeout)
                if len(self.wait_timeouts) <= 2:
                    raise subprocess.TimeoutExpired("fake", timeout)
                return 0

        proc = _FlakyProcess()
        self.assertFalse(check._terminate(proc))
        self.assertFalse(getattr(proc, "_cleaned_up", False))
        self.assertIn("not reaped", proc._cleanup_error)
        self.assertTrue(check._terminate(proc))
        self.assertTrue(proc._cleaned_up)
        self.assertEqual(proc.wait_timeouts, [2, 5, 2])

    def test_windows_job_assignment_precedes_readers_and_survives_leader_exit(self):
        events = []

        class _JobProcess(_Process):
            def wait(self, timeout=None):
                events.append("wait")
                return 0

        class _Backend:
            def assign(self, proc):
                events.append("assign")
                return 99

            def terminate(self, job):
                events.append("job-terminate")
                return True

            def close(self, job):
                events.append("job-close")
                return True

        proc = _JobProcess(["READY\n", "T 0\n", "T 1\n", "DONE 2 1 0 1 stop\n"])
        proc._handle = 77
        proc.stderr = None

        def popen(*args, **kwargs):
            events.append("popen")
            return proc

        def stderr_reader(p):
            events.append("reader")
            self.assertEqual(p._job_handle, 99)
            return None

        with patch.object(check.os, "name", "nt"), \
                patch.object(check, "_job_backend", _Backend()), \
                patch.object(check.subprocess, "Popen", side_effect=popen), \
                patch.object(check, "_stderr_reader", side_effect=stderr_reader):
            outs = check.engine_run("unused", [], None, {}, [[1]], 2, "test",
                                    startup_timeout=2, gen_timeout=2, quit_timeout=2)
        self.assertIsNone(check.completion_error(outs[0]))
        self.assertEqual(events[:3], ["popen", "assign", "reader"])
        self.assertLess(events.index("wait"), events.index("job-terminate"))
        self.assertLess(events.index("job-terminate"), events.index("job-close"))
        self.assertTrue(proc._cleaned_up)
        self.assertIsNone(proc._job_handle)

    def test_windows_fallback_limit_is_explicit(self):
        docs = "\n".join((check._line_queue.__doc__ or "", check._assign_job.__doc__ or ""))
        self.assertIn("partial", docs)
        self.assertIn("mock-tested only", docs)
        self.assertIn("immediately after Popen", docs)
        self.assertIn("not native Windows parity", docs)

    def test_usage_documents_timeout_flags(self):
        for flag in ("--startup-timeout", "--gen-timeout", "--quit-timeout"):
            self.assertIn(flag, check.__doc__)
        self.assertIn("86400", check.__doc__)

    def test_windows_no_job_never_taskkills_after_leader_reap(self):
        class _ReapedProcess:
            pid = 4321
            stdin = None
            stderr = None

            def poll(self):
                return 0

            def wait(self, timeout=None):
                raise AssertionError("a reaped leader must not be waited on again")

            def terminate(self):
                raise AssertionError("a reaped leader must not be terminated")

            def kill(self):
                raise AssertionError("a reaped leader must not be killed")

        proc = _ReapedProcess()
        with patch.object(check.os, "name", "nt"), \
                patch.object(check, "_job_backend", None), \
                patch.object(check.subprocess, "run") as run:
            self.assertFalse(check._terminate(proc))
        run.assert_not_called()
        self.assertFalse(getattr(proc, "_cleaned_up", False))

    def test_detached_posix_descendants_are_explicitly_out_of_scope(self):
        docs = "\n".join((check._group_kwargs.__doc__, check._signal_tree.__doc__,
                          check._terminate.__doc__))
        self.assertIn("setsid()", docs)
        self.assertIn("out of scope", docs)
        self.assertNotIn("whole tree", docs)
        self.assertNotIn("cannot outlive", docs)


class PostSpawnInterruptTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "real shebang engine and process-group cleanup")
    def run_interrupted_engine(self, text, interrupt):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "fake_engine.py"
            pidfile = Path(t) / "child.pid"
            script.write_text(text.replace("{python}", sys.executable))
            script.chmod(0o755)
            real_popen = check.subprocess.Popen
            procs = []

            def capturing(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                procs.append(proc)
                return proc

            with patch.object(check.subprocess, "Popen", side_effect=capturing), interrupt:
                with self.assertRaises(KeyboardInterrupt):
                    check.engine_run(str(script), [str(pidfile)], None, dict(os.environ), [[1, 2, 3]], 8, "test",
                                     startup_timeout=5, gen_timeout=5, quit_timeout=5)
            self.assertEqual(len(procs), 1)
            self.assertIsNotNone(procs[0].poll(), "engine leader survived post-spawn KeyboardInterrupt")
            child = int(pidfile.read_text().strip()) if pidfile.exists() else None
            _close_quietly(procs[0])
            return child

    def test_stderr_reader_creation_interrupt_cleans_real_engine(self):
        child = self.run_interrupted_engine(
            FAKE_UTF8_ENGINE, patch.object(check, "_stderr_reader", side_effect=KeyboardInterrupt))
        self.assertIsNone(child)

    def test_protocol_thread_start_interrupt_cleans_real_engine(self):
        real_start = threading.Thread.start
        calls = [0]

        def flaky_start(thread):
            calls[0] += 1
            if calls[0] == 2:
                raise KeyboardInterrupt
            return real_start(thread)

        child = self.run_interrupted_engine(
            FAKE_UTF8_ENGINE, patch.object(check.threading.Thread, "start", new=flaky_start))
        self.assertIsNone(child)

    def test_success_cleanup_interrupt_still_kills_same_group_descendant(self):
        child = self.run_interrupted_engine(
            FAKE_LINGER_ENGINE, patch.object(check, "_reap_group", side_effect=KeyboardInterrupt))
        self.assertIsNotNone(child)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _pid_running(child):
            time.sleep(0.05)
        self.assertFalse(_pid_running(child), f"descendant {child} survived interrupted success cleanup")



class ProtocolStateRegressionTests(unittest.TestCase):
    def make_script(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "engine.py"
        script.write_text(text.replace("{python}", sys.executable))
        script.chmod(0o755)
        return script

    def popen_capture(self):
        procs = []
        real_popen = check.subprocess.Popen

        def capturing(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            procs.append(proc)
            return proc

        return procs, patch.object(check.subprocess, "Popen", side_effect=capturing)

    def close_all(self, procs):
        for proc in procs:
            _close_quietly(proc)

    def run_wire(self, text, prompts=None, startup=2):
        script = self.make_script(text)
        procs, capture = self.popen_capture()
        try:
            with capture:
                return check.engine_run(str(script), [], None, dict(os.environ),
                                        prompts or [[1], [2]], 8, "test", startup_timeout=startup,
                                        gen_timeout=2, quit_timeout=2)
        finally:
            self.close_all(procs)

    def run_main(self, text, token_ids=None, prompts=None, extra_argv=(), vocab_size=128):
        script = self.make_script(text)
        config = json.dumps({"exe": str(script), "tokenizer": "/unused", "args": []})
        stdout, stderr = io.StringIO(), io.StringIO()
        procs, capture = self.popen_capture()
        tokenizer = _Tokenizer(vocab_size)
        if token_ids is not None:
            tokenizer.encode = lambda text, parse_special=True: list(token_ids)
        prompts = ["q1", "q2"] if prompts is None else prompts
        try:
            with capture, patch.object(check, "PROMPTS", prompts), \
                    patch.object(check.sys, "argv",
                                 ["mtp_greedy_check.py", "config.json", *extra_argv]), \
                    patch.object(check.Path, "read_text", return_value=config), \
                    patch.object(check.ST.Tokenizer, "from_dir", return_value=tokenizer), \
                    patch.object(check, "ChatTemplate", return_value=_Template()), \
                    contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = check.main()
            return rc, stdout.getvalue(), stderr.getvalue()
        finally:
            self.close_all(procs)

    def test_unsolicited_terminal_output_between_requests_never_parity(self):
        for extra in ("T 22\n", "DONE 1 1 0 1 stop\n", "ERR late\n"):
            with self.subTest(extra=extra):
                wire = repr("T 11\nDONE 1 1 0 1 stop\n" + extra)
                text = r'''#!{python}
import sys
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        sys.stdout.write(__WIRE__)
        sys.stdout.flush()
'''.replace("__WIRE__", wire)
                with self.assertRaises(check.EngineProtocolError) as raised:
                    self.run_wire(text)
                self.assertIn("unsolicited", str(raised.exception))

    def test_output_after_ready_before_first_gen_is_rejected(self):
        text = r'''#!{python}
import sys
print("READY", flush=True)
print("T 22", flush=True)
print("DONE 1 1 0 1 stop", flush=True)
for line in sys.stdin:
    pass
'''
        with self.assertRaises(check.EngineProtocolError) as raised:
            self.run_wire(text, prompts=[[1]])
        self.assertIn("unsolicited", str(raised.exception))

    def test_main_rejects_old_false_parity_wire(self):
        # The old paused reader used T11/T22 for the two prompts and left T33
        # unread.  Both engine runs therefore used to report parity (rc=0).
        text = r'''#!{python}
import sys
print("READY 4096 stop", flush=True)
count = 0
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        count += 1
        if count == 1:
            sys.stdout.write("T 11\nDONE 1 1 0 1 stop\n"
                             "T 22\nDONE 1 1 0 1 stop\n"
                             "T 33\nDONE 1 1 0 1 stop\n")
            sys.stdout.flush()
'''
        rc, out, err = self.run_main(text)
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn("unsolicited", err)
        self.assertNotIn("0 answers differ", out)
        self.assertNotIn("same (", out)

    def test_startup_terminal_lines_fail_immediately_with_diagnostics(self):
        cases = (("ERR early\n", True), ("ERR early\n", False),
                 ("DONE 0 1 0 1 stop\n", False))
        for line, exits in cases:
            with self.subTest(line=line, exits=exits):
                text = r'''#!{python}
import sys, time
sys.stderr.write("startup detail\n")
sys.stderr.flush()
sys.stdout.write(__LINE__)
sys.stdout.flush()
__EXIT__
'''.replace("__LINE__", repr(line)).replace(
                    "__EXIT__", "sys.exit(7)" if exits else "time.sleep(60)")
                start = time.monotonic()
                with self.assertRaises(check.EngineProtocolError) as raised:
                    self.run_wire(text, prompts=[[1]], startup=5)
                self.assertLess(time.monotonic() - start, 3)
                message = str(raised.exception)
                self.assertIn(line.split()[0], message)
                self.assertIn("startup detail", message)

    def test_ready_prefix_is_not_a_handshake(self):
        text = r'''#!{python}
import sys, time
print("READYBLAH", flush=True)
time.sleep(60)
'''
        with self.assertRaises(check.EngineProtocolError) as raised:
            self.run_wire(text, prompts=[[1]], startup=5)
        self.assertIn("malformed READY", str(raised.exception))



    @unittest.skipUnless(os.name == "posix", "POSIX pipe pump")
    def test_stale_pre_resume_output_after_write_is_rejected(self):
        # Inject after the pre-write drain and after the complete GEN writer,
        # but before RESUME.  Timing must not turn this stale T99 into a reply.
        reader_fd, writer_fd = os.pipe()
        reader = os.fdopen(reader_fd, "rb", buffering=0)
        q = check._ProtocolQueue(32, 4096)
        pump = check._PosixLinePump(q, reader, check.MAX_PROTOCOL_LINE)
        q._pump = pump                 # drive the real pump deterministically, no thread
        try:
            os.write(writer_fd, b"READY\n")
            with pump.lock:
                pump.read_available()
            self.assertEqual(
                check._get_line(q, time.monotonic() + 1, "startup", generation=0),
                "READY\n")
            generation = q.begin_request(reader)

            def finalizer():
                os.write(writer_fd, b"T 99\nDONE 1 1 0 1 stop\n")

            q.write_request(generation, lambda: None, finalizer=finalizer)
            self.assertEqual(q._state, "awaiting_ack")
            with pump.lock:
                pump.read_available()
            with self.assertRaises(check.EngineProtocolError) as raised:
                check._get_line(q, time.monotonic() + 1, "generation",
                                generation=generation)
            self.assertIn("before RESUME", str(raised.exception))
            self.assertIn("unsolicited", q.protocol_error or "")
            self.assertIn("T 99", q.protocol_error or "")
        finally:
            q.close()
            os.close(writer_fd)
            reader.close()

    @unittest.skipUnless(os.name == "posix", "POSIX pipe pump")
    def test_overlong_line_fails_wire_and_next_request_reports_overlong(self):
        reader_fd, writer_fd = os.pipe()
        reader = os.fdopen(reader_fd, "rb", buffering=0)
        q = check._ProtocolQueue(32, 4096)
        pump = check._PosixLinePump(q, reader, 64)      # small cap: one write overflows it
        q._pump = pump                 # drive the real pump deterministically, no thread
        try:
            os.write(writer_fd, b"READY\n")
            with pump.lock:
                pump.read_available()
            self.assertEqual(
                check._get_line(q, time.monotonic() + 1, "startup", generation=0),
                "READY\n")
            generation = q.begin_request(reader)
            q.write_request(generation, lambda: None)
            os.write(writer_fd, b"T " + b"1" * 100 + b"\n")
            with pump.lock:
                pump.read_available()
            with self.assertRaises(check.EngineProtocolError) as raised:
                check._get_line(q, time.monotonic() + 1, "generation",
                                generation=generation)
            self.assertIn("exceeds", str(raised.exception))
            self.assertTrue(raised.exception.fatal)
            # The next request must report the overlong line, not a masked
            # "expected idle state" error.
            with self.assertRaises(check.EngineProtocolError) as raised2:
                q.begin_request(reader)
            self.assertIn("exceeds", str(raised2.exception))
            self.assertNotIn("expected idle", str(raised2.exception))
        finally:
            q.close()
            os.close(writer_fd)
            reader.close()

    def test_informational_records_are_discarded_when_idle(self):
        q = check._ProtocolQueue(32, 4096)
        try:
            q.put_read("INFO context=4096\n")       # startup: discarded, READY still due
            self.assertTrue(q.empty())
            q.put_read("READY\n")
            self.assertEqual(
                check._get_line(q, time.monotonic() + 1, "startup", generation=0),
                "READY\n")
            q.put_read("NOTE between requests\n")   # idle: discarded, wire stays usable
            self.assertTrue(q.empty())
            self.assertIsNone(q.protocol_error)
            generation = q.begin_request(None)
            q.write_request(generation, lambda: None)
            q.put_read("RESUME 0\n")                  # acknowledgement: discard and activate
            self.assertEqual(q._state, "active")
            q.put_read("PP 1 4 0.5 100.0\n")         # active: discarded
            self.assertTrue(q.put_read(VALID_STAT + "\n"))
            q.put_read("T 11\n")
            q.put_read("DONE 1 1 0.0 1.0 stop\n")
            self.assertEqual(
                check._get_line(q, time.monotonic() + 1, "generation",
                                generation=generation), "T 11\n")
            self.assertEqual(
                check._get_line(q, time.monotonic() + 1, "generation",
                                generation=generation), "DONE 1 1 0.0 1.0 stop\n")
            q.complete_request(generation)
            self.assertIsNone(q.protocol_error)
        finally:
            q.close()

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_informational_records_are_accepted_across_the_session(self):
        # The repository engine emits INFO before READY, PP/REUSED/STAT/NOTE during
        # a request, and NOTE while quitting; none of them may fail the wire.
        text = r'''#!{python}
import sys
print("INFO context=4096 kv=fp16 engine=test", flush=True)
print("READY 4096 stop", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        print("NOTE sessions: closing", flush=True)
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print("PP 1 4 0.5 100.0", flush=True)
        print("REUSED 4", flush=True)
        toks = line.split()[-1].split(",")
        for i, tok in enumerate(toks):
            print(f"T {tok}", flush=True)
            if i % 2:
                print(__STAT__, flush=True)
        print("NOTE the turn ended stop", flush=True)
        print(f"DONE {len(toks)} {len(toks)} 0.0 1.0 stop", flush=True)
'''.replace("__STAT__", repr(VALID_STAT))
        outs = self.run_wire(text, prompts=[[1, 2, 3]])
        self.assertEqual(len(outs), 1)
        self.assertEqual(outs[0]["tokens"], [1, 2, 3])
        self.assertIsNone(check.completion_error(outs[0]))

    def test_structured_informational_record_grammar_is_enforced(self):
        valid = (
            "INFO garbage", "NOTE", "PP 1 4 0.5 100.0",
            "PP 1 4 0.5 100.0 1 0.25", "REUSED 0", "QUEUED 0", VALID_STAT,
        )
        for record in valid:
            with self.subTest(valid=record):
                self.assertIsNone(check._informational_error(record))
        invalid = (
            "PP garbage", "PP 1 4 0.5", "PP 1 4 0.5 100 1",
            "PP -1 4 0.5 100", "PP 1 4 nan 100", "PP 1 4 0.5 inf",
            "PP 1 4 0.5 100 nope 0.0", "REUSED nope", "REUSED -1",
            "REUSED 1 extra", "REUSED 9223372036854775808",
            "QUEUED garbage", "QUEUED -1", "QUEUED 1 extra",
            "QUEUED 18446744073709551616", "STAT garbage", "STAT tok_s=1.0",
            VALID_STAT.replace("ms_tok=100.0", "ms_tok=nan"),
            VALID_STAT.replace("ms_tok=100.0", "ms_tok=inf"),
            VALID_STAT.replace("vram_used=1", "vram_used=-1"),
            VALID_STAT.replace("spec_acc=1", "spec_acc=nope"),
            VALID_STAT.replace("ms_tok=", "wrong="),
        )
        for record in invalid:
            with self.subTest(invalid=record):
                error = check._informational_error(record)
                self.assertIsNotNone(error)
                self.assertIn("malformed", error)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_malformed_informational_records_exit_nonzero(self):
        for record in ("PP garbage", "REUSED nope", "STAT garbage", "QUEUED garbage"):
            with self.subTest(record=record):
                text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print(__RECORD__, flush=True)
        print("T 11", flush=True)
        print("DONE 1 1 0 1 stop", flush=True)
'''.replace("__RECORD__", repr(record))
                rc, out, err = self.run_main(
                    text, token_ids=[1], prompts=["q"],
                    extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
                combined = out + err
                self.assertNotEqual(rc, 0, combined)
                self.assertIn(f"malformed {record.split()[0]}", combined)
                self.assertIn(record, combined)
                self.assertNotIn("same (", out)
                self.assertNotIn("0 answers differ", combined)


    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_first_active_parse_error_survives_later_output(self):
        def engine(body):
            return r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
__BODY__'''.replace("__BODY__", body)

        later = '''        print("T nope", flush=True)
        print("BOGUS later", flush=True)
        print("DONE 0 1 0 1 stop", flush=True)
'''
        eof = '''        print("T nope", flush=True)
        sys.exit(0)
'''
        overflow = '''        print("T nope", flush=True)
        for i in range(9):
            print(f"T {i}", flush=True)
        print("DONE 9 1 0 1 stop", flush=True)
'''
        outs = self.run_wire(engine(later), prompts=[[1]])
        completion = outs[0]
        self.assertEqual(completion.get("parse_error"), "malformed T token id")

        with self.assertRaises(check.EngineFailure) as raised:
            self.run_wire(engine(eof), prompts=[[1]])
        message = str(raised.exception)
        self.assertIn("malformed T token id", message)
        self.assertNotIn("generation 1: EOF before DONE/ERR", message)

        outs = self.run_wire(engine(overflow), prompts=[[1]])
        completion = outs[0]
        self.assertTrue(completion.get("parse_error", "").startswith("malformed T token id"))

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_unknown_and_blank_active_lines_are_parse_errors(self):
        for extra, diagnostic in (("BOGUS garbage\n", "unknown protocol line"),
                                  ("\n", "blank protocol line")):
            with self.subTest(extra=extra):
                text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print("T 11", flush=True)
        sys.stdout.write(__EXTRA__)
        sys.stdout.flush()
        print("DONE 1 1 0.0 1.0 stop", flush=True)
'''.replace("__EXTRA__", repr(extra))
                outs = self.run_wire(text, prompts=[[1]])
                self.assertIn(diagnostic, outs[0].get("parse_error", ""))
                self.assertIsNotNone(check.completion_error(outs[0]))
                rc, out, err = self.run_main(text, token_ids=[1], prompts=["q1"])
                self.assertNotEqual(rc, 0, out + err)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_gen_payload_carries_the_clamped_token_limit(self):
        # max_new above the hard cap must reach the wire clamped to 4096, and a
        # full 4096-token answer is accepted (not flagged as a token overflow).
        with tempfile.TemporaryDirectory() as t:
            log = Path(t) / "gen.log"
            script = Path(t) / "engine.py"
            script.write_text(r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        with open(sys.argv[2], "a") as f:
            f.write(line)
        limit = int(line.split()[1])
        toks = line.split()[-1].split(",")
        for tok in toks[:limit]:
            print(f"T {tok}", flush=True)
        print(f"DONE {min(len(toks), limit)} {len(toks)} 0.0 1.0 stop", flush=True)
'''.replace("{python}", sys.executable))
            script.chmod(0o755)
            procs, capture = self.popen_capture()
            try:
                with capture:
                    outs = check.engine_run(str(script), [str(log)], None, dict(os.environ),
                                            [list(range(5000))], 5000, "test",
                                            startup_timeout=10, gen_timeout=10, quit_timeout=5)
            finally:
                self.close_all(procs)
            gen_line = log.read_text().strip()
            self.assertTrue(gen_line.startswith("GEN 4096 "), gen_line[:80])
            self.assertEqual(len(outs[0]["tokens"]), 4096)
            self.assertIsNone(check.completion_error(outs[0]))

    @unittest.skipUnless(os.name == "posix", "POSIX pipe pump")
    def test_pre_gen_output_between_begin_and_write_is_rejected(self):
        reader_fd, writer_fd = os.pipe()
        reader = os.fdopen(reader_fd, "rb", buffering=0)
        q = check._ProtocolQueue(32, 4096)
        pump = check._PosixLinePump(q, reader, check.MAX_PROTOCOL_LINE)
        q._pump = pump                 # drive the real pump deterministically, no thread
        try:
            os.write(writer_fd, b"READY\n")
            with pump.lock:
                pump.read_available()
            self.assertEqual(
                check._get_line(q, time.monotonic() + 1, "startup", generation=0),
                "READY\n")
            generation = q.begin_request(reader)
            os.write(writer_fd, b"T 9\n")
            with self.assertRaises(check.EngineProtocolError) as raised:
                q.write_request(generation, lambda: None)
                check._get_line(q, time.monotonic() + 1, "generation",
                                generation=generation)
            self.assertIn("unsolicited", str(raised.exception))
            self.assertIn("unsolicited", q.protocol_error or "")
        finally:
            q.close()
            os.close(writer_fd)
            reader.close()

    @unittest.skipUnless(os.name == "posix", "POSIX readable-pipe check")
    def test_fallback_readable_partial_output_is_rejected(self):
        reader_fd, writer_fd = os.pipe()
        reader = os.fdopen(reader_fd, "rb", buffering=0)
        q = check._ProtocolQueue(32, 4096)       # deliberately no shared pump
        try:
            q.put_read("READY\n")
            self.assertEqual(
                check._get_line(q, time.monotonic() + 1, "startup", generation=0),
                "READY\n")
            generation = q.begin_request(reader)
            os.write(writer_fd, b"T 9")             # readable, but no newline yet
            with self.assertRaises(check.EngineProtocolError) as raised:
                q.write_request(generation, lambda: None)
            self.assertIn("unsolicited", str(raised.exception))
        finally:
            q.close()
            os.close(writer_fd)
            reader.close()

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_blocked_gen_write_pre_response_never_parity(self):
        big = list(range(30000))
        with self.assertRaises(check.EngineProtocolError) as raised:
            self.run_wire(FAKE_PRE_GEN_BLOCKED_ENGINE, prompts=[big])
        self.assertIn("unsolicited", str(raised.exception))

        rc, out, err = self.run_main(
            FAKE_PRE_GEN_BLOCKED_ENGINE, token_ids=big, prompts=["q"],
            extra_argv=["--max-new", "8", "--gen-timeout", "5", "--quit-timeout", "2"])
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn("unsolicited", err)
        self.assertNotIn("0 answers differ", out + err)
        self.assertNotIn("same (", out)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_pre_commit_resume_response_never_parity(self):
        big = list(range(30000))
        with self.assertRaises(check.EngineProtocolError) as raised:
            self.run_wire(FAKE_PRE_COMMIT_RESUME_ENGINE, prompts=[big])
        self.assertIn("pre-GEN", str(raised.exception))

        rc, out, err = self.run_main(
            FAKE_PRE_COMMIT_RESUME_ENGINE, token_ids=big, prompts=["q"],
            extra_argv=["--self", "--max-new", "8", "--gen-timeout", "5", "--quit-timeout", "2"])
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn("pre-GEN", err)
        self.assertNotIn("0 answers differ", out + err)
        self.assertNotIn("same (", out)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_response_records_before_resume_exit_nonzero(self):
        for record in ("PP 1 4 0.5 100.0", "REUSED 4"):
            with self.subTest(record=record):
                text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print(__RECORD__, flush=True)
        print("RESUME 0", flush=True)
        print("T 11", flush=True)
        print("DONE 1 1 0 1 stop", flush=True)
'''.replace("__RECORD__", repr(record))
                rc, out, err = self.run_main(
                    text, token_ids=[1], prompts=["q"],
                    extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
                combined = out + err
                self.assertNotEqual(rc, 0, combined)
                self.assertIn("before RESUME", combined)
                self.assertIn(record.split()[0], combined)
                self.assertNotIn("same (", out)
                self.assertNotIn("0 answers differ", combined)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_invalid_completion_diagnostics_survive_process_exit(self):
        cases = (
            ("ERR engine exploded\n", 1, "engine exploded"),
            ("T 11\nDONE 1 1 0 1 stop", 3, "unterminated"),
            ("T 11\nDONE 1 1 0 1 stop", 0, "unterminated"),
            ("DONE nope\n", 4, "malformed DONE"),
            ("T 11\nDONE 2 1 0 1 stop\n", 5, "does not match"),
            ("T 11\nDONE 1 1 0 1 cancel\n", 6, "cancel"),
        )
        for wire, exit_code, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic, exit_code=exit_code):
                text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        sys.stdout.write(__WIRE__)
        sys.stdout.flush()
        sys.exit(__EXIT__)
'''.replace("__WIRE__", repr(wire)).replace("__EXIT__", str(exit_code))
                rc, out, err = self.run_main(
                    text, token_ids=[1], prompts=["q"],
                    extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "1"])
                combined = out + err
                self.assertNotEqual(rc, 0, combined)
                self.assertIn(diagnostic, combined)
                self.assertNotIn("after valid output", combined)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_prior_invalid_diagnostic_survives_valid_reference_and_quit_exit(self):
        text = r'''#!{python}
import sys
print("READY", flush=True)
count = 0
for line in sys.stdin:
    if line.startswith("GEN"):
        count += 1
        print("RESUME 0", flush=True)
        print("T 11", flush=True)
        generated = 2 if count == 1 else 1
        print(f"DONE {generated} 0 0 1 stop", flush=True)
    elif line.startswith("QUIT"):
        sys.exit(7)
'''
        rc, out, err = self.run_main(
            text, token_ids=[1], prompts=["q"],
            extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertIn("does not match", combined)
        self.assertIn("generation 1", combined)
        self.assertNotIn("after valid output", combined)


class _ExitStdout:
    """Release valid responses, then hold the trailing record until reader join."""

    def __init__(self, trailing, done, responses):
        self.trailing = trailing
        self.done = done
        self.responses = responses
        self.items = queue.Queue()
        self.release_trailing = threading.Event()
        self.trailing_marker = object()
        self._gen_partial = False

    def notify(self, text):
        if text.startswith("GEN"):
            self._gen_partial = not text.endswith("\n")
        elif not self._gen_partial:
            return
        if not text.endswith("\n"):
            return
        self._gen_partial = False
        for line in ("RESUME 0\n", "T 11\n", self.done):
            self.items.put(line)
        self.responses -= 1
        if self.responses == 0:
            self.items.put(self.trailing_marker if self.trailing is not None else None)

    def __iter__(self):
        yield "READY\n"
        while True:
            item = self.items.get()
            if item is None:
                return
            if item is self.trailing_marker:
                self.release_trailing.wait(2)
                yield self.trailing
                return
            yield item

    def close(self):
        self.release_trailing.set()
        self.items.put(None)


class _ExitProcess:
    def __init__(self, stdout, early_rc=None, quit_rc=7):
        self.stdout = stdout
        self.stdin = _Stdin()
        self.stdin.on_write = stdout.notify
        self.stderr = None
        self.pid = None
        self.rc = early_rc
        self.quit_rc = quit_rc

    def poll(self):
        return self.rc

    def wait(self, timeout=None):
        if self.rc is None:
            self.rc = self.quit_rc
        return self.rc

    def terminate(self):
        if self.rc is None:
            self.rc = self.quit_rc
        self.stdout.close()

    def kill(self):
        self.terminate()


class _JoinGate:
    def __init__(self, thread, release, release_on_join=True):
        self.thread = thread
        self.release = release
        self.release_on_join = release_on_join

    def join(self, timeout=None):
        if self.release_on_join:
            self.release.set()
        return self.thread.join(timeout)

    def is_alive(self):
        return self.thread.is_alive()


class ExitDrainRegressionTests(unittest.TestCase):
    responses = 1

    def invoke_engine(self):
        return check.engine_run("unused", [], None, {}, [[1]], 8, "test",
                                startup_timeout=1, gen_timeout=1, quit_timeout=1)

    def run_exit(self, trailing, early, done="DONE 1 1 0 1 stop\n", release_on_join=True):
        stdout = _ExitStdout(trailing, done, self.responses)
        proc = _ExitProcess(stdout, early_rc=3 if early else None, quit_rc=7)
        real_line_queue = check._line_queue
        queues = []

        def controlled(stream, **kwargs):
            q = real_line_queue(stream, **kwargs)
            q.thread = _JoinGate(q.thread, stdout.release_trailing, release_on_join)
            queues.append(q)
            return q

        try:
            with patch.object(check.subprocess, "Popen", return_value=proc), \
                    patch.object(check, "_line_queue", side_effect=controlled), \
                    patch.object(check, "STDERR_DRAIN_TIMEOUT", 0.02):
                with self.assertRaises(check.EngineFailure) as raised:
                    self.invoke_engine()
            return str(raised.exception)
        finally:
            stdout.close()
            for q in queues:
                q.thread.join(timeout=1)

    @unittest.skipUnless(os.name == "posix", "controlled POSIX exit cleanup")
    def test_early_exit_preserves_trailing_and_completion_diagnostics(self):
        cases = (
            ("ERR trailing exploded\n", "DONE 1 1 0 1 stop\n", "trailing exploded"),
            ("DONE 1 1 0 1 stop", "DONE 1 1 0 1 stop\n", "unterminated"),
            ("DONE nope\n", "DONE 1 1 0 1 stop\n", "DONE nope"),
            (None, "DONE 2 1 0 1 stop\n", "does not match"),
            (None, "DONE 1 1 0 1 cancel\n", "cancel"),
        )
        for trailing, done, expected in cases:
            with self.subTest(expected=expected):
                message = self.run_exit(trailing, early=True, done=done)
                self.assertIn(expected, message)
                self.assertNotIn("after valid output", message)

    @unittest.skipUnless(os.name == "posix", "controlled POSIX exit cleanup")
    def test_post_quit_nonzero_preserves_trailing_and_completion_diagnostics(self):
        cases = (
            ("ERR trailing exploded\n", "DONE 1 1 0 1 stop\n", "trailing exploded"),
            ("DONE 1 1 0 1 stop", "DONE 1 1 0 1 stop\n", "unterminated"),
            ("DONE nope\n", "DONE 1 1 0 1 stop\n", "DONE nope"),
            (None, "DONE 2 1 0 1 stop\n", "does not match"),
            (None, "DONE 1 1 0 1 cancel\n", "cancel"),
        )
        for trailing, done, expected in cases:
            with self.subTest(expected=expected):
                message = self.run_exit(trailing, early=False, done=done)
                self.assertIn(expected, message)
                self.assertNotIn("after valid output", message)

    @unittest.skipUnless(os.name == "posix", "controlled POSIX exit cleanup")
    def test_exit_drain_timeout_reports_uncertainty(self):
        for early in (True, False):
            with self.subTest(early=early):
                message = self.run_exit(
                    "ERR trailing exploded\n", early=early, release_on_join=False)
                self.assertIn("exit diagnostic uncertainty", message)
                self.assertNotIn("after valid output", message)

    def test_stderr_tail_snapshots_are_thread_safe(self):
        tail = check._StderrTail()
        barrier = threading.Barrier(2)

        def writer():
            barrier.wait()
            for i in range(5000):
                tail.append(f"line {i}")

        thread = threading.Thread(target=writer)
        thread.start()
        barrier.wait()
        for _ in range(5000):
            check._tail_text(tail)
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(tail.snapshot()[-1], "line 4999")


class _FreshGroupProcess:
    pid = 4321
    stdin = None
    stderr = None

    def __init__(self):
        self.rc = None
        self.calls = []

    def poll(self):
        return self.rc

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")

    def wait(self, timeout=None):
        self.calls.append(("wait", timeout))
        self.rc = 0
        return 0


class _FreshBackend:
    def __init__(self, terminate=(), close=()):
        self.terminate_results = list(terminate)
        self.close_results = list(close)
        self.terminate_calls = 0
        self.close_calls = 0

    @staticmethod
    def _result(results):
        if not results:
            return True
        result = results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    def terminate(self, job):
        self.terminate_calls += 1
        return self._result(self.terminate_results)

    def close(self, job):
        self.close_calls += 1
        return self._result(self.close_results)


class _FreshJobProcess:
    pid = 4321
    stdin = None
    stderr = None

    def __init__(self, backend):
        self._job_handle = 99
        self._job_backend = backend
        self.calls = []

    def poll(self):
        return 0

    def wait(self, timeout=None):
        self.calls.append(("wait", timeout))
        return 0

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")


class ContainmentFaultRegressionTests(unittest.TestCase):
    cleanup_name = "_terminate"

    def cleanup(self, proc):
        return getattr(check, self.cleanup_name)(proc)

    def test_posix_group_errors_stop_leader_but_never_count_as_containment(self):
        for error in (PermissionError("denied"), OSError("group failed")):
            with self.subTest(error=type(error).__name__):
                proc = _FreshGroupProcess()
                with patch.object(check.os, "name", "posix"), \
                        patch.object(check.os, "killpg", side_effect=error):
                    self.assertFalse(check._signal_tree(proc, kill=True, leader_gone=False))
                self.assertIn("kill", proc.calls)
                self.assertFalse(getattr(proc, "_containment_done", False))
                self.assertFalse(getattr(proc, "_cleaned_up", False))
                self.assertTrue(getattr(proc, "_cleanup_error", None))

    def test_posix_group_failure_and_successful_retry(self):
        for error in (PermissionError("denied"), OSError("group failed")):
            with self.subTest(error=type(error).__name__):
                proc = _FreshGroupProcess()
                with patch.object(check.os, "name", "posix"), \
                        patch.object(check.os, "killpg", side_effect=[error, error, None, None]) as killpg:
                    self.assertFalse(self.cleanup(proc))
                    self.assertFalse(getattr(proc, "_containment_done", False))
                    self.assertFalse(getattr(proc, "_cleaned_up", False))
                    self.assertTrue(getattr(proc, "_cleanup_error", None))
                    self.assertTrue(self.cleanup(proc))
                self.assertEqual(killpg.call_count, 4)
                self.assertTrue(proc._containment_done)
                self.assertTrue(proc._cleaned_up)
                self.assertIsNone(proc._cleanup_error)


class WindowsJobRegressionTests(unittest.TestCase):
    cleanup_name = "_terminate"

    def cleanup(self, proc):
        return getattr(check, self.cleanup_name)(proc)

    def test_terminate_requires_literal_true_and_preserves_handle(self):
        for result in (0, None, False, 1, OSError("boom")):
            with self.subTest(result=result):
                backend = _FreshBackend(terminate=[result])
                proc = _FreshJobProcess(backend)
                self.assertFalse(check._terminate_job(proc))
                self.assertEqual(proc._job_handle, 99)
                self.assertIs(proc._job_backend, backend)
                self.assertFalse(getattr(proc, "_containment_done", False))
                self.assertFalse(getattr(proc, "_cleaned_up", False))
                self.assertTrue(proc._cleanup_error)

    def test_terminate_successful_retry(self):
        backend = _FreshBackend(terminate=[0, None, False, OSError("boom"), True])
        proc = _FreshJobProcess(backend)
        for _ in range(4):
            self.assertFalse(check._terminate_job(proc))
            self.assertEqual(proc._job_handle, 99)
        self.assertTrue(check._terminate_job(proc))
        self.assertEqual(backend.terminate_calls, 5)

    def test_close_requires_literal_true_and_preserves_handle(self):
        for result in (0, None, False, 1, OSError("boom")):
            with self.subTest(result=result):
                backend = _FreshBackend(close=[result])
                proc = _FreshJobProcess(backend)
                self.assertFalse(check._close_job(proc))
                self.assertEqual(proc._job_handle, 99)
                self.assertIs(proc._job_backend, backend)
                self.assertFalse(getattr(proc, "_job_closed", False))
                self.assertTrue(proc._cleanup_error)

    def test_close_successful_retry(self):
        backend = _FreshBackend(close=[0, None, False, OSError("boom"), True])
        proc = _FreshJobProcess(backend)
        for _ in range(4):
            self.assertFalse(check._close_job(proc))
            self.assertEqual(proc._job_handle, 99)
        self.assertTrue(check._close_job(proc))
        self.assertIsNone(proc._job_handle)
        self.assertTrue(proc._job_closed)
        self.assertEqual(backend.close_calls, 5)

    def test_cleanup_retries_close_without_losing_containment(self):
        backend = _FreshBackend(terminate=[True, True], close=[0, True])
        proc = _FreshJobProcess(backend)
        with patch.object(check.os, "name", "nt"):
            self.assertFalse(self.cleanup(proc))
            self.assertEqual(proc._job_handle, 99)
            self.assertFalse(getattr(proc, "_cleaned_up", False))
            self.assertTrue(self.cleanup(proc))
        self.assertTrue(proc._cleaned_up)
        self.assertIsNone(proc._job_handle)

    def test_confirmed_containment_without_handle_needs_no_extra_flag(self):
        backend = _FreshBackend()
        proc = _FreshJobProcess(backend)
        proc._job_handle = None
        proc._job_backend = None
        proc._containment_done = True
        with patch.object(check.os, "name", "nt"):
            self.assertTrue(self.cleanup(proc))
        self.assertTrue(proc._cleaned_up)
        self.assertEqual(backend.terminate_calls, 0)
        self.assertEqual(backend.close_calls, 0)

    def test_interrupt_after_successful_close_retries_as_success(self):
        backend = _FreshBackend(terminate=[True], close=[True])
        proc = _FreshJobProcess(backend)
        with patch.object(check.os, "name", "nt"):
            self.assertTrue(check._reap_group(proc))
            real_close = check._close_job

            def close_then_interrupt(process):
                real_close(process)
                raise KeyboardInterrupt

            with patch.object(check, "_close_job", side_effect=close_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    check._close_job(proc)
            self.assertIsNone(proc._job_handle)
            self.assertTrue(proc._job_closed)
            self.assertFalse(getattr(proc, "_cleaned_up", False))
            self.assertTrue(self.cleanup(proc))
        self.assertTrue(proc._cleaned_up)
        self.assertIsNone(proc._cleanup_error)
        self.assertEqual(backend.terminate_calls, 1)
        self.assertEqual(backend.close_calls, 1)



class WaitFaultRegressionTests(unittest.TestCase):
    cleanup_name = "_terminate"
    term_timeout = 2
    kill_timeout = 5

    def assert_wait_fault(self, fail_at):
        class _Process:
            stdin = None
            stderr = None

            def __init__(self, fail_at):
                self.fail_at = fail_at
                self.wait_timeouts = []
                self.poll_calls = 0

            def poll(self):
                self.poll_calls += 1
                return None

            def terminate(self):
                pass

            def kill(self):
                pass

            def wait(self, timeout=None):
                self.wait_timeouts.append(timeout)
                if len(self.wait_timeouts) == self.fail_at:
                    raise OSError("injected wait failure")
                raise subprocess.TimeoutExpired("fake", timeout)

        proc = _Process(fail_at)
        signals = []

        def fake_signal(process, kill=False, leader_gone=False):
            signals.append((kill, leader_gone))
            return True

        with patch.object(check, "_signal_tree", side_effect=fake_signal):
            self.assertFalse(getattr(check, self.cleanup_name)(proc))
        self.assertEqual(proc.wait_timeouts, [self.term_timeout, self.kill_timeout])
        self.assertEqual([kill for kill, _ in signals], [False, True])
        self.assertFalse(getattr(proc, "_cleaned_up", False))
        self.assertFalse(getattr(proc, "_containment_done", False))
        self.assertIn("OSError", proc._cleanup_error)
        self.assertIn("wait", proc._cleanup_error)
        self.assertGreaterEqual(proc.poll_calls, 1)

    def test_first_wait_oserror_still_escalates(self):
        self.assert_wait_fault(1)

    def test_second_wait_oserror_still_escalates(self):
        self.assert_wait_fault(2)


class TimeoutWaitRegressionTests(unittest.TestCase):
    def test_queue_wait_overflow_is_timeout(self):
        class _OverflowQueue:
            done = False
            overflow = False
            ended = False

            def empty(self):
                return False

            def raise_if_failed(self, what):
                pass

            def get(self, block=True, timeout=None):
                raise OverflowError("too large")

        with self.assertRaises(check.EngineTimeout):
            check._get_line(_OverflowQueue(), time.monotonic() + check.MAX_TIMEOUT_SECONDS, "read")

    def test_wait_slices_are_capped_and_overflow_is_controlled(self):
        proc = _FreshGroupProcess()
        result = check._wait_with_deadline(
            proc, time.monotonic() + check.MAX_TIMEOUT_SECONDS, "wait")
        self.assertEqual(result, 0)
        wait_timeout = proc.calls[0][1]
        self.assertGreater(wait_timeout, 0)
        self.assertLessEqual(wait_timeout, check.MAX_WAIT_SECONDS)

        class _OverflowWait:
            def wait(self, timeout=None):
                raise OverflowError("too large")

        with self.assertRaises(check.EngineTimeout):
            check._wait_with_deadline(
                _OverflowWait(), time.monotonic() + check.MAX_TIMEOUT_SECONDS, "wait")


class AcknowledgementDeadlineDiagnosticRegressionTests(unittest.TestCase):
    make_script = ProtocolStateRegressionTests.make_script
    popen_capture = ProtocolStateRegressionTests.popen_capture
    close_all = ProtocolStateRegressionTests.close_all
    run_wire = ProtocolStateRegressionTests.run_wire

    def run_with_process(self, proc):
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            return check.engine_run("unused", [], None, {}, [[1]], 8, "test", startup_timeout=1, gen_timeout=0.05, quit_timeout=0.05)

    def ready_queue(self):
        q = check._ProtocolQueue(32, 4096)
        q.put_read("INFO before READY\n")
        q.put_read("READY\n")
        self.assertEqual(
            check._get_line(q, time.monotonic() + 1, "startup", generation=0),
            "READY\n")
        return q

    def active_queue(self):
        q = self.ready_queue()
        generation = q.begin_request(None)
        q.write_request(generation, lambda: None)
        self.assertEqual(q._state, "awaiting_ack")
        q.put_read("RESUME 0\n")
        self.assertEqual(q._state, "active")
        return q, generation

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_fast_resume_then_done_is_accepted_repeatedly(self):
        text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print("T 11", flush=True)
        print("DONE 1 1 0 1 stop", flush=True)
'''
        outs = self.run_wire(text, prompts=[[1] for _ in range(40)])
        self.assertEqual(len(outs), 40)
        for out in outs:
            self.assertIsNone(check.completion_error(out))

    def test_pre_resume_records_are_fatal_and_err_is_terminal(self):
        for line in ("T 99\n", "DONE 1 1 0 1 stop\n", "PP 1 4 0.5 100.0\n",
                     "REUSED 4\n", VALID_STAT + "\n", "QUEUED 1\n",
                     "BOGUS garbage\n", "\n"):
            with self.subTest(line=line):
                q = self.ready_queue()
                try:
                    generation = q.begin_request(None)
                    q.write_request(generation, lambda: None)
                    self.assertFalse(q.put_read(line))
                    with self.assertRaises(check.EngineProtocolError) as raised:
                        q.raise_if_failed("generation")
                    self.assertIn("before RESUME", str(raised.exception))
                    self.assertTrue(raised.exception.fatal)
                finally:
                    q.close()
        q = self.ready_queue()
        try:
            generation = q.begin_request(None)
            q.write_request(generation, lambda: None)
            self.assertTrue(q.put_read("ERR request failed\n"))
            self.assertEqual(q._state, "idle")
            self.assertEqual(
                check._get_line(q, time.monotonic() + 1, "generation",
                                generation=generation), "ERR request failed\n")
            q.complete_request(generation)
            self.assertIsNone(q.protocol_error)
        finally:
            q.close()

    def test_informational_records_and_duplicate_resume_are_explicit(self):
        q = self.ready_queue()
        try:
            generation = q.begin_request(None)
            q.write_request(generation, lambda: None)
            self.assertTrue(q.put_read("INFO before acknowledgement\n"))
            self.assertTrue(q.put_read("NOTE before acknowledgement\n"))
            self.assertTrue(q.put_read("RESUME 0\n"))
            self.assertEqual(q._state, "active")
            self.assertTrue(q.put_read("PP 1 4 0.5 100.0\n"))
            self.assertTrue(q.put_read("REUSED 4\n"))
            self.assertFalse(q.put_read("RESUME 0\n"))
            self.assertIn("duplicate RESUME", q.protocol_error or "")
        finally:
            q.close()

    def test_partial_and_overlong_state_matrix_preserves_first_cause(self):
        for state in ("startup", "idle", "awaiting_ack", "active", "shutdown"):
            for marker, expected in ((("__partial__", "bad"), "unterminated"),
                                     (("__toobig__", 64), "exceeds")):
                with self.subTest(state=state, marker=marker[0]):
                    generation = None
                    if state == "startup":
                        q = check._ProtocolQueue(32, 4096)
                    elif state == "idle":
                        q = self.ready_queue()
                    elif state == "awaiting_ack":
                        q = self.ready_queue()
                        generation = q.begin_request(None)
                        q.write_request(generation, lambda: None)
                    elif state == "active":
                        q, generation = self.active_queue()
                    else:
                        q = self.ready_queue()
                        q.finish()
                    try:
                        q.put_read(marker)
                        first_error = q.protocol_error
                        q.put_read("DONE 1 1 0 1 stop\n")
                        q.put_read("BOGUS later\n")
                        self.assertEqual(q.protocol_error, first_error)
                        if state == "active" and marker[0] == "__partial__":
                            with self.assertRaises(check.EngineProtocolError) as raised:
                                check._get_line(q, time.monotonic() + 1, "generation",
                                                generation=generation)
                            self.assertFalse(raised.exception.fatal)
                        else:
                            with self.assertRaises(check.EngineProtocolError) as raised:
                                q.raise_if_failed(state)
                            self.assertTrue(raised.exception.fatal)
                        message = str(raised.exception)
                        self.assertIn(expected, message)
                        self.assertNotIn("expected READY", message)
                        self.assertNotIn("unsolicited output while", message)
                    finally:
                        q.close()

    def test_active_diagnostic_preserves_prior_wire_order(self):
        for marker, expected, fatal in ((("__partial__", "bad"), "unterminated", False),
                                        (("__toobig__", 64), "exceeds", True)):
            with self.subTest(marker=marker[0]):
                q, generation = self.active_queue()
                try:
                    self.assertTrue(q.put_read("T 11\n"))
                    q.put_read(marker)
                    first_error = q.protocol_error
                    q.put_read("DONE 1 1 0 1 stop\n")
                    q.put_read("BOGUS later\n")
                    self.assertEqual(q.protocol_error, first_error)
                    self.assertEqual(
                        check._get_line(q, time.monotonic() + 1, "generation",
                                        generation=generation), "T 11\n")
                    with self.assertRaises(check.EngineProtocolError) as raised:
                        check._get_line(q, time.monotonic() + 1, "generation",
                                        generation=generation)
                    self.assertIn(expected, str(raised.exception))
                    self.assertEqual(raised.exception.fatal, fatal)
                    self.assertNotIn("unsolicited", str(raised.exception))
                finally:
                    q.close()

    def test_writing_state_rejects_all_output_before_commit(self):
        for line in ("RESUME 0\n", "T 11\n", "DONE 1 1 0 1 stop\n",
                     "INFO early\n", "\n"):
            with self.subTest(line=line):
                q = self.ready_queue()
                try:
                    q.begin_request(None)
                    self.assertEqual(q._state, "writing")
                    self.assertFalse(q.put_read(line))
                    self.assertIn("pre-GEN", q.protocol_error or "")
                finally:
                    q.close()

    def test_blocked_flush_newline_honors_deadline(self):
        read_fd, write_fd = os.pipe()
        class _WritableFlushBlocked:
            def __init__(self, fd):
                self.fd = fd
            def fileno(self):
                return self.fd
            def write(self, text):
                return len(text)
            def flush(self):
                time.sleep(1)
        proc = types.SimpleNamespace(
            stdin=_WritableFlushBlocked(write_fd), poll=lambda: None)
        start = time.monotonic()
        try:
            with self.assertRaises(check.EngineTimeout):
                check._write_newline(proc, time.monotonic() + 0.05, "GEN", [])
            self.assertLess(time.monotonic() - start, 0.75)
        finally:
            os.close(read_fd)
            os.close(write_fd)

    def test_blocked_final_newline_flush_honors_deadline(self):
        class _FinalFlushBlockedStdin(_Stdin):
            def __init__(self):
                super().__init__()
                self.last_write = ""
            def write(self, text):
                self.last_write = text
                if getattr(self, "on_write", None) is not None:
                    self.on_write(text)
                return len(text)
            def flush(self):
                if self.last_write == "\n":
                    time.sleep(1)
        proc = _TimeoutProcess(["READY\n"], stdin=_FinalFlushBlockedStdin())
        start = time.monotonic()
        with self.assertRaises(check.EngineTimeout):
            self.run_with_process(proc)
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertTrue(proc.terminated or proc.killed)

    def test_complete_gen_write_with_blocked_flush_honors_deadline(self):
        class _FlushBlockedStdin(_Stdin):
            def write(self, text):
                if getattr(self, "on_write", None) is not None:
                    self.on_write(text)
                return len(text)
            def flush(self):
                time.sleep(1)
        proc = _TimeoutProcess(["READY\n"], stdin=_FlushBlockedStdin())
        start = time.monotonic()
        with self.assertRaises(check.EngineTimeout):
            self.run_with_process(proc)
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertTrue(proc.terminated or proc.killed)


class ReviewFindingRegressionTests(unittest.TestCase):
    """Regressions for the GEN commit contract, RESUME bounds, and fatal cleanup."""

    make_script = ProtocolStateRegressionTests.make_script
    popen_capture = ProtocolStateRegressionTests.popen_capture
    close_all = ProtocolStateRegressionTests.close_all
    run_wire = ProtocolStateRegressionTests.run_wire
    run_main = ProtocolStateRegressionTests.run_main

    def ready_queue(self):
        q = check._ProtocolQueue(32, 4096)
        q.put_read("READY\n")
        self.assertEqual(
            check._get_line(q, time.monotonic() + 1, "startup", generation=0),
            "READY\n")
        return q

    def gen_harness(self):
        q = self.ready_queue()
        self.addCleanup(q.close)
        pump = types.SimpleNamespace(
            lock=threading.Lock(), buffer=bytearray(), discarding=False,
            read_available=lambda: None)
        q._pump = pump
        proc = types.SimpleNamespace(
            stdin=types.SimpleNamespace(fileno=lambda: 77))
        generation = q.begin_request(None, prompt_len=1)
        return q, proc, generation

    def run_response_main(self, response, extra_argv=(), vocab_size=128):
        text = r"""#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        sys.stdout.write(__RESPONSE__)
        sys.stdout.flush()
""".replace("__RESPONSE__", repr(response))
        return self.run_main(text, token_ids=[1], prompts=["q"],
                             extra_argv=extra_argv, vocab_size=vocab_size)

    def test_main_rejects_length_done_below_request_token_limit(self):
        rc, out, err = self.run_response_main(
            "DONE 0 1 0 1 length\n", extra_argv=("--max-new", "8"))
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn("token limit 8", out + err)
        self.assertIn("INVALID", out)
        self.assertNotIn("same (", out)

    def test_main_rejects_done_prompt_count_mismatch(self):
        rc, out, err = self.run_response_main("T 11\nDONE 1 999 0 1 stop\n")
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn("prompt count 999", out + err)
        self.assertIn("prompt length 1", out + err)
        self.assertIn("INVALID", out)
        self.assertNotIn("same (", out)

    def test_main_rejects_token_outside_tokenizer_vocabulary(self):
        huge = 9223372036854775807
        rc, out, err = self.run_response_main(
            f"T {huge}\nDONE 1 1 0 1 stop\n", vocab_size=16)
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn(str(huge), out + err)
        self.assertIn("outside tokenizer vocabulary 0..15", out + err)
        self.assertIn("INVALID", out)
        self.assertNotIn("same (", out)

    def test_pipe_buf_size_uses_actual_value_and_unknown_fallback(self):
        for actual in (512, 4096, 8192):
            with self.subTest(actual=actual):
                with patch.object(check.os, "fpathconf", return_value=actual) as conf:
                    self.assertEqual(check._pipe_buf_size(93), actual)
                    conf.assert_called_once_with(93, "PC_PIPE_BUF")
        for failure in (OSError("unknown"), ValueError("invalid")):
            with self.subTest(failure=failure):
                with patch.object(check.os, "fpathconf", side_effect=failure):
                    self.assertIsNone(check._pipe_buf_size(93))
        with patch.object(check.os, "fpathconf", return_value=0):
            self.assertIsNone(check._pipe_buf_size(93))

    @unittest.skipUnless(os.name == "posix", "POSIX pipe and fpathconf")
    def test_atomic_writer_publishes_complete_pipe_buf_line_in_one_write(self):
        read_fd, write_fd = os.pipe()
        reader = os.fdopen(read_fd, "rb", buffering=0)
        writer = os.fdopen(write_fd, "wb", buffering=0)
        proc = types.SimpleNamespace(stdin=writer)
        try:
            pipe_buf = check._pipe_buf_size(write_fd)
            line_text = "GEN " + "x" * (pipe_buf - len("GEN ") - 1) + "\n"
            self.assertEqual(len(line_text.encode("utf-8")), pipe_buf)
            with patch.object(check.os, "write", wraps=os.write) as write:
                check._write_line_direct(
                    proc, line_text, time.monotonic() + 2, "GEN", None)
                self.assertEqual(write.call_count, 1)
                self.assertEqual(write.call_args.args[1], line_text.encode("utf-8"))
            writer.close()
            self.assertEqual(reader.read(), line_text.encode("utf-8"))
        finally:
            reader.close()
            writer.close()

    def test_pipe_buf_atomic_commit_accepts_post_commit_resume(self):
        q, proc, generation = self.gen_harness()
        line_text = "GEN " + "x" * (64 - len("GEN ") - 1) + "\n"
        payload = line_text[:-1]
        with patch.object(check, "_pipe_buf_size", return_value=64), \
                patch.object(check, "_write_line_direct") as atomic, \
                patch.object(check, "_write_with_timeout") as split:
            check._write_gen_request(
                proc, q, generation, payload, time.monotonic() + 1, None)
        atomic.assert_called_once()
        self.assertEqual(atomic.call_args.args[1], line_text)
        split.assert_not_called()
        self.assertEqual(q._state, "awaiting_ack")
        self.assertTrue(q.put_read("RESUME 0\n"))
        self.assertEqual(q._state, "active")

    def test_pipe_buf_plus_one_uses_best_effort_split_writer(self):
        q, proc, generation = self.gen_harness()
        line_text = "GEN " + "x" * (65 - len("GEN ") - 1) + "\n"
        payload = line_text[:-1]
        with patch.object(check, "_pipe_buf_size", return_value=64), \
                patch.object(check, "_write_line_direct") as atomic, \
                patch.object(check, "_write_with_timeout") as payload_writer, \
                patch.object(check, "_write_newline_direct") as newline:
            check._write_gen_request(
                proc, q, generation, payload, time.monotonic() + 1, None)
        atomic.assert_not_called()
        payload_writer.assert_called_once()
        self.assertEqual(payload_writer.call_args.args[1], payload)
        newline.assert_called_once()
        # Only writer selection is deterministic here.  Early-output rejection
        # on this split path remains best-effort and assumes a cooperative engine.
        self.assertEqual(q._state, "awaiting_ack")

    def test_pipe_buf_unknown_uses_best_effort_split_writer(self):
        q, proc, generation = self.gen_harness()
        payload = "GEN 8 temperature=0 1"
        with patch.object(check, "_pipe_buf_size", return_value=None), \
                patch.object(check, "_write_line_direct") as atomic, \
                patch.object(check, "_write_with_timeout") as payload_writer, \
                patch.object(check, "_write_newline_direct") as newline:
            check._write_gen_request(
                proc, q, generation, payload, time.monotonic() + 1, None)
        atomic.assert_not_called()
        payload_writer.assert_called_once()
        newline.assert_called_once()
        self.assertEqual(q._state, "awaiting_ack")

    def test_split_path_rejects_parent_observed_precommit_output(self):
        q, proc, generation = self.gen_harness()
        payload = "GEN " + "x" * (65 - len("GEN ") - 1)
        observed = []

        def early_write(*args):
            observed.append(q.put_read("RESUME 0\n"))

        with patch.object(check, "_pipe_buf_size", return_value=64), \
                patch.object(check, "_write_with_timeout", side_effect=early_write), \
                patch.object(check, "_write_newline_direct") as newline:
            with self.assertRaises(check.EngineProtocolError) as raised:
                check._write_gen_request(
                    proc, q, generation, payload, time.monotonic() + 1, None)
        self.assertEqual(observed, [False])
        self.assertIn("pre-GEN", str(raised.exception))
        newline.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_cooperative_full_line_engine_post_commit_resume_accepted(self):
        text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        if not line.endswith("\n"):
            print("ERR GEN newline missing", flush=True)
            continue
        print("RESUME 0", flush=True)
        print("T 11", flush=True)
        print("DONE 1 1 0 1 stop", flush=True)
'''
        outs = self.run_wire(text, prompts=[[1] for _ in range(10)])
        self.assertEqual(len(outs), 10)
        for out in outs:
            self.assertIsNone(check.completion_error(out))

    # --- RESUME value validation and empty-prompt boundaries ---

    def test_zero_prompt_length_queue_boundary_rejected(self):
        q = self.ready_queue()
        try:
            with self.assertRaises(check.EngineProtocolError) as raised:
                q.begin_request(None, prompt_len=0)
            self.assertIn("positive", str(raised.exception))
            self.assertEqual(q._state, "idle")
        finally:
            q.close()

    def test_empty_prompt_ids_main_rejected_before_engine(self):
        with patch.object(check, "engine_run") as run:
            rc, out, err = self.run_main("", token_ids=[], prompts=["q"])
        run.assert_not_called()
        self.assertEqual(rc, 1, out + err)
        self.assertIn("empty prompt token ids", err)


    def test_resume_prompt_len_rejected(self):
        # generate.cpp's starts_with helper rejects L > n - 1 and the only RESUME
        # print follows it, so RESUME == prompt_len is not emittable by this tree
        # and stays outside the accepted prefix range.
        for prompt_len in (1, 2, 5):
            with self.subTest(prompt_len=prompt_len):
                q = self.ready_queue()
                try:
                    generation = q.begin_request(None, prompt_len=prompt_len)
                    q.write_request(generation, lambda: None)
                    self.assertFalse(q.put_read(f"RESUME {prompt_len}\n"))
                    self.assertEqual(q._state, "failed")
                    self.assertIsNone(q._active_generation)
                    self.assertIn("invalid RESUME", q.protocol_error or "")
                    self.assertIn(f"0..{prompt_len - 1}", q.protocol_error or "")
                    self.assertFalse(q.put_read("T 11\n"))
                finally:
                    q.close()

    def test_resume_n_minus_one_accepted(self):
        for prompt_len, value in ((1, 0), (2, 1), (5, 4)):
            with self.subTest(prompt_len=prompt_len, value=value):
                q = self.ready_queue()
                try:
                    generation = q.begin_request(None, prompt_len=prompt_len)
                    q.write_request(generation, lambda: None)
                    self.assertTrue(q.put_read(f"RESUME {value}\n"))
                    self.assertEqual(q._state, "active")
                    self.assertTrue(q.put_read("T 11\n"))
                    self.assertTrue(q.put_read(f"DONE 1 {prompt_len} 0 1 stop\n"))
                    q.complete_request(generation)
                    self.assertEqual(q._state, "idle")
                    self.assertIsNone(q.protocol_error)
                finally:
                    q.close()

    def test_resume_n_plus_one_rejected(self):
        for prompt_len, value in ((1, 2), (2, 3), (5, 6), (5, 100)):
            with self.subTest(prompt_len=prompt_len, value=value):
                q = self.ready_queue()
                try:
                    generation = q.begin_request(None, prompt_len=prompt_len)
                    q.write_request(generation, lambda: None)
                    self.assertFalse(q.put_read(f"RESUME {value}\n"))
                    self.assertEqual(q._state, "failed")
                    self.assertIsNone(q._active_generation)
                    self.assertIn(f"0..{prompt_len - 1}", q.protocol_error or "")
                    self.assertFalse(q.put_read("T 11\n"))
                finally:
                    q.close()

    def test_resume_negative_and_malformed_values_rejected(self):
        for line in ("RESUME -1\n", "RESUME +1\n", "RESUME 1.0\n", "RESUME nope\n"):
            with self.subTest(line=line):
                q = self.ready_queue()
                try:
                    generation = q.begin_request(None, prompt_len=4)
                    q.write_request(generation, lambda: None)
                    self.assertFalse(q.put_read(line))
                    self.assertEqual(q._state, "failed")
                    self.assertIsNone(q._active_generation)
                    self.assertIn("invalid RESUME", q.protocol_error or "")
                    self.assertFalse(q.put_read("T 11\n"))
                finally:
                    q.close()

    def test_resume_int64_overflow_rejected(self):
        q = self.ready_queue()
        try:
            generation = q.begin_request(None, prompt_len=10)
            q.write_request(generation, lambda: None)
            self.assertFalse(q.put_read("RESUME 9223372036854775808\n"))
            self.assertIn("invalid RESUME", q.protocol_error or "")
        finally:
            q.close()

    def test_resume_int64_max_with_sufficient_prompt_accepted(self):
        q = self.ready_queue()
        try:
            generation = q.begin_request(None, prompt_len=2**63)
            q.write_request(generation, lambda: None)
            self.assertTrue(q.put_read("RESUME 9223372036854775807\n"))
            self.assertEqual(q._state, "active")
        finally:
            q.close()

    def test_resume_huge_digit_count_rejected(self):
        for digits in (20, 25, 100):
            with self.subTest(digits=digits):
                q = self.ready_queue()
                try:
                    generation = q.begin_request(None, prompt_len=10**digits)
                    q.write_request(generation, lambda: None)
                    self.assertFalse(q.put_read("RESUME " + "9" * digits + "\n"))
                    self.assertIn("invalid RESUME", q.protocol_error or "")
                finally:
                    q.close()

    def test_resume_wrong_field_count_rejected(self):
        for line in ("RESUME\n", "RESUME 0 1\n", "RESUME 0 extra field\n"):
            with self.subTest(line=line):
                q = self.ready_queue()
                try:
                    generation = q.begin_request(None, prompt_len=5)
                    q.write_request(generation, lambda: None)
                    self.assertFalse(q.put_read(line))
                    self.assertIn("invalid RESUME", q.protocol_error or "")
                finally:
                    q.close()

    def test_resume_non_ascii_digits_rejected(self):
        q = self.ready_queue()
        try:
            generation = q.begin_request(None, prompt_len=5)
            q.write_request(generation, lambda: None)
            self.assertFalse(q.put_read("RESUME \u00b2\n"))
            self.assertIn("invalid RESUME", q.protocol_error or "")
        finally:
            q.close()

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_resume_n_minus_one_main_accepted(self):
        # A two-token prompt accepting RESUME 1 exercises the top of the
        # source-correct 0..prompt_len-1 range through the real driver.
        text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 1", flush=True)
        print("T 11", flush=True)
        print("DONE 1 2 0 1 stop", flush=True)
'''
        rc, out, err = self.run_main(
            text, token_ids=[1, 2], prompts=["q"], extra_argv=["--self"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("same (", out)
        self.assertNotIn("invalid RESUME", out + err)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_resume_prompt_len_main_nonzero(self):
        # RESUME == prompt_len stays invalid: generate.cpp never emits it.
        text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 1", flush=True)
        print("T 11", flush=True)
        print("DONE 1 1 0 1 stop", flush=True)
'''
        rc, out, err = self.run_main(text, token_ids=[1], prompts=["q"])
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn("invalid RESUME", out + err)
        self.assertIn("0..0", out + err)
        self.assertNotIn("same (", out)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_resume_wrong_value_main_nonzero(self):
        # RESUME > prompt_len remains outside the accepted prefix range.
        text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 2", flush=True)
        print("T 11", flush=True)
        print("DONE 1 1 0 1 stop", flush=True)
'''
        rc, out, err = self.run_main(text, token_ids=[1], prompts=["q"])
        self.assertNotEqual(rc, 0, out + err)
        self.assertIn("invalid RESUME", out + err)
        self.assertIn("0..0", out + err)

    # --- Fatal-protocol cleanup and trailing diagnostics ---

    def test_fatal_protocol_preserves_trailing_diagnostics_and_drain_uncertainty(self):
        cases = (
            (True, "engine shutdown: ERR trailing failure after flood",
             ("ERR trailing failure after flood",)),
            (True, "engine shutdown: unterminated final line 'ERR partial'",
             ("unterminated final line",)),
            (False, "engine shutdown: ERR trailing failure after flood",
             ("ERR trailing failure after flood", "exit diagnostic uncertainty")),
            (False, None, ("exit diagnostic uncertainty",)),
        )
        for drained, diagnostic, expected in cases:
            with self.subTest(drained=drained, diagnostic=diagnostic):
                proc = _Process(["READY\n"] + [f"T {i}\n" for i in range(4)] +
                                ["DONE 4 0 0 1 stop\n"])
                with patch.object(check.subprocess, "Popen", return_value=proc), \
                        patch.object(check, "_terminate", return_value=True), \
                        patch.object(check, "_drain_exit_protocol",
                                     return_value=(drained, diagnostic)):
                    outs = check.engine_run(
                        "unused", [], None, {}, [[1]], 2, "test",
                        startup_timeout=2, gen_timeout=2, quit_timeout=2)
                error = outs[0].get("parse_error", "")
                self.assertIn("too many streamed tokens", error)
                for text in expected:
                    self.assertIn(text, error)

    def test_fatal_cleanup_termination_failure_raises(self):
        # When terminate/reap fails during fatal-protocol cleanup, the error
        # must surface as EngineFailure (cleanup incomplete), not be swallowed.
        class _FailTermProcess(_Process):
            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("fake", timeout)

            def kill(self):
                pass

            def terminate(self):
                pass

        proc = _FailTermProcess(["READY\n", "RESUME 0\n"] +
                                [f"T {i}\n" for i in range(20000)] +
                                ["DONE 20000 0 0 1 stop\n"])
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch("builtins.open", mock_open()):
            with self.assertRaises((check.EngineFailure, check.EngineProtocolError)):
                check.engine_run("unused", [], None, {}, [[1]], 2, "test",
                                 startup_timeout=2, gen_timeout=2, quit_timeout=2)

    # --- Sequence-aware diagnostics: first active parse_error survives later fatals ---

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_first_parse_error_survives_later_malformed_structured_record(self):
        """Malformed T followed by malformed PP/REUSED/STAT/QUEUED keeps the T error."""
        for record in ("PP garbage", "REUSED nope", "STAT garbage", "QUEUED garbage"):
            with self.subTest(record=record):
                text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print("T nope", flush=True)
        print(__RECORD__, flush=True)
        print("DONE 0 1 0 1 stop", flush=True)
'''.replace("__RECORD__", repr(record))
                outs = self.run_wire(text, prompts=[[1]])
                parse_error = outs[0].get("parse_error", "")
                self.assertTrue(
                    parse_error.startswith("malformed T token id"),
                    f"record={record!r} parse_error={parse_error!r}")
                # Main path: nonzero exit, no parity claim, T diagnostic visible.
                rc, out, err = self.run_main(
                    text, token_ids=[1], prompts=["q"],
                    extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
                combined = out + err
                self.assertNotEqual(rc, 0, combined)
                self.assertIn("malformed T token id", combined)
                self.assertNotIn("same (", out)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_first_parse_error_survives_later_duplicate_resume(self):
        """Malformed T followed by a duplicate RESUME keeps the T error primary."""
        text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print("T nope", flush=True)
        print("RESUME 0", flush=True)
        print("DONE 0 1 0 1 stop", flush=True)
'''
        outs = self.run_wire(text, prompts=[[1]])
        parse_error = outs[0].get("parse_error", "")
        self.assertTrue(
            parse_error.startswith("malformed T token id"),
            f"parse_error={parse_error!r}")
        self.assertIn("duplicate RESUME", parse_error)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_first_parse_error_survives_later_overlong_line(self):
        """Malformed T followed by an over-long line keeps the T error primary."""
        huge = "X" * (check.MAX_PROTOCOL_LINE + 16)
        text = r'''#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print("T nope", flush=True)
        print(__HUGE__, flush=True)
        print("DONE 0 1 0 1 stop", flush=True)
'''.replace("__HUGE__", repr(huge))
        outs = self.run_wire(text, prompts=[[1]])
        parse_error = outs[0].get("parse_error", "")
        self.assertTrue(
            parse_error.startswith("malformed T token id"),
            f"parse_error={parse_error!r}")

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_first_parse_error_survives_later_timeout(self):
        """Malformed T followed by a stall keeps the T error primary."""
        text = r'''#!{python}
import sys, time
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        print("T nope", flush=True)
        time.sleep(30)
'''
        start = time.monotonic()
        outs = self.run_wire(text, prompts=[[1]])
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 15, "cleanup must stay bounded")
        parse_error = outs[0].get("parse_error", "")
        self.assertTrue(
            parse_error.startswith("malformed T token id"),
            f"parse_error={parse_error!r}")
        self.assertIn("timeout", parse_error)

    @contextlib.contextmanager
    def completion_barrier(self, target_call=1):
        """Make the deferred-completion ordering deterministic for one terminal."""
        real_line_queue = check._line_queue
        calls = [0]

        def controlled(stream, **kwargs):
            q = real_line_queue(stream, **kwargs)
            complete = q.complete_request

            def synchronized(generation):
                calls[0] += 1
                if calls[0] == target_call:
                    deadline = time.monotonic() + 2
                    while getattr(q, "protocol_error", None) is None:
                        if time.monotonic() >= deadline:
                            raise AssertionError("late record did not reach the protocol queue")
                        time.sleep(0.001)
                return complete(generation)

            q.complete_request = synchronized
            return q

        with patch.object(check, "_line_queue", side_effect=controlled):
            yield

    def terminal_engine(self, target, final_call=1, delay=0.0, late=""):
        """Build an engine whose selected response can emit a delayed late record."""
        first = "RESUME 0\nT 11\nDONE 1 1 0 1 stop\n"
        text = r'''#!{python}
import sys, time
print("READY", flush=True)
count = 0
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        count += 1
        if count < __FINAL_CALL__:
            sys.stdout.write(__FIRST__)
        else:
            sys.stdout.write(__TARGET__)
        sys.stdout.flush()
        if count == __FINAL_CALL__ and __DELAY__:
            time.sleep(__DELAY__)
            sys.stdout.write(__LATE__)
            sys.stdout.flush()
'''
        return (text.replace("__FINAL_CALL__", str(final_call))
                    .replace("__FIRST__", repr(first))
                    .replace("__TARGET__", repr(target))
                    .replace("__DELAY__", repr(delay))
                    .replace("__LATE__", repr(late)))

    def _assert_immediate_malformed_terminal(self, token, terminal, expected):
        target = "RESUME 0\n" + token + terminal + "\nPP garbage\n"
        text = self.terminal_engine(target)
        start = time.monotonic()
        with self.completion_barrier():
            outs = self.run_wire(text, prompts=[[1]])
        self.assertLess(time.monotonic() - start, 15, "cleanup must stay bounded")
        parse_error = outs[0].get("parse_error", "")
        self.assertTrue(parse_error.startswith(expected), parse_error)
        self.assertIn("; then fatal: request completion:", parse_error)
        self.assertIn("malformed PP record", parse_error)
        self.assertIsNotNone(check.completion_error(outs[0]))

        start = time.monotonic()
        with self.completion_barrier():
            rc, out, err = self.run_main(
                text, token_ids=[1], prompts=["q"],
                extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        self.assertLess(time.monotonic() - start, 15, "cleanup must stay bounded")
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertIn(expected, combined)
        self.assertIn("; then fatal: request completion:", combined)
        self.assertIn("malformed PP record", combined)
        self.assertLess(combined.index(expected), combined.index("malformed PP record"))
        self.assertNotIn("same (", out)
        self.assertNotIn("0 answers differ", combined)

    def _assert_delayed_primary(self, token, terminal, late, expected, late_expected,
                                extra=(), main=True):
        target = "RESUME 0\n" + token + terminal + "\n"
        text = self.terminal_engine(target, delay=0.25, late=late)
        start = time.monotonic()
        with self.assertRaises(check.EngineProtocolError) as raised:
            self.run_wire(text, prompts=[[1]])
        self.assertLess(time.monotonic() - start, 15, "cleanup must stay bounded")
        message = str(raised.exception)
        self.assertTrue(message.startswith(expected), message)
        self.assertIn("; then fatal:", message)
        self.assertIn(late_expected, message)
        for detail in extra:
            self.assertIn(detail, message)
        if not main:
            return

        # --self has a candidate and a reference request; poison the final one.
        text = self.terminal_engine(target, final_call=2, delay=0.25, late=late)
        start = time.monotonic()
        rc, out, err = self.run_main(
            text, token_ids=[1], prompts=["q"],
            extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        self.assertLess(time.monotonic() - start, 15, "cleanup must stay bounded")
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertIn(expected, combined)
        self.assertIn("; then fatal:", combined)
        self.assertIn(late_expected, combined)
        self.assertLess(combined.index(expected), combined.index(late_expected))
        for detail in extra:
            self.assertIn(detail, combined)
        self.assertNotIn("same (", out)
        self.assertNotIn("0 answers differ", combined)

    def test_malformed_terminal_precedes_deferred_completion_fatal(self):
        cases = (
            ("", "DONE nope", "malformed DONE:"),
            ("T 11\n", "DONE nope", "malformed DONE:"),
            ("", "ERRANT nope", "malformed completion terminal"),
        )
        for token, terminal, expected in cases:
            with self.subTest(terminal=terminal, token=token):
                self._assert_immediate_malformed_terminal(token, terminal, expected)

    def test_valid_terminal_without_prior_error_still_raises_completion_fatal(self):
        text = self.terminal_engine("RESUME 0\nT 11\nDONE 1 1 0 1 stop\nPP garbage\n")
        with self.completion_barrier():
            with self.assertRaises(check.EngineProtocolError) as raised:
                self.run_wire(text, prompts=[[1]])
        message = str(raised.exception)
        self.assertIn("request completion:", message)
        self.assertIn("malformed PP record", message)
        self.assertNotIn("malformed DONE", message)

        with self.completion_barrier():
            rc, out, err = self.run_main(
                text, token_ids=[1], prompts=["q"],
                extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertIn("request completion:", combined)
        self.assertIn("malformed PP record", combined)
        self.assertNotIn("same (", out)

    def _assert_late_record_preserves_queued_terminal(self, terminal, late, expected):
        """A late non-informational record must not mask the queued terminal.

        The completion barrier holds complete_request until the reader has
        recorded the late record, so the wire order under test is forced rather
        than left to timing.
        """
        target = "RESUME 0\nT 11\n" + terminal + "\n" + late
        text = self.terminal_engine(target)
        start = time.monotonic()
        with self.completion_barrier():
            outs = self.run_wire(text, prompts=[[1]])
        self.assertLess(time.monotonic() - start, 15, "cleanup must stay bounded")
        parse_error = outs[0].get("parse_error", "")
        self.assertTrue(parse_error.startswith(expected), parse_error)
        self.assertIn("; then fatal: request completion:", parse_error)
        self.assertIn("unsolicited output while no request is active", parse_error)
        self.assertIn(repr(late), parse_error)
        self.assertIsNotNone(check.completion_error(outs[0]))

        start = time.monotonic()
        with self.completion_barrier():
            rc, out, err = self.run_main(
                text, token_ids=[1], prompts=["q"],
                extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        self.assertLess(time.monotonic() - start, 15, "cleanup must stay bounded")
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertIn(expected, combined)
        self.assertIn("; then fatal: request completion:", combined)
        self.assertIn(repr(late), combined)
        self.assertLess(combined.index(expected), combined.index(repr(late)))
        self.assertNotIn("same (", out)
        self.assertNotIn("0 answers differ", combined)

    def test_undrained_terminal_survives_a_later_write_state_failure(self):
        """A pre-GEN failure defers while the previous terminal is still queued."""
        q = self.ready_queue()
        self.addCleanup(q.close)
        generation = q.begin_request(None, prompt_len=1)
        q.write_request(generation, lambda: None)
        self.assertTrue(q.put_read("RESUME 0\n"))
        self.assertTrue(q.put_read("DONE nope\n"))
        next_generation = q.begin_request(None, prompt_len=1)
        self.assertFalse(q.put_read("T 22\n"))
        self.assertTrue(q.defer_protocol_error)
        self.assertIn("pre-GEN", q.protocol_error or "")
        with self.assertRaises(check.EngineProtocolError) as raised:
            check._get_line(q, time.monotonic() + 1, "generation",
                            generation=next_generation)
        self.assertIn("pre-GEN", str(raised.exception))

    def test_late_record_preserves_queued_malformed_terminal(self):
        """Malformed DONE/ERRANT stay primary over a later unsolicited record."""
        cases = (
            ("DONE nope", "T 12\n", "malformed DONE:"),
            ("DONE nope", "BOGUS\n", "malformed DONE:"),
            ("DONE nope", "ERR late\n", "malformed DONE:"),
            ("ERRANT nope", "T 12\n", "malformed completion terminal"),
            ("ERRANT nope", "BOGUS\n", "malformed completion terminal"),
            ("ERRANT nope", "ERR late\n", "malformed completion terminal"),
        )
        for terminal, late, expected in cases:
            with self.subTest(terminal=terminal, late=late):
                self._assert_late_record_preserves_queued_terminal(terminal, late, expected)

    def test_late_record_after_valid_done_still_raises_unsolicited(self):
        """A valid DONE carries no ERR text, so the later record stays primary."""
        for late in ("T 12\n", "BOGUS\n", "ERR late\n"):
            with self.subTest(late=late):
                target = "RESUME 0\nT 11\nDONE 1 1 0 1 stop\n" + late
                text = self.terminal_engine(target)
                with self.completion_barrier():
                    with self.assertRaises(check.EngineProtocolError) as raised:
                        self.run_wire(text, prompts=[[1]])
                message = str(raised.exception)
                self.assertTrue(
                    message.startswith("request completion: unsolicited output "
                                       "while no request is active:"), message)
                self.assertIn(repr(late), message)
                self.assertNotIn("; then fatal:", message)

                with self.completion_barrier():
                    rc, out, err = self.run_main(
                        text, token_ids=[1], prompts=["q"],
                        extra_argv=["--self", "--gen-timeout", "2",
                                    "--quit-timeout", "2"])
                combined = out + err
                self.assertNotEqual(rc, 0, combined)
                self.assertIn("unsolicited output while no request is active", combined)
                self.assertIn(repr(late), combined)
                self.assertNotIn("same (", out)
                self.assertNotIn("0 answers differ", combined)

    def test_valid_err_terminal_is_recorded_at_receipt(self):
        """A valid ERR keeps its text as the wire-order completion diagnostic."""
        text = self.terminal_engine("RESUME 0\nT 11\nERR terminal\n")
        outs = self.run_wire(text, prompts=[[1]])
        completion = outs[0]
        self.assertEqual(completion.get("parse_error"), "ERR: terminal")
        self.assertEqual(check.completion_error(completion), "ERR: terminal")
        self.assertEqual(completion.get("parse_error").count("ERR: terminal"), 1)

        rc, out, err = self.run_main(
            text, token_ids=[1], prompts=["q"],
            extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertIn("ERR: terminal", combined)
        self.assertNotIn("same (", out)
        self.assertNotIn("0 answers differ", combined)

    def test_valid_err_diagnostic_precedes_later_unsolicited_fatal(self):
        """ERR text received before a deferred completion fatal stays primary."""
        for late in ("T 12\n", "BOGUS\n", "ERR late\n"):
            with self.subTest(late=late):
                target = "RESUME 0\nT 11\nERR terminal\n" + late
                text = self.terminal_engine(target)
                with self.completion_barrier():
                    outs = self.run_wire(text, prompts=[[1]])
                parse_error = outs[0].get("parse_error", "")
                self.assertTrue(
                    parse_error.startswith(
                        "ERR: terminal; then fatal: request completion:"), parse_error)
                self.assertIn(repr(late), parse_error)
                self.assertEqual(parse_error.count("ERR: terminal"), 1)
                self.assertLess(parse_error.index("ERR: terminal"),
                                parse_error.index(repr(late)))
                self.assertIsNotNone(check.completion_error(outs[0]))

                with self.completion_barrier():
                    rc, out, err = self.run_main(
                        text, token_ids=[1], prompts=["q"],
                        extra_argv=["--self", "--gen-timeout", "2",
                                    "--quit-timeout", "2"])
                combined = out + err
                self.assertNotEqual(rc, 0, combined)
                self.assertIn("ERR: terminal", combined)
                self.assertIn(repr(late), combined)
                self.assertLess(combined.index("ERR: terminal"), combined.index(repr(late)))
                self.assertNotIn("same (", out)
                self.assertNotIn("0 answers differ", combined)

    def test_prior_t_error_valid_err_and_late_bogus_keep_wire_order(self):
        """T error, then ERR, then the deferred BOGUS fatal: one copy each."""
        target = "RESUME 0\nT nope\nERR terminal\nBOGUS\n"
        text = self.terminal_engine(target)
        with self.completion_barrier():
            outs = self.run_wire(text, prompts=[[1]])
        parse_error = outs[0].get("parse_error", "")
        self.assertTrue(
            parse_error.startswith(
                "malformed T token id; ERR: terminal; then fatal: request completion:"),
            parse_error)
        self.assertNotIn("engine shutdown", parse_error)
        self.assertEqual(parse_error.count("BOGUS"), 1)
        self.assertLess(parse_error.index("malformed T token id"),
                        parse_error.index("ERR: terminal"))
        self.assertLess(parse_error.index("ERR: terminal"), parse_error.index("BOGUS"))

        with self.completion_barrier():
            rc, out, err = self.run_main(
                text, token_ids=[1], prompts=["q"],
                extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertEqual(combined.count("BOGUS"), 1)
        self.assertNotIn("same (", out)
        self.assertNotIn("0 answers differ", combined)

    def test_delayed_post_terminal_shutdown_preserves_primary(self):
        for terminal, extra in (("DONE 0 1 0 1 stop", ()),
                                ("ERR terminal", ("ERR: terminal",))):
            with self.subTest(terminal=terminal):
                self._assert_delayed_primary(
                    "T nope\n", terminal, "PP garbage\n", "malformed T token id",
                    "malformed PP record", extra=extra)

    def test_delayed_malformed_done_without_prior_t_preserves_primary(self):
        self._assert_delayed_primary(
            "", "DONE nope", "PP garbage\n", "malformed DONE:", "malformed PP record")

    def test_delayed_shutdown_variants_preserve_primary(self):
        huge = "X" * (check.MAX_PROTOCOL_LINE + 16) + "\n"
        cases = (
            ("PP garbage\n", "malformed PP record"),
            ("STAT garbage\n", "malformed STAT record"),
            ("REUSED nope\n", "malformed REUSED record"),
            ("QUEUED nope\n", "malformed QUEUED record"),
            ("RESUME 0\n", "RESUME"),
            (huge, "protocol line exceeds"),
        )
        for late, expected in cases:
            with self.subTest(expected=expected):
                self._assert_delayed_primary(
                    "T nope\n", "DONE 0 1 0 1 stop", late, "malformed T token id",
                    expected, main=False)

    def test_valid_t_delayed_post_terminal_control_still_raises(self):
        target = "RESUME 0\nT 11\nDONE 1 1 0 1 stop\n"
        text = self.terminal_engine(target, delay=0.25, late="PP garbage\n")
        with self.assertRaises(check.EngineProtocolError) as raised:
            self.run_wire(text, prompts=[[1]])
        message = str(raised.exception)
        self.assertIn("engine shutdown", message)
        self.assertIn("malformed PP record", message)
        self.assertNotIn("; then fatal:", message)

        text = self.terminal_engine(target, final_call=2, delay=0.25, late="PP garbage\n")
        rc, out, err = self.run_main(
            text, token_ids=[1], prompts=["q"],
            extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertIn("malformed PP record", combined)
        self.assertNotIn("; then fatal:", combined)
        self.assertNotIn("same (", out)
        self.assertNotIn("0 answers differ", combined)

    def test_fatal_cleanup_failure_includes_completion_parse_error(self):
        proc = _Process(["READY\n"] + [f"T {i}\n" for i in range(4)] +
                        ["DONE 4 0 0 1 stop\n"])
        with patch.object(check.subprocess, "Popen", return_value=proc), \
                patch.object(check, "_terminate", return_value=False), \
                patch.object(check, "_drain_exit_protocol", return_value=(True, None)):
            with self.assertRaises(check.EngineFailure) as raised:
                check.engine_run("unused", [], None, {}, [[1]], 2, "test",
                                 startup_timeout=2, gen_timeout=2, quit_timeout=2)
        message = str(raised.exception)
        self.assertIn("completion parse_error:", message)
        self.assertIn("too many streamed tokens", message)

    def _assert_late_pp_completion_preserves_first_parse_error(self, terminal):
        wire = chr(10).join(("T nope", terminal, "PP garbage", ""))
        text = r"""#!{python}
import sys
print("READY", flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if line.startswith("GEN"):
        print("RESUME 0", flush=True)
        sys.stdout.write(__WIRE__)
        sys.stdout.flush()
""".replace("__WIRE__", repr(wire))
        start = time.monotonic()
        with self.completion_barrier():
            outs = self.run_wire(text, prompts=[[1]])
        self.assertLess(time.monotonic() - start, 15, "cleanup must stay bounded")
        parse_error = outs[0].get("parse_error", "")
        self.assertTrue(
            parse_error.startswith("malformed T token id"),
            f"parse_error={parse_error!r}")
        self.assertIn("; then fatal: request completion:", parse_error)
        self.assertIn("malformed PP record", parse_error)
        self.assertIsNotNone(check.completion_error(outs[0]))

        start = time.monotonic()
        with self.completion_barrier():
            rc, out, err = self.run_main(
                text, token_ids=[1], prompts=["q"],
                extra_argv=["--self", "--gen-timeout", "2", "--quit-timeout", "2"])
        self.assertLess(time.monotonic() - start, 15, "cleanup must stay bounded")
        combined = out + err
        self.assertNotEqual(rc, 0, combined)
        self.assertIn("malformed T token id", combined)
        self.assertIn("; then fatal: request completion:", combined)
        self.assertIn("malformed PP record", combined)
        self.assertNotIn("same (", out)

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_first_parse_error_survives_done_completion_then_late_pp(self):
        self._assert_late_pp_completion_preserves_first_parse_error("DONE 0 1 0 1 stop")

    @unittest.skipUnless(os.name == "posix", "real shebang engine and POSIX pipes")
    def test_first_parse_error_survives_err_completion_then_late_pp(self):
        self._assert_late_pp_completion_preserves_first_parse_error("ERR terminal")

    @unittest.skipUnless(os.name == "posix", "POSIX pipe fds")
    def test_write_newline_direct_nonblocking_beats_blocked_pipe(self):
        """A filled pipe with a blocked read end must not hang past the deadline.

        The fd is switched to nonblocking for the write, so even when select
        reports writable and another writer fills the pipe before os.write,
        the write raises BlockingIOError and the deadline loop re-checks
        instead of blocking synchronously.
        """
        read_fd, write_fd = os.pipe()
        self.addCleanup(os.close, read_fd)
        self.addCleanup(os.close, write_fd)
        # Fill the pipe completely so a blocking write would hang.
        os.set_blocking(write_fd, False)
        chunk = b"X" * 4096
        while True:
            try:
                if os.write(write_fd, chunk) == 0:
                    break
            except BlockingIOError:
                break
        # Restore blocking mode: the function under test must save and restore
        # the caller's original blocking state.
        os.set_blocking(write_fd, True)
        class _Proc:
            class stdin:
                @staticmethod
                def fileno():
                    return write_fd
            @staticmethod
            def poll():
                return None
        deadline = time.monotonic() + 1.0
        start = time.monotonic()
        with self.assertRaises(check.EngineTimeout):
            check._write_newline_direct(_Proc(), deadline, "GEN newline", None)
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 5.0, "nonblocking write must not hang past the deadline")
        # The fd's blocking mode is restored even after the timeout.
        self.assertTrue(os.get_blocking(write_fd))


if __name__ == "__main__":
    unittest.main()
