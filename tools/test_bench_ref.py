"""Tests for bench_ref argument validation without starting a model."""
import contextlib
import hashlib
import io
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.bench_ref as bench_ref  # noqa: E402


class TimeoutTests(unittest.TestCase):
    def test_non_finite_or_non_positive_timeout_never_scores(self):
        for value in ("nan", "inf", "-inf", "0", "-1", "1e20", str(10**1000),
                      str(bench_ref.MAX_TIMEOUT_SECONDS + 1)):
            with self.subTest(value=value):
                stderr = io.StringIO()
                with patch.object(bench_ref.sys, "argv", ["bench_ref.py", "missing.json", f"--timeout={value}"]), \
                        patch.object(bench_ref.subprocess, "run") as run, \
                        contextlib.redirect_stderr(stderr):
                    rc = bench_ref.main()
                self.assertNotEqual(rc, 0)
                self.assertIn("--timeout must be finite and positive", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
                run.assert_not_called()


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


SLEEP_ENGINE = '''
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(sys.argv[1], "w") as f:
    f.write(str(child.pid))
time.sleep(60)
'''

PLAIN_SLEEP_ENGINE = 'import time\ntime.sleep(60)\n'

SCORE_ENGINE = '''
import os, struct, sys
argv = sys.argv[1:]
n = len(argv[argv.index("--tokens") + 1].split(",")) - 1
dump = os.environ.get("STRATA_GLM_SCORE_DUMP")
if dump:
    with open(dump, "wb") as f:
        f.write(struct.pack("<%df" % (n * 64), *([0.5] * (n * 64))))
extra = " | vs ref: KL 0.0 (max 0.1), same top token 100.0%" if os.environ.get("STRATA_GLM_SCORE_TOPK") else ""
print(f"SCORE {n} tokens: nll 1.5 top1 50.0%{extra}", flush=True)
'''

SCORE_THEN_FAIL_ENGINE = '''
import sys
print("SCORE 6 tokens: nll 1.5 top1 50.0%", flush=True)
print("engine blew up", file=sys.stderr, flush=True)
sys.exit(3)
'''

FAIL_ENGINE = '''
import sys
print("no score here", file=sys.stderr, flush=True)
sys.exit(3)
'''

NO_SCORE_ENGINE = 'print("hello")\n'

UTF8_ENGINE = r'''
import sys
sys.stderr.buffer.write(b"\xff\xfe bad bytes\n")
sys.stderr.flush()
print("SCORE 1 tokens: nll 1.5 top1 50.0%", flush=True)
'''

# A descendant that ignores SIGTERM: only a group-directed SIGKILL can reap it.
STUBBORN_CHILD_ENGINE = r'''
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])
with open(sys.argv[1], "w") as f:
    f.write(str(child.pid))
time.sleep(60)
'''

# Leader scores and exits 0, leaving a lingering descendant behind (success-path leak).
LINGER_SCORE_ENGINE = r'''
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])
with open(sys.argv[1], "w") as f:
    f.write(str(child.pid))
time.sleep(0.2)
print("SCORE 1 tokens: nll 1.5 top1 50.0%", flush=True)
sys.exit(0)
'''

# SCORE line with no trailing newline: EOF cuts the final protocol line off.
UNTERMINATED_SCORE_ENGINE = r'''
import sys
sys.stdout.write("SCORE 6 tokens: nll 1.5 top1 50.0%")
sys.stdout.flush()
'''

# --check engine that decodes the temporary top-k it is handed and records the
# result; it only emits the required vs-ref comparison when that decode is valid.
CHECK_READS_TOPK_ENGINE = r'''
import hashlib, json, os, struct, sys
argv = sys.argv[1:]
n = len(argv[argv.index("--tokens") + 1].split(",")) - 1
dump = os.environ.get("STRATA_GLM_SCORE_DUMP")
if dump:
    with open(dump, "wb") as f:
        f.write(struct.pack("<%df" % (n * 64), *([0.5] * (n * 64))))
temporary = os.environ.get("STRATA_GLM_SCORE_TOPK")
extra = ""
if temporary:
    data = open(temporary, "rb").read()
    k = struct.unpack_from("<i", data, 0)[0]
    ok = len(data) == 4 + n * k * 8 and k == 32
    for i in range(n):
        ids = struct.unpack_from("<%di" % k, data, 4 + i * k * 8)
        vals = struct.unpack_from("<%df" % k, data, 4 + i * k * 8 + k * 4)
        ok = ok and len(set(ids)) == k and all(0 <= t < 64 for t in ids)
        ok = ok and all(v == 0.5 for v in vals)
    with open("check_marker.json", "w") as f:
        json.dump({"k": k, "bytes": len(data), "ok": bool(ok),
                   "digest": hashlib.sha256(data).hexdigest()}, f)
    if not ok:
        sys.exit("temporary top-k failed validation")
    extra = " | vs ref: KL 0.0 (max 0.1), same top token 100.0%"
print(f"SCORE {n} tokens: nll 1.5 top1 50.0%{extra}", flush=True)
'''

NARROW_DUMP_ENGINE = '''
import os, struct, sys
argv = sys.argv[1:]
n = len(argv[argv.index("--tokens") + 1].split(",")) - 1
dump = os.environ.get("STRATA_GLM_SCORE_DUMP")
if dump:
    with open(dump, "wb") as f:
        f.write(struct.pack("<%df" % (n * 4), *([0.5] * (n * 4))))
print(f"SCORE {n} tokens: nll 1.5 top1 50.0%", flush=True)
'''

# Dump holding a non-finite value (__BAD__ is replaced with nan/inf by the tests).
NONFINITE_DUMP_ENGINE = '''
import os, struct, sys
argv = sys.argv[1:]
n = len(argv[argv.index("--tokens") + 1].split(",")) - 1
dump = os.environ.get("STRATA_GLM_SCORE_DUMP")
if dump:
    values = [0.5] * (n * 64)
    values[3] = float("__BAD__")
    with open(dump, "wb") as f:
        f.write(struct.pack("<%df" % (n * 64), *values))
print(f"SCORE {n} tokens: nll 1.5 top1 50.0%", flush=True)
'''

# Distinct per-position values (position * 64 + index) make the top-k order deterministic.
DISTINCT_DUMP_ENGINE = '''
import os, struct, sys
argv = sys.argv[1:]
n = len(argv[argv.index("--tokens") + 1].split(",")) - 1
w = 64
dump = os.environ.get("STRATA_GLM_SCORE_DUMP")
if dump:
    with open(dump, "wb") as f:
        f.write(struct.pack("<%df" % (n * w),
                            *[float(p * w + j) for p in range(n) for j in range(w)]))
print(f"SCORE {n} tokens: nll 1.5 top1 50.0%", flush=True)
'''

# Touch a marker when the scoring run actually starts (proves --k is validated first).
MARKER_SCORE_ENGINE = '''
import os, struct, sys
open("scored.marker", "w").write("ran")
argv = sys.argv[1:]
n = len(argv[argv.index("--tokens") + 1].split(",")) - 1
dump = os.environ.get("STRATA_GLM_SCORE_DUMP")
if dump:
    with open(dump, "wb") as f:
        f.write(struct.pack("<%df" % (n * 64), *([0.5] * (n * 64))))
print(f"SCORE {n} tokens: nll 1.5 top1 50.0%", flush=True)
'''

HUGE_LINE_ENGINE = r'''
import sys
sys.stdout.write("x" * (3 * 1024 * 1024) + "\n")
sys.stdout.flush()
sys.stderr.write("y" * (3 * 1024 * 1024) + "\n")
sys.stderr.flush()
print("SCORE 1 tokens: nll 1.5 top1 50.0%", flush=True)
'''


class RunScoreTests(unittest.TestCase):
    def run_script(self, text, argv=(), timeout=5.0):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "engine.py"
            script.write_text(text)
            return bench_ref.run_score([sys.executable, str(script), *argv],
                                       env=dict(os.environ), cwd=t, timeout=timeout)

    def test_timeout_raises_and_returns_bounded(self):
        start = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_script(PLAIN_SLEEP_ENGINE, timeout=0.5)
        self.assertLess(time.monotonic() - start, 15)

    @unittest.skipUnless(os.name == "posix", "process-group kill is POSIX")
    def test_timeout_kills_the_saved_process_group(self):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "engine.py"
            script.write_text(SLEEP_ENGINE)
            pidfile = Path(t) / "child.pid"
            with self.assertRaises(subprocess.TimeoutExpired):
                bench_ref.run_score([sys.executable, str(script), str(pidfile)],
                                    env=dict(os.environ), cwd=t, timeout=0.5)
            child = int(pidfile.read_text().strip())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and _pid_running(child):
                time.sleep(0.05)
            self.assertFalse(_pid_running(child), f"descendant {child} survived cleanup")

    def test_nonzero_exit_with_score_line(self):
        rc, out, err = self.run_script(SCORE_THEN_FAIL_ENGINE)
        self.assertEqual(rc, 3)
        self.assertIn("SCORE", out)
        self.assertEqual(err[-1], "engine blew up")

    def test_nonzero_exit_without_score_line(self):
        rc, out, err = self.run_script(FAIL_ENGINE)
        self.assertEqual(rc, 3)
        self.assertNotIn("SCORE", out)
        self.assertEqual(err[-1], "no score here")

    def test_exit_zero_without_score_line(self):
        rc, out, err = self.run_script(NO_SCORE_ENGINE)
        self.assertEqual(rc, 0)
        self.assertNotIn("SCORE", out)

    def test_invalid_utf8_stderr_is_replaced(self):
        rc, out, err = self.run_script(UTF8_ENGINE)
        self.assertEqual(rc, 0)
        self.assertTrue(any("\ufffd" in line for line in err), err)

    def test_keyboardinterrupt_still_cleans_up(self):
        class _KIProcess:
            def __init__(self):
                self.stdout = iter([])
                self.stderr = iter([])
                self.terminated = False
                self.killed = False
                self.raised = False
                self.wait_timeouts = []

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True

            def wait(self, timeout=None):
                self.wait_timeouts.append(timeout)
                if not self.raised:
                    self.raised = True
                    raise KeyboardInterrupt
                return 0

        proc = _KIProcess()
        with patch.object(bench_ref.subprocess, "Popen", return_value=proc):
            with self.assertRaises(KeyboardInterrupt):
                bench_ref.run_score(["fake"], env={}, cwd=None, timeout=5)
        self.assertTrue(proc.terminated or proc.killed)
        self.assertEqual(len(proc.wait_timeouts), 2)
        self.assertTrue(all(t is not None for t in proc.wait_timeouts))

    def test_invalid_timeout_never_spawns(self):
        for value in (None, float("nan"), float("inf"), float("-inf"), 0, -1, 0.0, True, False,
                      1e20, 10**1000, bench_ref.MAX_TIMEOUT_SECONDS + 1):
            with self.subTest(value=value):
                with patch.object(bench_ref.subprocess, "Popen") as popen:
                    with self.assertRaises(ValueError):
                        bench_ref.run_score(["fake"], env={}, cwd=None, timeout=value)
                popen.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "process-group kill is POSIX")
    def test_sigterm_ignoring_descendant_is_killed_on_timeout(self):
        # The leader dies on SIGTERM but the child ignores it; only the group-directed
        # SIGKILL escalation can reap the child.  The old code returned after the leader
        # was reaped and left the child running.
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "engine.py"
            script.write_text(STUBBORN_CHILD_ENGINE)
            pidfile = Path(t) / "child.pid"
            with self.assertRaises(subprocess.TimeoutExpired):
                bench_ref.run_score([sys.executable, str(script), str(pidfile)],
                                    env=dict(os.environ), cwd=t, timeout=0.5)
            child = int(pidfile.read_text().strip())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and _pid_running(child):
                time.sleep(0.05)
            self.assertFalse(_pid_running(child),
                             f"SIGTERM-ignoring descendant {child} survived cleanup")

    @unittest.skipUnless(os.name == "posix", "process-group kill is POSIX")
    def test_success_path_reaps_lingering_descendant(self):
        # The leader scores and exits 0; a descendant that ignores SIGTERM lingers.  The
        # success path must reap the saved group, not just the leader.
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "engine.py"
            script.write_text(LINGER_SCORE_ENGINE)
            pidfile = Path(t) / "child.pid"
            rc, out, _ = bench_ref.run_score([sys.executable, str(script), str(pidfile)],
                                             env=dict(os.environ), cwd=t, timeout=10.0)
            self.assertEqual(rc, 0)
            self.assertIn("SCORE", out)
            child = int(pidfile.read_text().strip())
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and _pid_running(child):
                time.sleep(0.05)
            self.assertFalse(_pid_running(child),
                             f"lingering descendant {child} survived the success path")

    def test_huge_stdout_line_is_rejected_and_readers_finish(self):
        start = time.monotonic()
        with self.assertRaises(RuntimeError) as raised:
            self.run_script(HUGE_LINE_ENGINE, timeout=15.0)
        self.assertLess(time.monotonic() - start, 30)
        self.assertIn("over-long scoring output line", str(raised.exception))


class WindowsCleanupTests(unittest.TestCase):
    def test_cleanup_without_sigkill_on_windows(self):
        # signal.SIGKILL does not exist on Windows; cleanup must not reference it
        # unconditionally, and must order taskkill /F /T before the parent kill.
        calls = []

        class _WinProcess:
            pid = 4321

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
        with patch.object(bench_ref.os, "name", "nt"), \
                patch.object(bench_ref, "signal", fake_signal), \
                patch.object(bench_ref, "_job_backend", None), \
                patch.object(bench_ref.subprocess, "run", side_effect=fake_run):
            self.assertIsNone(bench_ref._assign_job(proc))
            bench_ref._terminate_tree(proc)
        self.assertIn("terminate", calls)
        self.assertIn("taskkill", calls)
        self.assertIn("kill", calls)
        self.assertLess(calls.index("taskkill"), calls.index("terminate"),
                        "taskkill /F /T must run before the parent terminate")
        self.assertLess(calls.index("taskkill"), calls.index("kill"),
                        "taskkill /F /T must run before the parent kill")


class MainScoreTests(unittest.TestCase):
    def run_main(self, script_text, argv=(), timeout=None, before_main=None):
        """Run bench_ref.main() against a local fake engine script; no model, no network."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "README.md").write_text("readme")
        (root / "README.ja.md").write_text("readme ja")
        (root / "VERSION").write_text("0.0-test")
        pack = root / "pack"
        pack.mkdir()
        script = root / "fake_engine.py"
        script.write_text(script_text)
        cfg = {"exe": sys.executable, "args": ["--glm-pack", str(pack)],
               "tokenizer": str(pack / "tokenizer"), "cwd": str(root)}

        fake_abyss = types.ModuleType("abyss")
        fake_abyss.read_json = lambda path: cfg
        fake_abyss.select_build_backend = lambda backend: None
        fake_abyss.model_key = lambda p: ("M", 100)
        fake_abyss.BENCH_LOSSY = "STRATA_GLM_BENCH_LOSSY_"
        fake_abyss.hip_gpus = lambda c: []
        fake_abyss.S = types.SimpleNamespace(gpus=lambda: [])
        fake_sv = types.ModuleType("serve.server")
        fake_sv.engine_args = lambda c: [str(script)]
        fake_sv.child_env = lambda c: dict(os.environ)
        fake_serve = types.ModuleType("serve")
        fake_serve.server = fake_sv
        fake_st = types.ModuleType("strata_tokenizer")

        class _Tok:
            def __init__(self):
                self.tokens = [str(i) for i in range(64)]

            @classmethod
            def from_dir(cls, d):
                return cls()

            def encode(self, text, parse_special=True):
                return [1, 2, 3]

        fake_st.Tokenizer = _Tok
        full_argv = ["bench_ref.py", str(root / "config.json"), "--tokens", "6", *argv]
        if timeout is not None:
            full_argv += ["--timeout", str(timeout)]
        stdout, stderr = io.StringIO(), io.StringIO()
        result = None
        fake_modules = {"abyss": fake_abyss, "serve": fake_serve,
                        "serve.server": fake_sv, "strata_tokenizer": fake_st}
        saved = {name: sys.modules.get(name) for name in fake_modules}
        sys.modules.update(fake_modules)
        if before_main is not None:
            before_main(root)
        try:
            with patch.object(bench_ref, "ROOT", root), \
                    patch.object(bench_ref.sys, "argv", full_argv), \
                    contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    result = bench_ref.main()
                except SystemExit as exc:
                    result = exc
        finally:
            for name, module in saved.items():       # restore only these; never purge numpy & co.
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        return result, stdout.getvalue(), stderr.getvalue(), root

    def test_check_path_scores_against_the_new_reference(self):
        real_run_score = bench_ref.run_score
        check_paths = []
        live_during_check = []

        def recording_run_score(argv, **kwargs):
            temporary = kwargs["env"].get("STRATA_GLM_SCORE_TOPK")
            if temporary:
                check_paths.append(temporary)
                live = Path(bench_ref.ROOT) / "bench" / "ref" / "M.topk"
                live_during_check.append(live.exists())
            return real_run_score(argv, **kwargs)

        with patch.object(bench_ref, "run_score", side_effect=recording_run_score):
            result, out, err, root = self.run_main(SCORE_ENGINE, argv=["--check"])
        self.assertEqual(result, 0, err + out)
        self.assertIn("written:", out)
        self.assertIn("check: SCORE 5 tokens", out)
        self.assertEqual(len(check_paths), 1)
        self.assertEqual(live_during_check, [False])
        self.assertNotEqual(check_paths[0], str(root / "bench" / "ref" / "M.topk"))
        ref = json.loads((root / "bench" / "ref" / "M.json").read_text())
        self.assertEqual(ref["model"], "M")
        self.assertEqual(ref["nll"], 1.5)
        self.assertEqual(ref["top1"], 50.0)
        data = (root / "bench" / "ref" / "M.topk").read_bytes()
        n, k = 5, 32
        # int32 k header, then per scored position k int32 ids + k float32 log-probs
        self.assertEqual(len(data), 4 + n * k * 8)
        self.assertEqual(struct.unpack_from("<i", data, 0)[0], k)
        for i in range(n):
            ids = struct.unpack_from(f"<{k}i", data, 4 + i * k * 8)
            vals = struct.unpack_from(f"<{k}f", data, 4 + i * k * 8 + k * 4)
            self.assertEqual(len(set(ids)), k)          # distinct token ids per position
            self.assertTrue(all(0 <= t < 64 for t in ids))
            self.assertTrue(all(v == 0.5 for v in vals))

    def test_check_engine_consumes_the_temporary_topk(self):
        """The --check step really reads and validates the temporary top-k.

        The fake engine decodes the file named by STRATA_GLM_SCORE_TOPK, records
        its shape and digest, and emits the required vs-ref comparison only if
        that decode succeeded.  A digest match with the published .topk proves
        the checked bytes are the published bytes.
        """
        result, out, err, root = self.run_main(CHECK_READS_TOPK_ENGINE, argv=["--check"])
        self.assertEqual(result, 0, out + err)
        self.assertIn("written:", out)
        self.assertIn("check: SCORE 5 tokens", out)
        self.assertIn("vs ref: KL 0.0", out)
        marker = json.loads((root / "check_marker.json").read_text())
        published = (root / "bench" / "ref" / "M.topk").read_bytes()
        self.assertTrue(marker["ok"], marker)
        self.assertEqual(marker["k"], 32)
        self.assertEqual(marker["bytes"], len(published))
        self.assertEqual(marker["digest"], hashlib.sha256(published).hexdigest())

    def test_timeout_exits_with_message_and_bounded(self):
        start = time.monotonic()
        result, out, err, _ = self.run_main(PLAIN_SLEEP_ENGINE, timeout=0.5)
        self.assertIsInstance(result, SystemExit)
        self.assertIn("scoring run timed out after 0.5 s", str(result.code))
        self.assertLess(time.monotonic() - start, 15)

    def test_nonzero_exit_with_score_line_still_fails(self):
        result, _, _, _ = self.run_main(SCORE_THEN_FAIL_ENGINE)
        self.assertIsInstance(result, SystemExit)
        self.assertIn("scoring run exited 3: engine blew up", str(result.code))

    def test_nonzero_exit_without_score_line(self):
        result, _, _, _ = self.run_main(FAIL_ENGINE)
        self.assertIsInstance(result, SystemExit)
        self.assertIn("scoring run exited 3: no score here", str(result.code))

    def test_no_score_line_exits(self):
        result, _, _, _ = self.run_main(NO_SCORE_ENGINE)
        self.assertIsInstance(result, SystemExit)
        self.assertIn("no SCORE line: ?", str(result.code))

    def test_unterminated_score_line_is_rejected(self):
        result, _, _, _ = self.run_main(UNTERMINATED_SCORE_ENGINE)
        self.assertIsInstance(result, SystemExit)
        self.assertIn("unterminated SCORE line", str(result.code))

    def test_duplicate_complete_score_line_fails_before_publication(self):
        engine = ('import struct, sys, os\n'
                  'print("SCORE 5 tokens: nll 1.5 top1 50.0%", flush=True)\n'
                  'print("SCORE 5 tokens: nll 9.9 top1 10.0%", flush=True)\n')
        result, out, err, root = self.run_main(engine)
        self.assertIsInstance(result, SystemExit)
        combined = str(result.code) + out + err
        self.assertIn("additional complete SCORE candidate", combined)
        ref_dir = root / "bench" / "ref"
        published = list(ref_dir.glob("*.json")) + list(ref_dir.glob("*.topk")) if ref_dir.exists() else []
        self.assertEqual(published, [], f"references must not be published: {published}")

    def test_duplicate_unterminated_score_line_fails(self):
        engine = ('import sys\n'
                  'print("SCORE 5 tokens: nll 1.5 top1 50.0%", flush=True)\n'
                  'sys.stdout.write("SCORE 5 tokens: nll 9.9 top1 10.0%")\n'
                  'sys.stdout.flush()\n')
        result, out, err, root = self.run_main(engine)
        self.assertIsInstance(result, SystemExit)
        combined = str(result.code) + out + err
        self.assertIn("SCORE", combined)
        ref_dir = root / "bench" / "ref"
        published = list(ref_dir.glob("*.json")) + list(ref_dir.glob("*.topk")) if ref_dir.exists() else []
        self.assertEqual(published, [], f"references must not be published: {published}")

    def test_failed_check_preserves_no_reference_or_exact_old_pair(self):
        engine = SCORE_ENGINE.replace(
            "argv = sys.argv[1:]",
            "if os.environ.get(\"STRATA_GLM_SCORE_TOPK\"):\n"
            "    print(\"deliberate check failure\", file=sys.stderr, flush=True)\n"
            "    sys.exit(9)\n"
            "argv = sys.argv[1:]")
        self.assertNotEqual(engine, SCORE_ENGINE)
        old_json = b'{"old": true}\n'
        old_topk = b"old-topk\x00\xff"
        for existing in (False, True):
            with self.subTest(existing=existing):
                before_main = None
                if existing:
                    def before_main(root):
                        ref_dir = root / "bench" / "ref"
                        ref_dir.mkdir(parents=True)
                        (ref_dir / "M.json").write_bytes(old_json)
                        (ref_dir / "M.topk").write_bytes(old_topk)
                result, out, err, root = self.run_main(
                    engine, argv=["--check"], before_main=before_main)
                self.assertIsInstance(result, SystemExit)
                combined = str(result.code) + out + err
                self.assertIn("scoring run exited 9", combined)
                self.assertIn("deliberate check failure", combined)
                self.assertNotIn("written:", out)
                ref_dir = root / "bench" / "ref"
                if existing:
                    self.assertEqual((ref_dir / "M.json").read_bytes(), old_json)
                    self.assertEqual((ref_dir / "M.topk").read_bytes(), old_topk)
                    self.assertEqual(sorted(path.name for path in ref_dir.iterdir()),
                                     ["M.json", "M.topk"])
                else:
                    remaining = list(ref_dir.iterdir()) if ref_dir.exists() else []
                    self.assertEqual(remaining, [])

    def assert_score_failure_preserves(self, engine, message, argv=()):
        old_json = b'{"model":"M","k":1,"ids":[1,2],"topk":"M.topk"}\n'
        old_topk = struct.pack("<iif", 1, 7, 0.5)
        for existing in (False, True):
            with self.subTest(existing=existing):
                before_main = None
                if existing:
                    def before_main(root):
                        ref_dir = root / "bench" / "ref"
                        ref_dir.mkdir(parents=True)
                        (ref_dir / "M.json").write_bytes(old_json)
                        (ref_dir / "M.topk").write_bytes(old_topk)
                result, out, err, root = self.run_main(
                    engine, argv=argv, before_main=before_main)
                self.assertIsInstance(result, SystemExit, out + err)
                self.assertNotEqual(result.code, 0)
                self.assertIn(message, str(result.code) + out + err)
                self.assertNotIn("written:", out)
                ref_dir = root / "bench" / "ref"
                if existing:
                    self.assertEqual((ref_dir / "M.json").read_bytes(), old_json)
                    self.assertEqual((ref_dir / "M.topk").read_bytes(), old_topk)
                    self.assertEqual(sorted(path.name for path in ref_dir.iterdir()),
                                     ["M.json", "M.topk"])
                else:
                    remaining = list(ref_dir.iterdir()) if ref_dir.exists() else []
                    self.assertEqual(remaining, [])

    def assert_check_failure_preserves(self, engine, message):
        self.assert_score_failure_preserves(engine, message, argv=("--check",))

    def test_trailing_output_failures_preserve_old_pair_or_no_refs(self):
        cases = (
            ('print("ERR late failure", flush=True)\n', "ERR scoring record: late failure"),
            ('sys.stdout.write("ERR partial")\nsys.stdout.flush()\n',
             "unterminated ERR scoring record: ERR partial"),
            ('sys.stdout.write("partial garbage")\nsys.stdout.flush()\n',
             "unterminated final scoring output line"),
            ('print("trailing garbage", flush=True)\n', "unsolicited output after SCORE"),
        )
        for suffix, message in cases:
            with self.subTest(message=message):
                self.assert_score_failure_preserves(SCORE_ENGINE + suffix, message)

    def test_check_trailing_err_preserves_old_pair_or_no_refs(self):
        engine = SCORE_ENGINE + (
            'if os.environ.get("STRATA_GLM_SCORE_TOPK"):\n'
            '    print("ERR late check failure", flush=True)\n')
        self.assert_check_failure_preserves(engine, "ERR scoring record: late check failure")

    def test_check_missing_reference_comparison_preserves_old_pair_or_no_refs(self):
        engine = SCORE_ENGINE.replace(
            " | vs ref: KL 0.0 (max 0.1), same top token 100.0%", "")
        self.assertNotEqual(engine, SCORE_ENGINE)
        self.assert_check_failure_preserves(engine, "lacks a complete 'vs ref:'")

    def test_check_wrong_token_count_preserves_old_pair_or_no_refs(self):
        engine = SCORE_ENGINE.replace(
            'print(f"SCORE {n} tokens:',
            'if os.environ.get("STRATA_GLM_SCORE_TOPK"):\n'
            '    n += 1\n'
            'print(f"SCORE {n} tokens:')
        self.assertNotEqual(engine, SCORE_ENGINE)
        self.assert_check_failure_preserves(engine, "--check SCORE reports 6 tokens, expected 5")

    def test_check_huge_kl_is_explicitly_informational_not_a_quality_gate(self):
        engine = SCORE_ENGINE.replace(
            "KL 0.0 (max 0.1)", "KL 999999.0 (max 1000000.0)")
        old_json = b'{"model":"M","k":1,"ids":[1,2],"topk":"M.topk"}\n'
        old_topk = struct.pack("<iif", 1, 7, 0.5)

        def before_main(root):
            ref_dir = root / "bench" / "ref"
            ref_dir.mkdir(parents=True)
            (ref_dir / "M.json").write_bytes(old_json)
            (ref_dir / "M.topk").write_bytes(old_topk)

        result, out, err, root = self.run_main(
            engine, argv=["--check"], before_main=before_main)
        self.assertEqual(result, 0, out + err)
        self.assertIn("written:", out)
        self.assertIn("informational comparison; no automatic KL threshold", out)
        self.assertIn("KL 999999.0", out)
        self.assertNotIn("threshold passed", out.lower())
        self.assertNotIn("validated", out.lower())
        self.assertIn("informational comparison", bench_ref.__doc__)
        self.assertIn("no automatic KL threshold", bench_ref.__doc__)
        ref_dir = root / "bench" / "ref"
        self.assertNotEqual((ref_dir / "M.json").read_bytes(), old_json)
        self.assertNotEqual((ref_dir / "M.topk").read_bytes(), old_topk)

    def test_slow_duplicate_score_reader_prevents_publication(self):
        original_add = bench_ref._ScoreOutput.add
        second_started = threading.Event()
        release_second = threading.Event()

        def slow_add(output, line, error):
            if line and line.startswith("SCORE") and output.candidate_seen:
                second_started.set()
                release_second.wait(5)
            return original_add(output, line, error)

        engine = SCORE_ENGINE + 'print("SCORE 5 tokens: nll 9.9 top1 10.0%", flush=True)\n'
        try:
            with patch.object(bench_ref._ScoreOutput, "add", new=slow_add), \
                    patch.object(bench_ref, "SCORE_DRAIN_TIMEOUT", 0.05):
                result, out, err, root = self.run_main(engine)
        finally:
            release_second.set()
        self.assertTrue(second_started.is_set())
        self.assertIsInstance(result, SystemExit)
        combined = str(result.code) + out + err
        self.assertIn("stdout reader remained alive", combined)
        self.assertNotIn("written:", out)
        ref_dir = root / "bench" / "ref"
        remaining = list(ref_dir.iterdir()) if ref_dir.exists() else []
        self.assertEqual(remaining, [])


class ReviewRegressionTests(unittest.TestCase):
    def test_score_output_collector_bounds_short_line_flood(self):
        output = bench_ref._ScoreOutput()
        for i in range(20000):
            output.add(f"line {i}\n", None)
        self.assertLessEqual(output.retained_bytes, bench_ref.SCORE_OUTPUT_TAIL_BYTES)
        text = output.text()
        self.assertLessEqual(len(text.encode("utf-8")), bench_ref.SCORE_OUTPUT_TAIL_BYTES)
        self.assertIn("line 19999", text)
        self.assertNotIn("SCORE", text)

    def test_score_collector_rejects_additional_candidates(self):
        output = bench_ref._ScoreOutput()
        output.add("noise\n", None)
        output.add("SCORE 1 tokens: nll 1.5 top1 50.0%\n", None)
        self.assertIsNone(output.protocol_error)
        output.add("SCORE later candidate must be rejected\n", None)
        self.assertIsNotNone(output.protocol_error)
        self.assertIn("additional complete SCORE candidate", output.protocol_error)
        text = output.text()
        self.assertEqual(text.count("SCORE"), 1)
        self.assertIn("SCORE 1 tokens", text)
        self.assertLessEqual(output.retained_bytes,
                             bench_ref.SCORE_CANDIDATE_BYTES + bench_ref.SCORE_OUTPUT_TAIL_BYTES)

    def test_score_collector_rejects_unterminated_additional_candidate(self):
        output = bench_ref._ScoreOutput()
        output.add("SCORE 1 tokens: nll 1.5 top1 50.0%\n", None)
        output.add("SCORE 2 tokens: nll 2.5 top1 60.0%", "unterminated")
        self.assertIsNotNone(output.protocol_error)
        self.assertIn("additional unterminated SCORE candidate", output.protocol_error)

    def test_score_collector_rejects_overlong_additional_candidate(self):
        output = bench_ref._ScoreOutput()
        output.add("SCORE 1 tokens: nll 1.5 top1 50.0%\n", None)
        output.add("SCORE " + "x" * (bench_ref.SCORE_MAX_LINE + 1), "too long")
        self.assertIsNotNone(output.protocol_error)
        self.assertIn("additional over-long SCORE candidate", output.protocol_error)

    def test_score_collector_rejects_unterminated_first_candidate(self):
        partial = bench_ref._ScoreOutput()
        partial.add("SCORE 6 tokens: nll 1.5 top1 50.0%", "unterminated")
        self.assertIsNotNone(partial.protocol_error)
        self.assertIn("unterminated SCORE line", partial.protocol_error)

    def test_score_collector_rejects_trailing_and_overlong_output(self):
        score = "SCORE 1 tokens: nll 1.5 top1 50.0%\n"
        cases = (
            ("ERR late failure\n", None, "ERR scoring record"),
            ("ERR partial", "unterminated", "unterminated ERR"),
            ("partial garbage", "unterminated", "unterminated final"),
            ("trailing garbage\n", None, "unsolicited output after SCORE"),
            ("x" * (bench_ref.SCORE_MAX_LINE + 1), "too long", "over-long"),
        )
        for line, error, message in cases:
            with self.subTest(message=message):
                output = bench_ref._ScoreOutput()
                output.add(score, None)
                output.add(line, error)
                self.assertIsNotNone(output.protocol_error)
                self.assertIn(message, output.protocol_error)
        for record in ("INFO late\n", "NOTE late\n"):
            with self.subTest(informational=record):
                output = bench_ref._ScoreOutput()
                output.add(score, None)
                output.add(record, None)
                self.assertIsNone(output.protocol_error)

    def test_stderr_tail_snapshots_are_thread_safe(self):
        tail = bench_ref._ScoreStderrTail()
        barrier = threading.Barrier(2)

        def writer():
            barrier.wait()
            for i in range(5000):
                tail.append(f"line {i}")

        thread = threading.Thread(target=writer)
        thread.start()
        barrier.wait()
        for _ in range(5000):
            tail.snapshot()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(tail.snapshot()[-1], "line 4999")

    def test_reader_completion_requires_confirmed_eof(self):
        class _StoppedThread:
            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        proc = types.SimpleNamespace(stdout=None, stderr=None)
        threads = [_StoppedThread(), _StoppedThread()]
        out_state = bench_ref._ScoreReaderState()
        err_state = bench_ref._ScoreReaderState()
        out_state.finish()
        err_state.finish()
        bench_ref._finish_score_readers(proc, threads, out_state, err_state)

        missing_eof = bench_ref._ScoreReaderState()
        with self.assertRaises(RuntimeError) as raised:
            bench_ref._finish_score_readers(proc, threads, out_state, missing_eof)
        self.assertIn("stderr reader did not confirm EOF", str(raised.exception))

    def test_run_score_short_line_flood_returns_bounded_output(self):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "flood.py"
            script.write_text("import sys\nfor i in range(20000):\n    print(f'line {i}', flush=True)\n")
            rc, out, _ = bench_ref.run_score([sys.executable, str(script)],
                                             env=dict(os.environ), cwd=t, timeout=15)
        self.assertEqual(rc, 0)
        self.assertLessEqual(len(out.encode("utf-8")), bench_ref.SCORE_OUTPUT_TAIL_BYTES)
        self.assertNotIn("SCORE", out)

    @unittest.skipUnless(os.name == "posix", "POSIX leader-reap retry semantics")
    def test_post_kill_wait_timeout_reports_failure_and_allows_retry(self):
        class _FlakyProcess:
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
        self.assertFalse(bench_ref._terminate_tree(proc))
        self.assertFalse(getattr(proc, "_cleaned_up", False))
        self.assertIn("not reaped", proc._cleanup_error)
        self.assertTrue(bench_ref._terminate_tree(proc))
        self.assertTrue(proc._cleaned_up)
        self.assertEqual(proc.wait_timeouts,
                         [bench_ref.SCORE_TERM_TIMEOUT, bench_ref.SCORE_KILL_TIMEOUT,
                          bench_ref.SCORE_TERM_TIMEOUT])

    def test_windows_job_assignment_precedes_readers_and_survives_leader_exit(self):
        events = []

        class _JobProcess:
            stdout = iter([])
            stderr = iter([])
            stdin = None
            _handle = 77

            def poll(self):
                return None

            def wait(self, timeout=None):
                events.append("wait")
                return 0

            def terminate(self):
                events.append("parent-terminate")

            def kill(self):
                events.append("parent-kill")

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

        proc = _JobProcess()
        real_thread = threading.Thread

        def popen(*args, **kwargs):
            events.append("popen")
            return proc

        def thread_factory(*args, **kwargs):
            events.append("thread")
            return real_thread(*args, **kwargs)

        with patch.object(bench_ref.os, "name", "nt"), \
                patch.object(bench_ref, "_job_backend", _Backend()), \
                patch.object(bench_ref.subprocess, "Popen", side_effect=popen), \
                patch.object(bench_ref.threading, "Thread", new=thread_factory):
            rc, out, err = bench_ref.run_score(["fake"], env={}, cwd=None, timeout=2)
        self.assertEqual((rc, out, err), (0, "", []))
        self.assertEqual(events[:3], ["popen", "assign", "thread"])
        self.assertLess(events.index("wait"), events.index("job-terminate"))
        self.assertLess(events.index("job-terminate"), events.index("job-close"))
        self.assertNotIn("parent-kill", events)
        self.assertTrue(proc._cleaned_up)
        self.assertIsNone(proc._job_handle)

    def test_windows_success_without_job_or_pre_reap_fallback_reports_cleanup_failure(self):
        class _Process:
            pid = 4321
            stdout = iter([])
            stderr = iter([])
            stdin = None

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        proc = _Process()
        with patch.object(bench_ref.os, "name", "nt"), \
                patch.object(bench_ref, "_job_backend", None), \
                patch.object(bench_ref.subprocess, "Popen", return_value=proc):
            with self.assertRaises(RuntimeError) as raised:
                bench_ref.run_score(["fake"], env={}, cwd=None, timeout=2)
        self.assertIn("cleanup", str(raised.exception))
        self.assertFalse(getattr(proc, "_cleaned_up", False))

    def test_windows_no_job_never_taskkills_after_leader_reap(self):
        class _ReapedProcess:
            pid = 4321

            def poll(self):
                return 0

            def wait(self, timeout=None):
                raise AssertionError("a reaped leader must not be waited on again")

            def terminate(self):
                raise AssertionError("a reaped leader must not be terminated")

            def kill(self):
                raise AssertionError("a reaped leader must not be killed")

        proc = _ReapedProcess()
        with patch.object(bench_ref.os, "name", "nt"), \
                patch.object(bench_ref, "_job_backend", None), \
                patch.object(bench_ref.subprocess, "run") as run:
            self.assertFalse(bench_ref._terminate_tree(proc))
        run.assert_not_called()
        self.assertFalse(getattr(proc, "_cleaned_up", False))

    def test_usage_documents_timeout(self):
        self.assertIn("--timeout", bench_ref.__doc__)
        self.assertIn("86400", bench_ref.__doc__)


class PostSpawnInterruptTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "real engine and process-group cleanup")
    def run_interrupted_engine(self, text, args, interrupt):
        with tempfile.TemporaryDirectory() as t:
            script = Path(t) / "engine.py"
            pidfile = Path(t) / "child.pid"
            script.write_text(text)
            real_popen = bench_ref.subprocess.Popen
            procs = []

            def capturing(*a, **kw):
                proc = real_popen(*a, **kw)
                procs.append(proc)
                return proc

            argv = [sys.executable, str(script), *args(pidfile)]
            with patch.object(bench_ref.subprocess, "Popen", side_effect=capturing), interrupt:
                with self.assertRaises(KeyboardInterrupt):
                    bench_ref.run_score(argv, env=dict(os.environ), cwd=t, timeout=5)
            self.assertEqual(len(procs), 1)
            self.assertIsNotNone(procs[0].poll(), "engine leader survived post-spawn KeyboardInterrupt")
            child = int(pidfile.read_text().strip()) if pidfile.exists() else None
            for stream in (procs[0].stdout, procs[0].stderr):
                try:
                    stream.close()
                except Exception:
                    pass
            return child

    def test_reader_construction_interrupt_cleans_real_engine(self):
        real_thread = threading.Thread
        calls = [0]

        def flaky_thread(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 1:
                raise KeyboardInterrupt
            return real_thread(*args, **kwargs)

        child = self.run_interrupted_engine(
            PLAIN_SLEEP_ENGINE, lambda pidfile: [],
            patch.object(bench_ref.threading, "Thread", new=flaky_thread))
        self.assertIsNone(child)

    def test_reader_thread_start_interrupt_cleans_real_engine(self):
        real_start = threading.Thread.start
        calls = [0]

        def flaky_start(thread):
            calls[0] += 1
            if calls[0] == 2:
                raise KeyboardInterrupt
            return real_start(thread)

        child = self.run_interrupted_engine(
            PLAIN_SLEEP_ENGINE, lambda pidfile: [],
            patch.object(bench_ref.threading.Thread, "start", new=flaky_start))
        self.assertIsNone(child)

    def test_success_cleanup_interrupt_still_kills_same_group_descendant(self):
        child = self.run_interrupted_engine(
            LINGER_SCORE_ENGINE, lambda pidfile: [str(pidfile)],
            patch.object(bench_ref, "_reap_group", side_effect=KeyboardInterrupt))
        self.assertIsNotNone(child)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _pid_running(child):
            time.sleep(0.05)
        self.assertFalse(_pid_running(child), f"descendant {child} survived interrupted success cleanup")


check = bench_ref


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
    cleanup_name = "_terminate_tree"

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
    cleanup_name = "_terminate_tree"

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
    cleanup_name = "_terminate_tree"
    term_timeout = check.SCORE_TERM_TIMEOUT
    kill_timeout = check.SCORE_KILL_TIMEOUT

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
    def test_wait_slices_are_capped_and_overflow_is_controlled(self):
        proc = _FreshGroupProcess()
        result = check._wait_with_deadline(
            proc, time.monotonic() + check.MAX_TIMEOUT_SECONDS, ["fake"], check.MAX_TIMEOUT_SECONDS)
        self.assertEqual(result, 0)
        wait_timeout = proc.calls[0][1]
        self.assertGreater(wait_timeout, 0)
        self.assertLessEqual(wait_timeout, check.MAX_WAIT_SECONDS)

        class _OverflowWait:
            def wait(self, timeout=None):
                raise OverflowError("too large")

        with self.assertRaises(subprocess.TimeoutExpired):
            check._wait_with_deadline(
                _OverflowWait(), time.monotonic() + check.MAX_TIMEOUT_SECONDS, ["fake"], check.MAX_TIMEOUT_SECONDS)



class ScoreGrammarRegressionTests(unittest.TestCase):
    run_main = MainScoreTests.run_main

    @staticmethod
    def engine_with_line(line):
        """Return a valid-dump engine emitting the supplied SCORE f-string."""
        return (
            "import os, struct, sys\n"
            "argv = sys.argv[1:]\n"
            "n = len(argv[argv.index('--tokens') + 1].split(',')) - 1\n"
            "dump = os.environ.get('STRATA_GLM_SCORE_DUMP')\n"
            "if dump:\n"
            "    with open(dump, 'wb') as f:\n"
            "        f.write(struct.pack('<%df' % (n * 64), *([0.5] * (n * 64))))\n"
            f"print(f{line!r}, flush=True)\n"
        )

    def test_invalid_numeric_fields_are_rejected(self):
        lines = (
            "SCORE 1 tokens: nll 1.5 top1 101.0%",
            "SCORE 1 tokens: nll 1.5 ppl 1e9999 top1 50.0%",
            "SCORE 1 tokens: nll 1.5 ppl 0.0 top1 50.0%",
            "SCORE 1 tokens: nll 1.5 top1 50.0% "
            "KL 1e9999 (max 0.1), same top token 100.0%",
            "SCORE 1 tokens: nll 1.5 top1 50.0% "
            "KL 0.0 (max 1e9999), same top token 100.0%",
            "SCORE 1 tokens: nll 1.5 top1 50.0% "
            "KL 0.0 (max 0.1), same top token 101.0%",
            "SCORE 1 tokens: nll 1.5 top1 50.0% | vs ref: "
            "KL 0.0 (max 0.1), same top token 1e9999%",
            "SCORE 1 tokens: nll 1.5 top1 50.0% | 1e9999 ms/token "
            "(token path 2.0) | cpu lane 3 experts, vram hit 95.0%",
            "SCORE 1 tokens: nll 1.5 top1 50.0% | 1.0 ms/token "
            "(token path 1e9999) | cpu lane 3 experts, vram hit 95.0%",
            "SCORE 1 tokens: nll 1.5 top1 50.0% | 1.0 ms/token "
            "(token path 2.0) | cpu lane 3 experts, vram hit 1e9999%",
        )
        for line in lines:
            with self.subTest(line=line):
                with self.assertRaises(bench_ref.ScoreError):
                    bench_ref._parse_score(line)

    def test_main_rejects_invalid_numbers_without_writing_references(self):
        lines = (
            "SCORE {n} tokens: nll 1.5 top1 101.0%",
            "SCORE {n} tokens: nll 1.5 ppl 1e9999 top1 50.0%",
            "SCORE {n} tokens: nll 1.5 top1 50.0% "
            "KL 1e9999 (max 0.1), same top token 100.0%",
            "SCORE {n} tokens: nll 1.5 top1 50.0% | 1.0 ms/token "
            "(token path 2.0) | cpu lane 3 experts, vram hit 1e9999%",
        )
        for line in lines:
            with self.subTest(line=line):
                result, out, err, root = self.run_main(self.engine_with_line(line))
                self.assertIsInstance(result, SystemExit, out + err)
                self.assertNotEqual(result.code, 0)
                self.assertIn("invalid SCORE line", str(result.code))
                self.assertNotIn("written:", out)
                ref_dir = root / "bench" / "ref"
                self.assertFalse(list(ref_dir.glob("*.json")))
                self.assertFalse(list(ref_dir.glob("*.topk")))

    def test_valid_score_grammar(self):
        lines = (
            "SCORE 6 tokens: nll 1.5 top1 50.0%",
            "SCORE 6 tokens: nll 1.5 top1 50.0% KL 0.0 (max 0.1), same top token 100.0%",
            "SCORE 6 tokens: nll 1.50000 ppl 4.48169 top1 50.00% | vs ref: "
            "KL 0.000000 (max 0.1000), same top token 100.00% | 1.0 ms/token "
            "(token path 2.00) | cpu lane 3 experts, vram hit 95.50%",
        )
        for line in lines:
            with self.subTest(line=line):
                fields = bench_ref._parse_score(line)
                expected = {"tokens": 6, "nll": 1.5, "top1": 50.0}
                if "| vs ref:" in line:
                    expected["ref_kl"] = 0.0
                self.assertEqual(fields, expected)

    def test_malformed_score_lines_raise_controlled_error(self):
        lines = (
            "SCORE garbage",
            "SCORE 0 tokens: nll 1.5 top1 50.0%",
            "SCORE 1 tokens",
            "SCORE 1 tokens: nll nope top1 50.0%",
            "SCORE 1 tokens: nll 1e9999 top1 50.0%",
            "SCORE 1 tokens: nll 1.0 top1 50.0% trailing garbage",
        )
        for line in lines:
            with self.subTest(line=line):
                with self.assertRaises(bench_ref.ScoreError):
                    bench_ref._parse_score(line)

    def test_main_malformed_and_zero_score_lines_exit_cleanly(self):
        cases = (
            ('print("SCORE garbage", flush=True)\n', "invalid SCORE line"),
            ('print("SCORE 0 tokens: nll 1.5 top1 50.0%", flush=True)\n', "positive"),
            ('print("SCORE 5 tokens: nll 1.5 top1 50.0%", flush=True)\n',
             "could not read scoring dump"),
        )
        for script, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                result, out, err, _ = self.run_main(script)
                self.assertIsInstance(result, SystemExit, out + err)
                message = str(result.code)
                self.assertIn(diagnostic, message)
                self.assertNotIn("AttributeError", message)
                self.assertNotIn("ZeroDivisionError", message)
                self.assertNotIn("Traceback", message + out + err)

    def test_main_rejects_score_count_inconsistent_with_ids(self):
        script = SCORE_ENGINE.replace('SCORE {n} tokens:', 'SCORE {n + 1} tokens:')
        result, out, err, _ = self.run_main(script)
        self.assertIsInstance(result, SystemExit, out + err)
        self.assertIn("expected 5 scored positions from 6 ids", str(result.code))


class ReferenceWriteRegressionTests(unittest.TestCase):
    run_main = MainScoreTests.run_main

    def assert_no_references(self, root):
        ref_dir = root / "bench" / "ref"
        if ref_dir.exists():
            self.assertEqual([p.name for p in ref_dir.iterdir()], [])

    def test_main_rejects_narrow_nan_and_inf_dumps_without_writing_references(self):
        cases = ((NARROW_DUMP_ENGINE, "fewer than --k"),
                 (NONFINITE_DUMP_ENGINE.replace("__BAD__", "nan"), "non-finite"),
                 (NONFINITE_DUMP_ENGINE.replace("__BAD__", "inf"), "non-finite"))
        for script, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                result, out, err, root = self.run_main(script)
                self.assertIsInstance(result, SystemExit, out + err)
                self.assertNotEqual(result.code, 0)
                self.assertIn(diagnostic, str(result.code))
                self.assertNotIn("written:", out)
                self.assert_no_references(root)

    def test_main_rejects_nonpositive_k_before_scoring(self):
        for k in ("0", "-1", "-32"):
            with self.subTest(k=k):
                result, out, err, root = self.run_main(MARKER_SCORE_ENGINE, argv=["--k", k])
                self.assertIsInstance(result, SystemExit, out + err)
                self.assertNotEqual(result.code, 0)
                self.assertIn("--k", err)
                self.assertFalse((root / "scored.marker").exists(),
                                 "scoring ran before the --k validation")
                self.assertNotIn("written:", out)
                self.assert_no_references(root)

    def test_positive_k_type_helper(self):
        self.assertEqual(bench_ref._positive_int("8"), 8)
        for bad in ("0", "-1", "x", "1.5"):
            with self.subTest(bad=bad):
                with self.assertRaises(bench_ref.argparse.ArgumentTypeError):
                    bench_ref._positive_int(bad)

    def test_topk_binary_layout_and_content(self):
        result, out, err, root = self.run_main(DISTINCT_DUMP_ENGINE, argv=["--k", "4"])
        self.assertEqual(result, 0, err + out)
        data = (root / "bench" / "ref" / "M.topk").read_bytes()
        n, k, w = 5, 4, 64
        self.assertEqual(len(data), 4 + n * k * 8)
        self.assertEqual(struct.unpack_from("<i", data, 0)[0], k)
        for p in range(n):
            ids = struct.unpack_from(f"<{k}i", data, 4 + p * k * 8)
            vals = struct.unpack_from(f"<{k}f", data, 4 + p * k * 8 + k * 4)
            self.assertEqual(list(ids), [w - 1 - j for j in range(k)])
            self.assertEqual(list(vals), [float(p * w + w - 1 - j) for j in range(k)])
        ref = json.loads((root / "bench" / "ref" / "M.json").read_text())
        self.assertEqual(ref["k"], 4)
        self.assertEqual(ref["topk"], "M.topk")


class DumpPublicationAndTokenRegressionTests(unittest.TestCase):
    run_main = MainScoreTests.run_main

    def assert_no_references(self, root):
        ref_dir = root / "bench" / "ref"
        if ref_dir.exists():
            self.assertEqual(list(ref_dir.iterdir()), [])

    @staticmethod
    def engine_with_dump_writer(writer):
        return (
            "import os, struct, sys\n"
            "argv = sys.argv[1:]\n"
            "n = len(argv[argv.index('--tokens') + 1].split(',')) - 1\n"
            "dump = os.environ.get('STRATA_GLM_SCORE_DUMP')\n"
            "if dump:\n"
            "    with open(dump, 'wb') as f:\n"
            f"        {writer}\n"
            "print(f'SCORE {n} tokens: nll 1.5 top1 50.0%', flush=True)\n"
        )

    def test_main_rejects_non_vocab_widths_without_references(self):
        for width in (32, 128):       # >= k but < vocab, and doubled whole rows
            with self.subTest(width=width):
                writer = (f'f.write(struct.pack("<" + str(n * {width}) + "f", '
                          f'*([0.5] * (n * {width}))))')
                result, out, err, root = self.run_main(self.engine_with_dump_writer(writer))
                self.assertIsInstance(result, SystemExit, out + err)
                self.assertIn("not tokenizer vocabulary size 64", str(result.code))
                self.assertNotIn("written:", out)
                self.assert_no_references(root)

    def test_main_rejects_k_above_vocab_before_scoring_or_writes(self):
        result, out, err, root = self.run_main(MARKER_SCORE_ENGINE, argv=["--k", "65"])
        self.assertIsInstance(result, SystemExit, out + err)
        self.assertIn("exceeds tokenizer vocabulary size 64", str(result.code))
        self.assertFalse((root / "scored.marker").exists())
        self.assertNotIn("written:", out)
        self.assert_no_references(root)

    def test_main_rejects_out_of_range_topk_ids_without_references(self):
        import numpy as np
        real_argsort = np.argsort
        def out_of_range(*args, **kwargs):
            order = real_argsort(*args, **kwargs)
            order[:, 0] = 64
            return order
        with patch.object(np, "argsort", side_effect=out_of_range):
            result, out, err, root = self.run_main(SCORE_ENGINE, argv=["--k", "4"])
        self.assertIsInstance(result, SystemExit, out + err)
        self.assertIn("top-k token ids outside 0..63", str(result.code))
        self.assertNotIn("written:", out)
        self.assert_no_references(root)

    def test_main_rejects_trailing_partial_float_bytes_without_references(self):
        pack = 'struct.pack("<%df" % (n * 64), *([0.5] * (n * 64)))'
        for trailing in (b"\x01", b"\x01\x02", b"\x01\x02\x03"):
            with self.subTest(trailing=trailing):
                writer = f"f.write({pack} + bytes({list(trailing)}))"
                result, out, err, root = self.run_main(self.engine_with_dump_writer(writer))
                self.assertIsInstance(result, SystemExit, out + err)
                self.assertIn("multiple of 4 bytes", str(result.code))
                self.assertNotIn("Traceback", out + err + str(result.code))
                self.assert_no_references(root)

    def test_main_rejects_empty_oversized_and_wrong_position_dumps(self):
        pack = 'struct.pack("<%df" % (n * 64), *([0.5] * (n * 64)))'
        cases = (
            ("pass", "empty"),
            (f"f.truncate({bench_ref.SCORE_DUMP_MAX_BYTES + 1})", "cap"),
            ('f.write(struct.pack("<%df" % (n * 64 + 1), *([0.5] * (n * 64 + 1))))',
             "not a multiple"),
        )
        for writer, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                result, out, err, root = self.run_main(self.engine_with_dump_writer(writer))
                self.assertIsInstance(result, SystemExit, out + err)
                self.assertIn(diagnostic, str(result.code))
                self.assertNotIn("Traceback", out + err + str(result.code))
                self.assert_no_references(root)

    def test_dump_loader_cap_short_read_and_nonfinite_are_controlled(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as t:
            dump = Path(t) / "dump.bin"
            dump.write_bytes(struct.pack("<4f", 0.5, 0.5, 0.5, 0.5))
            with patch.object(bench_ref, "SCORE_DUMP_MAX_BYTES", 8), \
                    patch.object(np, "fromfile") as fromfile:
                with self.assertRaises(bench_ref.ScoreError) as raised:
                    bench_ref._load_score_dump(dump, 2, 2, 2, np)
                self.assertIn("cap", str(raised.exception))
                fromfile.assert_not_called()
            with patch.object(np, "fromfile",
                              return_value=np.array([0.5], dtype=np.float32)):
                with self.assertRaises(bench_ref.ScoreError) as raised:
                    bench_ref._load_score_dump(dump, 2, 2, 2, np)
                self.assertIn("exactly", str(raised.exception))
            dump.write_bytes(struct.pack("<4f", 0.5, 0.5, float("nan"), 0.5))
            with self.assertRaises(bench_ref.ScoreError) as raised:
                bench_ref._load_score_dump(dump, 2, 2, 2, np)
            self.assertIn("non-finite", str(raised.exception))

    def test_tokens_positive_cli_and_direct_guard_precede_scoring(self):
        for value in ("0", "-2", "-32"):
            with self.subTest(cli=value):
                result, out, err, root = self.run_main(
                    MARKER_SCORE_ENGINE, argv=["--tokens", value])
                self.assertIsInstance(result, SystemExit, out + err)
                self.assertIn("--tokens", err)
                self.assertFalse((root / "scored.marker").exists())
                self.assert_no_references(root)
        for value in (0, -2, -32):
            with self.subTest(direct=value):
                namespace = types.SimpleNamespace(tokens=value, k=32)
                stderr = io.StringIO()
                with patch.object(bench_ref.argparse.ArgumentParser, "parse_args",
                                  return_value=namespace), \
                        patch.object(bench_ref, "run_score") as score, \
                        contextlib.redirect_stderr(stderr):
                    rc = bench_ref.main()
                self.assertNotEqual(rc, 0)
                self.assertIn("--tokens", stderr.getvalue())
                score.assert_not_called()

    def rename_failure(self, fail_at, interrupt=False):
        real_replace = bench_ref.os.replace
        calls = [0]
        def flaky(src, dst):
            calls[0] += 1
            if calls[0] == fail_at:
                if interrupt:
                    real_replace(src, dst)
                    raise KeyboardInterrupt()
                raise OSError("injected rename failure")
            return real_replace(src, dst)
        return patch.object(bench_ref.os, "replace", side_effect=flaky)

    @staticmethod
    def old_pair(root):
        ref_dir = root / "bench" / "ref"
        ref_dir.mkdir(parents=True, exist_ok=True)
        topk_bytes = struct.pack("<iif", 1, 7, -0.5)
        ref_bytes = b'{"model":"old","k":1,"topk":"M.topk"}\n'
        (ref_dir / "M.topk").write_bytes(topk_bytes)
        (ref_dir / "M.json").write_bytes(ref_bytes)
        return topk_bytes, ref_bytes

    def assert_old_pair(self, root, topk_bytes, ref_bytes):
        ref_dir = root / "bench" / "ref"
        self.assertEqual((ref_dir / "M.topk").read_bytes(), topk_bytes)
        self.assertEqual((ref_dir / "M.json").read_bytes(), ref_bytes)
        self.assertEqual(sorted(p.name for p in ref_dir.iterdir()), ["M.json", "M.topk"])

    @staticmethod
    def publication_files(root, existing=True):
        topk = root / "M.topk"
        ref_path = root / "M.json"
        topk_bytes = struct.pack("<iif", 1, 7, -0.5)
        ref_bytes = b'{"model":"old","k":1,"topk":"M.topk"}\n'
        if existing:
            topk.write_bytes(topk_bytes)
            ref_path.write_bytes(ref_bytes)
        topk_tmp = root / "new.topk.tmp"
        json_tmp = root / "new.json.tmp"
        topk_tmp.write_bytes(struct.pack("<iif", 1, 8, -1.0))
        json_tmp.write_bytes(b'{"model":"new"}\n')
        return topk, ref_path, topk_tmp, json_tmp, topk_bytes, ref_bytes

    def test_main_publication_failures_preserve_old_pair_or_leave_no_references(self):
        for existing in (False, True):
            for fail_at in (1, 2):
                with self.subTest(existing=existing, fail_at=fail_at):
                    holder = {}
                    def seed(root):
                        holder["old"] = self.old_pair(root)
                    with self.rename_failure(fail_at):
                        result, out, err, root = self.run_main(
                            SCORE_ENGINE, before_main=seed if existing else None)
                    self.assertIsInstance(result, SystemExit, out + err)
                    self.assertIn("could not publish references", str(result.code))
                    self.assertNotIn("Traceback", out + err + str(result.code))
                    if existing:
                        self.assert_old_pair(root, *holder["old"])
                    else:
                        self.assert_no_references(root)

    def test_publication_rolls_back_rename_errors_and_interrupts_exactly(self):
        for fail_at in (1, 2):
            for interrupt in (False, True):
                with self.subTest(fail_at=fail_at, interrupt=interrupt):
                    with tempfile.TemporaryDirectory() as t:
                        root = Path(t)
                        topk = root / "M.topk"
                        ref_path = root / "M.json"
                        topk_bytes = struct.pack("<iif", 1, 7, -0.5)
                        ref_bytes = b'{"model":"old","k":1,"topk":"M.topk"}\n'
                        topk.write_bytes(topk_bytes)
                        ref_path.write_bytes(ref_bytes)
                        topk_tmp = root / "new.topk.tmp"
                        json_tmp = root / "new.json.tmp"
                        topk_tmp.write_bytes(struct.pack("<iif", 1, 8, -1.0))
                        json_tmp.write_bytes(b'{"model":"new"}\n')
                        with self.rename_failure(fail_at, interrupt=interrupt):
                            if interrupt:
                                with self.assertRaises(KeyboardInterrupt):
                                    bench_ref._publish_reference_pair(
                                        topk_tmp, json_tmp, topk, ref_path)
                            else:
                                with self.assertRaises(OSError):
                                    bench_ref._publish_reference_pair(
                                        topk_tmp, json_tmp, topk, ref_path)
                        self.assertEqual(topk.read_bytes(), topk_bytes)
                        self.assertEqual(ref_path.read_bytes(), ref_bytes)
                        self.assertEqual(sorted(p.name for p in root.iterdir()),
                                         ["M.json", "M.topk"])

    def test_main_interrupt_also_restores_pre_existing_pair(self):
        holder = {}
        def seed(root):
            holder["root"] = root
            holder["old"] = self.old_pair(root)
        with self.rename_failure(2, interrupt=True):
            with self.assertRaises(KeyboardInterrupt):
                self.run_main(SCORE_ENGINE, before_main=seed)
        self.assert_old_pair(holder["root"], *holder["old"])

    def test_restore_copy_fallback_uses_atomic_same_directory_replace(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            backup = root / "old.backup"
            destination = root / "M.topk"
            backup.write_bytes(b"old bytes")
            destination.write_bytes(b"new bytes")
            real_replace = bench_ref.os.replace
            real_copy = bench_ref.shutil.copyfile
            calls = [0]
            copies = []
            def flaky_replace(src, dst):
                calls[0] += 1
                if calls[0] == 1:
                    raise OSError("injected restore rename failure")
                return real_replace(src, dst)
            def copying(src, dst):
                copies.append((Path(src), Path(dst)))
                return real_copy(src, dst)
            with patch.object(bench_ref.os, "replace", side_effect=flaky_replace), \
                    patch.object(bench_ref.shutil, "copyfile", side_effect=copying):
                bench_ref._restore_backup(backup, destination)
            self.assertEqual(calls[0], 2)
            self.assertEqual(destination.read_bytes(), b"old bytes")
            self.assertEqual(backup.read_bytes(), b"old bytes")
            self.assertEqual(len(copies), 1)
            self.assertEqual(copies[0][0], backup)
            self.assertNotEqual(copies[0][1], destination)
            self.assertEqual(copies[0][1].parent, root)
            self.assertEqual(list(root.glob("*.rollback")), [])

    def test_restore_copy_failure_never_truncates_live_destination(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            backup = root / "old.backup"
            destination = root / "M.topk"
            backup.write_bytes(b"old bytes")
            destination.write_bytes(b"new bytes")
            copies = []
            def fail_replace(src, dst):
                raise OSError("injected restore rename failure")
            def broken_copy(src, dst):
                copies.append(Path(dst))
                Path(dst).write_bytes(b"partial")
                raise OSError("injected copy failure")
            with patch.object(bench_ref.os, "replace", side_effect=fail_replace), \
                    patch.object(bench_ref.shutil, "copyfile", side_effect=broken_copy):
                with self.assertRaises(RuntimeError) as raised:
                    bench_ref._restore_backup(backup, destination)
            message = str(raised.exception)
            self.assertIn("injected restore rename failure", message)
            self.assertIn("injected copy failure", message)
            self.assertEqual(destination.read_bytes(), b"new bytes")
            self.assertEqual(backup.read_bytes(), b"old bytes")
            self.assertEqual(len(copies), 1)
            self.assertNotEqual(copies[0], destination)
            self.assertEqual(copies[0].parent, root)
            self.assertEqual(list(root.glob("*.rollback")), [])

    def test_publication_missing_backup_preserves_and_reports_survivors(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            topk, ref_path, topk_tmp, json_tmp, topk_bytes, ref_bytes = \
                self.publication_files(root)
            real_replace = bench_ref.os.replace
            def flaky(src, dst):
                if Path(src) == topk_tmp:
                    for backup in root.glob(".M.topk.*.backup"):
                        backup.unlink()
                    raise OSError("injected publication failure")
                return real_replace(src, dst)
            with patch.object(bench_ref.os, "replace", side_effect=flaky):
                with self.assertRaises(bench_ref.ReferencePublicationError) as raised:
                    bench_ref._publish_reference_pair(topk_tmp, json_tmp, topk, ref_path)
            message = str(raised.exception)
            surviving = list(root.glob(".M.json.*.backup"))
            self.assertEqual(len(surviving), 1)
            self.assertEqual(surviving[0].read_bytes(), ref_bytes)
            self.assertIn(str(surviving[0]), message)
            self.assertIn("injected publication failure", message)
            self.assertIn("rollback also failed", message)
            self.assertIn("surviving backups:", message)
            self.assertEqual(topk.read_bytes(), topk_bytes)
            self.assertEqual(ref_path.read_bytes(), ref_bytes)
            self.assertEqual(list(root.glob("*.tmp")), [])
            self.assertEqual(list(root.glob("*.rollback")), [])

    def test_publication_interrupted_restore_does_not_trust_destination_existence(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            topk, ref_path, topk_tmp, json_tmp, topk_bytes, ref_bytes = \
                self.publication_files(root)
            real_replace = bench_ref.os.replace
            def flaky(src, dst):
                if Path(src) == topk_tmp:
                    raise OSError("injected publication failure")
                if Path(src).suffix == ".backup" and Path(dst) == topk:
                    real_replace(src, dst)
                    raise KeyboardInterrupt()
                return real_replace(src, dst)
            with patch.object(bench_ref.os, "replace", side_effect=flaky):
                with self.assertRaises(bench_ref.ReferencePublicationError) as raised:
                    bench_ref._publish_reference_pair(topk_tmp, json_tmp, topk, ref_path)
            message = str(raised.exception)
            surviving = list(root.glob(".M.json.*.backup"))
            self.assertEqual(len(surviving), 1)
            self.assertIn(str(surviving[0]), message)
            self.assertIn("KeyboardInterrupt", message)
            self.assertIn("injected publication failure", message)
            self.assertEqual(topk.read_bytes(), topk_bytes)
            self.assertEqual(ref_path.read_bytes(), ref_bytes)

    def test_publication_rollback_failure_names_the_live_new_file(self):
        """A failed rollback can leave a mixed pair; the error must say so."""
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            topk, ref_path, topk_tmp, json_tmp, topk_bytes, ref_bytes = \
                self.publication_files(root)
            new_topk = topk_tmp.read_bytes()
            real_replace = bench_ref.os.replace
            real_copy = bench_ref.shutil.copyfile

            def flaky_replace(src, dst):
                src, dst = Path(src), Path(dst)
                if src == json_tmp:
                    raise OSError("injected second publication failure")
                if src.suffix == ".backup" and dst == topk:
                    raise OSError("injected rollback failure")
                return real_replace(src, dst)

            def flaky_copy(src, dst):
                if Path(src).suffix == ".backup":
                    raise OSError("injected rollback copy failure")
                return real_copy(src, dst)

            with patch.object(bench_ref.os, "replace", side_effect=flaky_replace), \
                    patch.object(bench_ref.shutil, "copyfile", side_effect=flaky_copy):
                with self.assertRaises(bench_ref.ReferencePublicationError) as raised:
                    bench_ref._publish_reference_pair(topk_tmp, json_tmp, topk, ref_path)
            message = str(raised.exception)
            self.assertTrue(raised.exception.published)
            self.assertIn("rollback also failed", message)
            self.assertIn("injected rollback failure", message)
            self.assertIn("injected rollback copy failure", message)
            self.assertIn("not rolled back", message)
            self.assertIn(str(topk), message)
            # The mixed pair is honest: the new .topk is live, old .json intact.
            self.assertEqual(topk.read_bytes(), new_topk)
            self.assertEqual(ref_path.read_bytes(), ref_bytes)
            # The .json backup was consumed by its confirmed restore; the
            # .topk backup survives because its restore failed.
            backups = [p for p in root.iterdir() if p.suffix == ".backup"]
            self.assertEqual(len(backups), 1)
            self.assertIn(".M.topk.", backups[0].name)
            self.assertIn(str(backups[0]), message)
            self.assertTrue(backups[0].exists())
            self.assertEqual([p for p in root.iterdir() if p.suffix == ".tmp"], [])

    def test_main_rollback_failure_does_not_claim_unpublished(self):
        """A live new file after a failed rollback must not read 'could not publish'."""
        holder = {}

        def seed(root):
            holder["old"] = self.old_pair(root)

        real_replace = bench_ref.os.replace
        real_copy = bench_ref.shutil.copyfile

        def flaky_replace(src, dst):
            src, dst = Path(src), Path(dst)
            if src.suffix == ".tmp" and dst.suffix == ".json":
                raise OSError("injected second publication failure")
            if src.suffix == ".backup" and dst.suffix == ".topk":
                raise OSError("injected rollback failure")
            return real_replace(src, dst)

        def flaky_copy(src, dst):
            if Path(src).suffix == ".backup":
                raise OSError("injected rollback copy failure")
            return real_copy(src, dst)

        with patch.object(bench_ref.os, "replace", side_effect=flaky_replace), \
                patch.object(bench_ref.shutil, "copyfile", side_effect=flaky_copy):
            result, out, err, root = self.run_main(SCORE_ENGINE, before_main=seed)
        self.assertIsInstance(result, SystemExit, out + err)
        message = str(result.code) + out + err
        self.assertIn("rollback also failed", message)
        self.assertIn("not rolled back", message)
        self.assertNotIn("could not publish references", message)
        self.assertNotIn("written:", out)
        old_topk, old_json = holder["old"]
        ref_dir = root / "bench" / "ref"
        self.assertNotEqual((ref_dir / "M.topk").read_bytes(), old_topk)
        self.assertEqual((ref_dir / "M.json").read_bytes(), old_json)
        backups = [p for p in ref_dir.iterdir() if p.suffix == ".backup"]
        self.assertTrue(backups)
        for backup in backups:
            self.assertIn(str(backup), message)
            self.assertTrue(backup.exists())

    def test_main_interrupt_after_rename_with_failed_rollback_reports_possible_live(self):
        """A rename lands, the interrupt skips placed.add, and rollback fails.

        The new .topk is live beside the old .json.  Because the interrupt can
        land after the rename, the code cannot prove placement; the diagnostic
        must say so, name the destination, and suppress the misleading
        'could not publish references' prefix.
        """
        holder = {}

        def seed(root):
            holder["old"] = self.old_pair(root)

        real_replace = bench_ref.os.replace
        real_copy = bench_ref.shutil.copyfile
        interrupted = [False]

        def flaky_replace(src, dst):
            src, dst = Path(src), Path(dst)
            if src.suffix == ".tmp" and dst.suffix == ".topk" and not interrupted[0]:
                interrupted[0] = True
                real_replace(src, dst)      # the rename lands ...
                raise KeyboardInterrupt()   # ... before placed.add records it
            if src.suffix == ".backup" and dst.suffix == ".topk":
                raise OSError("injected rollback rename failure")
            return real_replace(src, dst)

        def flaky_copy(src, dst):
            if Path(src).suffix == ".backup":
                raise OSError("injected rollback copy failure")
            return real_copy(src, dst)

        with patch.object(bench_ref.os, "replace", side_effect=flaky_replace), \
                patch.object(bench_ref.shutil, "copyfile", side_effect=flaky_copy):
            result, out, err, root = self.run_main(SCORE_ENGINE, before_main=seed)
        self.assertTrue(interrupted[0])
        self.assertIsInstance(result, SystemExit, out + err)
        message = str(result.code) + out + err
        ref_dir = root / "bench" / "ref"
        old_topk, old_json = holder["old"]
        # Inspect the live filesystem: the new .topk survived beside the old .json.
        self.assertNotEqual((ref_dir / "M.topk").read_bytes(), old_topk)
        self.assertEqual((ref_dir / "M.json").read_bytes(), old_json)
        self.assertIn(str(ref_dir / "M.topk"), message)
        self.assertIn("placement uncertain", message)
        self.assertIn("may hold the new file", message)
        self.assertIn("injected rollback rename failure", message)
        self.assertIn("injected rollback copy failure", message)
        self.assertNotIn("could not publish references", message)
        self.assertNotIn("written:", out)
        backups = [p for p in ref_dir.iterdir() if p.suffix == ".backup"]
        self.assertTrue(backups)
        for backup in backups:
            self.assertIn(str(backup), message)
            self.assertTrue(backup.exists())

    def test_publication_restore_fallback_success_cleans_only_after_confirmation(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            topk, ref_path, topk_tmp, json_tmp, topk_bytes, ref_bytes = \
                self.publication_files(root)
            real_replace = bench_ref.os.replace
            restore_failed = [False]
            def flaky(src, dst):
                if Path(src) == json_tmp:
                    raise OSError("injected second publication failure")
                if (Path(src).suffix == ".backup" and Path(dst) == ref_path
                        and not restore_failed[0]):
                    restore_failed[0] = True
                    raise OSError("injected restore rename failure")
                return real_replace(src, dst)
            with patch.object(bench_ref.os, "replace", side_effect=flaky):
                with self.assertRaises(OSError) as raised:
                    bench_ref._publish_reference_pair(topk_tmp, json_tmp, topk, ref_path)
            self.assertIn("injected second publication failure", str(raised.exception))
            self.assertTrue(restore_failed[0])
            self.assertEqual(topk.read_bytes(), topk_bytes)
            self.assertEqual(ref_path.read_bytes(), ref_bytes)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["M.json", "M.topk"])

    def test_publication_fresh_failures_clean_destinations_and_temporaries(self):
        for fail_at in (1, 2):
            for interrupt in (False, True):
                with self.subTest(fail_at=fail_at, interrupt=interrupt):
                    with tempfile.TemporaryDirectory() as t:
                        root = Path(t)
                        topk, ref_path, topk_tmp, json_tmp, _, _ = \
                            self.publication_files(root, existing=False)
                        with self.rename_failure(fail_at, interrupt=interrupt):
                            if interrupt:
                                with self.assertRaises(KeyboardInterrupt):
                                    bench_ref._publish_reference_pair(
                                        topk_tmp, json_tmp, topk, ref_path)
                            else:
                                with self.assertRaises(OSError):
                                    bench_ref._publish_reference_pair(
                                        topk_tmp, json_tmp, topk, ref_path)
                        self.assertEqual(list(root.iterdir()), [])

    def test_backup_cleanup_unlink_failure_is_reported_with_surviving_paths(self):
        """A backup unlink OSError after successful publication must surface."""
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            topk, ref_path, topk_tmp, json_tmp, topk_bytes, ref_bytes = \
                self.publication_files(root, existing=True)
            real_unlink = Path.unlink
            unlinked = []
            def flaky_unlink(self_path, *args, **kwargs):
                if self_path.suffix == ".backup":
                    raise OSError("injected backup unlink failure")
                return real_unlink(self_path, *args, **kwargs)
            with patch.object(Path, "unlink", flaky_unlink):
                with self.assertRaises(bench_ref.ReferencePublicationError) as raised:
                    bench_ref._publish_reference_pair(
                        topk_tmp, json_tmp, topk, ref_path)
            message = str(raised.exception)
            self.assertIn("backup cleanup failed", message)
            self.assertIn("surviving backups", message)
            self.assertIn(".backup", message)
            # The new pair was published; the old backups survive and are reported.
            self.assertNotEqual(topk.read_bytes(), topk_bytes)
            self.assertNotEqual(ref_path.read_bytes(), ref_bytes)
            survivors = [p for p in root.iterdir() if p.suffix == ".backup"]
            self.assertTrue(survivors, "backup files must survive for manual recovery")
            for survivor in survivors:
                self.assertIn(str(survivor), message)

    def test_backup_cleanup_unlink_failure_after_rollback_is_reported(self):
        """A backup unlink OSError after confirmed rollback must also surface."""
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            topk, ref_path, topk_tmp, json_tmp, topk_bytes, ref_bytes = \
                self.publication_files(root, existing=True)
            real_unlink = Path.unlink
            real_replace = bench_ref.os.replace
            calls = [0]
            def flaky_replace(src, dst):
                calls[0] += 1
                if calls[0] == 2:
                    raise OSError("injected second rename failure")
                return real_replace(src, dst)
            def flaky_unlink(self_path, *args, **kwargs):
                if self_path.suffix == ".backup":
                    raise OSError("injected backup unlink failure")
                return real_unlink(self_path, *args, **kwargs)
            with patch.object(bench_ref.os, "replace", side_effect=flaky_replace), \
                    patch.object(Path, "unlink", flaky_unlink):
                with self.assertRaises(bench_ref.ReferencePublicationError) as raised:
                    bench_ref._publish_reference_pair(
                        topk_tmp, json_tmp, topk, ref_path)
            message = str(raised.exception)
            # Rollback restored the old pair; the cleanup failure is still reported.
            self.assertIn("backup cleanup failed", message)
            self.assertEqual(topk.read_bytes(), topk_bytes)
            self.assertEqual(ref_path.read_bytes(), ref_bytes)


    def test_main_publication_error_reports_surviving_temporaries(self):
        real_unlink = Path.unlink
        survivors = set()

        def flaky_unlink(self_path, *args, **kwargs):
            if self_path.suffix == ".tmp":
                survivors.add(self_path)
                raise OSError("injected temporary unlink failure")
            return real_unlink(self_path, *args, **kwargs)

        with patch.object(bench_ref, "_publish_reference_pair",
                          side_effect=OSError("injected publication failure")), \
                patch.object(Path, "unlink", flaky_unlink):
            result, out, err, root = self.run_main(SCORE_ENGINE)
        message = str(result.code) + out + err
        self.assertIsInstance(result, SystemExit)
        self.assertIn("could not publish references", message)
        self.assertIn("injected publication failure", message)
        self.assertIn("temporary cleanup failed for", message)
        self.assertTrue(survivors)
        for survivor in survivors:
            self.assertIn(str(survivor), message)
            self.assertTrue(survivor.exists())
        self.assertFalse((root / "bench" / "ref" / "M.json").exists())
        self.assertFalse((root / "bench" / "ref" / "M.topk").exists())
        self.assertNotIn("written:", out)

    def test_main_failed_check_reports_temporaries_and_preserves_pair(self):
        engine = SCORE_ENGINE.replace(
            "argv = sys.argv[1:]",
            "if os.environ.get(\"STRATA_GLM_SCORE_TOPK\"):\n"
            "    print(\"deliberate check failure\", file=sys.stderr, flush=True)\n"
            "    sys.exit(9)\n"
            "argv = sys.argv[1:]")
        self.assertNotEqual(engine, SCORE_ENGINE)
        for existing in (False, True):
            with self.subTest(existing=existing):
                holder = {}
                def seed(root):
                    holder["old"] = self.old_pair(root)
                real_unlink = Path.unlink
                survivors = set()

                def flaky_unlink(self_path, *args, **kwargs):
                    if self_path.suffix == ".tmp":
                        survivors.add(self_path)
                        raise OSError("injected temporary unlink failure")
                    return real_unlink(self_path, *args, **kwargs)

                with patch.object(Path, "unlink", flaky_unlink):
                    result, out, err, root = self.run_main(
                        engine, argv=["--check"], before_main=seed if existing else None)
                self.assertIsInstance(result, SystemExit)
                message = str(result.code) + out + err
                self.assertIn("scoring run exited 9", message)
                self.assertIn("temporary cleanup failed for", message)
                self.assertIn("cleanup failures:", message)
                self.assertTrue(survivors)
                for survivor in survivors:
                    self.assertIn(str(survivor), message)
                    self.assertTrue(survivor.exists())
                if existing:
                    topk_bytes, ref_bytes = holder["old"]
                    self.assertEqual((root / "bench" / "ref" / "M.topk").read_bytes(), topk_bytes)
                    self.assertEqual((root / "bench" / "ref" / "M.json").read_bytes(), ref_bytes)
                else:
                    self.assertFalse((root / "bench" / "ref" / "M.json").exists())
                    self.assertFalse((root / "bench" / "ref" / "M.topk").exists())
                self.assertNotIn("written:", out)

    def test_backup_copy_cleanup_failure_is_checked_and_reported(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            topk, ref_path, topk_tmp, json_tmp, topk_bytes, ref_bytes = \
                self.publication_files(root, existing=True)

            def broken_copy(src, dst):
                Path(dst).write_bytes(b"partial backup")
                raise OSError("injected backup copy failure")

            real_unlink = Path.unlink
            failed = [False]
            def flaky_unlink(self_path, *args, **kwargs):
                if self_path.suffix == ".backup" and not failed[0]:
                    failed[0] = True
                    raise OSError("injected backup unlink failure")
                return real_unlink(self_path, *args, **kwargs)

            with patch.object(bench_ref.shutil, "copyfile", side_effect=broken_copy), \
                    patch.object(Path, "unlink", flaky_unlink):
                with self.assertRaises(bench_ref.ReferencePublicationError) as raised:
                    bench_ref._publish_reference_pair(topk_tmp, json_tmp, topk, ref_path)
            message = str(raised.exception)
            self.assertIn("injected backup copy failure", message)
            self.assertIn("backup cleanup failed", message)
            survivors = [p for p in root.iterdir() if p.suffix == ".backup"]
            self.assertEqual(len(survivors), 1)
            self.assertIn(str(survivors[0]), message)
            self.assertTrue(survivors[0].exists())
            self.assertEqual(topk.read_bytes(), topk_bytes)
            self.assertEqual(ref_path.read_bytes(), ref_bytes)
            self.assertEqual([p for p in root.iterdir() if p.suffix == ".tmp"], [])
            self.assertFalse(raised.exception.published)

    def test_restore_rollback_cleanup_failure_reports_survivor(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            backup = root / "old.backup"
            destination = root / "M.topk"
            backup.write_bytes(b"old bytes")
            destination.write_bytes(b"new bytes")

            def fail_replace(src, dst):
                raise OSError("injected restore rename failure")

            def broken_copy(src, dst):
                Path(dst).write_bytes(b"partial rollback")
                raise OSError("injected rollback copy failure")

            real_unlink = Path.unlink
            def flaky_unlink(self_path, *args, **kwargs):
                if self_path.suffix == ".rollback":
                    raise OSError("injected rollback unlink failure")
                return real_unlink(self_path, *args, **kwargs)

            with patch.object(bench_ref.os, "replace", side_effect=fail_replace), \
                    patch.object(bench_ref.shutil, "copyfile", side_effect=broken_copy), \
                    patch.object(Path, "unlink", flaky_unlink):
                with self.assertRaises(RuntimeError) as raised:
                    bench_ref._restore_backup(backup, destination)
            message = str(raised.exception)
            self.assertIn("injected restore rename failure", message)
            self.assertIn("injected rollback copy failure", message)
            self.assertIn("rollback cleanup failed", message)
            survivors = [p for p in root.iterdir() if p.suffix == ".rollback"]
            self.assertEqual(len(survivors), 1)
            self.assertIn(str(survivors[0]), message)
            self.assertEqual(survivors[0].read_bytes(), b"partial rollback")
            self.assertEqual(destination.read_bytes(), b"new bytes")
            self.assertEqual(backup.read_bytes(), b"old bytes")

    def test_main_published_cleanup_failure_has_accurate_cli_diagnostic(self):
        holder = {}
        def seed(root):
            holder["old"] = self.old_pair(root)

        real_unlink = Path.unlink
        def flaky_unlink(self_path, *args, **kwargs):
            if self_path.suffix == ".backup":
                raise OSError("injected backup unlink failure")
            return real_unlink(self_path, *args, **kwargs)

        with patch.object(Path, "unlink", flaky_unlink):
            result, out, err, root = self.run_main(SCORE_ENGINE, before_main=seed)
        message = str(result.code) + out + err
        self.assertIsInstance(result, SystemExit)
        self.assertIn("references published but cleanup failed", message)
        self.assertNotIn("could not publish references", message)
        survivors = [p for p in (root / "bench" / "ref").iterdir()
                     if p.suffix == ".backup"]
        self.assertTrue(survivors)
        for survivor in survivors:
            self.assertIn(str(survivor), message)
        topk_bytes, ref_bytes = holder["old"]
        self.assertNotEqual((root / "bench" / "ref" / "M.topk").read_bytes(), topk_bytes)
        self.assertNotEqual((root / "bench" / "ref" / "M.json").read_bytes(), ref_bytes)
        self.assertNotIn("written:", out)


class FreshReviewFindingTests(unittest.TestCase):
    """Regressions for byte bounds, ASCII grammar, SCORE classification, cleanup."""

    run_main = MainScoreTests.run_main
    assert_score_failure_preserves = MainScoreTests.assert_score_failure_preserves
    assert_check_failure_preserves = MainScoreTests.assert_check_failure_preserves

    @staticmethod
    def engine_emitting(stdout_bytes):
        """Engine that writes raw bytes to stdout, then a valid dump + SCORE."""
        return (
            "import os, struct, sys\n"
            "argv = sys.argv[1:]\n"
            "n = len(argv[argv.index('--tokens') + 1].split(',')) - 1\n"
            "dump = os.environ.get('STRATA_GLM_SCORE_DUMP')\n"
            "if dump:\n"
            "    with open(dump, 'wb') as f:\n"
            "        f.write(struct.pack('<%df' % (n * 64), *([0.5] * (n * 64))))\n"
            f"sys.stdout.buffer.write({stdout_bytes!r})\n"
            "sys.stdout.buffer.flush()\n"
            "extra = ' | vs ref: KL 0.0 (max 0.1), same top token 100.0%' \\\n"
            "    if os.environ.get('STRATA_GLM_SCORE_TOPK') else ''\n"
            "print(f'SCORE {n} tokens: nll 1.5 top1 50.0%{extra}', flush=True)\n"
        )

    def test_bounded_lines_enforces_bytes_not_characters(self):
        """Cap 10: 10 characters occupying 19 bytes is over-long; 10 bytes is exact."""
        cap = 10
        wide = "\u00e9" * 9 + "a"
        self.assertEqual(len(wide), 10)
        self.assertEqual(len(wide.encode("utf-8")), 19)
        for stream in (io.StringIO(wide + "\n"),
                       io.BytesIO((wide + "\n").encode("utf-8"))):
            with self.subTest(stream=type(stream).__name__):
                blocks = list(bench_ref._bounded_lines(stream, cap))
                self.assertEqual(blocks[-1][1], "too long")

        for text in ("a" * 9 + "\n", "\u00e9" * 4 + "a\n"):
            self.assertEqual(len(text.encode("utf-8")), cap)
            for stream in (io.StringIO(text), io.BytesIO(text.encode("utf-8"))):
                with self.subTest(text=text, stream=type(stream).__name__):
                    self.assertEqual(list(bench_ref._bounded_lines(stream, cap)),
                                     [(text, None)])

        for text in ("a" * 10 + "\n", "\u00e9" * 5 + "\n"):
            self.assertEqual(len(text.encode("utf-8")), cap + 1)
            for stream in (io.StringIO(text), io.BytesIO(text.encode("utf-8"))):
                with self.subTest(text=text, stream=type(stream).__name__):
                    blocks = list(bench_ref._bounded_lines(stream, cap))
                    self.assertEqual(blocks[-1][1], "too long")

    def test_multibyte_line_within_character_cap_but_over_byte_cap_rejected(self):
        """Under the character cap but over the byte cap must fail as over-long."""
        chars = bench_ref.SCORE_MAX_LINE // 2 + 1
        multibyte = ("\u00e9" * chars).encode("utf-8") + b"\n"
        self.assertLessEqual(chars + 1, bench_ref.SCORE_MAX_LINE)
        self.assertGreater(len(multibyte), bench_ref.SCORE_MAX_LINE)
        engine = self.engine_emitting(multibyte)
        self.assert_score_failure_preserves(engine, "over-long scoring output line")
        self.assert_check_failure_preserves(engine, "over-long scoring output line")

    def stderr_engine(self, line, tail):
        """Engine writing one raw stderr line, then tail."""
        return (
            "import os, struct, sys\n"
            "argv = sys.argv[1:]\n"
            "n = len(argv[argv.index('--tokens') + 1].split(',')) - 1\n"
            "dump = os.environ.get('STRATA_GLM_SCORE_DUMP')\n"
            "if dump:\n"
            "    with open(dump, 'wb') as f:\n"
            "        f.write(struct.pack('<%df' % (n * 64), *([0.5] * (n * 64))))\n"
            f"sys.stderr.buffer.write({line!r})\n"
            "sys.stderr.buffer.flush()\n" + tail
        )

    def overlong_stderr_engine(self, tail):
        """Engine writing one over-long multi-byte stderr line, then tail."""
        multibyte = ("\u00e9" * (bench_ref.SCORE_MAX_LINE + 1)).encode("utf-8") + b"\n"
        self.assertGreater(len(multibyte), 2 * bench_ref.SCORE_MAX_LINE)
        return self.stderr_engine(multibyte, tail)

    def test_stderr_byte_cap_distinguishes_characters(self):
        """Under the character cap but over the byte cap must truncate stderr."""
        chars = bench_ref.SCORE_MAX_LINE // 2 + 1
        line = ("\u00e9" * chars).encode("utf-8") + b"\n"
        self.assertLessEqual(chars + 1, bench_ref.SCORE_MAX_LINE)
        self.assertGreater(len(line), bench_ref.SCORE_MAX_LINE)

        engine = self.stderr_engine(
            line, "print(f'SCORE {n} tokens: nll 1.5 top1 50.0%', flush=True)\n")
        result, out, err, root = self.run_main(engine)
        self.assertEqual(result, 0, out + err)
        self.assertIn("written:", out)

        engine = self.stderr_engine(line, "sys.exit(3)\n")
        result, out, err, root = self.run_main(engine)
        self.assertIsInstance(result, SystemExit, out + err)
        message = str(result.code) + out + err
        self.assertIn("scoring run exited 3", message)
        self.assertIn("<over-long stderr line truncated>", message)
        self.assertFalse((root / "bench" / "ref" / "M.topk").exists())

    def test_stderr_within_byte_cap_has_no_truncation_marker(self):
        """A multibyte line inside the byte cap is retained without a marker."""
        line = ("\u00e9" * 1024).encode("utf-8") + b"\n"
        self.assertLess(len(line), bench_ref.SCORE_MAX_LINE)
        engine = self.stderr_engine(line, "sys.exit(3)\n")
        result, out, err, root = self.run_main(engine)
        self.assertIsInstance(result, SystemExit, out + err)
        message = str(result.code) + out + err
        self.assertIn("scoring run exited 3", message)
        self.assertIn("\u00e9" * 100, message)
        self.assertNotIn("<over-long stderr line truncated>", message)

    def test_multibyte_overlong_stderr_rejected(self):
        """Multi-byte over-long stderr lines are byte-bounded, deterministically."""
        # stderr is diagnostic only: a valid SCORE still publishes.
        engine = self.overlong_stderr_engine(
            "print(f'SCORE {n} tokens: nll 1.5 top1 50.0%', flush=True)\n")
        result, out, err, root = self.run_main(engine)
        self.assertEqual(result, 0, out + err)
        self.assertIn("written:", out)
        self.assertNotIn("Traceback", out + err)
        ref_dir = root / "bench" / "ref"
        self.assertTrue((ref_dir / "M.topk").exists())
        self.assertTrue((ref_dir / "M.json").exists())

        # A failing run surfaces the bounded tail's truncation marker.
        engine = self.overlong_stderr_engine("sys.exit(3)\n")
        result, out, err, root = self.run_main(engine)
        self.assertIsInstance(result, SystemExit, out + err)
        message = str(result.code) + out + err
        self.assertIn("scoring run exited 3", message)
        self.assertIn("<over-long stderr line truncated>", message)
        self.assertNotIn("Traceback", message)
        self.assertFalse((root / "bench" / "ref" / "M.topk").exists())
        self.assertFalse((root / "bench" / "ref" / "M.json").exists())

    def test_non_ascii_score_digits_rejected_parser(self):
        """Full-width and Arabic-Indic digits must not parse as SCORE numbers."""
        non_ascii_lines = (
            "SCORE \uff16 tokens: nll 1.5 top1 50.0%",       # full-width 6
            "SCORE 6 tokens: nll 1.5 top1 50.0% | 1.0 ms/token "
            "(token path 2.0) | cpu lane \uff13 experts, vram hit 95.0%",
            "SCORE 6 tokens: nll \u0661.5 top1 50.0%",        # Arabic-Indic 1
            "SCORE 6 tokens: nll 1.5 top1 \uff15\uff10.0%",  # full-width 50
        )
        for line in non_ascii_lines:
            with self.subTest(line=line):
                with self.assertRaises(bench_ref.ScoreError):
                    bench_ref._parse_score(line)

    def test_non_ascii_score_digits_rejected_main_normal_and_check(self):
        """Non-ASCII digits in SCORE fail closed with no publication."""
        for line in (
            "SCORE {n} tokens: nll 1.5 top1 \uff15\uff10.0%",
            "SCORE \uff16 tokens: nll 1.5 top1 50.0%",
        ):
            with self.subTest(line=line):
                engine = ScoreGrammarRegressionTests.engine_with_line(line)
                self.assert_score_failure_preserves(engine, "invalid SCORE line")
                self.assert_check_failure_preserves(engine, "invalid SCORE line")

    def test_leading_space_score_shaped_line_fails_closed(self):
        """A leading-space SCORE-shaped line is a candidate, not a diagnostic."""
        # First line has a leading space before SCORE; second is a valid SCORE.
        # The first must be classified as a SCORE candidate (via parsed fields),
        # making the second a duplicate -- both fail closed, no publication.
        engine = self.engine_emitting(b" SCORE 5 tokens: nll 9.9 top1 10.0%\n")
        self.assert_score_failure_preserves(engine, "additional complete SCORE candidate")
        self.assert_check_failure_preserves(engine, "additional complete SCORE candidate")

    def test_leading_space_score_alone_fails_closed(self):
        """A lone leading-space SCORE-shaped line must not publish."""
        engine = (
            "import os, struct, sys\n"
            "argv = sys.argv[1:]\n"
            "n = len(argv[argv.index('--tokens') + 1].split(',')) - 1\n"
            "dump = os.environ.get('STRATA_GLM_SCORE_DUMP')\n"
            "if dump:\n"
            "    with open(dump, 'wb') as f:\n"
            "        f.write(struct.pack('<%df' % (n * 64), *([0.5] * (n * 64))))\n"
            "print(f' SCORE {n} tokens: nll 1.5 top1 50.0%', flush=True)\n"
        )
        self.assert_score_failure_preserves(engine, "invalid SCORE line")

    def test_score_collector_classifies_leading_space_as_candidate(self):
        """_ScoreOutput.add() uses parsed fields, not raw startswith."""
        output = bench_ref._ScoreOutput()
        output.add(" diagnostic line\n", None)
        output.add(" SCORE 5 tokens: nll 9.9 top1 10.0%\n", None)
        self.assertTrue(output.candidate_seen)
        self.assertIsNone(output.protocol_error)
        # Stream ordering is preserved: diagnostic comes before the candidate.
        text = output.text()
        self.assertLess(text.index("diagnostic"), text.index("SCORE"))
        # A second SCORE-shaped line (even with leading space) is a duplicate.
        output2 = bench_ref._ScoreOutput()
        output2.add(" SCORE 5 tokens: nll 9.9 top1 10.0%\n", None)
        output2.add("SCORE 6 tokens: nll 1.5 top1 50.0%\n", None)
        self.assertIsNotNone(output2.protocol_error)
        self.assertIn("additional complete SCORE candidate", output2.protocol_error)

    def test_score_collector_preserves_stream_ordering(self):
        """text() must not reorder the candidate ahead of earlier diagnostics."""
        output = bench_ref._ScoreOutput()
        output.add("first diagnostic\n", None)
        output.add("SCORE 1 tokens: nll 1.5 top1 50.0%\n", None)
        output.add("INFO after score\n", None)
        text = output.text()
        self.assertLess(text.index("first diagnostic"), text.index("SCORE"))
        self.assertLess(text.index("SCORE"), text.index("INFO after score"))


if __name__ == "__main__":
    unittest.main()
