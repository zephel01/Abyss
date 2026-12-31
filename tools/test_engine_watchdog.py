"""tools/engine_watchdog.py and the check tools' use of it: a silent engine is ended, a live one is not."""
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_watchdog as W  # noqa: E402
import mtp_greedy_check as M  # noqa: E402
import spec_exact_check as S  # noqa: E402

# READY, then an answer to the first GEN and silence at the second
FAKE = """import sys, time
print("READY 1", flush=True)
n = 0
for line in sys.stdin:
    if line.startswith("QUIT"): break
    n += 1
    if n > int(sys.argv[-1]): time.sleep(60)
    print("T 11", flush=True); print("DONE 1 1 1 1 stop", flush=True)
"""


class WatchdogTests(unittest.TestCase):
    def start(self, code):
        p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        return p

    def test_a_silent_child_is_ended(self):
        t0 = time.monotonic()
        p = self.start("import time; print('a', flush=True); time.sleep(60)")
        with W.Watchdog(p, 1.0) as w:
            self.assertEqual([x.strip() for x in w.lines()], ["a"])
        self.assertTrue(w.expired)
        self.assertIsNotNone(p.poll())
        self.assertLess(time.monotonic() - t0, 30)

    def test_lines_keep_it_alive(self):
        p = self.start("import time\nfor i in range(8): print(i, flush=True); time.sleep(0.5)")
        with W.Watchdog(p, 3.0) as w:
            self.assertEqual(len(list(w.lines())), 8)
        self.assertFalse(w.expired)
        self.assertEqual(p.returncode, 0)

    def test_an_error_inside_reaps_the_child(self):
        p = self.start("import time; time.sleep(60)")
        with self.assertRaises(RuntimeError), W.Watchdog(p, 60.0):
            raise RuntimeError("x")
        self.assertIsNotNone(p.poll())

    def test_seconds(self):
        self.assertEqual(W.seconds_arg("2.5"), 2.5)
        for bad in ("0", "-1", "nan", "inf", "x"):
            with self.assertRaises(ValueError):
                W.seconds_arg(bad)

    def test_the_check_tools_report_a_hang(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "fake.py"
            exe.write_text(FAKE)
            real = subprocess.Popen

            def popen(cmd, **kw):   # (the fake engine through this Python: no exec bit needed)
                return real([sys.executable, str(exe), *cmd[1:]], **kw)
            for mod, run in ((S, lambda n: S.run_engine("x", [n], None, None, {"q": [1]}, 1, 8, str(Path(d) / "log"), 2.0)["q"]),
                             (M, lambda n: M.engine_run("x", [n], None, None, [[1]], 8, "wd-test", True, 2.0)[0])):
                with self.subTest(mod.__name__), unittest.mock.patch.object(mod.subprocess, "Popen", popen):
                    ok, hung = run("2"), run("1")
                self.assertIsNone(ok["ref"].get("parse_error"))
                self.assertIn("no line for 2 s", hung["ref"]["parse_error"])
                self.assertIsNotNone(mod.completion_error(hung["ref"]))


if __name__ == "__main__":
    unittest.main()
