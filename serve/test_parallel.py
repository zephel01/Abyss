"""--parallel (READY ... par=N): StrataEngine against a fake engine that runs requests side by side and answers with
"@<rid> ..." lines - each request gets its own tokens while another runs, STOP <rid> ends that one alone, control
lines (BIAS) still get their answer; and EngineGate lets N requests in together in arrival order while an exclusive
holder (a reload) waits for them and keeps new ones out."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as S  # noqa: E402
from serve.server import EngineGate, StrataEngine  # noqa: E402

# the fake engine: READY 4096 stop par=4; GEN <n> rid=<r> ... -> "@r T <1000*r + i>" every 20 ms, interleaved across
# requests, then "@r DONE"; STOP <r> ends r ("cancel"); BIAS -> BIASOK; QUIT ends it.  Lines it gets go to FAKE_LOG.
FAKE = r"""import os, sys, threading, time
log = open(os.environ["FAKE_LOG"], "a")
if os.environ.get("FAKE_NO_READY"):
    time.sleep(30)
    sys.exit(0)
print("READY 4096 stop par=4", flush=True)
reqs, stop, lock = {}, set(), threading.Lock()
def reader():
    for line in sys.stdin:
        log.write(line); log.flush()
        f = line.split()
        with lock:
            if f[0] == "GEN":
                rid = int(next(x for x in f if x.startswith("rid="))[4:])
                reqs[rid] = [int(f[1]), 0]
            elif f[0] == "STOP" and len(f) > 1:
                stop.add(int(f[1]))
            elif f[0] == "BIAS":
                print(f"BIASOK {f[1]} 1", flush=True)
            elif f[0] == "QUIT":
                os._exit(0)
    os._exit(0)
threading.Thread(target=reader, daemon=True).start()
while True:
    time.sleep(0.02)
    with lock:
        for rid, st in list(reqs.items()):
            if rid in stop:
                print(f"@{rid} DONE {st[1]} 1 1.0 1.0 cancel", flush=True)
                del reqs[rid]
                continue
            print(f"@{rid} T {1000 * rid + st[1]}", flush=True)
            st[1] += 1
            if st[1] >= st[0]:
                print(f"@{rid} DONE {st[1]} 1 1.0 1.0 stop", flush=True)
                del reqs[rid]
"""


def script(dir: Path, name: str, text: str) -> str:
    p = dir / name
    p.write_text(text, encoding="utf-8")
    return str(p)


class FakeChildren:
    """Run fake scripts through the current Python and reap every child they start."""
    def __init__(self, script: str):
        self.script = script
        self.commands = []
        self.processes = []
        self._real_popen = subprocess.Popen
        self._patch = mock.patch.object(S.subprocess, "Popen", new=self._popen)
        self._started = False

    def start(self):
        self._patch.start()
        self._started = True

    def _popen(self, argv, *args, **kwargs):
        argv = list(argv)
        fake = bool(argv) and os.fspath(argv[0]) == self.script
        if fake:
            argv = [sys.executable, self.script, *argv[1:]]
            self.commands.append(argv)
        child = self._real_popen(argv, *args, **kwargs)
        if fake:
            self.processes.append(child)
        return child

    def reap(self):
        try:
            for child in self.processes:
                if child.poll() is None:
                    try:
                        child.kill()
                    except OSError:
                        pass
            for child in self.processes:
                child.wait(timeout=10)
                for stream in (child.stdin, child.stdout, child.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except (OSError, ValueError):
                            pass
        finally:
            if self._started:
                self._patch.stop()
                self._started = False

    def assert_exited(self, child=None):
        """Check production reaped its child before teardown cleanup can hide a leak."""
        targets = [child] if child is not None else self.processes
        for process in targets:
            if process.poll() is None:
                raise AssertionError("a fake engine child is still running")


class ParallelEngineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="fake parallel ")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.exe = script(self.tmp, "fake strata parallel.py", FAKE)
        self.children = FakeChildren(self.exe)
        self.addCleanup(self.children.reap)
        self.children.start()
        self.log = self.tmp / "lines.txt"
        self.log.write_text("", encoding="utf-8")
        self.patches = [mock.patch.object(S, "wait_gpu_release", lambda pid, timeout=60.0: None),
                        mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.tmp / "cache")})]
        for x in self.patches:
            x.start()
            self.addCleanup(x.stop)
        self.e = StrataEngine(self.exe, ["--glm-pack", str(self.tmp / "pack.txt")],
                              env={**os.environ, "FAKE_LOG": str(self.log)})

    def test_two_requests_side_by_side(self):
        self.assertIn(" ", self.exe)
        self.assertEqual(self.children.commands[0][:3], [sys.executable, self.exe, "--serve"])
        self.assertEqual(self.e.parallel, 4)
        out, lasts = {}, {}

        def run(k, n):
            out[k] = [t for t in self.e.generate([1, 2], n, {}, threading.Event()) if t is not None]
            lasts[k] = self.e.last

        th = [threading.Thread(target=run, args=(k, n)) for k, n in (("a", 6), ("b", 4))]
        t0 = time.monotonic()
        for t in th:
            t.start()
        for t in th:
            t.join(10)
        # each its own tokens (rid r's are 1000*r + i), and together: about the time of the longer one alone
        ra, rb = out["a"][0] // 1000, out["b"][0] // 1000
        self.assertEqual(out["a"], [1000 * ra + i for i in range(6)])
        self.assertEqual(out["b"], [1000 * rb + i for i in range(4)])
        self.assertNotEqual(ra, rb)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual((lasts["a"]["generated"], lasts["b"]["generated"]), (6, 4))   # each its own DONE

    def test_cancel_one_leaves_the_other(self):
        cancel = threading.Event()
        got = {}

        def long():
            got["long"] = [t for t in self.e.generate([1], 30, {}, threading.Event()) if t is not None]

        th = threading.Thread(target=long)
        th.start()
        short = []
        for t in self.e.generate([1], 100, {}, cancel):
            if t is not None:
                short.append(t)
            if len(short) == 3:
                cancel.set()
        th.join(10)
        self.assertEqual(len(got["long"]), 30, "the other request was cut too")
        self.assertIn(f"STOP {short[0] // 1000}", self.log.read_text().splitlines())
        self.assertNotIn("STOP", self.log.read_text().splitlines())   # (no bare STOP: that stops all)

    def test_control_line_while_a_request_runs(self):
        got = []
        th = threading.Thread(target=lambda: got.extend(self.e.generate([1], 20, {}, threading.Event())))
        th.start()
        time.sleep(0.1)
        self.assertTrue(self.e.command("BIAS x 1:ban", "BIASOK", timeout=5).startswith("BIASOK"))
        th.join(10)
        self.assertEqual(len([t for t in got if t is not None]), 20)

    def test_quit_reaps_the_child_and_releases_the_tempdir(self):
        child = self.e.proc
        self.e.close()
        self.assertEqual(child.wait(timeout=5), 0)
        self.children.assert_exited(child)
        self._tmp.cleanup()
        self.assertFalse(self.tmp.exists())

    def test_start_failure_reaps_the_child(self):
        with mock.patch.dict(os.environ, {"STRATA_ENGINE_START_S": "1"}):
            t0 = time.monotonic()
            with self.assertRaises(RuntimeError) as cm:
                StrataEngine(self.exe, ["--glm-pack", str(self.tmp / "pack.txt")],
                             env={**os.environ, "FAKE_LOG": str(self.log), "FAKE_NO_READY": "1"})
        self.assertIn("STRATA_ENGINE_START_S", str(cm.exception))
        self.assertLess(time.monotonic() - t0, 10)
        child = self.children.processes[-1]
        self.assertIsNotNone(child.poll(), "the failed parallel startup left its child running")
        self.children.assert_exited(child)


class ConfigTests(unittest.TestCase):
    def test_parallel_key_to_engine_args(self):
        base = {"args": ["--glm-pack", "p"]}
        self.assertEqual(S.engine_args(base), ["--glm-pack", "p"])
        self.assertEqual(S.engine_args({**base, "parallel": 1}), ["--glm-pack", "p"])
        self.assertEqual(S.engine_args({**base, "parallel": 4}), ["--glm-pack", "p", "--parallel", "4"])
        self.assertEqual(S.engine_args({**base, "parallel": "auto"}), ["--glm-pack", "p", "--parallel", "auto"])
        given = {"args": ["--glm-pack", "p", "--parallel", "2"], "parallel": 4}   # (the args' own wins)
        self.assertEqual(S.engine_args(given), ["--glm-pack", "p", "--parallel", "2"])


class GateTests(unittest.TestCase):
    def test_shared_up_to_slots_in_order(self):
        g = EngineGate(lambda: 2)
        inside, peak, order, lock = [0], [0], [], threading.Lock()

        def req(k):
            with g.shared():
                with lock:
                    inside[0] += 1
                    peak[0] = max(peak[0], inside[0])
                    order.append(k)
                time.sleep(0.05)
                with lock:
                    inside[0] -= 1

        th = []
        for k in range(6):
            th.append(threading.Thread(target=req, args=(k,)))
            th[-1].start()
            time.sleep(0.005)
        for t in th:
            t.join(5)
        self.assertEqual(peak[0], 2)
        self.assertEqual(order, list(range(6)))

    def test_one_slot_is_a_lock(self):
        g = EngineGate()
        with g.shared():
            self.assertFalse(g.acquire(timeout=0.05))
        self.assertTrue(g.acquire(timeout=0.05))
        g.release()

    def test_exclusive_waits_and_holds_new_requests(self):
        g = EngineGate(lambda: 4)
        events = []
        started = threading.Event()

        def req(k, hold):
            with g.shared():
                events.append(("in", k))
                started.set()
                time.sleep(hold)
            events.append(("out", k))

        a = threading.Thread(target=req, args=(0, 0.2))
        a.start()
        started.wait(2)

        def reload():
            with g:
                events.append(("reload", None))

        r = threading.Thread(target=reload)
        r.start()
        time.sleep(0.05)
        b = threading.Thread(target=req, args=(1, 0.0))   # comes after the reload asked: waits for it
        b.start()
        for t in (a, r, b):
            t.join(5)
        self.assertEqual(events, [("in", 0), ("out", 0), ("reload", None), ("in", 1), ("out", 1)])


if __name__ == "__main__":
    unittest.main()
