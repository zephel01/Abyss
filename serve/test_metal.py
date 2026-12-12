"""serve/test_metal.py - the server in front of abyss-metal (macOS, metal/src/main.mm --serve), against the fake
engine's Metal dialect (test_engine_process.FAKE_ENGINE, FAKE_MODE=metal...) - no Mac, no GPU:

  * the dashboard's Context size offers no more than the engine's limit (INFO ctx_max=N, else 8192);
  * the thinking budget: abyss-metal ignores think_budget, so the server closes the reasoning and asks again;
  * a start that fails says why (the engine's ERR line), in the error and without a traceback from main();
  * Copy report carries abyss-metal's start lines and the archive's COMMIT;
  * the words for an engine that ended are macOS's on a Mac; no GPU-release wait; /props reads --model.

Every one is gated on the Metal engine: the same checks against the CUDA dialect show nothing changed there.

    python -m unittest serve.test_metal -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as S  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (IM_END, ByteTokenizer, MockEngine, Service, StrataEngine, engine_can,  # noqa: E402
                          engine_death_note, engine_model_path, is_metal, serve)
from serve.test_engine_process import FAKE_ENGINE, script  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "serve/chat_template.jinja"


class ThinkTok(ByteTokenizer):
    """The byte tokenizer with the reasoning tags as special tokens (as test_agent_compat's)."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


@unittest.skipIf(os.name == "nt", "the fake engine is a #! script")
class MetalCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fake-metal-"))
        self.exe = script(self.tmp, "abyss-metal", FAKE_ENGINE)
        self.lines_path = self.tmp / "lines.txt"
        self.lines_path.write_text("")
        self.engine_log = self.tmp / "abyss-metal.log"
        self.waits = []                                 # wait_gpu_release's calls (none for the Metal engine)
        self.patches = [mock.patch.object(S, "wait_gpu_release", lambda pid, timeout=60.0: self.waits.append(pid)),
                        mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.tmp / "cache"),
                                                     "STRATA_ENGINE_QUIT_S": "10"})]
        for p in self.patches:
            p.start()
        self.engines = []

    def tearDown(self):
        for p in self.patches:
            p.stop()
        for e in self.engines:
            try:
                e.proc.kill()
                e.proc.wait(timeout=5)
            except (OSError, AttributeError):
                pass

    def engine(self, mode="metal", args=None, backend="metal", **env):
        e = StrataEngine(self.exe, ["--model", str(self.tmp / "m.gguf")] if args is None else args,
                         log=str(self.engine_log), backend=backend,
                         env={**os.environ, "FAKE_MODE": mode, "FAKE_LOG": str(self.lines_path),
                              **{k: str(v) for k, v in env.items()}})
        self.engines.append(e)
        return e

    def service(self, e, tok=None, backend="metal") -> Service:
        svc = Service(e, tok or ByteTokenizer(), ChatTemplate(TEMPLATE))
        svc.label = dict(svc.label, backend=backend)
        return svc

    def starts(self) -> list[str]:
        return [x for x in self.lines_path.read_text().split() if x.startswith("start:")]


class ContextLimit(MetalCase):
    def test_the_metal_engine_offers_8192_at_most(self):
        e = self.engine()
        self.assertEqual((e.max_context, e.info["engine"]), (8192, "abyss-metal"))
        lim = self.service(e).context_limits()
        self.assertEqual((lim["min"], lim["max"], lim["engine_max"], lim["context"]), (4096, 8192, 8192, 8192))

    def test_the_engines_name_is_enough(self):
        # (a run config written by hand, without "backend": "metal")
        lim = self.service(self.engine(backend=None), backend="cuda").context_limits()
        self.assertEqual(lim["max"], 8192)

    def test_a_limit_the_engine_announces_wins(self):
        e = self.engine(FAKE_CTX_MAX=65536)
        self.assertEqual(e.info["ctx_max"], 65536)
        lim = self.service(e).context_limits()
        self.assertEqual((lim["max"], lim["engine_max"]), (65536, 65536))

    def test_the_trained_context_still_caps_it(self):
        svc = self.service(self.engine(FAKE_CTX_MAX=65536))
        svc.trained_context = 32768
        self.assertEqual(svc.context_limits()["max"], 32768)

    def test_a_larger_context_is_refused_before_any_reload(self):
        e = self.engine()
        svc = self.service(e)
        with self.assertRaises(ValueError) as cm:
            svc.set_context(16384)
        self.assertIn("between 4096 and 8192", str(cm.exception))
        self.assertEqual(self.starts(), ["start:8192"])           # the engine was not touched
        self.assertFalse(svc.reloading())

    def test_a_smaller_context_reloads_without_the_gpu_wait(self):
        e = self.engine()
        svc = self.service(e)
        with contextlib.redirect_stdout(io.StringIO()):
            svc.set_context(4096)
            for _ in range(100):
                if not svc.reloading():
                    break
                time.sleep(0.1)
        self.assertEqual(svc.reload["state"], "done", svc.reload)
        self.assertEqual((e.max_context, self.starts()), (4096, ["start:8192", "start:4096"]))
        self.assertEqual(self.waits, [])
        self.assertEqual(e.backend, "metal")                      # (kept across the restart)

    def test_a_context_already_past_the_limit_stays_offered(self):
        # (ABYSS_CTX_UNCHECKED=1: the engine runs with more than its checked limit - the page shows what runs)
        e = MockEngine(ByteTokenizer(), "x", max_context=16384)
        e.info = {"engine": "abyss-metal"}
        lim = self.service(e).context_limits()
        self.assertEqual((lim["max"], lim["engine_max"]), (16384, 8192))

    def test_other_engines_keep_their_range(self):
        e = self.engine("", args=["--glm-pack", str(self.tmp / "m" / "pack.txt")], backend="cuda")
        lim = self.service(e, backend="cuda").context_limits()
        self.assertEqual((lim["min"], lim["max"], lim["engine_max"]), (4096, S.CONTEXT_FALLBACK_MAX, None))
        mock_lim = Service(MockEngine(ByteTokenizer(), "x"), ByteTokenizer(), ChatTemplate(TEMPLATE)).context_limits()
        self.assertEqual((mock_lim["max"], mock_lim["engine_max"]), (S.CONTEXT_FALLBACK_MAX, None))


class Capabilities(unittest.TestCase):
    def test_who_closes_the_thinking(self):
        self.assertTrue(engine_can("think_budget"))                                   # CUDA / HIP / the mock
        self.assertTrue(engine_can("think_budget", "hip", {"engine": "0.1.8"}))
        self.assertFalse(engine_can("think_budget", "metal", {}))
        self.assertFalse(engine_can("think_budget", None, {"engine": "abyss-metal"}))
        self.assertFalse(engine_can("think_budget", None, {"engine": "abyss-metal-0.2"}))
        # an engine that announces what it does is taken at its word, whatever it is
        self.assertTrue(engine_can("think_budget", "metal", {"engine": "abyss-metal", "caps": "think_budget,wrap"}))
        self.assertFalse(engine_can("think_budget", "cuda", {"engine": "x", "caps": "wrap"}))
        self.assertTrue(is_metal("metal") and is_metal(None, {"engine": "abyss-metal"}))
        self.assertFalse(is_metal("cuda", {"engine": "fake"}) or is_metal() or is_metal(None, {"engine": 3}))


class ThinkingBudget(MetalCase):
    """abyss-metal reads the sampler's keys only: the reasoning is closed by the server (the bridge, </think>, a new
    GEN from there)."""
    ANSWER = "The answer."

    def setUp(self):
        super().setUp()
        self.tok = ThinkTok()
        self.end_id = self.tok.encode("</think>", parse_special=True)[0]
        answer = self.tok.encode("\n\n" + self.ANSWER) + self.tok.encode(IM_END, parse_special=True)
        self.fake_env = {"FAKE_THINK_END": self.end_id, "FAKE_ANSWER": ",".join(map(str, answer))}

    def serve(self, e, backend="metal"):
        self.svc = self.service(e, self.tok, backend)
        self.svc.think_bridge = "\nStop.\n"
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, base, path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    res = r.status, json.loads(r.read())
            except urllib.error.HTTPError as err:
                with err:
                    res = err.code, json.loads(err.read())
        self.said = out.getvalue()
        return res

    def gens(self) -> list[list[str]]:
        return [ln.split() for ln in self.lines_path.read_text().splitlines() if ln.startswith("GEN ")]

    def test_max_tokens_300_answers(self):
        base = self.serve(self.engine(**self.fake_env))
        s, b = self.post(base, "/v1/chat/completions", {"model": "m", "max_tokens": 300,
                                                        "messages": [{"role": "user", "content": "think hard"}]})
        self.assertEqual(s, 200, b)
        m = b["choices"][0]["message"]
        self.assertEqual(m["content"], self.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertTrue(m["reasoning_content"].endswith("r\nStop.\n"), m["reasoning_content"][-40:])
        d = b["usage"]["completion_tokens_details"]
        self.assertEqual(d["reasoning_closed_by"], "answer_room")
        self.assertEqual(m["reasoning_content"].count("r"), 150)      # half of 300: answer_room(300)
        self.assertLessEqual(b["usage"]["completion_tokens"], 300)
        g = self.gens()
        self.assertEqual(len(g), 2)                                   # the thinking, then the answer from </think>
        bridge = [str(i) for i in self.tok.encode("\nStop.\n")]
        self.assertEqual(g[1][-1].split(",")[-len(bridge) - 1:], bridge + [str(self.end_id)])
        self.assertEqual(int(g[1][1]), 300 - 150 - len(bridge) - 1)   # what max tokens leaves the answer
        self.assertFalse(any(k.startswith("think_") for k in g[1][2:-1]))
        self.assertIn("closed here", self.said)

    def test_the_run_configs_budget_closes_it_too(self):
        base = self.serve(self.engine(**self.fake_env))
        self.svc.think_budget = 40
        s, b = self.post(base, "/v1/messages", {"model": "m", "max_tokens": 4000,
                                                "messages": [{"role": "user", "content": "think hard"}]})
        self.assertEqual(s, 200, b)
        self.assertEqual([c["type"] for c in b["content"]], ["thinking", "text"])
        self.assertEqual(b["content"][1]["text"], self.ANSWER)
        self.assertEqual(b["usage"]["output_tokens_details"]["reasoning_closed_by"], "budget")
        self.assertEqual(b["stop_reason"], "end_turn")

    def test_streaming_answers(self):
        base = self.serve(self.engine(**self.fake_env))
        req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "m", "max_tokens": 300, "stream": True, "messages": [
                                         {"role": "user", "content": "think hard"}]}).encode())
        text = ""
        with contextlib.redirect_stdout(io.StringIO()), urllib.request.urlopen(req, timeout=60) as r:
            for raw in r:
                line = raw.decode().strip()
                if line.startswith("data: {"):
                    for c in json.loads(line[6:]).get("choices") or []:
                        text += (c.get("delta") or {}).get("content") or ""
        self.assertEqual(text, self.ANSWER)

    def test_thinking_within_the_budget_is_one_run(self):
        # (the answer room off, no budget: nothing to close - one GEN, as before)
        base = self.serve(self.engine(**self.fake_env))
        with mock.patch.dict(os.environ, {"STRATA_ANSWER_ROOM": "0"}):
            s, b = self.post(base, "/v1/chat/completions", {"model": "m", "max_tokens": 60, "messages": [
                {"role": "user", "content": "think hard"}]})
        self.assertEqual((s, len(self.gens())), (200, 1), b)
        self.assertEqual(b["usage"]["completion_tokens_details"]["reasoning_closed_by"], "unclosed")

    def test_an_engine_with_its_own_budget_is_left_to_it(self):
        # the same never-closing output behind "backend": "cuda" and INFO caps=think_budget: the server does not step
        # in (one GEN, the budget on its line) - CUDA / HIP behaviour is what it was
        e = self.engine(backend="cuda", **self.fake_env)
        e.info["caps"] = "think_budget"
        base = self.serve(e, backend="cuda")
        s, b = self.post(base, "/v1/chat/completions", {"model": "m", "max_tokens": 300, "messages": [
            {"role": "user", "content": "think hard"}]})
        self.assertEqual(s, 200, b)
        g = self.gens()
        self.assertEqual(len(g), 1)
        self.assertIn("think_budget=150", g[0])
        self.assertEqual(b["choices"][0]["message"]["content"], "")
        self.assertEqual(b["usage"]["completion_tokens_details"]["reasoning_closed_by"], "unclosed")


class StartFailure(MetalCase):
    def test_the_err_line_is_the_reason(self):
        with self.assertRaises(RuntimeError) as cm:
            self.engine("metal-load-error")
        msg = str(cm.exception)
        self.assertIn("the engine exited before it was ready: model.gguf: architecture 'qwen3', not qwen4exp", msg)
        self.assertIn(f"(see {self.engine_log})", msg)

    def test_a_context_past_the_limit_says_so(self):
        with self.assertRaises(RuntimeError) as cm:
            self.engine(args=["--model", "m.gguf", "--max-context", "16384"])
        self.assertIn("context 16384 > 8192", str(cm.exception))

    def test_no_err_line_keeps_the_old_words(self):
        with self.assertRaises(RuntimeError) as cm:
            self.engine("warm-fault", backend="cuda", STRATA_GLM_POOL_GB="3.5", FAKE_FAULTS=1)
        self.assertEqual(str(cm.exception), f"the engine exited before it was ready (see {self.engine_log})")

    def test_main_ends_with_one_line_and_no_traceback(self):
        cfg = {"exe": self.exe, "args": ["--model", "m.gguf"], "backend": "metal", "log": str(self.engine_log),
               "tokenizer": str(self.tmp / "tok"), "env": {"FAKE_MODE": "metal-load-error",
                                                           "FAKE_LOG": str(self.lines_path)}}
        (self.tmp / "tok").mkdir()
        (self.tmp / "tok" / "vocab.json").write_text("{}")
        (self.tmp / "metal.json").write_text(json.dumps(cfg))
        fake_tok = mock.Mock()                           # (the tokenizer module needs `regex`: not this test's)
        fake_tok.Tokenizer.from_dir.return_value = ThinkTok()
        httpds = []
        bind = S.bind_early
        argv = ["server.py", "--engine", "strata", "--config", str(self.tmp / "metal.json"), "--port", "0"]
        with mock.patch.object(sys, "argv", argv), mock.patch.dict(sys.modules, {"strata_tokenizer": fake_tok}), \
                mock.patch.object(S, "bind_early", lambda *a, **k: httpds.append(bind(*a, **k)) or httpds[-1]), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as cm:
            S.main()
        for h in httpds:
            h.shutdown()
            h.server_close()
        # (a string as the exit code: Python prints it to stderr and exits with 1 - one line, no traceback)
        self.assertEqual(cm.exception.code, "[abyss] the model did not start: the engine exited before it was ready: "
                         f"model.gguf: architecture 'qwen3', not qwen4exp (see {self.engine_log})")
        self.assertIsNone(cm.exception.__cause__)


class Report(MetalCase):
    LOG = ("abyss-metal: system: Apple M3 Max, 64 GB, macOS 27.0\n"
           'abyss-metal: log system chip="Apple M3 Max" gpu_cores=40 mem_mb=65536 macos=27.0\n'
           "abyss-metal: log model file=m.gguf size_mb=36000 mtp=1\n"
           "abyss-metal: log engine commit=a298f85 mode=serve ctx=8192\n"
           "abyss-metal: log memory weights_mb=36000.0 total_mb=38512.4 fits=1\n"
           "abyss-metal: loaded in 1.2 s, ctx 8192, 37.61 GB resident\n"
           "abyss-metal: log req n=1 rid=1 prompt=64 gen=32 finish=length\n"
           'abyss-metal: log error n=6 rid=6 stage=request reason="prefill= takes gemv or gemm"\n'
           "abyss-metal: log exit reason=quit reqs=6 last_n=6 last_finish=eos\n")

    def test_the_metal_lines_and_the_commit(self):
        e = self.engine()
        with open(self.engine_log, "a") as f:
            f.write(self.LOG)
        svc = self.service(e)
        with mock.patch.object(S, "ROOT", self.tmp):
            (self.tmp / "COMMIT").write_text("a298f85\n")
            text = svc.report()
        self.assertIn("\nCOMMIT: a298f85\n", text)
        told = text.split("the telling lines", 1)[1]
        for kind in ("system:", "log system", "log model", "log engine", "log memory", "log error", "log exit"):
            self.assertIn("abyss-metal: " + kind, told)
        self.assertNotIn("log req", told)                         # (one a request: they would crowd the rest out)
        self.assertNotIn("loaded in", told)

    def test_no_commit_file_no_line(self):
        svc = self.service(self.engine())
        with mock.patch.object(S, "ROOT", self.tmp / "nowhere"):
            self.assertNotIn("COMMIT", svc.report())

    def test_the_cuda_lines_are_what_they_were(self):
        for line in ("glm fast: CUDA0 ready", "glm prefill: HIP1 x", "glm split 3/5", "ERR x", "it failed", "WARNING"):
            self.assertTrue(S.REPORT_LINES.search(line), line)
        for line in ("glm elastic: KV grows", "abyss-metal: serve, MTP on", "abyss-metal: log ub n=1 i=1"):
            self.assertFalse(S.REPORT_LINES.search(line), line)


class Words(unittest.TestCase):
    def test_macos_names_memory_pressure(self):
        for rc in (-9, None):
            note = engine_death_note(rc, "abyss-metal: serve, MTP on\n", "darwin")
            self.assertIn("memory pressure", note)
            self.assertIn("Activity Monitor", note)
            for word in ("dmesg", "Linux", "Windows", "Q2_0", "IQ2_XS"):
                self.assertNotIn(word, note)
        note = engine_death_note(-4, "", "darwin")                # (SIGILL: no AVX2, no CUDA toolkit on a Mac)
        self.assertIn("instruction", note)
        for word in ("AVX2", "CUDA", "setup"):
            self.assertNotIn(word, note)

    def test_macos_keeps_the_notes_that_fit_any_system(self):
        self.assertIn("aborted", engine_death_note(-6, "Assertion failed: x\n", "darwin"))
        self.assertIn("crashed", engine_death_note(-11, "", "darwin"))
        self.assertIn("error of its own", engine_death_note(1, "abyss-metal: context 16384 > 8192\n", "darwin"))
        self.assertIn("issue #29", engine_death_note(-9, "watchdog (issue #29)\n", "darwin"))

    def test_linux_and_windows_are_what_they_were(self):
        for plat in ("linux", "win32"):
            note = engine_death_note(-9, "", plat)
            self.assertIn("running out of RAM", note)
            self.assertIn("dmesg", note)
            self.assertIn("AVX2", engine_death_note(-4, "", plat))
        with mock.patch.object(sys, "platform", "darwin"):        # (the default: this system's)
            self.assertIn("memory pressure", engine_death_note(-9, ""))

    def test_props_reads_the_gguf(self):
        self.assertEqual(engine_model_path(["--model", "/m/q.gguf", "--ple", "/m/e.gguf"]), "/m/q.gguf")
        self.assertEqual(engine_model_path(["--glm-pack", "/m/pack", "--model", "/m/q.gguf"]), "/m/pack")
        self.assertEqual(engine_model_path(["--max-context", "8192"]), "pack/full")

    def test_the_dashboard_hides_the_gpu_cards_on_metal(self):
        js = (ROOT / "serve/web/app.js").read_text(encoding="utf-8")
        for key in ("gpu", "vram", "power", "temp", "pcie"):
            self.assertIn(f'{{key: "{key}", gpu: true,', js)
        for key in ("cpu", "ram", "disk"):
            self.assertIn(f'{{key: "{key}", label:', js)
        self.assertIn('const metal = eng.backend === "metal";', js)
        self.assertIn("if (m.gpu) $(`mc-${m.key}`).hidden = metal;", js)


class GpuWait(MetalCase):
    def test_the_real_wait_is_not_reached_for_metal(self):
        e = self.engine()
        e.restart()
        self.assertEqual(self.waits, [])
        self.assertTrue(e.alive())

    def test_other_engines_still_wait(self):
        e = self.engine("", args=["--glm-pack", str(self.tmp / "m" / "pack.txt")], backend="cuda")
        pid = e.proc.pid
        e.restart()
        self.assertEqual(self.waits, [pid])

    def test_a_failed_restart_does_not_bring_the_wait_back(self):
        # (the context reload's new engine fails before INFO: the run config's backend still says what it is)
        e = self.engine()
        e.set_context(16384)
        with self.assertRaises(RuntimeError):
            e.restart()
        e.set_context(8192)
        e.restart()
        self.assertEqual(self.waits, [])
        self.assertEqual(e.max_context, 8192)


class CpuName(unittest.TestCase):
    """The About card's CPU: on macOS platform.processor() says only "arm"; sysctl's brand string names the chip."""

    def run_name(self, platform, out, exists=False):
        import serve.telemetry as T
        done = mock.Mock(stdout=out)
        with mock.patch.object(T.sys, "platform", platform), mock.patch.object(T.os, "name", "posix"), \
                mock.patch.object(T.os.path, "exists", return_value=exists), \
                mock.patch.object(T.subprocess, "run", return_value=done) as run, \
                mock.patch.object(T.platform, "processor", return_value="arm"):
            return T._cpu_name(), run

    def test_macos_names_the_chip(self):
        name, run = self.run_name("darwin", "Apple M3 Max\n")
        self.assertEqual(name, "Apple M3 Max")
        self.assertEqual(run.call_args[0][0], ["sysctl", "-n", "machdep.cpu.brand_string"])

    def test_macos_without_sysctl_falls_back(self):
        import serve.telemetry as T
        with mock.patch.object(T.sys, "platform", "darwin"), mock.patch.object(T.os, "name", "posix"), \
                mock.patch.object(T.os.path, "exists", return_value=False), \
                mock.patch.object(T.subprocess, "run", side_effect=OSError), \
                mock.patch.object(T.platform, "processor", return_value="arm"):
            self.assertEqual(T._cpu_name(), "arm")

    def test_linux_does_not_call_sysctl(self):
        name, run = self.run_name("linux", "x", exists=False)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
