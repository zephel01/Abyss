"""Tests of metal/tools/abyss_log.py against the record lines of docs/metal/LOG.ja.md.
    python3 -m unittest discover -s metal/tools -p "test_*.py"
"""
import io
import json
import pathlib
import sys
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import abyss_log  # noqa: E402

LOG = """\
abyss-metal: system: something older the parser ignores
abyss-metal: log system chip="Apple M3 Max" gpu_cores=40 mem_mb=65536 macos=27.0 build=26A428 rec_ws_mb=53084 max_buf_mb=39813 max_tg=1024 family=apple9
abyss-metal: log model file=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf size_mb=23573 sha1m=1785f2631c6eda6a mtp=1 engram=Qwen4-35B-A3B-engram-IQ4_NL.gguf_file engram_mb=10986 engram_sha1m=eb001821f8a012c1
abyss-metal: log engine commit=2ccda18-dirty metallib=~/Abyss/build-metal/abyss.metallib mode=serve env.ABYSS_LOG=1 env.ABYSS_PREFIX=1 ctx=8192 ctx_src=arg prefill=gemm prefill_src=default ubatch=2048 ubatch_src=default mtp=1 mtp_src=default prefix=1 prefix_src=env
abyss-metal: log memory weights_mb=23574.0 engram_mb=10986.6 kv_mb=231.0 state_mb=125.6 scratch_mb=949.6 ckpt_mb=443.4 total_mb=36310.2 rec_ws_mb=53084.2 fits=1
abyss-metal: prompt n 600 h256 aa,bb
abyss-metal: log req n=1 rid=1 prompt=600 resume=fresh at=0 saves=1 row_rewritten=0 pf_path=gemm pf_gpu_ms=800.0 pf_wall_ms=830.1 gen=32 gen_wall_ms=310.7 gen_ms_tok=9.5 mtp_acc=15 mtp_off=17 finish=length alloc_mb=35930 thermal=0
abyss-metal: log ub n=1 i=1 p=0 t=600 cbs=5 gpu_ms=790.10
abyss-metal: prompt n 620 h256 aa,bb
abyss-metal: log req n=2 rid=2 prompt=620 resume=live at=600 saves=0 row_rewritten=0 pf_path=gemv pf_gpu_ms=150.0 pf_wall_ms=170.0 gen=10 gen_wall_ms=100 gen_ms_tok=10.5 mtp_acc=5 mtp_off=8 finish=stop alloc_mb=35940 thermal=1
abyss-metal: prompt n 300 h256 cc
abyss-metal: log req n=3 rid=- prompt=300 resume=fresh at=0 saves=0 row_rewritten=0 pf_gpu_ms=400.0 pf_wall_ms=420.0 gen=1 gen_wall_ms=10 gen_ms_tok=- mtp_acc=- mtp_off=- finish=eof alloc_mb=35940 thermal=0
abyss-metal: prompt n 640 h256 aa,bb
abyss-metal: log error n=6 rid=6 stage=request reason="prefill= takes \\"gemv\\" or gemm"
abyss-metal: log exit reason=quit reqs=6 last_n=5 last_finish=length
"""


class Parse(unittest.TestCase):
    def test_quoted_values_and_escapes(self):
        kind, f = abyss_log.parse_line('abyss-metal: log error n=6 rid=6 stage=request reason="a \\"b\\" = c\\\\d"')
        self.assertEqual(kind, "error")
        self.assertEqual(f["reason"], 'a "b" = c\\d')
        self.assertEqual(f["n"], "6")

    def test_empty_quoted_and_dash(self):
        kind, f = abyss_log.parse_line('abyss-metal: log req n=1 rid="" gen_ms_tok=-')
        self.assertEqual(f["rid"], "")
        self.assertIsNone(abyss_log.num(f["gen_ms_tok"]))

    def test_not_a_record(self):
        self.assertIsNone(abyss_log.parse_line("abyss-metal: system: M3 Max"))
        self.assertIsNone(abyss_log.parse_line("READY"))

    def test_keys_by_name_new_keys_ignored(self):
        _, f = abyss_log.parse_line("abyss-metal: log req n=1 new_key=7 prompt=5")
        self.assertEqual((f["prompt"], f["new_key"]), ("5", "7"))


class Summary(unittest.TestCase):
    def setUp(self):
        self.recs, self.prompts = abyss_log.read(LOG.splitlines(True))
        self.s = abyss_log.summarise(self.recs, self.prompts, [1, 2])

    def test_start_records(self):
        self.assertEqual(self.s["start"]["system"]["chip"], "Apple M3 Max")
        self.assertEqual(self.s["start"]["engine"]["env.ABYSS_PREFIX"], "1")
        self.assertEqual(self.s["start"]["memory"]["fits"], "1")

    def test_requests(self):
        s = self.s
        self.assertEqual(s["requests"], 3)
        self.assertEqual(s["resume"], {"fresh": 2, "live": 1})
        self.assertEqual(s["finish"], {"eof": 1, "length": 1, "stop": 1})
        self.assertAlmostEqual(s["mtp_acceptance"], 20 / 25)
        self.assertAlmostEqual(s["reused_share"], round(600 / 1520, 4))
        self.assertEqual(s["gen_ms_tok"]["n"], 2)
        self.assertEqual(s["prefill_gpu_ms_by_resume"]["live"]["median"], 150.0)
        # pf_path: n=3 has none (an older engine's line) - "-"
        self.assertEqual({k: v["n"] for k, v in s["prefill_gpu_ms_by_path"].items()}, {"-": 1, "gemm": 1, "gemv": 1})
        self.assertIn("read as gemv: median 150.0 ms", abyss_log.text(s))
        self.assertEqual(len(s["errors"]), 1)
        self.assertEqual(s["errors"][0]["reason"], 'prefill= takes "gemv" or gemm')
        self.assertEqual(s["exits"][0]["reason"], "quit")
        self.assertEqual(s["ub"]["n"], 1)

    def test_slots(self):
        one, two = self.s["slots"]
        # 1 slot: 600 fresh, 620 reuses 512 (two whole blocks), 300 fresh (evicts), 640 fresh
        self.assertEqual(one["reused_tokens"], 512)
        # 2 slots: the aa,bb conversation survives the unrelated prompt
        self.assertEqual(two["reused_tokens"], 1024)
        self.assertEqual(one["prompt_tokens"], 2160)

    def test_reuse_capped_below_length(self):
        r = abyss_log.simulate_slots([(512, ["a", "b"]), (512, ["a", "b"])], 1)
        self.assertEqual(r["reused_tokens"], 511)

    def test_text_and_json_cli(self):
        p = pathlib.Path(__file__).with_name("_t_abyss.log")
        try:
            p.write_text(LOG, encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(abyss_log.main([str(p), "--slots"]), 0)
            out = buf.getvalue()
            self.assertIn("Mac: Apple M3 Max, 40 GPU cores", out)
            self.assertIn("requests: 3", out)
            self.assertIn("errors: 1", out)
            buf = io.StringIO()
            with redirect_stdout(buf):
                abyss_log.main([str(p), "--json"])
            self.assertEqual(json.loads(buf.getvalue())["requests"], 3)
        finally:
            p.unlink(missing_ok=True)

    def test_missing_key_counts_as_dash(self):
        recs, _ = abyss_log.read(["abyss-metal: log req n=1 prompt=5 finish=length\n"])
        self.assertEqual(abyss_log.summarise(recs, [])["thermal"], {"-": 1})

    def test_empty_log(self):
        s = abyss_log.summarise([], [], [1])
        self.assertEqual(s["requests"], 0)
        self.assertIsNone(s["prefill_gpu_ms"])
        abyss_log.text(s)


if __name__ == "__main__":
    unittest.main()
