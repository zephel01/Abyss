"""tools/hf_quants.py and the setup's "any_quant" entries (--quant list, --quant <any set of the repo>): the repo's
file list grouped into quants, a GGUF header read in growing byte ranges, the type tables against the sources they
copy (glm_fast.cu, own_dot.cpp, moe_mmq.cu, qtypes.cpp, dsv41_fast_path.cu, iq_pack.py, gguf_io.py), the deepseek41
check, and the setup's steps with a mocked Hugging Face.  No network, no GPU, no numpy.

    python -m unittest discover -s tools -p test_hf_quants.py
"""
import ast
import hashlib
import json
import re
import struct
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import abyss_setup as A  # noqa: E402
import hf_quants as H  # noqa: E402
from gguf_remote_types import TYPE_NAMES  # noqa: E402

ID = {v: k for k, v in TYPE_NAMES.items()}
ID.update({"Q8_K": 15, "I8": 24, "I32": 26, "TQ2_0": 35, "PTQ1_0": 143, "F8_E4M3": 43})
KEY = "v41-1214-ud"
PRE = "DeepSeek-V4.1-Flash-1214-"


def src(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def gguf_header(kv: dict, tensors: dict, pad: int = 0) -> bytes:
    """A GGUF header: kv values str / int (u32) / list of str; tensors {name: (type id, dims)}."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        out += s(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + s(v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
        else:
            out += struct.pack("<II", 4, v)
    for name, (t, dims) in tensors.items():
        out += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", t, 0)
    return out + b"\0" * pad


def ds41_tensors(expert=(ID["IQ2_XXS"], ID["IQ2_XXS"], ID["IQ1_S"]), dense=ID["Q8_0"], layers=2):
    """A deepseek41 set's tensors in unsloth's layout (the roles the check tells apart)."""
    t = {"token_embd.weight": (ID["Q8_0"], [4096, 1000]), "output.weight": (ID["Q6_K"], [4096, 1000]),
         "output_norm.weight": (0, [4096]), "output_hc_fn.weight": (0, [4, 4096])}
    for il in range(layers):
        P = "blk.%d." % il
        g, u, d = expert
        t.update({P + "ffn_gate_exps.weight": (g, [4096, 2048, 8]), P + "ffn_up_exps.weight": (u, [4096, 2048, 8]),
                  P + "ffn_down_exps.weight": (d, [2048, 4096, 8]), P + "ffn_gate_inp.weight": (0, [4096, 8]),
                  P + "attn_q_a.weight": (dense, [4096, 1024]), P + "attn_q_b.weight": (dense, [1024, 8192]),
                  P + "attn_kv.weight": (dense, [4096, 512]), P + "attn_output_a.weight": (dense, [4096, 8192]),
                  P + "attn_output_b.weight": (dense, [8192, 4096]), P + "attn_q_a_norm.weight": (0, [1024]),
                  P + "attn_compressor_kv.weight": (dense, [4096, 512]), P + "indexer.attn_k.weight": (30, [512, 64]),
                  P + "indexer.attn_q_b.weight": (dense, [1024, 512]), P + "indexer.proj.weight": (30, [4096, 8]),
                  P + "engram_kv.weight": (dense, [6144, 20480]), P + "engram_gate.weight": (0, [4096]),
                  P + "hc_attn_fn.weight": (0, [4, 4096])})
    return t


def shard_headers(tensors: dict, engram=ID["IQ4_NL"], n=3, arch="deepseek41") -> list[bytes]:
    """Shard 1 the metadata alone, the weights in shards 2..n-1, the Engram table alone in shard n."""
    kv = {"general.architecture": arch, "tokenizer.ggml.tokens": ["a", "b", "c"] * 50, "split.count": n,
          "split.tensors.count": len(tensors) + 1, "deepseek41.block_count": 2}
    return [gguf_header(kv, {}), *[gguf_header({"split.count": n}, tensors if i == 0 else {}) for i in range(n - 2)],
            gguf_header({"split.count": n}, {"per_layer_token_embd.weight": (engram, [256, 1000])})]


def tree_items(sets: dict, extra=()):
    """The tree API's entries for {quant: [bodies]} in the 1214 repo's layout, plus the files that are not quants."""
    items = [{"type": "directory", "path": q, "size": 0} for q in sets]
    for q, bodies in sets.items():
        for i, b in enumerate(bodies):
            items.append({"type": "file", "path": "%s/%s%s-%05d-of-%05d.gguf" % (q, PRE, q, i + 1, len(bodies)),
                          "size": len(b), "lfs": {"oid": hashlib.sha256(b).hexdigest(), "size": len(b)}})
    for p in ("README.md", ".gitattributes", *extra):
        items.append({"type": "file", "path": p, "size": 9, "lfs": {"oid": "f" * 64}} if p.endswith(("gguf", "_file"))
                     else {"type": "file", "path": p, "size": 9})
    return items


class Tables(unittest.TestCase):
    """The setup's type tables are the engine's: each read from the source it copies."""

    def test_the_gpu_expert_kernels(self):
        cu = src("src/kernels/cuda/glm_fast.cu")
        body = re.search(r"bool moe_supported\(int type\) \{(.*?)\n\}", cu, re.S).group(1)
        self.assertEqual(H.MOE_TYPES, {int(t) for t in re.findall(r"type == (\d+)", body)})
        gu = {int(t) for t in re.findall(r"GLMF_GU\((\d+)\)", cu)}
        dn = {int(t) for t in re.findall(r"GLMF_DN\((\d+)\)", cu)}
        self.assertEqual(H.MOE_TYPES, gu)
        self.assertEqual(H.MOE_TYPES, dn)
        pairs = re.search(r"#define GLMF_GU_PAIRS\(X\)((?:.*\\\n)*.*)", cu).group(1)
        self.assertEqual(H.GU_PAIRS, {(int(a), int(b)) for a, b in re.findall(r"X\((\d+), (\d+)\)", pairs)})

    def test_the_quantized_gemv(self):
        cu = src("src/kernels/cuda/glm_fast.cu")
        hpp = src("include/strata/kernels/glm_fast.hpp")
        k = {n: int(v) for n, v in re.findall(r"constexpr int (kType\w+) = (\d+);", hpp)}
        body = re.search(r"int mv_type_ok\(int t\) \{(.*?)\n\}", cu, re.S).group(1)
        ok = set()
        for line in body.splitlines():
            if "return 1" in line and "exl3" not in line:
                ok |= {k[c] if c in k else int(c) for c in re.findall(r"case (\w+):", line)}
        for line in body.splitlines():   # (the cases above the line that returns)
            if "case" in line and "return" not in line:
                ok |= {k[c] if c in k else int(c) for c in re.findall(r"case (\w+):", line)}
        self.assertEqual(H.MV_TYPES, ok)

    def test_the_cpu_lane(self):
        body = re.search(r"int own_vec_dot_type\(int type\) noexcept \{(.*?)\n\}", src("src/kernels/cpu/own_dot.cpp"),
                         re.S).group(1)
        got, pending = {}, []
        for line in body.splitlines():
            pending += [int(c) for c in re.findall(r"case (\d+):", line)]
            m = re.search(r"return (-?\d+);", line)
            if m and "default" not in line:
                got.update({c: int(m.group(1)) for c in pending})
            if m:
                pending = []
        self.assertEqual(H.CPU_ACT, got)

    def test_the_prompt_kernels(self):
        body = re.search(r"bool supported\(int t\) \{(.*?)\n\}", src("src/prefill/moe_mmq.cu"), re.S).group(1)
        self.assertEqual(H.MMQ_TYPES, {ID[n] for n in re.findall(r"case GGML_TYPE_(\w+):", body)})

    def test_the_row_decoders(self):
        hpp = src("include/strata/qtypes.hpp")
        enum = re.search(r"enum Type : int \{(.*?)COUNT", hpp, re.S).group(1)
        ids = {n: int(v) for n, v in re.findall(r"(\w+) = (\d+)", enum)}
        cpp = src("src/kernels/qtypes.cpp")
        have = {ids[n] for n, tf in re.findall(r"set\((\w+), \"[^\"]+\", [^,]+, [^,]+, (?:true|false), (\w+)", cpp)
                if tf != "nullptr"}
        self.assertEqual(set(H.ROW_TYPES), have)
        py = re.search(r"^TYPES = \{(.*?)^\}", src("tools/gguf_io.py"), re.S | re.M).group(1)
        geom = {int(i): (int(b), int(s)) for i, b, s in re.findall(r"(\d+): \(\"\w+\", (\d+), (\d+)\)", py)}
        for t, bs in H.ROW_TYPES.items():
            self.assertEqual(bs, geom[t], H.tname(t))

    def test_the_packers_decoders(self):
        body = re.search(r"^def dequantize\(raw, t\).*?(?=^def )", src("tools/gguf_io.py"), re.S | re.M).group(0)
        got = {int(x) for x in re.findall(r"^    if t == (\d+)", body, re.M)}
        for grp in re.findall(r"^    if t in \(([\d, ]+)\)", body, re.M):
            got |= {int(x) for x in grp.split(",")}
        self.assertEqual(H.PY_DEQUANT, got)

    def test_the_engram_row(self):
        m = re.search(r"kEngDim = (\d+), kEngRowMax = (\d+)", src("src/core/dsv41_fast_path.cu"))
        self.assertEqual((H.ENGRAM_DIM, H.ENGRAM_ROW_MAX), (int(m.group(1)), int(m.group(2))))

    def test_the_engines_slots(self):
        cu = src("src/core/dsv41_fast_path.cu")
        slots = set(re.findall(r"\bq\((?:l \? \"([\w.]+)\" : )?\"([\w.]+)\"", cu))
        names = {n for pair in slots for n in pair if n}
        self.assertEqual(set(H.DS41_Q_SLOTS), names)
        self.assertIn('it->second.type != 0 && gf::mv_supported(it->second.type)', cu)

    def test_the_packers_lists(self):
        ns = {}
        for node in ast.parse(src("tools/iq_pack.py")).body:   # (the constants, without importing numpy)
            if isinstance(node, (ast.Assign, ast.AugAssign)):
                try:
                    exec(compile(ast.Module([node], []), "iq_pack", "exec"), {"__builtins__": {}}, ns)
                except Exception:
                    pass
        self.assertEqual(set(H.DS41_NATIVE_OK), set(ns["DEEPSEEK41_NATIVE_OK"]))
        self.assertEqual(H.DS41_ANY_TO_BF16, ns["DEEPSEEK41_ANY_TO_BF16"])
        self.assertEqual(H.DS41_ANY_TO_F32, ns["DEEPSEEK41_ANY_TO_F32"])
        self.assertEqual(set(H.DS41_F16_TO_BF16), set(ns["DEEPSEEK41_F16_TO_BF16"]))
        skip = ns["NOT_IN_PACK"] | set(ns["NOT_IN_PACK_SUFFIX"])
        self.assertEqual(H.DS41_NOT_IN_PACK | set(H.DS41_NOT_IN_PACK_SUFFIX) | set(H.DS41_ENGRAM), skip)
        self.assertEqual(ns["FLOAT"], {H.tname(t) for t in H.FLOAT})

    def test_the_entry(self):
        on = [k for k, m in A.MODELS.items() if m.get("any_quant")]
        self.assertEqual(on, [KEY])   # (a trial on one model)
        m = A.MODELS[KEY]
        self.assertIn(m["any_quant"], H.CHECKS)
        self.assertEqual(len(m["revision"]), 40)
        self.assertEqual(A.REVISIONS[m["repo"]], m["revision"])   # (the downloads: the pinned commit, not main)


class FileList(unittest.TestCase):
    def test_the_quants_of_the_repo(self):
        sets = {"UD-IQ1_M": [b"a", b"bb"], "Q8_0": [b"c", b"dd", b"eee"], "BF16": [b"f"]}
        items = tree_items(sets, extra=("dspark/dspark-" + PRE + "BF16.gguf", "dspark-" + PRE + "Q8_0.gguf",
                                        "engram/" + PRE + "engram-Q8_0.gguf_file", "mmproj-BF16.gguf",
                                        "imatrix_unsloth.gguf_file", "Q8_0/other.gguf",
                                        "UD-X/" + PRE + "UD-Y-00001-of-00001.gguf"))
        # a set with a shard missing is not listed
        items.append({"type": "file", "path": "HALF/%sHALF-00001-of-00002.gguf" % PRE, "size": 1, "lfs": {"oid": "a" * 64}})
        m = A.MODELS[KEY]
        got = H.group_quants(items, m["prefix_tmpl"], m.get("folder"))
        self.assertEqual(list(got), ["BF16", "Q8_0", "UD-IQ1_M"])
        self.assertEqual(got["Q8_0"], [("Q8_0/%sQ8_0-%05d-of-00003.gguf" % (PRE, i + 1), len(b),
                                        hashlib.sha256(b).hexdigest()) for i, b in enumerate(sets["Q8_0"])])

    def test_one_file_a_quant_at_the_top_level(self):
        items = [{"type": "file", "path": p, "size": 5, "lfs": {"oid": "b" * 64}}
                 for p in ("Name-Q4_K_M.gguf", "Name-UD-IQ3_XXS.gguf", "mmproj-F16.gguf", "sub/Name-Q8_0.gguf")]
        got = H.group_quants(items, "Name-{q}.", "")
        self.assertEqual(list(got), ["Q4_K_M", "UD-IQ3_XXS"])

    def test_the_pinned_commit_and_the_pages(self):
        m = A.MODELS[KEY]
        pages = {H.API_TREE.format(repo=m["repo"], rev=m["revision"]): ([{"type": "file", "path": "a"}], "https://next/2"),
                 "https://next/2": ([{"type": "file", "path": "b"}], None)}
        seen = []

        def urlopen(req, timeout=None):
            seen.append(req)
            body, nxt = pages[req.full_url]
            r = mock.MagicMock()
            r.__enter__.return_value = r
            r.read.return_value = json.dumps(body).encode()
            r.headers = {"Link": '<%s>; rel="next"' % nxt} if nxt else {}
            return r
        with mock.patch.object(H.urllib.request, "urlopen", side_effect=urlopen):
            got = H.repo_tree(m["repo"], m["revision"])
        self.assertEqual([i["path"] for i in got], ["a", "b"])
        for req in seen:   # no token, nothing of the user in the request
            self.assertEqual({k.lower(): v for k, v in req.header_items()}, {"user-agent": "abyss-setup"})
        self.assertIn("/tree/" + m["revision"], seen[0].full_url)

    def test_the_list(self):
        m = A.MODELS[KEY]
        sets = {"Q8_0": [("Q8_0/x.gguf", 5 * 10**11, "a" * 64)], "UD-IQ1_M": list(m["files_by_quant"]["UD-IQ1_M"]),
                "UD-IQ1_S": [("UD-IQ1_S/x.gguf", 1, "b" * 64)]}
        lines = H.list_lines(m, sets)
        self.assertRegex(lines[1], r"^Q8_0 +500\.0 GB +1  unverified \(beta\)$")
        self.assertRegex(lines[2], r"^UD-IQ1_M +250\.4 GB +5  verified  \(default\)$")
        self.assertIn("the repo's files differ from the pinned ones", lines[3])


class Header(unittest.TestCase):
    def test_read_in_growing_ranges(self):
        t = ds41_tensors()
        blob = gguf_header({"general.architecture": "deepseek41", "tokenizer.ggml.tokens": ["tok%d" % i for i in range(60000)],
                            "split.count": 3}, t, pad=1 << 20)
        asked = []

        def fetch(first, n):
            asked.append((first, n))
            return blob[first:first + n]
        h = H.read_header(fetch)
        self.assertEqual(h["tensors"], t)
        self.assertEqual((h["kv"]["general.architecture"], h["kv"]["split.count"], h["kv"]["tokenizer.ggml.tokens"]),
                         ("deepseek41", 3, 60000))
        self.assertEqual(asked[0], (0, 64 << 10))            # 64 KB first, each range where the last ended, doubling
        self.assertEqual([a[0] for a in asked], [sum(n for _, n in asked[:i]) for i in range(len(asked))])
        self.assertEqual([a[1] for a in asked], [(64 << 10) << i for i in range(len(asked))])
        self.assertLess(h["bytes"], len(blob))

    def test_not_a_header(self):
        with self.assertRaises(ValueError):
            H.read_header(lambda first, n: (b"GGML" + b"\0" * 100)[first:first + n])
        with self.assertRaises(ValueError):    # (a truncated file)
            blob = gguf_header({"general.architecture": "deepseek41"}, ds41_tensors())[:300]
            H.read_header(lambda first, n: blob[first:first + n])
        with self.assertRaises(ValueError):    # (a count out of any header's range: no endless reading)
            blob = b"GGUF" + struct.pack("<IQQ", 3, 1 << 40, 1)
            H.read_header(lambda first, n: (blob + b"\0" * 64)[first:first + n])
        with self.assertRaises(ValueError):
            blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40)
            H.read_header(lambda first, n: (blob + b"\0" * (1 << 20))[first:first + n])

    def test_the_range_requests(self):
        blob = bytes(range(256)) * 40
        seen = []

        class R:
            def __init__(self, req):
                rng = req.get_header("Range")
                a, b = (int(x) for x in rng[6:].split("-"))
                self.body, self.status = blob[a:b + 1] + b"MORE THAN ASKED" * 100, 206

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n=-1):
                return self.body if n < 0 else self.body[:n]

        def urlopen(req, timeout=None):
            seen.append(req)
            return R(req)
        with mock.patch.object(H.urllib.request, "urlopen", side_effect=urlopen):
            f = H.remote_fetch("o/r", "abc", "Q8_0/a b.gguf", len(blob))
            self.assertEqual(f(0, 100), blob[:100])
            self.assertEqual(f(100, 50), blob[100:150])
            self.assertEqual(f(len(blob) - 10, 4096), blob[-10:])     # never past the file's size
            self.assertEqual(f(len(blob), 10), b"")
        self.assertEqual(seen[0].full_url, "https://huggingface.co/o/r/resolve/abc/Q8_0/a%20b.gguf")
        self.assertEqual([r.get_header("Range") for r in seen],
                         ["bytes=0-99", "bytes=100-149", "bytes=%d-%d" % (len(blob) - 10, len(blob) - 1)])
        for r in seen:
            self.assertNotIn("Authorization", dict(r.header_items()))

    def test_a_server_that_ignores_the_range(self):
        r = mock.MagicMock()
        r.__enter__.return_value = r
        r.status = 200
        with mock.patch.object(H.urllib.request, "urlopen", return_value=r):
            with self.assertRaises(OSError):
                H.remote_fetch("o/r", "abc", "x.gguf", 10**9)(4096, 100)
        r.read.assert_not_called()


def setUpModule():
    """No test reaches the network: a request that is not mocked fails the test."""
    p = mock.patch.object(H.urllib.request, "urlopen", side_effect=AssertionError("a test reached the network"))
    p.start()
    unittest.addModuleCleanup(p.stop)


def check(tensors, engram=ID["IQ4_NL"], n=3, n_files=None, arch="deepseek41"):
    blobs = shard_headers(tensors, engram, n, arch)
    heads = [H.read_header(lambda first, k, b=b: b[first:first + k]) for b in blobs]
    return H.check_set("deepseek41", n if n_files is None else n_files, heads)


class Check(unittest.TestCase):
    def why(self, rep):
        return [(n, t) for n, t, _ in rep["problems"]]

    def test_unsloths_types_pass(self):
        rep = check(ds41_tensors())
        self.assertEqual(rep["problems"], [])
        self.assertEqual(rep["types"], {"Engram table": ["IQ4_NL"], "dense": ["Q8_0"], "experts": ["IQ1_S", "IQ2_XXS"],
                                        "output": ["Q6_K"], "token_embd": ["Q8_0"]})
        self.assertEqual(rep["weights"], [0, 1])      # (shard 3 holds only the Engram table: not memory)
        self.assertEqual(rep["notes"], [])
        # every pairing the engine has a kernel for (Q2_K beside Q2_0 runs on the GPU alone, in Qwen4-type models: refused
        # here, where the CPU lane computes experts too), the FP4 experts of the unquantized sets, a Q8_0 Engram table
        for g, u in sorted(H.GU_PAIRS):
            same = H.CPU_ACT[g] == H.CPU_ACT[u]
            self.assertEqual(not check(ds41_tensors((g, u, ID["Q4_K"])))["problems"], same, (g, u))
        self.assertEqual(check(ds41_tensors((39, 39, 39), dense=ID["BF16"]), engram=ID["Q8_0"])["problems"], [])

    def test_an_expert_type_without_a_kernel(self):
        rep = check(ds41_tensors((ID["BF16"], ID["BF16"], ID["BF16"])))
        self.assertEqual(len(rep["problems"]), 6)
        self.assertTrue(all("no GPU expert kernel" in w for _, _, w in rep["problems"]))
        lines = H.problem_lines(rep["problems"])
        self.assertEqual(len(lines), 1)
        self.assertIn("BF16: no GPU expert kernel", lines[0])
        self.assertIn("blk.0.ffn_gate_exps.weight, blk.0.ffn_up_exps.weight (+4 more)", lines[0])

    def test_a_gate_up_pair_without_a_kernel(self):
        rep = check(ds41_tensors((ID["IQ2_XXS"], ID["Q4_K"], ID["Q4_K"]), layers=1))
        self.assertEqual(self.why(rep), [("blk.0.ffn_gate_exps / up_exps", "IQ2_XXS + Q4_K")])

    def test_the_engram_table(self):
        self.assertEqual(self.why(check(ds41_tensors(), engram=ID["BF16"])), [("per_layer_token_embd.weight", "BF16")])
        self.assertIn("512 bytes", check(ds41_tensors(), engram=ID["BF16"])["problems"][0][2])
        self.assertEqual(check(ds41_tensors(), engram=ID["F8_E4M3"])["problems"], [])
        bad = H.check_deepseek41({"blk.0.engram_embd.weight": (ID["F8_E4M3"], [256, 100])})
        self.assertEqual([(n, t) for n, t, _ in bad], [("blk.0.engram_embd.weight", "F8_E4M3")])
        for t in ("IQ4_NL", "Q5_K", "Q6_K", "Q8_0", "Q2_K"):
            self.assertEqual(check(ds41_tensors(), engram=ID[t])["problems"], [], t)

    def test_dense_tensors(self):
        t = ds41_tensors()
        t["blk.0.attn_q_a.weight"] = (ID["Q5_0"], [4096, 1024])           # no GEMV for Q5_0
        t["blk.0.hc_attn_fn.weight"] = (ID["Q8_0"], [4, 4096])            # quantized, not on the packer's list
        t["blk.1.attn_kv.weight"] = (0, [4096, 512])                      # F32 where the engine takes quant / BF16
        t["blk.1.indexer.attn_k.weight"] = (ID["IQ2_XXS"], [512, 64])     # converted by the pack: no decoder
        t["blk.1.indexer.proj.weight"] = (ID["Q4_K"], [4096, 8])          # converted by the pack: fine
        t["blk.1.engram_kv.weight"] = (1, [6144, 20480])                  # F16: the pack rounds it to BF16
        t["output_hc_fn.weight"] = (ID["Q8_0"], [4, 4096])
        rep = check(t)
        self.assertEqual(sorted(self.why(rep)), sorted([
            ("blk.0.attn_q_a.weight", "Q5_0"), ("blk.0.hc_attn_fn.weight", "Q8_0"), ("blk.1.attn_kv.weight", "F32"),
            ("blk.1.indexer.attn_k.weight", "IQ2_XXS"), ("output_hc_fn.weight", "Q8_0")]))

    def test_a_slow_prompt_type_is_a_note(self):
        rep = check(ds41_tensors((ID["IQ1_M"], ID["IQ1_M"], ID["IQ1_M"])))
        self.assertEqual(rep["problems"], [])
        self.assertIn("IQ1_M experts have no batched prompt kernel", rep["notes"][0])

    def test_the_set_as_a_whole(self):
        self.assertEqual(self.why(check(ds41_tensors(), arch="glm5-next")), [("general.architecture", "glm5-next")])
        self.assertEqual(self.why(check(ds41_tensors(), n_files=4)), [("split.count", "3")])
        blobs = shard_headers(ds41_tensors())
        heads = [H.read_header(lambda first, k, b=b: b[first:first + k]) for b in blobs[:2]]
        rep = H.check_set("deepseek41", 2, heads)    # (a shard's header missing: the tensor count tells)
        self.assertIn(("split.tensors.count", str(len(ds41_tensors()) + 1)), self.why(rep))


class Setup(unittest.TestCase):
    """main() for --model v41-1214-ud on a 32 GB GPU + 123 GB RAM with Hugging Face mocked: the file list from
    H.repo_tree, the headers from H.remote_fetch, the files already under <d>/data (nothing may be downloaded)."""
    Q = "UD-Q2_K_XL"

    def bodies(self, tensors=None, engram=ID["Q5_K"]):
        return shard_headers(ds41_tensors() if tensors is None else tensors, engram)

    def run_setup(self, d: Path, argv, bodies, on_disk=True, tree=None, entry=None, headers=True):
        data = d / "data"
        m = A.MODELS[KEY]
        mdir = data / "models" / m["repo"] / self.Q
        items = tree_items({self.Q: bodies, "UD-IQ1_M": [b"x"]}, extra=("mmproj-BF16.gguf",))
        by_path = {i["path"]: b for i, b in zip([i for i in items if i["path"].startswith(self.Q + "/")], bodies)}
        if on_disk:
            mdir.mkdir(parents=True, exist_ok=True)
            for p, b in by_path.items():
                (mdir / Path(p).name).write_bytes(b)
            pack = mdir / "pack"
            (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
            (pack / "native_experts.txt").write_text("x")
            (pack / "tokenizer" / "chat_template.jinja").write_text("x")
        fetched = []

        def remote_fetch(repo, rev, path, size):
            self.assertEqual((repo, rev, size), (m["repo"], m["revision"], len(by_path[path])))
            fetched.append(path)
            return lambda first, n: by_path[path][first:first + n]

        def no_fetch(url, dst, name):
            self.assertIn("/resolve/" + m["revision"] + "/", url)
            if not Path(dst).exists():
                raise AssertionError(f"{name} would be downloaded")
        gpu = {"index": 0, "name": "RTX 5090", "vram_gb": 32.0, "arch": "120", "count": 1}
        tune = Namespace(gpu_tune=mock.Mock())
        models = dict(A.MODELS) if entry is None else {**A.MODELS, KEY: entry}
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", KEY, "--quant", self.Q, "--data-dir", str(data),
                                             "--no-dspark", *argv]), \
                mock.patch.object(A, "ROOT", d), mock.patch.dict(sys.modules, {"abyss": tune}), \
                mock.patch.dict(A.MODELS, models, clear=True), \
                mock.patch.object(A.S, "gpu_info", return_value=gpu), mock.patch.object(A.S, "ram_gb", return_value=123.0), \
                mock.patch.object(A, "use_prebuilt", return_value=False), mock.patch.object(A, "build_engine") as build, \
                mock.patch.object(A.S, "pip_install"), mock.patch.object(A.S, "llama_cpp_reasons", return_value=[]), \
                mock.patch.object(A.S, "check_shards"), mock.patch.object(A.S, "download", side_effect=no_fetch) as dl, \
                mock.patch.object(H, "repo_tree", side_effect=tree or (lambda repo, rev: items)) as rt, \
                mock.patch.object(H, "remote_fetch", side_effect=remote_fetch if headers else OSError("offline")), \
                mock.patch.object(A.S, "ask", side_effect=AssertionError("nothing to ask")), \
                mock.patch.object(A.S, "run", side_effect=AssertionError("the pack is there")), \
                mock.patch.object(A, "make_tools"), mock.patch.object(A.S, "step"), mock.patch.object(A.S, "say") as say, \
                mock.patch.object(A.S, "ok") as ok, mock.patch.object(A.S, "warn") as warn:
            rc = A.main()
        return Namespace(rc=rc, mdir=mdir, warn=warn, ok=ok, say=say, build=build, dl=dl, fetched=fetched, tree=rt,
                         files=[(p, len(b), hashlib.sha256(b).hexdigest()) for p, b in by_path.items()])

    def config(self, d: Path):
        return json.loads((d / "abyss-dsv41-1214-q2_k_xl.json").read_text(encoding="utf-8"))

    def test_an_unverified_quant_is_set_up_as_a_verified_one(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            r = self.run_setup(Path(d1), [], self.bodies())
            self.assertEqual(r.rc, 0)
            warned = " ".join(c.args[0] for c in r.warn.call_args_list)
            self.assertIn("--quant UD-Q2_K_XL is unverified (beta)", warned)
            self.assertIn(A.ISSUES, warned)
            said = " ".join(c.args[0] for c in r.ok.call_args_list)
            self.assertIn("the engine has kernels for every tensor type (Engram table Q5_K; dense Q8_0; experts IQ1_S "
                          "/ IQ2_XXS; output Q6_K; token_embd Q8_0", said)
            self.assertEqual(r.fetched, [f[0] for f in r.files])              # every shard's header, once
            self.assertEqual(r.dl.call_count, 3)                                # (the files' own checks: nothing fetched)
            for p, _, sha in r.files:                                           # the SHA-256 of the repo's list was checked
                self.assertEqual((r.mdir / (Path(p).name + ".sha256")).read_text().split()[0], sha)
            got = self.config(Path(d1))
            # the same quant as a tested one (its files pinned in the entry): the same config, and no warning
            m = A.MODELS[KEY]
            entry = {**m, "quants": (*m["quants"], self.Q), "files_by_quant": {**m["files_by_quant"], self.Q: tuple(r.files)}}
            v = self.run_setup(Path(d2), [], self.bodies(), entry=entry,
                               tree=AssertionError("a verified quant asks Hugging Face nothing"))
            self.assertEqual(v.rc, 0)
            v.warn.assert_not_called()
            self.assertEqual(v.fetched, [])
            want = json.loads(json.dumps(self.config(Path(d2))).replace(d2, d1))
            self.assertEqual(got, want)
            self.assertEqual(got["env"]["STRATA_GLM_RAM_GB"], "89")
            self.assertIn(str(r.mdir / "pack"), got["args"])

    def test_again_without_the_network(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_setup(Path(d), [], self.bodies()).rc, 0)
            first = self.config(Path(d))
            cache = json.loads((Path(d) / "data" / "models" / A.MODELS[KEY]["repo"] / self.Q / H.CACHE).read_text())
            self.assertEqual((cache["revision"], cache["weights"]), (A.MODELS[KEY]["revision"], [0, 1]))
            r = self.run_setup(Path(d), ["--rewrite-config"], self.bodies(), tree=OSError("offline"), headers=False)
            self.assertEqual(r.rc, 0)
            self.assertEqual(r.fetched, [])
            self.assertIn("unverified (beta)", r.warn.call_args_list[0].args[0])
            self.assertEqual(self.config(Path(d)), first)
            # online again: the files are there and were checked - their headers are not read a second time
            r = self.run_setup(Path(d), [], self.bodies())
            self.assertEqual((r.rc, r.fetched), (0, []))

    def test_a_set_the_engine_cannot_run_is_refused_before_anything_else(self):
        with tempfile.TemporaryDirectory() as d:
            bad = self.bodies(ds41_tensors((ID["BF16"],) * 3), engram=ID["BF16"])
            with mock.patch.object(A.S, "fail", side_effect=SystemExit(1)) as fail:
                with self.assertRaises(SystemExit):
                    self.run_setup(Path(d), ["--download-model"], bad, on_disk=False)
            msg = fail.call_args.args[0]
            self.assertIn("has tensors this version of Abyss cannot run (7; nothing was downloaded)", msg)
            self.assertIn("BF16: no GPU expert kernel for this type", msg)
            self.assertIn("an Engram row is 512 bytes", msg)
            self.assertFalse((Path(d) / "data" / "models").exists())      # no folder, no cache, no download
            self.assertEqual(list(Path(d).glob("abyss-*.json")), [])

    def test_headers_that_cannot_be_read_stop_the_setup(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(A.S, "fail", side_effect=SystemExit(1)) as fail:
                with self.assertRaises(SystemExit):
                    self.run_setup(Path(d), ["--download-model"], self.bodies(), on_disk=False, headers=False)
            self.assertIn("cannot read the headers", fail.call_args.args[0])

    def test_a_pc_that_holds_little_of_it_is_told(self):
        with tempfile.TemporaryDirectory() as d:
            sets = {self.Q: [(f"{self.Q}/a-{i}.gguf", n, "a" * 64) for i, n in enumerate((6 * 10**6, 300 * 10**9, 200 * 10**9))]}
            found = {"files": sets[self.Q], "cached": {"files": sets[self.Q], "weights": [0, 1]}}
            mdir = Path(d) / "m"
            mdir.mkdir()
            for f in sets[self.Q]:
                (mdir / Path(f[0]).name).touch()
            with mock.patch.object(A.S, "ram_gb", return_value=123.0), mock.patch.object(A.S, "warn") as warn, \
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "say") as say:
                A.any_quant_step(Namespace(), A.MODELS[KEY], self.Q, found, [{"vram_gb": 32.0}], mdir)
            self.assertIn("(300 GB of weights + a 200 GB table read from the SSD", say.call_args_list[0].args[0])
            self.assertIn("this PC's VRAM + RAM (155 GB) hold 52% of the 300 GB of weights", warn.call_args_list[1].args[0])
            # the disk: a download that does not fit stops before it starts
            for f in sets[self.Q]:
                (mdir / Path(f[0]).name).unlink()
            heads = [H.read_header(lambda first, k, b=b: b[first:first + k]) for b in self.bodies()]
            with mock.patch.object(A.S, "ram_gb", return_value=512.0), mock.patch.object(A.S, "warn"), \
                    mock.patch.object(A.S, "ok"), mock.patch.object(A.S, "say"), \
                    mock.patch.object(H, "set_headers", return_value=heads), \
                    mock.patch.object(A.shutil, "disk_usage", return_value=Namespace(free=100 * 10**9)), \
                    mock.patch.object(A.S, "fail", side_effect=SystemExit(1)) as fail:
                with self.assertRaises(SystemExit):
                    A.any_quant_step(Namespace(), A.MODELS[KEY], self.Q, found, [{"vram_gb": 32.0}], mdir)
            self.assertIn("needs 500 GB", fail.call_args.args[0])

    def test_quant_list(self):
        m = A.MODELS[KEY]
        items = tree_items({"Q8_0": [b"a" * 10, b"b"], "UD-IQ1_M": [b"x"]}, extra=("mmproj-BF16.gguf",))
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", KEY, "--quant", "list"]), \
                mock.patch.object(H, "repo_tree", return_value=items) as rt, mock.patch.object(A.S, "say") as say, \
                mock.patch.object(A.S, "gpu_info", side_effect=AssertionError("the list needs no GPU")):
            self.assertEqual(A.main(), 0)
        rt.assert_called_once_with(m["repo"], m["revision"])
        out = "\n".join(c.args[0] for c in say.call_args_list)
        self.assertRegex(out, r"Q8_0 +0\.0 GB +2  unverified \(beta\)")
        self.assertRegex(out, r"UD-IQ1_M +0\.0 GB +1  verified")
        self.assertNotIn("mmproj", out)
        # a model without the flag: its tested quants, nothing asked of Hugging Face
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "v41", "--quant", "list"]), \
                mock.patch.object(H, "repo_tree", side_effect=AssertionError("no list")), mock.patch.object(A.S, "say") as say:
            self.assertEqual(A.main(), 0)
        self.assertEqual(say.call_args.args[0], "--model v41: --quant 132G, 139G (default 132G)")

    def test_a_name_the_repo_does_not_have(self):
        items = tree_items({"Q8_0": [b"a"]})
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", KEY, "--quant", "Q9_9"]), \
                mock.patch.object(H, "repo_tree", return_value=items), mock.patch("sys.stderr") as err:
            with self.assertRaises(SystemExit):
                A.main()
        self.assertIn("has Q8_0 (--quant list)", "".join(c.args[0] for c in err.write.call_args_list))
        # a model without the flag keeps its message and asks Hugging Face nothing
        with mock.patch.object(sys, "argv", ["abyss_setup.py", "--model", "v41", "--quant", "Q8_0"]), \
                mock.patch.object(H, "repo_tree", side_effect=AssertionError("no list")), mock.patch("sys.stderr") as err:
            with self.assertRaises(SystemExit):
                A.main()
        self.assertIn("--model v41 has the quants 132G, 139G", "".join(c.args[0] for c in err.write.call_args_list))


if __name__ == "__main__":
    unittest.main()
