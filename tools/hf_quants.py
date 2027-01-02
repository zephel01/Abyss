#!/usr/bin/env python3
"""Every quant of a model's Hugging Face repo for the setup (a model entry with "any_quant": tools/abyss_setup.py).

  --quant list      the repo's GGUF sets at the entry's pinned commit: size, shards, verified or not
  --quant <name>    any of them: the files' names, sizes and SHA-256 come from the repo's file list at that commit, so
                    the download and its checks are the pinned entries' own

Before anything is downloaded the set's headers are read over HTTP range requests (a few MB a set, the tensor
directories only) and every tensor's type is checked against what the engine and tools/iq_pack.py take for the
architecture - the tables below, which tools/test_hf_quants.py checks against the C++ and the packer's lists.  A set
outside them is refused with the tensors named, before 100+ GB is on the disk.

Requests go to huggingface.co's public API without a token: the file list of a public repo and byte ranges of its
files.  Standard library only (the setup imports it before its Python packages are installed).

  python tools/hf_quants.py --model v41-1214-ud            the list, and each set's types (headers only)
"""
from __future__ import annotations

import json
import re
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_remote_types import TYPE_NAMES  # noqa: E402

API_TREE = "https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true"
RESOLVE = "https://huggingface.co/{repo}/resolve/{rev}/{path}"
HEADERS = {"User-Agent": "abyss-setup"}     # no token: the public API of a public repo
HEADER_MAX = 64 << 20                       # a header longer than this is not one (shard 1 with its tokenizer: ~6 MB)
CACHE = ".abyss-quant.json"                 # beside the files: the checked file list, for a run without the network

# ---- the engine's type lists (ggml type ids).  tools/test_hf_quants.py reads each from its source ----
# src/kernels/cuda/glm_fast.cu moe_supported: the routed experts' GPU kernels (gate / up / down)
MOE_TYPES = frozenset({10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 7, 6, 8, 42, 40, 2, 41})
# glm_fast.cu GLMF_GU_PAIRS: a layer whose gate and up differ in type
GU_PAIRS = frozenset({(16, 17), (17, 16), (16, 22), (22, 16), (17, 22), (22, 17), (18, 21), (21, 18), (19, 29),
                      (29, 19), (12, 14), (14, 12), (21, 12), (12, 21),
                      (21, 23), (23, 21), (13, 14), (14, 13), (23, 13), (13, 23), (23, 14), (14, 23),
                      (22, 21), (21, 22), (19, 17), (17, 19), (29, 17), (17, 29),
                      (16, 29), (29, 16), (10, 29), (29, 10), (10, 16), (16, 10), (10, 11), (11, 10), (11, 12), (12, 11),
                      (12, 13), (13, 12), (11, 13), (13, 11), (10, 23), (23, 10), (11, 23), (23, 11), (12, 23), (23, 12),
                      (42, 23), (23, 42), (10, 42), (42, 10)})
# glm_fast.cu mv_type_ok: the dense matrices' quantized GEMV (F32 and BF16 too; EXL3 is not a GGUF type)
MV_TYPES = frozenset({0, 30, 12, 13, 14, 8, 16, 18, 19, 23, 10, 11, 17, 22, 21, 29, 20, 7, 42, 2, 3, 143})
# src/kernels/cpu/own_dot.cpp own_vec_dot_type: the CPU lane (the experts in RAM) - type -> its activation format;
# a layer's gate and up must share one
CPU_ACT = {2: 8, 6: 8, 8: 8, 20: 8, 39: 8, 40: 8, 41: 8, 42: 8, 3: 9, 7: 9, 10: 15, 11: 15, 12: 15, 13: 15, 14: 15, 16: 15,
           17: 15, 18: 15, 19: 15, 21: 15, 22: 15, 23: 15, 29: 15}
# src/prefill/moe_mmq.cu supported: the prompt's batched expert kernels (a type outside runs, expert by expert: slower)
MMQ_TYPES = frozenset({42, 16, 17, 22, 18, 21, 20, 23, 8, 2, 3, 6, 19, 10, 11, 12, 13, 14, 39, 40})
# src/kernels/qtypes.cpp: the types with a row dequantizer (to_float) -> (values a block, bytes a block)
ROW_TYPES = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
             10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
             16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
             23: (256, 136), 29: (256, 56), 35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18),
             143: (128, 28)}
# tools/gguf_io.py dequantize: what the packer converts to BF16 / F32 without llama.cpp
PY_DEQUANT = frozenset({0, 1, 30, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 39, 20, 23, 34, 143})
FLOAT = frozenset({0, 1, 30})
INTEGER = frozenset({24, 25, 26, 27})

# ---- deepseek41 (DeepSeek V4.1 Flash): tools/iq_pack.py's lists and src/core/dsv41_fast_path.cu's slots ----
ENGRAM_DIM, ENGRAM_ROW_MAX = 256, 272          # dsv41_fast_path.cu kEngDim / kEngRowMax
DS41_NOT_IN_PACK = frozenset({"engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight",
                              "engram_token_map.weight"})
DS41_NOT_IN_PACK_SUFFIX = ("exp_probs_b_vl.bias",)
DS41_ENGRAM = ("per_layer_token_embd.weight", "engram_embd.weight")     # the tables: read from the GGUF row by row
DS41_ANY_TO_BF16 = ("indexer.attn_k.weight",)                           # the packer dequantizes them at any type
DS41_ANY_TO_F32 = ("indexer.proj.weight",)
DS41_F16_TO_BF16 = ("ffn_gate_inp.weight", "attn_compressor_kv.weight", "attn_compressor_gate.weight",
                    "indexer_compressor_kv.weight", "indexer_compressor_gate.weight", "indexer.attn_q_b.weight",
                    "indexer.attn_k.weight", "engram_kv.weight", "engram_wkv.weight")
DS41_NATIVE_OK = (
    "attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight", "attn_output_a.weight", "attn_output_b.weight",
    "attn_compressor_kv.weight", "attn_compressor_gate.weight",
    "indexer.attn_q_b.weight", "indexer_compressor_kv.weight", "indexer_compressor_gate.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "ffn_gate_tid2eid.weight",
    "token_embd.weight", "output.weight",
    "memt_in.weight", "memt_q_up.weight", "memt_k_up.weight", "memt_v_up.weight", "memt_b_up.weight",
    "memt_w_up.weight", "memt_f_down.weight", "memt_g_down.weight",
    "engram_wkv.weight", "engram_kv.weight")
# dsv41_fast_path.cu's q(): a quantized slot the GEMV serves, or BF16 (F32 is not taken there)
DS41_Q_SLOTS = ("attn_q_a.weight", "attn_q_b.weight", "attn_kv.weight", "attn_output_a.weight", "attn_output_b.weight",
                "attn_compressor_kv.weight", "attn_compressor_gate.weight", "indexer.attn_k.weight",
                "indexer.attn_q_b.weight", "engram_wkv.weight", "engram_kv.weight")
_EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
ARCHS = ("deepseek41",)


def tname(t: int) -> str:
    return TYPE_NAMES.get(t, {15: "Q8_K", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 34: "TQ1_0",
                              35: "TQ2_0", 43: "F8_E4M3", 143: "PTQ1_0"}.get(t, "type %d" % t))


# ---------------------------------------------------------------- the repo's file list

def _open(url: str, first: int | None = None, last: int | None = None):
    h = dict(HEADERS)
    if first is not None:
        h["Range"] = "bytes=%d-%d" % (first, last)
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)


def repo_tree(repo: str, rev: str) -> list[dict]:
    """Every entry of the repo at `rev` (Hugging Face's tree API; its pages followed)."""
    url = API_TREE.format(repo=repo, rev=urllib.parse.quote(rev, safe=""))
    out = []
    for _ in range(200):
        with _open(url) as r:
            out += json.load(r)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        if not m:
            return out
        url = m.group(1)
    raise OSError("the file list of %s does not end" % repo)


def quant_pattern(prefix_tmpl: str):
    """The file names of a quant's set from the entry's "prefix_tmpl" ("Name-{q}-": Name-<q>-00001-of-0000N.gguf;
    "Name-{q}.": Name-<q>.gguf)."""
    head, _, tail = prefix_tmpl.partition("{q}")
    return re.compile(re.escape(head) + r"(?P<q>[A-Za-z0-9_.+-]+?)" + re.escape(tail) +
                      r"(?:(?P<i>\d{5})-of-(?P<n>\d{5})\.)?gguf$")


def group_quants(items, prefix_tmpl: str, folder: str | None = None) -> dict[str, list[tuple[str, int, str]]]:
    """{quant: [(path, size, sha256), ...]} of the repo's whole GGUF sets: the files named by the entry's prefix_tmpl,
    in the quant's folder (`folder` None) or in `folder` ("" the top level).  A set with a shard missing, a file
    without a SHA-256, another model's files (a drafter, the mmproj, an imatrix) are not quants."""
    pat = quant_pattern(prefix_tmpl)
    sets: dict[str, dict] = {}
    for it in items:
        if it.get("type") != "file":
            continue
        d, _, base = it["path"].rpartition("/")
        m = pat.match(base)
        sha = (it.get("lfs") or {}).get("oid", "")
        if not m or d != (m["q"] if folder is None else folder.strip("/")) or len(sha) != 64:
            continue
        s = sets.setdefault(m["q"], {"n": int(m["n"] or 1), "files": {}})
        if int(m["n"] or 1) != s["n"]:
            s["n"] = -1
        s["files"][int(m["i"] or 1)] = (it["path"], int(it["size"]), sha)
    return {q: [s["files"][i] for i in range(1, s["n"] + 1)] for q, s in sorted(sets.items())
            if s["n"] > 0 and sorted(s["files"]) == list(range(1, s["n"] + 1))}


def entry_quants(model: dict) -> dict[str, list[tuple[str, int, str]]]:
    """The quants of a model entry's repo at its pinned commit."""
    return group_quants(repo_tree(model["repo"], model["revision"]), model["prefix_tmpl"], model.get("folder"))


def list_lines(model: dict, sets: dict) -> list[str]:
    known = model.get("files_by_quant") or {}
    lines = ["%-14s %9s %7s  %s" % ("quant", "size", "shards", "")]
    for q, files in sets.items():
        mark = "verified" if q in known else "unverified (beta)"
        if q in known and [tuple(f) for f in known[q]] != [tuple(f) for f in files]:
            mark = "verified - the repo's files differ from the pinned ones (setup takes the pinned ones)"
        lines.append("%-14s %6.1f GB %7d  %s%s" % (q, sum(f[1] for f in files) / 1e9, len(files), mark,
                                                  "  (default)" if q == model.get("quant") else ""))
    return lines


# ---------------------------------------------------------------- GGUF headers

class _Reader:
    """Sequential reads over fetch(first, n) -> bytes, asked for in growing pieces (64 KB, doubling to 4 MB)."""

    def __init__(self, fetch, limit=HEADER_MAX):
        self.fetch, self.buf, self.pos, self.step, self.limit = fetch, b"", 0, 64 << 10, limit

    def take(self, n):
        while self.pos + n > len(self.buf):
            want = max(self.step, self.pos + n - len(self.buf))
            if len(self.buf) + want > self.limit:
                raise ValueError("not a GGUF header (it runs past %d MB)" % (self.limit >> 20))
            more = self.fetch(len(self.buf), want)
            if not more:
                raise ValueError("the GGUF header runs past the end of the file")
            self.buf += more
            self.step = min(self.step * 2, 4 << 20)
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def num(self, f):
        return struct.unpack("<" + f, self.take(struct.calcsize(f)))[0]

    def string(self):
        n = self.num("Q")
        if n > 1 << 24:
            raise ValueError("not a GGUF header (a %d-byte string)" % n)
        return self.take(n)


_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _value(r, t):
    if t == 8:
        return r.string().decode("utf-8", "replace")
    if t == 9:   # an array: its length (a tokenizer's 150,000 strings are read past, not kept)
        at, n = r.num("I"), r.num("Q")
        if at == 8:
            for _ in range(n):
                r.string()
        elif at in _SCALAR:
            r.take(struct.calcsize(_SCALAR[at]) * n)
        else:
            raise ValueError("not a GGUF header (array type %d)" % at)
        return n
    if t not in _SCALAR:
        raise ValueError("not a GGUF header (value type %d)" % t)
    return r.num(_SCALAR[t])


def read_header(fetch) -> dict:
    """{"kv": {key: value (an array: its length)}, "tensors": {name: (ggml type id, dims)}, "bytes": bytes read}
    of one GGUF file, from fetch(first, n) -> bytes."""
    r = _Reader(fetch)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    r.num("I")
    n_tensors, n_kv = r.num("Q"), r.num("Q")
    if n_tensors > 1 << 20 or n_kv > 1 << 20:
        raise ValueError("not a GGUF header (%d tensors, %d keys)" % (n_tensors, n_kv))
    kv = {}
    for _ in range(n_kv):
        k = r.string().decode("utf-8", "replace")
        kv[k] = _value(r, r.num("I"))
    tensors = {}
    for _ in range(n_tensors):
        name = r.string().decode("utf-8", "replace")
        dims = [r.num("Q") for _ in range(r.num("I"))]
        tensors[name] = (r.num("I"), dims)
        r.num("Q")
    return {"kv": kv, "tensors": tensors, "bytes": len(r.buf)}


def remote_fetch(repo: str, rev: str, path: str, size: int):
    """fetch(first, n) over range requests of one file of the repo; never reads more than it asked for (a server that
    ignores the range must not start a 50 GB download)."""
    url = RESOLVE.format(repo=repo, rev=urllib.parse.quote(rev, safe=""), path=urllib.parse.quote(path))

    def fetch(first, n):
        n = min(n, size - first)
        if n <= 0:
            return b""
        with _open(url, first, first + n - 1) as r:
            if first and r.status != 206:
                raise OSError("the server did not answer the byte range of %s" % path)
            return r.read(n)
    return fetch


def set_headers(repo: str, rev: str, files) -> list[dict]:
    """Each shard's header (read_header) of a set; "bytes" is what it took off the network."""
    return [read_header(remote_fetch(repo, rev, p, size)) for p, size, _ in files]


# ---------------------------------------------------------------- the type check

def _engram_only(tensors: dict) -> bool:
    return bool(tensors) and all(n.endswith(DS41_ENGRAM) for n in tensors)


def check_deepseek41(tensors: dict) -> list[tuple[str, str, str]]:
    """[(tensor, type, why)] for every tensor of a deepseek41 set that the packer (tools/iq_pack.py --compat-bf16) or
    the engine (src/core/dsv41_fast_path.cu, glm_fast.cu, the CPU lane) does not take.  Empty: the set's types run."""
    bad = []
    layers: dict[int, dict] = {}
    for name, (t, dims) in tensors.items():
        tn = tname(t)
        m = _EXPERT.match(name)
        if m:
            layers.setdefault(int(m.group(1)), {})[m.group(2)] = t
            if t not in MOE_TYPES:
                bad.append((name, tn, "no GPU expert kernel for this type (glm_fast.cu moe_supported)"))
            elif t not in CPU_ACT:
                bad.append((name, tn, "no CPU dot product for this type (the experts in RAM)"))
            continue
        if name in DS41_NOT_IN_PACK or name.endswith(DS41_NOT_IN_PACK_SUFFIX):
            continue
        if name.endswith(DS41_ENGRAM):
            if t == 43 and name.endswith("per_layer_token_embd.weight") and dims[:1] == [ENGRAM_DIM]:
                continue        # MXFP8 candidate: iq_pack.py requires the exact single-file 264-byte layout
            blk, size = ROW_TYPES.get(t, (0, 0))
            row = ENGRAM_DIM // blk * size if blk and ENGRAM_DIM % blk == 0 else 0
            if t == 24 and dims[:1] == [264]:
                continue        # (the FP8 rows of 264 bytes: the antirez / Strata layout)
            if not dims or dims[0] != ENGRAM_DIM or not row:
                bad.append((name, tn, "the Engram table is not rows of %d values in a type with a row decoder"
                            % ENGRAM_DIM))
            elif row > ENGRAM_ROW_MAX:
                bad.append((name, tn, "an Engram row is %d bytes; the engine reads rows of up to %d (Q8_0)"
                            % (row, ENGRAM_ROW_MAX)))
            continue
        if not name.startswith("blk.") and not name.endswith(DS41_NATIVE_OK) and t not in FLOAT:
            bad.append((name, tn, "quantized, and not a tensor the engine serves quantized"))
            continue
        any_conv = name.startswith("blk.") and name.endswith(DS41_ANY_TO_BF16 + DS41_ANY_TO_F32)
        if any_conv:
            if t not in PY_DEQUANT:
                bad.append((name, tn, "the pack converts this tensor to BF16 / F32 and has no decoder for the type"))
            continue
        if t in FLOAT:
            if name.startswith("blk.") and name.endswith(DS41_Q_SLOTS) and not (
                    t == 30 or (t == 1 and name.endswith(DS41_F16_TO_BF16))):
                bad.append((name, tn, "the engine takes this projection quantized or as BF16"))
            continue
        if not name.endswith(DS41_NATIVE_OK):
            bad.append((name, tn, "quantized, and not a tensor the engine serves quantized (iq_pack.py refuses it)"))
        elif t in INTEGER:
            if not name.endswith("ffn_gate_tid2eid.weight"):
                bad.append((name, tn, "an integer tensor where weights are expected"))
        elif name == "token_embd.weight":
            if t not in ROW_TYPES:
                bad.append((name, tn, "no row decoder for the embedding's type"))
        elif t not in MV_TYPES:
            bad.append((name, tn, "no quantized GEMV for this type (glm_fast.cu mv_supported)"))
    for il, r in sorted(layers.items()):
        P = "blk.%d.ffn_" % il
        if set(r) != {"gate", "up", "down"}:
            bad.append((P + "*_exps.weight", "-", "the layer's experts are not gate + up + down"))
            continue
        g, u = r["gate"], r["up"]
        if g != u and g in MOE_TYPES and u in MOE_TYPES:
            if (g, u) not in GU_PAIRS:
                bad.append((P + "gate_exps / up_exps", tname(g) + " + " + tname(u),
                            "no GPU kernel for this gate / up pair (glm_fast.cu GLMF_GU_PAIRS)"))
            elif CPU_ACT.get(g) != CPU_ACT.get(u):
                bad.append((P + "gate_exps / up_exps", tname(g) + " + " + tname(u),
                            "gate and up take different activation formats on the CPU lane"))
    return bad


CHECKS = {"deepseek41": check_deepseek41}


def check_set(arch: str, n_files: int, headers: list[dict]) -> dict:
    """A set's headers against the architecture's rules: {"problems": [(tensor, type, why)], "types": {role: [type
    names]}, "notes": [...], "weights": the indexes of the shards that hold weights (not only the Engram table),
    "bytes": read}."""
    kv = headers[0]["kv"] if headers else {}
    tensors, problems = {}, []
    for h in headers:
        dup = set(h["tensors"]) & set(tensors)
        if dup:
            problems.append((sorted(dup)[0], "-", "the tensor is in two shards"))
        tensors.update(h["tensors"])
    got = kv.get("general.architecture")
    if got != arch:
        problems.append(("general.architecture", str(got), "the setup's model is %s" % arch))
    split = kv.get("split.count", 1 if n_files == 1 else None)
    if split != n_files:
        problems.append(("split.count", str(split), "the repo has %d file%s of this set"
                         % (n_files, "" if n_files == 1 else "s")))
    n_decl = kv.get("split.tensors.count")
    if isinstance(n_decl, int) and n_decl != len(tensors):
        problems.append(("split.tensors.count", str(n_decl), "the shards' headers name %d tensors" % len(tensors)))
    if not tensors:
        problems.append(("(tensors)", "-", "the headers name no tensors"))
    if got == arch and arch in CHECKS:
        problems += CHECKS[arch](tensors)
    types: dict[str, set] = {}
    for name, (t, _) in tensors.items():
        m = _EXPERT.match(name)
        role = "experts" if m else "Engram table" if name.endswith(DS41_ENGRAM) else \
            "token_embd" if name == "token_embd.weight" else "output" if name == "output.weight" else \
            None if t in FLOAT or t in INTEGER else "dense"
        if role:
            types.setdefault(role, set()).add(t)
    notes = []
    slow = sorted(tname(t) for t in types.get("experts", ()) if t in MOE_TYPES and t not in MMQ_TYPES)
    if slow:
        notes.append("the %s experts have no batched prompt kernel: prompts are read expert by expert (slower)"
                     % " / ".join(slow))
    return {"problems": problems, "types": {k: sorted(tname(t) for t in v) for k, v in types.items()},
            "notes": notes, "weights": [i for i, h in enumerate(headers) if not _engram_only(h["tensors"])],
            "bytes": sum(h["bytes"] for h in headers)}


def problem_lines(problems, limit: int = 12) -> list[str]:
    """The problems by (type, why): the count and the first tensors of each."""
    groups: dict[tuple, list] = {}
    for name, tn, why in problems:
        groups.setdefault((tn, why), []).append(name)
    out = []
    for (tn, why), names in list(groups.items())[:limit]:
        more = " (+%d more)" % (len(names) - 2) if len(names) > 2 else ""
        out.append("%s: %s - %s%s" % (tn, why, ", ".join(names[:2]), more))
    if len(groups) > limit:
        out.append("... and %d more kinds" % (len(groups) - limit))
    return out


def types_line(types: dict) -> str:
    return "; ".join("%s %s" % (k, " / ".join(v)) for k, v in sorted(types.items()))


# ---------------------------------------------------------------- the checked list beside the files

def save_cache(mdir: Path, rev: str, quant: str, files, weights) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / CACHE).write_text(json.dumps({"revision": rev, "quant": quant, "files": [list(f) for f in files],
                                          "weights": list(weights)}, indent=1) + "\n", encoding="utf-8")


def load_cache(mdir: Path, rev: str, quant: str) -> dict | None:
    try:
        c = json.loads((mdir / CACHE).read_text(encoding="utf-8"))
        if c.get("revision") == rev and c.get("quant") == quant and c.get("files"):
            return {"files": [(str(p), int(n), str(h)) for p, n, h in c["files"]], "weights": list(c.get("weights", []))}
    except (OSError, ValueError, TypeError):
        pass
    return None


def main() -> int:
    import argparse
    import abyss_setup as A
    ap = argparse.ArgumentParser(description="The quants of an any_quant model's repo and each set's tensor types "
                                             "(headers only: nothing is downloaded)")
    ap.add_argument("--model", required=True, choices=[k for k, m in A.MODELS.items() if m.get("any_quant")])
    ap.add_argument("quants", nargs="*", help="the sets to check (default: all)")
    a = ap.parse_args()
    model = A.MODELS[a.model]
    sets = entry_quants(model)
    print("\n".join(list_lines(model, sets)))
    rc = 0
    for q in a.quants or sets:
        if q not in sets:
            print("%s: not in the repo" % q)
            rc = 1
            continue
        rep = check_set(model["any_quant"], len(sets[q]), set_headers(model["repo"], model["revision"], sets[q]))
        w = sum(sets[q][i][1] for i in rep["weights"]) / 1e9
        print("\n%s: %s (%d shards, %.1f GB; weights %.1f GB; %.1f MB of headers read)"
              % (q, "REFUSED" if rep["problems"] else "ok", len(sets[q]), sum(f[1] for f in sets[q]) / 1e9, w,
                 rep["bytes"] / 1e6))
        print("  " + types_line(rep["types"]))
        for line in problem_lines(rep["problems"]) + rep["notes"]:
            print("  - " + line)
        rc = rc or (1 if rep["problems"] else 0)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
