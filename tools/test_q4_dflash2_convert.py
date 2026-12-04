"""tools/q4_dflash2_convert.py: Qwen4-35B-A3B's DFlash 2 drafter to the dflash GGUF.  The config check takes the
checkpoint's config.json (RadixArk/Qwen4-35B-A3B-Dflash2, written out below) and refuses the other DFlash 2 layouts;
a tiny BF16 folder in the checkpoint's tensor names converts to the names, shapes, types and keys the engine reads
(src/core/dflash2.cu), the vectors exact, the weights within Q8_0's step.  No model needed."""
from __future__ import annotations

import copy
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_io as G  # noqa: E402
import q4_dflash2_convert as C  # noqa: E402

# the checkpoint's config.json, the keys the converter reads (rev cb9d9b21)
REAL = {
    "architectures": ["DFlash2DraftModel"], "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5,
    "intermediate_size": 6144, "rms_norm_eps": 1e-06, "num_attention_heads": 16, "num_key_value_heads": 2,
    "head_dim": 128, "is_causal": True, "sliding_window": 2048, "partial_rotary_factor": 1.0,
    "use_gemma_norm": False, "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0},
    "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077,
                      "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
                      "output_multiplier": 1.0, "final_logit_softcapping": None},
}


def bf16(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()   # (round to nearest even)


def from_bf16(x: np.ndarray) -> np.ndarray:
    return (np.frombuffer(bf16(x), "<u2").astype(np.uint32) << 16).view(np.float32).reshape(x.shape)


def write_safetensors(path: Path, tensors: dict) -> None:
    hdr, blobs, off = {}, [], 0
    for k, v in tensors.items():
        b = bf16(v)
        hdr[k] = {"dtype": "BF16", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def tiny(E=64, F=128, NH=4, NKV=1, HD=32, V=96, R=32, L=2, seed=3):
    rng = np.random.default_rng(seed)
    r = lambda *s: rng.standard_normal(s).astype(np.float32) * 0.05  # noqa: E731
    t = {"fc.weight": r(E, 5 * E), "hidden_norm.weight": 1 + r(E), "norm.weight": 1 + r(E),
         "candidate_selector.hidden_projection.weight": r(R, E),
         "candidate_selector.predecessor_codebook": r(V, R), "candidate_selector.successor_codebook": r(V, R)}
    for i in range(L):
        p = "layers.%d." % i
        t.update({p + "self_attn.q_proj.weight": r(NH * HD, E), p + "self_attn.k_proj.weight": r(NKV * HD, E),
                  p + "self_attn.v_proj.weight": r(NKV * HD, E), p + "self_attn.o_proj.weight": r(E, NH * HD),
                  p + "self_attn.q_norm.weight": 1 + r(HD), p + "self_attn.k_norm.weight": 1 + r(HD),
                  p + "mlp.gate_proj.weight": r(F, E), p + "mlp.up_proj.weight": r(F, E),
                  p + "mlp.down_proj.weight": r(E, F), p + "input_layernorm.weight": 1 + r(E),
                  p + "post_attention_layernorm.weight": 1 + r(E),
                  p + "attention_conv.base_kernel": r(2, 2, E), p + "mlp_conv.base_kernel": r(2, 2, E),
                  p + "attention_conv.kernel_projection.weight": r(4 * E // 16, E),
                  p + "mlp_conv.kernel_projection.weight": r(4 * E // 16, E)})
    cfg = copy.deepcopy(REAL)
    cfg.update({"hidden_size": E, "intermediate_size": F, "num_attention_heads": NH, "num_key_value_heads": NKV,
                "head_dim": HD, "vocab_size": V, "num_hidden_layers": L})
    return t, cfg


class Check(unittest.TestCase):
    def test_real_config_passes(self):
        C.check(copy.deepcopy(REAL))
        self.assertEqual(C.rope_base(REAL), 1e7)

    def test_other_layouts_refused(self):
        for path, v in ((("num_attention_heads",), 32), (("num_key_value_heads",), 8), (("is_causal",), False),
                        (("hidden_size",), 2560), (("dflash_config", "target_layer_ids"), [5, 23, 41, 48]),
                        (("dflash_config", "final_logit_softcapping"), 30.0), (("dflash_config", "block_size"), 16),
                        (("architectures",), ["DFlashDraftModel"])):
            c = copy.deepcopy(REAL)
            d = c
            for k in path[:-1]:
                d = d[k]
            d[path[-1]] = v
            with self.assertRaises(SystemExit, msg=str(path)):
                C.check(c)


class Convert(unittest.TestCase):
    def test_tiny_folder(self):
        t, cfg = tiny()
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "hf"
            src.mkdir()
            write_safetensors(src / "model.safetensors", t)
            (src / "REVISION").write_text("rev cb9d9b21\n")
            out = Path(d) / "out.gguf"
            C.convert(src, out, cfg, 8)
            r = G.Reader(out)
            self.assertEqual(r.get("general.architecture"), "dflash")
            self.assertEqual(r.get("general.source.revision"), "cb9d9b21")
            self.assertEqual(r.get("dflash.target_arch"), "qwen4exp")
            self.assertEqual(list(r.get("dflash.target_layers")), [20, 24, 28, 32, 36])
            self.assertEqual(r.get("dflash.target_feature"), "layer_input")
            self.assertEqual(r.get("dflash.attention.causal"), True)
            self.assertEqual(r.get("dflash.attention.head_count"), 4)
            self.assertEqual(r.get("dflash.attention.head_count_kv"), 1)
            self.assertAlmostEqual(r.get("dflash.rope.freq_base"), 1e7)
            self.assertEqual(r.get("dflash.block_size"), 8)
            self.assertEqual(r.get("tokenizer.ggml.mask_token_id"), 248077)
            self.assertIsNone(r.get("dflash.final_logit_softcapping"))
            names = {x.name for x in r.tensors}
            self.assertEqual(len(names), 6 + 15 * 2)
            for n in ("fc.weight", "enc.output_norm.weight", "output_norm.weight", "selector_hidden.weight",
                      "selector_predecessor.weight", "selector_successor.weight", "blk.1.attn_q.weight",
                      "blk.1.attn_conv_proj.weight", "blk.1.ffn_conv_base", "blk.0.attn_k_norm.weight"):
                self.assertIn(n, names)
            q = r.by_name["blk.0.attn_q.weight"]
            self.assertEqual((q.type, list(q.shape)), (8, [64, 128]))   # (GGUF order: the row length first)
            cb = r.by_name["blk.0.attn_conv_base"]
            self.assertEqual((cb.type, list(cb.shape)), (0, [64, 2, 2]))
            np.testing.assert_array_equal(G.dequantize(cb.data, 0).reshape(2, 2, 64),
                                          from_bf16(t["layers.0.attention_conv.base_kernel"]))
            np.testing.assert_array_equal(G.dequantize(r.by_name["enc.output_norm.weight"].data, 0),
                                          from_bf16(t["hidden_norm.weight"]))
            for gname, hname in (("fc.weight", "fc.weight"),
                                 ("selector_successor.weight", "candidate_selector.successor_codebook"),
                                 ("blk.1.ffn_down.weight", "layers.1.mlp.down_proj.weight")):
                x = r.by_name[gname]
                self.assertEqual(x.type, 8)
                want = from_bf16(t[hname])
                got = G.dequantize(x.data, 8).reshape(want.shape)
                step = np.abs(want).reshape(-1, 32).max(axis=1, keepdims=True) / 127.0
                # (half a step, and the scale's FP16 rounding)
                tol = step * 0.5 + np.abs(want).reshape(-1, 32) * 1e-3 + 1e-7
                self.assertTrue(np.all(np.abs(got - want).reshape(-1, 32) <= tol), gname)


if __name__ == "__main__":
    unittest.main()
