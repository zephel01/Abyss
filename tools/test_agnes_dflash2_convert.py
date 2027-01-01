"""tools/agnes_dflash2_convert.py: Agnes-3.1-Pro's DFlash 2 drafter to the engine's GGUF, on a tiny checkpoint."""
import copy
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agnes_dflash2_convert as C  # noqa: E402
import gguf_io as gio  # noqa: E402
from test_q4_dflash2_convert import from_bf16, tiny, write_safetensors  # noqa: E402

# the checkpoint's config.json, the keys the converter reads (rev 192efa07)
REAL = {
    "architectures": ["DFlash2DraftModel"], "hidden_size": 2560, "vocab_size": 248320, "num_hidden_layers": 5,
    "num_target_layers": 56, "intermediate_size": 7680, "rms_norm_eps": 1e-06, "num_attention_heads": 32,
    "num_key_value_heads": 8, "head_dim": 128, "is_causal": False, "sliding_window": 2048,
    "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
    "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248077,
                      "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [5, 15, 33, 43, 53], "stream_mean": 1},
}


class Check(unittest.TestCase):
    def test_the_real_config_passes(self):
        C.check(copy.deepcopy(REAL))

    def test_another_drafter_is_refused(self):
        for key, v in (("target_layer_ids", [5, 15, 25, 35, 45]), ("stream_mean", 0)):   # (Flash-Next's own taps)
            cfg = copy.deepcopy(REAL)
            cfg["dflash_config"][key] = v
            with self.assertRaises(SystemExit):
                C.check(cfg)
        with self.assertRaises(SystemExit):
            C.check({**copy.deepcopy(REAL), "is_causal": True})


class Convert(unittest.TestCase):
    def test_the_keys_and_the_tensors(self):
        t, small = tiny()
        cfg = {**copy.deepcopy(REAL), **{k: small[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                         "num_key_value_heads", "head_dim", "vocab_size", "num_hidden_layers")}}
        with tempfile.TemporaryDirectory() as d:
            write_safetensors(Path(d) / "model.safetensors", t)
            out = Path(d) / "o.gguf"
            C.convert(Path(d), out, cfg, 30)
            r = gio.Reader(out)
            self.assertEqual(list(r.get("dflash.target_layers")), [6, 16, 34, 44, 54])   # (the layers the taps enter)
            self.assertEqual(r.get("dflash.target_feature"), "stream_mean")
            self.assertEqual((r.get("dflash.attention.causal"), r.get("dflash.rope.freq_base")), (False, 10000.0))
            self.assertEqual(r.get("tokenizer.ggml.mask_token_id"), 248077)
            self.assertEqual(len(r.tensors), len(t))
            np.testing.assert_array_equal(gio.dequantize(r.by_name["enc.output_norm.weight"].data, 0),
                                          from_bf16(t["hidden_norm.weight"]))
            self.assertEqual(r.by_name["fc.weight"].type, 30)


if __name__ == "__main__":
    unittest.main()
