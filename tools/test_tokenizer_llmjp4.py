"""llmjp4 (llm-jp-4.x): the Unigram segmentation on a small vocabulary, and - where the model's pack is there - against the
ids Hugging Face's tokenizers gives (0.23.3)."""
import json
import os
import pathlib
import unittest

import strata_tokenizer as st

SP = "\u2581"
PACK = pathlib.Path(os.environ.get("ABYSS_LLMJP4_TOKENIZER") or "/models/llm-jp/pack-q4")


def small():
    toks = ["<|unk|>", "<|start|>", "<|message|>"] + ["<0x%02X>" % i for i in range(256)]
    types = [3] * 3 + [6] * 256
    scores = [-1000.0] * 3 + [0.0] * 256
    for t, s in ((SP, -3.0), (SP + "a", -4.0), ("a", -5.0), ("b", -5.0), ("ab", -6.0), ("abc", -20.0), ("c", -5.0),
                 (SP + SP, -4.0)):
        toks.append(t)
        types.append(1)
        scores.append(s)
    return st.Tokenizer(toks, [], types, "llmjp4", {}, scores)


class Unigram(unittest.TestCase):
    def setUp(self):
        self.t = small()

    def pieces(self, text, **kw):
        return [self.t.tokens[i] for i in self.t.encode(text, **kw)]

    def test_best_score_wins(self):
        self.assertEqual(self.pieces("ab"), [SP, "ab"])             # -3 -6 over -4 -5: a tie, the first path found stays
        self.assertEqual(self.pieces("babc"), [SP, "b", "ab", "c"])   # (not the longest match, abc at -20)

    def test_bytes(self):
        self.assertEqual(self.pieces("a\n"), [SP + "a", "<0x0A>"])
        self.assertEqual(self.pieces("\u3042"), [SP, "<0xE3>", "<0x81>", "<0x82>"])

    def test_each_text_has_its_space(self):
        self.assertEqual(self.pieces("<|start|>a<|message|>b", parse_special=True), ["<|start|>", SP + "a", "<|message|>", SP, "b"])
        for s in ("<|start|>a<|message|>b", "a  b", " a", "  a b\n", ""):
            self.assertEqual(self.t.decode(self.t.encode(s, parse_special=True)), s)

    def test_typed_markers_are_text(self):
        self.assertNotIn("<0x0A>", self.pieces("<0x0A>"))
        self.assertNotIn("<|start|>", self.pieces("<|start|>"))
        self.assertEqual(self.t.decode(self.t.encode("<|start|><0x0A>")), "<|start|><0x0A>")

    def test_needs_scores(self):
        with self.assertRaises(ValueError):
            st.Tokenizer(["a"], [], [1], "llmjp4")


@unittest.skipUnless((PACK / "tokenizer" / "scores.json").exists(), "the llm-jp-4.2 pack is not here")
class Pack(unittest.TestCase):
    def test_reference_ids(self):
        t = st.Tokenizer.from_dir(PACK / "tokenizer")
        for text, ids in json.loads((pathlib.Path(__file__).parent / "fixtures" / "llmjp4_tokens.json").read_text(encoding="utf-8")):
            self.assertEqual(t.encode(text, parse_special=True), ids, text)


if __name__ == "__main__":
    unittest.main()
