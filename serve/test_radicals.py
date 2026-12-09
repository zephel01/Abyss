"""serve/test_radicals.py - PDF text's Kangxi / CJK radicals folded into the ideographs (serve/radicals.py)."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from serve import radicals


class RadicalTests(unittest.TestCase):
    def test_fold_text(self):
        self.assertEqual(radicals.fold_text("お⼿数をおかけします。⼤通⻄8丁⽬ 12⽉7⽇"),
                         "お手数をおかけします。大通西8丁目 12月7日")
        self.assertEqual(radicals.fold_text("ＡＢＣ①ｶﾞ"), "ＡＢＣ①ｶﾞ")   # (nothing else changes: not NFKC)
        self.assertEqual(len(radicals.TABLE), 328)

    def test_fold_messages(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "⼊⼒"},
                                              {"type": "image_url", "image_url": {"url": "data:⼊"}}]},
                {"role": "assistant", "content": "⼤"}]
        out = radicals.fold_messages(msgs)
        self.assertEqual(out[0]["content"][0]["text"], "入力")
        self.assertEqual(out[0]["content"][1]["image_url"]["url"], "data:⼊")   # (not text: untouched)
        self.assertEqual(out[1]["content"], "大")
        self.assertEqual(msgs[0]["content"][0]["text"], "⼊⼒")             # (the input is not changed)
        with mock.patch.dict(os.environ, {"STRATA_FOLD_RADICALS": "0"}):
            self.assertIs(radicals.fold_messages(msgs), msgs)


if __name__ == "__main__":
    unittest.main()
