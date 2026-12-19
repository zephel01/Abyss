"""tekken-num3 (Mistral 5 NemoChonk): the pre-tokenizer's splits, checked without the model's vocabulary."""
import unittest

import regex

import strata_tokenizer as st


class TekkenNum3(unittest.TestCase):
    def split(self, text):
        return [m.group(0) for m in regex.finditer(st.TEKKEN_NUM3_PATTERNS[0], text)]

    def test_numbers_right_aligned(self):
        self.assertEqual(self.split("1234567"), ["1", "234", "567"])
        self.assertEqual(self.split("12"), ["12"])
        self.assertEqual(self.split("1000000"), ["1", "000", "000"])

    def test_cased_runs(self):
        self.assertEqual(self.split("HTTPServer"), ["HTTPServer"])
        self.assertEqual(self.split("CamelCase word"), ["Camel", "Case", " word"])

    def test_newlines_and_spaces(self):
        self.assertEqual(self.split("a  \n\nb"), ["a", "  \n\n", "b"])

    def test_known_scheme(self):
        with self.assertRaises(ValueError):
            st.Tokenizer(["a"], [], pre="tekken-num4")


if __name__ == "__main__":
    unittest.main()
