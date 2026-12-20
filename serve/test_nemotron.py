"""serve/test_nemotron.py - Nemotron-H / Cascade-3 (nemotron_h_moe): a ChatML template that writes no BOS, in a pack
whose tokenizer.json says add_bos_token (its GGUF's flag; llama.cpp starts the prompt with <s>) - the rendered prompt
starts with the BOS once, thinking on (<think> open) and off (<think></think>); a template that writes its own BOS, or
a pack that does not set the flag, is left as it was - no GPU, no engine, no model file.

    python -m unittest serve.test_nemotron -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate  # noqa: E402

CHATML = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n"
          "{% if enable_thinking is defined and enable_thinking is false %}<think></think>{% else %}<think>{% endif %}"
          "{% endif %}")
MS = [{"role": "user", "content": "Hi"}]


class AddBos(unittest.TestCase):
    def template(self, source: str, add_bos: bool) -> ChatTemplate:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "chat_template.jinja"
        p.write_text(source, encoding="utf-8")
        t = ChatTemplate(p, bos_token="<s>", eos_token="<|im_end|>")
        t.add_bos = add_bos
        return t

    def test_the_prompt_starts_with_the_bos(self):
        t = self.template(CHATML, True)
        self.assertEqual(t.render(MS), "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>")
        self.assertEqual(t.render(MS, enable_thinking=False),
                         "<s><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>")

    def test_a_template_that_writes_its_bos_gets_no_second_one(self):
        t = self.template("{{ bos_token }}" + CHATML, True)
        self.assertEqual(t.render(MS).count("<s>"), 1)

    def test_off_by_default(self):
        t = self.template(CHATML, False)
        self.assertTrue(t.render(MS).startswith("<|im_start|>user"))


if __name__ == "__main__":
    unittest.main()
