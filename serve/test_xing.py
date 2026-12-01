"""serve/test_xing.py - XingChen-AGI Xing4.1-Preview: its template's thinking on / off through enable_thinking (the
generic path - no flag of its own), and the turn end <_end> (its EOS, id 1) as a stop, so the token's text does not
reach the answer - no GPU, no pack.

    python -m unittest serve.test_xing -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, effort_kwargs  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402

# a stand-in with the parts of Xing4.1-Preview's chat_template.jinja the server keys on: <_system> / <_user> / <_bot>
# turns, <_end> after an answer, and the generation prompt's '<think>\n' (thinking) or '</think>' (enable_thinking false)
SRC = ("{{- '<_system>' }}{%- for m in messages %}{%- if m.role == 'user' -%}<_user>{{ m.content }}"
       "{%- elif m.role == 'assistant' -%}<_bot></think>{{ m.content }}{{- '<_end>\\n' }}{%- endif -%}{%- endfor -%}"
       "{%- if add_generation_prompt -%}<_bot>{{- '</think>' if (enable_thinking is defined and not enable_thinking) "
       "else '<think>\\n' -}}{%- endif -%}")


class XingTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        p = Path(cls.dir.name) / "chat_template.jinja"
        p.write_text(SRC, encoding="utf-8")
        cls.t = ChatTemplate(p)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def render(self, **kw):
        return self.t.render([{"role": "user", "content": "hi"}], **kw)

    def test_no_model_flag(self):
        self.assertFalse(self.t.dsv4 or self.t.hy4 or self.t.ink or self.t.giga or self.t.gemma4 or self.t.ernie
                         or self.t.raon or self.t.ling or self.t.glm_effort)

    def test_thinking_on_off(self):
        self.assertEqual(self.render(), "<_system><_user>hi<_bot><think>\n")
        for level in ("low", "high", "max"):
            self.assertTrue(self.render(**effort_kwargs(level)).endswith("<_bot><think>\n"), level)
        for off in ("none", False):
            self.assertTrue(self.render(**effort_kwargs(off)).endswith("<_bot></think>"), off)

    def test_stops(self):
        class Tok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<_end>"]
        tok = Tok()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, self.t)
        end = tok.special_tokens["<_end>"]
        self.assertIn(end, svc.stop_ids)
        self.assertIn(end, svc.stop_order)   # (sent to the engine as stop_ids=)


if __name__ == "__main__":
    unittest.main()
