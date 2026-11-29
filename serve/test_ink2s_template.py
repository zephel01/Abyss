"""serve/test_ink2s_template.py - Inkling 2 Small's chat template (llama.cpp PR #32187's, peasantsmith's GGUF): the
server takes it for an Inkling template (the effort levels by name) and hands it its tools in OpenAI's form, the only
one it reads; the think_skip= key for its answers without reasoning - no GPU, no pack.

    python -m unittest serve.test_ink2s_template -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import StrataEngine  # noqa: E402

# a stand-in with the parts of the Small's template the server keys on: its effort_text macro (named levels, a
# boolean refused) and its tool declarations, which need {"function": {...}}
SRC = ("{%- macro effort_text(effort) -%}{%- set named = {'none': 0.0, 'high': 0.9} -%}"
       "{%- if effort is sameas true or effort is sameas false -%}"
       "{{- raise_exception('Inkling reasoning_effort must not be a boolean') -}}{%- endif -%}"
       "{{- named[effort] if effort is string else effort -}}{%- endmacro -%}"
       "{%- if tools is defined and tools -%}{%- for tool in tools -%}{%- set function = tool.get('function') -%}"
       "{%- if function is not mapping -%}{{- raise_exception('Tool declarations require a function object') -}}"
       "{%- endif -%}{{- '[tool ' + function.name + ']' -}}{%- endfor -%}{%- endif -%}"
       "{{- 'Thinking effort level: ' + (effort_text(reasoning_effort if reasoning_effort is defined and "
       "reasoning_effort is not none else 0.9) | string) -}}"
       "{%- for m in messages %}{{- '<|message_' + m.role + '|>' + m.content + '<|end_message|>' }}{%- endfor %}")
TOOLS = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}}, "required": ["city"]}}]


class Ink2SmallTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.TemporaryDirectory()
        p = Path(cls.d.name) / "chat_template.jinja"
        p.write_text(SRC, encoding="utf-8")
        cls.t = ChatTemplate(p)

    @classmethod
    def tearDownClass(cls):
        cls.d.cleanup()

    def test_taken_for_inkling(self):
        self.assertTrue(self.t.ink)

    def test_flat_tools_reach_it_in_openai_form(self):
        s = self.t.render([{"role": "user", "content": "hi"}], tools=TOOLS)
        self.assertIn("[tool get_weather]", s)
        s = self.t.render([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": TOOLS[0]}])
        self.assertIn("[tool get_weather]", s)

    def test_thinking_off_is_effort_none(self):
        s = self.t.render([{"role": "user", "content": "hi"}], enable_thinking=False)
        self.assertIn("Thinking effort level: 0.0", s)
        self.assertIn("Thinking effort level: 0.9", self.t.render([{"role": "user", "content": "hi"}]))


class ThinkSkipKey(unittest.TestCase):
    """At effort 0 the Small answers at once (<|message_model|><|content_text|>, no thinking message): the engine is
    told which tokens start an answer with no reasoning (think_skip=), so its end guard and thinking budget leave it be."""

    def test_sent_with_an_open_reasoning_block(self):
        k = StrataEngine.sampling_keys({"temperature": 0, "_think_end": 200005, "_think_skip": [200004, 200010]}).split()
        self.assertIn("think_skip=200004,200010", k)

    def test_not_sent_without_one(self):
        self.assertNotIn("think_skip", StrataEngine.sampling_keys({"temperature": 0, "_think_skip": [200004]}))


if __name__ == "__main__":
    unittest.main()
