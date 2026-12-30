"""OpenBMB MiniCPM-o 5.5's chat template (the GGUF's, trimmed to its generation prompt): thinking is off unless
enable_thinking is true, so a request that names no level gets an answer that is content, not reasoning."""
import tempfile
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service

TEMPLATE = """{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\\n' }}
    {%- else %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
        {%- if use_tts_template is defined and use_tts_template %}{{- '<|tts_bos|>' }}{%- endif %}
    {%- endif %}
{%- endif %}"""
M = [{"role": "user", "content": "hi"}]


class MiniCPMoTemplate(unittest.TestCase):
    def setUp(self):
        p = Path(tempfile.mkdtemp()) / "chat_template.jinja"
        p.write_text(TEMPLATE, encoding="utf-8")
        self.t = ChatTemplate(p)

    def test_render(self):
        self.assertTrue(self.t.minicpmo)
        self.assertFalse(self.t.gemma4 or self.t.qwen4 or self.t.hymt)
        closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.assertTrue(self.t.render(M).endswith(closed))
        self.assertTrue(self.t.render(M, enable_thinking=False).endswith(closed))
        self.assertTrue(self.t.render(M, reasoning_effort="high").endswith("assistant\n<think>\n"))
        self.assertTrue(self.t.render(M, enable_thinking=True).endswith("assistant\n<think>\n"))

    def test_the_server_reads_the_default_as_content(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, self.t)

        def thinks(req):
            m, tools, kw = openai_to_messages(dict(req, messages=M))
            return svc.prepare(m, tools, kw)[1]
        self.assertFalse(thinks({}))
        self.assertFalse(thinks({"reasoning_effort": "none"}))
        self.assertFalse(thinks({"chat_template_kwargs": {"enable_thinking": False}}))
        self.assertTrue(thinks({"chat_template_kwargs": {"enable_thinking": True}}))
        self.assertTrue(thinks({"reasoning_effort": "low"}))


if __name__ == "__main__":
    unittest.main()
