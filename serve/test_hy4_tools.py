"""Tencent Hy4-flash / Hy4.1-flash tool calls: GLM's form in tags of their own (<tool_call:opensource> .., one token
each) come out as calls, a required call opens in the template's spelling, and the same text typed out stays text."""
import json
import tempfile
import threading
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service

K = ":opensource"
TAGS = [f"<{s}{t}{K}>" for t in ("think", "tool_calls", "tool_call", "arg_key", "arg_value") for s in ("", "/")]
TEMPLATE = """{%- set HYTK = ':opensource' %}
{%- set toolcall_begin_token = '<tool_call{}>'.format(HYTK) %}{%- set argkey_begin_token = '<arg_key{}>'.format(HYTK) %}
{%- set think_begin_token = '<think{}>'.format(HYTK) %}
{%- if not reasoning_effort is defined or reasoning_effort not in ['high', 'max', 'no_think'] %}
    {%- set reasoning_effort = 'high' %}
{%- endif %}
{{- '<reasoning_mode>' + reasoning_effort }}
{%- for message in messages %}{{- '<user>' + message['content'] }}{%- endfor %}
{%- if add_generation_prompt %}{{- '<assistant>' + think_begin_token }}
{%- if reasoning_effort == 'no_think' %}{{- '</think:opensource>' }}{%- endif %}{%- endif %}"""
TOOL = {"name": "get_weather", "description": "", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}


def call(name, **args):
    return (f"<tool_call{K}>{name}" + "".join(f"<arg_key{K}>{k}</arg_key{K}><arg_value{K}>{v}</arg_value{K}>"
                                             for k, v in args.items()) + f"</tool_call{K}>")


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + TAGS


class Hy4Tools(unittest.TestCase):
    def run_script(self, script, prompt_kw=None, typed=""):
        p = Path(tempfile.mkdtemp()) / "chat_template.jinja"
        p.write_text(TEMPLATE, encoding="utf-8")
        tok = Tok()
        eng = MockEngine(tok, script, max_context=4096)
        if typed:   # (written out of ordinary pieces, before the turn's end token)
            eng.scripts[0][-1:-1] = tok.encode(typed)
        svc = Service(eng, tok, ChatTemplate(p))
        kw = dict(prompt_kw or {})
        ids, thinking = svc.prepare([{"role": "user", "content": "weather?"}], [TOOL], kw)[:2]
        sp = {"_prefill": kw["_prefill"]} if kw.get("_prefill") else {}
        text, reason, calls = "", "", []
        for kind, x in svc.run(ids, thinking, [TOOL], 2000, sp, threading.Event()):
            if kind == "event":
                if x.kind == "content":
                    text += x.text
                elif x.kind == "reasoning":
                    reason += x.text
                elif x.kind == "tool_call":
                    calls.append((x.call.name, x.call.arguments))
        return text, reason, calls, tok.decode(ids)

    def test_two_calls_after_the_thinking(self):
        t, r, c, _ = self.run_script(f"Look.</think{K}><tool_calls{K}>" + call("get_weather", city="大阪", days=3) +
                                     call("get_weather", city="Paris") + f"</tool_calls{K}>")
        self.assertEqual(c, [("get_weather", {"city": "大阪", "days": 3}), ("get_weather", {"city": "Paris"})])
        self.assertEqual((t.strip(), r), ("", "Look."))

    def test_text_before_a_call_and_no_tag_in_it(self):
        t, _, c, _ = self.run_script(f"</think{K}>I will check.<tool_calls{K}>" + call("get_weather", city="Oslo") +
                                     f"</tool_calls{K}>")
        self.assertEqual((t.strip(), len(c)), ("I will check.", 1))
        self.assertNotIn("opensource", t)

    def test_the_same_text_typed_out_stays_text(self):
        typed = call("get_weather", city="Oslo")
        t, _, c, _ = self.run_script(f"</think{K}>Write ", typed=typed)
        self.assertEqual((t, c), ("Write " + typed, []))

    def test_a_required_call(self):
        rest = call("get_weather", city="Oslo").split("get_weather", 1)[1] + f"</tool_calls{K}>"
        t, _, c, prompt = self.run_script(rest, {"_force_tool": "get_weather"})
        self.assertTrue(prompt.endswith(f"<tool_calls{K}><tool_call{K}>get_weather"), prompt[-80:])
        self.assertEqual((t, c), ("", [("get_weather", {"city": "Oslo"})]))


if __name__ == "__main__":
    unittest.main()
