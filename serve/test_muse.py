"""serve/test_muse.py - Muse-Glimmer-1.5-30B (the GGUF's chat template, a copy in
tools/fixtures/muse_glimmer_chat_template.jinja): the template detected and rendered (the effort levels, tools, a past
call and its result), the turn's messages read on the ids (MuseMessages: <|start|>assistant to=RECIPIENT<|message|>
... <|eom|> / <|eot|>) - the reasoning message, the answer, a call's <atem:function_calls> - and the stops; no GPU, no
engine.

    python -m unittest serve.test_muse -v
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import (ChatTemplate, effort_kwargs, muse_call_open, parse_atem_calls)  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

TEMPLATE = ROOT / "tools" / "fixtures" / "muse_glimmer_chat_template.jinja"
TOOLS = [{"name": "get_weather", "description": "Weather now", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}]
USER = [{"role": "user", "content": "hi"}]


class MuseTok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>",
                                         "<|message|>"]


class ScriptEngine:
    """An engine that writes a scripted turn (its text, special tokens parsed, then <|eot|>)."""

    def __init__(self, tok, script: str, max_context: int = 8192):
        self.tok, self.max_context = tok, max_context
        self.script = tok.encode(script + "<|eot|>", parse_special=True)
        self.runs, self.prompt = [], None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if self.prompt is None:
            self.prompt = list(ids)
        done = len(ids) - len(self.prompt)
        self.runs.append({"done": done, "sampling": dict(sampling or {}), "ids": list(ids)})
        for t in self.script[done:done + max_new]:
            if cancel.is_set():
                return
            yield t


def service(script: str):
    tok = MuseTok()
    eng = ScriptEngine(tok, script)
    return Service(eng, tok, ChatTemplate(TEMPLATE, bos_token="<|begin_of_text|>")), eng


def run(svc, kwargs=None, tools=None, max_new=None, messages=USER):
    kw = dict(kwargs or {})
    ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new)
    sp = {"_prefill": kw.get("_prefill") or ""}
    evs, done = [], None
    for kind, x in svc.run(ids, thinking, tools, max_new, sp, threading.Event()):
        if kind == "event":
            evs.append(x)
        elif kind == "done":
            done = x
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], done)


class MuseTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = ChatTemplate(TEMPLATE, bos_token="<|begin_of_text|>")

    def test_detected(self):
        self.assertTrue(self.t.muse)
        self.assertFalse(self.t.ink or self.t.gemma4 or self.t.mistral or self.t.dsv4)

    def test_render(self):
        out = self.t.render(USER, current_date="2026-12-19")
        self.assertTrue(out.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertTrue(out.endswith("<|start|>user<|message|>hi<|eot|><|start|>assistant"))
        self.assertIn("Reasoning strength: 512.", out)   # (the template's default, xhigh)

    def test_effort_levels(self):
        for value, n in (("none", 8), ("low", 8), ("medium", 32), ("high", 256), ("max", 512), ("xhigh", 512)):
            out = self.t.render(USER, current_date="2026-12-19", **effort_kwargs(value))
            self.assertIn("Reasoning strength: %d." % n, out, value)

    def test_json_schema(self):
        out = self.t.render(USER, json_schema={"type": "object", "properties": {"a": {"type": "string"}}})
        self.assertIn('the output must adhere to the following json schema: {"type": "object", "properties": '
                      '{"a": {"type": "string"}}}', out.replace("&quot;", '"'))

    def test_tools_and_a_past_call(self):
        msgs = USER + [{"role": "assistant", "content": "",
                        "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}]},
                       {"role": "tool", "content": "sunny"}]
        out = self.t.render(msgs, tools=TOOLS, current_date="2026-12-19")
        self.assertIn('"name": "get_weather"', out)
        self.assertIn('<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke '
                      'name="get_weather">\n<atem:parameter name="city">Tokyo</atem:parameter>\n</atem:invoke>\n'
                      '</atem:function_calls><|eot|>', out)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny\n</tool_output>'
                      '<|eot|><|start|>assistant', out)

    def test_atem_calls(self):
        body = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Tokyo'
                '</atem:parameter>\n<atem:parameter name="days">3</atem:parameter>\n</atem:invoke>\n'
                '</atem:function_calls>')
        calls = parse_atem_calls(body, {t["name"]: t for t in TOOLS})
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Tokyo", "days": 3})])
        self.assertEqual(parse_atem_calls(body, {"other": {}}), [])
        self.assertEqual(muse_call_open("now"), " to=now<|message|>")


class MuseService(unittest.TestCase):
    def test_ids(self):
        svc, _ = service("ok")
        sp = svc.tok.special_tokens
        self.assertEqual(svc.stop_order[0], sp["<|eot|>"])
        self.assertIn(sp["<|end_of_text|>"], svc.stop_ids)
        self.assertEqual(svc.muse_ids, [sp["<|start|>"], sp["<|message|>"], sp["<|eom|>"]])
        self.assertEqual(svc.think_end_id, sp["<|eom|>"])

    def test_reasoning_then_answer(self):
        svc, eng = service(" to=self<|message|>The user greets me.<|eom|><|start|>assistant to=user<|message|>Hello!")
        reasoning, content, calls, done = run(svc, effort_kwargs("high"))
        self.assertEqual((reasoning, content, calls), ("The user greets me.", "Hello!", []))
        self.assertEqual((done["finish"], done.get("reasoning_closed_by")), ("stop", "model"))
        self.assertEqual(len(eng.runs), 1)
        self.assertEqual(eng.runs[0]["sampling"].get("_think_end"), svc.tok.special_tokens["<|eom|>"])

    def test_answer_without_reasoning(self):
        svc, eng = service(" to=user<|message|>Paris.")
        reasoning, content, calls, done = run(svc)
        self.assertEqual((reasoning, content, calls), ("", "Paris.", []))
        self.assertNotIn("reasoning_closed_by", done)
        # the engine was told of an open reasoning block; the first message was the answer: started again from its
        # header without the block's keys (no budget close or end guard inside the answer)
        k = len(svc.tok.encode(" to=user<|message|>", parse_special=True))
        self.assertEqual([r["done"] for r in eng.runs], [0, k])
        self.assertIn("_think_end", eng.runs[0]["sampling"])
        self.assertNotIn("_think_end", eng.runs[1]["sampling"])
        self.assertEqual(eng.runs[1]["ids"], eng.prompt + eng.script[:k])

    def test_commentary_then_call(self):
        svc, _ = service(' to=self<|message|>Need the weather.<|eom|><|start|>assistant to=commentary<|message|>'
                         'Checking.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
                         '<atem:invoke name="get_weather">\n<atem:parameter name="city">Tokyo</atem:parameter>\n'
                         '</atem:invoke>\n</atem:function_calls>')
        reasoning, content, calls, done = run(svc, tools=TOOLS)
        self.assertEqual(reasoning, "Need the weather.")
        self.assertEqual(content, "Checking.")
        self.assertEqual(calls, [("get_weather", {"city": "Tokyo"})])

    def test_undeclared_call_is_text(self):
        svc, _ = service(' to=self<|message|>x<|eom|><|start|>assistant to=nope<|message|><atem:function_calls>\n'
                         '<atem:invoke name="nope">\n</atem:invoke>\n</atem:function_calls>')
        _, content, calls, _ = run(svc, tools=TOOLS)
        self.assertEqual(calls, [])
        self.assertIn("atem:invoke", content)

    def test_required_call(self):
        svc, eng = service('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">'
                           'Kyoto</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        kw = {"_force_tool": "get_weather"}
        svc.prepare(USER, TOOLS, kw)
        self.assertEqual(kw["_prefill"], " to=get_weather<|message|>")
        _, content, calls, _ = run(svc, {"_force_tool": "get_weather"}, tools=TOOLS)
        self.assertEqual((content, calls), ("", [("get_weather", {"city": "Kyoto"})]))
        self.assertEqual(len(eng.runs), 1)
        self.assertNotIn("_think_end", eng.runs[0]["sampling"])


if __name__ == "__main__":
    unittest.main()
