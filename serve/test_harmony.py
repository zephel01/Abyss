"""serve/test_harmony.py - llm-jp-4.2-8b-thinking (the GGUF's chat template, a copy in
tools/fixtures/llmjp4_chat_template.jinja): OpenAI's Harmony format - the template detected and rendered (the effort levels,
tools, a past call and its result), the turn's messages read on the ids (HarmonyMessages: <|channel|>analysis / commentary /
final<|message|> ... <|end|> / <|return|> / <|call|>) and the stops; no GPU, no engine.

    python -m unittest serve.test_harmony -v
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate, effort_kwargs, harmony_call_open  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

TEMPLATE = ROOT / "tools" / "fixtures" / "llmjp4_chat_template.jinja"
TOOLS = [{"name": "get_weather", "description": "Weather now", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}]
USER = [{"role": "user", "content": "hi"}]


class HarmonyTok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<|return|>", "<|constrain|>", "<|channel|>", "<|start|>", "<|end|>",
                                         "<|message|>", "<|call|>"]


class ScriptEngine:
    """An engine that writes a scripted turn (its text, special tokens parsed, with its end marker)."""

    def __init__(self, tok, script: str, max_context: int = 8192):
        self.tok, self.max_context = tok, max_context
        self.script = tok.encode(script, parse_special=True)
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
    tok = HarmonyTok()
    eng = ScriptEngine(tok, script)
    return Service(eng, tok, ChatTemplate(TEMPLATE)), eng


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


class HarmonyTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = ChatTemplate(TEMPLATE)

    def test_detected(self):
        self.assertTrue(self.t.harmony)
        self.assertFalse(self.t.muse or self.t.ink or self.t.gemma4 or self.t.mistral or self.t.dsv4)

    def test_render(self):
        out = self.t.render(USER, conversation_start_date="2026-12-28")
        self.assertEqual(out, "<|start|>system<|message|>You are LLM-jp-4, a large language model trained by LLM-jp.\n"
                              "Knowledge cutoff: 2025-12\nCurrent date: 2026-12-28\n\nReasoning: medium\n\n"
                              "# Valid channels: analysis, commentary, final. Channel must be included for every message."
                              "<|end|><|start|>user<|message|>hi<|end|><|start|>assistant")

    def test_effort_levels(self):
        for value, want in (("none", "low"), ("low", "low"), ("medium", "medium"), ("high", "high"), ("max", "high")):
            self.assertIn("Reasoning: %s\n" % want, self.t.render(USER, **effort_kwargs(value)), value)
        self.assertIn("Reasoning: low\n", self.t.render(USER, enable_thinking=False))

    def test_tools_and_a_past_call(self):
        msgs = USER + [{"role": "assistant", "content": "Checking.", "reasoning_content": "Need it.",
                        "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "東京"}}}]},
                       {"role": "tool", "content": "晴れ"}]
        out = self.t.render(msgs, tools=TOOLS + [{"name": "now"}])   # (a tool without a description or parameters)
        self.assertIn("type get_weather = (_: {\ncity: string,\ndays?: number,\n}) => any;", out)
        self.assertIn("type now = () => any;", out)
        self.assertTrue(out.endswith(
            '<|start|>assistant<|channel|>analysis<|message|>Need it.\n\nChecking.<|end|>'
            '<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|> json<|message|>'
            '{"city": "東京"}<|call|><|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>"晴れ"'
            '<|end|><|start|>assistant'), out)
        # (a later answer closes the tool loop: its reasoning goes, the call and the result stay)
        out = self.t.render(msgs + [{"role": "assistant", "content": "晴れです。"}] + USER, tools=TOOLS)
        self.assertNotIn("Need it.", out)
        self.assertIn('{"city": "東京"}<|call|>', out)

    def test_a_call_without_content(self):
        msgs = USER + [{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "now", "arguments": {}}}]},
                       {"role": "tool", "content": [{"type": "text", "text": "12:00"}]}]
        self.assertIn('json<|message|>{}<|call|><|start|>functions.now to=assistant<|channel|>commentary<|message|>"12:00"',
                      self.t.render(msgs))


class HarmonyService(unittest.TestCase):
    def test_ids(self):
        svc, _ = service("ok")
        sp = svc.tok.special_tokens
        self.assertEqual(svc.stop_order[0], sp["<|return|>"])
        self.assertIn(sp["<|call|>"], svc.stop_ids)
        self.assertNotIn(sp["<|end|>"], svc.stop_ids)
        self.assertEqual(svc.muse_ids, [sp["<|start|>"], sp["<|message|>"], sp["<|end|>"]])
        self.assertEqual(svc.think_end_id, sp["<|end|>"])

    def test_reasoning_then_answer(self):
        # (each body's first space is the tokenizer's: dropped once, the rest of the text as it is)
        svc, eng = service("<|channel|> analysis<|message|> The user greets me.<|end|><|start|> assistant<|channel|> final"
                           "<|message|> Hello  you!<|return|>")
        reasoning, content, calls, done = run(svc, effort_kwargs("high"))
        self.assertEqual((reasoning, content, calls), ("The user greets me.", "Hello  you!", []))
        self.assertEqual((done["finish"], done.get("reasoning_closed_by")), ("stop", "model"))
        self.assertEqual(len(eng.runs), 1)
        self.assertEqual(eng.runs[0]["sampling"].get("_think_end"), svc.tok.special_tokens["<|end|>"])

    def test_answer_without_reasoning(self):
        svc, eng = service("<|channel|> final<|message|> Paris.<|return|>")
        reasoning, content, calls, done = run(svc)
        self.assertEqual((reasoning, content, calls), ("", "Paris.", []))
        self.assertNotIn("reasoning_closed_by", done)
        self.assertNotIn("_think_end", eng.runs[-1]["sampling"])

    def test_commentary_then_call(self):
        # (the recipient before the channel, as the template writes it, or after it, as OpenAI's models do)
        for hdr in (" assistant to=functions.get_weather<|channel|> commentary <|constrain|> json",
                    " assistant<|channel|> commentary to=functions.get_weather <|constrain|> json"):
            svc, _ = service("<|channel|> analysis<|message|> Need the weather.<|end|><|start|> assistant<|channel|> "
                             "commentary<|message|> Checking.<|end|><|start|>" + hdr +
                             '<|message|> {"city": "Tokyo", "days": 2}<|call|>')
            reasoning, content, calls, _ = run(svc, tools=TOOLS)
            self.assertEqual((reasoning, content), ("Need the weather.", "Checking."))
            self.assertEqual(calls, [("get_weather", {"city": "Tokyo", "days": 2})])

    def test_parallel_calls(self):
        one = '<|start|> assistant to=functions.get_weather<|channel|> commentary <|constrain|> json<|message|> {"city": "%s"}%s'
        svc, _ = service("<|channel|> analysis<|message|> x<|end|>" + one % ("A", "<|end|>") + one % ("B", "<|call|>"))
        self.assertEqual(run(svc, tools=TOOLS)[2], [("get_weather", {"city": "A"}), ("get_weather", {"city": "B"})])

    def test_not_a_call(self):
        call = " to=functions.%s<|channel|> commentary <|constrain|> json<|message|> %s"
        svc, _ = service(call % ("nope", '{"a": 1}<|call|>'))     # (an undeclared tool: its text)
        self.assertEqual(run(svc, tools=TOOLS)[1:3], ('{"a": 1}', []))
        svc, _ = service(call % ("get_weather", '{"city": "To'))   # (the output ended inside the arguments: nothing)
        self.assertEqual(run(svc, tools=TOOLS)[1:3], ("", []))

    def test_required_call(self):
        svc, eng = service(' {"city": "Kyoto"}<|call|>')
        kw = {"_force_tool": "get_weather"}
        svc.prepare(USER, TOOLS, kw)
        self.assertEqual(kw["_prefill"], harmony_call_open("get_weather"))
        _, content, calls, _ = run(svc, {"_force_tool": "get_weather"}, tools=TOOLS)
        self.assertEqual((content, calls), ("", [("get_weather", {"city": "Kyoto"})]))
        self.assertEqual(len(eng.runs), 1)


if __name__ == "__main__":
    unittest.main()
