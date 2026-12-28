"""serve/test_nemochonk.py - Mistral 5 NemoChonk (the GGUF's chat template, a copy in
tools/fixtures/nemochonk_chat_template.jinja; tokenizer v15): the template detected, its prompts as mistral_common's
ChatCompletionRequest encodes them (tools/fixtures/nemochonk_chat_golden.json: 35 requests, the rendered text and
mistral_common 1.13.1's ids - the text is checked here, the ids when the model's tokenizer pack is on this machine),
the reasoning effort (low / high / max, no off), the reasoning the model opens itself ([THINK] ... [/THINK]) split from
the answer - and an answer without reasoning never read as reasoning - the calls ([TOOL_CALLS]NAME[ARGS]{json}) read
on the ids, the stops, a picture's rows ([IMG] a row, then [IMG_END]) - no GPU, no engine.

    python -m unittest serve.test_nemochonk -v
"""
from __future__ import annotations

import json
import os
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import (anthropic_to_messages, ChatTemplate, ContentGuard, MistralCalls, OutputParser, effort_kwargs,  # noqa: E402
                            mistral_call_open, openai_to_messages)
from serve.server import ByteTokenizer, Service, serve  # noqa: E402

TEMPLATE = ROOT / "tools" / "fixtures" / "nemochonk_chat_template.jinja"
GOLDEN = ROOT / "tools" / "fixtures" / "nemochonk_chat_golden.json"
# the model's tokenizer as iq_pack.py exports it (vocab.json, merges.txt, ...): the golden ids are checked against it
PACK_TOKENIZER = Path(os.environ.get("ABYSS_NEMOCHONK_TOKENIZER") or "/mnt/usb-nvme/work/nemochonk/pack/tokenizer")
TOOLS = [{"name": "get_weather", "description": "Weather now", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}},
    {"name": "now", "description": "", "parameters": {"type": "object", "properties": {}}}]
USER = [{"role": "user", "content": "hi"}]
HEAD = '<s>[MODEL_SETTINGS]{"reasoning_effort": "%s"}[/MODEL_SETTINGS][INST]hi[/INST]'


class NcTok(ByteTokenizer):
    # the template's special tokens (one id each, as in the model's vocabulary)
    SPECIALS = ByteTokenizer.SPECIALS + ["<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
                                         "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]",
                                         "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]", "[CALL_ID]", "[THINK]",
                                         "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]


class ScriptEngine:
    """An engine that writes a scripted turn (its text, special tokens parsed, then </s>).  A run that starts after the
    prompt (the server went on from tokens already written: ids = the prompt + those) writes the rest."""

    def __init__(self, tok, script: str, max_context: int = 8192):
        self.tok, self.max_context = tok, max_context
        self.script = tok.encode(script + "</s>", parse_special=True)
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


def service(script: str, **kw):
    tok = NcTok()
    eng = ScriptEngine(tok, script)
    return Service(eng, tok, ChatTemplate(TEMPLATE, bos_token="<s>", eos_token="</s>"), **kw), eng


def run(svc, kwargs=None, tools=None, max_new=None, messages=USER, sampling=None):
    """One turn through Service.prepare / run -> (reasoning, content, calls, done, events)."""
    kw = dict(kwargs or {})
    ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new)
    sp = dict(sampling or {}, _prefill=kw.get("_prefill") or "")
    evs, done = [], None
    for kind, x in svc.run(ids, thinking, tools, max_new, sp, threading.Event()):
        if kind == "event":
            evs.append(x)
        elif kind == "done":
            done = x
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], done, evs)


class NemoChonkTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = ChatTemplate(TEMPLATE, bos_token="<s>", eos_token="</s>")
        cls.golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        cls.guard = ContentGuard(NcTok().special_tokens)

    def prompt(self, req, tok=None):
        """The server's path (Service._prompt_ids): the request's messages guarded, rendered, restored."""
        messages, tools, kw = openai_to_messages(req)
        kw = {k: v for k, v in kw.items() if not k.startswith("_")}
        messages, shown = self.guard.messages(self.t.arrange(messages), tools)
        text, spans = self.guard.restore(self.t.render(messages, tools=shown, **kw))
        return text if tok is None else tok.encode_spans(text, spans)

    def test_detected(self):
        self.assertTrue(self.t.mistral and self.t.mistral_effort)
        self.assertFalse(self.t.giga or self.t.ink or self.t.dsv4 or self.t.hy4 or self.t.raon or self.t.ernie or
                         self.t.glm_effort or self.t.ling or self.t.gemma4 or self.t.qwen4)

    def test_others_not_detected(self):
        for p in (ROOT / "serve" / "chat_template.jinja", ROOT / "tools" / "glm_chat_template.jinja",
                  ROOT / "tools" / "ernie55_chat_template.jinja", ROOT / "tools" / "fixtures" / "gemma4_chat_template.jinja"):
            self.assertFalse(ChatTemplate(p).mistral, p.name)

    def test_golden_prompts(self):
        self.assertGreaterEqual(len(self.golden), 35)
        for c in self.golden:
            self.assertEqual(self.prompt(c["request"]), c["prompt"], c["name"])

    def test_golden_turns(self):
        """60 random conversations (pictures first and last, trailing spaces, past reasoning as reasoning_content and as
        reasoning, parallel calls whose results come in another order) as mistral_common 1.13.1 writes them; the pictures'
        rows as one [IMG]."""
        turns = json.loads((ROOT / "tools" / "fixtures" / "nemochonk_chat_golden_turns.json").read_text(encoding="utf-8"))
        self.assertEqual(len(turns), 60)
        for i, c in enumerate(turns):
            self.assertEqual(self.prompt(c["request"]), c["prompt"], i)

    def test_past_reasoning_names(self):
        turn = lambda **k: [{"role": "user", "content": "a"}, dict({"role": "assistant", "content": "b"}, **k),
                            {"role": "user", "content": "c"}]
        want = "[THINK]why[/THINK]b</s>"
        for k in ({"reasoning_content": "why"}, {"reasoning": "why"}, {"reasoning_content": "", "reasoning": "why"},
                  {"content": [{"type": "thinking", "thinking": "why"}, {"type": "text", "text": "b"}]},
                  {"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "why"}]},
                               {"type": "text", "text": "b"}]}):
            self.assertIn(want, self.prompt({"messages": turn(**k)}), k)
        # reasoning alone (a turn cut off before its answer) is a turn too
        self.assertIn("[THINK]why[/THINK]</s>", self.prompt({"messages": turn(content="", reasoning="why")}))
        # not text (the Responses style's {"effort": ..}): no reasoning
        self.assertNotIn("[THINK]", self.prompt({"messages": turn(reasoning={"effort": "high"})}))

    def test_results_in_call_order(self):
        call = lambda i: {"id": i, "type": "function", "function": {"name": "f" + i, "arguments": "{}"}}
        res = lambda i: {"role": "tool", "tool_call_id": i, "content": "r" + i}
        req = lambda *order: {"messages": USER + [{"role": "assistant", "content": "", "tool_calls": [call("1"), call("2")]}]
                              + [res(i) for i in order]}
        self.assertEqual(self.prompt(req("2", "1")), self.prompt(req("1", "2")))
        messages, _, _ = openai_to_messages(req("2", "9"))   # (an id of no call: left as sent)
        self.assertEqual([m["content"] for m in messages if m["role"] == "tool"], ["r2", "r9"])
        blocks = lambda *order: anthropic_to_messages({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": "f" + i, "input": {}} for i in "12"]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": "r" + i} for i in order]}]})[0]
        self.assertEqual(blocks("2", "1"), blocks("1", "2"))

    def test_golden_ids(self):
        """The rendered prompts tokenized with the model's own vocabulary: mistral_common's ids, token for token."""
        if not (PACK_TOKENIZER / "vocab.json").exists():
            self.skipTest(f"no NemoChonk tokenizer pack at {PACK_TOKENIZER}")
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import strata_tokenizer as st
        except ImportError as e:   # (no `regex` here)
            self.skipTest(str(e))
        tok = st.Tokenizer.from_dir(PACK_TOKENIZER)
        guard, self.guard = self.guard, ContentGuard(tok.special_tokens, model_tags=tok.user_defined)
        try:
            bad = [c["name"] for c in self.golden if self.prompt(c["request"], tok) != c["ids"]]
        finally:
            self.guard = guard
        self.assertEqual(bad, [])

    def test_effort_levels(self):
        # low / high / max are the template's own; no level is its default (high); there is no off: none is low
        cases = {None: "high", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max",
                 "none": "low", "minimal": "low", False: "low", 40: "low", 75: "high", 100: "max"}
        for given, want in cases.items():
            self.assertEqual(self.t.render(USER, **effort_kwargs(given)), HEAD % want, given)
        self.assertEqual(self.t.render(USER, enable_thinking=False), HEAD % "low")
        self.assertEqual(self.t.render(USER, enable_thinking=False, reasoning_effort="max"), HEAD % "low")

    def test_no_generation_prompt(self):
        # the prompt ends where the last message does, with or without add_generation_prompt
        self.assertEqual(self.t.render(USER, add_generation_prompt=False), self.t.render(USER))
        self.assertTrue(self.t.render(USER).endswith("[INST]hi[/INST]"))

    def test_tokens_default_without_a_vocabulary(self):
        t = ChatTemplate(TEMPLATE)   # (abyss.py --bench: no bos / eos given)
        out = t.render(USER + [{"role": "assistant", "content": "yo"}, {"role": "user", "content": "x"}])
        self.assertTrue(out.startswith("<s>[MODEL_SETTINGS]"))
        self.assertIn("[/INST]yo</s>[INST]x[/INST]", out)

    def test_tools_flat_or_openai_form(self):
        flat = self.t.render(USER, tools=TOOLS)
        wrapped = self.t.render(USER, tools=[{"type": "function", "function": t} for t in TOOLS])
        self.assertEqual(flat, wrapped)
        self.assertIn('[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": '
                      '"Weather now", "parameters": {', flat)
        self.assertLess(flat.index("[/AVAILABLE_TOOLS]"), flat.index("[MODEL_SETTINGS]"))

    def test_past_turn_reasoning_and_calls(self):
        m = [{"role": "user", "content": "a"},
             {"role": "assistant", "content": "b", "reasoning_content": "r",
              "tool_calls": [{"function": {"name": "now", "arguments": {}}},
                             {"function": {"name": "get_weather", "arguments": {"city": "東京"}}}]},
             {"role": "tool", "content": "12:00"}, {"role": "tool", "content": "雨"}]
        out = self.t.render(m, tools=TOOLS)
        self.assertTrue(out.endswith('[INST]a[/INST][THINK]r[/THINK]b[TOOL_CALLS]now[ARGS]{}[TOOL_CALLS]get_weather'
                                     '[ARGS]{"city": "東京"}</s>[TOOL_RESULTS]12:00[/TOOL_RESULTS][TOOL_RESULTS]雨'
                                     '[/TOOL_RESULTS]'), out[-200:])

    def test_markers_in_a_message_stay_text(self):
        tok = NcTok()
        ids = self.prompt({"messages": [{"role": "user", "content": "what is [THINK] and </s>?"}]}, tok)
        sp = tok.special_tokens
        self.assertNotIn(sp["[THINK]"], ids)
        self.assertNotIn(sp["</s>"], ids)
        self.assertEqual(ids.count(sp["[INST]"]), 1)

    def test_system_messages_anywhere(self):
        # the template writes a system message wherever it stands; the server's late ones (user turns for the other
        # templates, moved before the user's words when they follow them) are system messages here
        u = lambda t: {"role": "user", "content": t}   # noqa: E731
        s = lambda t: {"role": "system", "content": t}   # noqa: E731
        out = self.prompt({"messages": [u("a"), {"role": "assistant", "content": "b"}, s("In French."), u("c")]})
        self.assertTrue(out.endswith("[INST]a[/INST]b</s>[SYSTEM_PROMPT]In French.[/SYSTEM_PROMPT][INST]c[/INST]"), out)
        out = self.prompt({"messages": [u("a"), {"role": "assistant", "content": "b"}, u("c"), s("note")]})
        self.assertTrue(out.endswith("b</s>[SYSTEM_PROMPT]note[/SYSTEM_PROMPT][INST]c[/INST]"), out)
        other = ChatTemplate(ROOT / "serve" / "chat_template.jinja")   # (another template: a user turn, as before)
        m = openai_to_messages({"messages": [u("a"), {"role": "assistant", "content": "b"}, s("In French."), u("c")]})[0]
        self.assertIn("<|im_start|>user\nIn French.<|im_end|>", other.render(m))

    def test_json_schema(self):
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
        req = {"messages": USER, "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}}
        self.assertIn('[MODEL_SETTINGS]{"json_schema": {"type": "object", "properties": {"n": {"type": "integer"}}}, '
                      '"reasoning_effort": "high"}[/MODEL_SETTINGS]', self.prompt(req))
        # (another template is not given the variable)
        other = ChatTemplate(ROOT / "serve" / "chat_template.jinja")
        _, _, kw = openai_to_messages(req)
        self.assertIn(json.dumps(schema), other.render(USER, **kw))   # (no place for it: the system message)


class NemoChonkCalls(unittest.TestCase):
    def read(self, text, tools=TOOLS, step=None, thinking=False, **kw):
        """The model's output as ids through MistralCalls and the text parser, as Service.run feeds them (the [THINK]
        / [/THINK] tokens are the server's: left out here unless the parser starts in its reasoning)."""
        tok = NcTok()
        sp = tok.special_tokens
        p = OutputParser(thinking=thinking, tools=tools, stream_tools=True, think_token=True, **kw)
        r = MistralCalls(tok, sp["[TOOL_CALLS]"], sp["[ARGS]"], p, call_id=sp["[CALL_ID]"], think=sp["[THINK]"])
        ev = []
        for t in tok.encode(text, parse_special=True):
            got = r.push(t)
            if got is None:
                got = p.feed(tok.decode([t]), think_end=t == sp["[/THINK]"])
            ev += got
        return ev + r.finish() + p.finish()

    @staticmethod
    def calls(ev):
        return [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]

    @staticmethod
    def text(ev, kind="content"):
        return "".join(e.text for e in ev if e.kind == kind)

    def test_one_call(self):
        ev = self.read('[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo", "days": 2}')
        self.assertEqual(self.calls(ev), [("get_weather", {"city": "Tokyo", "days": 2})])
        self.assertEqual(self.text(ev), "")
        # announced at its "{", the arguments streamed: joined, json.dumps of what the call carries
        self.assertEqual([e.kind for e in ev][0], "tool_start")
        self.assertEqual(self.text(ev, "tool_args"), json.dumps({"city": "Tokyo", "days": 2}))

    def test_text_then_parallel_calls(self):
        ev = self.read('Let me check.\n\n[TOOL_CALLS]get_weather[ARGS]{"city": "大阪"}[TOOL_CALLS]now[ARGS]{}')
        self.assertEqual(self.calls(ev), [("get_weather", {"city": "大阪"}), ("now", {})])
        self.assertEqual(self.text(ev), "Let me check.")
        kinds = [e.kind for e in ev]
        self.assertLess(kinds.index("content"), kinds.index("tool_start"))

    def test_escapes_and_nesting(self):
        args = {"city": 'a "q" \\ b\nc', "days": 3, "more": [1, 2.5, True, None, {"k": "v"}]}
        ev = self.read("[TOOL_CALLS]get_weather[ARGS]" + json.dumps(args))
        self.assertEqual(self.calls(ev), [("get_weather", args)])
        self.assertEqual(json.loads(self.text(ev, "tool_args")), args)

    def test_call_ends_open_reasoning(self):
        # (llama.cpp's Mistral parser: the reasoning ends at [/THINK] or at a [TOOL_CALLS])
        ev = self.read('I need the tool.[TOOL_CALLS]now[ARGS]{}', thinking=True)
        self.assertEqual(self.text(ev, "reasoning"), "I need the tool.")
        self.assertEqual(self.calls(ev), [("now", {})])
        self.assertEqual(self.text(ev), "")

    def test_reasoning_then_call(self):
        ev = self.read('Plan.[/THINK]Checking.[TOOL_CALLS]now[ARGS]{}', thinking=True)
        self.assertEqual((self.text(ev, "reasoning"), self.text(ev), self.calls(ev)), ("Plan.", "Checking.", [("now", {})]))

    def test_undeclared_tool_is_text(self):
        raw = '[TOOL_CALLS]rm_rf[ARGS]{"path": "/"}'
        ev = self.read(raw)
        self.assertEqual(self.calls(ev), [])
        self.assertEqual(self.text(ev), raw)
        # (a request without tools gets the call back: the client decides - as the other forms)
        self.assertEqual(self.calls(self.read(raw, tools=None)), [("rm_rf", {"path": "/"})])

    def test_malformed_json(self):
        # not an object at all: text, never a failed request
        ev = self.read("[TOOL_CALLS]now[ARGS]not json")
        self.assertEqual((self.calls(ev), self.text(ev)), ([], "[TOOL_CALLS]now[ARGS]not json"))
        # broken after its start (already announced): closed as far as it came - what was sent parses
        ev = self.read('[TOOL_CALLS]get_weather[ARGS]{"city": "Par')
        self.assertEqual(self.calls(ev), [("get_weather", {"city": "Par"})])
        self.assertEqual(json.loads(self.text(ev, "tool_args")), {"city": "Par"})
        ev = self.read('[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": }')
        self.assertEqual(self.calls(ev), [("get_weather", {"city": "Paris", "days": None})])
        # a marker with no [ARGS]: no call, and the marker itself is never text
        ev = self.read("[TOOL_CALLS]get_weather")
        self.assertEqual((self.calls(ev), self.text(ev)), ([], ""))
        ev = self.read('[TOOL_CALLS]oops[TOOL_CALLS]now[ARGS]{}')
        self.assertEqual((self.calls(ev), self.text(ev)), ([("now", {})], "oops"))

    def test_text_after_arguments(self):
        ev = self.read('[TOOL_CALLS]now[ARGS]{}')
        self.assertEqual(self.calls(ev), [("now", {})])
        ev = self.read('[TOOL_CALLS]now[ARGS] {} ')
        self.assertEqual((self.calls(ev), self.text(ev)), ([("now", {})], ""))

    def test_call_id_and_list_forms(self):
        # tokenizer v11's [CALL_ID] between the name and the arguments; the forms before it: a JSON list
        ev = self.read('[TOOL_CALLS]now[CALL_ID]abc123XYZ[ARGS]{}')
        self.assertEqual(self.calls(ev), [("now", {})])
        ev = self.read('[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Rome"}}, {"name": "now", "arguments": {}}]')
        self.assertEqual(self.calls(ev), [("get_weather", {"city": "Rome"}), ("now", {})])
        ev = self.read('[TOOL_CALLS][{"name": "nope", "arguments": {}}]')
        self.assertEqual((self.calls(ev), self.text(ev)), ([], '[TOOL_CALLS][{"name": "nope", "arguments": {}}]'))

    def test_typed_markers_are_text(self):
        # the same characters written as ordinary text (not the special tokens) are the answer's text
        tok = NcTok()
        sp = tok.special_tokens
        p = OutputParser(thinking=False, tools=TOOLS, stream_tools=True, think_token=True)
        r = MistralCalls(tok, sp["[TOOL_CALLS]"], sp["[ARGS]"], p)
        raw = 'Write [TOOL_CALLS]now[ARGS]{} to call it.'
        ev = []
        for t in tok.encode(raw, parse_special=False):
            got = r.push(t)
            ev += p.feed(tok.decode([t])) if got is None else got
        ev += r.finish() + p.finish()
        self.assertEqual((self.calls(ev), self.text(ev)), ([], raw))

    def test_tool_choice_none_refuses(self):
        ev = self.read('Sure.[TOOL_CALLS]now[ARGS]{}', no_calls=True)
        self.assertEqual(self.calls(ev), [])
        self.assertIn("calls_refused", [e.kind for e in ev])
        self.assertEqual(self.text(ev)[:5], "Sure.")

    def test_opening(self):
        self.assertEqual(mistral_call_open("now"), "[TOOL_CALLS]now[ARGS]")
        self.assertEqual(mistral_call_open(""), "[TOOL_CALLS]")


class NemoChonkService(unittest.TestCase):
    def test_ids(self):
        svc, _ = service("ok")
        sp = svc.tok.special_tokens
        self.assertEqual(svc.stop_order[0], sp["</s>"])
        self.assertIn(sp["</s>"], svc.stop_ids)
        self.assertEqual((svc.think_start_id, svc.think_end_id), (sp["[THINK]"], sp["[/THINK]"]))
        self.assertEqual(svc.mistral_ids, [sp["[TOOL_CALLS]"], sp["[ARGS]"], sp["[CALL_ID]"], sp["[THINK]"]])

    def test_thinking_then_answer(self):
        svc, eng = service("[THINK]The user greets me.[/THINK]Hello!")
        reasoning, content, calls, done, _ = run(svc, effort_kwargs("high"))
        self.assertEqual((reasoning, content, calls), ("The user greets me.", "Hello!", []))
        self.assertEqual((done["finish"], done.get("reasoning_closed_by")), ("stop", "model"))
        # one engine run, told of the open reasoning block: its end token, and a call's marker as its other end
        sp = svc.tok.special_tokens
        self.assertEqual(len(eng.runs), 1)
        self.assertEqual(eng.runs[0]["sampling"].get("_think_end"), sp["[/THINK]"])
        self.assertEqual(eng.runs[0]["sampling"].get("_think_skip"), [sp["[TOOL_CALLS]"]])
        self.assertEqual(eng.runs[0]["sampling"].get("_stop_ids")[0], sp["</s>"])

    def test_no_reasoning_is_content(self):
        """The bug class: an answer without [THINK] must be the answer, whatever the request's thinking level."""
        for kw in ({}, effort_kwargs("high"), effort_kwargs("max"), effort_kwargs("low")):
            svc, eng = service("Paris.")
            reasoning, content, _, done, _ = run(svc, kw)
            self.assertEqual((reasoning, content), ("", "Paris."), kw)
            self.assertNotIn("reasoning_closed_by", done)
            # the engine was told of an open reasoning block; the first token was not [THINK]: started again from it
            # without the block's keys (no budget close or end guard inside the answer)
            self.assertEqual([r["done"] for r in eng.runs], [0, 1], kw)
            self.assertIn("_think_end", eng.runs[0]["sampling"])
            self.assertNotIn("_think_end", eng.runs[1]["sampling"])
            self.assertEqual(eng.runs[1]["ids"], eng.prompt + eng.script[:1])

    def test_thinking_off_answer(self):
        for kw in (effort_kwargs("none"), {"enable_thinking": False}, effort_kwargs("minimal")):
            svc, eng = service("Paris.")
            ids, thinking, _ = svc.prepare(USER, None, dict(kw))
            self.assertFalse(thinking)
            self.assertEqual(svc.tok.decode(ids), HEAD % "low")
            reasoning, content, _, done, _ = run(svc, kw)
            self.assertEqual((reasoning, content), ("", "Paris."), kw)
            self.assertEqual(len(eng.runs), 1)              # (nothing to correct: no reasoning was expected)
            self.assertNotIn("_think_end", eng.runs[0]["sampling"])

    def test_thinking_off_model_thinks_anyway(self):
        # there is no off in the model: its reasoning is still reasoning, never the answer's text
        svc, eng = service("[THINK]Quick check.[/THINK]Paris.")
        reasoning, content, _, done, _ = run(svc, effort_kwargs("none"))
        self.assertEqual((reasoning, content), ("Quick check.", "Paris."))
        self.assertEqual(done.get("reasoning_closed_by"), "model")
        self.assertEqual([r["done"] for r in eng.runs], [0, 1])
        self.assertNotIn("_think_end", eng.runs[0]["sampling"])
        self.assertIn("_think_end", eng.runs[1]["sampling"])

    def test_reasoning_never_closed(self):
        svc, _ = service("[THINK]Still thinking")
        reasoning, content, _, done, _ = run(svc, effort_kwargs("high"), max_new=64)
        self.assertTrue(reasoning.startswith("Still thinking"), reasoning)
        self.assertEqual(content, "")

    def test_markers_are_not_text(self):
        svc, _ = service("[THINK]a[/THINK]b[/THINK]c")
        reasoning, content, _, _, _ = run(svc)
        self.assertEqual((reasoning, content), ("a", "bc"))
        svc, _ = service("Before.[THINK]late thought[/THINK]After.")
        reasoning, content, _, _, _ = run(svc)
        self.assertEqual((reasoning, content), ("late thought", "Before.After."))

    def test_call(self):
        svc, eng = service('[THINK]I need the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo", "days": 2}')
        reasoning, content, calls, done, evs = run(svc, effort_kwargs("high"), TOOLS)
        self.assertEqual((reasoning, content), ("I need the weather.", ""))
        self.assertEqual(calls, [("get_weather", {"city": "Tokyo", "days": 2})])
        self.assertEqual(done["finish"], "stop")
        self.assertIn("tool_start", [e.kind for e in evs])
        self.assertIn("[AVAILABLE_TOOLS]", svc.tok.decode(eng.prompt))

    def test_call_inside_open_reasoning(self):
        svc, _ = service('[THINK]I need the time.[TOOL_CALLS]now[ARGS]{}')
        reasoning, content, calls, done, _ = run(svc, effort_kwargs("high"), TOOLS)
        self.assertEqual((reasoning, content, calls), ("I need the time.", "", [("now", {})]))
        self.assertEqual(done.get("reasoning_closed_by"), "tool_call")

    def test_call_without_reasoning(self):
        svc, eng = service('[TOOL_CALLS]now[ARGS]{}[TOOL_CALLS]get_weather[ARGS]{"city": "Oslo"}')
        reasoning, content, calls, _, _ = run(svc, {}, TOOLS)
        self.assertEqual((reasoning, content), ("", ""))
        self.assertEqual(calls, [("now", {}), ("get_weather", {"city": "Oslo"})])

    def test_forced_call(self):
        svc, eng = service('{"city": "Tokyo"}')
        kw = {"_force_tool": "get_weather"}
        ids, thinking, _ = svc.prepare(USER, TOOLS, kw)
        self.assertFalse(thinking)
        self.assertEqual(kw["_prefill"], "[TOOL_CALLS]get_weather[ARGS]")
        sp = svc.tok.special_tokens
        self.assertEqual(ids[-1], sp["[ARGS]"])
        self.assertIn('"reasoning_effort": "low"', svc.tok.decode(ids))
        _, content, calls, _, _ = run(svc, {"_force_tool": "get_weather"}, TOOLS)
        self.assertEqual((content, calls), ("", [("get_weather", {"city": "Tokyo"})]))
        self.assertEqual(len(eng.runs), 1)
        # "any" among several: the marker alone, the model writes the name; with one tool offered it is that tool
        svc, _ = service('now[ARGS]{}')
        kw = {"_force_tool": ""}
        svc.prepare(USER, TOOLS, kw)
        self.assertEqual(kw["_prefill"], "[TOOL_CALLS]")
        self.assertEqual(run(svc, {"_force_tool": ""}, TOOLS)[2], [("now", {})])
        kw = {"_force_tool": ""}
        svc.prepare(USER, TOOLS[:1], kw)
        self.assertEqual(kw["_prefill"], "[TOOL_CALLS]get_weather[ARGS]")


class NemoChonkServer(unittest.TestCase):
    """Through the HTTP server: reasoning_content / content / tool_calls as an OpenAI client reads them."""

    def serve(self, script):
        svc, eng = service(script)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f"http://127.0.0.1:{httpd.server_address[1]}", eng

    def post(self, base, body):
        r = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, resp.read()

    def test_reasoning_and_answer(self):
        base, _ = self.serve("[THINK]The user asks.[/THINK]It is sunny.")
        code, b = self.post(base, {"model": "m", "reasoning_effort": "high", "messages": USER})
        msg = json.loads(b)["choices"][0]["message"]
        self.assertEqual((code, msg.get("reasoning_content"), msg["content"]), (200, "The user asks.", "It is sunny."))

    def test_thinking_off_answer_is_content(self):
        for body in ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}, {}):
            base, eng = self.serve("It is sunny.")
            code, b = self.post(base, {"model": "m", "messages": USER, **body})
            msg = json.loads(b)["choices"][0]["message"]
            self.assertEqual((code, msg["content"]), (200, "It is sunny."), body)
            self.assertFalse(msg.get("reasoning_content"), body)

    def test_stream(self):
        base, _ = self.serve("[THINK]Hmm.[/THINK]Yes.")
        code, raw = self.post(base, {"model": "m", "messages": USER, "stream": True})
        deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in raw.decode().splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]" and json.loads(line[6:]).get("choices")]
        self.assertEqual("".join(d.get("reasoning_content") or "" for d in deltas), "Hmm.")
        self.assertEqual("".join(d.get("content") or "" for d in deltas), "Yes.")

    def test_tool_call(self):
        base, _ = self.serve('[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo", "days": 2}')
        code, b = self.post(base, {"model": "m", "messages": USER,
                                   "tools": [{"type": "function", "function": t} for t in TOOLS]})
        choice = json.loads(b)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        fn = choice["message"]["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("get_weather", {"city": "Tokyo", "days": 2}))


class NemoChonkImages(unittest.TestCase):
    """Images: the template writes one [IMG] for a picture; the prompt carries one [IMG] a row of the encoder's (its
    [IMG_BREAK] rows among them) and then [IMG_END] (llama.cpp's mtmd layout).  An [IMG] typed in a message stays
    text."""

    class Tok(NcTok):
        SPECIALS = NcTok.SPECIALS + ["[IMG_BREAK]", "[IMG_END]"]

    def setUp(self):
        import tempfile
        import serve.test_server as ts
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.tok = self.Tok()
        self.svc = Service(ScriptEngine(self.tok, "ok"), self.tok,
                           ChatTemplate(TEMPLATE, bos_token="<s>", eos_token="</s>"),
                           vision=ts.ImageMarkers.FakeVision(self.d.name))
        self.pad, self.brk, self.end = (self.tok.encode(t, parse_special=True)[0]
                                        for t in ("[IMG]", "[IMG_BREAK]", "[IMG_END]"))

    def ids(self, content):
        return self.svc.prepare([{"role": "user", "content": content}], None, {})[0]

    def test_rows_then_the_end_marker(self):
        ids = self.ids([{"type": "image", "source": "x.png"}, {"type": "text", "text": "What is this?"}])
        self.assertEqual((ids.count(self.pad), ids.count(self.brk), ids.count(self.end)), (3, 0, 1))   # FakeVision: 3 rows
        at = ids.index(self.pad)
        self.assertEqual(ids[at:at + 4], [self.pad] * 3 + [self.end])
        self.assertEqual(self.tok.decode(ids), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]' +
                         "[IMG]" * 3 + "[IMG_END]What is this?[/INST]")
        self.assertEqual(self.svc.embeddings.path.read_bytes(), b"rows")

    def test_text_first_and_two_images(self):
        ids = self.ids([{"type": "text", "text": "Compare."}, {"type": "image", "source": "a.png"},
                        {"type": "image", "source": "b.png"}])
        self.assertEqual((ids.count(self.pad), ids.count(self.end)), (6, 2))
        at = ids.index(self.pad)
        self.assertEqual(ids[at:at + 8], ([self.pad] * 3 + [self.end]) * 2)
        self.assertTrue(self.tok.decode(ids).endswith("[INST]Compare." + ("[IMG]" * 3 + "[IMG_END]") * 2 + "[/INST]"))
        self.assertEqual(self.svc.embeddings.path.read_bytes(), b"rowsrows")

    def test_a_typed_marker_is_text(self):
        typed = "the docs say [IMG] marks a picture and [IMG_END] ends it"
        ids = self.ids([{"type": "text", "text": typed}, {"type": "image", "source": "x.png"}])
        self.assertEqual((ids.count(self.pad), ids.count(self.end)), (3, 1))
        self.assertIn(typed, self.tok.decode(ids))
        ids = self.ids(typed)   # (no picture at all: nothing to expand, the text as typed)
        self.assertEqual((ids.count(self.pad), ids.count(self.end)), (0, 0))

    def test_no_encoder(self):
        svc = Service(ScriptEngine(self.tok, "ok"), self.tok, ChatTemplate(TEMPLATE, bos_token="<s>", eos_token="</s>"))
        with self.assertRaises(ValueError):
            svc.prepare([{"role": "user", "content": [{"type": "image", "source": "x.png"}]}], None, {})


if __name__ == "__main__":
    unittest.main()
