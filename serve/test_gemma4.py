"""serve/test_gemma4.py - Google Gemma 4 (the GGUF's chat template, a copy in tools/fixtures/gemma4_chat_template.jinja):
the template detected, thinking off by default and on through any level (<|think|> in a system turn), the reasoning read
from <|channel>thought\\n to <channel|>, the stops (<turn|>, <|tool_response>), tool declarations, calls in Gemma's
notation (<|tool_call>call:NAME{key:<|"|>text<|"|>,n:2}<tool_call|>) parsed back to OpenAI calls, a tool result round
trip, a forced call's opening - no GPU, no pack.

    python -m unittest serve.test_gemma4 -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.frontend import (ChatTemplate, OutputParser, effort_kwargs, openai_to_messages,  # noqa: E402
                            parse_gemma_calls, reasoning_tail_calls)
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

TEMPLATE = ROOT / "tools" / "fixtures" / "gemma4_chat_template.jinja"
TOOLS = [{"name": "get_weather", "description": "Weather now", "parameters": {"type": "object", "properties": {
    "city": {"type": "string", "description": "City"}, "days": {"type": "integer"}, "zip": {"type": "string"},
    "opts": {"type": "object"}}, "required": ["city"]}}]
CALL = '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>,days:2}<tool_call|>'


class GemmaTok(ByteTokenizer):
    # Gemma 4's special tokens (one id each, as in its vocabulary); <eos> is NORMAL there - found by its text
    SPECIALS = ByteTokenizer.SPECIALS + ["<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>",
                                         "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>",
                                         "<tool_response|>", '<|"|>']

    @property
    def ids(self) -> dict:
        return {"<eos>": 1}


class GemmaTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = ChatTemplate(TEMPLATE, bos_token="<bos>")

    def render(self, **kw):
        return self.t.render([{"role": "user", "content": "hi"}], **kw)

    def test_detected(self):
        self.assertTrue(self.t.gemma4)
        self.assertFalse(self.t.giga or self.t.ink or self.t.dsv4 or self.t.hy4 or self.t.raon or self.t.ernie or
                         self.t.glm_effort or self.t.ling)

    def test_thinking_off_by_default(self):
        off = "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        self.assertEqual(self.render(), off)
        for kw in (effort_kwargs("none"), {"enable_thinking": False}, effort_kwargs(False)):
            self.assertEqual(self.render(**kw), off, kw)

    def test_thinking_on(self):
        on = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n"
        for kw in (effort_kwargs("low"), effort_kwargs("high"), effort_kwargs("max"), {"enable_thinking": True}):
            self.assertEqual(self.render(**kw), on, kw)

    def test_server_thinking_flag(self):
        tok = GemmaTok()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, self.t)
        m = [{"role": "user", "content": "hi"}]
        self.assertFalse(svc.prepare(m, None, {})[1])
        self.assertFalse(svc.prepare(m, None, {"enable_thinking": False})[1])
        self.assertTrue(svc.prepare(m, None, {"reasoning_effort": "high"})[1])
        # chat_template_kwargs {"enable_thinking": true} (vLLM / llama.cpp's form) turns it on; false keeps it off
        on = openai_to_messages({"messages": m, "chat_template_kwargs": {"enable_thinking": True}})[2]
        self.assertTrue(svc.prepare(m, None, on)[1])
        off = openai_to_messages({"messages": m, "chat_template_kwargs": {"enable_thinking": False}})[2]
        self.assertFalse(svc.prepare(m, None, off)[1])

    def test_tools_declared_and_round_trip(self):
        req = {"messages": [{"role": "user", "content": "Weather in Tokyo?"},
                            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "get_weather", "arguments": '{"city": "Tokyo", "days": 2}'}}]},
                            {"role": "tool", "tool_call_id": "c1", "content": "sunny, 21C"}],
               "tools": [{"type": "function", "function": t} for t in TOOLS]}
        m, tl, kw = openai_to_messages(req)
        out = self.t.render(m, tools=tl, **kw)
        self.assertIn('<|tool>declaration:get_weather{description:<|"|>Weather now<|"|>', out)
        # the call as the model writes it, its result headed with the call's name, then (thinking off) the empty,
        # closed thought channel a fresh turn has - without it the model opened a channel and answered inside it
        self.assertTrue(out.endswith("<|turn>model\n" + CALL + '<|tool_response>response:get_weather{value:<|"|>'
                                     'sunny, 21C<|"|>}<tool_response|><|channel>thought\n<channel|>'), out[-200:])
        # thinking on after a result: the template opens the channel itself
        self.assertTrue(self.t.render(m, tools=tl, **effort_kwargs("high")).endswith("<tool_response|><|channel>thought\n"))

    def test_past_reasoning_dropped(self):
        m = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "r"},
             {"role": "user", "content": "c"}]
        out = self.t.render(m)
        self.assertIn("<|turn>model\nb<turn|>\n", out)
        self.assertNotIn("r\n<channel|>", out)


class GemmaCalls(unittest.TestCase):
    schemas = {t["name"]: t for t in TOOLS}

    def test_parse(self):
        c = parse_gemma_calls('call:get_weather{city:<|"|>Tokyo, Japan<|"|>,days:2}', self.schemas)[0]
        self.assertEqual((c.name, c.arguments), ("get_weather", {"city": "Tokyo, Japan", "days": 2}))

    def test_parse_nested_and_types(self):
        body = ('call:get_weather{city:<|"|>a{b}:c<|"|>,opts:{deep:[1,2.5,<|"|>x<|"|>,true,null],f:false},zip:007}')
        c = parse_gemma_calls(body, self.schemas)[0]
        self.assertEqual(c.arguments, {"city": "a{b}:c", "opts": {"deep": [1, 2.5, "x", True, None], "f": False},
                                       "zip": "007"})   # (zip: a string by its schema, as written)

    def test_parse_empty_and_malformed(self):
        self.assertEqual(parse_gemma_calls("call:now{}")[0].arguments, {})
        for bad in ("get_weather{}", 'call:f{a:<|"|>x}', "call:f{a:1", "call:f{a:1} trailing"):
            with self.assertRaises(ValueError, msg=bad):
                parse_gemma_calls(bad)

    def stream(self, text, step=3, **kw):
        p = OutputParser(thinking=False, tools=TOOLS, stream_tools=True, **kw)
        ev = []
        for i in range(0, len(text), step):
            ev += p.feed(text[i:i + step])
        return ev + p.finish()

    def test_stream(self):
        for step in (1, 3, 7, 1000):
            ev = self.stream("Let me check.\n" + CALL + CALL.replace("Tokyo", "Osaka"), step)
            calls = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls],
                             [("get_weather", {"city": "Tokyo", "days": 2}), ("get_weather", {"city": "Osaka", "days": 2})],
                             step)
            self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Let me check.", step)

    def test_undeclared_or_broken_is_text(self):
        for text in ('<|tool_call>call:rm_rf{path:<|"|>/<|"|>}<tool_call|>', "<|tool_call>call:get_weather{city<tool_call|>"):
            ev = self.stream(text)
            self.assertFalse([e for e in ev if e.kind == "tool_call"], text)
            self.assertEqual("".join(e.text for e in ev if e.kind == "content"), text)

    def test_quoted_in_code_is_text(self):
        text = "Write it as `" + CALL + "` in the prompt."
        ev = self.stream(text)
        self.assertFalse([e for e in ev if e.kind == "tool_call"])

    def test_reasoning_tail(self):
        ev = reasoning_tail_calls("I will call it.\n" + CALL, TOOLS)
        self.assertEqual([(e.call.name, e.call.arguments) for e in ev], [("get_weather", {"city": "Tokyo", "days": 2})])

    def test_reasoning_channel(self):
        # <|channel> is the server's (model_opens: not text); "thought\n" is the channel's name; <channel|> its end
        p = OutputParser(thinking=True, think_token=True, reason_prefix="thought\n")
        ev = p.feed("thou") + p.feed("ght") + p.feed("\nLet me think.") + p.feed("<channel|>", think_end=True) + \
            p.feed("Paris.") + p.finish()
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "Let me think.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Paris.")
        # (a prompt that opened the channel itself: no name in the output, nothing dropped)
        p = OutputParser(thinking=True, think_token=True, reason_prefix="thought\n")
        ev = p.feed("The user") + p.feed("<channel|>", think_end=True) + p.feed("Hi") + p.finish()
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "The user")


class GemmaServer(unittest.TestCase):
    """Through the server: the reasoning channel comes back as reasoning_content, a call as an OpenAI tool call."""

    @classmethod
    def setUpClass(cls):
        tok = GemmaTok()
        cls.engine = MockEngine(tok, ["<|channel>thought\nThe user asks.<channel|>It is sunny.<turn|>",
                                      CALL + "<|tool_response>"], max_context=8192)
        cls.svc = Service(cls.engine, tok, ChatTemplate(TEMPLATE, bos_token="<bos>"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, body):
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read())

    def test_stops(self):
        sp = self.svc.tok.special_tokens
        self.assertEqual(self.svc.stop_order[0], sp["<turn|>"])
        self.assertIn(sp["<|tool_response>"], self.svc.stop_ids)
        self.assertIn(1, self.svc.stop_ids)   # (<eos>)
        self.assertEqual((self.svc.think_start_id, self.svc.think_end_id), (sp["<|channel>"], sp["<channel|>"]))

    def test_thinking_then_call(self):
        self.engine.turns = 0
        code, b = self.post({"model": "m", "reasoning_effort": "high",
                             "messages": [{"role": "user", "content": "weather?"}]})
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual((msg.get("reasoning_content"), msg["content"]), ("The user asks.", "It is sunny."))
        self.assertTrue(self.engine.last_prompt)
        code, b = self.post({"model": "m", "tools": [{"type": "function", "function": t} for t in TOOLS],
                             "messages": [{"role": "user", "content": "weather?"}]})
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls")
        fn = b["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("get_weather", {"city": "Tokyo", "days": 2}))

    def test_forced_call_opening(self):
        tok = GemmaTok()
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate(TEMPLATE, bos_token="<bos>"))
        kw = {"_force_tool": "get_weather"}
        ids, thinking, _ = svc.prepare([{"role": "user", "content": "w?"}], TOOLS, kw)
        self.assertFalse(thinking)
        self.assertEqual(kw["_prefill"], "<|tool_call>call:get_weather{")
        self.assertTrue(tok.decode(ids).endswith("<|channel>thought\n<channel|><|tool_call>call:get_weather{"))


class GemmaImages(unittest.TestCase):
    """Images: the template writes one <|image|> for a picture; the prompt carries <|image>, one <|image|> a row of the
    encoder's, <image|> (llama.cpp's mtmd layout).  An <|image|> typed in a message stays text."""

    class Tok(GemmaTok):
        SPECIALS = GemmaTok.SPECIALS + ["<|image>", "<|image|>", "<image|>"]

    def setUp(self):
        import tempfile
        import serve.test_server as ts
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.tok = self.Tok()
        self.svc = Service(MockEngine(self.tok, "ok", max_context=8192), self.tok,
                           ChatTemplate(TEMPLATE, bos_token="<bos>"), vision=ts.ImageMarkers.FakeVision(self.d.name))
        self.boi, self.pad, self.eoi = (self.tok.encode(t, parse_special=True)[0]
                                        for t in ("<|image>", "<|image|>", "<image|>"))

    def ids(self, content):
        return self.svc.prepare([{"role": "user", "content": content}], None, {})[0]

    def test_rows_between_the_markers(self):
        ids = self.ids([{"type": "image", "source": "x.png"}, {"type": "text", "text": "What is this?"}])
        self.assertEqual((ids.count(self.boi), ids.count(self.pad), ids.count(self.eoi)), (1, 3, 1))   # FakeVision: 3 rows
        at = ids.index(self.boi)
        self.assertEqual(ids[at:at + 5], [self.boi] + [self.pad] * 3 + [self.eoi])
        self.assertEqual(self.tok.decode(ids), "<bos><|turn>user\n<|image>" + "<|image|>" * 3 + "<image|>What is this?"
                         "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
        self.assertEqual(self.svc.embeddings.path.read_bytes(), b"rows")

    def test_two_images(self):
        ids = self.ids([{"type": "image", "source": "a.png"}, {"type": "image", "source": "b.png"},
                        {"type": "text", "text": "Compare."}])
        self.assertEqual((ids.count(self.boi), ids.count(self.pad), ids.count(self.eoi)), (2, 6, 2))
        at = ids.index(self.boi)
        self.assertEqual(ids[at:at + 10], ([self.boi] + [self.pad] * 3 + [self.eoi]) * 2)
        self.assertEqual(self.svc.embeddings.path.read_bytes(), b"rowsrows")

    def test_a_typed_marker_is_text(self):
        typed = "the docs say <|image|> marks a picture, between <|image> and <image|>"
        ids = self.ids([{"type": "text", "text": typed}, {"type": "image", "source": "x.png"}])
        self.assertEqual((ids.count(self.boi), ids.count(self.pad), ids.count(self.eoi)), (1, 3, 1))
        self.assertIn(typed, self.tok.decode(ids))
        ids = self.ids(typed)   # (no picture at all: nothing to expand, the text as typed)
        self.assertEqual((ids.count(self.boi), ids.count(self.pad), ids.count(self.eoi)), (0, 0, 0))

    def test_no_encoder(self):
        svc = Service(MockEngine(self.tok, "ok", max_context=8192), self.tok, ChatTemplate(TEMPLATE, bos_token="<bos>"))
        with self.assertRaises(ValueError):
            svc.prepare([{"role": "user", "content": [{"type": "image", "source": "x.png"}]}], None, {})


if __name__ == "__main__":
    unittest.main()
