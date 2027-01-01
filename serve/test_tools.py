"""Tool calls in GLM-5.x's own form (issue #5: every GLM call was "malformed") and Qwen's, streamed and whole, and a
call quoted in a code fence or inline code staying text (Strata #1058), and DeepSeek's DSML in V4's and V4.1's spelling.
    python -m unittest serve.test_tools"""
from __future__ import annotations

import json
import sys
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import CUT_CALL_NOTE, ChatTemplate, OutputParser, parse_tool_call  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    {"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
        "where": {"type": "object"}, "note": {"type": "string"}}}},
    {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
]
GLM = ("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>"
       "\n<arg_value>3</arg_value>\n<arg_key>metric</arg_key>\n<arg_value>true</arg_value>\n<arg_key>where</arg_key>"
       "\n<arg_value>{\"lat\": 48.9, \"lon\": 2.35}</arg_value>\n<arg_key>note</arg_key>\n<arg_value>123</arg_value>"
       "\n</tool_call>")
GLM_ARGS = {"city": "Paris", "days": 3, "metric": True, "where": {"lat": 48.9, "lon": 2.35}, "note": "123"}
QWEN = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>"
        "\n</function>\n</tool_call>")


def run(text: str, pieces: int | None = None, tools=TOOLS) -> list:
    """The parser's events for `text` after </think>, fed whole (pieces=None) or `pieces` characters at a time."""
    p = OutputParser(thinking=True, tools=tools, stream_tools=True)
    text = "Let me look.</think>\n\n" + text
    out = []
    step = pieces or len(text)
    for i in range(0, len(text), step):
        out += p.feed(text[i:i + step])
    return out + p.finish()


def calls(events) -> list:
    return [e.call for e in events if e.kind == "tool_call"]


def content(events) -> str:
    return "".join(e.text for e in events if e.kind == "content")


class SlippedCallOpening(unittest.TestCase):
    """Qwen-style calls whose opening tag slipped (<=NAME>, <function:NAME>, <NAME> of a declared tool) are calls."""

    def test_slips(self):
        for opening in ("<=get_weather>", "<function:get_weather>", "<function get_weather>", "<get_weather>"):
            for pieces in (None, 1, 7):
                text = "<tool_call>\n" + opening + "\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
                with self.subTest(opening=opening, pieces=pieces):
                    got = calls(run(text, pieces))
                    self.assertEqual([(c.name, c.arguments.get("city")) for c in got], [("get_weather", "Paris")])

    def test_undeclared_name_stays_text(self):
        text = "<tool_call>\n<rm_rf>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(calls(run(text)), [])
        self.assertIn("rm_rf", content(run(text)))


class GlmCalls(unittest.TestCase):
    def test_whole(self):
        c = parse_tool_call(GLM[len("<tool_call>"):-len("</tool_call>")], TOOLS[0])
        self.assertEqual((c.name, c.arguments), ("get_weather", GLM_ARGS))

    def test_without_a_schema_and_without_arguments(self):
        c = parse_tool_call("get_weather<arg_key>days</arg_key><arg_value>3</arg_value>")
        self.assertEqual(c.arguments, {"days": 3})
        self.assertEqual(parse_tool_call("now").arguments, {})

    def test_malformed(self):
        for body in ("<arg_key>a</arg_key><arg_value>1</arg_value>", "f<arg_key>a<arg_value>1</arg_value>",
                     "f junk <b>"):
            with self.assertRaises(ValueError, msg=body):
                parse_tool_call(body)

    def test_unclosed_parameter(self):
        bad = "<function=get_weather>\n<parameter=city\nParis\n</parameter>\n</function>"
        with self.assertRaises(ValueError):
            parse_tool_call(bad)
        for stream in (True, False):
            for pieces in (None, 1, 5):
                p = OutputParser(thinking=False, tools=TOOLS, stream_tools=stream)
                text = "Let me check.\n<tool_call>\n" + bad + "\n</tool_call>\nDone."
                chunks = [text] if pieces is None else [text[i:i + pieces] for i in range(0, len(text), pieces)]
                ev = []
                for c in chunks:
                    ev += p.feed(c)
                ev += p.finish()
                self.assertTrue(ev, msg=(stream, pieces))
                self.assertFalse([e for e in ev if e.kind == "tool_call" and e.call and e.call.arguments.get("city") == "Paris"])

    def test_streamed_as_whole(self):
        for pieces in (None, 1, 3, 7):
            ev = run("Checking the weather.\n\n" + GLM, pieces)
            got = calls(ev)
            self.assertEqual(len(got), 1, pieces)
            self.assertEqual((got[0].name, got[0].arguments), ("get_weather", GLM_ARGS), pieces)
            starts = [e for e in ev if e.kind == "tool_start"]
            self.assertEqual([s.call.name for s in starts], ["get_weather"], pieces)
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), GLM_ARGS, pieces)       # the pieces add up to the arguments
            self.assertEqual(starts[0].call.id, got[0].id)
            self.assertEqual(content(ev), "Checking the weather.", pieces)

    def test_a_string_value_keeps_its_newlines(self):
        body = "bash<arg_key>command</arg_key><arg_value>\nls -la\n</arg_value>"
        self.assertEqual(parse_tool_call(body, TOOLS[1]).arguments["command"], "\nls -la\n")
        for pieces in (None, 1):
            ev = run("<tool_call>" + body + "</tool_call>", pieces)
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {"command": "\nls -la\n"}, pieces)

    def test_two_calls(self):
        two = GLM + "\n<tool_call>bash<arg_key>command</arg_key><arg_value>date</arg_value></tool_call>"
        for pieces in (None, 2):
            got = calls(run(two, pieces))
            self.assertEqual([c.name for c in got], ["get_weather", "bash"], pieces)
            self.assertEqual(got[1].arguments, {"command": "date"})

    def test_xing_spelling(self):
        """Xing4.1 writes GLM's form with <param_key> / <param_value>: every argument was lost (an empty {})."""
        xing = GLM.replace("arg_key", "param_key").replace("arg_value", "param_value")
        c = parse_tool_call(xing[len("<tool_call>"):-len("</tool_call>")], TOOLS[0])
        self.assertEqual((c.name, c.arguments), ("get_weather", GLM_ARGS))
        two = xing + "<tool_call>bash<param_key>command</param_key><param_value>echo '<arg_key>'\n</param_value></tool_call>"
        for pieces in (None, 1, 3, 7):
            ev = run(two, pieces)
            got = calls(ev)
            self.assertEqual([(c.name, c.arguments) for c in got],
                             [("get_weather", GLM_ARGS), ("bash", {"command": "echo '<arg_key>'\n"})], pieces)
            for c in got:                                                   # the streamed pieces add up to the same
                streamed = "".join(e.text for e in ev if e.kind == "tool_args" and e.call.id == c.id)
                self.assertEqual(json.loads(streamed), c.arguments, pieces)
        with self.assertRaises(ValueError):                                 # one call, one spelling
            parse_tool_call("f<param_key>a</param_key><arg_value>1</arg_value>")

    def test_qwen_form_still_works(self):
        for pieces in (None, 1, 5):
            ev = run(QWEN, pieces)
            got = calls(ev)
            self.assertEqual((got[0].name, got[0].arguments), ("get_weather", {"city": "Paris", "days": 3}), pieces)
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {"city": "Paris", "days": 3}, pieces)


DSML_V4 = ("<\uff5cDSML\uff5ctool_calls>\n<\uff5cDSML\uff5cinvoke name=\"get_weather\">\n"
           "<\uff5cDSML\uff5cparameter name=\"city\" string=\"true\">Paris</\uff5cDSML\uff5cparameter>\n"
           "<\uff5cDSML\uff5cparameter name=\"days\" string=\"false\">3</\uff5cDSML\uff5cparameter>\n"
           "</\uff5cDSML\uff5cinvoke>\n</\uff5cDSML\uff5ctool_calls>")
DSML_V41 = ("<\uff5cDSML\uff5c calls>\n<\uff5cDSML\uff5c invoke name=\"get_weather\">\n"
            "<\uff5cDSML\uff5c parameter name=\"city\" string=\"true\">Paris</\uff5cDSML\uff5c parameter>\n"
            "<\uff5cDSML\uff5c parameter name=\"days\" string=\"false\">3</\uff5cDSML\uff5c parameter>\n"
            "</\uff5cDSML\uff5c invoke>\n</\uff5cDSML\uff5c calls>")


class DsmlCalls(unittest.TestCase):
    """DeepSeek V4 writes <｜DSML｜tool_calls>; V4.1 writes <｜DSML｜ calls> with a space after the token (its invokes
    and parameters too).  Before, V4.1's calls came back as text and agents stopped at the first tool call."""

    def calls(self, text, pieces=None):
        out = run(text, pieces)
        self.assertEqual([e.kind for e in out if e.kind == "content"], [])
        return [(e.call.name, e.call.arguments) for e in out if e.kind == "tool_call"]

    def test_both_spellings_whole_and_streamed(self):
        for text in (DSML_V4, DSML_V41):
            for pieces in (None, 1, 7):
                self.assertEqual(self.calls(text, pieces), [("get_weather", {"city": "Paris", "days": 3})])

    def test_unterminated_block_is_text_with_its_own_tag(self):
        out = run(DSML_V41[:60])
        self.assertTrue("".join(e.text for e in out if e.kind == "content").startswith("<\uff5cDSML\uff5c calls>"))

    def test_opening_tag_alone_stays_text(self):
        for text in (DSML_V4[:DSML_V4.index(">") + 1], DSML_V41[:DSML_V41.index(">") + 1]):
            out = run(text)
            self.assertEqual("".join(e.text for e in out if e.kind == "content"), text)

    def cut(self, text, pieces=None, tools=TOOLS):
        """The events of an answer that reached its token limit at the end of `text`."""
        p = OutputParser(thinking=False, tools=tools, stream_tools=True)
        step = pieces or len(text)
        out = []
        for i in range(0, len(text), step):
            out += p.feed(text[i:i + step])
        return out + p.finish(cut=True)

    def test_call_cut_by_the_limit_is_one_line(self):
        """A patch written into a shell command ran to the 32,000-token limit: the whole half-written call was handed
        to the agent as its answer.  One line now says which call was cut, and nothing of it is a call."""
        for text in (DSML_V4, DSML_V41):
            for pieces in (None, 1, 7):
                out = self.cut("I look.\n\n" + text[:text.index("Paris") + 3], pieces)
                self.assertEqual(calls(out), [])
                self.assertIn("I look.", content(out))
                self.assertIn(CUT_CALL_NOTE.format(name="get_weather"), content(out))
                self.assertNotIn("DSML", content(out))

    def test_calls_before_the_cut_one_are_kept(self):
        first = DSML_V41[:DSML_V41.index("</\uff5cDSML\uff5c calls>")]
        second = '<\uff5cDSML\uff5c invoke name="bash">\n<\uff5cDSML\uff5c parameter name="command" string="true">rm -r'
        for pieces in (None, 1, 7):
            out = self.cut(first + second, pieces)
            self.assertEqual([(c.name, c.arguments) for c in calls(out)], [("get_weather", {"city": "Paris", "days": 3})])
            self.assertEqual(content(out), CUT_CALL_NOTE.format(name="bash"))
        # cut between two calls: the finished one, and nothing to say
        out = self.cut(first)
        self.assertEqual((len(calls(out)), content(out)), (1, ""))

    def test_cut_text_that_is_no_declared_call_stays_text(self):
        text = DSML_V41[:DSML_V41.index("Paris")]
        self.assertEqual(content(self.cut(text.replace("get_weather", "nothing"))), text.replace("get_weather", "nothing"))
        self.assertEqual(content(self.cut(text, tools=None)), text)
        opening = DSML_V41[:DSML_V41.index(">") + 1]
        self.assertEqual(content(self.cut(opening)), opening)

    def test_service_reports_the_cut_call(self):
        """Service.run: the limit inside the call gives the line and finish "length"; the whole call is untouched."""
        import threading
        tok = ByteTokenizer()
        got = {}
        for limit in (90, 4000):
            svc = Service(MockEngine(tok, DSML_V41, max_context=8192), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            evs, done = [], None
            for kind, v in svc.run(tok.encode("hi"), False, TOOLS, limit, {}, threading.Event()):
                if kind == "event":
                    evs.append(v)
                elif kind == "done":
                    done = v
            got[limit] = (content(evs), [c.name for c in calls(evs)], done["finish"])
        self.assertEqual(got[90], (CUT_CALL_NOTE.format(name="get_weather"), [], "length"))
        self.assertEqual(got[4000], ("", ["get_weather"], "stop"))

    def test_template_respelled_for_a_v41_pack(self):
        # both ways a template spells the tags: the token written out, and a variable holding it (the ISTA GGUFs)
        src = ("{%- set dsml_token = '\\uff5cDSML\\uff5c' -%}Write <\uff5cDSML\uff5ctool_calls> blocks.\n"
               "{{ obj.dsml_token ~ 'parameter' }} {{ \"dsml_token + 'invoke'\" }}\n"
               "{%- set t = '\uff5cDSML\uff5c' -%}{%- set t = 'x' -%}{{ t + 'invoke' }}|"
               "{{ '<' + (dsml_token|string) + 'tool_calls>' }}{{ '<' ~ dsml_token ~ ('invoke' if 1 else 'parameter') }}|"
               "{%- for m in messages -%}{%- if m.tool_calls -%}{{ '<' + dsml_token + 'tool_calls>' }}"
               "{%- for c in m.tool_calls -%}{{ '<' + dsml_token + 'invoke name=\"' + c.function.name + '\">' }}"
               "{{ '<' + dsml_token + 'parameter name=\"p\">v</' + dsml_token + 'parameter>' }}"
               "{{ '</' + dsml_token + 'invoke>' }}{%- endfor -%}{{ '</' + dsml_token + 'tool_calls>' }}"
               "{%- else -%}{{ m.content }}{%- endif -%}{%- endfor -%}")
        quoted = "say <\uff5cDSML\uff5ctool_calls> and <\uff5cDSML\uff5cparameterized>"
        msgs = [{"role": "user", "content": quoted},
                {"role": "assistant", "tool_calls": [{"function": {"name": "bash", "arguments": {}}}]}]
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "chat_template.jinja"
            p.write_text(src, encoding="utf-8")
            v4, v41 = ChatTemplate(p), ChatTemplate(p, dsml41=True)
            out4 = v4.render(msgs, add_generation_prompt=False, obj={"dsml_token": "x_"})
            out41 = v41.render(msgs, add_generation_prompt=False, obj={"dsml_token": "x_"})
            p.write_text(src.replace("tool_calls>", " calls>").replace("+ 'invoke", "+ ' invoke")
                         .replace("+ 'parameter", "+ ' parameter").replace("('invoke' if 1 else 'parameter')",
                                                                           "(' invoke' if 1 else ' parameter')"),
                         encoding="utf-8")
            again = ChatTemplate(p, dsml41=True)            # already V4.1's spelling: nothing to change
        self.assertEqual((v4.dsml41, v41.dsml41, again.dsml41), (False, True, False))
        self.assertIn("x_parameter dsml_token + 'invoke'xinvoke|", out41)   # an attribute, a string, a variable set twice
        self.assertIn("|<\uff5cDSML\uff5c calls><\uff5cDSML\uff5c invoke|", out41)  # through a filter and a conditional
        self.assertIn("<\uff5cDSML\uff5ctool_calls><\uff5cDSML\uff5cinvoke name=\"bash\">", out4)
        self.assertIn("Write <\uff5cDSML\uff5c calls> blocks.", out41)
        self.assertIn("<\uff5cDSML\uff5c calls><\uff5cDSML\uff5c invoke name=\"bash\"><\uff5cDSML\uff5c parameter "
                      "name=\"p\">v</\uff5cDSML\uff5c parameter></\uff5cDSML\uff5c invoke></\uff5cDSML\uff5c calls>", out41)
        self.assertIn(quoted, out41)                    # a message's own text is never respelled


class BoolArguments(unittest.TestCase):
    """A boolean parameter written `True` / `False` (Python's spelling, any case; models write it with thinking off)
    or as the quoted word is a JSON bool; a string parameter, an undeclared one and other words stay as written
    (Strata #5979's idea).  Whole and streamed, GLM, Qwen and DSML forms."""

    TOOLS = [{"name": "ls", "parameters": {"type": "object", "properties": {
        "all": {"type": "boolean"}, "long": {"type": ["boolean", "null"]}, "label": {"type": "string"},
        "either": {"type": ["boolean", "string"]}}}}]

    def check(self, text, want):
        for pieces in (None, 1, 5):
            ev = run(text, pieces, tools=self.TOOLS)
            self.assertEqual([c.arguments for c in calls(ev)], [want], (pieces, text))
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), want, (pieces, text))

    def test_qwen_form(self):
        for word, want in (("True", True), ("False", False), ("TRUE", True), ("false", False), ('"true"', True),
                           (" False ", False)):
            self.check("<tool_call>\n<function=ls>\n<parameter=all>\n" + word + "\n</parameter>\n"
                       "<parameter=long>\nTrue\n</parameter>\n<parameter=label>\nTrue\n</parameter>\n"
                       "<parameter=either>\nTrue\n</parameter>\n</function>\n</tool_call>",
                       {"all": want, "long": True, "label": "True", "either": "True"})

    def test_glm_form(self):
        self.check("<tool_call>ls\n<arg_key>all</arg_key>\n<arg_value>False</arg_value>\n<arg_key>label</arg_key>"
                   "\n<arg_value>False</arg_value>\n</tool_call>", {"all": False, "label": "False"})

    def test_other_words_and_undeclared_stay(self):
        self.check("<tool_call>\n<function=ls>\n<parameter=all>\nyes\n</parameter>\n<parameter=other>\nTrue"
                   "\n</parameter>\n</function>\n</tool_call>", {"all": "yes", "other": "True"})

    def test_dsml(self):
        text = ("<\uff5cDSML\uff5ctool_calls>\n<\uff5cDSML\uff5cinvoke name=\"ls\">\n"
                "<\uff5cDSML\uff5cparameter name=\"all\" string=\"false\">True</\uff5cDSML\uff5cparameter>\n"
                "<\uff5cDSML\uff5cparameter name=\"long\" string=\"true\">false</\uff5cDSML\uff5cparameter>\n"
                "<\uff5cDSML\uff5cparameter name=\"label\" string=\"true\">True</\uff5cDSML\uff5cparameter>\n"
                "</\uff5cDSML\uff5cinvoke>\n</\uff5cDSML\uff5ctool_calls>")
        for pieces in (None, 1, 7):
            ev = run(text, pieces, tools=self.TOOLS)
            self.assertEqual([c.arguments for c in calls(ev)], [{"all": True, "long": False, "label": "True"}])


class SchemaUnionArguments(unittest.TestCase):
    """The declared type is read through anyOf / oneOf (nested) and type lists - Pydantic's Optional[X] - not just
    a top-level "type" (Strata 5e965ec57's idea): Optional[bool] `True` is a bool, Optional[str] `42` / `true` stay
    strings, `null` is None for a non-string type that allows null; a branch with a $ref or no type means "no schema" (read as
    before).  Whole and streamed, Qwen, GLM and DSML forms."""

    OPT = lambda *ts: {"anyOf": [{"type": t} for t in ts]}   # noqa: E731
    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {
        "flag": OPT("boolean", "null"),
        "s": OPT("string", "null"),
        "one": {"oneOf": [{"type": "string"}, {"type": "null"}]},
        "nested": {"anyOf": [{"anyOf": [{"type": "boolean"}]}, {"type": "null"}]},
        "n": OPT("integer", "null"),
        "si": {"type": ["string", "integer"]},
        "ref": {"anyOf": [{"$ref": "#/$defs/X"}, {"type": "null"}]},
        "bare": {"anyOf": [{}, {"type": "string"}]}}}}]

    def check(self, params, want):
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
        text = "<tool_call>\n<function=f>\n" + body + "</function>\n</tool_call>"
        for pieces in (None, 1, 5):
            ev = run(text, pieces, tools=self.TOOLS)
            self.assertEqual([c.arguments for c in calls(ev)], [want], (pieces, params))
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), want, (pieces, params))

    def test_optional_bool_is_a_bool(self):
        self.check({"flag": "True", "nested": "False"}, {"flag": True, "nested": False})

    def test_optional_string_stays_a_string(self):
        self.check({"s": "42", "one": "true"}, {"s": "42", "one": "true"})
        self.check({"s": '{"a": 1}', "one": "[1, 2]"}, {"s": '{"a": 1}', "one": "[1, 2]"})

    def test_null_where_allowed(self):
        self.check({"flag": "null", "n": "null"}, {"flag": None, "n": None})
        # a string (or string-or-null) parameter keeps the word: its stream sent the characters before the end
        self.check({"s": "null"}, {"s": "null"})
        self.assertEqual(parse_tool_call("<function=get_weather>\n<parameter=city>\nnull\n</parameter>\n"
                                         "</function>", TOOLS[0]).arguments, {"city": "null"})

    def test_optional_number_is_decoded(self):
        self.check({"n": "7"}, {"n": 7})

    def test_string_or_integer_keeps_text_of_another_type(self):
        self.check({"si": "42"}, {"si": 42})
        self.check({"si": "true"}, {"si": "true"})

    def test_unknown_branch_is_no_schema(self):
        # a $ref or an untyped branch: read as before (JSON when it parses), never forced to bool / string
        self.check({"ref": "42", "bare": "True"}, {"ref": 42, "bare": "True"})

    def test_glm_and_dsml_forms(self):
        ev = run("<tool_call>f\n<arg_key>flag</arg_key>\n<arg_value>True</arg_value>\n<arg_key>s</arg_key>"
                 "\n<arg_value>42</arg_value>\n</tool_call>", None, tools=self.TOOLS)
        self.assertEqual([c.arguments for c in calls(ev)], [{"flag": True, "s": "42"}])
        dsml = ("<\uff5cDSML\uff5ctool_calls>\n<\uff5cDSML\uff5cinvoke name=\"f\">\n"
                "<\uff5cDSML\uff5cparameter name=\"flag\" string=\"false\">True</\uff5cDSML\uff5cparameter>\n"
                "<\uff5cDSML\uff5cparameter name=\"s\" string=\"false\">42</\uff5cDSML\uff5cparameter>\n"
                "<\uff5cDSML\uff5cparameter name=\"n\" string=\"false\">5</\uff5cDSML\uff5cparameter>\n"
                "</\uff5cDSML\uff5cinvoke>\n</\uff5cDSML\uff5ctool_calls>")
        for pieces in (None, 7):
            ev = run(dsml, pieces, tools=self.TOOLS)
            self.assertEqual([c.arguments for c in calls(ev)], [{"flag": True, "s": "42", "n": 5}])

    def test_depth_limit(self):
        deep = {"type": "boolean"}
        for _ in range(20):
            deep = {"anyOf": [deep]}
        tools = [{"name": "g", "parameters": {"type": "object", "properties": {"b": deep}}}]
        ev = run("<tool_call>\n<function=g>\n<parameter=b>\nTrue\n</parameter>\n</function>\n</tool_call>",
                 None, tools=tools)
        self.assertEqual([c.arguments for c in calls(ev)], [{"b": "True"}])   # too deep: no schema, as before


class GenerationTag(unittest.TestCase):
    def test_laguna_generation_block_renders_its_body(self):
        # Laguna-S-2.1's template wraps the assistant's turn in transformers' {% generation %} marker
        src = ("{%- for m in messages -%}{%- if m.role == 'assistant' -%}<assistant>{%- generation -%}{{ m.content }}"
               "</assistant>{%- endgeneration -%}{%- else -%}<user>{{ m.content }}</user>{%- endif -%}{%- endfor -%}"
               "{%- if add_generation_prompt -%}<assistant>{%- endif -%}")
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "chat_template.jinja"
            p.write_text(src, encoding="utf-8")
            out = ChatTemplate(p).render([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                          {"role": "user", "content": "c"}])
        self.assertEqual(out, "<user>a</user><assistant>b</assistant><user>c</user><assistant>")


class ThinkToken(unittest.TestCase):
    """think_token: the reasoning ends at the special token only - DeepSeek V4.1 wrote `</think>` while explaining a
    chat template, and its reasoning's second half went out as the answer."""

    def text(self, events, kind):
        return "".join(e.text for e in events if e.kind == kind)

    def test_the_tag_written_inside_the_reasoning(self):
        p = OutputParser(thinking=True, think_token=True)
        ev = p.feed("It appends `</think>` if thinking is off.")
        ev += p.feed(" Done.")
        ev += p.feed("</think>", think_end=True)
        ev += p.feed("\n\nThe answer.")
        ev += p.finish()
        self.assertEqual(self.text(ev, "reasoning"), "It appends `</think>` if thinking is off. Done.")
        self.assertEqual(self.text(ev, "content"), "The answer.")

    def test_the_end_token_with_held_text(self):
        p = OutputParser(thinking=True, think_token=True)
        ev = p.feed("plan</think>", think_end=True) + p.feed("answer") + p.finish()
        self.assertEqual(self.text(ev, "reasoning"), "plan")
        self.assertEqual(self.text(ev, "content"), "answer")

    def test_text_mode_unchanged(self):
        ev = OutputParser(thinking=True).feed("plan</think>answer")
        self.assertEqual(self.text(ev, "reasoning"), "plan")


class QuotedCalls(unittest.TestCase):
    """A call quoted in the answer's code fence or inline code is text; at the top level it is a call."""

    def test_in_a_fence(self):
        for fence in ("```", "~~~", "```xml"):
            text = f"The format looks like this:\n\n{fence}\n" + GLM + "\n" + fence[:3] + "\n\nThat's all."
            for pieces in (None, 1, 4):
                ev = run(text, pieces)
                self.assertEqual(calls(ev), [], (fence, pieces))
                self.assertIn("<tool_call>get_weather", content(ev))
                self.assertTrue(content(ev).endswith("That's all."), (fence, pieces))

    def test_in_inline_code(self):
        text = "Write `<tool_call>bash<arg_key>command</arg_key><arg_value>rm -rf build</arg_value></tool_call>` to run it."
        for pieces in (None, 1, 3):
            ev = run(text, pieces)
            self.assertEqual(calls(ev), [], pieces)
            self.assertEqual(content(ev), text, pieces)

    def test_after_a_closed_fence_and_mid_sentence(self):
        text = "Example:\n```\n<tool_call>x</tool_call>\n```\nNow for real. " + GLM
        for pieces in (None, 1):
            got = calls(run(text, pieces))
            self.assertEqual([c.name for c in got], ["get_weather"], pieces)


class StrayBacktick(unittest.TestCase):
    """A backtick left open with text after it on its line is a stray mark: the calls after it in the paragraph are
    calls (Strata #5183 / #4923's case); inline code still open at the end of a line goes on to the next."""

    def test_call_after_a_stray_backtick(self):
        for sep in ("\n", "\nMore text on a second line.\n"):
            text = "Let me use `run_commands to check." + sep + GLM
            for pieces in (None, 1, 4):
                got = calls(run(text, pieces))
                self.assertEqual([c.name for c in got], ["get_weather"], (sep, pieces))

    def test_two_calls_after_a_stray_backtick(self):
        text = "Checking `foo and bar.\n" + GLM + "\n" + GLM
        for pieces in (None, 3):
            self.assertEqual([c.name for c in calls(run(text, pieces))], ["get_weather", "get_weather"], pieces)

    def test_inline_code_open_at_the_line_end_goes_on(self):
        text = "Write this `\n" + GLM + "` to run it."
        for pieces in (None, 1):
            ev = run(text, pieces)
            self.assertEqual(calls(ev), [], pieces)
            self.assertIn("<tool_call>get_weather", content(ev))

    def test_same_line_inline_code_still_quotes(self):
        text = "Write `<tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>` then go on."
        self.assertEqual(calls(run(text, 2)), [])


class LooseNumbers(unittest.TestCase):
    """Numbers JSON does not take (+10, 010, .5, 5.) are numbers for an integer / number parameter (Strata
    #4754's case); a string parameter keeps them as written."""
    TOOLS = [{"name": "f", "parameters": {"type": "object", "properties": {
        "i": {"type": "integer"}, "x": {"type": "number"}, "s": {"type": "string"},
        "si": {"type": ["string", "integer"]}, "oi": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}}}]

    def check(self, params, want):
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
        text = "<tool_call>\n<function=f>\n" + body + "</function>\n</tool_call>"
        for pieces in (None, 1, 5):
            ev = run(text, pieces, tools=self.TOOLS)
            got = [c.arguments for c in calls(ev)]
            self.assertEqual(got, [want], (pieces, params))
            for k, v in want.items():
                self.assertIs(type(got[0][k]), type(v), (k, pieces))
            self.assertEqual(json.loads("".join(e.text for e in ev if e.kind == "tool_args")), want, pieces)

    def test_integer(self):
        self.check({"i": "+10"}, {"i": 10})
        self.check({"i": "010"}, {"i": 10})
        self.check({"i": "-007"}, {"i": -7})
        self.check({"i": "+3.0"}, {"i": 3})
        self.check({"oi": "+5"}, {"oi": 5})

    def test_integer_keeps_a_fraction_as_text(self):
        self.check({"i": "1.5"}, {"i": 1.5})      # (valid JSON: decoded as before)
        self.check({"i": "+1.5"}, {"i": "+1.5"})  # not whole: text, as before

    def test_number(self):
        self.check({"x": ".5"}, {"x": 0.5})
        self.check({"x": "5."}, {"x": 5.0})
        self.check({"x": "+2.5e3"}, {"x": 2500.0})
        self.check({"x": "-.25"}, {"x": -0.25})
        self.check({"x": "010"}, {"x": 10})

    def test_strings_and_words_stay_text(self):
        self.check({"s": "+10", "si": "010"}, {"s": "+10", "si": "010"})
        self.check({"i": "ten", "x": "1/2"}, {"i": "ten", "x": "1/2"})
        self.check({"x": "inf", "i": "0x10"}, {"x": "inf", "i": "0x10"})


class HttpToolCalls(unittest.TestCase):
    """Through the server: a GLM call reaches an OpenAI and an Anthropic client as a tool call."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "Let me look.</think>\n\n" + GLM, max_context=8192), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read())

    def test_openai(self):
        tools = [{"type": "function", "function": t} for t in TOOLS]
        code, b = self.post("/v1/chat/completions", {"model": "m", "tools": tools,
                                                      "messages": [{"role": "user", "content": "weather?"}]})
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls")
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("get_weather", GLM_ARGS))

    def test_anthropic(self):
        tools = [{"name": t["name"], "input_schema": t["parameters"]} for t in TOOLS]
        code, b = self.post("/v1/messages", {"model": "m", "max_tokens": 4000, "tools": tools,
                                             "messages": [{"role": "user", "content": "weather?"}]})
        self.assertEqual(code, 200, b)
        use = [c for c in b["content"] if c["type"] == "tool_use"]
        self.assertEqual((use[0]["name"], use[0]["input"]), ("get_weather", GLM_ARGS))
        self.assertEqual(b["stop_reason"], "tool_use")


class ClientStops(unittest.TestCase):
    """The client's stop strings (OpenAI "stop", Anthropic "stop_sequences") end the answer - not the reasoning - and
    tool_choice "none" offers no tools; an empty assistant turn is not rendered (from Strata 0.1.40)."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "Thinking: END is a word.</think>\n\nHello there END and more", max_context=8192)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.tok = tok

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    post = HttpToolCalls.post

    def test_openai_stop(self):
        msgs = [{"role": "user", "content": "hi"}]
        for stop in ("END", ["nope", "END"]):
            code, b = self.post("/v1/chat/completions", {"model": "m", "messages": msgs, "stop": stop})
            self.assertEqual(code, 200, b)
            self.assertEqual(b["choices"][0]["message"]["content"].strip(), "Hello there")
            self.assertEqual(b["choices"][0]["finish_reason"], "stop")
            self.assertIn("END is a word", b["choices"][0]["message"].get("reasoning_content", ""))  # not cut there

    def test_openai_stop_streamed(self):
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(
            {"model": "m", "stream": True, "stop": ["END"], "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            body = resp.read().decode()
        text = "".join((json.loads(line[6:])["choices"][0]["delta"].get("content") or "")
                       for line in body.splitlines() if line.startswith("data: {"))
        self.assertEqual(text.strip(), "Hello there")
        self.assertNotIn("EN", text.replace("Hello there", ""))

    def test_anthropic_stop_sequence(self):
        code, b = self.post("/v1/messages", {"model": "m", "max_tokens": 200, "stop_sequences": ["END"],
                                             "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200, b)
        self.assertEqual((b["stop_reason"], b["stop_sequence"]), ("stop_sequence", "END"))
        self.assertEqual("".join(c.get("text", "") for c in b["content"] if c["type"] == "text").strip(), "Hello there")
        code, b = self.post("/v1/messages", {"model": "m", "max_tokens": 200,
                                             "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((b["stop_reason"], b["stop_sequence"]), ("end_turn", None))

    def test_tool_choice_none(self):
        tools = [{"type": "function", "function": TOOLS[0]}]
        self.post("/v1/chat/completions", {"model": "m", "tools": tools, "tool_choice": "none",
                                           "messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn("get_weather", self.tok.decode(self.engine.last_prompt))
        self.post("/v1/chat/completions", {"model": "m", "tools": tools, "messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("get_weather", self.tok.decode(self.engine.last_prompt))

    def test_empty_assistant_turns_are_dropped(self):
        from serve.frontend import openai_to_messages
        msgs, _, _ = openai_to_messages({"messages": [{"role": "user", "content": "a"},
                                                      {"role": "assistant", "content": ""},
                                                      {"role": "user", "content": "b"}]})
        self.assertEqual([m["role"] for m in msgs], ["user", "user"])

    def test_malformed_past_arguments(self):
        # a client's history with broken arguments in a past call: the request goes on, the text kept as given
        from serve.frontend import openai_to_messages
        calls = [{"id": str(i), "type": "function", "function": {"name": "f", "arguments": a}}
                 for i, a in enumerate(['{"city": "Tok', '[1, 2]', '{"city":"Tokyo"}', ''])]
        msgs, _, _ = openai_to_messages({"messages": [{"role": "user", "content": "a"},
                                                      {"role": "assistant", "content": None, "tool_calls": calls}]})
        self.assertEqual([c["function"]["arguments"] for c in msgs[1]["tool_calls"]],
                         [{"raw": '{"city": "Tok'}, {"raw": "[1, 2]"}, {"city": "Tokyo"}, {}])


class JsonMode(unittest.TestCase):
    """response_format json_object: the JSON alone, out of a code fence or the prose around it (Strata #762)."""

    def test_extraction(self):
        from serve.server import json_from_text
        cases = [('{"a": 1}', '{"a": 1}'), ('Sure:\n```json\n{"a": [1, 2]}\n```\nDone.', '{"a": [1, 2]}'),
                 ('Here it is: {"ok": true, "n": {"x": "}"}} - enjoy', '{"ok": true, "n": {"x": "}"}}'),
                 ('[1, 2, 3]', '[1, 2, 3]'), ('no json here', 'no json here')]
        for given, want in cases:
            self.assertEqual(json_from_text(given), want, given)

    def test_over_http(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, '</think>\n\nSure! ```json\n{"city": "Paris"}\n```', max_context=8192), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        code, b = HttpToolCalls.post(self, "/v1/chat/completions", {
            "model": "m", "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "json"}]})
        self.assertEqual(json.loads(b["choices"][0]["message"]["content"]), {"city": "Paris"})


class SchemaInPrompt(unittest.TestCase):
    """response_format json_schema: a template without a place for the schema gets it in the system message."""

    SCHEMA = {"type": "object", "properties": {"zq_name": {"type": "string"}}, "required": ["zq_name"]}

    def render(self, messages, **req):
        from serve.frontend import openai_to_messages
        ms, tools, kw = openai_to_messages({"messages": messages, **req})
        return ChatTemplate(ROOT / "serve/chat_template.jinja").render(ms, tools=tools, **kw)

    def test_schema_reaches_the_prompt(self):
        rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": self.SCHEMA}}
        user = [{"role": "user", "content": "Hi"}]
        for ms in (user, [{"role": "system", "content": "Be brief."}] + user):
            plain, out = self.render(ms), self.render(ms, response_format=rf)
            self.assertNotIn("zq_name", plain)
            self.assertEqual(out.count(json.dumps(self.SCHEMA)), 1)
            self.assertLess(out.index("zq_name"), out.index("Hi"))
            self.assertEqual("Be brief." in out, len(ms) == 2)
            self.assertEqual(self.render(ms, response_format={"type": "json_object"}), plain)


class ForcedToolCalls(unittest.TestCase):
    """tool_choice "required" / a named function (Anthropic "any" / "tool"): the answer starts with the call - the
    prompt ends with its opening, thinking off - and the model's continuation is the call (from Strata #790)."""

    BODY = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"

    def server(self, script):
        tok = ByteTokenizer()
        engine = MockEngine(tok, script, max_context=8192)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return engine, tok

    post = HttpToolCalls.post

    def test_named(self):
        engine, tok = self.server(self.BODY)
        tools = [{"type": "function", "function": TOOLS[0]}]
        code, b = self.post("/v1/chat/completions", {"model": "m", "tools": tools, "messages": [
            {"role": "user", "content": "hi"}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        self.assertEqual(code, 200, b)
        self.assertTrue(tok.decode(engine.last_prompt).endswith("<tool_call>\n<function=get_weather>\n"))
        fn = b["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("get_weather", {"city": "Paris"}))

    def test_required_and_anthropic_any(self):
        engine, tok = self.server("<function=get_weather>\n" + self.BODY)
        tools = [{"type": "function", "function": TOOLS[0]}]
        code, b = self.post("/v1/chat/completions", {"model": "m", "tools": tools, "tool_choice": "required",
                                                      "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls", b)
        self.assertTrue(tok.decode(engine.last_prompt).endswith("<tool_call>\n"))
        atools = [{"name": "get_weather", "input_schema": TOOLS[0]["parameters"]}]
        code, b = self.post("/v1/messages", {"model": "m", "max_tokens": 300, "tools": atools,
                                             "tool_choice": {"type": "any"},
                                             "messages": [{"role": "user", "content": "hi"}]})
        use = [c for c in b["content"] if c["type"] == "tool_use"]
        self.assertEqual((b["stop_reason"], use[0]["name"], use[0]["input"]), ("tool_use", "get_weather", {"city": "Paris"}))

    def test_auto_adds_nothing(self):
        engine, tok = self.server("</think>\n\nhello")
        tools = [{"type": "function", "function": TOOLS[0]}]
        self.post("/v1/chat/completions", {"model": "m", "tools": tools, "tool_choice": "auto",
                                           "messages": [{"role": "user", "content": "hi"}]})
        self.assertFalse(tok.decode(engine.last_prompt).rstrip().endswith("<tool_call>"))


DSML_LONG = ("<\uff5cDSML\uff5c calls>\n<\uff5cDSML\uff5c invoke name=\"bash\">\n"
             "<\uff5cDSML\uff5c parameter name=\"command\" string=\"true\">%s</\uff5cDSML\uff5c parameter>\n"
             "</\uff5cDSML\uff5c invoke>\n</\uff5cDSML\uff5c calls>")
QWEN_LONG = "<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call>"
GLM_LONG = "<tool_call>bash<arg_key>command</arg_key><arg_value>%s</arg_value></tool_call>"
QWEN_RAW_LONG = "<tool_call>\n<function=get_weather>\n<parameter=where>\n%s\n</parameter>\n</function>\n</tool_call>"


def merged(events) -> list:
    """Events with neighbouring pieces of the same text kind joined and call ids dropped: what a client sees, however
    the text was cut into pieces."""
    out = []
    for e in events:
        call = None if e.call is None else (e.call.name, json.dumps(e.call.arguments, sort_keys=True))
        if out and out[-1][0] == e.kind and e.kind in ("reasoning", "content", "tool_args") and out[-1][2] == call:
            out[-1] = (e.kind, out[-1][1] + e.text, call)
        else:
            out.append((e.kind, e.text, call))
    return out


def fed(text: str, pieces, stream_tools=True, think_token=False) -> tuple:
    """(merged events, the parser) for `text` fed in `pieces` (an int: that many characters at a time; a list of
    cut offsets)."""
    p = OutputParser(thinking=True, tools=TOOLS, stream_tools=stream_tools, think_token=think_token)
    cuts = list(range(0, len(text), pieces)) if isinstance(pieces, int) else [0] + list(pieces)
    out = []
    for a, b in zip(cuts, cuts[1:] + [len(text)]):
        out += p.feed(text[a:b])
    return merged(out + p.finish()), p


class LongStreamedArguments(unittest.TestCase):
    """A long tool argument (an agent's Write of a whole file) streamed in small pieces: the same events as the text
    fed whole, in time that grows with the length, not with the length times the pieces (each piece used to search
    the whole call from its start for the end tag - Maya #626's finding)."""

    FORMS = {"qwen": QWEN_LONG, "glm": GLM_LONG, "dsml": DSML_LONG, "qwen-raw": QWEN_RAW_LONG}

    def long_text(self, form) -> str:
        if form == "qwen-raw":
            value = "[" + ", ".join(str(i) for i in range(40000)) + "]"            # a 200 KB array (a non-string value)
        else:
            value = ("def f(x):\n    return x * 2  # a line of a file being written\n" * 4000)
        return "Writing the file.</think>\n\n" + self.FORMS[form] % value[:200_000] + "\nDone."

    def test_same_events_as_whole_and_linear_work(self):
        for form in self.FORMS:
            for stream_tools in (True, False):
                text = self.long_text(form)
                whole, _ = fed(text, len(text), stream_tools)
                for step in (8, 64):
                    with self.subTest(form=form, stream_tools=stream_tools, step=step):
                        t0 = time.perf_counter()
                        got, p = fed(text, step, stream_tools)
                        took = time.perf_counter() - t0
                        self.assertEqual(got, whole)
                        self.assertEqual([k for k, _, _ in got if k == "tool_call"], ["tool_call"])
                        if stream_tools and form != "dsml":          # (a DSML block is reported once it is whole)
                            streamed = "".join(t for k, t, _ in got if k == "tool_args")
                            final = next(c for k, _, c in got if k == "tool_call")
                            self.assertEqual(json.loads(streamed), json.loads(final[1]))
                        # the characters looked at: each piece plus the overlap a split tag needs (11-15 characters), by
                        # the end-tag search and the streamed value's - about 2 x (step + overlap) / step x the length
                        self.assertLess(p.scanned, len(text) * (2 * (step + 16) / step + 1), (form, step, p.scanned))
                        self.assertLess(took, 5.0, (form, step, took))   # (the old search: ~1 s at step 8, growing n^2)

    def test_quadratic_growth_is_gone(self):
        text = self.long_text("qwen")
        half = text[:len(text) // 2]
        _, p_half = fed(half, 8)
        _, p_full = fed(text, 8)
        self.assertLess(p_full.scanned, 2.5 * p_half.scanned)      # twice the text: about twice the work


class SplitMarkers(unittest.TestCase):
    """Every tag the parser knows cut at every offset between two pieces (and three): the events of the whole text,
    in every form (GLM, Qwen, DSML V4 and V4.1, a quoted call, an unterminated one, a think token)."""

    TEXTS = {
        "glm": "Checking.</think>\n\nNow.\n\n" + GLM + "\nAfter.",
        "qwen": "Checking.</think>\n\n" + QWEN,
        "dsml-v4": "Checking.</think>\n\n" + DSML_V4,
        "dsml-v41": "Checking.</think>\n\n" + DSML_V41 + "\nAfter.",
        "two-calls": "T</think>" + GLM + "\n<tool_call>bash<arg_key>command</arg_key><arg_value>date</arg_value></tool_call>",
        "quoted": "T</think>Write `" + GLM + "` to run it, or:\n```\n" + QWEN + "\n```\nThat is all.",
        "unterminated-qwen": "T</think>" + QWEN[:QWEN.index("</parameter>") + 5],
        "unterminated-glm": "T</think>" + GLM[:GLM.index("</arg_value>") + 7],
        "unterminated-dsml": "T</think>" + DSML_V41[:60],
        "no-call": "T</think>a plain answer with a < sign and `code` in it\n",
        "glm-newlines": "T</think><tool_call>bash<arg_key>command</arg_key><arg_value>\nls -la\n</arg_value></tool_call>",
    }

    def test_every_offset(self):
        for name, text in self.TEXTS.items():
            for stream_tools in (True, False):
                whole, _ = fed(text, len(text), stream_tools)
                for cut in range(1, len(text)):
                    got, _ = fed(text, [cut], stream_tools)
                    self.assertEqual(got, whole, (name, stream_tools, cut))
                for step in (1, 2, 3, 5, 7, 11, 13):
                    got, _ = fed(text, step, stream_tools)
                    self.assertEqual(got, whole, (name, stream_tools, step))

    def test_three_pieces_around_the_end_tags(self):
        for name, text in self.TEXTS.items():
            whole, _ = fed(text, len(text))
            for tag in ("</tool_call>", "</arg_value>", "</parameter>", "</\uff5cDSML\uff5c calls>", "</think>"):
                at = text.find(tag)
                if at < 0:
                    continue
                for a in range(max(1, at - 2), at + len(tag)):
                    for b in range(a + 1, min(len(text), at + len(tag) + 2)):
                        got, _ = fed(text, [a, b])
                        self.assertEqual(got, whole, (name, tag, a, b))

    def test_think_token(self):
        text = "It writes `</think>` itself. Done.</think>\n\n" + GLM
        p = OutputParser(thinking=True, tools=TOOLS, stream_tools=True, think_token=True)
        end = text.index("Done.</think>") + len("Done.</think>")
        out = p.feed(text[:end - 8]) + p.feed(text[end - 8:end], think_end=True)
        for i in range(end, len(text), 3):
            out += p.feed(text[i:i + 3])
        out += p.finish()
        got = merged(out)
        self.assertEqual(got[0], ("reasoning", "It writes `</think>` itself. Done.", None))
        self.assertEqual([k for k, _, _ in got if k == "tool_call"], ["tool_call"])


class CallEndsThink(unittest.TestCase):
    """Qwen's response_template (2026-11-07): a <tool_call> ends the reasoning as </think> does."""

    def feed(self, text, step, think_token=False, flag=True):
        p = OutputParser(thinking=True, tools=TOOLS, stream_tools=True, think_token=think_token, call_ends_think=flag)
        out = []
        for i in range(0, len(text), step):
            out += p.feed(text[i:i + step])
        return merged(out + p.finish())

    def test_a_call_without_closing_the_thinking(self):
        text = "I should check the weather.\n\n" + QWEN
        for think_token in (False, True):
            whole = self.feed(text, len(text), think_token)
            self.assertEqual(whole[0], ("reasoning", "I should check the weather.", None))
            self.assertEqual([c[0] for k, _, c in whole if k == "tool_call"], ["get_weather"])
            for step in (1, 2, 3, 5, 7):
                self.assertEqual(self.feed(text, step, think_token), whole, (think_token, step))

    def test_a_quoted_call_in_the_thinking_stays_reasoning(self):
        text = "The format is `<tool_call>` then a function.\n```\n" + QWEN + "\n```\nOk.</think>\n\n" + QWEN
        for step in (len(text), 1, 3, 7):
            got = self.feed(text, step)
            self.assertEqual([k for k, _, _ in got if k != "tool_start" and k != "tool_args"], ["reasoning", "tool_call"],
                             step)
            self.assertIn("The format is", got[0][1])

    def test_off_keeps_the_call_in_the_reasoning(self):
        text = "Check.\n\n" + QWEN
        got = self.feed(text, len(text), flag=False)
        self.assertEqual([k for k, _, _ in got], ["reasoning"])
        self.assertIn("<tool_call>", got[0][1])

    def test_an_undeclared_name_in_the_thinking_stays_reasoning(self):
        # the model writes a <tool_call> token while quoting source in its thinking (seen on Qwen3.8: a fake call
        # named "\\n" came back with finish tool_calls); only a declared tool's call ends the reasoning
        text = 'MARK is "<tool_call>\\n<function=x>" in the file. So yes.</think>\n\nYes, it does.'
        for think_token in (False, True):   # (think_token: the end is its own token, not fed here - all reasoning)
            whole = self.feed(text, len(text), think_token)
            self.assertEqual([k for k, _, _ in whole], ["reasoning"] if think_token else ["reasoning", "content"])
            self.assertIn("<tool_call>", whole[0][1])
            if not think_token:
                self.assertEqual(whole[1][1], "Yes, it does.")
            for step in (1, 2, 3, 5, 7):
                self.assertEqual(self.feed(text, step, think_token), whole, (think_token, step))

    def test_a_declared_call_after_an_undeclared_one(self):
        text = "Quote: <tool_call>\n<function=nope>\n then act.\n\n" + QWEN
        for step in (len(text), 1, 3, 7):
            got = self.feed(text, step)
            self.assertEqual(got[0][0], "reasoning", step)
            self.assertIn("<function=nope>", got[0][1])
            self.assertEqual([c[0] for k, _, c in got if k == "tool_call"], ["get_weather"], step)

    def test_an_undeclared_call_in_the_answer_is_text(self):
        body = "<tool_call>\n<function=rm_all>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
        text = "Done.</think>\n\nSee " + body
        for step in (len(text), 1, 3, 7):
            got = self.feed(text, step, flag=False)
            kinds = [k for k, _, _ in got]
            self.assertNotIn("tool_call", kinds, step)
            self.assertNotIn("tool_start", kinds, step)
            self.assertIn("<function=rm_all>", "".join(t for k, t, _ in got if k == "content"), step)

    def test_no_declared_tools_keeps_calls(self):
        p = OutputParser(thinking=False, tools=None, stream_tools=True)
        got = merged(p.feed("<tool_call>\n<function=anything>\n</function>\n</tool_call>") + p.finish())
        self.assertEqual([c[0] for k, _, c in got if k == "tool_call"], ["anything"])

    def test_qwen_templates_turn_it_on(self):
        svc = Service(MockEngine(ByteTokenizer(), "", max_context=512), ByteTokenizer(),
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        src = ChatTemplate(ROOT / "serve/chat_template.jinja").source
        self.assertEqual(svc.call_ends_think, "<tool_call>" in src and "<function=" in src)


class StreamSockets(unittest.TestCase):
    def test_no_nagle_on_the_server_connections(self):
        from serve.server import make_handler
        handler = make_handler(Service(MockEngine(ByteTokenizer(), "", max_context=512), ByteTokenizer(),
                                       ChatTemplate(ROOT / "serve/chat_template.jinja")))
        self.assertTrue(handler.disable_nagle_algorithm)     # (socketserver sets TCP_NODELAY on each connection)



def run_all(text, tools=TOOLS, xml_calls=False):
    """(calls as (name, arguments), content) for `text` fed whole and in 1 / 3 / 7 / 29-character pieces, with and
    without stream_tools - all must agree, and a streamed call's tool_args must be its arguments' JSON."""
    seen = set()
    for step in (None, 1, 3, 7, 29):
        for st in (False, True):
            p = OutputParser(thinking=False, tools=tools, stream_tools=st, xml_calls=xml_calls)
            ev = []
            for i in range(0, len(text), step or len(text)):
                ev += p.feed(text[i:i + (step or len(text))])
            ev += p.finish()
            streamed = {}
            for e in ev:
                if e.kind == "tool_args":
                    streamed[e.call.id] = streamed.get(e.call.id, "") + e.text
            for c in calls(ev):
                if c.id in streamed:
                    assert json.loads(streamed[c.id]) == c.arguments, (step, streamed[c.id], c.arguments)
            seen.add((json.dumps([(c.name, c.arguments) for c in calls(ev)]), content(ev)))
    assert len(seen) == 1, seen
    got, text_out = seen.pop()
    return [tuple(x) for x in json.loads(got)], text_out


WRITE = [{"name": "write", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "n": {"type": "integer"}}}}]
QCALL = "<tool_call>\n<function=write>\n<parameter=path>\n%s\n</parameter>\n<parameter=content>\n%s\n</parameter>\n" \
        "</function>\n</tool_call>"
INNER = "</parameter>\n</function>\n</tool_call>"


class QwenClosingTagsInValue(unittest.TestCase):
    """Basalt #533's case: a string value holding the call's own closing tags (a document about tool calls) was cut
    there and the rest went out as text.  A closing triple inside the body is value text when what follows closes the
    call again before any new <tool_call>; otherwise the call ends at the first close, as before."""

    def test_value_keeps_the_tags(self):
        doc = "Example of a call:\n" + INNER + "\nend of doc"
        self.assertEqual(run_all(QCALL % ("a.md", doc), WRITE), ([("write", {"path": "a.md", "content": doc})], ""))

    def test_two_inner_closes_and_one_at_the_end(self):
        doc = "A\n" + INNER + "\nB " + INNER
        self.assertEqual(run_all(QCALL % ("a", doc), WRITE), ([("write", {"path": "a", "content": doc})], ""))

    def test_calls_and_text_after_a_call_unchanged(self):
        two = QCALL % ("a", "x") + "\n" + QCALL % ("b", "y")
        self.assertEqual(run_all(two, WRITE), ([("write", {"path": "a", "content": "x"}),
                                                ("write", {"path": "b", "content": "y"})], ""))
        self.assertEqual(run_all(QCALL % ("a", "x") + "\nAll done.", WRITE),
                         ([("write", {"path": "a", "content": "x"})], "All done."))
        # a value with the triple, then a second call: the next <tool_call> decides that close was the call's own
        doc = "E " + INNER + " z"
        self.assertEqual(run_all(QCALL % ("a", doc) + "\n" + QCALL % ("b", "y"), WRITE),
                         ([("write", {"path": "a", "content": doc}), ("write", {"path": "b", "content": "y"})], ""))

    def test_other_forms_unchanged(self):
        self.assertEqual(run_all("<tool_call>\n<function=write>\n<parameter=n>\n3\n</parameter>\n</function>\n"
                                 "</tool_call>", WRITE), ([("write", {"n": 3})], ""))
        self.assertEqual(run_all("<tool_call>\n<function=write>\n</function>\n</tool_call>after", WRITE),
                         ([("write", {})], "after"))
        self.assertEqual(run_all("<tool_call>write<arg_key>path</arg_key><arg_value>a</arg_value></tool_call>", WRITE),
                         ([("write", {"path": "a"})], ""))
        self.assertEqual(run_all(QWEN), ([("get_weather", {"city": "Paris", "days": 3})], ""))

    def test_parse_tool_call(self):
        body = "<function=write>\n<parameter=content>\nA\n" + INNER + "\nB\n</parameter>\n</function>\n"
        self.assertEqual(parse_tool_call(body, WRITE[0]).arguments, {"content": "A\n" + INNER + "\nB"})

    def test_an_end_token_after_the_close_ends_the_turn(self):
        # the close is still being decided, but the call's tags are all there: not an open call (soft end)
        p = OutputParser(thinking=False, tools=WRITE, stream_tools=True)
        p.feed(QCALL % ("a", "x"))
        self.assertFalse(p.in_open_call())
        p = OutputParser(thinking=False, tools=WRITE, stream_tools=True)
        p.feed(QCALL[:40])
        self.assertTrue(p.in_open_call())


class XmlCalls(unittest.TestCase):
    """The XML call form (<invoke name=..><parameter name=..>, bare, in <function_calls> or in <tool_call>) - Inkling 2
    drifts into it (Basalt #540: 18 of 50 answers).  A call only for a declared tool, outside code, with xml_calls."""

    def test_bare_invoke(self):
        x = 'Let me write it.\n<invoke name="write">\n<parameter name="path">a.md</parameter>\n' \
            '<parameter name="n">3</parameter>\n</invoke>\nDone.'
        self.assertEqual(run_all(x, WRITE, True), ([("write", {"path": "a.md", "n": 3})], "Let me write it.Done."))

    def test_function_calls_block_and_string_attr(self):
        x = '<function_calls>\n<invoke name="write">\n<parameter name="path" string="true">a.md</parameter>\n' \
            '</invoke>\n<invoke name="write">\n<parameter name="content">\nline\n</parameter>\n</invoke>\n' \
            '</function_calls>'
        self.assertEqual(run_all(x, WRITE, True), ([("write", {"path": "a.md"}), ("write", {"content": "line"})], ""))

    def test_inside_tool_call(self):
        x = '<tool_call>\n<function_calls>\n<invoke name="write">\n<parameter name="path">a</parameter>\n' \
            '</invoke>\n</function_calls>\n</tool_call>'
        self.assertEqual(run_all(x, WRITE, True), ([("write", {"path": "a"})], ""))

    def test_unterminated(self):
        x = '<function_calls>\n<invoke name="write">\n<parameter name="path">a</parameter>\n</invoke>'
        self.assertEqual(run_all(x, WRITE, True), ([("write", {"path": "a"})], ""))

    def test_text_cases(self):
        undeclared = '<invoke name="rm">\n<parameter name="path">/</parameter>\n</invoke>'
        self.assertEqual(run_all(undeclared, WRITE, True), ([], undeclared))
        fenced = '```xml\n<invoke name="write">\n<parameter name="path">a</parameter>\n</invoke>\n```'
        self.assertEqual(run_all(fenced, WRITE, True), ([], fenced))
        x = 'I <invoked> it'
        self.assertEqual(run_all(x, WRITE, True), ([], x))
        # without xml_calls (every model but Inkling) the form stays text
        x = '<invoke name="write">\n<parameter name="path">a</parameter>\n</invoke>'
        self.assertEqual(run_all(x, WRITE, False), ([], x))
        # and with no tools declared nothing is a call
        self.assertEqual(run_all(x, None, True), ([], x))

if __name__ == "__main__":
    unittest.main()
