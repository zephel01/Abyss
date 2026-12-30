"""Regression tests for failed/malformed completions in spec_exact_check."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tools.spec_exact_check as check  # noqa: E402

TOKENS = [11, 12, 13]


def completion(tokens=None, done=None, **extra):
    tokens = list(TOKENS if tokens is None else tokens)
    if done is None:
        done = f"DONE {len(tokens)} 4 0.0 1.0 stop"
    result = {"tokens": tokens, "done": done, "tps": 10.0,
              "err": done.startswith("ERR") or not done}
    result.update(extra)
    return result


class _Tokenizer:
    def encode(self, text, parse_special=True):
        return [1]


class _Template:
    def render(self, *args, **kwargs):
        return "prompt"


class _Stdin:
    def write(self, text):
        pass

    def flush(self):
        pass


class _Process:
    def __init__(self, lines):
        self.stdout = iter(lines)
        self.stdin = _Stdin()

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


class CompletionTests(unittest.TestCase):
    def test_equal_valid_nonempty_streams(self):
        candidate = completion()
        reference = completion()
        self.assertIsNone(check.completion_error(candidate))
        self.assertIsNone(check.completion_error(reference))
        self.assertEqual(check.compare_completions(candidate, reference), (None, None))

    def test_first_token_difference(self):
        self.assertEqual(check.compare_completions(completion([99, 12, 13]), completion()), (0, None))

    def test_length_only_difference(self):
        self.assertEqual(check.compare_completions(completion([11, 12]), completion()), (2, None))

    def test_immediate_eos_done_is_valid(self):
        self.assertIsNone(check.completion_error(completion([])))

    def test_both_err_empty_never_compare_equal(self):
        difference, error = check.compare_completions(
            completion([], "ERR candidate"), completion([], "ERR reference"))
        self.assertIsNone(difference)
        self.assertIn("candidate", error)
        self.assertIn("reference", error)
        self.assertIn("ERR", error)

    def test_reference_err_vs_empty_done_is_invalid(self):
        difference, error = check.compare_completions(completion([]), completion([], "ERR reference"))
        self.assertIsNone(difference)
        self.assertIn("reference", error)
        self.assertIn("ERR", error)

    def test_partial_tokens_plus_err_is_invalid(self):
        difference, error = check.compare_completions(completion(TOKENS, "ERR partial"), completion())
        self.assertIsNone(difference)
        self.assertIn("candidate", error)
        self.assertIn("ERR", error)

    def test_eof_and_missing_terminal_are_invalid(self):
        for candidate in (completion([11], ""), {"tokens": [11]}):
            with self.subTest(candidate=candidate):
                self.assertIsNotNone(check.completion_error(candidate))

    def test_malformed_done_and_completion_are_invalid(self):
        cases = [
            completion([11], "DONE"),
            completion([11], "DONE nope 0 0 1 stop"),
            completion([11], "DONE 2 0 0 1 stop"),
            completion([11], "DONE 1 0 nan 1 stop"),
            completion([11], "DONE 1 0 0 1 stop", parse_error="malformed T line"),
            {"tokens": ["11"], "done": "DONE 1 0 0 1 stop"},
            {"tokens": [-1], "done": "DONE 1 0 0 1 stop"},
            completion([11], "DONE 1 0 0 1 stop", err=True),
        ]
        for candidate in cases:
            with self.subTest(candidate=candidate):
                self.assertIsNotNone(check.completion_error(candidate))

    def test_cancelled_completion_is_invalid(self):
        cancelled = completion(done="DONE 3 4 0.0 1.0 cancel")
        self.assertIn("cancel", check.completion_error(cancelled))
        self.assertIsNone(check.completion_error(completion()))
        difference, error = check.compare_completions(cancelled, completion())
        self.assertIsNone(difference)
        self.assertIn("candidate", error)
        self.assertIn("cancel", error)
        difference, error = check.compare_completions(completion(), cancelled)
        self.assertIsNone(difference)
        self.assertIn("reference", error)
        self.assertIn("cancel", error)
        difference, error = check.compare_completions(cancelled, cancelled)
        self.assertIsNone(difference)
        self.assertIn("cancel", error)

    def test_one_sided_comparison_is_invalid(self):
        for candidate, reference in ((completion(), None), (None, completion()), (None, None)):
            with self.subTest(candidate=candidate, reference=reference):
                difference, error = check.compare_completions(candidate, reference)
                self.assertIsNone(difference)
                self.assertIn("one-sided", error)


class MainTests(unittest.TestCase):
    def run_main(self, argv, engine_results):
        config = json.dumps({"exe": "unused", "tokenizer": "/unused", "args": []})
        with patch.object(check.sys, "argv", ["spec_exact_check.py", "config.json", *argv]), \
                patch.object(check.Path, "read_text", return_value=config), \
                patch.object(check.ST.Tokenizer, "from_dir", return_value=_Tokenizer()), \
                patch.object(check, "ChatTemplate", return_value=_Template()), \
                patch.object(check, "run_engine", side_effect=engine_results) as engine:
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = check.main()
        return rc, stdout.getvalue(), stderr.getvalue(), engine

    def test_main_accepts_equal_valid_nonempty_streams(self):
        result = {"code": {"on": [completion()], "ref": completion()}}
        rc, output, _, _ = self.run_main(["--reps", "1", "--prompts", "code"], [result])
        self.assertEqual(rc, 0, output)
        self.assertIn("all answers equal", output)

    def test_main_rejects_first_token_and_length_differences(self):
        for candidate in (completion([99, 12, 13]), completion([11, 12])):
            with self.subTest(candidate=candidate):
                result = {"code": {"on": [candidate], "ref": completion()}}
                rc, output, _, _ = self.run_main(["--reps", "1", "--prompts", "code"], [result])
                self.assertNotEqual(rc, 0)
                self.assertIn("DIFF at", output)

    def test_reference_err_vs_empty_done_fails_main(self):
        result = {"code": {"on": [completion([])], "ref": completion([], "ERR reference")}}
        rc, output, _, _ = self.run_main(["--reps", "1", "--prompts", "code"], [result])
        self.assertNotEqual(rc, 0)
        self.assertIn("INVALID", output)

    def test_one_sided_diagnostic_is_failure(self):
        result = {"code": {"on": [completion()], "ref": None}}
        rc, output, _, _ = self.run_main(["--reps", "1", "--prompts", "code"], [result])
        self.assertNotEqual(rc, 0)
        self.assertIn("one-sided", output)

    def test_zero_reps_is_failure_without_engine_run(self):
        rc, _, error, engine = self.run_main(["--reps", "0", "--prompts", "code"], [])
        self.assertNotEqual(rc, 0)
        self.assertIn("reps", error)
        self.assertEqual(engine.call_count, 0)

    def test_zero_prompts_is_failure_without_engine_run(self):
        rc, _, error, engine = self.run_main(["--prompts", ""], [])
        self.assertNotEqual(rc, 0)
        self.assertIn("zero prompts", error)
        self.assertEqual(engine.call_count, 0)

    def test_zero_modes_is_failure_without_engine_run(self):
        rc, _, error, engine = self.run_main(["--no-none", "--prompts", "code"], [])
        self.assertNotEqual(rc, 0)
        self.assertIn("zero modes", error)
        self.assertEqual(engine.call_count, 0)

    def test_zero_max_new_is_failure(self):
        rc, _, error, engine = self.run_main(["--max-new", "0", "--prompts", "code"], [])
        self.assertNotEqual(rc, 0)
        self.assertIn("max-new", error)
        self.assertEqual(engine.call_count, 0)

    def test_cross_mode_spec_zero_difference_fails(self):
        first = {"code": {"on": [completion()], "ref": completion()}}
        second = {"code": {"on": [completion([99, 12, 13])], "ref": completion([99, 12, 13])}}
        rc, output, _, _ = self.run_main(["--reps", "1", "--prompts", "code", "--mtp", "draft"], [first, second])
        self.assertNotEqual(rc, 0)
        self.assertIn("spec=0 parts from none's at 0", output)


class WireTests(unittest.TestCase):
    def run_wire(self, lines):
        process = _Process(lines)
        with patch.object(check.subprocess, "Popen", return_value=process), \
                patch("builtins.open", mock_open()):
            return check.run_engine("unused", [], None, {}, {"q": [1]}, 1, 8, "unused.log")

    def test_eof_is_recorded_and_rejected_on_both_sides(self):
        result = self.run_wire(["READY\n", "T 11\n"])["q"]
        self.assertIn("EOF", result["on"][0]["parse_error"])
        self.assertIn("EOF", result["ref"]["parse_error"])
        self.assertIsNotNone(check.completion_error(result["on"][0]))
        self.assertIsNotNone(check.completion_error(result["ref"]))

    def test_malformed_done_is_rejected_without_poisoning_valid_reference(self):
        result = self.run_wire([
            "READY\n", "T 11\n", "DONE 1 0 nope 1 stop\n", "DONE 0 0 0 1 stop\n"
        ])["q"]
        self.assertIsNotNone(check.completion_error(result["on"][0]))
        self.assertIsNone(check.completion_error(result["ref"]))

        result = self.run_wire(["READY\n", "T ²\n", "DONE 0 0 0 1 stop\n"])["q"]
        self.assertIn("malformed T", result["on"][0]["parse_error"])
        self.assertIsNotNone(check.completion_error(result["on"][0]))


if __name__ == "__main__":
    unittest.main()
