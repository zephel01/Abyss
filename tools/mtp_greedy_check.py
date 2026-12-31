#!/usr/bin/env python3
"""mtp_greedy_check.py <config.json> [--exe PATH] [--max-new N] [--prompts FILE] [--out JSON]

Greedy answers with the model's drafter on and off must be the same tokens: a draft only decides how many tokens a
verify window checks at once, never which token comes next.  This starts the engine twice from one server config
(the config's env, then the same with STRATA_GLM_NO_MTP=1), asks each the same greedy prompts over the --serve wire
(GEN temperature=0) and prints, per prompt, the first position where the two answers part (or "same").  Exit 0 when
every answer matches, 1 otherwise.  --self: one engine, each answer against its own GEN spec=0 answer (token by token,
no drafts or windows).  A verify window sums in another order than the token path, so a near-tie can part two right
answers late (after the fix below: Qwen3.8 from token 33, V4.1 + DSpark from 16); a bug parts them early.  (2026-10-31: the
qwen4exp MTP drafter on CUDA looped and lost facts while the drafter-off answers were right - the route kernel zeroed
the window columns' expert weights; the answers parted at tokens 2-29, 1-3 without the CPU lane.)"""
import argparse
import json
import math
import re
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import strata_tokenizer as ST  # noqa: E402
from engine_watchdog import DEFAULT_SECONDS, Watchdog, seconds_arg  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

PROMPTS = [
    "A train travels 180 km in 2.5 hours. At the same speed, how many km does it travel in 4 hours? "
    "Give the final answer on the last line as 'Answer: <number>'.",
    "A store sells pencils at 3 for 75 cents. How much do 18 pencils cost, in cents? "
    "Give the final answer on the last line as 'Answer: <number>'.",
    "What is the sum of all integers from 1 to 200 that are divisible by 7? "
    "Give the final answer on the last line as 'Answer: <number>'.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring.",
    "How do I find which process is listening on port 8080 on Linux?",
    "What is the capital of Bhutan? Answer in one sentence.",
    "日本の四季それぞれの特徴を簡単に説明してください。",
    "Write a detailed essay of about 300 words on the history of the printing press.",
]


def first_diff(x, y):
    j = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), None)
    return min(len(x), len(y)) if j is None and len(x) != len(y) else j


def _done_info(done):
    """Return the numeric DONE fields, or a diagnostic for an unsuccessful/malformed terminal line."""
    if isinstance(done, (list, tuple)):
        done = " ".join(str(part) for part in done)
    if not isinstance(done, str) or not done.strip():
        return None, "EOF before DONE/ERR"
    fields = done.strip().split()
    if fields[0] == "ERR":
        return None, "ERR" + (": " + " ".join(fields[1:]) if len(fields) > 1 else "")
    if fields[0] != "DONE":
        return None, "malformed completion terminal"
    if len(fields) < 6:
        return None, "malformed DONE: expected generated, prompt, timing and finish fields"
    if any(not re.fullmatch(r"[0-9]+", value) for value in fields[1:3] + fields[6:]):
        return None, "malformed DONE integer field"
    if fields[5] not in ("stop", "length", "cancel"):
        return None, "malformed DONE finish field"
    if (not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", fields[3])
            or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", fields[4])):
        return None, "malformed DONE timing field"
    try:
        generated, prompt = int(fields[1]), int(fields[2])
        prompt_ms, decode_ms = float(fields[3]), float(fields[4])
        optional = [int(value) for value in fields[6:]]
    except (ValueError, OverflowError):
        return None, "malformed DONE numeric field"
    if (not math.isfinite(prompt_ms) or not math.isfinite(decode_ms)
            or prompt_ms < 0 or decode_ms < 0 or any(value < 0 for value in optional)):
        return None, "malformed DONE numeric field"
    return {"generated": generated, "prompt": prompt, "prompt_ms": prompt_ms,
            "decode_ms": decode_ms, "finish": fields[5]}, None


def completion_error(completion):
    """Validate one completion without looking at the other side of a comparison."""
    if not isinstance(completion, dict):
        return "missing or malformed completion"
    tokens = completion.get("tokens")
    if not isinstance(tokens, (list, tuple)) or any(
            isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in tokens):
        return "malformed token stream"
    if completion.get("parse_error"):
        return str(completion["parse_error"])
    info, error = _done_info(completion.get("done"))
    if error:
        return error
    if info["generated"] != len(tokens):
        return (f"DONE generated count {info['generated']} does not match "
                f"{len(tokens)} streamed tokens")
    if completion.get("err"):
        return "completion marked as failed"
    if info["finish"] == "cancel":
        return "cancelled completion is not parity"
    return None


def compare_completions(candidate, reference):
    """Return (first token difference, diagnostic); a diagnostic always forbids a parity claim."""
    errors = []
    if candidate is None or reference is None:
        missing = "candidate and reference" if candidate is None and reference is None else \
            ("candidate" if candidate is None else "reference")
        errors.append(f"one-sided comparison: missing {missing}")
    for side, completion in (("candidate", candidate), ("reference", reference)):
        if completion is not None:
            error = completion_error(completion)
            if error:
                errors.append(f"{side}: {error}")
    if errors:
        return None, "; ".join(errors)
    return first_diff(candidate["tokens"], reference["tokens"]), None


def engine_run(exe, args, cwd, env, prompts_ids, max_new, label, ref=False, silence=DEFAULT_SECONDS):
    p = subprocess.Popen([exe, "--serve", *args], cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(f"/tmp/mtpcheck-{label}.engine.log", "w"), text=True, bufsize=1)
    with Watchdog(p, silence) as w:
        for line in w.lines():
            if line.startswith("READY"):
                break
        else:
            raise SystemExit(f"{label}: the engine ended before READY (see /tmp/mtpcheck-{label}.engine.log)")
        def gen(ids, keys=""):
            t0 = time.time()
            w.feed()
            try:
                p.stdin.write(f"GEN {max_new} temperature=0 {keys}{','.join(map(str, ids))}\n")
                p.stdin.flush()
            except OSError:   # (the engine is gone: no lines follow, the answer is marked)
                pass
            toks, done, parse_error = [], "", None
            for line in w.lines():
                fields = line.split()
                if fields and fields[0] == "T":
                    if len(fields) != 2:
                        parse_error = "malformed T line"
                        continue
                    if not fields[1].isascii() or not fields[1].isdigit():
                        parse_error = "malformed T token id"
                        continue
                    toks.append(int(fields[1]))
                elif fields and (fields[0].startswith("DONE") or fields[0].startswith("ERR")):
                    done = line.strip()
                    break
            else:
                parse_error = "EOF before DONE/ERR" + (f": no line for {silence:g} s, ended" if w.expired else "")
            result = {"tokens": toks, "done": done, "secs": round(time.time() - t0, 2)}
            if parse_error:
                result["parse_error"] = parse_error
            return result

        outs = []
        for ids in prompts_ids:
            o = gen(ids)
            if ref:   # the same engine token by token (GEN spec=0): the reference these tokens must equal
                o["ref"] = gen(ids, "spec=0 ")
            outs.append(o)
        try:
            p.stdin.write("QUIT\n")
            p.stdin.flush()
        except OSError:   # (it is gone: the answers say so)
            pass
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--exe")
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--prompts")
    ap.add_argument("--out")
    ap.add_argument("--silence", type=seconds_arg, default=DEFAULT_SECONDS,
                    help="end an engine that prints no line for this many seconds (default %(default)g)")
    ap.add_argument("--only", choices=["on", "off", "none"])
    ap.add_argument("--variant", action="append", default=[],
                    help="name:KEY=V,KEY=V - another drafter-on run with these env changes, compared with off")
    ap.add_argument("--off-env", default="",
                    help="KEY=V,KEY= - more env changes for the drafter-off engine (KEY= removes KEY), e.g. "
                         "STRATA_DS4_SPEC=0,STRATA_DS4_DSPARK= for no windows at all (an engine without GEN spec=0)")
    ap.add_argument("--n", type=int, default=None, help="the first n prompts only")
    ap.add_argument("--self", action="store_true",
                    help="no drafter-off engine: each run's answers against its own GEN spec=0 answers")
    a = ap.parse_args()
    if a.max_new <= 0:
        print("no meaningful comparisons: --max-new must be positive", file=sys.stderr)
        return 1
    cfg = json.loads(Path(a.config).read_text())
    exe = a.exe or cfg["exe"]
    tdir = Path(cfg["tokenizer"])
    tok = ST.Tokenizer.from_dir(tdir)
    tpl = ChatTemplate(tdir / "chat_template.jinja")
    prompts = json.loads(Path(a.prompts).read_text()) if a.prompts else PROMPTS
    if a.n is not None:
        if a.n < 0:
            print("no meaningful comparisons: --n must be nonnegative", file=sys.stderr)
            return 1
        prompts = prompts[:a.n]
    if not prompts:
        print("no meaningful comparisons: zero prompts", file=sys.stderr)
        return 1
    ids = [tok.encode(tpl.render([{"role": "user", "content": q}], enable_thinking=False), parse_special=True)
           for q in prompts]
    base = dict(os.environ)
    base.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    if cfg.get("lib_dirs"):
        base["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [base.get("LD_LIBRARY_PATH", "")])
    if cfg.get("gpu"):
        base.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, cfg["gpu"])))
    on = dict(base)
    on.pop("STRATA_GLM_NO_MTP", None)
    off = dict(base, STRATA_GLM_NO_MTP="1")
    for x in filter(None, a.off_env.split(",")):
        k, _, val = x.partition("=")
        if val:
            off[k] = val
        else:
            off.pop(k, None)
    res = {}
    runs = [("on", on)] if a.self else [("off", off), ("on", on)]
    for v in a.variant:
        name, _, kv = v.partition(":")
        e = dict(on)
        for x in filter(None, kv.split(",")):
            k, _, val = x.partition("=")
            e[k] = val
        runs.append((name, e))
    for label, env in runs:
        if a.only and label in ("on", "off") and a.only != label:
            continue
        res[label] = engine_run(exe, cfg["args"], cfg.get("cwd"), env, ids, a.max_new, label, ref=a.self,
                                silence=a.silence)
    bad = 0
    comparisons = 0

    def at(label, i):
        run = res.get(label)
        if not isinstance(run, (list, tuple)) or i >= len(run):
            return None
        return run[i]

    def decode(tokens):
        try:
            return tok.decode(tokens)
        except Exception:
            return repr(tokens)

    def print_completion(label, completion):
        if not isinstance(completion, dict):
            print(f"    {label}: malformed completion")
            return
        tokens = completion.get("tokens", [])
        done = completion.get("done", "")
        if not isinstance(done, str):
            done = " ".join(map(str, done)) if isinstance(done, (list, tuple)) else str(done)
        text = decode(tokens)[:200]
        print(f"    {label}: {text!r}  {done[:60]}")

    for i, q in enumerate(prompts):
        print(f"[{i}] {q[:50]!r}")
        pairs = []
        if a.self:
            for lab in res:
                candidate = at(lab, i)
                reference = candidate.get("ref") if isinstance(candidate, dict) else None
                pairs.append((lab, candidate, reference))
        elif "off" in res:
            for lab in res:
                if lab != "off":
                    pairs.append((lab, at(lab, i), at("off", i)))
        for lab, candidate, reference in pairs:
            if candidate is not None and reference is not None:
                comparisons += 1
            k, error = compare_completions(candidate, reference)
            if error:
                bad += 1
                print(f"  {lab}: INVALID {error}")
                continue
            x, y = candidate["tokens"], reference["tokens"]
            if k is None:
                print(f"  {lab}: same ({len(x)} tokens; {candidate.get('secs', 0)} s vs off "
                      f"{reference.get('secs', 0)} s)")
            else:
                bad += 1
                print(f"  {lab}: DIFFER at {k} of {len(x)}/{len(y)}: {decode(x[max(0, k - 8):k + 8])!r} vs off "
                      f"{decode(y[max(0, k - 8):k + 8])!r}")
        if not pairs:
            print("  one-sided diagnostic only; no parity comparison")
            for lab in res:
                error = completion_error(at(lab, i))
                if error:
                    bad += 1
                    print(f"  {lab}: INVALID {error}")
        for label in res:
            print_completion(label, at(label, i))
    if a.out:
        Path(a.out).write_text(json.dumps({"prompts": prompts, "ids": ids, "res": res}))
    if not comparisons:
        if not a.self and len(res) < 2:
            print("one side only; no meaningful comparisons")
        else:
            print("no meaningful comparisons (zero prompts or one-sided diagnostics)")
        return 1
    print(f"{bad} answers differ from off" if ("off" in res and len(res) > 1) or a.self else f"{bad} answers differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
