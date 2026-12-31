#!/usr/bin/env python3
"""spec_exact_check.py <config.json> [--mtp DIR] [--dflash GGUF] [--reps N] [--max-new N] [--prompts a,b] [--no-det]

Greedy decoding with drafts must give the token path's tokens: a draft only decides how many tokens a verify window
checks at once, never which token comes next.  One engine (--serve) a mode - "none" (no drafter: n-gram windows only,
if any), "mtp" (STRATA_Q4X_MTP=<dir>, the model's draft layer), "dflash" (STRATA_Q4X_DFLASH=<gguf>, DFlash 2) - each
prompt N greedy answers with the mode's drafts, then one GEN spec=0 (token by token, no windows).  Every answer must
equal its engine's spec=0 answer, and the spec=0 answers must be the same in every engine.  STRATA_DETERMINISTIC=1 by
default (the CPU / iGPU lanes and tier moves follow wall-clock timing and the CPU lane's experts round apart from the
GPU's, so without it two runs can part at a near-tie; --no-det checks the normal mode anyway).  Exit 0: all equal.

Qwen3.8-Flash-Next (2026-11-10): the verify window's dense GEMVs were gf::mvn - one warp a row where the token path's
mv() splits a small Q8_0 matrix four warps a row - so the windows parted from spec=0 at tokens 7 / 29; mvn_mv since."""
import argparse
import json
import math
import re
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import strata_tokenizer as ST  # noqa: E402
from engine_watchdog import DEFAULT_SECONDS, Watchdog, seconds_arg  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

SWE = '''Here is a Python module with a bug:

```python
import re
from dataclasses import dataclass

@dataclass
class Version:
    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, s: str) -> "Version":
        m = re.match(r"(\\d+)\\.(\\d+)\\.(\\d+)", s)
        if not m:
            raise ValueError(f"bad version: {s}")
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(2)))

    def __lt__(self, other: "Version") -> bool:
        return (self.major, self.minor, self.patch) < (other.major, other.minor, other.patch)
```

Issue: `max([Version.parse("1.2.3"), Version.parse("1.2.10")])` gives 1.2.2. Find the bug, explain it in one sentence,
then output the corrected class.'''

PROMPTS = {
    "code": "Write a Python class implementing an LRU cache with get and put in O(1), with type hints, docstrings and a "
            "few unit tests using unittest.",
    "list": "List the 47 prefectures of Japan in order from north to south as a numbered markdown list, each line in "
            "the form `N. Name (Capital city)`.",
    "ja": "日本の四季の移り変わりと、それぞれの季節の行事や食べ物について、やさしい日本語で 600 字ほどの文章を書いてください。",
    "swe": SWE,
}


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


def run_engine(exe, args, cwd, env, ids, reps, max_new, log, silence=DEFAULT_SECONDS):
    p = subprocess.Popen([exe, "--serve", *args], cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(log, "w"), text=True, bufsize=1)
    with Watchdog(p, silence) as w:
        for line in w.lines():
            if line.startswith("READY"):
                break
        else:
            raise SystemExit(f"the engine ended before READY (see {log})")

        def gen(i, k=""):
            w.feed()
            try:
                p.stdin.write(f"GEN {max_new} temperature=0 {k}{','.join(map(str, i))}\n")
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
            result = {"tokens": toks, "done": done, "tps": 0.0, "err": False}
            if parse_error:
                result["parse_error"] = parse_error
            info, _ = _done_info(done)
            if info:
                dms = info["decode_ms"]
                result["tps"] = round(len(toks) / dms * 1000, 2) if dms else 0.0
            result["err"] = bool(completion_error(result))
            return result

        out = {k: {"on": [], "ref": None} for k in ids}
        for _ in range(reps):
            for k, i in ids.items():
                out[k]["on"].append(gen(i))
        for k, i in ids.items():
            out[k]["ref"] = gen(i, "spec=0 ")
        try:
            p.stdin.write("QUIT\n")
            p.stdin.flush()
        except OSError:   # (it is gone: the answers say so)
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--exe")
    ap.add_argument("--mtp", help="the draft layer's directory (STRATA_Q4X_MTP)")
    ap.add_argument("--dflash", help="the DFlash 2 drafter GGUF (STRATA_Q4X_DFLASH)")
    ap.add_argument("--no-none", action="store_true", help="skip the no-drafter engine")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--prompts", default=",".join(PROMPTS), help="names from the built-in set, or ids:<file>")
    ap.add_argument("--no-det", action="store_true", help="the normal (timing-driven) mode, no STRATA_DETERMINISTIC")
    ap.add_argument("--log-dir", default="/tmp")
    ap.add_argument("--out")
    ap.add_argument("--silence", type=seconds_arg, default=DEFAULT_SECONDS,
                    help="end an engine that prints no line for this many seconds (default %(default)g)")
    a = ap.parse_args()
    prompt_keys = [k for k in a.prompts.split(",") if k]
    if a.max_new <= 0:
        print("no meaningful comparisons: --max-new must be positive", file=sys.stderr)
        return 1
    if a.reps <= 0:
        print("no meaningful comparisons: --reps must be positive", file=sys.stderr)
        return 1
    if not prompt_keys:
        print("no meaningful comparisons: zero prompts", file=sys.stderr)
        return 1
    cfg = json.loads(Path(a.config).read_text())
    tdir = Path(cfg["tokenizer"])
    tok = ST.Tokenizer.from_dir(tdir)
    tpl = ChatTemplate(tdir / "chat_template.jinja")
    ids = {}
    for k in prompt_keys:
        if k.startswith("ids:"):
            ids[Path(k[4:]).stem] = [int(x) for x in Path(k[4:]).read_text().replace(",", " ").split()]
        else:
            ids[k] = tok.encode(tpl.render([{"role": "user", "content": PROMPTS[k]}], enable_thinking=False),
                                parse_special=True)
    base = dict(os.environ)
    base.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    for k in ("STRATA_Q4X_MTP", "STRATA_Q4X_DFLASH", "STRATA_GLM_NO_MTP"):
        base.pop(k, None)
    if cfg.get("lib_dirs"):
        base["LD_LIBRARY_PATH"] = ":".join(cfg["lib_dirs"] + [base.get("LD_LIBRARY_PATH", "")])
    base.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, cfg.get("gpu", [0]))))
    if not a.no_det:
        base["STRATA_DETERMINISTIC"] = "1"
    modes = [] if a.no_none else [("none", {})]
    if a.mtp:
        modes.append(("mtp", {"STRATA_Q4X_MTP": a.mtp}))
    if a.dflash:
        modes.append(("dflash", {"STRATA_Q4X_DFLASH": a.dflash}))
    if not ids:
        print("no meaningful comparisons: zero prompts", file=sys.stderr)
        return 1
    if not modes:
        print("no meaningful comparisons: zero modes", file=sys.stderr)
        return 1
    res = {}
    for name, extra in modes:
        log = str(Path(a.log_dir) / f"spec-exact-{name}.engine.log")
        res[name] = run_engine(a.exe or cfg["exe"], cfg["args"], cfg.get("cwd"), dict(base, **extra), ids, a.reps,
                               a.max_new, log, a.silence)
    bad = 0
    comparisons = 0
    first_name = modes[0][0]

    def result_for(name, k):
        mode = res.get(name)
        return mode.get(k) if isinstance(mode, dict) else None

    def reference_for(name, k):
        result = result_for(name, k)
        return result.get("ref") if isinstance(result, dict) else None

    def number(value):
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        return value if math.isfinite(value) else 0.0

    ref0 = {k: reference_for(first_name, k) for k in ids}
    for name, _ in modes:
        for k in ids:
            result = result_for(name, k)
            ref = result.get("ref") if isinstance(result, dict) else None
            on = result.get("on") if isinstance(result, dict) else None
            notes = []
            if not isinstance(on, (list, tuple)) or not on:
                bad += 1
                notes.append("no candidate completions")
                on = on if isinstance(on, (list, tuple)) else []
            ref_error = completion_error(ref)
            if ref_error:
                bad += 1
                notes.append(f"reference INVALID {ref_error}")
            for n, candidate in enumerate(on):
                if candidate is not None and ref is not None:
                    comparisons += 1
                j, error = compare_completions(candidate, ref)
                if error:
                    bad += 1
                    notes.append(f"rep {n}: INVALID {error}")
                elif j is not None:
                    bad += 1
                    notes.append(f"rep {n}: DIFF at {j}")
            if name != first_name:
                other = ref0.get(k)
                if ref is not None and other is not None:
                    comparisons += 1
                j, error = compare_completions(ref, other)
                if error:
                    bad += 1
                    notes.append(f"spec=0 INVALID {error}")
                elif j is not None:
                    bad += 1
                    notes.append(f"spec=0 parts from {first_name}'s at {j}")
            tps = sorted(number(candidate.get("tps", 0.0)) for candidate in on if isinstance(candidate, dict))
            median = tps[len(tps) // 2] if tps else 0.0
            ref_tps = number(ref.get("tps", 0.0)) if isinstance(ref, dict) else 0.0
            ref_tokens = ref.get("tokens", []) if isinstance(ref, dict) else []
            n_tokens = len(ref_tokens) if isinstance(ref_tokens, (list, tuple)) else 0
            print(f"{name:6s} {k[:12]:12s} n={n_tokens:4d}  {median:7.2f} tok/s (spec=0 {ref_tps:.2f})"
                  f"  {'same' if not notes else '; '.join(notes)}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res))
    if not comparisons:
        print("no meaningful comparisons (zero modes/reps/prompts or one-sided diagnostics)")
        return 1
    print("all answers equal the token path's" if bad == 0 else f"{bad} answers differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
