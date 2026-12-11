#!/usr/bin/env python3
"""abyss_log.py - read abyss-metal's ABYSS_LOG records (docs/metal/LOG.ja.md) and summarise them.

    python3 abyss_log.py abyss-metal.log            # the machine, the engine, and the requests' figures
    python3 abyss_log.py abyss-metal.log --slots    # also: how much a cache of 1/2/4/8 conversations would reuse
    python3 abyss_log.py abyss-metal.log --json     # the same as JSON

A record is one line "abyss-metal: log <kind> key=value ...": a value with a space, '"', '=', '\\' or a tab (or an
empty one) is in "..." with '"' and '\\' escaped by '\\'; "-" means none.  Keys are read by name, never by position, so
records that gain keys still read.  --slots reads ABYSS_PREFIX=1's "abyss-metal: prompt n <len> h256 <h>,<h>,..."
lines (the prompt's running FNV-1a hash every 256 tokens).  Python 3.8+, standard library only.
"""
import argparse
import json
import re
import statistics
import sys

PREFIX = "abyss-metal: log "
PROMPT = re.compile(r"^abyss-metal: prompt n (\d+) h256 (\S+)\s*$")


def parse_values(rest):
    """key=value pairs of one record's tail -> dict (values as strings; "-" kept as "-")."""
    out, i, n = {}, 0, len(rest)
    while i < n:
        while i < n and rest[i] == " ":
            i += 1
        if i >= n:
            break
        eq = rest.find("=", i)
        if eq < 0:                                     # a stray word: keep it as a flag
            j = rest.find(" ", i)
            j = n if j < 0 else j
            out[rest[i:j]] = ""
            i = j
            continue
        key = rest[i:eq]
        i = eq + 1
        if i < n and rest[i] == '"':
            i += 1
            buf = []
            while i < n and rest[i] != '"':
                if rest[i] == "\\" and i + 1 < n:
                    i += 1
                buf.append(rest[i])
                i += 1
            i += 1                                     # the closing quote
            out[key] = "".join(buf)
        else:
            j = rest.find(" ", i)
            j = n if j < 0 else j
            out[key] = rest[i:j]
            i = j
    return out


def parse_line(line):
    """(kind, fields) of a record line, else None."""
    k = line.find(PREFIX)
    if k < 0:
        return None
    rest = line[k + len(PREFIX):].rstrip("\r\n")
    kind, _, tail = rest.partition(" ")
    return (kind, parse_values(tail)) if kind else None


def num(v):
    """A record's value as a number (None for "-", empty or not a number)."""
    if v is None or v in ("", "-"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def read(lines):
    recs, prompts = [], []
    for line in lines:
        r = parse_line(line)
        if r:
            recs.append(r)
            continue
        m = PROMPT.match(line.rstrip("\r\n"))
        if m:
            hs = [] if m.group(2) == "-" else m.group(2).split(",")
            prompts.append((int(m.group(1)), hs))
    return recs, prompts


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def dist(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "median": round(statistics.median(xs), 3), "p10": round(pct(xs, 0.1), 3),
            "p90": round(pct(xs, 0.9), 3), "min": round(min(xs), 3), "max": round(max(xs), 3)}


def simulate_slots(prompts, slots):
    """Share of prompt tokens a cache of `slots` conversations would reuse (LRU), from the 256-token hashes.
    A request reuses the longest whole-256 prefix it shares with a held conversation (at most its length - 1, as the
    engine always reads the last token), then that conversation becomes the request's prompt; with no match the
    least recently used one is replaced.  The engine keeps checkpoints inside a conversation and the answer's tokens
    too, so this is a lower bound of what N chains would give, comparable across N."""
    held = []                                          # [(hashes)], most recent last
    total = reused = 0
    for n, hs in prompts:
        total += n
        best, at = -1, 0
        for i, h in enumerate(held):
            k = 0
            while k < min(len(h), len(hs)) and h[k] == hs[k]:
                k += 1
            if k > at:
                best, at = i, k
        reused += min(at * 256, max(n - 1, 0))
        if best >= 0:
            held.pop(best)
        elif len(held) >= slots:
            held.pop(0)
        held.append(hs)
    return {"slots": slots, "prompt_tokens": total, "reused_tokens": reused,
            "reused_share": round(reused / total, 4) if total else None}


def summarise(recs, prompts, slots=None):
    first = {}
    for kind, f in recs:
        if kind in ("system", "model", "engine", "memory"):
            first[kind] = f                            # the last start's (a log may hold several starts)
    reqs = [f for kind, f in recs if kind == "req"]
    errors = [f for kind, f in recs if kind == "error"]
    exits = [f for kind, f in recs if kind == "exit"]
    count = lambda key: {v: sum(1 for r in reqs if r.get(key, "-") == v) for v in sorted({r.get(key, "-") for r in reqs})}
    acc = sum(num(r.get("mtp_acc")) or 0 for r in reqs)
    off = sum(num(r.get("mtp_off")) or 0 for r in reqs)
    prompt_tok = sum(num(r.get("prompt")) or 0 for r in reqs)
    reused_tok = sum(num(r.get("at")) or 0 for r in reqs if r.get("resume") in ("live", "checkpoint"))
    out = {
        "start": first,
        "requests": len(reqs),
        "resume": count("resume"),
        "finish": count("finish"),
        "thermal": count("thermal"),
        "prompt_tokens": dist([num(r.get("prompt")) for r in reqs]),
        "reused_share": round(reused_tok / prompt_tok, 4) if prompt_tok else None,
        "prefill_gpu_ms": dist([num(r.get("pf_gpu_ms")) for r in reqs]),
        "prefill_gpu_ms_by_resume": {k: dist([num(r.get("pf_gpu_ms")) for r in reqs if r.get("resume") == k])
                                     for k in sorted({r.get("resume", "-") for r in reqs})},
        # pf_path: the read's kernels, gemm or gemv (a short read under ABYSS_PREFILL_SMALL; "-" in an older log)
        "prefill_gpu_ms_by_path": {k: dist([num(r.get("pf_gpu_ms")) for r in reqs if r.get("pf_path", "-") == k])
                                   for k in sorted({r.get("pf_path", "-") for r in reqs})},
        "gen_ms_tok": dist([num(r.get("gen_ms_tok")) for r in reqs]),
        "mtp_acceptance": round(acc / off, 4) if off else None,
        "alloc_mb": dist([num(r.get("alloc_mb")) for r in reqs]),
        "errors": errors,
        "exits": exits,
        "ub": dist([num(f.get("gpu_ms")) for kind, f in recs if kind == "ub"]),
        "mtp_steps": dist([num(f.get("gpu_ms")) for kind, f in recs if kind == "mtp"]),
    }
    if slots:
        out["slots"] = [simulate_slots(prompts, s) for s in slots] if prompts else "no 'prompt n ... h256' lines"
    return out


def text(s):
    w = []
    st = s["start"]
    if "system" in st:
        y = st["system"]
        w.append(f"Mac: {y.get('chip', '?')}, {y.get('gpu_cores', '?')} GPU cores, {y.get('mem_mb', '?')} MiB, "
                 f"macOS {y.get('macos', '?')} ({y.get('build', '?')}), {y.get('family', '?')}, "
                 f"working set {y.get('rec_ws_mb', '?')} MiB")
    if "engine" in st:
        e = st["engine"]
        w.append(f"engine: {e.get('commit', '?')} {e.get('mode', '')}, ctx {e.get('ctx', '?')}, prefill "
                 f"{e.get('prefill', '?')} ub {e.get('ubatch', '?')} small {e.get('prefill_small', '-')}, mtp {e.get('mtp', '?')}, prefix {e.get('prefix', '?')}")
        env = " ".join(f"{k[4:]}={v}" for k, v in e.items() if k.startswith("env."))
        if env:
            w.append(f"  env: {env}")
    if "model" in st:
        m = st["model"]
        w.append(f"model: {m.get('file', '?')} ({m.get('size_mb', '?')} MiB, {m.get('sha1m', '?')}), mtp {m.get('mtp', '?')}, "
                 f"engram {m.get('engram', '-')}")
    if "memory" in st:
        m = st["memory"]
        w.append(f"memory: total {m.get('total_mb', '?')} of {m.get('rec_ws_mb', '?')} MiB (fits {m.get('fits', '?')}): "
                 f"weights {m.get('weights_mb', '?')}, engram {m.get('engram_mb', '?')}, kv {m.get('kv_mb', '?')}, "
                 f"scratch {m.get('scratch_mb', '?')}, checkpoints {m.get('ckpt_mb', '?')}")
    d = lambda x, u="": "-" if not x else f"median {x['median']}{u} (p10 {x['p10']}, p90 {x['p90']}, n {x['n']})"
    w.append(f"requests: {s['requests']}  resume {s['resume']}  finish {s['finish']}  thermal {s['thermal']}")
    w.append(f"  prompt tokens: {d(s['prompt_tokens'])}; reused share {s['reused_share']}")
    w.append(f"  prefill GPU: {d(s['prefill_gpu_ms'], ' ms')}")
    for k, v in s["prefill_gpu_ms_by_resume"].items():
        w.append(f"    {k}: {d(v, ' ms')}")
    if set(s["prefill_gpu_ms_by_path"]) != {"-"}:
        for k, v in s["prefill_gpu_ms_by_path"].items():
            w.append(f"    read as {k}: {d(v, ' ms')}")
    w.append(f"  decode GPU: {d(s['gen_ms_tok'], ' ms/token')}; MTP acceptance {s['mtp_acceptance']}")
    w.append(f"  Metal allocated: {d(s['alloc_mb'], ' MiB')}")
    if s["ub"]:
        w.append(f"  ubatches (level 2): {d(s['ub'], ' ms')}")
    if s["mtp_steps"]:
        w.append(f"  MTP steps (level 2): {d(s['mtp_steps'], ' ms')}")
    w.append(f"errors: {len(s['errors'])}")
    for e in s["errors"][-10:]:
        w.append("  " + " ".join(f"{k}={v}" for k, v in e.items()))
    for e in s["exits"][-3:]:
        w.append("exit: " + " ".join(f"{k}={v}" for k, v in e.items()))
    if "slots" in s:
        if isinstance(s["slots"], str):
            w.append(f"slots: {s['slots']}")
        else:
            w.append("reuse with N conversations kept (whole 256-token prefixes, LRU; a lower bound):")
            for r in s["slots"]:
                w.append(f"  {r['slots']}: {r['reused_share']}")
    return "\n".join(w)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", nargs="*", help="abyss-metal.log (default: stdin)")
    ap.add_argument("--slots", nargs="?", const="1,2,4,8", help="simulate N conversations kept (default 1,2,4,8)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    lines = []
    if a.log:
        for p in a.log:
            with open(p, encoding="utf-8", errors="replace") as f:
                lines.extend(f)
    else:
        lines = sys.stdin.readlines()
    recs, prompts = read(lines)
    slots = [int(x) for x in a.slots.split(",")] if a.slots else None
    s = summarise(recs, prompts, slots)
    print(json.dumps(s, indent=1, ensure_ascii=False) if a.json else text(s))
    return 0


if __name__ == "__main__":
    sys.exit(main())
