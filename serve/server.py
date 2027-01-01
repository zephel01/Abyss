"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine strata --config strata.json --port 8080   (the real engine, resident)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `strata-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.
Requests whose prompt plus max tokens exceed the engine's context are REJECTED with 400, never truncated.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import base64
import hashlib
import hmac
import codecs
import itertools
import json
import math
import os
import queue
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit

import jinja2.exceptions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve.frontend import (CALL_START, V41_IMAGE, V41_IMAGE_SENTINEL, ChatTemplate, ContentGuard, Event,  # noqa: E402
                            INK_CALL, InklingCalls, ink_call_open,
                            MISTRAL_ARGS, MISTRAL_CALL_ID, MISTRAL_CALLS, MISTRAL_THINK, MistralCalls, mistral_call_open,
                            MUSE_EOM, MUSE_EOT, MUSE_MESSAGE, MUSE_START, MuseMessages, muse_call_open,
                            HARMONY_END, HARMONY_STOPS, HarmonyMessages, harmony_call_open,
                            OutputParser, reasoning_tail_calls, thinking_signature,
                            anthropic_to_messages, effort_kwargs, effort_level, raon_effort, images_of, ja_system_prompt,
                            openai_to_messages,
                            v41_images_as_text)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve.radicals import fold_messages  # noqa: E402
from serve import lang_ban  # noqa: E402
from serve.update import Updater  # noqa: E402

try:                        # Project Maya's release (the dashboard's About; the engine's INFO carries none)
    MAYA_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip() or None
except OSError:
    MAYA_VERSION = None
def wait_gpu_release(pid: int, timeout: float = 60.0):
    """An engine that has ended still holds its GPU memory for a few seconds - the driver frees tens of GB of VRAM and
    its pinned RAM tier after the process is gone - and an engine started at once finds the cards full (the split
    search measures them before anything loads: the context reload's new engine got 0.09 GB and failed).  Waits until
    no GPU lists the process any more (NVML), or a few seconds where NVML can't say (AMD)."""
    try:
        from serve.telemetry import gpu_pids
    except ImportError:
        gpu_pids = None
    t0 = time.time()
    while time.time() - t0 < timeout:
        pids = gpu_pids() if gpu_pids else None
        if pids is None:
            time.sleep(max(0.0, 5.0 - (time.time() - t0)))
            return
        if pid not in pids:
            if time.time() - t0 > 1:
                print(f"[abyss] the GPUs freed the engine's memory in {time.time() - t0:.0f} s", flush=True)
            return
        time.sleep(0.5)
    print(f"[abyss] the GPUs still list the old engine after {timeout:.0f} s; starting anyway", flush=True)


CONTEXT_MIN = 4096          # the dashboard's Context size: the smallest it offers ...
CONTEXT_FALLBACK_MAX = 262144   # ... and the largest when the model file does not say what it was trained for
# the engine log's lines a report carries (abyss.py's --report reads the same ones)
REPORT_LINES = re.compile(r"glm fast:|glm prefill: (?:CUDA|HIP)|glm split|glm stat|glm slots|glm prefill: \d|ERR|error|"
                          r"failed|out of memory|WARNING", re.I)
IM_END = "<|im_end|>"
LING_END = "<|role_end|>"   # (Ling-3.x: the Bailing V3 template's turn end)
HYMT_END = "<eos:6124c78e>"   # (Tencent Hy-MT3: the template's eos_token, which ends an assistant turn)
GIGA_END = "<|message_sep|>\n\n"   # (GigaChat4: chatml v5's message end, one special token)
LING_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"   # (Ling-3.x: a picture in the template, before expansion)
# elastic KV's engine lines (glm_elastic.cu): the split at start, and each time the KV grows
ELASTIC_START = re.compile(r"glm elastic: ((?:CUDA|HIP)\d+) KV on demand: \d+ caches, ([\d.]+) GB reserved for (\d+) tokens, "
                           r"([\d.]+) GB mapped for the first (\d+) \(--kv-min (\d+)\); ([\d.]+) GB free for")
# ... and what the weights took of that free part (the expert pool's elastic slots, the dense FFN's whole layers)
ELASTIC_LENT = re.compile(r"glm elastic: (?:CUDA|HIP)\d+ (?:the expert pool takes [\d-]+ elastic slots a layer|"
                          r"dense FFN \+\d+ whole layers in VRAM) \(([\d.]+) GB")
ELASTIC_STEP = re.compile(r"glm elastic: ((?:CUDA|HIP)\d+) KV \d+ -> (\d+) tokens \(([\d.]+) of ([\d.]+) GB mapped; the "
                          r"weights hold ([\d.]+) GB")
HY4_END = "<\uff5chy_end:opensource\uff5c>"   # Hy4-flash's turn end (its EOS)
ERNIE_END = "<|ernie:im_end|>"   # ERNIE 5.5's turn end (its EOS)
GEMMA_END = "<turn|>"            # Gemma 4's turn end (tokenizer.ggml.eos_token_id 106)
XING_END = "<_end>"              # Xing4.1-Preview's turn end (its EOS, id 1)
GEMMA_RESULT = "<|tool_response>"   # (Gemma 4: what follows its calls - the results are the server's to write)
INK_NOTE_MAX = 1024             # (Inkling 2: the longest first text message held as a possible note, characters)
# (Inkling 2: how a reasoning note written as a text message opens - English, about the request; the first text message
# is held only while it can still open like one, so an answer - Japanese, code, "Paris" - goes out from its first token;
# Maya f2667d08's idea: holding every first message cost over a second before the first token on small cards)
INK_NOTE_OPENERS = ("The user",)   # (every recorded note: "The user is asking ...", "The user wants ...")
# a reasoning block the budget (or the answer room) closed: the model may go on thinking in the answer and close it
# with a second </think> of its own - the answer's first THINK_LATE_HOLD characters are held after such a close and,
# if that second </think> comes within them, sent as reasoning (Maya #1286 / #1392's case: that thinking went out as
# the answer).  STRATA_THINK_LATE_HOLD=0: off
THINK_LATE_HOLD = 1024


def ink_note_possible(s: str) -> bool:
    """Whether Inkling's first text message `s` (so far) can still open like a reasoning note (INK_NOTE_OPENERS)."""
    t = s.lstrip()
    if not t:
        return True
    return any(t.startswith(o) or o.startswith(t) for o in INK_NOTE_OPENERS)
HY4_IMAGE_START = "<\uff5chy_image\u2581start:opensource\uff5c>"
HY4_IMAGE_PAD = "<\uff5chy_image\u2581pad:opensource\uff5c>"
INK_IMAGE_START = "<|content_image|>"   # Inkling 2: an image is its own message part, one <|unused_200054|> a row
INK_IMAGE_PAD = "<|unused_200054|>"
# Gemma 4: the template writes one <|image|> for a picture; the model reads <|image>, one <|image|> a row, <image|>
# (llama.cpp's mtmd writes the same three: no blank lines around them)
GEMMA_IMAGE_PAD, GEMMA_IMAGE_START, GEMMA_IMAGE_END = "<|image|>", "<|image>", "<image|>"
# NemoChonk (Mistral 5 Nano): the template writes one [IMG] for a picture; the model reads one [IMG] a row (the encoder's
# rows, its [IMG_BREAK] rows among them) and then [IMG_END] (llama.cpp's mtmd writes the same: nothing before the rows)
MISTRAL_IMAGE_PAD, MISTRAL_IMAGE_END = "[IMG]", "[IMG_END]"
# Muse-Glimmer-1.5: the template writes one <|patch|> for a picture; the model reads <|image_start|>, one row a
# <|patch|>, <|image_end|> (llama.cpp's mtmd writes the two markers around the rows the same way)
MUSE_IMAGE_PAD, MUSE_IMAGE_START, MUSE_IMAGE_END = "<|patch|>", "<|image_start|>", "<|image_end|>"
# the thinking budget's bridge (STRATA_GLM_THINK_BRIDGE): said inside the reasoning just before a forced </think>
# what an empty turn after reasoning is answered with (Service.run): an agent sends an empty turn again, a line says why
EMPTY_TURN_NOTE = ("(The model ended its turn after thinking, without an answer or a tool call. "
                   "Ask it to go on, or send the request again.)")
THINK_BRIDGE = ("\n\nI have used up my thinking budget, so I stop thinking here and write the final answer now, "
                "in the language of the user's question.\n")


def question_language(text: str):
    """The language a question's script shows, for the thinking bridge: kana -> Japanese, Hangul -> Korean, Han with
    neither -> Chinese; None otherwise (Latin and other scripts: the bridge names no language)."""
    kana = sum(1 for c in text if "\u3040" <= c <= "\u30ff")
    hangul = sum(1 for c in text if "\uac00" <= c <= "\ud7a3")
    han = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    if kana >= 2:
        return "Japanese"
    if hangul >= 2:
        return "Korean"
    if han >= 4:
        return "Chinese"
    return None
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t


class PromptTooLong(ValueError):
    """A prompt the context cannot answer: HTTP 400 in the shape the APIs use for a context overflow.  The message
    starts "prompt is too long: N tokens > M maximum", the Anthropic API's own words - Claude Code matches on them
    and compacts the conversation (any other 400 text it shows as an error and stops) - and OpenAI clients get code
    "context_length_exceeded".  M is the longest prompt that would have been answered."""

    def __init__(self, tokens: int, maximum: int, detail: str):
        super().__init__(f"prompt is too long: {tokens} tokens > {max(0, maximum)} maximum ({detail})")
        self.tokens, self.maximum = tokens, max(0, maximum)

    def body(self, anthropic: bool = False) -> dict:
        if anthropic:
            return {"type": "error", "error": {"type": "invalid_request_error", "message": str(self)}}
        return {"error": {"type": "invalid_request_error", "code": "context_length_exceeded", "param": "messages",
                          "message": str(self)}}


def fit_floor(context: int) -> int:
    """The fewest answer tokens a clamped max_tokens may leave (fit_max_tokens): STRATA_FIT_FLOOR, default
    min(1024, context / 4).  1024 is the answer room's own reserve (STRATA_GLM_THINK_RESERVE): with that many the
    reasoning still gets closed with room for an answer or a tool call; a quarter of the context keeps a small
    context usable.  0 turns the floor off (clamp down to 1 token, as before v1.3.172)."""
    try:
        v = os.environ.get("STRATA_FIT_FLOOR")
        if v not in (None, ""):
            return max(0, int(v))
    except ValueError:
        pass
    return min(1024, max(1, context // 4))


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineError(ValueError):
    """The engine's own ERR line: it stopped this answer itself (a GPU failure, a sample that failed, ...).  A
    ValueError as before, so every handler that caught the engine's ERR still does."""


class EngineStopped(Exception):
    """An answer the engine stopped (its ERR, or the process died after the answer began), with what it had written:
    HTTP 422, type engine_error, the partial text and reasoning in the body.  Not a 5xx: the OpenAI and Anthropic SDKs
    send 5xx (and 408/409/429) again by themselves, and the same long answer ran a second time (Maya #827's idea).
    503 stays for an engine that is not running or still loading."""

    def __init__(self, message: str, text: str = "", reasoning: str = ""):
        super().__init__(message)
        self.partial_text, self.partial_reasoning = text, reasoning

    def body(self, anthropic: bool = False) -> dict:
        err = {"type": "engine_error", "message": str(self), "partial_text": self.partial_text,
               "partial_reasoning": self.partial_reasoning}
        return {"type": "error", "error": err} if anthropic else {"error": {**err, "code": "engine_error"}}


# CUDA errors after which the context is unusable: every later launch fails the same way, so an ERR with one of
# these means the engine is as good as dead (2026-10-19: a DeepSeek V4.1 chat's 16,385th token -> "an illegal memory
# access was encountered", then 125 answers of 0 tokens until the server was restarted by hand)
CUDA_CONTEXT_LOST = ("illegal memory access", "unspecified launch failure", "illegal instruction", "misaligned address",
                     "invalid address space", "invalid program counter", "launch timeout", "device-side assert",
                     "uncorrectable ecc", "hardware stack error", "context is destroyed", "invalid pc")


def cuda_context_lost(message: str) -> bool:
    """Whether an engine's ERR line names a CUDA error that ends its context (the process stays up, useless)."""
    m = message.lower()
    return any(k in m for k in CUDA_CONTEXT_LOST)


def client_stop_strings(req: dict | None) -> list[str]:
    """A request's own stop strings: OpenAI's "stop" (a string or a list) or Anthropic's "stop_sequences" (from
    Strata #454 - they were ignored, so a client that relied on them got text past its marker)."""
    s = (req or {}).get("stop")
    if s is None:
        s = (req or {}).get("stop_sequences")
    if isinstance(s, str):
        s = [s]
    return [x for x in s if isinstance(x, str) and x][:16] if isinstance(s, list) else []


# A FROZEN engine (Strata #1317).  Silence alone proves nothing: on a slow PC the engine reads a long prompt chunk for
# minutes without a line.  But one that prints nothing for ENGINE_STALL_S and in that time uses no CPU, reads or writes
# no disk and leaves its GPUs idle is not slow, it is stuck (a deadlock, a driver stall), and waiting cannot help: it is
# ended, the request gets an error, and the next request starts it again.  One that is silent but working is never
# ended.  STRATA_ENGINE_STALL_S sets it (0 = off); it needs psutil (setup installs it), without it nothing is ended.
def _stall_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("STRATA_ENGINE_STALL_S", "90")))
    except ValueError:
        return 90.0


ENGINE_STALL_S = _stall_seconds()


def env_seconds(name: str, default: float) -> float:
    """A wait in seconds from the environment (0 = no limit); the default when unset or not a number."""
    try:
        return max(0.0, float(os.environ.get(name) or default))
    except ValueError:
        return float(default)


def readline_within(proc, timeout: float, what: str) -> str:
    """One line of proc's stdout within `timeout` seconds (0: no limit).  Past it the process is killed - the reader
    thread then ends on its EOF - and a TimeoutError names `what`, so a request waiting on it gets an error instead of
    holding the service forever."""
    if timeout <= 0:
        return proc.stdout.readline()
    box: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: box.put(proc.stdout.readline()), daemon=True).start()
    try:
        return box.get(timeout=timeout)
    except queue.Empty:
        try:
            proc.kill()
        except OSError:
            pass
        raise TimeoutError(f"{what} within {timeout:.0f} s") from None
STALL_CPU_SHARE = 0.02      # the engine may use 2% of one core over the window and still count as stuck: its idle
                            # threads' polls (the GLM service threads sleep 2 ms at a time when quiet); work is cores
STALL_IO_EPS_B = 1 << 20    # bytes it may read or write in that window
TIER_SERIES = ("tok_s", "ms_tok", "vram_hit", "ram_fetch", "disk", "promo")   # /metrics tiers.history: these first
STALL_GPU_BUSY = 5.0        # a GPU busier than this (%, NVML) is work


def engine_frozen(base: tuple[float, int], now: tuple[float, int], window_s: float) -> bool:
    """True when two (CPU seconds, disk bytes) samples of the engine process, window_s apart, show no work between."""
    return (now[0] - base[0]) <= max(0.5, STALL_CPU_SHARE * window_s) and (now[1] - base[1]) <= STALL_IO_EPS_B


# What the engine's start is doing, for GET /health while it loads (the port is bound before the engine starts, so
# Abyss Terminal on another PC sees "loading" and how far, not a refused connection): narrate_start fills it from the
# engine log, StrataEngine.__init__ resets it (a restart too - a context reload shows the same under "reloading").
LOADING = {"stage": None, "text": None, "pct": None, "done_gb": None, "total_gb": None, "started": None, "parts": {}}
LOAD_STAGES = ("weights", "experts", "loaded", "warming", "up")
WARMING_LINE = re.compile(r"glm fast: (\S+?)(\d+) warming the expert tiers \d+% \(([\d.]+) of ([\d.]+) GB")
WARMED_LINE = re.compile(r"glm fast: (\S+?)(\d+) tiers warm: \d+ experts \(([\d.]+) GB\)")


def load_progress() -> dict:
    """/health's `load` while the engine starts: the stage, its text, the warm-up's percent and GB (None until the
    engine says), the seconds since the start began."""
    st = LOADING
    parts = st.get("parts") or {}
    done = sum(d for d, _ in parts.values())
    total = sum(t for _, t in parts.values())
    return {"stage": st.get("stage"), "text": st.get("text"),
            "pct": round(100.0 * min(1.0, done / total), 1) if total > 0 else None,
            "done_gb": round(done, 2) if parts else None, "total_gb": round(total, 2) if parts else None,
            "elapsed_s": round(time.time() - st["started"], 1) if st.get("started") else None}


def load_line(line: str) -> None:
    """One engine-log line into LOADING (the warm-up of each GPU's expert tiers, in GB)."""
    if m := WARMING_LINE.search(line):
        LOADING["parts"][int(m.group(2))] = (float(m.group(3)), float(m.group(4)))
        LOADING["stage"], LOADING["text"] = "warming", line.split("glm fast: ", 1)[-1].strip()[:160]
    elif m := WARMED_LINE.search(line):
        LOADING["parts"][int(m.group(2))] = (float(m.group(3)), float(m.group(3)))
        LOADING["stage"], LOADING["text"] = "warming", line.split("glm fast: ", 1)[-1].strip()[:160]


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it.  The same lines
    fill LOADING for GET /health."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)
        if key in LOAD_STAGES and LOAD_STAGES.index(key) >= LOAD_STAGES.index(LOADING.get("stage") or "weights"):
            LOADING["stage"], LOADING["text"] = key, text.split("\n", 1)[0].replace("[abyss] ", "", 1)[:160]

    say("weights", "[abyss] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line:
                    say("experts", f"[abyss] loading the experts into RAM ({size}) and locking part of them for the GPU.\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window; the browser opens when it is ready.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[abyss] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("warming", f"[abyss] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[abyss] almost ready ...")
                elif "WARNING - " in line:   # the engine's own (e.g. Windows' commit limit capping the RAM tier)
                    print("[abyss] WARNING: " + line.split("WARNING - ", 1)[1].strip(), flush=True)
                else:
                    load_line(line)          # (the warm-up's GB: GET /health's `load` while the port waits)
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[abyss] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


def engine_model_path(args: list[str]) -> str:
    """The model the engine's arguments name, for /props: `--native`, `--glm-pack` (GLM, V4.1, Ornith) or `--pack`."""
    paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--glm-pack", "--pack")}
    return paths.get("--native") or paths.get("--glm-pack") or paths.get("--pack", "pack/full")


# --- systemd-oomd (Linux): a big model's start is where the user slice's memory pressure peaks, and systemd-oomd then
# ends the whole scope (engine, server and the terminal).  Two small helps; STRATA_OOMD_GUARD=0 turns both off.

GIB = 1 << 30


def oomd_guard_on() -> bool:
    return sys.platform.startswith("linux") and os.environ.get("STRATA_OOMD_GUARD", "1") != "0"


def meminfo(path: str = "/proc/meminfo") -> dict:
    """/proc/meminfo in bytes ({} when unreadable)."""
    out = {}
    try:
        with open(path, encoding="ascii", errors="replace") as f:
            for line in f:
                k, _, v = line.partition(":")
                f2 = v.split()
                if f2 and f2[0].isdigit():
                    out[k.strip()] = int(f2[0]) * (1024 if f2[1:2] == ["kB"] else 1)
    except OSError:
        pass
    return out


def user_slice_file_cache(cgroup_file: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup",
                          meminfo_path: str = "/proc/meminfo") -> int | None:
    """Bytes of file cache charged to this user's slice (memory.stat `file` of the user-UID.slice that holds this
    process): what systemd-oomd's pressure on that slice has to reclaim.  Without cgroup v2 or outside a user slice
    (a system service, a container) /proc/meminfo's Cached - Shmem stands in: the machine's page cache, a bigger
    number, so the test below passes more easily there; None when neither is readable."""
    try:
        with open(cgroup_file, encoding="utf-8") as f:
            path = next((ln.split(":", 2)[2].strip() for ln in f if ln.startswith("0::")), "")
        parts = [p for p in path.split("/") if p]
        for i in range(len(parts), 0, -1):
            if re.fullmatch(r"user-\d+\.slice", parts[i - 1]):
                with open(os.path.join(root, *parts[:i], "memory.stat"), encoding="ascii") as f:
                    for line in f:
                        k, _, v = line.partition(" ")
                        if k == "file":
                            return int(v)
                break
    except (OSError, ValueError, IndexError):
        pass
    m = meminfo(meminfo_path)
    if "Cached" in m:
        return max(0, m["Cached"] - m.get("Shmem", 0))
    return None


def model_files(path: str) -> list[str]:
    """Every regular file of the model: a pack directory walked, or the one file."""
    p = Path(path)
    if p.is_file():
        return [str(p)]
    out = []
    if p.is_dir():
        for d, _, names in os.walk(p):
            for n in names:
                q = os.path.join(d, n)
                if os.path.isfile(q) and not os.path.islink(q):
                    out.append(q)
    return out


def drop_file_cache(files: list[str]) -> None:
    """posix_fadvise(DONTNEED) on each file: the kernel drops its clean cached pages (dirty ones stay)."""
    for q in files:
        try:
            fd = os.open(q, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (OSError, AttributeError):
            pass
        finally:
            os.close(fd)


def release_model_cache(model_path: str, meminfo_path: str = "/proc/meminfo", cache=None) -> float | None:
    """Before the engine starts: when free RAM (MemAvailable) is under 0.8x the model's size and the user slice holds
    >= 1 GiB of file cache, drop the model files' clean cached pages.  The engine reads them again either way (the
    model does not fit in what is free), but cached pages left by the previous run add to the slice's memory and to the
    reclaim systemd-oomd measures while the new engine allocates its expert arena.  Returns the GB the page cache fell
    by, None when nothing was done.  Never raises."""
    try:
        if not oomd_guard_on():
            return None
        files = model_files(model_path)
        size = sum(os.path.getsize(q) for q in files)
        avail = meminfo(meminfo_path).get("MemAvailable")
        if not files or avail is None or avail >= 0.8 * size:
            return None
        cached = user_slice_file_cache() if cache is None else cache()
        if cached is None or cached < GIB:
            return None
        before = meminfo(meminfo_path).get("Cached", 0)
        drop_file_cache(files)
        gb = max(0, before - meminfo(meminfo_path).get("Cached", before)) / 1e9
        print(f"[abyss] memory: released {gb:.1f} GB of the model files' page cache before loading (systemd-oomd; "
              "STRATA_OOMD_GUARD=0 = off)", flush=True)
        return gb
    except Exception:  # noqa: BLE001 - a help, never a reason not to start
        return None


def run_marker_path(log: str | None, model_path: str) -> Path:
    """Where this engine's run marker lives: next to its log (one per config), else in ~/.cache/abyss."""
    if log:
        return Path(str(log) + ".engine-run.json")
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "abyss"
    return base / f"engine-run-{hashlib.sha1(str(model_path).encode()).hexdigest()[:12]}.json"


def pid_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True              # (someone else's process with that number: not ours, but not provably gone)
    return True


def oomd_kills_since(ts: float, timeout: float = 5.0) -> list[str]:
    """systemd-oomd's "Killed ..." lines since ts, from the system journal, else the user's; [] without a journal."""
    for scope in ([], ["--user"]):
        try:
            r = subprocess.run(["journalctl", *scope, "--since", f"@{int(ts)}", "-t", "systemd-oomd", "-q",
                                "--no-pager", "-o", "cat"], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            continue
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip().startswith("Killed ")]
        if lines:
            return lines
    return []


OWN_MARKERS: set = set()   # markers this server process wrote: its own engine restarts (issue #27) are not reported


def report_previous_run(marker: Path, journal=oomd_kills_since) -> str | None:
    """At a start: a marker left by an engine that is gone means that run did not end cleanly (close() removes it).
    Says whether systemd-oomd ended it, then removes the marker.  A marker this server process wrote (an engine it
    restarts itself, issue #27: that end was already told) or one whose engine still runs is left alone.  Returns the
    line printed."""
    if str(marker) in OWN_MARKERS:
        return None
    try:
        info = json.loads(marker.read_text(encoding="utf-8"))
        pid, started = int(info.get("pid", 0)), float(info.get("started", 0))
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    if pid > 0 and pid_running(pid):
        return None
    try:
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started))
        kills = journal(started) if oomd_guard_on() else []
        if kills:
            line = (f"[abyss] the previous engine (started {when}) was stopped by systemd-oomd (memory pressure): "
                    f"{kills[-1]}; close other programs or lower STRATA_GLM_RAM_GB")
        else:
            line = f"[abyss] the previous engine (started {when}) did not end cleanly"
        print(line, flush=True)
        return line
    except Exception:  # noqa: BLE001 - a report, never a reason not to start
        return None
    finally:
        with contextlib.suppress(OSError):
            marker.unlink()


def write_run_marker(marker: Path, pid: int, model_path: str) -> None:
    OWN_MARKERS.add(str(marker))
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"pid": pid, "server": os.getpid(), "started": time.time(),
                                      "model": str(model_path)}), encoding="utf-8")
    except OSError:
        pass


def clear_run_marker(marker: Path | None) -> None:
    """The engine ended cleanly (close() saw it end): nothing to report at the next start."""
    if marker is not None:
        with contextlib.suppress(OSError):
            marker.unlink()


# exit codes of an engine that aborted (SIGABRT on Linux / macOS; abort() on Windows) or crashed (SIGSEGV / SIGBUS;
# an access violation or a stack overflow on Windows) - not ones RAM explains
_ABORT_RCS = {-6, 3, 0xC0000409, -1073740791}  # 0xC0000409: a Windows fail-fast (abort / terminate)
_CRASH_RCS = {-11, -7, 0xC0000005, 0xC00000FD, -1073741819, -1073741571}
# an instruction the CPU does not have (SIGILL; Windows 0xC000001D): the prebuilt engine needs an AVX2 CPU
_ILLEGAL_RCS = {-4, 0xC000001D, -1073741795}
# an arithmetic fault (SIGFPE; Windows 0xC0000094 integer divide by zero)
_FPE_RCS = {-8, 0xC0000094, -1073741676}
_ABORT_MARKS = ("Assertion", "assertion", "terminate called", "what():", "Aborted", "abort()")


def engine_death_note(rc, tail: str) -> str:
    """Why the engine most likely ended: `rc` its exit code (None: not known), `tail` the end of its log.  Its own
    watchdog (issue #29), an abort or a crash (the log line that says what), else the usual cause, RAM."""
    lines = [ln.strip() for ln in (tail or "").splitlines() if ln.strip()]
    for line in reversed(lines):
        if "issue #29" in line:
            return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                    "line: " + line + " - please report it at github.com/zephel01/Abyss/issues.")
    mark = next((ln for ln in reversed(lines) if any(m in ln for m in _ABORT_MARKS)), "")
    code = "" if rc is None else f" (exit code {rc})"
    if rc in _ILLEGAL_RCS:
        return ("The engine stopped on an instruction this CPU does not have" + code + ", not for lack of RAM. The "
                "prebuilt engine needs an x86-64 CPU with AVX2; on an older CPU build the engine on this PC (run the "
                "setup without --prebuilt, with the CUDA toolkit and a C++ compiler installed). If the CPU has AVX2, "
                "please report it at github.com/zephel01/Abyss/issues with the log.")
    if rc in _FPE_RCS:
        return ("The engine stopped on an arithmetic fault" + code + " (such as a division by zero), not for lack "
                "of RAM. Please report it at github.com/zephel01/Abyss/issues with the log.")
    if rc in _ABORT_RCS or (mark and rc != -9 and rc not in _CRASH_RCS):
        return ("The engine aborted on an internal error" + code + ", not for lack of RAM." +
                (" Its log line: " + mark if mark else " The end of its log says what it stopped on.") +
                " Please report it at github.com/zephel01/Abyss/issues with the log.")
    if rc in _CRASH_RCS:
        return ("The engine crashed" + code + ": a memory access fault, not lack of RAM. Please report it at "
                "github.com/zephel01/Abyss/issues with the log.")
    if rc == 1 and lines:   # (its own error exit: the last line says why - a refused file, a setting, a load error)
        return ("The engine stopped on an error of its own" + code + ", not for lack of RAM. Its last log line: " +
                lines[-1] + " - if it does not say how to fix it, please report it at "
                "github.com/zephel01/Abyss/issues with the log.")
    return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
            "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
            "smaller model (Q2_0 / IQ2_XS).")

# #66: an expert warm-up that hit a HIP GPU fault (an RX 9060 XT 16 GB at 128K + MTP: error 719 with a 3 GB reserve;
# 5 GB started) ends the engine with "RETRY STRATA_GLM_RESERVE_MB=<n> STRATA_GLM_WARM_RETRY=<k>" - the context is
# unusable after the fault, so the retry is a new process; each one leaves 2 GB more free, at most WARM_RETRY_MAX
WARM_RETRY_ENV = "STRATA_GLM_WARM_RETRY"
WARM_RETRY_MAX = 2


def warm_retry_env(line: str, env) -> dict | None:
    """The env a RETRY line asks the engine to be started again with, or None when it asks for anything else, past
    WARM_RETRY_MAX retries, or when the user sized the pool (STRATA_GLM_POOL_GB: the engine checks it too)."""
    kv = dict(f.partition("=")[::2] for f in line.split()[1:])
    if set(kv) != {"STRATA_GLM_RESERVE_MB", WARM_RETRY_ENV} or not all(v.isdigit() for v in kv.values()):
        return None
    if not 1 <= int(kv[WARM_RETRY_ENV]) <= WARM_RETRY_MAX or (env or {}).get("STRATA_GLM_POOL_GB"):
        return None
    return kv


class StrataEngine:
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """

    gpu_busy = None   # () -> bool: the engine's GPUs are working (the service's telemetry); kept across restarts

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None):
        self.spawn = (exe, list(args), cwd, log, env)   # to start it again after it died (issue #27)
        self.model_path = engine_model_path(args)
        self.log_path = log
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0
        LOADING.update(stage="weights", text="starting the engine: reading the model's weights", parts={},
                       started=time.time())             # (GET /health's `load` while this start runs)
        # systemd-oomd (Linux): say how the last run of this engine ended if it did not end cleanly, and drop the
        # model's cached pages when RAM is short (STRATA_OOMD_GUARD=0 = neither)
        self.run_marker = run_marker_path(log, self.model_path) if oomd_guard_on() else None
        if self.run_marker is not None:
            report_previous_run(self.run_marker)
            release_model_cache(str(Path(cwd or ".") / self.model_path))
        if log:
            threading.Thread(target=narrate_start, args=(log, log_start, args, loading),
                             daemon=True).start()
        # STRATA_GLM_WARM_RETRY: this server starts the engine again when its expert warm-up hits a HIP GPU fault
        # (#66, the RETRY line below); the engine only offers that when it is set
        penv = env if env is not None and WARM_RETRY_ENV in env else {**(os.environ if env is None else env),
                                                                         WARM_RETRY_ENV: "0"}
        self.proc = subprocess.Popen([exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=penv)
        if self.run_marker is not None:
            write_run_marker(self.run_marker, self.proc.pid, self.model_path)
        self.max_context = 0
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.parallel = 1                # requests the engine decodes together (READY ... par=N)
        self._tls = threading.local()    # (parallel: each request thread's own DONE figures)
        self._last = {}
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        try:                             # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        # the engine's stdout on a thread from the start, so the READY wait and a request can wait with a timeout
        # (heartbeats, cancel checks); the thread is this process's own (a restart's old one must not mark the new
        # process ended when the old pipe closes)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True).start()
        # a model that loads from the SSD takes minutes; past STRATA_ENGINE_START_S (30 min; 0 = no limit) with no
        # READY the engine is ended and the start fails with a line that says so, instead of a server that never opens
        start_s = env_seconds("STRATA_ENGINE_START_S", 1800)
        deadline = time.monotonic() + start_s if start_s > 0 else None
        retry = None                     # a RETRY line: the env to start the engine again with (#66)
        while True:
            try:
                line = self.lines.get(timeout=None if deadline is None else max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                loading.set()
                self._end(f"the engine said no READY within {start_s:.0f} s (STRATA_ENGINE_START_S); ending it")
                clear_run_marker(self.run_marker)       # (told here: not again at the next start)
                raise RuntimeError(f"the engine did not become ready within {start_s:.0f} s (STRATA_ENGINE_START_S "
                                   "raises it)" + (f" - see {log}" if log else "")) from None
            if line is None:
                break
            if line.startswith("NOTE "):
                print("[abyss] " + line[5:].strip(), flush=True)
            if line.startswith("RETRY "):
                retry = warm_retry_env(line, penv)
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                # par=N (--parallel, Inkling): N requests decode together - lines about a request come as "@<rid> ..."
                self.parallel = next((int(x[4:]) for x in f[2:] if x.startswith("par=") and x[4:].isdigit()), 1)
                break
        loading.set()
        if self.parallel > 1:
            self._start_demux()
        if self.max_context <= 0 and retry is not None:
            # the engine's warm-up hit a GPU fault and it ended (its context is unusable): once it is gone and the
            # GPU has freed its memory, the same start with more VRAM left free (STRATA_GLM_RESERVE_MB + 2 GB)
            clear_run_marker(self.run_marker)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=20)
            wait_gpu_release(self.proc.pid)
            print(f"[abyss] the engine's expert warm-up hit a GPU fault - starting it again with "
                  f"STRATA_GLM_RESERVE_MB={retry['STRATA_GLM_RESERVE_MB']} (retry {retry[WARM_RETRY_ENV]} of "
                  f"{WARM_RETRY_MAX})", flush=True)
            if log:
                self.log.close()
            self.__init__(exe, args, cwd, log, {**(os.environ if env is None else env), **retry})
            return
        if self.max_context <= 0:
            clear_run_marker(self.run_marker)
            self._reap_child(self.proc)
            raise RuntimeError("the engine exited before it was ready" + (f" (see {log})" if log else ""))
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        if log:
            self._context_cost(log_start)

    def _context_cost(self, offset: int):
        """What this start's context costs in VRAM, from the GLM engine's own start lines ("CUDA0 VRAM before the
        expert pool: ... state/KV (32768 ctx) 0.66"), summed over its GPUs: the dashboard scales it to the context
        sizes it offers (measured here, so it fits this model, this split and these cards)."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(offset)
                text = f.read(8 << 20).decode("utf-8", "replace")
        except OSError:
            return
        per = {}
        for m in re.finditer(r"\b((?:CUDA|HIP)\d+) VRAM before the expert pool:.*?state/KV \((\d+) ctx\) ([\d.]+)", text):
            per[m.group(1)] = (int(m.group(2)), float(m.group(3)))
        if per:
            self.info["kv_ctx"] = max(c for c, _ in per.values())
            self.info["kv_gb"] = round(sum(g for _, g in per.values()), 3)
        # elastic KV (--kv-elastic): the split at start - the KV's reservation, what is mapped, what the weights borrow
        m = ELASTIC_START.search(text)
        if m:
            self.kv_start = {"reserved_gb": float(m.group(2)), "max_tokens": int(m.group(3)),
                             "mapped_gb": float(m.group(4)), "tokens": int(m.group(5)), "min_tokens": int(m.group(6)),
                             "lent_gb": 0.0}
            lent = ELASTIC_LENT.search(text)
            if lent:
                self.kv_start["lent_gb"] = float(lent.group(1))

    def kv_status(self):
        """Elastic KV's split now (GET /v1/status's "kv"): the last grow / shrink line of the engine log, else the
        start's; None when the KV is allocated whole."""
        start = getattr(self, "kv_start", None)
        if not start:
            return None
        out = dict(start, elastic=True)
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - (256 << 10)))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            return out
        last = None
        for last in ELASTIC_STEP.finditer(tail):
            pass
        if last:
            out.update(tokens=int(last.group(2)), mapped_gb=float(last.group(3)), lent_gb=float(last.group(5)))
        return out

    def set_context(self, n: int):
        """The next start's context: --max-context in the command (restart() runs it)."""
        exe, args, cwd, log, env = self.spawn
        args = list(args)
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        else:
            args += ["--max-context", str(int(n))]
        self.spawn = (exe, args, cwd, log, env)

    @property
    def last(self):
        """The last DONE's figures.  With par > 1 the requests run side by side: each request's thread sees its own
        (None before its first DONE), so a request never takes another's figures for its own."""
        if getattr(self, "parallel", 1) > 1:
            return getattr(self._tls, "last", None)
        return self._last

    @last.setter
    def last(self, v):
        self._last = v
        if getattr(self, "_tls", None) is not None:
            self._tls.last = v

    def _start_demux(self):
        """par > 1: one thread reads the engine's lines and hands each "@<rid> ..." line to that request's queue; the
        others (BIASOK, ERR of a control line, NOTE) go to `misc`, which command() reads.  The end of the output reaches
        every queue."""
        self._routes: dict[int, queue.Queue] = {}
        self._routes_lock = threading.Lock()
        self._cmd_lock = threading.Lock()
        self._rids = itertools.count(1)
        self.misc: queue.Queue = queue.Queue()
        src = self.lines

        def run():
            while True:
                line = src.get()
                if line is None:
                    with self._routes_lock:
                        for q in self._routes.values():
                            q.put(None)
                        self._routes_closed = True
                    self.misc.put(None)
                    return
                if line.startswith("@"):
                    rid, _, rest = line[1:].partition(" ")
                    with self._routes_lock:
                        q = self._routes.get(int(rid)) if rid.isdigit() else None
                    if q is not None:
                        q.put(rest)
                    continue
                if line.startswith("NOTE "):
                    print("[abyss] " + line[5:].strip(), flush=True)
                    continue
                self.misc.put(line)

        self._routes_closed = False
        threading.Thread(target=run, daemon=True).start()

    @staticmethod
    def _reap_child(proc, timeout=5):
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=timeout)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass

    def _pump(self, proc, lines):
        for line in proc.stdout:
            lines.put(line)
        self._reap_child(proc)
        if self.proc is proc:
            self.ended = True                           # its output closed and the child has been reaped
        lines.put(None)

    def death_note(self) -> str:
        """Why the engine most likely ended, from its exit code and the end of its log (engine_death_note)."""
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        rc = None
        try:
            rc = self.proc.wait(timeout=2)
        except Exception:  # noqa: BLE001 - still running, or no process: the log alone decides
            pass
        return engine_death_note(rc, tail)

    def alive(self) -> bool:
        return not getattr(self, "ended", False) and self.proc.poll() is None

    def _activity(self):
        """(CPU seconds, disk bytes read + written) the engine process has used so far; None without psutil."""
        try:
            import psutil
            p = psutil.Process(self.proc.pid)
            t, io = p.cpu_times(), p.io_counters()
            return t.user + t.system, io.read_bytes + io.write_bytes
        except Exception:  # noqa: BLE001 - no psutil or no access: nothing to decide on
            return None

    def _stall_check(self, heard: float, state: dict) -> str | None:
        """Called while the engine is silent (since `heard`, monotonic): a baseline soon after its last line, and at
        ENGINE_STALL_S of silence the comparison - no CPU, disk or GPU work in all that time: why it is ended."""
        t = time.monotonic()
        age = t - heard
        if "base" not in state:
            state["base"], state["t"], state["next"] = self._activity(), t, ENGINE_STALL_S
            return None
        if state["base"] is None or age < state["next"]:
            return None
        now = self._activity()
        try:
            gpu = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu = False
        if now is not None and not gpu and engine_frozen(state["base"], now, t - state["t"]):
            return (f"the engine said nothing for {age:.0f} s and used no CPU, disk or GPU in that time, so it was stuck "
                    "and has been ended (STRATA_ENGINE_STALL_S sets this, 0 = off)")
        state["base"], state["t"], state["next"] = now, t, age + ENGINE_STALL_S   # working: look again a window later
        return None

    def _end(self, why: str):
        """End a stuck engine now; the next request starts it again (Service.run)."""
        print(f"[abyss] {why}", flush=True)
        self.ended = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def exit_code(self):
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def restart(self):
        """Start the engine again (the same command; set_context may have changed it): after it died, or for a new
        context.  An engine still running is asked to QUIT first (close(): with STRATA_GLM_SLOT_KEEP it writes the
        conversation it holds) and killed only if it does not end in time - a plain kill lost that conversation on
        every context change.  The new process has its own line queue."""
        if self.alive():
            self.close()
        try:
            self.proc.kill()                            # (ended already: nothing; close() gave up: for sure)
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass
        wait_gpu_release(self.proc.pid)
        info = dict(self.info)
        self.ended = False
        self.__init__(*self.spawn)
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 12:                                  # the drafter's verify steps (tokens a step = generated / it)
            self.last.update(spec_rounds=int(f[11]))

    def _parse_pp(self, line):
        """PP read total ms tok_s [reused disk_ms]: the prompt's progress and prefill rate; a phase-2 engine adds the
        reused tokens and the prompt's SSD wait so far (ms) - older engines leave those None."""
        f = line.split()
        if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
            self.progress = (int(f[1]), int(f[2]))
            self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
            self.prompt_reused = int(f[5]) if len(f) >= 6 and f[5].isdigit() else None
            try:
                self.prompt_disk_ms = float(f[6]) if len(f) >= 7 else None
            except ValueError:
                self.prompt_disk_ms = None

    def _parse_stat(self, line):
        """STAT key=value ... (the GLM engine, every few tokens): live expert-tier counters for the Monitor."""
        st = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            try:
                st[k] = float(v)
            except ValueError:
                st[k] = v
        st["time"] = time.time()
        self.stat = st
        hist = getattr(self, "stat_history", None)
        if hist is None:
            hist = self.stat_history = collections.deque(maxlen=120)
        hist.append(st)

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        tb, te = sampling.get("_think_budget"), sampling.get("_think_end")   # the run config's (StrataService.run)
        think = f" think_end={te}" if isinstance(te, int) and te >= 0 else ""
        if think and isinstance(tb, int) and tb > 0:
            think += f" think_budget={tb}"
        # the end-of-turn guard (STRATA_GLM_END_GUARD, default on): a turn ended inside the reasoning closes it, a turn
        # ended right after it with nothing but whitespace takes the next most likely token - once each (a quantized
        # model's empty answers); ws_ids: the whitespace-only tokens that do not count as an answer yet
        tc = sampling.get("_think_close")
        if think and tc:
            think += " think_close=" + ",".join(str(int(i)) for i in tc)
        ws = sampling.get("_ws_ids")
        if think and ws:
            think += " end_guard=1 ws_ids=" + ",".join(str(int(i)) for i in ws)
            ends = sampling.get("_end_ids")
            if ends:   # (the ids the server stops the turn on: the engine's own end list can be another model's)
                think += " end_ids=" + ",".join(str(int(i)) for i in ends)
        # the turn's end tokens as the server stops on them (stop_ids=; an engine that knows the key stops on these
        # instead of its own list, which is GLM's on the glm path - Qwen3.8 there ended at ordinary Russian pieces)
        sk = sampling.get("_think_skip")   # (Inkling 2: the tokens that start an answer or a call with no reasoning)
        if think and sk:
            think += " think_skip=" + ",".join(str(int(i)) for i in sk)
        sid = sampling.get("_stop_ids")
        if sid:
            think += " stop_ids=" + ",".join(str(int(i)) for i in sid)
        # the conversation slots' namespace (the API key's) and session hint (slot_hint): an engine that knows the keys
        # never takes another namespace's conversation back for this request
        for k in ("slot_ns", "slot_sess"):
            v = sampling.get("_" + k)
            if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{1,16}", v):
                think += f" {k}={v}"
        # where the prompt's last message ends (prepare): the conversation's snapshot goes there (#59)
        sa = sampling.get("_snap_at")
        if isinstance(sa, int) and not isinstance(sa, bool) and sa > 0:
            think += f" snap_at={sa}"
        # Raon-1's reasoning effort (prepare): the engine's steering alpha for this request; the engine reads a
        # conversation steered with another alpha again instead of reusing it
        ef = sampling.get("_effort")
        if isinstance(ef, str) and re.fullmatch(r"[a-z0-9.]{1,16}", ef):
            think += f" effort={ef}"
        # the template's single-token tool-argument tags (GLM's <arg_value> </arg_value>), where the answer-loop guard
        # closes a looping argument; empty: this vocabulary has none (the engine's GLM ids are other tokens here)
        aid = sampling.get("_arg_ids")
        if aid is not None:
            think += " arg_ids=" + ",".join(str(int(i)) for i in aid)
        # the language profile / logit_bias sets (serve/lang_ban.py, registered with BIAS first): bias= applies to the
        # whole output, bias_answer= from the end of the reasoning on
        for k in ("bias", "bias_answer"):
            v = sampling.get("_" + k)
            if isinstance(v, str) and re.fullmatch(r"[0-9a-z]{1,40}", v):
                think += f" {k}={v}"
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune, tune_keys = sampling.get("strata_tune"), ""
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    tune_keys += f" {k}={float(v)!r}"
            ct = tune.get("cpu_threads")   # the GLM engine's CPU lane threads (fewer than it started with)
            if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                tune_keys += f" cpu_threads={ct}"
            sp = tune.get("spec")   # 0: this answer token by token, no drafter (./abyss.sh --check's drafter step)
            if isinstance(sp, int) and not isinstance(sp, bool) and sp in (0, 1):
                tune_keys += f" spec={sp}"
        if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0:
            # temperature 0 is greedy: the engine reads temperature=0 as that whatever else the line says, and no other
            # sampler key goes (with only a config's top_p the engine took its sampled path: not deterministic)
            return " temperature=0" + think + tune_keys + StrataEngine.projection_key(sampling) + \
                StrataEngine.uncensor_key(sampling)
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        keys += think + tune_keys
        return keys + StrataEngine.projection_key(sampling) + StrataEngine.uncensor_key(sampling)

    @staticmethod
    def uncensor_key(sampling: dict) -> str:
        """`abl=0|1`: the refusal-direction edit for this request, when the engine was started with one (the config's
        "uncensor": <file.abl>, --uncensor; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("uncensor")
        return f" abl={int(on)}" if isinstance(on, bool) else ""

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if getattr(self, "parallel", 1) > 1:
            yield from self._generate_par(ids, max_new, sampling, cancel, embeddings)
            return
        self.progress = None
        self.prefill_tok_s_mean = None
        self.prompt_reused = self.prompt_disk_ms = None
        self.notes = []                                  # this run's NOTE lines (who closed the reasoning)
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else \
            f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}"
        try:
            self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        heard, stall = time.monotonic(), {}               # the last line's time; the stall watchdog's samples
        try:
            while True:
                try:
                    line = self.lines.get(timeout=10)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True                   # no STOP and no drain: nothing is listening
                            self._end(why)
                            raise EngineDied(why)
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    yield int(line[2:])
                elif line.startswith("PP "):
                    self._parse_pp(line)                  # prompt progress, one per chunk: also a heartbeat (the
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("STAT "):
                    self._parse_stat(line)
                elif line.startswith("NOTE "):                # what happens to the kept conversations
                    print("[abyss] " + line[5:].strip(), flush=True)
                    self.notes.append(line[5:].strip())
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    msg = line[4:].strip()
                    if cuda_context_lost(msg):          # its GPU context is gone: end it, the next request restarts it
                        self._end(f"the engine's CUDA context is lost ({msg}); ending it")
                        raise EngineDied(f"the engine's CUDA context is lost: {msg}")
                    raise EngineError(msg)
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                if self.can_stop:
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                # an engine that says nothing for STRATA_ENGINE_DRAIN_S seconds (120; 0 = no limit) after the STOP, or
                # that the stall watchdog finds idle, is ended: the next request starts it again (before, this wait
                # held the service's FIFO forever when a stopped request never reached its DONE)
                drain_s = env_seconds("STRATA_ENGINE_DRAIN_S", 120)
                heard, stall = time.monotonic(), {}
                while True:
                    try:
                        line = self.lines.get(timeout=10)
                    except queue.Empty:
                        why = self._stall_check(heard, stall) if ENGINE_STALL_S > 0 else None
                        if why is None and drain_s > 0 and time.monotonic() - heard > drain_s:
                            why = (f"the engine said nothing for {drain_s:.0f} s after the request was stopped "
                                   "(STRATA_ENGINE_DRAIN_S sets this, 0 = no limit)")
                        if why:
                            self._end(why + "; ending it - the next request starts it again")
                            break
                        continue
                    heard = time.monotonic()
                    stall.clear()
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break

    def _generate_par(self, ids, max_new, sampling, cancel, embeddings=None):
        """generate() on a par > 1 engine: the request's GEN carries rid=<n>, its lines come from its own queue
        (_start_demux), STOP <rid> stops it alone.  Other requests run meanwhile."""
        if embeddings:
            raise EngineError("images are not available with \"parallel\" above 1 (set \"parallel\": 1 in the config)")
        self.progress = None
        self.prefill_tok_s_mean = None
        self.prompt_reused = self.prompt_disk_ms = None
        self.notes = []
        rid = next(self._rids)
        q: queue.Queue = queue.Queue()
        with self._routes_lock:
            closed = self._routes_closed
            if not closed:
                self._routes[rid] = q
        if closed:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        head = f"GEN {int(max_new)} rid={rid}{self.sampling_keys(sampling or {})}"
        done = False
        try:
            try:
                with self._cmd_lock:                     # (one writer at a time on the pipe)
                    self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
                    self.proc.stdin.flush()
            except OSError:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            heard, stall = time.monotonic(), {}
            while True:
                try:
                    line = q.get(timeout=10)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True
                            self._end(why)
                            raise EngineDied(why)
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    yield int(line[2:])
                elif line.startswith("PP ") or line.startswith("QUEUED"):
                    if line.startswith("PP "):
                        self._parse_pp(line)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("NOTE "):
                    print("[abyss] " + line[5:].strip(), flush=True)
                    self.notes.append(line[5:].strip())
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    msg = line[4:].strip()
                    if cuda_context_lost(msg):
                        self._end(f"the engine's CUDA context is lost ({msg}); ending it")
                        raise EngineDied(f"the engine's CUDA context is lost: {msg}")
                    raise EngineError(msg)
        finally:
            if not done:                                 # the consumer stopped early: this request alone stops
                try:
                    with self._cmd_lock:
                        self.proc.stdin.write(f"STOP {rid}\n")
                        self.proc.stdin.flush()
                except OSError:
                    pass
                drain_s = env_seconds("STRATA_ENGINE_DRAIN_S", 120)
                end = time.monotonic() + (drain_s if drain_s > 0 else 1e9)
                while time.monotonic() < end:
                    try:
                        line = q.get(timeout=10)
                    except queue.Empty:
                        continue
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
            with self._routes_lock:
                self._routes.pop(rid, None)

    def command(self, line: str, expect: str, timeout: float = 60.0) -> str:
        """One control line between requests (the GLM engine's VLEND / VRECLAIM) -> its answer line; ValueError on
        the engine's ERR or no answer.  The caller holds the service's FIFO, so no request is reading the lines.
        (par > 1: requests run meanwhile - the answer comes from the control lines' queue, one command at a time.)"""
        if getattr(self, "parallel", 1) > 1:
            with self._cmd_lock:
                return self._command(line, expect, timeout, self.misc)
        return self._command(line, expect, timeout, self.lines)

    def _command(self, line: str, expect: str, timeout: float, src) -> str:
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        end = time.time() + timeout
        while True:
            try:
                got = src.get(timeout=max(0.1, end - time.time()))
            except queue.Empty:
                raise ValueError(f"the engine did not answer {line.split()[0]}") from None
            if got is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            if got.startswith(expect):
                return got.strip()
            if got.startswith("ERR"):
                msg = got[4:].strip()
                if cuda_context_lost(msg):
                    self._end(f"the engine's CUDA context is lost ({msg}); ending it")
                    raise EngineDied(f"the engine's CUDA context is lost: {msg}")
                raise ValueError(msg)

    def wrap(self):
        """The server is stopping: a request still thinking closes its reasoning at the next token and answers."""
        try:
            self.proc.stdin.write("WRAP\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def stop(self):
        """End the request in flight at its next step (its answer is cut there)."""
        if self.can_stop:
            try:
                self.proc.stdin.write("STOP\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def close(self):
        """QUIT, then wait for the engine to end: with kept conversations (STRATA_GLM_SLOT_KEEP) it first writes the
        one it holds, so it gets STRATA_ENGINE_QUIT_S seconds (50; llama-swap's unloadTimeout should exceed it)."""
        wait = float(os.environ.get("STRATA_ENGINE_QUIT_S", "50") or 50)
        clear_run_marker(getattr(self, "run_marker", None))   # a stop the server asked for: nothing to report later
        if self.proc.poll() is not None:                # already ended (killed by a forced shutdown)
            return
        try:
            if self.can_stop:                           # a request in flight ends at its next step first: QUIT
                self.proc.stdin.write("STOP\n")         # alone lets it run to max_tokens before the engine ends
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            end = time.monotonic() + wait
            src = getattr(self, "lines", None)          # after start-up the pump thread owns stdout: read its queue
            if getattr(self, "parallel", 1) > 1:        # (par > 1: the demux thread reads it; its leftovers here)
                src = self.misc
            while self.proc.poll() is None and time.monotonic() < end:
                if src is not None:
                    try:
                        line = src.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
                    except queue.Empty:
                        continue
                else:
                    line = self.proc.stdout.readline()
                if not line:
                    break
                if line.startswith("NOTE "):
                    print("[abyss] " + line[5:].strip(), flush=True)
            self.proc.wait(timeout=max(0.1, end - time.monotonic()))
        except Exception:
            print(f"[abyss] the engine did not end within {wait:.0f} s: stopped", flush=True)
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print("[abyss] the engine is still running after a forced stop", flush=True)


class Vision:
    """The resident image encoder: `strata-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once.

    On demand (start=False, `lend`/`reclaim` set - the GLM engine's VLEND / VRECLAIM): no process until a picture
    needs encoding; the engine first empties the tail of its expert cache on the first GPU and frees it, the encoder
    starts in that memory, and once the request's pictures are encoded (`active()`) it ends and the engine takes the
    memory back.  The decode keeps the whole cache between pictures (~18% faster on Mercury than with the encoder
    resident), for a second or two of start-up per request with new pictures."""

    def __init__(self, cfg: dict, log=None, env: dict | None = None, start: bool = True):
        # "prep": "ling3vl" (abyss-vision, Ling-3.x): the picture goes to the encoder resized here (prepare);
        # "inkling2v" (abyss-vision, Inkling 2 Mini): as it is, scaled down only past the cap (prepare_inkling);
        # "dsv41" (abyss-vision, DeepSeek-V4.1 native tower): EXIF + white alpha + gray 127 pad, DS4's plan (prepare_dsv41)
        self.prep = cfg.get("prep")
        self.lazy = bool(cfg.get("lazy"))   # start on the first new picture; stop after the request's pictures
        default_cap = 1024 if self.prep == "dsv41" else 4096
        self.cap = int(cfg.get("max_tokens") or default_cap)
        if self.prep == "dsv41":
            self.cap = min(self.cap, 1024)   # DeepSeek V4.1's max_image_tokens
        args = [cfg["exe"], "--mmproj", cfg["mmproj"], "--model", cfg["model"]]
        if cfg.get("gpu"):
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        if cfg.get("max_tokens") or self.prep == "dsv41":
            args += ["--max-tokens", str(self.cap)]
        if cfg.get("no_flash_attn"):   # GLM-5.3's encoder on a GPU: full-precision attention (cosine 0.9997 vs 0.999)
            args.append("--no-flash-attn")
        self.args, self.log, self.env = args, log, env
        self.dir = Path(tempfile.mkdtemp(prefix="strata-vision-"))
        self.proc = None
        self.lend = self.reclaim = None   # on demand: callables (the engine's VLEND / VRECLAIM), wired by main()
        self.owed = False                 # the engine's memory is not back yet (a reclaim that kept failing)
        self.lock = threading.RLock()
        self.cache: dict[str, tuple[Path, int]] = {}
        if start:
            self._start()

    def _start(self):
        if self.lend is not None:
            if not self.settle():
                raise RuntimeError("the vision encoder's GPU memory is not back yet")
            self.lend()
        try:
            self.proc = subprocess.Popen(self.args + (["--no-warmup"] if self.lend is not None or self.lazy else []),
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.log or subprocess.DEVNULL, text=True, encoding="utf-8",
                                         bufsize=1, env=self.env)
            line = readline_within(self.proc, env_seconds("STRATA_VISION_START_S", 600), "the vision encoder did not start")
            if not line.startswith("READY"):
                raise RuntimeError("the vision encoder did not start: " + line.strip())
        except Exception:
            self._stop()
            raise

    @staticmethod
    def _wait_after_kill(proc, timeout=10):
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            print("[abyss] the vision encoder is still running after a forced stop", flush=True)
        except OSError:
            pass

    def _stop(self):
        if self.proc is not None:
            p = self.proc
            try:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
                p.wait(timeout=10)
            except Exception:
                p.kill()
                self._wait_after_kill(p)
            for stream in (p.stdin, getattr(p, "stdout", None)):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
            self.proc = None
        if self.reclaim is not None:
            self.owed = True
            for _ in range(40):          # the driver frees an ended process's memory within moments
                if self.settle():
                    return
                time.sleep(0.25)
            print("[abyss] the vision encoder's GPU memory is not back yet: prompts are read token by token until "
                  "it is", flush=True)

    def settle(self) -> bool:
        """The engine takes back the memory an earlier encode borrowed (true when nothing is owed)."""
        if not self.owed:
            return True
        try:
            self.reclaim()
            self.owed = False
        except ValueError:
            pass
        return not self.owed

    @contextlib.contextmanager
    def active(self):
        """The request's pictures are encoded inside: an on-demand encoder ends at the exit and the engine has its
        memory back before the request runs."""
        with self.lock:
            try:
                yield self
            finally:
                if (self.lend is not None or self.lazy) and self.proc is not None:
                    self._stop()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            return base64.b64decode(source.split(",", 1)[1])
        if source.startswith(("http://", "https://")):
            req = urllib.request.Request(source, headers={"User-Agent": "strata"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        path = source[7:] if source.startswith("file://") else source
        if path and os.path.isfile(path):
            return Path(path).read_bytes()
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats strata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG."""
        if data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    @staticmethod
    def prepare(data: bytes, cap: int, min_pixels: int = 4096) -> bytes:
        """abyss-vision's input (Ling-3.x): int32 {'LVI1', width, height} + RGB bytes, resized as the HF processor does
        (BailingMM2ImageProcessor: smart_resize - both sides multiples of 32, 4096 pixels at least, cap image tokens
        (cap * 32 * 32 pixels) at most, the aspect kept - then PIL's bicubic).  tools/vision/ling3vl_ref.py does the
        same for its reference.  Qwen4-35B-A3B ("prep": "qwen3vl_merger", Qwen2VLImageProcessorFast): the same with
        65536 pixels at least (tools/vision/qwen4v_ref.py)."""
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("Ling's images need Pillow (python -m pip install pillow)") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        im = im.convert("RGB")
        w, h = im.size
        if min(w, h) < 1 or max(w, h) / min(w, h) > 200:
            raise ValueError("the image's aspect ratio must be under 200")
        f, lo, hi = 32, min_pixels, max(4, int(cap)) * 32 * 32
        rh, rw = round(h / f) * f, round(w / f) * f
        if rh * rw > hi:
            beta = math.sqrt(h * w / hi)
            rh, rw = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
        elif rh * rw < lo:
            beta = math.sqrt(lo / (h * w))
            rh, rw = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
        if (rw, rh) != (w, h):
            im = im.resize((rw, rh), Image.BICUBIC)
        return struct.pack("<3i", 0x3149564C, rw, rh) + im.tobytes()

    @staticmethod
    def inkling_size(w: int, h: int, cap: int) -> tuple[int, int]:
        """The size an Inkling 2 picture is scaled to so that it takes at most cap image tokens (40 x 40 pixels a
        token, the last row and column padded): unchanged when it already does - the HF processor never resizes, the
        cap only bounds a very large picture (aspect kept)."""
        t = 40
        if math.ceil(w / t) * math.ceil(h / t) <= cap:
            return w, h
        s = math.sqrt(cap * t * t / (w * h))
        while True:
            nw, nh = max(1, int(w * s)), max(1, int(h * s))
            if math.ceil(nw / t) * math.ceil(nh / t) <= cap:
                return nw, nh
            s *= 0.995

    @staticmethod
    def prepare_inkling(data: bytes, cap: int) -> bytes:
        """abyss-vision's input (Inkling 2 Mini): int32 {'LVI1', width, height} + RGB bytes, the picture as the HF
        processor converts it (Inkling2ImageProcessor: RGB; a picture with transparency composited onto an 8-pixel
        checkerboard of 204 / 153, (rgb * a + bg * (255 - a) + 127) // 255) and as large as it is - the encoder pads it
        to whole 40-pixel tokens.  Past cap image tokens it is scaled down (PIL bicubic, after the composite).
        tools/vision/inkling2v_ref.py does the same for its reference."""
        try:
            import io
            import numpy as np
            from PIL import Image
        except ImportError:
            raise ValueError("Inkling's images need Pillow and numpy (python -m pip install pillow numpy)") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        alpha = im.has_transparency_data if hasattr(im, "has_transparency_data") else \
            (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info)
        if alpha:
            a = np.asarray(im.convert("RGBA"), dtype=np.int64)
            hh, ww = a.shape[:2]
            bg = np.where(((np.arange(hh)[:, None] // 8) + (np.arange(ww)[None, :] // 8)) % 2 == 0, 204, 153)[..., None]
            rgb = ((a[..., :3] * a[..., 3:4] + bg * (255 - a[..., 3:4]) + 127) // 255).astype(np.uint8)
        else:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        if min(w, h) < 1:
            raise ValueError("the image is empty")
        nw, nh = Vision.inkling_size(w, h, max(1, int(cap)))
        if (nw, nh) != (w, h):
            rgb = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BICUBIC), dtype=np.uint8)
        return struct.pack("<3i", 0x3149564C, rgb.shape[1], rgb.shape[0]) + rgb.tobytes()

    @staticmethod
    def prepare_dsv41(data: bytes, cap: int) -> bytes:
        """abyss-vision's input for DeepSeek-V4.1 (projector deepseek41v): int32 {'LVI1', width, height} + RGB bytes,
        prepared as DeepSeek's inference/image_processor.py (ported from Project Maya serve/ds4_vision.py): EXIF
        orientation applied, transparency flattened onto white, at least 544 x 544 pixels, padded to whole 14-pixel
        patches with gray 127, and the aspect-preserving grid capped at `cap` span tokens (n_h * (n_w + 1) + 2).
        The encoder runs the tower on these already prepared pixels."""
        try:
            import io
            import numpy as np
            from PIL import Image, ImageOps
        except ImportError:
            raise ValueError("DeepSeek's images need Pillow and numpy (python -m pip install pillow numpy)") from None
        try:
            with Image.open(io.BytesIO(data)) as src:
                src.load()
                im = ImageOps.exif_transpose(src)
                if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                    im = im.convert("RGBA")
                    bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
                    bg.paste(im, mask=im.split()[-1])
                    im = bg
                else:
                    im = im.convert("RGB")
        except Exception as e:  # noqa: BLE001 - whatever Pillow raises for a file it cannot read
            raise ValueError(f"the image could not be read ({e})") from None
        patch, merge, min_pixels = 14, 3, 544 * 544
        max_tokens = max(5, int(cap))
        width, height = im.width, im.height
        if 0 < width * height < min_pixels:
            ratio = (min_pixels / (width * height)) ** 0.5
            width, height = int(width * ratio), int(height * ratio)
        best_w, best_h = math.ceil(width / patch) * patch, math.ceil(height / patch) * patch
        n_h, n_w = math.ceil((best_h // patch) / merge), math.ceil((best_w // patch) / merge)
        if n_h * (n_w + 1) + 2 > max_tokens:
            r = height / width
            max_w = math.sqrt((max_tokens - 2) / r + 0.25) - 0.5
            max_h = max_w * r
            cell = patch * merge
            if max_w < 1.0:
                best_h, best_w = (max_tokens - 2) // 2 * cell, cell
            elif max_h < 1.0:
                best_h, best_w = cell, (max_tokens - 3) * cell
            else:
                beta = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
                best_h = math.floor(height * beta / patch) * patch
                best_w = math.floor(width * beta / patch) * patch
        im = ImageOps.pad(im, (best_w, best_h), color=(127, 127, 127))
        a = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
        if a.shape != (best_h, best_w, 3):
            raise ValueError(f"the prepared image has shape {a.shape}, expected {(best_h, best_w, 3)}")
        return struct.pack("<3i", 0x3149564C, best_w, best_h) + a.tobytes()

    def encode(self, source: str) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens)."""
        data = self.load(source)
        if self.prep not in ("inkling2v", "dsv41"):
            # (Inkling/DeepSeek: their prepare handles alpha and formats directly, as their reference does)
            data = self.normalize(data)
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            if self.proc is None:
                self._start()
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(self.prepare(data, self.cap) if self.prep == "ling3vl" else
                            self.prepare(data, self.cap, 65536) if self.prep == "qwen3vl_merger" else
                            self.prepare_inkling(data, self.cap) if self.prep == "inkling2v" else
                            self.prepare_dsv41(data, self.cap) if self.prep == "dsv41" else data)
            try:   # (an encoder that never answers or stops is ended and started again by the next picture)
                self.proc.stdin.write(f"ENC {img} {out}\n")
                self.proc.stdin.flush()
                line = readline_within(self.proc, env_seconds("STRATA_VISION_ENCODE_S", 120),
                                       "the vision encoder did not answer").strip()
            except TimeoutError as e:
                img.unlink(missing_ok=True)
                self._stop()
                raise ValueError(f"the image could not be read: {e} (STRATA_VISION_ENCODE_S raises it)") from None
            except OSError:
                img.unlink(missing_ok=True)
                self._stop()
                raise ValueError("the image could not be read: the vision encoder stopped") from None
            img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                if not line or self.proc.poll() is not None:
                    self._stop()
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            self._wait_after_kill(self.proc)


def vision_off(vcfg: dict) -> str | None:
    """Why this encoder cannot run where the config (or a refused loan) puts it: abyss-vision has no CPU path - it
    ignores a missing --gpu and would hold GPU memory the model has not lent for as long as the server runs.  None: it can run ("resident": true keeps it on the GPU by choice; strata-vision reads on the CPU)."""
    if Path(vcfg["exe"]).name.startswith("abyss-vision") and not vcfg.get("gpu") and not vcfg.get("resident"):
        return ("images are off on this server: abyss-vision runs on the GPU only, and the model has no GPU memory to "
                "lend it here (\"resident\": true in the vision config keeps it on the GPU beside the model)")
    return None


def vision_lazy(cfg: dict, vcfg: dict | None) -> bool:
    """Whether the encoder starts per request and stops after it: explicit `lazy` wins; the native dsv41 encoder
    defaults to lazy on AMD/HIP cards unless the config explicitly asks for a resident encoder.  Other encoders
    stay on the on-demand path (the engine lends them memory) unless they opt in with `lazy: true`."""
    if not vcfg:
        return False
    if "lazy" in vcfg:
        return bool(vcfg.get("lazy"))
    return cfg.get("backend") == "hip" and vcfg.get("prep") == "dsv41" and not vcfg.get("resident")


def vision_footprint(vcfg: dict, env: dict, cache_file: Path, gpu: int) -> tuple[int, int] | None:
    """(image token cap, bytes) for the on-demand vision encoder on THIS machine's first GPU: measured once by
    `strata-vision --measure` (before the model loads, so the GPU is otherwise idle) and cached per encoder file, cap
    and GPU.  A cap the config does not set is the largest of 4096 / 2048 / 1024 image tokens whose footprint stays
    within 15% of the card (a 32 GB card keeps 4096, an 8-12 GB card gets 1024).  None: no GPU to measure on, or
    no measurement (the encoder failed or printed no well-formed MEM line)."""
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if not isinstance(cache, dict):                     # a hand-edited or damaged file: measured again
        cache = {}
    st = Path(vcfg["mmproj"]).stat()
    if vcfg.get("prep") == "dsv41":
        caps = [min(int(vcfg.get("max_tokens") or 1024), 1024)]
    else:
        caps = [int(vcfg["max_tokens"])] if vcfg.get("max_tokens") else [4096, 2048, 1024]
    for i, cap in enumerate(caps):
        key = f"{Path(vcfg['mmproj']).resolve()}|{st.st_size}|{int(st.st_mtime)}|gpu{gpu}|cap{cap}|" \
              f"fa{0 if vcfg.get('no_flash_attn') else 1}"
        m = cache.get(key)
        if not isinstance(m, dict) or not all(isinstance(m.get(k), int) and m[k] > 0 for k in ("bytes", "total")):
            m = None
        if m is None:
            args = [vcfg["exe"], "--mmproj", vcfg["mmproj"], "--model", vcfg["model"], "--gpu", "--max-tokens", str(cap),
                    "--measure"] + (["--no-flash-attn"] if vcfg.get("no_flash_attn") else [])
            print(f"[abyss] images: measuring the vision encoder on this GPU ({cap} image tokens) ...", flush=True)
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=600, env=env)
                # only a measurement that ran to its end (an encoder whose warm-up failed exits 1 without one)
                f = next((l.split() for l in r.stdout.splitlines() if l.startswith("MEM ")), None) \
                    if r.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired):
                f = None
            if f is None or len(f) != 4 or not all(x.isdigit() for x in f[1:]) or int(f[3]) == 0:
                return None
            # its weights and work buffers, the context this process had (and whatever else used the card then -
            # the safe side), and 256 MB of slack
            m = cache[key] = {"bytes": int(f[1]) + int(f[2]) + (256 << 20), "total": int(f[3])}
            try:
                cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            except OSError:
                pass
        if len(caps) == 1 or m["bytes"] <= 0.15 * m["total"] or i == len(caps) - 1:
            return cap, int(m["bytes"])
    return None


def trained_context(model_dir) -> int | None:
    """The context the model was trained for (`<arch>.context_length` in its first GGUF's header; GLM-5.3-Flash:
    1,048,576): the top of the dashboard's Context size.  None when there is no readable GGUF."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        from gguf_reader import GGUFFile
        shards = sorted(Path(model_dir).glob("*-00001-of-*.gguf")) or sorted(Path(model_dir).glob("*.gguf"))
        if not shards:
            return None
        md = GGUFFile(shards[0]).metadata
        n = md.get(f"{md.get('general.architecture', '')}.context_length")
        return int(n) if isinstance(n, int) and n > 0 else None
    except Exception:  # noqa: BLE001 - a header it can't read: the fallback range
        return None


class GpuSelectError(ValueError):
    """A config's "gpu" names a card by UUID that this PC does not have (or that matches several)."""


def _uuid_key(s: str) -> str:
    """A GPU UUID as compared: lower case, without "GPU-" / "0x" and dashes (nvidia-smi -L prints GPU-88044da7-d824-...,
    rocm-smi --showuniqueid 0x1f5e..., rocminfo / the engine GPU-1f5e...: the same card's id either way)."""
    t = str(s).strip().lower()
    for p in ("gpu-", "0x"):
        if t.startswith(p):
            t = t[len(p):]
    return t.replace("-", "")


def parse_gpu_listing(text: str) -> list[dict]:
    """`abyss --list-gpus`'s rows: index <tab> uuid <tab> pci <tab> name (lines starting with # are comments; uuid
    "-" when the card reports none)."""
    out = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\r\n").split("\t")
        if len(f) < 4 or not f[0].strip().isdigit():
            continue
        out.append({"index": int(f[0]), "uuid": "" if f[1].strip() == "-" else f[1].strip(),
                    "pci": f[2].strip(), "name": f[3].strip()})
    return out


def describe_gpus(devices: list[dict]) -> str:
    return "\n".join(f"  {d['index']}: {d['name']}  UUID {d['uuid'] or '(none reported)'}  PCI {d['pci']}"
                     for d in devices) or "  (no GPU found)"


def resolve_gpu_items(items: list, devices: list[dict] | None) -> list[int]:
    """The config's "gpu" entries as the index the visible-devices variable takes: an index as it is; a UUID (or a
    unique prefix of one) as the index of the one listed card it names.  `devices` is the engine's listing (None: not
    readable)."""
    out = []
    for x in items:
        if isinstance(x, int) or str(x).strip().isdigit():
            out.append(int(x))
            continue
        want = _uuid_key(x)
        if devices is None:
            raise GpuSelectError(f'the config names GPU "{x}" by UUID, but the engine could not list this PC\'s GPUs '
                                 f'(abyss --list-gpus): use its number instead ("gpu": [0])')
        hits = [d for d in devices if want and d["uuid"] and _uuid_key(d["uuid"]).startswith(want)]
        if len(hits) == 1:
            out.append(hits[0]["index"])
            continue
        what = "matches several GPUs" if hits else "matches no GPU on this PC"
        none = "" if any(d["uuid"] for d in devices) or not devices else (
            "\n  (these cards report no UUID - AMD on Windows may not: name the card by its number)")
        raise GpuSelectError(f'the config\'s GPU "{x}" {what}; the GPUs found:\n{describe_gpus(devices)}{none}')
    return out


def list_gpus(exe: str, lib_dirs=None) -> list[dict] | None:
    """This PC's GPUs as the engine numbers them (`abyss --list-gpus`: the runtime's own listing, CUDA in PCI bus
    order); None when the engine does not run.  Read fresh every time: cards come and go between runs."""
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    dirs = [d for d in lib_dirs or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        r = subprocess.run([str(exe), "--list-gpus"], env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_gpu_listing(r.stdout) if r.returncode == 0 else None


_GPU_RESOLVED: dict = {}   # (this process only: a new run lists the cards again)


def gpu_items(cfg: dict) -> list:
    """The config's "gpu" entries as written: ints, and UUID strings."""
    g = cfg.get("gpu")
    if g is None or g == "" or g is False:
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [x if isinstance(x, int) else str(x).strip() for x in items if str(x).strip() != ""]


def gpu_by_uuid(cfg: dict) -> bool:
    """Whether the config names any GPU by UUID."""
    return any(not (isinstance(x, int) or str(x).isdigit()) for x in gpu_items(cfg))


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them (PCI bus order); [] when it names none.  An entry may also be the card's UUID or a unique prefix of
    it ("GPU-88044da7", nvidia-smi -L; AMD: rocm-smi --showuniqueid), which names the same card when others are
    attached or removed: the engine's listing turns it into today's number (GpuSelectError when it names none)."""
    items = gpu_items(cfg)
    if not gpu_by_uuid(cfg):
        return [int(x) for x in items]
    key = (str(cfg.get("exe")), tuple(map(str, items)))
    if key not in _GPU_RESOLVED:
        devices = list_gpus(cfg["exe"], cfg.get("lib_dirs")) if cfg.get("exe") else None
        _GPU_RESOLVED[key] = resolve_gpu_items(items, devices)
        if devices:
            by = {d["index"]: d for d in devices}
            for x, i in zip(items, _GPU_RESOLVED[key]):
                if not (isinstance(x, int) or str(x).isdigit()):
                    print(f"[abyss] GPU {x} is {(by.get(i) or {}).get('name', '?')} (number {i} now)", flush=True)
    return list(_GPU_RESOLVED[key])


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32")."""
    args = list(cfg["args"])
    # "uncensor": <file.abl> (--abl-build's, docs/MANUAL): the refusal-direction edit, switched per request ("uncensor")
    if cfg.get("uncensor") and "--uncensor" not in args:
        args += ["--uncensor", str(cfg["uncensor"])]
    # "parallel": N or "auto" (Inkling 2 Mini): N requests decode together (--parallel; other models ignore it)
    par = cfg.get("parallel")
    if par not in (None, "", 1, "1") and "--parallel" not in args:
        args += ["--parallel", str(par)]
    if len(gpu_list(cfg)) > 1 and "--layer-split" not in args:
        args += ["--layer-split", layer_split_value(cfg)]
    return args


def layer_split_value(cfg: dict) -> str:
    """The --layer-split the server passes with several GPUs: the config's "layer_split" ("auto" by default) - but "0"
    when the config's env says STRATA_GLM_SPLIT=0 or turns the expert helper on (#77: the helper needs an unsplit model,
    and an env-only "STRATA_GLM_SPLIT": "0" used to lose to the server's own "auto")."""
    if _cfg_env(cfg, "STRATA_GLM_SPLIT").strip() == "0":
        return "0"
    helper = _cfg_env(cfg, "STRATA_GLM_EXPERT_HELPER").strip()
    if helper not in ("", "0"):
        return "0"
    return str(cfg.get("layer_split") or "auto")


def layer_split_note(cfg: dict) -> str | None:
    """The startup line about the layer split, from the argument the engine really gets (#77: it used to say "split"
    from the config alone, also when "args" or the env had turned the split off)."""
    if len(gpu_list(cfg)) < 2:
        return None
    args = engine_args(cfg)
    val = args[args.index("--layer-split") + 1] if "--layer-split" in args[:-1] else "auto"
    if val == "0":
        helper = _cfg_env(cfg, "STRATA_GLM_EXPERT_HELPER").strip()
        why = f"the expert helper on GPU {gpu_list(cfg)[int(helper)]}" if helper.isdigit() and 0 < int(helper) < \
            len(gpu_list(cfg)) else "layer split off"
        return f"[abyss] GPUs {gpu_list(cfg)}: the model on GPU {gpu_list(cfg)[0]}, no layer split ({why})"
    return f"[abyss] layer split across GPUs {gpu_list(cfg)} ({val})"


# the integrated Radeons the iGPU lane (libabyss_igpu.so) runs on
IGPU_ARCHS = ("gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153")


def amd_gpu_nodes(base: str = "/sys/class/kfd/kfd/topology/nodes") -> list[dict]:
    """The AMD GPUs as HIP numbers them (the KFD topology's GPU nodes in order, the CPU nodes skipped): index, arch,
    PCI address ("0000:c7:00.0", from the node's domain and location_id) and whether it is an integrated Radeon."""
    try:
        nodes = sorted((n for n in os.listdir(base) if n.isdigit()), key=int)
    except OSError:
        return []
    found = []
    for n in nodes:
        try:
            props = dict(l.split(" ", 1) for l in Path(base, n, "properties").read_text().splitlines() if " " in l)
            ver = int(props.get("gfx_target_version") or 0)
            if ver == 0 or int(props.get("simd_count") or 0) == 0:
                continue
            loc, dom = int(props.get("location_id") or 0), int(props.get("domain") or 0)
        except (OSError, ValueError):
            continue
        arch = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
        found.append({"index": len(found), "arch": arch, "igpu": arch in IGPU_ARCHS,
                      "pci": f"{dom:04x}:{loc >> 8:02x}:{(loc >> 3) & 0x1f:02x}.{loc & 7}"})
    return found


def amd_igpu_index(base: str = "/sys/class/kfd/kfd/topology/nodes") -> int | None:
    """The integrated Radeon's HIP number, or None."""
    return next((g["index"] for g in amd_gpu_nodes(base) if g["igpu"]), None)


def hip_gpu_list(cfg: dict) -> list[int]:
    """The config's AMD GPUs as HIP numbers them now.  HIP's order is the order the driver found the GPUs at boot,
    which can change (an OCuLink / USB4 card attached after boot comes after the iGPU, a BIOS update renumbers the
    buses): setup also writes their PCI addresses ("gpu_pci"), which name the same cards whatever their numbers."""
    gpus = gpu_list(cfg)
    want = cfg.get("gpu_pci")
    if not want or gpu_by_uuid(cfg):    # (a UUID names the card itself: already this boot's number)
        return gpus
    nodes = amd_gpu_nodes()
    by_pci = {g["pci"]: g["index"] for g in nodes}
    found = [by_pci.get(str(a).lower()) for a in want]
    if nodes and all(i is not None for i in found):
        if found != gpus:
            print(f"[abyss] the AMD GPU(s) at {', '.join(want)} are HIP number {','.join(map(str, found))} now "
                  f"(the config says {','.join(map(str, gpus))}): using {','.join(map(str, found))}", flush=True)
        return found
    if nodes:
        print(f"[abyss] WARNING: no AMD GPU at {', '.join(str(a) for a in want if str(a).lower() not in by_pci)} "
              f"(the config's gpu_pci): using the config's GPU numbers {','.join(map(str, gpus))}", flush=True)
    return gpus


def _cfg_env(cfg: dict, key: str) -> str:
    """An engine setting as the engine will see it: the config's "env" first, then this server's environment."""
    v = (cfg.get("env") or {}).get(key)
    return str(v if v is not None else os.environ.get(key, ""))


def gpu_roles(cfg: dict, gpus: list[int]) -> dict:
    """{GPU number: "main" | "split" | "helper"} for the Monitor: the first card holds the model, the others a layer
    split's share - but the STRATA_GLM_EXPERT_HELPER card (its place in the visible list, docs/EXPERT_HELPER.md)
    only holds decode experts beside it."""
    roles = {g: "main" if n == 0 else "split" for n, g in enumerate(gpus)}
    helper = _cfg_env(cfg, "STRATA_GLM_EXPERT_HELPER").strip()
    if helper.isdigit() and 0 < int(helper) < len(gpus):
        roles[gpus[int(helper)]] = "helper"
    return roles


def igpu_lane_device(cfg: dict, gpus: list[int]) -> tuple | None:
    """(HIP number or None, PCI address, arch) of the integrated Radeon the iGPU lane can compute on, for the Monitor -
    None when the lane is off (STRATA_GLM_IGPU=0), there is none, the model itself runs on it or a HIP layer split
    leaves it out (child_env lists it only beside one discrete card).  A CUDA run numbers it nowhere: None."""
    if _cfg_env(cfg, "STRATA_GLM_IGPU").strip() == "0":
        return None
    hip = cfg.get("backend") == "hip"
    if hip and len(gpus) > 1:
        return None
    node = next((g for g in amd_gpu_nodes() if g["igpu"]), None)
    if node is None or (hip and node["index"] in gpus):
        return None
    return (node["index"] if hip else None), node["pci"], node["arch"]


def model_drives(cfg: dict, model_dir) -> list[tuple[str, str]]:
    """[(role, folder)] whose drives the Monitor reads: the model's shards ("model") and each STRATA_GLM_MIRROR copy
    ("mirror", folders separated by ':')."""
    out = [("model", str(model_dir))] if model_dir else []
    for d in _cfg_env(cfg, "STRATA_GLM_MIRROR").split(":"):
        if d.strip():
            out.append(("mirror", d.strip()))
    return out


QUANT_RE = re.compile(r"(?:UD-)?(?:IQ\d_[A-Z]+|Q\d_K(?:_[A-Z]+)?|Q\d_\d|MXFP4|BF16|F16|F32)(?![A-Za-z0-9])")


def model_label(model_dir) -> tuple[str | None, str | None]:
    """(the model's name with its quant, the quant) from its GGUF set, as `--bench` names it (abyss.py model_key: the
    first shard's name without "-00001-of-0000N", else the largest .gguf): ("DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS",
    "UD-IQ2_XXS").  None for what can't be told (no GGUF beside the pack: EXL3)."""
    try:
        names = sorted(p.name for p in Path(model_dir).glob("*.gguf")) if model_dir else []
    except OSError:
        names = []
    first = [n for n in names if re.search(r"-00001-of-\d{5}\.gguf$", n)]
    if first:
        stem = re.sub(r"-00001-of-\d{5}\.gguf$", "", first[0])
    elif names:
        stem = Path(max(names, key=lambda n: (Path(model_dir) / n).stat().st_size)).stem
    else:
        return None, None
    q = QUANT_RE.findall(stem)
    return stem, (q[-1] if q else None)


# Routing profiles Abyss ships (data/expert_counts/<name>.txt, tools/glm_expert_prior.py's expert_counts.txt over a
# broad prompt set): the engine warms its tiers in that order and sizes each layer's VRAM share from it when the pack
# has no expert_counts.txt of its own.  A pack is matched by its tensors (the model's own, whatever the quant).
# Qwen3.8-Flash-Next: 36 prompts (prose, code, math, Japanese), 8.2M routes; RTX 5090 + Gen4 x4, ISTA IQ3_S, 4 greedy
# answers: VRAM hits 60-77% -> 79-91%, drafter-on 88 -> 115 tok/s, token by token 79 -> 94
SHIPPED_PRIORS = (("qwen38-flash-next", ("blk.0.hc_attn_down.weight", "output_hc_down.weight"), 512),)


def shipped_prior(cfg: dict) -> str:
    """The shipped routing profile for the config's --glm-pack ("" when the pack has its own or none matches)."""
    args = cfg.get("args") or []
    if "--glm-pack" not in args[:-1]:
        return ""
    pack = Path(args[args.index("--glm-pack") + 1])
    if (pack / "expert_counts.txt").exists():
        return ""
    try:
        names = {l.split(" ", 1)[0] for l in (pack / "index.txt").read_text(errors="replace").splitlines()}
        head = (pack / "native_experts.txt").read_text(errors="replace").split("\n", 1)[0]
    except OSError:
        return ""
    for name, tensors, n_expert in SHIPPED_PRIORS:
        f = Path(__file__).resolve().parents[1] / "data" / "expert_counts" / f"{name}.txt"
        if all(t in names for t in tensors) and f"n_expert {n_expert}" in head and f.exists():
            return str(f)
    return ""


_WINDOWS_TEST = False   # (tests: child_env as on Windows)


def child_env(cfg: dict) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    if gpu_list(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (setup's KFD order)
        gpus = hip_gpu_list(cfg)
        # one discrete GPU on an APU: the iGPU listed after it, for the iGPU lane (the engine runs on the first)
        lane = str((cfg.get("env") or {}).get("STRATA_GLM_IGPU", env.get("STRATA_GLM_IGPU", ""))) != "0"
        igpu = amd_igpu_index() if lane and len(gpus) == 1 else None
        if igpu is not None and igpu not in gpus:
            gpus = gpus + [igpu]
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpus)
        # two hardware queues a device unless the shell or the config says otherwise: an AI PRO R9700's DeepSeek V4
        # prompts 8K / 16K ran 586-650 / 676-684 tok/s on 1 (a setting R9700 guides spread against a MES firmware's
        # idle power; the same 12 W idle here either way), 653-737 / 748-756 on ROCm's 4 and 866-995 / 999-1,011 on 2
        env.setdefault("GPU_MAX_HW_QUEUES", "2")
        # Windows: rocBLAS without hipBLASLt unless the shell or the config says otherwise - the FP16 hipblasGemmEx
        # crashed in amdhip64_7.dll once rocBLAS handed it to hipBLASLt (RX 9060 XT, ROCm SDK 7.14.1, #49; the same
        # stack in ROCm/rocm-libraries#8242 on 7.14 nightlies); only the products the own GEMM leaves to hipBLAS
        if os.name == "nt" or _WINDOWS_TEST:
            env.setdefault("ROCBLAS_USE_HIPBLASLT", "0")
    elif gpu_list(cfg):                              # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        env[str(k)] = str(v)
    prior = shipped_prior(cfg)
    if prior and "STRATA_GLM_PRIOR" not in env:
        env["STRATA_GLM_PRIOR"] = prior
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]

    def encode(self, text, parse_special=False):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if parse_special and text.startswith(s, i):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    @property
    def special_tokens(self) -> dict[str, int]:
        return {s: 256 + k for k, s in enumerate(self.SPECIALS)}

    def encode_spans(self, text, plain):
        """encode(text, parse_special=True) with no special matched inside the `plain` (start, end) ranges
        (strata_tokenizer.Tokenizer.encode_spans)."""
        out, seg = [], 0
        for a, b in list(plain) + [(len(text), len(text))]:
            out += self.encode(text[seg:a], parse_special=True) + self.encode(text[a:b])
            seg = b
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ core
class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool | None = None):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.vision_off: str | None = None   # why a configured image encoder is not running (main())
        # a message's special-token text stays text (ContentGuard); a template that splits a turn's reasoning off at
        # its </think> still sees the marker in an assistant's content, and so do the model's own tags (ContentGuard)
        self.guard = ContentGuard(getattr(tokenizer, "special_tokens", None) or {},
                                  split_think=any(f"split({q}</think>{q})" in template.source for q in "'\""),
                                  model_tags=getattr(tokenizer, "user_defined", ()))
        # --fit-max-tokens: clamp the output cap instead of 400.  None (neither the flag nor the config's
        # "fit_max_tokens" says): the Anthropic API clamps (its max_tokens is a required ceiling - Claude Code sends
        # its model's own maximum, 128K, whatever the server's context), the OpenAI API refuses; False: both refuse
        self.fit_max_tokens = fit_max_tokens
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.default_effort = None                    # the run config's `reasoning_effort`: a request without one
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        # the engine's turn: one request at a time, or the engine's par=N together (EngineGate.shared)
        self.fifo = EngineGate(lambda: getattr(self.engine, "parallel", 1))
        self.stopping = False            # the server is ending: a request still queued is refused, not started
        self.quit = threading.Event()    # POST /api/shutdown: main() ends the server (cut_in_flight, then the engine)
        self.quit_force = False          # ... killing the engine instead of asking it to end
        self.allow_shutdown = True       # the run config's "allow_shutdown": false turns POST /api/shutdown off
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.rate = collections.deque(maxlen=32)        # (time, generated) samples for the live tok/s window
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0, "drafts_accepted": 0, "drafts_offered": 0}
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        self.config_path = None                          # the run config (a context change is saved into it)
        self.model_dir = None                            # the model's folder (free disk on the dashboard)
        # what the Monitor and Abyss Terminal name the run by (main: the config, the GGUF set): /metrics "engine"
        self.label = {"display_name": None, "quant": None, "config": None, "backend": None}
        self.trained_context = None                      # what the model was trained for (its GGUF): the slider's top
        self.reload = None                               # a context change: {state, from, to, started, error}
        self.updater = Updater(MAYA_VERSION)             # About > Updates: a newer release, and updating to it
        # The ids that end an answer server-side.  A string that is not a special token in this vocabulary
        # (GLM-5.3 has no <|im_end|>) encodes to its TEXT pieces, whose ids occur inside ordinary answers -
        # stopping on them would cut generation at any '<'.  Only single-token (real special) encodings count.
        def _special_ids(s: str) -> list[int]:
            ids = tokenizer.encode(s, parse_special=True)
            return ids if len(ids) == 1 else []
        # GLM ends an assistant turn with the next role's token (<|user|> / <|observation|>): the engine stops on it,
        # and it must not reach the answer's text either
        self.stop_ids = set(_special_ids(IM_END) + _special_ids("<|endoftext|>") + _special_ids("<|user|>") +
                            _special_ids("<|observation|>") + _special_ids("<\uff5cend\u2581of\u2581sentence\uff5c>") +
                            # (Laguna: an assistant turn ends with </assistant>, a document with its EOS)
                            _special_ids("</assistant>") + _special_ids("\u3008|EOS|\u3009") +
                            # (Hy4-flash: an assistant turn ends with <｜hy_end:opensource｜>)
                            _special_ids(HY4_END) +
                            # (Ling-3.x, Bailing V3 template: a turn ends with <|role_end|>, also its EOS)
                            _special_ids(LING_END) +
                            # (Hy-MT3: a turn ends with its EOS, <eos:6124c78e>)
                            _special_ids(HYMT_END) + _special_ids(GIGA_END) +
                            # (ERNIE 5.5: a turn ends with <|ernie:im_end|>, also its EOS)
                            _special_ids(ERNIE_END) +
                            # (Xing4.1-Preview: a turn ends with <_end>, its EOS - without it here the engine still
                            # stopped on the GGUF's own end token, but the token's text reached the answer)
                            _special_ids(XING_END))
        if getattr(template, "giga", False):   # (GigaChat4 ends its answer with the EOS, </s>, as the model card's runs do)
            self.stop_ids |= set(_special_ids("</s>"))
        # Mistral (NemoChonk): a turn ends with the EOS, </s>; its reasoning and call markers are special tokens
        mistral = getattr(template, "mistral", False)
        if mistral:
            self.stop_ids |= set(_special_ids("</s>"))
        # Muse-Glimmer: a turn ends with <|eot|> (its messages in between with <|eom|>), a document with <|end_of_text|>
        muse = getattr(template, "muse", False)
        if muse:
            self.stop_ids |= set(_special_ids(MUSE_EOT) + _special_ids("<|end_of_text|>"))
        # llm-jp-4.x (Harmony): the answer ends with <|return|>, a call with <|call|> (the messages between with <|end|>)
        harmony = getattr(template, "harmony", False)
        if harmony:
            self.stop_ids |= set(sum((_special_ids(x) for x in HARMONY_STOPS), []))
        gemma = getattr(template, "gemma4", False)
        if gemma:
            # Gemma 4: a turn ends with <turn|>; after its calls it writes <|tool_response> (the results come from the
            # client); <eos> (1) is a NORMAL entry in its GGUF's vocabulary, so it is found by its text, not encoded
            self.stop_ids |= set(_special_ids(GEMMA_END) + _special_ids(GEMMA_RESULT))
            vocab = getattr(tokenizer, "ids", None)
            eos = vocab.get("<eos>") if isinstance(vocab, dict) else None
            if isinstance(eos, int):
                self.stop_ids.add(eos)
        # (as the engine gets them: the template's turn end first - the answer-loop guard ends a turn with it)
        turn_end = ((_special_ids(GEMMA_END) if gemma else []) + (_special_ids("</s>") if mistral else []) +
                    (_special_ids(MUSE_EOT) if muse else []) + (_special_ids(HARMONY_STOPS[0]) if harmony else []) +
                    _special_ids(IM_END) + _special_ids("</assistant>") + _special_ids(HY4_END) +
                    _special_ids(LING_END) + _special_ids(HYMT_END) + _special_ids(GIGA_END) +
                    _special_ids(ERNIE_END) + _special_ids(XING_END))[:1]
        self.stop_order = turn_end + sorted(self.stop_ids - set(turn_end))
        # the tool call's argument tags as one token each (GLM-5.3), else none: the engine's loop guard closes a looping
        # argument with the second (GEN key arg_ids=)
        arg_open = _special_ids("<arg_value>") or _special_ids("<arg_value:opensource>")      # (Hy4-flash's spelling)
        arg_close = _special_ids("</arg_value>") or _special_ids("</arg_value:opensource>")
        self.arg_ids = arg_open + arg_close if arg_open and arg_close else []
        # Hy4-flash / Hy4.1-flash write a call in GLM's form with their own tags, one token each: <tool_calls:opensource>
        # <tool_call:opensource>NAME<arg_key:opensource>.. - read as GLM's (the parser's), the list's tags not at all.
        # On ids: the same text typed in an answer stays text
        self.tag_text = {}
        for tag in ("tool_call", "arg_key", "arg_value", "tool_calls"):
            for sl in ("", "/"):
                for i in _special_ids(f"<{sl}{tag}:opensource>"):
                    self.tag_text[i] = (f"<{sl}{tag}:opensource>", "" if tag == "tool_calls" else f"<{sl}{tag}>")
        # ... and a model that spells a role marker out of ordinary pieces ('<|', 'user', '|>') has ended its turn just
        # the same: the text stops there.  Only markers that are special tokens in this vocabulary count.
        self.stop_texts = [s for s in ("<|user|>", "<|observation|>", "<|endoftext|>") if _special_ids(s)]
        # the thinking budget (run config `thinking_budget`, tokens; 0 = none): a reasoning block that reaches it is
        # closed with the template's </think> and the answer follows - GLM at High can plan for 14k+ tokens
        self.think_budget = 0
        end = (_special_ids("</think>") or _special_ids("</think:opensource>") or   # (Hy4-flash's spelling)
               _special_ids("</ernie:think>") or                                   # (ERNIE 5.5's)
               (_special_ids("<channel|>") if gemma else []) or                    # (Gemma 4's channel close)
               (_special_ids("[/THINK]") if mistral else []))                      # (Mistral's)
        self.think_end_id = end[0] if end else None
        # Mistral: [TOOL_CALLS], [ARGS], [CALL_ID] (older tokenizers' only) and [THINK] as ids - the calls are read on
        # them (MistralCalls), and the model opens its reasoning itself, at any effort or not at all (run())
        mis = [_special_ids(x) if mistral else [] for x in (MISTRAL_CALLS, MISTRAL_ARGS, MISTRAL_CALL_ID, MISTRAL_THINK)]
        self.mistral_ids = [x[0] if x else None for x in mis] if mis[0] and mis[1] else None
        # Inkling 2: no think tags - a turn is messages, <|message_model|><|content_thinking|> reasoning <|end_message|>
        # <|message_model|><|content_text|> answer <|end_message|> <|content_model_end_sampling|> (its EOS).  The
        # reasoning's <|end_message|> is its think end; the role / content markers are not text (run() drops them); a
        # message that opens with <|content_text|> while the reasoning is open has no reasoning
        ink = [_special_ids(x) for x in ("<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                                         "<|end_message|>", "<|content_model_end_sampling|>")]
        self.ink_ids = [x[0] for x in ink] if all(ink) else None
        inv = _special_ids(INK_CALL) if self.ink_ids is not None else []
        self.ink_invoke_id = inv[0] if inv else None   # (its tool calls: InklingCalls)
        # two more message kinds its template never writes: a call written as text (InklingCalls: text out) and a tool
        # error (a text message) - without them their header swallowed a short message
        more = [_special_ids(x) if self.ink_ids is not None else []
                for x in ("<|content_invoke_tool_text|>", "<|content_tool_error|>")]
        self.ink_more_ids = [x[0] if x else None for x in more]
        # Muse-Glimmer: <|start|>, <|message|>, <|eom|> as ids - its messages are read on them (MuseMessages); the
        # reasoning message's <|eom|> is the think end (the engine's budget closes the reasoning with it, and the model
        # writes the next header itself)
        # (Harmony: the same markers but the message's end, read by HarmonyMessages)
        mu = [_special_ids(x) if muse or harmony else []
              for x in (MUSE_START, MUSE_MESSAGE, HARMONY_END if harmony else MUSE_EOM)]
        self.muse_ids = [x[0] for x in mu] if all(mu) else None
        if self.muse_ids is not None:
            self.think_end_id = self.muse_ids[2]
        if self.ink_ids is not None:
            self.think_end_id = self.ink_ids[3]
            self.stop_ids.add(self.ink_ids[4])
            self.stop_order = [self.ink_ids[4]] + sorted(self.stop_ids - {self.ink_ids[4]})
        # <think> as one token: a template that leaves the opening to the model (MiMo-V2.6-Distill-Qwen-9B's ends the
        # prompt at "<|im_start|>assistant\n") gets it as the answer's first token - not reasoning text (run())
        start = (_special_ids("<think>") or _special_ids("<think:opensource>") or _special_ids("<ernie:think>") or
                 (_special_ids("<|channel>") if gemma else []) or  # (Gemma 4 opens its reasoning channel itself)
                 (_special_ids(MISTRAL_THINK) if mistral else []))   # (... and so does Mistral: [THINK])
        self.think_start_id = start[0] if start else None
        # Qwen's call form (<tool_call><function=NAME>...): its templates' response_template ends the reasoning at a
        # <tool_call> as well as at </think> (2026-11-07), so a call started inside the thinking is still a call
        src = getattr(template, "source", "") or ""
        self.call_ends_think = isinstance(src, str) and "<tool_call>" in src and "<function=" in src
        # what a reasoning block closed by the budget or the loop guard says before its </think> (the engine forces these
        # tokens, then </think>): that the thinking stops here and the answer follows in the question's language.  A bare
        # </think> in the middle of a thought let Qwen3.8 go on thinking in the answer, in English (issue #36).
        # STRATA_GLM_THINK_BRIDGE=<text> another sentence (as given), 0 a bare </think> as before.  The default names the
        # language of the last user turn when its script says it (Japanese, Chinese, Korean): "the language of the
        # question" alone still let an English chain of thought answer in English (1 in 75)
        self.think_bridge = os.environ.get("STRATA_GLM_THINK_BRIDGE")   # None: THINK_BRIDGE with the question's language
        self.think_close_cache = {}
        # whitespace-only single tokens (the template's "\n\n" after </think>): the end guard's "no answer yet"
        self.ws_ids = sorted({i for w in ("\n", "\n\n", "\n\n\n", " ", "  ", " \n", "\n ", " \n\n")
                              for i in tokenizer.encode(w, parse_special=False)[:1]
                              if len(tokenizer.encode(w, parse_special=False)) == 1})
        # the answer's language profile / logit_bias (serve/lang_ban.py): never the ids the server stops, thinks or
        # closes a tool argument on; None: this tokenizer has no vocabulary to classify (the tests' byte tokenizer)
        self.lang_ban = lang_ban.LangBan(tokenizer, keep_ids=set(self.stop_ids) | set(self.arg_ids) |
                                         {i for i in (self.mistral_ids or []) if i is not None} |
                                         ({self.think_end_id} if self.think_end_id is not None else set())) \
            if getattr(tokenizer, "tokens", None) and hasattr(tokenizer, "token_bytes") else None

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[abyss] could not save the shared settings: {e}", flush=True)
        return self.shared

    def check_lang(self, req: dict) -> None:
        """A request's lang / lang_think / logit_bias, checked before anything runs (ValueError -> 400)."""
        if any(req.get(k) is not None for k in ("lang", "lang_think", "logit_bias")) or lang_ban.default_profile():
            if self.lang_ban is None:
                if any(req.get(k) is not None for k in ("lang", "logit_bias")):
                    raise ValueError("lang / logit_bias need the model's tokenizer (vocab.json)")
                return
            lang_ban.check_request(req, self.lang_ban.n_vocab)

    def bias_keys(self, sampling: dict) -> dict:
        """The engine's bias sets for this request (registered with the engine first): {"_bias": .., "_bias_answer": ..}
        - the caller holds the FIFO."""
        if self.lang_ban is None:
            return {}
        whole, answer = self.lang_ban.sets(sampling or {})
        out = {}
        if whole:
            out["_bias"] = lang_ban.register(self.engine, whole)
        if answer:
            out["_bias_answer"] = lang_ban.register(self.engine, answer)
        return out

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        if not s:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        effort = s.get("reasoning_effort")
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                # (a request's own reasoning_effort counts whatever its value - false / 0 / "" too: thinking off)
                if req.get("reasoning_effort") is None and req.get("reasoning") is None and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def close_for_restart(self):
        """Before the server ends for an update: the engine, the pictures encoder and the MCP servers stop first."""
        for part in (self.engine, self.vision, self.mcp):
            try:
                if part is not None and hasattr(part, "close"):
                    part.close()
            except Exception as e:  # noqa: BLE001 - ending anyway
                print(f"[abyss] stopping {type(part).__name__}: {e}", flush=True)

    def reloading(self) -> bool:
        with self.status_lock:
            return bool(self.reload) and self.reload.get("state") in ("waiting", "running")

    def context_limits(self) -> dict:
        """The dashboard's Context size: the range it offers and the engine's measured cost of the current one."""
        info = dict(getattr(self.engine, "info", {}) or {})
        top = self.trained_context or CONTEXT_FALLBACK_MAX
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        return {"context": self.engine.max_context, "min": CONTEXT_MIN, "max": max(top, self.engine.max_context),
                "trained": self.trained_context, "kv_gb": info.get("kv_gb"), "kv_ctx": info.get("kv_ctx"),
                "vram_gb": info.get("vram_gb"), "vram_slots": info.get("vram_slots"), "reload": reload}

    def set_context(self, n: int) -> dict:
        """Reload the engine with an n-token context (the dashboard's Context size), on a thread: after the request in
        flight; new requests get a 503 meanwhile.  A start that fails (the context does not fit) puts the old one back;
        a good one is saved into the run config, so the next start keeps it."""
        lim = self.context_limits()
        if not lim["min"] <= n <= lim["max"]:
            raise ValueError(f"the context must be between {lim['min']} and {lim['max']} tokens")
        with self.status_lock:
            if self.reload and self.reload.get("state") in ("waiting", "running"):
                raise ValueError("the model is already reloading")
            self.reload = {"state": "waiting", "from": self.engine.max_context, "to": n, "started": time.time(),
                           "error": None}
            reload = dict(self.reload)
        threading.Thread(target=self._reload, args=(reload["from"], n), daemon=True).start()
        return reload

    def _restart_with(self, n: int):
        if hasattr(self.engine, "set_context"):     # (restart() ends the running engine with QUIT first)
            self.engine.set_context(n)
            self.engine.restart()
        else:                                            # the mock engine: nothing to start
            time.sleep(float(os.environ.get("STRATA_MOCK_RELOAD_S", "2")))
            self.engine.max_context = n

    def _reload(self, old: int, n: int):
        with self.fifo:                                  # the request in flight finishes first
            with self.status_lock:
                self.reload["state"] = "running"
            print(f"[abyss] reloading the model with a {n}-token context (was {old}) ...", flush=True)
            err = None
            try:
                self._restart_with(n)
            except Exception as e:  # noqa: BLE001 - any failed start: put the old context back
                err = f"the engine did not start with a {n}-token context ({e})"
                print(f"[abyss] {err}; starting it again with {old} ...", flush=True)
                try:
                    self._restart_with(old)
                except Exception as e2:  # noqa: BLE001
                    err += f"; starting again with {old} failed too ({e2}) - the next request tries once more"
            if err is None:
                self._save_context(n)
                print(f"[abyss] the model runs with a {n}-token context now", flush=True)
            with self.status_lock:
                self.reload.update(state="failed" if err else "done", error=err, ended=time.time(),
                                   context=self.engine.max_context)

    def _save_context(self, n: int):
        """--max-context in the run config (its other keys as they are), so the next start keeps the new size."""
        if not self.config_path:
            return
        try:
            p = Path(self.config_path)
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            args = list(cfg.get("args") or [])
            if "--max-context" in args[:-1]:
                args[args.index("--max-context") + 1] = str(int(n))
            else:
                args += ["--max-context", str(int(n))]
            cfg["args"] = args
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            os.replace(tmp, p)
        except (OSError, ValueError) as e:
            print(f"[abyss] could not save the new context in {self.config_path}: {e}", flush=True)

    def storage(self) -> dict | None:
        """The model's folder and the free space on its drive (About)."""
        if not self.model_dir:
            return None
        try:
            import shutil
            u = shutil.disk_usage(self.model_dir)
            return {"path": str(self.model_dir), "free": u.free, "total": u.total}
        except OSError:
            return None

    def report(self) -> str:
        """A plain-text report for an issue (the dashboard's Copy report): versions, this PC, the engine's facts, the
        run config without its secrets, and the engine log's telling lines."""
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, st = tel.get("now") or {}, tel.get("static") or {}
        gib = lambda b: f"{b / 2**30:.1f} GB" if isinstance(b, (int, float)) else "?"  # noqa: E731
        import platform
        out = [f"Abyss {MAYA_VERSION or '?'} - report of {time.strftime('%Y-%m-%d %H:%M')}",
               f"System: {platform.platform()}, Python {platform.python_version()}",
               f"GPU: {st.get('gpu_name') or 'not readable'} ({gib(hw.get('gpu_mem_total'))} VRAM)",
               f"CPU: {st.get('cpu_name') or '?'}, {st.get('threads') or '?'} threads; RAM {gib(hw.get('ram_total'))}",
               f"Model: {self.model}, context {self.engine.max_context}"]
        info = dict(getattr(self.engine, "info", {}) or {})
        if info:
            out.append("Engine: " + " ".join(f"{k}={v}" for k, v in sorted(info.items())))
        if self.config_path:
            try:
                cfg = json.loads(Path(self.config_path).read_text(encoding="utf-8-sig"))
                secret = re.compile(r"key|token|secret|password", re.I)
                env = {k: ("***" if secret.search(k) else v) for k, v in (cfg.get("env") or {}).items()}
                out.append(f"Config: {Path(self.config_path).name}: args {' '.join(map(str, cfg.get('args') or []))}; "
                           f"gpu {cfg.get('gpu')}; env {json.dumps(env)}")
            except (OSError, ValueError):
                pass
        log = getattr(self.engine, "log_path", None)
        if log:
            try:
                with open(log, "rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - (2 << 20)))
                    lines = f.read().decode("utf-8", "replace").splitlines()
                keep = [ln for ln in lines if REPORT_LINES.search(ln)]
                out += ["", f"Engine log ({log}), the telling lines of the last 2 MB:"] + keep[-150:]
            except OSError:
                pass
        return "\n".join(out) + "\n"

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "amd_gpus", None), roles=getattr(self, "gpu_roles", None),
                                       igpu=getattr(self, "igpu", None), drives=getattr(self, "drives", None))
            if isinstance(self.engine, StrataEngine):
                self.engine.gpu_busy = self._gpu_busy     # the stall watchdog's third sign of work

    def _gpu_busy(self) -> bool:
        """Any of the engine's GPUs busier than STALL_GPU_BUSY in the telemetry's last sample (one a second); the
        iGPU lane's Radeon is not counted - it also draws the desktop."""
        now = self.telemetry.now
        utils = [g.get("util") for g in now.get("gpus") or [] if g.get("role") != "igpu"] or [now.get("gpu_util")]
        return any(isinstance(u, (int, float)) and u > STALL_GPU_BUSY for u in utils)

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating."""
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            s = dict(self.status)
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        return s["generated"] / max(1e-6, time.time() - s["first_token"])

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            hist = list(self.history)
            totals = dict(self.totals)
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
            live["prompt_reused"] = getattr(self.engine, "prompt_reused", None)
            live["prompt_disk_ms"] = getattr(self.engine, "prompt_disk_ms", None)
        engine = {"model": self.model, "max_context": self.engine.max_context, "images": self.vision is not None,
                  **dict(getattr(self.engine, "info", {}) or {}), "maya_version": MAYA_VERSION,
                  "trained_context": self.trained_context, **self.label}
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        # the GLM engine's expert tiers (STAT lines): the latest reading and the recent series for the sparklines -
        # every numeric key the lines carried, so keys a newer engine adds have their series too (None where a line
        # had no such key)
        tiers = None
        stat = getattr(self.engine, "stat", None)
        if stat:
            sh = list(getattr(self.engine, "stat_history", []) or [])
            keys = list(TIER_SERIES) + sorted({k for st in sh for k, v in st.items()
                                               if k != "time" and k not in TIER_SERIES and isinstance(v, (int, float))})
            tiers = {"now": stat, "history": {k: [s.get(k) for s in sh] for k in keys}}
        return {"engine": engine, "live": live, "tiers": tiers, "requests": hist[::-1][:None if all_requests else 12],
                "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now, "reload": reload, "storage": self.storage()}

    def health(self) -> dict:
        """GET /health: what this server is and whether it is ready (no key needed)."""
        # the run config's recommended settings: the web app's Chat defaults until its user picks their own
        rec = {k: v for k, v in self.sampling_defaults.items() if k in ("temperature", "top_p", "top_k")}
        if self.default_effort:
            rec["reasoning_effort"] = effort_level(self.default_effort) or self.default_effort
        reloading = self.reloading()
        # whether the engine process runs: a dead one is started again by the next request (issue #27), so
        # "status" stays "ok"; a watchdog that wants to know reads this (the idea from Strata #7586, MIT)
        try:
            engine_alive = bool(self.engine.alive()) if hasattr(self.engine, "alive") else True
        except Exception:  # noqa: BLE001 - a check, never a failure of /health
            engine_alive = False
        return {"status": "updating" if self.updater.busy() else "reloading" if reloading else "ok",
                "engine_alive": engine_alive,
                "max_context": self.engine.max_context, "model": self.model,
                "images": self.vision is not None, "api_key": bool(self.api_key), "defaults": rec,
                "version": MAYA_VERSION, "mcp_tools": bool(self.mcp),
                # which server this is (Strata answers "strata"): Abyss and Maya share this
                # /health and llama.cpp's /props, so a client tells them apart by this field
                "service": "abyss", "config": self.label.get("config"),
                # a reload's engine start, as the first start's (loading_handler)
                "load": load_progress() if reloading else None}

    def terminal_view(self, metrics: dict) -> dict | None:
        """GET /metrics?view=1's "view": the Abyss Terminal's View of these readings (serve/terminal_view.py - the
        Terminal's own code: the token's time split, the bottleneck verdict, the banners ...); None if it fails."""
        try:
            if getattr(self, "_tview", None) is None:
                from serve.terminal_view import TerminalView
                self._tview = TerminalView(self)
            return self._tview.view(metrics, self.health())
        except Exception as e:                       # (a reading the View cannot take must not cost /metrics)
            print(f"[abyss] the Monitor's view failed: {type(e).__name__}: {e}", flush=True)
            return None

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.engine.max_context
        images = self.vision is not None
        return {
            "service": "strata", "model": self.model,
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            "concurrency": {"serving": 1, "requested": 1},       # one request at a time; more wait their turn
            "dialects": ["/v1/chat/completions", "/v1/messages"],
            "vision": {"enabled": images, "available": images, "error": None},
            "activity": {"requests": totals["requests"] + int(busy), "in_flight": int(busy) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            # elastic KV (--kv-elastic 1): the positions mapped now and what the weights hold of the rest; null when
            # the KV cache is allocated whole
            "kv": self.engine.kv_status() if hasattr(self.engine, "kv_status") else None,
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def _prompt_ids(self, messages, tools, kwargs, force, v41_images, tail_out=None):
        """-> (the prompt's ids, the forced call's opening).  The template renders the messages with every special
        token's text inside them swapped for a sentinel (ContentGuard): that text goes back in as plain text, the
        template's own markers stay special.  v41_images (DeepSeek V4.1): each image is None in the ids, its place."""
        raw = os.environ.get("STRATA_RAW_SPECIALS") == "1"   # the old encode: every special's text a token
        messages = self.template.arrange(messages)
        messages = fold_messages(messages)   # (PDF text's Kangxi / CJK radicals -> the ideographs: serve/radicals.py)
        if self.template.dsv4_0731:   # V4 0731: a Japanese request without a system message gets "answer in Japanese"
            messages = ja_system_prompt(messages)
        messages, shown = (messages, tools) if raw else self.guard.messages(messages, tools)
        # DeepSeek V4.1: every image becomes a sentinel in the text.  The GGUF templates print a message's content as it
        # is; the official one writes its own <｜deepseek_image｜> for an image block, which the path below would not take
        # for an image (no start marker before it), so it gets the sentinel too: the same prompt, the blocks joined by a
        # blank line either way
        if v41_images:
            messages = v41_images_as_text(messages)
        if not raw and kwargs.get("json_schema") is not None:   # (response_format's schema: its strings are text too)
            kwargs = {**kwargs, "json_schema": self.guard.value(kwargs["json_schema"])}
        prompt = self.template.render(messages, tools=shown, **kwargs)
        if kwargs.get("enable_thinking") is False and prompt.endswith("<think>"):
            # GLM-5.3's template opens the thinking block whatever it is told (no enable_thinking, and an effort it
            # does not know means 'max'): with thinking off the answer was written inside an open <think>.  Close
            # it empty, the form the same template writes for a past turn that did not think.
            prompt += "</think>"
        prefill = ""
        if force is not None and tools and getattr(self.template, "ink", False):
            # Inkling: a named call opens its call message (InklingCalls reads the JSON).  "any" with one tool offered
            # is that tool named (without an opening the model wrote a call 2 times in 10 on Maya's measure, #1160);
            # "any" among several still leaves it to the model
            if not force and len(tools) == 1 and tools[0].get("name"):
                force = tools[0]["name"]
            prefill = ink_call_open(force) if force else ""
            prompt += prefill
        elif force is not None and tools and (getattr(self.template, "muse", False) or
                                              getattr(self.template, "harmony", False)):
            # Muse-Glimmer: the prompt ends with <|start|>assistant - " to=NAME<|message|>" opens a named call's message
            # (MuseMessages reads its <atem:function_calls>); "any" leaves the recipient to the model
            if not force and len(tools) == 1 and tools[0].get("name"):
                force = tools[0]["name"]
            opening = harmony_call_open if getattr(self.template, "harmony", False) else muse_call_open
            prefill = opening(force) if force else ""   # (Harmony: " to=functions.NAME<|channel|>commentary ..")
            prompt += prefill
        elif force is not None and tools and getattr(self.template, "gemma4", False):
            # Gemma 4: <|tool_call>call:NAME{ (a named tool), or the block's opening for "any"
            prefill = "<|tool_call>call:" + (force + "{" if force else "")
            prompt += prefill
        elif force is not None and tools and getattr(self, "mistral_ids", None) is not None:
            # Mistral: [TOOL_CALLS]NAME[ARGS] (a named tool; "any" with one tool offered is that tool), or the marker
            # alone for "any" among several - the model writes the name (MistralCalls reads the rest)
            if not force and len(tools) == 1 and tools[0].get("name"):
                force = tools[0]["name"]
            prefill = mistral_call_open(force)
            prompt += prefill
        elif force is not None and tools:
            # GLM's form opens with the tool's name, Qwen's with <function=NAME>
            hy4_calls = "<tool_call{}>" in self.template.source and bool(getattr(self, "tag_text", None))
            glm_calls = ("<arg_key>" in self.template.source or "<param_key>" in self.template.source or   # (Xing4.1)
                         hy4_calls)
            prefill = CALL_START + (force if glm_calls else "\n" + (f"<function={force}>\n" if force else ""))
            # (Hy4-flash: its own spelling in the prompt, GLM's for the parser - see tag_text)
            prompt += "<tool_calls:opensource><tool_call:opensource>" + force if hy4_calls else prefill
        if tail_out is not None:
            tail_out[:] = self._gen_tail(messages, shown, kwargs, prompt)
        if getattr(self.template, "ling", False):   # (the sentinels hide a message's own markers: these are the template's)
            prompt = prompt.replace(LING_IMAGE, LING_IMAGE + "\n")
        prompt, spans = (prompt, []) if raw else self.guard.restore(prompt)
        if not v41_images:
            return self.tok.encode_spans(prompt, spans), prefill
        # the prompt up to each sentinel, then None: this image's place (expanded to its rows in prepare()).  The
        # sentinel is the template's text, never a message's (ContentGuard), so no plain range crosses one
        ids, at = [], 0
        pieces = prompt.split(V41_IMAGE_SENTINEL)
        for k, piece in enumerate(pieces):
            local = [(a - at, b - at) for a, b in spans if at <= a and b <= at + len(piece)]
            ids += self.tok.encode_spans(piece, local) if piece else []
            at += len(piece) + len(V41_IMAGE_SENTINEL)
            if k < len(pieces) - 1:
                ids.append(None)
        return ids, prefill

    def _gen_tail(self, messages, tools, kwargs, prompt) -> list:
        """The ids of what the prompt adds after its last message (the generation prompt: Qwen's
        `<|im_start|>assistant\\n<think>\\n`, a forced call's opening), [] when the template's render without it is
        not the prompt's start.  Template text only (no message's), so it is encoded with the specials parsed."""
        if os.environ.get("STRATA_SNAP_AT") == "0":
            return []
        try:
            head = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        except Exception:   # (a template that insists on the generation prompt: the snapshot where it was)
            return []
        if not head or len(head) >= len(prompt) or not prompt.startswith(head):
            return []
        return self.tok.encode_spans(prompt[len(head):], [])

    def prepare(self, messages, tools, kwargs, max_new=None, fit=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  fit: a max_new beyond the context left is shortened to it (None: --fit-max-tokens'
        choice) instead of a 400.  A tool_choice that requires a call ("_force_tool": "" any, else the tool's name)
        starts the answer with the call's opening, thinking off; that text goes back in kwargs["_prefill"] for run()."""
        given, force = kwargs, kwargs.get("_force_tool")
        kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}   # (the server's own keys: not the template's)
        if force is not None and tools:
            kwargs["enable_thinking"] = False
            kwargs.pop("effort_raw", None)   # (a forced call does not think at any level, Inkling's "minimal" too)
        if self.default_effort and "reasoning_effort" not in kwargs and "enable_thinking" not in kwargs:
            kwargs = {**kwargs, **effort_kwargs(self.default_effort)}   # the run config's thinking level
        if (getattr(self.template, "gemma4", False) or getattr(self.template, "minicpmo", False)) and \
                "reasoning_effort" not in kwargs and "enable_thinking" not in kwargs:
            # Gemma 4, MiniCPM-o 5.5: no level is its template's default, thinking off (the prompt ends with a closed, empty block);
            # chat_template_kwargs {"enable_thinking": true} turns it on (openai_to_messages' _think_on)
            kwargs["enable_thinking"] = bool(given.get("_think_on")) and force is None
        if getattr(self.template, "hymt", False) and "reasoning_effort" not in kwargs and "enable_thinking" not in kwargs:
            # Hy-MT3: no level is the template's no_think (the prompt ends with <think></think>): the answer is content
            kwargs["enable_thinking"] = False
        messages = self.template.arrange(messages)   # (before images_of: Mistral moves a picture)
        images = images_of(messages)
        v41_images = bool(images) and self.template.dsv4
        tail = []
        ids, prefill = self._prompt_ids(messages, tools, kwargs, force, v41_images, tail)
        given["_prefill"] = prefill
        if v41_images and ids.count(None) != len(images):
            raise ValueError("the chat template dropped an image")
        self.embeddings.path = None
        if images:
            if self.vision is None:
                if self.vision_off:
                    raise ValueError(self.vision_off)
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images")
            # the template's image markers: GLM-5.3 writes <|begin_of_image|><|image|><|end_of_image|>, Qwen
            # <|vision_start|><|image_pad|><|vision_end|>
            glm = "<|begin_of_image|>" in self.template.source
            image_pad, image_start = ("<|image|>", "<|begin_of_image|>") if glm else (IMAGE_PAD, VISION_START)
            if getattr(self.template, "hy4", False):   # Hy4-flash: <｜hy_image▁start｜><｜hy_image▁pad｜><｜hy_image▁end｜>
                image_pad, image_start = HY4_IMAGE_PAD, HY4_IMAGE_START
            if getattr(self.template, "ink", False):   # Inkling 2: <|content_image|><|unused_200054|><|end_message|>
                image_pad, image_start = INK_IMAGE_PAD, INK_IMAGE_START
            if v41_images:   # DeepSeek V4.1: one <｜deepseek_image｜> a row, no start marker (the rows carry their own)
                image_pad = V41_IMAGE
            gemma = getattr(self.template, "gemma4", False) and not glm
            if gemma:        # Gemma 4: the template's lone <|image|> -> <|image>, the rows, <image|>
                image_pad = GEMMA_IMAGE_PAD
            mistral = getattr(self.template, "mistral", False) and not glm and not gemma
            muse = getattr(self.template, "muse", False) and not glm
            if mistral:      # NemoChonk: the template's lone [IMG] -> the rows, [IMG_END]
                image_pad = MISTRAL_IMAGE_PAD
            if muse:         # Muse-Glimmer: the template's lone <|patch|> -> <|image_start|>, the rows, <|image_end|>
                image_pad = MUSE_IMAGE_PAD
            pad = self.tok.encode(image_pad, parse_special=True)[0]
            start = None if v41_images or gemma or mistral or muse else self.tok.encode(image_start, parse_special=True)[0]
            marks = (GEMMA_IMAGE_START, GEMMA_IMAGE_END) if gemma else (MUSE_IMAGE_START, MUSE_IMAGE_END) if muse else None
            wrap = tuple([self.tok.encode(m, parse_special=True)[0]] for m in marks) if marks else ([], [])
            if mistral:
                wrap = ([], [self.tok.encode(MISTRAL_IMAGE_END, parse_special=True)[0]])
            # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
            # run on the GPU at the same time - an encode during a running request left that request stuck at
            # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
            # same FIFO as the requests.
            with self.fifo, self.vision.active():
                encoded = [self.vision.encode(src) for src in images]
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
            literal = self.tok.encode(image_pad, parse_special=False)
            out, k = [], 0
            for j, t in enumerate(ids):
                if t is None and k < len(encoded):   # (V4.1: an image's place)
                    out += [pad] * encoded[k][1]
                    k += 1
                elif t is not None and t == pad and start is not None and j > 0 and ids[j - 1] == start and k < len(encoded):
                    out += [pad] * encoded[k][1]
                    k += 1
                elif (gemma or mistral or muse) and t == pad and k < len(encoded):   # (the template's: a typed one is text, ContentGuard)
                    out += wrap[0] + [pad] * encoded[k][1] + wrap[1]
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                raise ValueError("the prompt and its images do not match")
            ids = out
            combined = self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.sve"
            with open(combined, "wb") as f:
                for path, _ in encoded:
                    f.write(path.read_bytes())
            self.embeddings.path = combined
        room = self.engine.max_context - CTX_SLACK - len(ids)
        fit = bool(self.fit_max_tokens) if fit is None else fit
        if max_new is None or max_new <= 0 or (fit and room < 1):
            if room < 1:
                raise PromptTooLong(len(ids), self.engine.max_context - CTX_SLACK - 1,
                                    f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                    f"({self.engine.max_context}); requests are never truncated")
            max_new = room
        elif max_new > room:
            if not fit:
                raise ValueError(f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                 f"({self.engine.max_context}); requests are never truncated")
            floor = fit_floor(self.engine.max_context)
            if room < floor:
                # Strata 33cfc83aa's idea: "max tokens 4096 shortened to 221" left the answer room no place for an
                # answer or a tool call, and the agent repeated the cut sentence turn after turn.  Below the floor
                # the request is refused as a context overflow instead - Claude Code compacts the conversation on it
                print(f"[abyss] max tokens {max_new:,}: the context leaves {room:,} after the prompt "
                      f"({len(ids):,} of {self.engine.max_context:,}), fewer than {floor:,}: refused as "
                      "\"prompt is too long\" (the client compacts)", flush=True)
                raise PromptTooLong(len(ids), self.engine.max_context - CTX_SLACK - floor,
                                    f"the context ({self.engine.max_context:,}) leaves {room:,} tokens to answer "
                                    f"after the prompt, fewer than the {floor:,} the answer needs "
                                    f"(max tokens {max_new:,}); compact or shorten the conversation")
            print(f"[abyss] max tokens {max_new:,} is more than the context leaves after the prompt "
                  f"({len(ids):,} of {self.engine.max_context:,}): answering with up to {max(1, room):,}", flush=True)
            max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
        # where the last message ends (GEN snap_at=, #59): the engine keeps the conversation's state there, not just
        # before the last token, so a next turn that sends this one back otherwise than it was written (cut by
        # max_tokens mid-reasoning: no answer, the reasoning dropped or unclosed) still continues from it
        # DeepSeek V4 / V4.1's templates join two user messages in a row with a blank line (the cut turn dropped as
        # empty): the message's last token can merge with it ('.' + '\\n\\n' is one token), so their place is one
        # token earlier
        at = len(ids) - len(tail) - (1 if self.template.dsv4 else 0)
        given["_snap_at"] = at if tail and at > 1 and ids[-len(tail):] == tail else None
        # Raon-1: the reasoning effort is the engine's steering alpha (GEN effort=), per request
        given["_effort"] = raon_effort(kwargs) if getattr(self.template, "raon", False) else None
        return ids, kwargs.get("enable_thinking", True) is not False, max_new

    def count_tokens(self, req: dict) -> dict:
        """POST /api/tokens: how many tokens this chat request's prompt takes - the same template, thinking level,
        tools and tokenizer as prepare(), with nothing run (no image encoder: a picture counts as its marker, so the
        count is approximate then).  The web app's context meter."""
        messages, tools, kw = openai_to_messages(req)
        kw = {k: v for k, v in kw.items() if not k.startswith("_")}
        if req.get("strata_mcp") is True and self.mcp is not None:
            own = {t.get("name") for t in tools or []}
            tools = (tools or []) + self.mcp.template_tools(exclude=own) or None
        if self.default_effort and "reasoning_effort" not in kw and "enable_thinking" not in kw:
            kw = {**kw, **effort_kwargs(self.default_effort)}
        images = len(images_of(messages))
        ids, _ = self._prompt_ids(messages, tools, kw, None, images > 0 and self.template.dsv4)
        return {"tokens": len(ids), "images": images, "approximate": images > 0, "max_context": self.engine.max_context}

    def count_anthropic(self, req: dict) -> dict:
        """POST /v1/messages/count_tokens (Anthropic's): the prompt's tokens as /v1/messages would render it."""
        messages, tools, kw = anthropic_to_messages(req)
        kw = {k: v for k, v in kw.items() if not k.startswith("_")}
        if self.default_effort and "reasoning_effort" not in kw and "enable_thinking" not in kw:
            kw = {**kw, **effort_kwargs(self.default_effort)}
        images = len(images_of(messages))
        ids, _ = self._prompt_ids(messages, tools, kw, None, images > 0 and self.template.dsv4)
        return {"input_tokens": len(ids)}

    def _note(self, n, evs):
        with self.status_lock:
            s = self.status
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            self.rate.append((time.time(), n))          # the live rate's window over the last RATE_WINDOW_S
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = (s["tail"] + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
            print(f"[abyss] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(1e-6, now - s["first_token"])
            print(f"[abyss] {s['phase']}: {s['generated']} of max {s.get('max_tokens')} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    @staticmethod
    def ink_rewrap_budget() -> int:
        """STRATA_INK_REWRAP_BUDGET (default 512; 0 = off, as before v1.3.209): the most tokens an Inkling 2 thinking
        message opened after the thinking budget is used up may think (run())."""
        try:
            return max(0, int(os.environ.get("STRATA_INK_REWRAP_BUDGET", "512") or 0))
        except ValueError:
            return 512

    def think_close_ids(self, ids) -> list[int]:
        """The bridge's tokens for this prompt (THINK_BRIDGE, see __init__); [] = a bare </think>."""
        b = self.think_bridge
        if self.think_end_id is None or b == "0" or b == "":
            return []
        if b is None:
            tail = self.tok.decode(ids[-768:])
            for m in ("<|im_start|>user", "<|user|>", "<\uff5cUser\uff5c>", "[INST]"):
                k = tail.rfind(m)
                if k >= 0:
                    tail = tail[k + len(m):]
                    break
            lang = question_language(tail)
            b = THINK_BRIDGE.replace("in the language of the user's question",
                                     f"in {lang}, the language of the user's question" if lang else
                                     "in the language of the user's question")
        if b not in self.think_close_cache:
            t = self.tok.encode(b, parse_special=False)
            self.think_close_cache[b] = t if 0 < len(t) <= 96 else []
        return self.think_close_cache[b]

    @staticmethod
    def answer_room(max_new: int) -> int:
        """The answer room (STRATA_ANSWER_ROOM, default on; 0 off): never let the reasoning use the whole output - a
        request whose max tokens is reached while still thinking ends with no answer at all.  A reasoning block still
        open when a quarter of max tokens is left (at least STRATA_GLM_THINK_RESERVE = 1024 tokens, but never more
        than half: with max tokens <= 1024 the floor used to leave the reasoning ONE token, issue #33) is closed the
        way the thinking budget closes it (the bridge, then the model's own </think>) and the answer follows.  ->
        the reasoning's token budget, 0 = none.  (Before, this clamp applied to the run config's thinking_budget only.)"""
        if os.environ.get("STRATA_ANSWER_ROOM", "1") == "0" or not max_new:
            return 0
        floor = int(os.environ.get("STRATA_GLM_THINK_RESERVE", "1024") or 1024)
        reserve = max(int(max_new) // 4, min(floor, int(max_new) // 2))
        return max(1, int(max_new) - reserve)

    def soft_end_ok(self, parser) -> bool:
        """An end-of-turn token where the turn cannot end - inside the reasoning or an open tool call - is kept as
        text and the answer goes on (STRATA_SOFT_END=<n> such tokens at most, default 16; 0 = an end token always ends
        it).  The engine's end guard closes a reasoning block at an end token first (STRATA_GLM_END_GUARD), so here it
        is mostly an end token in a tool call's arguments (a file that quotes a chat template)."""
        return parser.state == "reasoning" or parser.in_open_call()

    @staticmethod
    def _soft_end_max() -> int:
        try:
            return max(0, int(os.environ.get("STRATA_SOFT_END", "16") or 16))
        except ValueError:
            return 16

    # ---- MemT (MemT-1.0-Nano's native memory, the engine's MEMT lines): a request with "memory": {"id": "<name>",
    # "commit": true|false} (or Anthropic's metadata.memory) reads that memory while it answers; commit: afterwards the
    # turn (its last user message as the template renders it alone, and the answer's tokens) is written into the
    # memory and the memory saved to STRATA_MEMT_DIR/<name>.safetensors (MemT's memt-memory-v1 layout).  A client
    # that commits a turn need not send it again: the memory holds it.  No "memory": the backbone alone.
    # MemT's session rules (its README / MemTSession): once a memory holds something (its file exists), the prompt,
    # the turn written back and a document start without the BOS; an empty memory keeps it.  A document is one user
    # message without the generation prefix, written in chunk_tokens pieces (the engine).  A memory lives on disk
    # (MemT-1.0-Flash's is 1.34 GB): a switch is one file read into the engine, a commit one write - the server keeps
    # no copy in RAM.
    MEMT_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

    def memt_dir(self) -> Path:
        d = Path(os.environ.get("STRATA_MEMT_DIR") or (Path.home() / ".abyss" / "memt"))
        d.mkdir(parents=True, exist_ok=True)
        return d

    def memt_request(self, req: dict, messages, kw) -> dict | None:
        m = req.get("memory")
        if m is None and isinstance(req.get("metadata"), dict):
            m = req["metadata"].get("memory")
        if m is None:
            return None
        if isinstance(m, str):
            m = {"id": m}
        if not isinstance(m, dict) or not isinstance(m.get("id"), str) or not self.MEMT_ID.match(m["id"]):
            raise ValueError('memory must be {"id": "<letters, digits, . _ ->", "commit": true|false}')
        if getattr(self, "memt_ok", None) is None:
            with self.fifo.shared():
                try:
                    self.engine.command("MEMT INFO", "MEMT")
                    self.memt_ok = True
                except (ValueError, AttributeError):
                    self.memt_ok = False
        if not self.memt_ok:
            raise ValueError("memory: this model has no native memory (MemT models only)")
        out = {"id": m["id"], "commit": m.get("commit") is True,
               "present": (self.memt_dir() / (m["id"] + ".safetensors")).exists()}
        if out["commit"]:
            users = [x for x in messages if x.get("role") == "user"]
            if not users:
                raise ValueError("memory.commit: the request has no user message to write")
            tk = {k: v for k, v in kw.items() if k in ("enable_thinking", "reasoning_effort")}
            out["replay"], _ = self._prompt_ids([users[-1]], None, tk, None, None)
            if out["present"]:
                out["replay"] = self._memt_strip_bos(out["replay"])
        return out

    def _memt_strip_bos(self, ids: list[int]) -> list[int]:
        bos = (getattr(self.tok, "special_ids", None) or {}).get("tokenizer.ggml.bos_token_id")
        return list(ids[1:]) if ids and isinstance(bos, int) and ids[0] == bos else list(ids)

    def _memt_select(self, m: dict | None):
        want = m["id"] if m else None
        cur = getattr(self, "memt_cur", None)
        if want == cur:
            return
        if want is None:
            self.engine.command("MEMT OFF", "MEMT")
        else:
            f = self.memt_dir() / (want + ".safetensors")
            self.engine.command(f"MEMT LOAD {f}" if f.exists() else "MEMT ZERO", "MEMT")
        self.memt_cur = want

    def _memt_commit(self, m: dict, ids: list[int]) -> dict:
        t0 = time.time()
        reply = self.engine.command("MEMT COMMIT " + ",".join(str(i) for i in ids), "MEMT", timeout=900.0)
        f = self.memt_dir() / (m["id"] + ".safetensors")
        self.engine.command(f"MEMT SAVE {f}", "MEMT")
        print(f"[abyss] memory {m['id']}: wrote {len(ids)} tokens in {time.time() - t0:.1f} s ({reply})", flush=True)
        return {"id": m["id"], "committed_tokens": len(ids), "updated": True}

    def memt_document(self, mid: str, text: str) -> dict:
        """POST /v1/memory/<id>/documents {"text": ...}: the text written into the memory as a document (chunks)."""
        if not self.MEMT_ID.match(mid):
            raise ValueError("bad memory id")
        prompt = self.template.render([{"role": "user", "content": text}], add_generation_prompt=False)
        ids = self.tok.encode(prompt, parse_special=True)
        if (self.memt_dir() / (mid + ".safetensors")).exists():
            ids = self._memt_strip_bos(ids)
        with self.fifo.shared():
            self._memt_select({"id": mid})
            self.engine.command("MEMT DOC " + ",".join(str(i) for i in ids), "MEMT", timeout=1800.0)
            f = self.memt_dir() / (mid + ".safetensors")
            self.engine.command(f"MEMT SAVE {f}", "MEMT")
        return {"id": mid, "document_tokens": len(ids), "updated": True}

    def memt_list(self) -> dict:
        d = self.memt_dir()
        return {"object": "list", "data": [{"id": f.stem, "bytes": f.stat().st_size, "modified": int(f.stat().st_mtime)}
                                           for f in sorted(d.glob("*.safetensors"))]}

    def memt_delete(self, mid: str) -> dict:
        if not self.MEMT_ID.match(mid):
            raise ValueError("bad memory id")
        f = self.memt_dir() / (mid + ".safetensors")
        with self.fifo.shared():
            if getattr(self, "memt_cur", None) == mid:
                self.engine.command("MEMT OFF", "MEMT")
                self.memt_cur = None
            existed = f.exists()
            f.unlink(missing_ok=True)
        return {"id": mid, "deleted": existed}

    def run(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).

        A turn that reasoned and then ended (finish "stop", no client stop string) with no answer text and no tool
        call is not handed back empty - an agent sends an empty turn again and again (Maya #1206 / #1207's idea):
        when the reasoning ends with a call block (DeepSeek's DSML, or <tool_call>), that block's calls are the
        turn's calls (the model wrote its call in its thinking and stopped); otherwise one line, EMPTY_TURN_NOTE,
        is the answer.  The tokens are the same either way; only what the client is handed differs."""
        reasoning, said = [], False
        turn = self._run_turn(ids, thinking, tools, max_new, sampling, cancel)
        try:
            for kind, x in turn:
                if kind == "event":
                    if x.kind == "reasoning":
                        reasoning.append(x.text)
                    elif x.kind in ("tool_start", "tool_call") or (x.kind == "content" and x.text.strip()):
                        said = True
                elif kind == "done":
                    refused = x.pop("_refused", False)
                    if not said and not refused and x.get("finish") == "stop" and not x.get("stop_sequence") and \
                            "".join(reasoning).strip():
                        for ev in self._empty_turn("".join(reasoning), tools, sampling):
                            yield "event", ev
                yield kind, x
        finally:
            turn.close()                                # (a disconnect reaches the turn's own GeneratorExit at once)

    def _empty_turn(self, reasoning: str, tools, sampling) -> list[Event]:
        """What an empty turn after reasoning is handed back as (run): the calls of a call block the reasoning ends
        with, else the note."""
        calls = []
        if tools and (sampling or {}).get("_no_calls") is not True:
            ends = []
            for i in self.stop_ids:
                try:
                    ends.append(self.tok.decode([i]))
                except Exception:   # noqa: BLE001 - (a tokenizer that cannot spell it: nothing to strip)
                    pass
            calls = reasoning_tail_calls(reasoning, tools, tuple(ends) + tuple(self.stop_texts),
                                         xml_calls=getattr(self, "ink_ids", None) is not None)
        if calls:
            print(f"[abyss] the turn ended inside its reasoning, which ends with a tool call: "
                  f"{len(calls)} call(s) read out of it", flush=True)
            return calls
        print("[abyss] the turn ended after its reasoning with no answer and no tool call: a one-line note is the "
              "answer", flush=True)
        return [Event("content", EMPTY_TURN_NOTE)]

    def _run_turn(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """run() without its empty-turn handling."""
        # Inkling 2 thinks at any effort level, "none" included (thinking off writes a short
        # <|content_thinking|> message in English): the reasoning is read as reasoning either way, and a turn that
        # opens with <|content_text|> has none (the message markers below)
        if getattr(self, "ink_ids", None) is not None:
            thinking = True
        # Muse-Glimmer has no thinking off either: its first message's recipient says whether it reasons (MuseMessages)
        muse = getattr(self, "muse_ids", None)
        if muse is not None:
            thinking = True
        # Mistral (NemoChonk) has no thinking off (the lowest effort is "low") and no generation prompt: the model
        # opens its reasoning itself, with [THINK] as the turn's first token, or answers at once.  So the answer starts
        # as content whatever the request said, and only the model's own [THINK] makes reasoning of what follows - a
        # turn that does not reason is never read as reasoning (the answer is content), one that does is never text
        mis = getattr(self, "mistral_ids", None)
        # (what the request expects - thinking unless it turned it off or requires a call - is what the engine is told
        # first: its budget and guards for an open reasoning block; the first token says what it is, see mis_first)
        mis_expect = bool(thinking) and not (sampling or {}).get("_prefill")
        if mis is not None:
            thinking = True
        defaults = {**self.sampling_defaults, **self.shared}   # the config's, then the Chat settings shared with apps
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        parser = OutputParser(thinking=thinking and mis is None, tools=tools, stream_tools=True,
                              think_token=self.think_end_id is not None,
                              call_ends_think=getattr(self, "call_ends_think", False),
                              no_calls=(sampling or {}).get("_no_calls") is True,
                              xml_calls=getattr(self, "ink_ids", None) is not None,   # (Inkling's XML calls)
                              # (Gemma 4: its channel's name after <|channel>, when the model opens it)
                              reason_prefix="thought\n" if getattr(self.template, "gemma4", False) else "")
        prefill = (sampling or {}).get("_prefill") or ""   # the call's opening, already in the prompt (prepare)
        # Inkling's call messages: read on the ids (InklingCalls), ahead of the text parser
        ink_calls = None
        if getattr(self, "ink_ids", None) is not None and getattr(self, "ink_invoke_id", None) is not None:
            ink_calls = InklingCalls(self.tok, *self.ink_ids[:4], self.ink_invoke_id, parser,
                                     *getattr(self, "ink_more_ids", [None, None]))
        if mis is not None:                             # Mistral's calls: read on the ids too (MistralCalls)
            ink_calls = MistralCalls(self.tok, mis[0], mis[1], parser, call_id=mis[2], think=mis[3])
        if muse is not None:                            # Muse-Glimmer's messages: read on the ids (MuseMessages)
            harmony = getattr(self.template, "harmony", False)
            ink_calls = (HarmonyMessages if harmony else MuseMessages)(self.tok, *muse, parser)
        if muse is not None and prefill.startswith(" to=") and prefill.endswith(MUSE_MESSAGE):
            ink_calls.start_call(prefill[len(" to="):-len(MUSE_MESSAGE)])
            pre_events = []
        elif ink_calls is not None and prefill.endswith(INK_CALL):
            ink_calls.start_call(prefill[len("<|message_model|>"):-len(INK_CALL)])
            pre_events = []
        elif mis is not None and prefill.startswith(MISTRAL_CALLS):   # (a required call: its opening is in the prompt)
            if prefill.endswith(MISTRAL_ARGS):
                ink_calls.start_call(prefill[len(MISTRAL_CALLS):-len(MISTRAL_ARGS)])
            else:
                ink_calls.start_header()
            pre_events = []
        else:
            pre_events = parser.feed(prefill) if prefill else []
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        held = ""                                       # text that may be the start of a stop marker (stop_texts)
        # Inkling 2's note: with thinking off (Small opens with <|content_text|> at effort 0) the model may write a short
        # reasoning note as a text message, close it and write the answer as a second text message - joined, the note
        # leaked into the answer ("...Paris.Paris").  The turn's first text message is held (note_hold) until a newline,
        # INK_NOTE_MAX characters or the turn's end; a second text message with no call in between makes it reasoning.
        # Anything else (a call, a thinking message, the end) lets it out as the answer it was - unchanged.
        note_hold, note_tokens, text_msgs = None, 0, 0   # (the held text pieces, their tokens, text messages opened)

        def note_route(evs: list) -> list:
            """The events to send now: a held first message keeps its text back; anything but text lets it out."""
            nonlocal note_hold
            if note_hold is None:
                return evs
            out = []
            for ev in evs:
                if note_hold is not None and ev.kind == "content":
                    note_hold.append(ev.text)
                    s = "".join(note_hold)
                    if "\n" in s or len(s) >= INK_NOTE_MAX or not ink_note_possible(s):
                        out.append(Event("content", s))
                        note_hold = None
                    continue
                out += note_out()
                out.append(ev)
            return out

        def note_out() -> list:
            """Let the held first message out as the answer's text."""
            nonlocal note_hold
            s, note_hold = "".join(note_hold or []), None
            return [Event("content", s)] if s else []

        # after a budget close (THINK_LATE_HOLD): the answer's first characters, held while a second </think> may come
        late_hold, late_tokens = None, 0
        try:
            late_max = max(0, int(os.environ.get("STRATA_THINK_LATE_HOLD", "") or THINK_LATE_HOLD))
        except ValueError:
            late_max = THINK_LATE_HOLD

        def late_route(evs: list) -> list:
            """The events to send now: after a budget close the answer's text is held up to late_max characters;
            anything but text (a call) or the limit lets it out unchanged."""
            nonlocal late_hold
            if late_hold is None:
                return evs
            out = []
            for ev in evs:
                if late_hold is not None and ev.kind == "content":
                    late_hold.append(ev.text)
                    if sum(len(x) for x in late_hold) >= late_max:
                        out += late_out()
                    continue
                out += late_out()
                out.append(ev)
            return out

        def late_out() -> list:
            """Let the held text out as the answer's."""
            nonlocal late_hold
            s, late_hold = "".join(late_hold or []), None
            return [Event("content", s)] if s else []

        # the client's own stop strings (OpenAI "stop", Anthropic "stop_sequences"): the answer ends before one.  They
        # apply to the answer, not inside the reasoning; the model's own end-of-turn markers apply everywhere
        client_stops = client_stop_strings(sampling)
        matched = None                                  # the client stop string that ended the answer
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (STRATA_DEBUG: dump raw model text)
        emb = getattr(self.embeddings, "path", None)
        # Identity token: only a DONE line replaces engine.last, so a request that died, errored or was
        # disconnected must not have the PREVIOUS request's decode figures recorded as its own.
        engine_last0 = getattr(self.engine, "last", None)
        # who closed the reasoning (usage.completion_tokens_details.reasoning_closed_by): model, budget, answer_room,
        # end_guard, loop_guard, tool_call, wrap; "unclosed" when the answer ended inside it.  None: no reasoning.
        closed_by, reasoning_tokens = None, 0
        refused_any = False                             # tool_choice none cut a call off (run: not an empty turn)
        soft_ends, soft_max, runs = 0, self._soft_end_max(), 0
        first_last = None                               # the first engine run's DONE (the prompt's figures)
        memt, memt_done = None, None                    # MemT: this request's memory, and what its commit wrote
        with self.status_lock:
            self.status["queued"] += 1
        try:
            with self.fifo.shared():
                with self.status_lock:
                    self.status["queued"] -= 1
                if self.stopping:
                    raise ValueError("the server is stopping: send the request again once the model is back")
                if self.vision is not None and self.vision.owed:   # memory an encode borrowed, not back yet
                    self.vision.settle()
                if hasattr(self.engine, "alive") and not self.engine.alive():
                    # issue #27: it died in an earlier request - start it again instead of failing every request
                    code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
                    print(f"[abyss] the engine had stopped (exit code {code}); starting it again "
                          "(a minute or two) ...", flush=True)
                    self.engine.restart()
                    print("[abyss] the engine is running again", flush=True)
                with self.status_lock:
                    self.status.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                       started=time.time(), first_token=None, tool=None, tail="", max_tokens=max_new)
                    self.last_request_at = time.time()
                    self.rate.clear()               # the previous request's samples must not leak into this one
                memt = (sampling or {}).get("_memt")
                if memt is not None or getattr(self, "memt_cur", None) is not None:
                    self._memt_select(memt)
                if memt is not None and memt.get("present"):
                    ids = self._memt_strip_bos(ids)
                before = getattr(self.engine, "last", None)
                last_print = time.time()
                # the thinking budget goes to the engine with the request: a reasoning block still open after that many
                # tokens is closed there (its next token is </think>) and the answer follows in the same decode
                thinking_on = bool(thinking) and self.think_end_id is not None
                # the run config's thinking budget (32768 unless it says otherwise) and the answer room (answer_room():
                # what max tokens leaves the answer): the smaller one closes the reasoning, and says so in the usage
                room_budget = self.answer_room(max_new) if thinking_on else 0
                think_budget = self.think_budget if thinking_on else 0
                by_room = room_budget > 0 and (think_budget <= 0 or room_budget < think_budget)
                if by_room:
                    think_budget = room_budget
                in_think = think_budget > 0
                # Inkling 2 may open another thinking message after the budget closed the first one (Strata #7084: 2 of
                # 3 agent runs thought on to max tokens, an empty answer): every thinking message counts against the
                # one budget, and one opened past it gets STRATA_INK_REWRAP_BUDGET tokens (512); then the server
                # closes it (the bridge, <|end_message|>) and starts the answer (<|message_model|><|content_text|>).
                # Nothing changes for an answer whose thinking stays within the budget.
                rewrap_tokens = self.ink_rewrap_budget() if in_think and getattr(self, "ink_ids", None) else 0
                reopen_cap, rewrap = None, False       # (the reasoning_tokens that close the reopened message)
                if thinking and parser.state == "reasoning":
                    closed_by = "unclosed"
                # the prompt does not open the reasoning (no <think> in its last tokens): the model opens it itself with
                # its first token, which is then not text; a first token that is not <think> starts the answer itself
                tsid = getattr(self, "think_start_id", None)
                model_opens = (thinking and parser.state == "reasoning" and tsid is not None and not prefill
                               and tsid not in ids[-3:])
                # the turn's end tokens, for the engine to stop on (an engine that knows the key; else its own list)
                base = {**(sampling or {}), "_stop_ids": self.stop_order, "_arg_ids": self.arg_ids} \
                    if self.stop_ids else dict(sampling or {})
                base.update(self.bias_keys(sampling))   # the language profile / logit_bias (lang_ban.py)

                def engine_sampling(done: int, reasoning: bool) -> dict:
                    """The sampling keys for an engine run that starts `done` tokens into the answer, inside the
                    reasoning or not (a run after a kept end token goes on where the last one stopped)."""
                    if not (thinking_on and reasoning):
                        return base
                    # think_end marks the open reasoning block (the loop guard's thinking window, the end guard); the
                    # budget only when the run config or the answer room sets one
                    sp = {**base, "_think_budget": max(1, think_budget - done) if in_think else 0,
                          "_think_end": self.think_end_id, "_think_close": self.think_close_ids(ids)}
                    if getattr(self, "ink_ids", None) is not None:   # (a message that opens with text or a call)
                        sp["_think_skip"] = [i for i in (self.ink_ids[2], self.ink_invoke_id, *self.ink_more_ids)
                                             if i is not None]
                    if mis is not None:   # (Mistral: a call that starts inside the reasoning ends it)
                        sp["_think_skip"] = [mis[0]]
                    if os.environ.get("STRATA_GLM_END_GUARD", "1") != "0" and self.ws_ids:
                        sp["_ws_ids"] = self.ws_ids
                        sp["_end_ids"] = sorted(self.stop_ids)
                    return sp

                runs = 0
                quiet_at = time.monotonic()             # when this loop last yielded something (a keep-alive's clock)
                run_ids, run_max, run_sampling = ids, max_new, engine_sampling(
                    0, mis_expect if mis is not None else parser.state == "reasoning" if muse is not None else True)
                # Mistral: the turn's first token decides - [THINK] opens the reasoning, anything else is the answer.
                # When that is not what the engine was told (it guards an open reasoning block: the budget's close, the
                # end guard - or was told of none), the run is started again from that token with the right keys
                # (replan; the conversation cache holds the prompt).  The token read after it is dropped unread.
                mis_first, replan = mis is not None and not prefill, False
                for ev in pre_events:                   # a required call's opening (prepare put it in the prompt)
                    yield "event", ev
                while True:
                    runs += 1
                    gen = self.engine.generate(run_ids, run_max, run_sampling, cancel, embeddings=emb) if emb else \
                        self.engine.generate(run_ids, run_max, run_sampling, cancel)
                    soft_tail = False               # the last token was an end token kept as text
                    try:
                        for t in gen:
                            if replan:
                                break
                            if t is None:               # heartbeat while the engine is quiet
                                last_print = self._progress(last_print)
                                quiet_at = time.monotonic()
                                yield "ping", None
                                continue
                            if time.monotonic() - quiet_at >= KEEPALIVE_S:
                                # tokens, but nothing went out for that long (a held DSML / <invoke> call): the same
                                # heartbeat as a quiet engine's (QuietWatch)
                                quiet_at = time.monotonic()
                                yield "ping", None
                            n += 1
                            soft_tail = False
                            is_think_end = self.think_end_id is not None and t == self.think_end_id
                            if in_think and t == self.think_end_id:
                                in_think = False
                                if n > think_budget:
                                    print(f"[abyss] thinking reached its {'answer room' if by_room else 'budget'} "
                                          f"({think_budget} tokens{' of ' + str(max_new) if by_room else ''}): "
                                          "closed, answering", flush=True)
                            soft = False
                            if t in self.stop_ids:
                                if soft_ends < soft_max and self.soft_end_ok(parser):
                                    soft, soft_tail = True, True
                                    soft_ends += 1
                                    print(f"[abyss] an end-of-turn token inside the "
                                          f"{'reasoning' if parser.state == 'reasoning' else 'tool call'} "
                                          f"({soft_ends} of {soft_max}): kept as text, going on", flush=True)
                                else:
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                            raw_ids.append(t)
                            if mis is not None:         # (Mistral's markers)
                                mis_tc, mis_th = mis[0], mis[3]
                                if mis_first:
                                    mis_first = False
                                    opened = t == mis_th and mis_th is not None
                                    if thinking_on and opened != mis_expect and max_new > 1:
                                        replan = True
                                    if not opened:
                                        in_think = False
                                if t == mis_th and mis_th is not None and ink_calls.state == "idle":
                                    # the model opens its reasoning (the token is not text): what the answer held
                                    # goes out first; a [THINK] inside the reasoning is nothing
                                    if parser.state == "content":
                                        evs = (parser.feed(held) if held else []) + parser.finish()
                                        held = ""
                                        for ev in late_route(note_route(evs)):
                                            yield "event", ev
                                    if parser.state in ("content", "reasoning"):
                                        if parser.state == "content":
                                            closed_by = "unclosed"
                                        parser.state, parser.lead = "reasoning", False
                                        continue
                                if t == mis_tc and held:   # (a call: the text held for a stop string was the answer's)
                                    for ev in late_route(note_route(parser.feed(held))):
                                        yield "event", ev
                                    held = ""
                                mis_was = parser.state
                            if ink_calls is not None:   # (Inkling's call messages; Mistral's calls)
                                mu_was = parser.state
                                evs = ink_calls.push(t)
                                if muse is not None and mu_was == "reasoning" and parser.state == "content":
                                    # (the turn's first message is text or a call, not to=self: no reasoning.  The
                                    # engine was told of an open reasoning block - its budget and end guard would close
                                    # it inside the answer - so the run starts again from here without those keys)
                                    in_think, closed_by = False, None
                                    if thinking_on and max_new > 1 and n < max_new:
                                        replan = True
                                if mis is not None and mis_was != parser.state:
                                    if mis_was == "reasoning":   # a call started inside the reasoning: it ends there
                                        closed_by, in_think = "tool_call", False
                                    elif parser.state == "reasoning":   # (a [THINK] after a call)
                                        closed_by = "unclosed"
                                if evs is not None:
                                    refused = any(ev.kind == "calls_refused" for ev in evs)
                                    evs = [ev for ev in evs if ev.kind != "calls_refused"]
                                    if refused:
                                        refused_any = True
                                        print("[abyss] tool_choice none: the model started a tool call - the answer "
                                              "ends before it", flush=True)
                                    if note_hold is not None and (evs or ink_calls.state not in ("idle", "hdr")):
                                        evs = note_out() + evs   # (a call after the first text: it was the answer)
                                    self._note(n, evs)
                                    last_print = self._progress(last_print)
                                    if evs:
                                        quiet_at = time.monotonic()
                                    for ev in evs:
                                        yield "event", ev
                                    if refused:
                                        finish = "stop"
                                        break
                                    continue
                            if getattr(self, "ink_ids", None) is not None:   # (Inkling's message markers: not text)
                                ink_mm, ink_th, ink_tx, ink_em = self.ink_ids[:4]
                                ink_err = (getattr(self, "ink_more_ids", None) or [None, None])[1]
                                is_tx = t == ink_tx or (t == ink_err and t is not None)   # (a tool error: text too)
                                if is_tx:
                                    text_msgs += 1
                                    if text_msgs == 1:
                                        note_hold, note_tokens = [], 0   # (the first text message: maybe a note)
                                    elif note_hold is not None and parser.state == "content":
                                        # a second text message, nothing but text before it: the first was a note
                                        evs = parser.feed(held) if held else []
                                        held = ""
                                        evs += parser.finish()
                                        if parser.state == "content" and all(ev.kind == "content" for ev in evs):
                                            note = "".join(note_hold) + "".join(ev.text for ev in evs)
                                            note_hold = None
                                            reasoning_tokens += note_tokens
                                            closed_by = closed_by or "model"
                                            parser.lead = True
                                            print(f"[abyss] Inkling wrote a note ({note_tokens} tokens) before its "
                                                  "answer message: sent as reasoning", flush=True)
                                            if note.strip():
                                                yield "event", Event("reasoning", note)
                                        else:
                                            for ev in note_route(evs) + note_out():
                                                yield "event", ev
                                        continue
                                if is_tx and parser.state == "reasoning":
                                    parser.state, parser.lead, closed_by = "content", True, None
                                    in_think = False   # (no reasoning: the engine's think_skip, the same token)
                                    continue
                                if t == ink_th and parser.state == "content":
                                    # a thinking message after text or a call (the messages come in any order): its
                                    # text is reasoning to its <|end_message|>, as the first one's is
                                    evs = parser.feed(held) if held else []
                                    held = ""
                                    evs += parser.finish()
                                    for ev in note_route(evs) + note_out():   # (the first text was the answer)
                                        yield "event", ev
                                    parser.state, parser.lead = "reasoning", False
                                    if rewrap_tokens:
                                        reopen_cap = max(think_budget, reasoning_tokens + rewrap_tokens)
                                    continue
                                if is_tx or t in (ink_mm, ink_th) or (t == ink_em and parser.state != "reasoning"):
                                    continue
                            if model_opens:
                                model_opens = False
                                if t == tsid:           # the model's own <think>: the reasoning starts after it
                                    continue
                                parser.state, parser.lead, closed_by = "content", True, None   # no reasoning at all
                            in_reasoning = parser.state == "reasoning"
                            if note_hold is not None and not in_reasoning:
                                note_tokens += 1
                            text, stopped = detok.push(t), False
                            if muse is not None and isinstance(ink_calls, HarmonyMessages):
                                text = ink_calls.text(text)   # (the body's first space is the tokenizer's)
                            if t in self.tag_text:
                                text = text.replace(*self.tag_text[t])
                            if getattr(self, "ink_ids", None) is not None and t == self.ink_ids[3]:
                                text = ""                   # (Inkling: the reasoning's end marker is not text)
                            elif muse is not None and t == muse[2]:
                                text = ""                   # (Muse-Glimmer: the reasoning message's <|eom|>, too)
                            elif is_think_end and parser.state != "reasoning":
                                text = ""                   # a second </think> (the reasoning had closed): not text
                                if late_hold is not None:   # (after a budget close: what came since was thinking)
                                    s = "".join(late_hold) + held
                                    late_hold, held = None, ""
                                    reasoning_tokens += late_tokens
                                    print(f"[abyss] the model closed its thinking again {late_tokens} tokens after "
                                          "the budget's close: that text sent as reasoning", flush=True)
                                    if s.strip():
                                        yield "event", Event("reasoning", s)
                                    parser.lead = True
                            if late_hold is not None and not is_think_end:
                                late_tokens += 1
                            stops = self.stop_texts + (client_stops if parser.state != "reasoning" else [])
                            if (is_think_end and parser.state == "reasoning") or soft:   # the real end, or a kept end
                                text, held, stops = held + text, "", []                  # token: past the stop scan
                            if stops:
                                held += text
                                hits = [(i, s) for s, i in ((s, held.find(s)) for s in stops) if i >= 0]
                                if hits:
                                    cut, s = min(hits)
                                    text, held, stopped = held[:cut], "", True
                                    matched = s if s in client_stops and s not in self.stop_texts else None
                                else:               # keep back the longest tail that could still grow into a marker
                                    k = max((j for s in stops for j in range(1, len(s))
                                             if held.endswith(s[:j])), default=0)
                                    text, held = held[:len(held) - k], held[len(held) - k:]
                            evs = parser.feed(text, think_end=is_think_end)
                            if in_reasoning:
                                reasoning_tokens += 1
                                if parser.state != "reasoning":
                                    closed_by = self._closed_by(is_think_end, n, think_budget, by_room)
                                    reopen_cap = None
                                    if (closed_by in ("budget", "answer_room") and late_max > 0 and
                                            getattr(self, "ink_ids", None) is None):
                                        late_hold, late_tokens = [], 0
                                elif reopen_cap is not None and reasoning_tokens >= reopen_cap:
                                    rewrap = True       # (a reopened thinking message past the budget: closed below)
                            refused = any(ev.kind == "calls_refused" for ev in evs)
                            if refused:
                                refused_any = True
                                evs = [ev for ev in evs if ev.kind != "calls_refused"]
                                print("[abyss] tool_choice none: the model started a tool call - the answer ends "
                                      "before it", flush=True)
                            self._note(n, evs)
                            last_print = self._progress(last_print)
                            if evs:
                                quiet_at = time.monotonic()
                            for ev in late_route(note_route(evs)):
                                yield "event", ev
                            if stopped or refused:
                                finish = "stop"
                                break
                            if rewrap:
                                break
                        if held and not rewrap and not replan:     # the run ended on what only looked like a marker's start
                            for ev in late_route(note_route(parser.feed(held))):
                                yield "event", ev
                            held = ""
                        for ev in late_out():                      # (the run ended with no second </think>: answer)
                            yield "event", ev
                        if cancel.is_set():
                            finish = "cancel"
                    except EngineDied as e:
                        finish = "error"
                        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                        print(f"[abyss] {e}. {note} The next request starts the engine again."
                              f"{' Its log: ' + self.engine.log_path if getattr(self.engine, 'log_path', None) else ''}",
                              flush=True)
                        raise
                    except ValueError as e:                 # the engine's ERR line (it may have ended after it)
                        finish = "error"
                        print(f"[abyss] the engine reported an error: {e}", flush=True)
                        raise
                    finally:
                        gen.close()                         # STOP+drain to THIS request's DONE while still holding the
                        #                                     fifo, so a stop-token break can't leave the shared engine
                        #                                     queue mid-drain for the next request to read as its own DONE
                    if first_last is None:
                        fl = getattr(self.engine, "last", None)
                        first_last = dict(fl) if fl is not None and fl is not engine_last0 else {}
                    if replan:                          # (Mistral: the first token was not what the engine was told;
                        #                                     Muse-Glimmer: the first message was not the reasoning)
                        replan = False
                        if cancel.is_set():
                            finish = "cancel"
                            break
                        if finish != "length" or n >= max_new:
                            break
                        run_ids, run_max = list(ids) + raw_ids, max_new - n
                        run_sampling = engine_sampling(n, parser.state == "reasoning")
                        continue
                    if rewrap:
                        rewrap, reopen_cap = False, None
                        if cancel.is_set():
                            finish = "cancel"
                            break
                        # the reopened thinking message ends as the budget ends the first (the bridge, the end marker)
                        # and the answer message starts; the engine goes on from there without a budget
                        ink_mm, _, ink_tx, ink_em = self.ink_ids[:4]
                        bridge = self.think_close_ids(ids)
                        text = held + "".join(detok.push(x) for x in bridge)
                        detok.push(ink_em)              # (the end marker is not text)
                        held = ""
                        evs = parser.feed(text, think_end=True)
                        if parser.state == "reasoning":   # (a parser that kept it open: close it as the marker does)
                            parser.state, parser.lead = "content", True
                        parser.lead = True
                        forced = bridge + [ink_em, ink_mm, ink_tx]
                        text_msgs += 1                  # (the answer message the server opened: not held)
                        raw_ids += forced
                        n += len(forced)
                        reasoning_tokens += len(bridge)
                        closed_by = "answer_room" if by_room else "budget"
                        print(f"[abyss] Inkling opened another thinking message past the {closed_by.replace('_', ' ')}"
                              f" ({think_budget} tokens): closed after {rewrap_tokens} more at most, answering",
                              flush=True)
                        for ev in note_route(evs):
                            yield "event", ev
                        if n >= max_new:
                            break
                        run_ids, run_max = list(ids) + raw_ids, max_new - n
                        run_sampling = engine_sampling(n, False)
                        continue
                    # the engine ended its run on an end token the answer keeps (it stops on those itself): the run goes
                    # on from there - the prompt and the answer so far, which the conversation cache mostly holds
                    if not (soft_tail and finish == "length" and n < max_new and not cancel.is_set()):
                        break
                    run_ids, run_max = list(ids) + raw_ids, max_new - n
                    run_sampling = engine_sampling(n, parser.state == "reasoning")
        except GeneratorExit:                           # the client disconnected mid-stream
            finish = "disconnect"
            raise
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
            with self.status_lock:
                if self.status.get("busy"):
                    # only this request's DONE counts: same object means no DONE arrived (death, error, disconnect)
                    last = dict(getattr(self.engine, "last", {}) or {}) \
                        if getattr(self.engine, "last", None) is not engine_last0 else {}
                    if runs > 1 and first_last and first_last.get("prompt_ms") is not None and \
                            last.get("prompt_ms") is not None:
                        # several engine runs (kept end tokens): the prompt's figures are the first run's, the
                        # decode's all of them (a later run's prompt is the answer so far, read again)
                        last = dict(first_last, generated=n,
                                    decode_ms=(first_last.get("decode_ms") or 0.0) + last["prompt_ms"] +
                                    (last.get("decode_ms") or 0.0))
                    started = self.status.get("started", time.time())
                    loaded = str((getattr(self.engine, "info", {}) or {}).get("cvec", 0)) not in ("0", "", "None")
                    hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                    self.history.append({
                        "projection": (sampling or {}).get("experimental_speed_projection") is not False
                        if loaded else None,
                        "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                        "api": (sampling or {}).get("_api"),
                        "prefill_tok_s": round((len(ids) - (last.get("reused") or 0)) / (last["prompt_ms"] / 1000), 1)
                        if last.get("prompt_ms") and len(ids) > (last.get("reused") or 0) else None,
                        "prompt_tokens": len(ids), "reused": last.get("reused"), "output_tokens": n,
                        "engine_generated": last.get("generated"),
                        "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                        # (one token is the prefill's: its decode time is a few ms of bookkeeping and the rate would
                        # read thousands a second - no rate then; Strata #8545)
                        "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                        if n > 1 and (last.get("generated") or 0) > 1 and last.get("decode_ms") else None,
                        "hit_rate": hit_rate,
                        # the drafter's proposals this request (MTP / NextN / DSpark): None without a DONE that says
                        "drafts_accepted": last.get("drafts_accepted"), "drafts_offered": last.get("drafts_offered"),
                        # ... and its verify steps (a phase-2 engine): tokens a step = engine_generated / spec_rounds
                        "spec_rounds": last.get("spec_rounds")})
                    t = self.totals
                    t["requests"] += 1
                    t["prompt_tokens"] += len(ids)
                    t["reused"] += last.get("reused") or 0
                    t["output_tokens"] += n
                    t["prompt_ms"] += last.get("prompt_ms") or 0.0
                    t["decode_ms"] += last.get("decode_ms") or 0.0
                    t["drafts_accepted"] += last.get("drafts_accepted") or 0
                    t["drafts_offered"] += last.get("drafts_offered") or 0
                    fresh = getattr(self.engine, "last", None)
                    if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                        timings = request_timings(len(ids), n, last)
                        self.last_timings = dict(timings, at=int(time.time())) if timings else None
                    self.last_request_at = time.time()
                    now = time.time()
                    el = now - self.status.get("started", now)
                    ft = self.status.get("first_token")
                    rate = n / max(1e-6, now - ft) if ft else 0.0
                    hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                    print(f"[abyss] done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                          f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                    if os.environ.get("STRATA_DEBUG") and raw_ids:
                        print(f"[abyss] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                if memt is not None and memt.get("commit") and finish in ("stop", "length") and not cancel.is_set():
                    memt_done = self._memt_commit(memt, list(memt["replay"]) + raw_ids)
                self.status["busy"] = self.fifo.active > 1   # (--parallel: the others still run)
        for ev in note_route((ink_calls.finish() if ink_calls is not None else []) +
                             parser.finish(cut=finish == "length")) + note_out():
            yield "event", ev
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "stop_sequence": matched if finish == "stop" else None}
        if closed_by is not None:
            done["reasoning_closed_by"] = closed_by
            done["reasoning_tokens"] = reasoning_tokens
        if memt is not None:
            done["memory"] = memt_done or {"id": memt["id"], "updated": False}
        if refused_any:
            done["_refused"] = True
        yield "done", done

    def _closed_by(self, is_think_end: bool, n: int, think_budget: int, by_room: bool) -> str:
        """Who closed the reasoning that just ended (see run()): the engine's NOTE lines of this request say the end
        guard or the loop guard did it; a </think> after the budget's last token is the budget's (or the answer
        room's); a tool call that starts inside the reasoning ends it too (call_ends_think)."""
        notes = list(getattr(self.engine, "notes", None) or [])   # (this engine run's)
        if any("inside the reasoning" in x for x in notes):
            return "end_guard"
        if any("thinking was repeating" in x for x in notes):
            return "loop_guard"
        if not is_think_end:                            # (a tokenizer without a </think> token: its text ended it)
            return "tool_call" if self.think_end_id is not None else "model"
        if self.stopping:
            return "wrap"
        if think_budget and n > think_budget:
            return "answer_room" if by_room else "budget"
        return "model"


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set STRATA_DEBUG=1 to enable."""
    if not os.environ.get("STRATA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[abyss] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[abyss] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        # a required tool call applies to the first answer only: after the tools ran, the model answers freely
        kw = {k: v for k, v in kw.items() if k not in ("_force_tool", "_prefill")}
        sampling = {k: v for k, v in (sampling or {}).items() if k != "_prefill"}
        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req)
        sampling = {**sampling, "_snap_at": kw.get("_snap_at"), "_effort": kw.get("_effort")}
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
def json_from_text(text: str) -> str:
    """The JSON in an answer that was asked for JSON: the answer itself when it parses, else the inside of its first
    code fence, else the first object or array in it; the text as it was when none parses."""
    s = text.strip()
    candidates = [s]
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
    if fence:
        candidates.append(fence.group(1).strip())
    for c in candidates:
        try:
            json.loads(c)
            return c
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", s):
        try:
            _, end = dec.raw_decode(s, m.start())
            return s[m.start():end]
        except ValueError:
            continue
    return text


KEEPALIVE_S = 10.0       # the longest a stream stays silent while the answer is being written (the engine's own
#                          heartbeat cadence: StrataEngine.generate yields None after 10 s without a line)


class QuietWatch:
    """Keep-alives while the answer is written but nothing goes out (Strata #7132's idea): a DeepSeek DSML call or an
    <invoke> call is held until its block closes, a response_format json answer until the end, so a 4,000-token call
    at 50 tok/s is 80 s of silence and a proxy that cuts silent streams (125 s on Strata's report) ends a healthy
    request.  The engine's heartbeat only comes while the engine is quiet.  Service.run yields a ("ping", None) once tokens
    came for KEEPALIVE_S with no event (a held call); `marks` wraps what the stream sends and notes when it last sent
    something; `ticks` wraps the answer's events and puts a ("ping", None) before the next one once KEEPALIVE_S passed
    with nothing sent (events the stream holds: the json answer).  What is sent is unchanged; keep-alives are SSE comments."""

    def __init__(self):
        self.out = time.monotonic()

    def ticks(self, src):
        try:
            for item in src:
                if item[0] != "ping" and time.monotonic() - self.out >= KEEPALIVE_S:
                    yield "ping", None
                yield item
        finally:
            src.close()

    def marks(self, gen):
        try:
            for item in gen:
                self.out = time.monotonic()
                yield item
        finally:
            gen.close()


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads.  None items are keep-alives."""
    quiet = QuietWatch()
    src = run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel)
    return quiet.marks(_openai_chunks(svc, req, ids, quiet.ticks(src)))


def _openai_chunks(svc: Service, req: dict, ids, src):
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": svc.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    # response_format json_object / json_schema: the answer is held and its JSON sent alone at the end (Strata #762)
    rf = req.get("response_format")
    json_mode = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
    held = []
    for kind, x in src:
        if kind == "ping":
            yield None
        elif kind == "mcp":
            c = chunk({})
            c["strata_mcp"] = x
            yield c
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield chunk({"reasoning_content": ev.text})
            elif ev.kind == "content" and ev.text:
                if json_mode:
                    held.append(ev.text)
                    continue
                yield chunk({"content": ev.text})
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                continue
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            if held:
                yield chunk({"content": json_from_text("".join(held))})
            finish = "tool_calls" if calls and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("reasoning_closed_by"):
                # the reasoning's tokens, and who closed it: model, budget, answer_room, end_guard, loop_guard,
                # tool_call, wrap - or unclosed (the answer ended inside it)
                last["usage"]["completion_tokens_details"] = {"reasoning_tokens": x.get("reasoning_tokens") or 0,
                                                              "reasoning_closed_by": x["reasoning_closed_by"]}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            if x.get("memory"):
                last["memory"] = x["memory"]            # MemT: the memory read, and whether this turn was written
            yield last


def carry_embeddings(local, path, chunks):
    """`Service.embeddings` is thread-local (the request thread prepares the prompt and sets the image embeddings
    file).  A strata_resume answer runs its chunks on the job thread, which would see no file: the image's place
    in the prompt then went to the engine as plain pad tokens and the model answered about a black / blank picture."""
    local.path = path                                  # runs on the thread that first pulls from the generator
    yield from chunks


class StreamJob:
    """A web-app answer that outlives its connection (the request's `strata_resume`): a thread runs its chunks into
    `items` and any reader streams them from an index (GET /v1/strata/stream?id=&from=), so a phone whose screen
    sleeps mid-answer reconnects and carries on instead of losing it.  Only POST /v1/strata/cancel (the app's Stop)
    cancels it - a dropped connection does not."""

    ORPHAN_S = 300   # a running answer nobody has read for this long (the page was closed) is cancelled

    def __init__(self, jid: str, chunks, cancel: threading.Event):
        self.id, self.cancel = jid, cancel
        self.items: list = []
        self.done, self.ended = False, None
        self.readers, self.unread_since = 0, time.time()
        self.cv = threading.Condition()
        threading.Thread(target=self._run, args=(chunks,), daemon=True, name="strata-job").start()
        threading.Thread(target=self._watch, daemon=True, name="strata-job-watch").start()

    def reader(self, on: bool):
        with self.cv:
            self.readers += 1 if on else -1
            if self.readers == 0:
                self.unread_since = time.time()

    def _watch(self):
        while not self.done:
            time.sleep(5)
            with self.cv:
                orphan = not self.done and self.readers == 0 and time.time() - self.unread_since > self.ORPHAN_S
            if orphan:
                print(f"[abyss] nobody read answer {self.id} for {self.ORPHAN_S} s: stopped", flush=True)
                self.cancel.set()
                return

    def _add(self, c):
        with self.cv:
            self.items.append(c)
            self.cv.notify_all()

    def _run(self, chunks):
        try:
            for c in chunks:
                if c is not None:                      # heartbeats: each reader writes its own
                    self._add(c)
        except EngineDied as e:
            self._add({"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}})
        except Exception as e:  # noqa: BLE001 - the engine's ERR after the stream started, or anything else
            self._add({"error": {"type": "server_error", "message": str(e)}})
        finally:
            with self.cv:
                self.done, self.ended = True, time.time()
                self.cv.notify_all()

    def wait(self, n: int, timeout: float):
        """The items from index n (waiting up to `timeout` for one) and whether the answer is complete."""
        with self.cv:
            if len(self.items) <= n and not self.done:
                self.cv.wait(timeout)
            return self.items[n:], self.done


JOBS: dict[str, StreamJob] = {}
JOBS_LOCK = threading.Lock()


def jobs_put(job: StreamJob) -> None:
    """Keeps the live answers and the finished ones of the last 15 minutes (at most 8)."""
    with JOBS_LOCK:
        now = time.time()
        for j in JOBS.values():                    # a new answer: one still running with nobody reading it goes
            if not j.done and j.readers == 0:
                j.cancel.set()
        for k in [k for k, j in JOBS.items() if j.done and now - (j.ended or now) > 900]:
            del JOBS[k]
        while len(JOBS) >= 8:
            old = min(JOBS.values(), key=lambda j: (not j.done, j.ended or now))
            del JOBS[old.id]
        JOBS[job.id] = job


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    with engine_stopped(content, reasoning):
        last = _openai_collect(chunks, content, reasoning, by_index, mcp)
    calls = [by_index[i] for i in sorted(by_index)]
    # (an answer with neither text nor calls says "": some clients fail on a null content; with calls it stays null)
    msg = {"role": "assistant", "content": "".join(content) or (None if calls else "")}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if last.get("timings"):
        out["timings"] = last["timings"]
    if last.get("memory"):
        out["memory"] = last["memory"]
    return out


@contextlib.contextmanager
def engine_stopped(text: list, reasoning: list):
    """A non-streamed answer the engine stopped -> EngineStopped with what was written so far (`text` / `reasoning`:
    the collector's pieces).  An engine that died before writing anything stays EngineDied (503: not running)."""
    try:
        yield
    except EngineError as e:
        raise EngineStopped(str(e), "".join(text), "".join(reasoning)) from e
    except EngineDied as e:
        if not "".join(text) and not "".join(reasoning):
            raise
        raise EngineStopped(f"{e}; the next request restarts it", "".join(text), "".join(reasoning)) from e


def _openai_collect(chunks, content, reasoning, by_index, mcp) -> dict:
    last = None
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    return last


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel):
    """The Anthropic stream's (name, event) items; None items are keep-alives (QuietWatch: also while a call is held)."""
    quiet = QuietWatch()
    return quiet.marks(_anthropic_events(svc, ids, quiet.ticks(svc.run(ids, thinking, tools, max_new, req, cancel))))


def _anthropic_events(svc: Service, ids, src):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False
    thought = []                                    # the open thinking block's text, for its signature

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    def sign():
        """A thinking block ends with its signature: the reasoning as written (frontend.thinking_signature), which a
        client that sends the block back gets the same prompt from."""
        sig = thinking_signature("".join(thought))
        thought.clear()
        return ("content_block_delta", {"type": "content_block_delta", "index": index,
                                        "delta": {"type": "signature_delta", "signature": sig}})

    streamed = set()
    for kind, x in src:
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind == "thinking":
                    yield sign()
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                thought.append(ev.text)
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind == "thinking":
                yield sign()
            if open_kind is not None:
                yield close()
            stop = "tool_use" if used_tool and x["finish"] == "stop" else \
                "stop_sequence" if x.get("stop_sequence") else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
            # which is cache_read_input_tokens (message_start could only say the whole prompt)
            reused = min(x.get("reused") or 0, len(ids))
            usage = {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                     "output_tokens": x["completion_tokens"]}
            if x.get("reasoning_closed_by"):          # (OpenAI's completion_tokens_details, in the Responses API's name)
                usage["output_tokens_details"] = {"reasoning_tokens": x.get("reasoning_tokens") or 0,
                                                  "reasoning_closed_by": x["reasoning_closed_by"]}
            yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": stop,
                                                                       "stop_sequence": x.get("stop_sequence")},
                                    "usage": usage}
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    blocks = []
    text, thinking = [], []                        # (only for an answer the engine stops: its partial text)
    try:
        return _anthropic_collect(events, blocks)
    except (EngineError, EngineDied):
        for b in blocks:
            if b.get("type") == "text":
                text.append(b.get("text") or "")
            elif b.get("type") == "thinking":
                thinking.append(b.get("thinking") or "")
        with engine_stopped(text, thinking):
            raise


def _anthropic_collect(events, blocks) -> dict:
    msg = None
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            elif d["type"] == "signature_delta":
                b["signature"] = d["signature"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            b["input"] = json.loads(b.pop("_json") or "{}")
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
    msg["content"] = blocks
    return msg


# ------------------------------------------------------------------------------------------------ HTTP
def _backlog() -> int:
    try:
        return max(5, int(os.environ.get("STRATA_HTTP_BACKLOG") or 256))
    except ValueError:
        return 256


def stall_limit() -> float | None:
    """The longest one socket operation of a request may wait, in seconds (STRATA_HTTP_STALL_S, default 120; 0 = no
    limit): a read of the request, or one write of the answer.  Per operation, not per request - while the engine works
    the socket is not touched, and a stream writes a keep-alive at least every few seconds, so long prompts and long
    answers are not cut.  A client that stops reading (a PC gone to sleep, a dropped VPN or NAT) filled the send
    buffer and the write never returned, holding the engine's one turn: every request after it waited for good
    (Strata 99b1b27b1's idea).  Now the write fails after this long and the answer is cancelled, as on a disconnect."""
    try:
        v = float(os.environ.get("STRATA_HTTP_STALL_S") or 120)
    except ValueError:
        v = 120.0
    return v if v > 0 else None


def body_limit() -> int:
    """The most a request body may hold, in bytes (it is read into memory): 256 MiB, a million-token conversation with
    room to spare; STRATA_MAX_BODY_MIB changes it.  A larger one is answered 413 before it is read (Strata #893)."""
    try:
        mib = int(os.environ.get("STRATA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return (mib if mib > 0 else 256) << 20


class BadBody(Exception):
    """A request body that cannot be read (a bad Content-Length, a malformed or oversized chunked body)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def slot_hint(headers, req: dict, api_key) -> tuple[str, str]:
    """The conversation slots' namespace and session hint for a request (GEN keys slot_ns= / slot_sess=, hex): the
    engine sets a conversation aside when another one runs and takes it back when it continues
    (include/strata/program/conv_slots.hpp).  Namespace: a hash of the API key the request came with, when the server
    has keys - one key's conversations are never taken back by another key's requests ("" without keys: one
    namespace).  Session hint: Claude Code's X-Claude-Code-Session-Id, else the session_id in Anthropic's
    metadata.user_id, else OpenAI's "user" - a hint only (the engine matches the tokens)."""
    ns = ""
    if key_list(api_key):
        auth = headers.get("Authorization", "") or ""
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else (headers.get("x-api-key", "") or "")
        if given:
            ns = hashlib.sha256(b"abyss-slot-ns\0" + given.encode()).hexdigest()[:16]
    sess = headers.get("X-Claude-Code-Session-Id", "") or ""
    if not sess:
        md = req.get("metadata")
        uid = md.get("user_id") if isinstance(md, dict) else None
        if isinstance(uid, str) and "session_id" in uid:
            try:
                j = json.loads(uid)
                sess = str(j.get("session_id") or "") if isinstance(j, dict) else ""
            except ValueError:
                sess = uid
        elif isinstance(req.get("user"), str):
            sess = req["user"]
    sess_h = hashlib.sha256(b"abyss-slot-sess\0" + str(sess).encode()).hexdigest()[:16] if sess else ""
    return ns, sess_h


def key_list(value) -> list[str]:
    """The API keys the server accepts (Strata #1344): llama.cpp's form, several separated by commas ("k1,k2"), or a
    list in the config ("api_key": ["k1", "k2"], for a key that contains a comma)."""
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def is_loopback(addr: str) -> bool:
    """A client on this PC itself (127.0.0.0/8, ::1, an IPv4-mapped 127.x).  A reverse proxy here - `tailscale serve`,
    nginx - makes every client look like this: give such a server an API key."""
    import ipaddress
    try:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
    except ValueError:
        return False
    return ip.is_loopback or (ip.version == 6 and ip.ipv4_mapped is not None and ip.ipv4_mapped.is_loopback)


_OWN_NAMES: set[str] | None = None


def own_names() -> set[str]:
    """This PC's own names, lowercase: localhost, its hostname and FQDN, and the hostname under the usual home-network
    suffixes (.local for mDNS, .lan, .home, .home.arpa, .localdomain)."""
    global _OWN_NAMES
    if _OWN_NAMES is None:
        import socket
        names = {"localhost"}
        for n in (socket.gethostname(), socket.getfqdn()):
            n = (n or "").strip().rstrip(".").lower()
            if n:
                names.add(n)
                short = n.split(".", 1)[0]
                names.update({short} | {short + x for x in (".local", ".lan", ".home", ".home.arpa", ".localdomain")})
        _OWN_NAMES = names
    return _OWN_NAMES


def host_allowed(host: str | None) -> bool:
    """DNS rebinding (Strata #7130's idea): a page on a site the attacker names (evil.example, then pointed at
    127.0.0.1 or this PC's LAN address) is the same origin as this server to the browser, so the own-page check
    (Origin == Host) passes and its script could change settings, run MCP tools or use the model.  Its requests carry
    the attacker's name in Host.  Allowed: no Host (not a browser), an IP address (a browser sends one only for a page
    opened by that address: 127.0.0.1, the box's LAN IP when it serves on 0.0.0.0), localhost and *.localhost, this
    PC's own names (own_names) and the names in STRATA_ALLOWED_HOSTS (comma-separated, for a DNS name or a reverse
    proxy's public name; "*" turns the check off)."""
    import ipaddress
    if not host:
        return True
    h = host.strip().lower()
    if h.startswith("["):                                   # [v6]:port
        name = h[1:h.find("]")] if "]" in h else h[1:]
    else:
        name = h.rsplit(":", 1)[0] if h.count(":") == 1 else h
    name = name.rstrip(".")
    try:
        ipaddress.ip_address(name.split("%", 1)[0])
        return True
    except ValueError:
        pass
    if name == "localhost" or name.endswith(".localhost") or name in own_names():
        return True
    extra = [x.strip().lower().rstrip(".") for x in os.environ.get("STRATA_ALLOWED_HOSTS", "").split(",") if x.strip()]
    return "*" in extra or name in extra or any(x.startswith(".") and name.endswith(x) for x in extra)


def host_refusal(host: str) -> dict:
    return {"error": {"type": "permission_error",
                      "message": f"Host {host!r} is not a name of this PC (DNS rebinding guard): open Abyss by "
                                 "localhost, an IP address or this PC's name, or add the name to STRATA_ALLOWED_HOSTS"}}


class EngineGate:
    """The engine's FIFO.  `with gate:` / acquire() / release() hold it alone (a lock, as before: reloads, image
    encodes, shutdown wait for every request to end).  `with gate.shared():` is a request's turn: up to slots() requests
    hold it together (the engine's par=N, --parallel), in arrival order; with one slot it is the lock.  A waiting
    exclusive holder lets no new request in, so a reload is not starved by a stream of requests."""

    def __init__(self, slots=lambda: 1):
        self.slots = slots
        self.cv = threading.Condition()
        self.active = 0                  # requests holding it
        self.excl = False
        self.excl_waiting = 0
        self._tickets = itertools.count()
        self._serving = 0                # the next request ticket let in (arrival order)

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        end = None if timeout is None or timeout < 0 else time.monotonic() + timeout
        with self.cv:
            self.excl_waiting += 1
            try:
                while self.excl or self.active > 0:
                    if not blocking:
                        return False
                    left = None if end is None else end - time.monotonic()
                    if left is not None and left <= 0:
                        return False
                    self.cv.wait(left)
                self.excl = True
                return True
            finally:
                self.excl_waiting -= 1
                self.cv.notify_all()

    def release(self):
        with self.cv:
            self.excl = False
            self.cv.notify_all()

    def locked(self) -> bool:
        with self.cv:
            return self.excl or self.active > 0

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False

    @contextlib.contextmanager
    def shared(self):
        with self.cv:
            me = next(self._tickets)
            while (self.excl or self.excl_waiting > 0 or self._serving != me or
                   self.active >= max(1, int(self.slots() or 1))):
                self.cv.wait()
            self._serving += 1
            self.active += 1
            self.cv.notify_all()
        try:
            yield self
        finally:
            with self.cv:
                self.active -= 1
                self.cv.notify_all()


def cut_in_flight(svc: Service, engine, wait_s: float = 15.0, force: bool = False) -> str:
    """POST /api/shutdown: the request in flight ends now instead of being wrapped up - STOP (its answer is cut at the
    next step), then up to `wait_s` for it to let go of the FIFO.  An engine that does not get there (a runaway: stuck
    in a kernel, deaf to STOP) or `force` is killed: the request then ends with an error and lets go itself.
    -> "idle" | "stopped" | "killed" | "stuck" (killed, and the request still did not end: the server ends anyway)."""
    with svc.status_lock:
        busy = bool(svc.status.get("busy"))
    if busy and not force and hasattr(engine, "stop"):
        engine.stop()
        if svc.fifo.acquire(timeout=wait_s):
            svc.fifo.release()
            return "stopped"
        print(f"[abyss] stopping: the engine did not stop the request in {wait_s:.0f} s - ending it", flush=True)
    if not (busy or force) or not hasattr(engine, "_end"):
        return "idle" if not busy else "stuck"
    engine._end("stopping: the engine is ended (POST /api/shutdown)")
    if svc.fifo.acquire(timeout=20):
        svc.fifo.release()
        return "killed"
    return "stuck"


LOG_SECRET = re.compile(r"(?i)(api[_-]?key|bearer|x-api-key|authorization)([\s=:\"']+)([^\s\"',]+)")


def log_tail(path, since: int | None, max_bytes: int = 65536, api_key: str = "") -> dict:
    """GET /api/log: the engine log from byte `since` (None or past the end: the last `max_bytes`), whole lines, at most
    `max_bytes` (<= 1 MiB).  `next` is where the next call continues; `size` the file's size now.  The API key's
    values (and any `api_key=...` / Bearer tokens in a line) are masked."""
    max_bytes = max(64, min(int(max_bytes), 1 << 20))
    out = {"path": os.path.basename(path) if path else None, "size": 0, "since": 0, "next": 0, "text": "",
           "more": False}
    if not path:
        out["error"] = "this server has no engine log (no \"log\" in its config)"
        return out
    try:
        size = os.path.getsize(path)
        start = size - max_bytes if since is None or since < 0 or since > size else since
        start = max(0, start)
        with open(path, "rb") as f:
            f.seek(start)
            chunk = f.read(max_bytes + 1)
    except OSError as e:
        out["error"] = str(e)
        return out
    more = len(chunk) > max_bytes
    chunk = chunk[:max_bytes]
    if start > 0 and since is None:                     # (a tail: start at a whole line)
        nl = chunk.find(b"\n")
        if 0 <= nl < len(chunk) - 1:
            start += nl + 1
            chunk = chunk[nl + 1:]
    cut = chunk.rfind(b"\n") + 1                       # (whole lines only; the rest comes next time)
    if cut == 0 and not more and start + len(chunk) >= size:
        cut = len(chunk)                                # (the file's last line without its newline yet)
    text = chunk[:cut].decode("utf-8", "replace")
    text = LOG_SECRET.sub(lambda m: m.group(1) + m.group(2) + "***", text)
    for k in [x for x in (api_key or "").split(",") if len(x.strip()) >= 6]:
        text = text.replace(k.strip(), "***")
    out.update(size=size, since=start, next=start + cut, text=text, more=more or start + cut < size)
    return out


def gate(httpd) -> type:
    """The request handler of a server bound before the engine is ready: a handler class that serves `loading` answers
    until `httpd.handler` is set to the real one (serve(svc, httpd=...)).  One listening socket for the whole life,
    so a client never sees the port closed between the two (Windows has no SO_REUSEADDR here)."""
    def handler(request, client_address, server):
        cls = getattr(server, "handler", None) or loading_handler(server)
        return cls(request, client_address, server)
    return handler


def loading_handler(httpd) -> type:
    facts = getattr(httpd, "facts", None) or {}

    class Loading(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        timeout = stall_limit()                             # (as the real handler: a silent client is let go)

        def log_message(self, *a):
            pass

        def _json(self, code, obj, retry=None):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if retry:
                self.send_header("Retry-After", str(retry))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not host_allowed(self.headers.get("Host")):
                self._json(403, host_refusal(self.headers.get("Host")))
                return
            path = self.path.split("?")[0].rstrip("/")
            if path == "/health":
                # 503 while loading (a client that reads 200 as "ready", e.g. a llama-swap health check, waits);
                # the body still says "loading" and how far, for Abyss Terminal
                self._json(503, {"status": "loading", "max_context": None, "model": facts.get("model"),
                                 "images": False, "api_key": bool(facts.get("api_key")), "defaults": {},
                                 "version": MAYA_VERSION, "mcp_tools": False, "service": "abyss",
                                 "config": facts.get("config"), "load": load_progress()}, retry=5)
                return
            self._json(503, {"error": {"type": "overloaded_error", "message": "the model is still loading; "
                                       "GET /health says how far"}}, retry=15)

        def do_POST(self):
            if not host_allowed(self.headers.get("Host")):
                self._json(403, host_refusal(self.headers.get("Host")))
                return
            self._json(503, {"error": {"type": "overloaded_error", "message": "the model is still loading; "
                                       "GET /health says how far"}}, retry=15)

        do_DELETE = do_PUT = do_OPTIONS = do_POST

    return Loading


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        answer_started = False                              # a malformed request's 400 only replaces an answer not begun
        # TCP_NODELAY on every connection: a stream's small SSE pieces (one token each) leave as they are written - with
        # Nagle's algorithm on, a piece waited for the client's ACK of the one before, up to 40 ms (the delayed ACK)
        # on a slow link (Maya #626's idea); the whole answers are one write, nothing changes for them
        disable_nagle_algorithm = True
        # a stall limit on every socket operation (StreamRequestHandler.setup sets it on the connection): a client that
        # stops reading a stream no longer holds the engine's turn - the write times out and the answer is cancelled
        timeout = stall_limit()

        def log_message(self, fmt, *args):
            pass

        def _stalled(self, e: OSError) -> None:
            if isinstance(e, TimeoutError):
                print(f"[abyss] the client stopped reading for {self.timeout:g} s: its answer is cancelled "
                      "(STRATA_HTTP_STALL_S)", flush=True)

        def send_response(self, code, message=None):
            self.answer_started = True
            super().send_response(code, message)

        def _body(self) -> bytes:
            """The request body: Content-Length checked first (a bad one is a 400, one over body_limit() a 413 before
            anything is read), or a Transfer-Encoding: chunked one from a relay that does not buffer it.  A body that
            stops arriving for stall_limit() seconds is a 408."""
            try:
                return self._read_body()
            except TimeoutError:
                self.close_connection = True
                raise BadBody(408, f"the request body stopped arriving for {self.timeout:g} s") from None

        def _read_body(self) -> bytes:
            limit = body_limit()
            te = self.headers.get("Transfer-Encoding", "") or ""
            if te.split(",")[-1].strip().lower() == "chunked":
                parts, total = [], 0
                while True:
                    line = self.rfile.readline(1025)
                    try:
                        size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise BadBody(400, "malformed chunked request body") from None
                    if size < 0 or not line.endswith(b"\n"):
                        raise BadBody(400, "malformed chunked request body")
                    if size == 0:
                        for _ in range(64):                  # the trailers, up to the blank line
                            if self.rfile.readline(8193).strip() == b"":
                                break
                        return b"".join(parts)
                    total += size
                    if total > limit:
                        self.close_connection = True
                        raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                           "(STRATA_MAX_BODY_MIB raises the limit)")
                    piece = self.rfile.read(size)
                    if len(piece) != size or self.rfile.read(2) != b"\r\n":
                        raise BadBody(400, "malformed chunked request body")
                    parts.append(piece)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True                 # not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _key_given(self) -> bool:
            """The configured API key is in this request (Bearer or x-api-key), or none is configured."""
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            return bool(given) and any(hmac.compare_digest(given.encode(), k.encode()) for k in key_list(svc.api_key))

        def _host_ok(self) -> bool:
            if host_allowed(self.headers.get("Host")):
                return True
            self._json(403, host_refusal(self.headers.get("Host")))
            return False

        def _authorized(self) -> bool:
            if self._key_given():
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def do_GET(self):
            if not self._host_ok():
                return
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics":
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35);
                    # `view=1` adds the Terminal's View (serve/terminal_view.py)
                    m = svc.metrics(all_requests="requests=all" in self.path)
                    if "view=1" in self.path:      # the Monitor: the Abyss Terminal's View of the same readings
                        m["view"] = svc.terminal_view(m)
                    self._json(200, m)
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "":
                body = (ROOT / "serve" / "web" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/health":
                self._json(200, svc.health())
            elif path == "/api/log":
                # Abyss Terminal on another PC: the engine log's tail (`since` = a byte offset the last answer gave as
                # `next`, else the last `max` bytes; `max` at most 1 MiB), the API key's values masked
                if self._authorized():
                    q = parse_qs(urlsplit(self.path).query)
                    since = q.get("since", [None])[0]
                    mx = q.get("max", [None])[0]
                    self._json(200, log_tail(getattr(svc, "log_path", None),
                                             int(since) if since is not None and since.lstrip("-").isdigit() else None,
                                             int(mx) if mx is not None and mx.isdigit() else 65536, svc.api_key))
            elif path == "/api/context":
                # the dashboard's Context size: the range, the measured cost of the current size, a reload's state
                if self._authorized():
                    self._json(200, svc.context_limits())
            elif path == "/api/update":
                # About > Updates: the latest release (GitHub, cached six hours; ?force=1 asks now) and whether this
                # folder can update itself
                if self._authorized():
                    self._json(200, svc.updater.check(force="force=1" in self.path))
            elif path == "/api/report":
                # the dashboard's Copy report: what an issue needs (the run config's secrets left out)
                if self._authorized():
                    body = svc.report().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            elif path == "/status":
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                if not self._key_given():
                    # a health probe without the key still learns busy / queued; the rest - the tail of the text
                    # being generated, the prompt's size, the tool being called - stays behind the key
                    s = {k: s[k] for k in ("busy", "queued") if k in s}
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    model = {"id": svc.model, "object": "model", "status": {"value": "loaded"},
                             "meta": {"n_ctx": svc.engine.max_context},
                             "architecture": {"input_modalities": ["text", "image"] if svc.vision is not None else ["text"],
                                              "output_modalities": ["text"]}}
                    self._json(200, {"object": "list", "data": [model] if loaded else []})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                    n_par = max(1, int(getattr(svc.engine, "parallel", 1) or 1))
                    active = svc.fifo.active if n_par > 1 else int(busy)
                    slots = [{"id": i, "n_ctx": svc.engine.max_context, "is_processing": i < active} for i in range(n_par)]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif path == "/v1/memory":                       # MemT: the saved memories
                if self._authorized():
                    self._json(200, svc.memt_list())
            elif path == "/v1/strata/stream":
                if self._authorized():
                    self._job_get()
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if not self._host_ok() or not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            try:
                if path == "/settings":
                    self._settings()
                    return
                if path == "/v1/strata/cancel":
                    self._job_cancel()
                    return
                if path == "/api/context":
                    self._context()
                    return
                if path == "/api/update":
                    self._update()
                    return
                if path == "/api/shutdown":
                    self._shutdown()
                    return
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if path == "/api/tokens":                    # the context meter: a prompt's size, nothing run
                    self._json(200, svc.count_tokens(req))
                    return
                if path == "/v1/messages/count_tokens":      # Anthropic's token count (Claude Code's /context)
                    self._json(200, svc.count_anthropic(req))
                    return
                if path in ("/v1/chat/completions", "/v1/messages") and (svc.reloading() or svc.updater.busy()):
                    # a context change is reloading the model, or Maya is updating: say so, and when to try again
                    why = ("Abyss is updating and starts again in a few minutes" if svc.updater.busy() else
                           "the model is reloading with a new context size; try again in a minute")
                    body = json.dumps({"error": {"type": "overloaded_error", "message": why}}).encode()
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "30")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path.startswith("/v1/memory/") and path.endswith("/documents"):   # MemT: a document written
                    text = req.get("text") if isinstance(req, dict) else None
                    if not isinstance(text, str) or not text:
                        raise ValueError('documents takes {"text": "..."}')
                    self._json(200, svc.memt_document(path[len("/v1/memory/"):-len("/documents")], text))
                elif path.startswith("/v1/memory/") and path.endswith("/delete"):
                    self._json(200, svc.memt_delete(path[len("/v1/memory/"):-len("/delete")]))
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except BadBody as e:
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except EngineStopped as e:                       # the engine stopped the answer itself: not retried
                if not self.answer_started:
                    self._json(422, e.body(anthropic=path == "/v1/messages"))
            except PromptTooLong as e:                       # the context overflow shape (Claude Code compacts)
                self._json(400, e.body(anthropic=path in ("/v1/messages", "/v1/messages/count_tokens")))
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}})
            except (KeyError, TypeError, AttributeError, IndexError) as e:
                # a field of the wrong shape (Strata: a 400 with the traceback in the log, not a dropped connection)
                traceback.print_exc()
                if not self.answer_started:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                               "message": f"malformed request ({type(e).__name__}: {e})"}})
            except jinja2.exceptions.TemplateError as e:
                # the model's chat template refused the conversation (raise_exception): a 400 with its words - it was
                # a dropped connection, as every exception below was (ThreadingHTTPServer closes the socket)
                if not self.answer_started:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": f"chat template: {e}"}})
            except (ConnectionError, TimeoutError):         # the client went away or stopped reading: nobody to answer
                raise
            except Exception as e:                          # anything else: a 500 with the reason, never silence
                traceback.print_exc()
                if not self.answer_started:
                    self._json(500, {"error": {"type": "server_error", "message": f"{type(e).__name__}: {e}"}})

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model != svc.model:
                self._json(404, {"error": {"message": "model not found"}})
                return
            if hasattr(svc.engine, "alive") and not svc.engine.alive():
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "parallel", 1) or 1)), "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": False,
                     "is_sleeping": False}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Strata " + str(version)
            self._json(200, props)

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            origin = self.headers.get("Origin")
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host", ""):
                self._json(403, {"error": {"message": f"{what} only from Abyss's own page"}})
                return False
            return True

        def _context(self):
            # It reloads the model for every client, so only the app's own page may ask for it
            body = self._body()
            if not self._own_page("the context size can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                n = int(req.get("max_context")) if isinstance(req, dict) else 0
                reload = svc.set_context(n)
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"reload": reload})

        def _update(self):
            # It replaces the server's files and restarts it for every client: only the app's own page
            self._body()
            if not self._own_page("an update can be started"):
                return
            try:
                state = svc.updater.start(svc)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"update": state})

        def _shutdown(self):
            # Ends the server and the engine for every client (a runaway engine, Abyss Terminal's quit-and-stop): only
            # with an API key configured (do_POST checked it) or from this PC itself, and only as JSON from no foreign
            # page - without a key, a web page open in a browser here could otherwise post it to 127.0.0.1
            body = self._body()
            if not svc.allow_shutdown:
                self._json(403, {"error": {"type": "permission_error",
                                           "message": "stopping the server over HTTP is off (\"allow_shutdown\": false "
                                                      "in the run config)"}})
                return
            if not svc.api_key and not is_loopback(self.client_address[0]):
                self._json(403, {"error": {"type": "permission_error",
                                           "message": "without an API key the server can only be stopped from this PC "
                                                      "(set \"api_key\" in the run config to allow it from others)"}})
                return
            if not self._own_page("the server can be stopped"):
                return
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                req = {}
            force = bool(req.get("force")) if isinstance(req, dict) else False
            with svc.status_lock:
                busy = bool(svc.status.get("busy"))
            print(f"[abyss] stopping: asked over HTTP by {self.client_address[0]}"
                  f"{' (force: the engine is ended at once)' if force else ''}", flush=True)
            svc.quit_force = force
            svc.quit.set()                                  # main() takes it from here (this answer still goes out)
            self._json(202, {"shutdown": {"state": "stopping", "request_in_flight": busy, "force": force}})

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                shared = svc.set_shared(req.get("defaults") if isinstance(req, dict) else None)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[abyss] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[abyss] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            svc.check_lang(req)
            req["_api"] = "web" if req.get("strata_resume") is True else "openai"   # the Monitor's request table
            req["_slot_ns"], req["_slot_sess"] = slot_hint(self.headers, req, svc.api_key)
            messages, tools, kw = openai_to_messages(req)
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or []}
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new)
            if kw.get("_prefill"):                             # a required tool call starts the answer
                req = {**req, "_prefill": kw["_prefill"]}
            req = {**req, "_snap_at": kw.get("_snap_at"), "_effort": kw.get("_effort"),
                   "_memt": svc.memt_request(req, messages, kw)}
            if kw.get("_no_calls"):
                req = {**req, "_no_calls": True}
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            if req.get("strata_resume") is True:
                # the web app: the answer runs on if the connection drops; the page reconnects to it by id
                first = next(chunks)
                job = StreamJob(first["id"], itertools.chain(
                    [first], carry_embeddings(svc.embeddings, getattr(svc.embeddings, "path", None), chunks)), cancel)
                jobs_put(job)
                self._sse()
                self._stream_job(job, 0)
                return
            self._sse()
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError as e:                             # client went away (or stalled): stop the engine
                self._stalled(e)
                cancel.set()
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "engine_error" if isinstance(e, EngineError) else "server_error",
                                 "message": str(e)}}                       # headers are sent, so no 400 now
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _stream_job(self, job: StreamJob, n: int):
            """A StreamJob's chunks from index n as SSE until it completes; a reader that goes away leaves it running."""
            job.reader(True)
            try:
                while True:
                    items, done = job.wait(n, 10.0)
                    if not items and not done:
                        self.wfile.write(b": keep-alive\n\n")
                    for c in items:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    n += len(items)
                    self.wfile.flush()
                    if done and n >= len(job.items):
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
            except OSError:
                return
            finally:
                job.reader(False)

        def _job_get(self):
            q = parse_qs(urlsplit(self.path).query)
            job = JOBS.get(q.get("id", [""])[0])
            if job is None:
                self._json(404, {"error": {"message": "no such answer (finished more than 15 minutes ago?)"}})
                return
            try:
                start = max(0, int(q.get("from", ["0"])[0]))
            except ValueError:
                start = 0
            self._sse()
            self._stream_job(job, start)

        def _job_cancel(self):
            body = self._body()
            if not self._own_page("answers can be stopped"):
                return
            try:
                jid = (json.loads(body or b"{}") or {}).get("id", "")
            except ValueError:
                jid = ""
            job = JOBS.get(jid)
            if job is not None:
                job.cancel.set()
            self._json(200, {"cancelled": job is not None})

        def _anthropic(self, req):
            req = svc.with_shared(req, "anthropic")
            svc.check_lang(req)
            req["_api"] = "anthropic"
            req["_slot_ns"], req["_slot_sess"] = slot_hint(self.headers, req, svc.api_key)
            messages, tools, kw = anthropic_to_messages(req)
            max_new = int(req.get("max_tokens") or 0)                  # 0/-1: the rest of the context
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, fit=svc.fit_max_tokens is not False)
            if kw.get("_no_calls"):
                req = {**req, "_no_calls": True}
            if kw.get("_parser_tools"):                        # deferred tools too: a call may name one
                tools = kw["_parser_tools"]
            if kw.get("_prefill"):                             # a required tool call starts the answer
                req = {**req, "_prefill": kw["_prefill"]}
            req = {**req, "_snap_at": kw.get("_snap_at"), "_effort": kw.get("_effort"),
                   "_memt": svc.memt_request(req, messages, kw)}
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel)
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError as e:                             # client went away (or stalled): stop the engine
                self._stalled(e)
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "engine_error" if isinstance(e, EngineError) else "api_error",
                                                  "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: an agent or a load of clients opening 30-40 connections at once got
    # "connection reset by peer" on the first ones (Strata 0.1.41); the requests wait in the server's queue instead
    # (STRATA_HTTP_BACKLOG overrides it)
    request_queue_size = _backlog()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):   # a client that hangs up (or stops
            # reading: stall_limit) needs no stack trace
            super().handle_error(request, client_address)


SERVER_ENV = ("STRATA_ENGINE_STALL_S", "STRATA_HTTP_BACKLOG", "STRATA_MAX_BODY_MIB", "STRATA_SHUTDOWN_WAIT_S")
# ... read by this server at the moment they matter (the thinking budget's floor, the shutdown's waits): the config's
# values reach it the same way (MANUAL lists STRATA_GLM_THINK_RESERVE as a config setting; they went to the engine only)
SERVER_ENV_LATE = ("STRATA_GLM_THINK_RESERVE", "STRATA_ENGINE_WRAP_S", "STRATA_ENGINE_QUIT_S")
# every one of them is a number: a value that is not one is dropped here, with a line, instead of a float() / int() at
# shutdown or in a request (`STRATA_ENGINE_QUIT_S=50s` ended the server with a traceback)
SERVER_ENV_INT = ("STRATA_HTTP_BACKLOG", "STRATA_MAX_BODY_MIB", "STRATA_GLM_THINK_RESERVE")
# ... and the language profile's defaults (serve/lang_ban.py reads them per request): text, not numbers, so they are
# copied from the config's "env" but not checked as numbers (#50: STRATA_LANG in a config's "env" went to the engine only)
SERVER_ENV_TEXT = ("STRATA_LANG", "STRATA_LANG_THINK")


def clean_server_env() -> list[str]:
    """Drops the server's own STRATA_* settings whose value is not a number (an int where one is read as int), so the
    default applies; returns what was dropped, for the log."""
    bad = []
    for k in SERVER_ENV + SERVER_ENV_LATE:
        v = os.environ.get(k)
        if v is None or v.strip() == "":
            continue
        try:
            n = float(v)
            if k in SERVER_ENV_INT:
                os.environ[k] = str(int(n))
        except ValueError:
            bad.append(f"{k}={v!r}")
            del os.environ[k]
    return bad


def apply_server_env(cfg: dict) -> None:
    """The config's "env" entries this server reads itself (`--env` puts every setting there; the rest go to the
    engine): in effect before it starts."""
    global ENGINE_STALL_S
    for k in SERVER_ENV + SERVER_ENV_LATE + SERVER_ENV_TEXT:
        v = (cfg.get("env") or {}).get(k)
        if v is not None:
            os.environ[k] = str(v)
    for what in clean_server_env():
        print(f"[abyss] {what} is not a number: ignored (the default applies)", flush=True)
    ENGINE_STALL_S = _stall_seconds()
    Server.request_queue_size = _backlog()


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"[abyss] WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + ("Linux may stop the engine in the middle of an answer. " if os.name != "nt" else
                 "Windows will slow down (paging to disk). ")
              + "Close other programs, or run START-HERE --setup and pick a smaller size (Q2_0 / IQ2_XS).", flush=True)


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def serve(svc: Service, host="127.0.0.1", port=8095, httpd=None) -> ThreadingHTTPServer:
    """The HTTP server on `host:port`, serving on a thread - or, with `httpd` (bound before the engine started,
    answering "loading"), that one from now on with the real handler."""
    svc.start_telemetry()
    if httpd is not None:
        httpd.handler = make_handler(svc)
        return httpd
    httpd = Server((host, port), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def bind_early(host: str, port: int, facts: dict | None = None) -> ThreadingHTTPServer:
    """The port, bound and answering before the engine loads: GET /health says "loading" and how far (LOADING), every
    other request gets 503 + Retry-After.  serve(svc, httpd=...) puts the real handler in.  OSError: the port is taken."""
    httpd = Server((host, port), None)
    httpd.RequestHandlerClass = gate(httpd)
    httpd.facts = dict(facts or {})
    httpd.handler = None
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


SHARED_KEYS = ("reasoning_effort", "temperature", "top_p", "top_k", "seed", "max_tokens", "experimental_speed_projection",
               "uncensor")


def clean_shared_defaults(d) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":
            if effort_level(value) is None:
                raise ValueError("reasoning_effort: none, low, medium, high, max or 1..100")
            # the client's own spelling stays (DeepSeek V4.1's template has medium and 1..100 of its own); a level name
            # otherwise
            raw = str(value).strip().lower()
            value = int(raw) if raw.isdigit() else raw if raw == "medium" else effort_level(value)
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "min_p":                            # the Chat's Min-p (the Creative preset's 0.05)
            if not number or not 0 <= value < 1:
                raise ValueError("min_p: 0 <= min_p < 1")
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise ValueError("top_k: an integer 1..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key in ("experimental_speed_projection", "uncensor"):
            if not isinstance(value, bool):
                raise ValueError(f"{key}: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p", "min_p") else value
    return out


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    for key, value in (cfg.get("sampling") or {}).items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[abyss] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[abyss] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[abyss] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise SystemExit(f"[abyss] config sampling.top_k={value!r}: the sampled path takes an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[abyss] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[abyss] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[abyss] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < 0:
                raise SystemExit(f"[abyss] config sampling.penalty_last_n={value!r}: expected a non-negative integer")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[abyss] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key in ("experimental_speed_projection", "uncensor"):
            if not isinstance(value, bool):
                raise SystemExit(f"[abyss] config sampling.{key}={value!r}: expected true or false (the default for "
                                 "requests that leave it out, when the engine has the vector / the edit)")
            out[key] = value
        else:
            print(f"[abyss] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "strata"], default="mock")
    ap.add_argument("--config", help="strata engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"), or a card's UUID / a unique prefix of it (\"GPU-88044da7\", nvidia-smi -L); "
                                  "also \"gpu\" in the config")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); several separated by "
                         "commas; also $STRATA_API_KEY")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}   # Notepad adds a BOM
    apply_server_env(cfg)
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    if a.engine == "strata" and cfg:
        try:                                            # a GPU named by UUID: this PC's number for it, or why not
            gpu_list(cfg)
        except GpuSelectError as e:
            ap.error(str(e))
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    try:                                                # before the minutes of loading: the port, bound now - /health
        httpd = bind_early(a.host, a.port, {            # says "loading" and how far until the engine is ready
            "model": cfg.get("model_name"), "api_key": a.api_key or cfg.get("api_key", ""),
            "config": Path(a.config).name if a.config else None})
    except OSError:
        ap.error(f"port {a.port} is already in use - is Abyss (or another server) already running? "
                 f"Close it, or start this one with a different --port")
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tpath = Path(a.tokenizer)
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if (tpath / "vocab.json").exists():
        import strata_tokenizer as ST
        tok = ST.Tokenizer.from_dir(tpath)              # with the pack's own pre-tokenizer (GLM: glm4, #27)
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    off = None                                          # why a configured image encoder is not running
    if a.engine == "strata":
        if not cfg:
            ap.error("--engine strata needs --config")
        vision = None
        env = child_env(cfg)
        sampling_defaults = sampling_defaults_from_config(cfg)
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[abyss] sampling defaults from the config: {pretty}", flush=True)
        vcfg = cfg.get("vision") or None
        vlog = (open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None) if vcfg else None
        venv = dict(env)
        if vcfg and vcfg.get("gpu") and gpu_list(cfg) and cfg.get("backend") != "hip":
            venv["CUDA_VISIBLE_DEVICES"] = str(gpu_list(cfg)[0])   # the encoder on the first GPU only
        # the GLM engine lends the encoder the tail of its expert cache while it encodes, sized by what the encoder
        # measured on this GPU ("resident": true keeps the encoder running beside the model, holding its VRAM)
        # "lazy": true starts the encoder with the first new picture of a request and stops it after the request's
        # pictures, without VLEND lending (the native encoder allocates its own room from the reserve).
        lazy_vision = vision_lazy(cfg, vcfg)
        if lazy_vision and vcfg is not None and not vcfg.get("lazy"):
            vcfg = dict(vcfg, lazy=True)
        on_demand = bool(vcfg) and vcfg.get("gpu") and not vcfg.get("resident") and not lazy_vision
        engine_env = env
        if on_demand:
            fp = vision_footprint(vcfg, venv, Path(a.config).resolve().with_name("vision-memory.json"),
                                  (gpu_list(cfg) or [0])[0])
            if fp is None:
                print("[abyss] images: the vision encoder could not be measured on the GPU - it runs on the CPU",
                      flush=True)
                vcfg, on_demand = dict(vcfg, gpu=False), False
            else:
                vcfg = dict(vcfg, max_tokens=fp[0])
                engine_env = dict(env, STRATA_GLM_VISION_LEND_MB=str((fp[1] >> 20) + 1))
                print(f"[abyss] images: the vision encoder needs {fp[1] / 2**30:.2f} GB on this GPU at up to {fp[0]} "
                      "image tokens", flush=True)
        if vcfg and not on_demand and (off := vision_off(vcfg)) is not None:
            print(f"[abyss] {off}", flush=True)
        elif vcfg and not on_demand and not lazy_vision:
            print("loading the vision encoder ...", flush=True)
            vision = Vision(vcfg, log=vlog, env=venv)
        print("loading the model (the first start takes a minute or two) ...", flush=True)
        if (note := layer_split_note(cfg)) is not None:
            print(note, flush=True)
        engine = StrataEngine(cfg["exe"], engine_args(cfg), cwd=cfg.get("cwd"), log=cfg.get("log"), env=engine_env)
        warn_tight_ram(engine.info.get("arena_mib"))
        if on_demand:
            lent = int(engine.info.get("vision_lend") or 0)
            if lent > 0:
                vision = Vision(vcfg, log=vlog, env=venv, start=False)
                vision.lend = lambda: engine.command("VLEND", "VLENT")
                vision.reclaim = lambda: engine.command("VRECLAIM", "VRECLAIMED")
                print(f"[abyss] images: the vision encoder starts when a picture arrives, in {lent / 2**30:.2f} GB "
                      "the model lends it", flush=True)
            else:   # the model's GPU memory is too small to lend that much (or an engine without lending)
                print("[abyss] images: the model cannot lend the vision encoder its GPU memory here", flush=True)
                vcfg = dict(vcfg, gpu=False)
                if (off := vision_off(vcfg)) is not None:
                    print(f"[abyss] {off}", flush=True)
                else:
                    print("[abyss] images: the encoder runs on the CPU", flush=True)
                    vision = Vision(vcfg, log=vlog, env=venv)
        elif lazy_vision and vision_off(vcfg) is None:
            vision = Vision(vcfg, log=vlog, env=venv, start=False)
            print("[abyss] images: the vision encoder is lazy (starts with the first new picture, stops after the "
                  "request)", flush=True)
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."]), None, {}
    # the model's own chat template (exported with its tokenizer), else the original model's
    tpl = tpath / "chat_template.jinja"
    bos_id = (getattr(tok, "special_ids", None) or {}).get("tokenizer.ggml.bos_token_id")
    bos = tok.tokens[bos_id] if isinstance(bos_id, int) and 0 <= bos_id < len(tok.tokens) else ""
    # a V4.1 pack (iq_pack.py writes engram.txt for deepseek41 only), relative to the engine's working directory
    dsml41 = (Path(cfg.get("cwd") or ".") / engine_model_path(cfg.get("args") or []) / "engram.txt").exists()
    eos_id = (getattr(tok, "special_ids", None) or {}).get("tokenizer.ggml.eos_token_id")
    eos = tok.tokens[eos_id] if isinstance(eos_id, int) and 0 <= eos_id < len(tok.tokens) else ""
    template = ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja", bos_token=bos, dsml41=dsml41,
                            eos_token=eos)
    template.add_bos = bool(getattr(tok, "add_bos", False)) and tpl.exists()   # (a tekken pack: the prompt starts with BOS)
    # which template the prompts are built with (#78: a pack without its own falls back to serve/'s, and a reader of
    # that file took it for the model's) - the file, and whether a V4.1 pack's tool markup was respelled in it
    print(f"[abyss] chat template: {tpl if tpl.exists() else ROOT / 'serve/chat_template.jinja'}"
          f"{'' if tpl.exists() else ' (the pack has none: the built-in fallback)'}"
          f"{' (its tool markup respelled for V4.1)' if template.dsml41 else ''}", flush=True)
    svc = Service(engine, tok, template,
                  model_name=cfg.get("model_name", "qwen3.8-flash-next"), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=True if a.fit_max_tokens or cfg.get("fit_max_tokens") is True else
                  False if cfg.get("fit_max_tokens") is False else None)
    svc.vision_off = off
    if cfg.get("reasoning_effort"):
        try:
            effort_kwargs(cfg["reasoning_effort"])
        except ValueError as e:
            raise SystemExit(f"[abyss] config reasoning_effort: {e}")
        svc.default_effort = cfg["reasoning_effort"]
        print(f"[abyss] thinking level when a request names none: {effort_level(svc.default_effort) or 'none'}"
              f"{'' if effort_level(svc.default_effort) == svc.default_effort else f' (the config says {svc.default_effort})'}",
              flush=True)
    svc.think_budget = int(cfg.get("thinking_budget", 32768) or 0) if svc.think_end_id is not None else 0
    if svc.think_budget:
        print(f"[abyss] thinking budget: {svc.think_budget} tokens (then the answer)", flush=True)
    svc.api_key = a.api_key or cfg.get("api_key", "")
    svc.allow_shutdown = cfg.get("allow_shutdown", True) is not False
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    if cfg.get("backend") == "hip":                     # AMD: those cards from sysfs, never NVML's card 0 (issue #14)
        nodes = {g["index"]: g for g in amd_gpu_nodes()}
        svc.amd_gpus = [(i, nodes[i]["pci"] if i in nodes else None, nodes[i]["arch"] if i in nodes else "")
                        for i in (hip_gpu_list(cfg) or [0])]
    cards = hip_gpu_list(cfg) if cfg.get("backend") == "hip" else gpu_list(cfg)
    if a.engine == "strata":                            # the cards' roles and the iGPU lane's Radeon (the Monitor)
        svc.gpu_roles = gpu_roles(cfg, cards or [0])
        svc.igpu = igpu_lane_device(cfg, cards or [0])
    if a.config:
        svc.config_path = str(Path(a.config).resolve())  # a context change from the dashboard is saved there
    args = [str(x) for x in cfg.get("args") or []]
    if "--glm-pack" in args[:-1]:                       # the model's folder: the pack's parent holds its GGUF files
        svc.model_dir = Path(args[args.index("--glm-pack") + 1]).resolve().parent
        threading.Thread(target=lambda: setattr(svc, "trained_context", trained_context(svc.model_dir)),
                         daemon=True).start()
    name, quant = model_label(svc.model_dir)
    # the quant: the GGUF name's, else the installer's pick (its model list's name: "Maya-S-v2-IQ2_XXS", "EXL3-3.05bpw")
    svc.label = {"display_name": name or (cfg.get("installer") or {}).get("quant") or None,
                 "quant": quant or (cfg.get("installer") or {}).get("quant") or None,
                 "config": Path(a.config).name if a.config else None,
                 "backend": (cfg.get("backend") or "cuda") if a.engine == "strata" else "mock"}
    svc.drives = model_drives(cfg, svc.model_dir) if a.engine == "strata" else None
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")))
            if svc.shared:
                print("[abyss] other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
    if hub is not None:
        import atexit
        svc.mcp = hub
        print(f"[abyss] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    svc.log_path = cfg.get("log") if a.engine == "strata" else None   # (GET /api/log)
    httpd = serve(svc, host=a.host, port=a.port, httpd=httpd)
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       open http://{here}:{a.port}/ in a browser to chat; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/", flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key; the web page asks for it)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Abyss " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}/")
    # SIGTERM (llama-swap's cmdStop, systemd) ends the server as Ctrl+C does: the engine gets QUIT and time to keep its
    # conversation.  A second SIGTERM while that runs (systemd signals the whole group, then the supervisor again) is
    # ignored instead of cutting it short.
    stop = threading.Event()

    def on_term(signum, frame):
        if stop.is_set():
            return
        stop.set()
        print("[abyss] stopping: the engine ends", flush=True)
        raise KeyboardInterrupt

    if os.name != "nt":
        import signal
        signal.signal(signal.SIGTERM, on_term)
    try:
        while not svc.quit.wait(0.5):                   # POST /api/shutdown sets it; Ctrl+C / SIGTERM interrupt it
            pass
    except KeyboardInterrupt:
        pass
    stop.set()
    if os.name != "nt":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    httpd.shutdown()
    svc.stopping = True
    if svc.quit.is_set():
        # asked over HTTP - often because the engine runs away: the request in flight is cut, not wrapped up, and
        # an engine that does not stop it in STRATA_SHUTDOWN_WAIT_S seconds (15) is killed
        how = cut_in_flight(svc, engine, float(os.environ.get("STRATA_SHUTDOWN_WAIT_S", "15") or 15),
                            force=svc.quit_force)
        if how != "idle":
            print(f"[abyss] stopping: the request in progress was {'cut' if how == 'stopped' else 'ended with the engine'}",
                  flush=True)
    else:
        # a request in progress is wrapped up, not dropped: its thinking is closed and it answers, for up to
        # STRATA_ENGINE_WRAP_S seconds (40), so the client still gets an answer and the turn ends; past that it is cut.
        # Requests still queued are refused. Then the engine ends (and keeps its conversation).
        wrap_s = float(os.environ.get("STRATA_ENGINE_WRAP_S", "40") or 0)
        if wrap_s > 0 and hasattr(engine, "wrap") and svc.status.get("busy"):
            print(f"[abyss] stopping: the request in progress closes its thinking and answers (up to {wrap_s:.0f} s)",
                  flush=True)
            engine.wrap()
            if svc.fifo.acquire(timeout=wrap_s):
                svc.fifo.release()
                print("[abyss] stopping: the request in progress finished", flush=True)
            else:
                print(f"[abyss] stopping: the answer was not done after {wrap_s:.0f} s - cut there", flush=True)
                engine.stop()
                # the cut request ends at its next step (DONE, or an error if the engine died): only then QUIT, so its
                # last lines are read by the request and not by close()
                with svc.fifo:
                    pass
    if hasattr(engine, "close"):
        engine.close()
    if vision:
        vision.close()
    if hub is not None:
        hub.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
