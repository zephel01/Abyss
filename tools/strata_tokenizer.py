"""tools/strata_tokenizer.py - the tokenizer, as the reference implementation of record.

WHY THIS EXISTS AND WHERE IT SITS.  The GGUF carries the whole tokenizer in metadata: `tokenizer.ggml.model`
= `gpt2`, 248,320 `tokens`, 247,587 `merges`, `token_type`, `pre` = `qwen35`, and a Jinja `chat_template`.
None of that needs the 35 GB of weights, so it is extracted into the pack's `tokenizer/` directory
(docs/pack-format.md §6) and this module is what reads it back.  A C++ port follows and is tested against
this one.

THE DECISIVE PROPERTY IS THE ROUND TRIP.  Byte-level BPE maps each BYTE to a printable unicode character so
that any UTF-8 input is representable with no UNK token.  Every failure mode of that mapping - the wrong
offset for a byte, a merge applied in the wrong order, a pre-tokenizer split that drops a character - still
produces plausible token ids.  `decode(encode(s)) == s` is the check that sees them, and it is exact because
the byte layer is lossless.  It is asserted over a corpus chosen to hit the boundaries: multi-byte UTF-8,
emoji (4-byte), combining marks, whitespace runs, and C0 control bytes.
"""
from __future__ import annotations

import json
import pathlib
import sys

import regex
import unicodedata

# ------------------------------------------------------------------ byte <-> unicode (GPT-2 byte-level BPE)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.

    Bytes 33..126, 161..172 and 174..255 map to themselves; the remaining 68 (space, newline, the C0
    controls and the high range that would be invisible) are shifted into 256+n so that no byte is
    unprintable.  The shift is the whole trick and getting its ORDER wrong is invisible in the output ids.
    """
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

# The `qwen35` pre-tokenizer, transcribed from the ORACLE rather than from the family resemblance:
# `.ref/llama.cpp/src/llama-vocab.cpp` L396, `case LLAMA_VOCAB_PRE_TYPE_QWEN35`.  The commented-out line
# above it is the `tokenizer.json` original, and llama.cpp's active version differs from it - it spells the
# contraction classes out instead of using `(?i:...)`, which is behaviourally the same.
#
# THE `\p{M}` IS THE WHOLE POINT OF THIS BEING TRANSCRIBED.  The QWEN3 pattern two cases earlier (L389) is
# the same shape with `\p{L}` where this has `[\p{L}\p{M}]` and without `\p{M}` in the punctuation negation.
# Writing the QWEN3 pattern for `qwen35` looks right, round-trips perfectly, and is wrong: a combining mark
# is `\p{M}`, so without it the mark gets swallowed into the following punctuation run and a token like `_j`
# never forms.  It cost 3 strings out of 1875 and only `tokenize_oracle_check` could see it.
QWEN35_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# The `glm4`/`glm5` pre-tokenizer, transcribed from llama-vocab.cpp L406-410 at the vendored pin
# (LLAMA_VOCAB_PRE_TYPE_CHATGLM4).  Two differences from qwen35, both load-bearing:
#   * the digit run is `\p{N}{1,3}` - a 4-digit number splits 3+1, not as one whole run;
#   * the letter class is `\p{L}+` WITHOUT `\p{M}`, AND the punctuation class is
#     `[^\s\p{L}\p{N}]` without `\p{M}` - so a combining mark attaches to the FOLLOWING
#     punctuation run, the exact opposite of the qwen35 `\p{M}` subtlety above.
# AND the encoding semantic differs: llama.cpp sets `ignore_merges = true` for glm4/glm5, so a
# pre-token piece that is an exact vocabulary token is emitted WHOLE (no merges applied); only
# the leftovers go through BPE.  Transcribing the regex alone and keeping the merges would be
# the same class of plausible-but-wrong as the qwen3-for-qwen35 mistake above.
GLM_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

# The `joyai-llm` pre-tokenizer (DeepSeek V4), transcribed from llama-vocab.cpp L321-327 (LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM,
# shared with HY_V4).  THREE expressions applied IN SEQUENCE, as llama.cpp's unicode_regex_split does: each one splits
# every piece the previous left into its matches and the gaps between them (a gap is a piece too).  No ignore_merges.
JOYAI_PATTERNS = (
    r"\p{N}{1,3}",
    r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+",
)

# The `laguna` pre-tokenizer (poolside Laguna), transcribed from llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_LAGUNA): two
# expressions in sequence - the lines and the newline runs apart first, then a GPT-4-like split (single digits).
LAGUNA_PATTERNS = (
    r"[^\n]+|[\n]+",
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# The `inkling2` pre-tokenizer (Thinking Machines Inkling 2, an o200k vocabulary): llama-vocab.cpp maps it to
# LLAMA_VOCAB_PRE_TYPE_GPT4O - one expression, the model's tokenizer.json split (cased letter runs with an optional
# contraction, digits in runs of up to three, punctuation runs that take trailing newlines and slashes)
GPT4O_PATTERNS = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# The `bailingmoe2` pre-tokenizer (inclusionAI Ling-2 / Ling-3, also `bailingmoe` and `llada-moe`), transcribed from
# llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_BAILINGMOE): one expression - the tokenizer.json split with its possessive
# quantifiers made greedy as llama.cpp has them, single digits, no ignore_merges
BAILINGMOE_PATTERNS = (
    r"'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]"
    r"|\s+(?!\S)|\s+",
)


# The `raon` pre-tokenizer (KRAFTON Raon-1), transcribed from the model's tokenizer.json (one Split, behavior Isolated,
# then ByteLevel without its own regex): a run of CJK ideographs / kana with an optional leading space, other letter runs
# (with their combining marks, spaces inside the run kept) , digits in groups of three counted from the right (the
# first group takes the remainder), punctuation runs that take trailing newlines and slashes, then the usual whitespace
# rules.  The text is NFC-normalised first (its normalizer; special tokens are not normalised)
RAON_CJK = r"\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff"
RAON_PATTERNS = (
    r" ?[" + RAON_CJK + r"]+| ?(?:(?:(?![" + RAON_CJK + r"])\p{L})\p{M}*)+(?: (?:(?:(?![" + RAON_CJK + r"])\p{L})\p{M}*)+)*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# The `llama-bpe` pre-tokenizer (LLAMA_VOCAB_PRE_TYPE_LLAMA3; XingChen-AGI Xing4.1-Preview's GGUF names it): the model's
# tokenizer.json Split regex (behavior Isolated, then ByteLevel without its own regex) - Llama 3's expression: a
# case-insensitive contraction, letter runs with one optional leading non-letter, digits in runs of up to three,
# punctuation runs that take trailing newlines, then the usual whitespace rules.  No normalizer, ignore_merges false
LLAMA3_PATTERNS = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# The `gigachat4` pre-tokenizer (ai-sage GigaChat4): its tokenizer.json's Split regex is GPT-4o's expression character
# for character (GPT4O_PATTERNS), then ByteLevel without its own regex; no normalizer, ignore_merges false
GIGACHAT4_PATTERNS = GPT4O_PATTERNS


# The `ernie55` pre-tokenizer (baidu ERNIE 5.5, transcribed from its tokenizer.json's Sequence; no llama.cpp type):
#   1. Digits (individual_digits false): every run of numeric characters (Rust char::is_numeric = Nd | Nl | No) apart;
#   2. Nd runs cut into 510-digit pieces, the first one the remainder (\G is where the last match ended);
#   3. a 4+ digit run whose length is not a multiple of 3: its leading 1-2 digits apart (right-aligned groups);
#   4. then 3 digits at a time from the left - with 3., a number splits right-aligned: 1234567 -> 1 / 234 / 567;
#   5. CJK ideograph + kana runs apart; 6. the GPT-like expression of joyai-llm's third step.
# Onig (Ruby syntax) reads `\p{Nd}{3}+` as (\p{Nd}{3})+ - Python's regex reads it as possessive {3}, so it is spelled
# (?:\p{Nd}{3})+ here; Onig's `\z` is `\Z` in Python (the very end; `$` only ever sees digit-only pieces at step 2).
ERNIE55_PATTERNS = (
    r"\p{N}+",
    r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}",
    r"\A\p{Nd}{1,2}(?=(?:\p{Nd}{3})+\Z)",
    r"\A\p{Nd}{3}|\G\p{Nd}{3}",
    JOYAI_PATTERNS[1],
    JOYAI_PATTERNS[2],
)


# The `gemma4` tokenizer (Google Gemma 4, GGUF tokenizer.ggml.model "gemma4"): SentencePiece-style BPE, not byte-level.
# HF's GemmaTokenizer: the normalizer replaces every space with U+2581, the pre-tokenizer Split(" ") then finds no space
# (a no-op), BPE runs over the raw characters with byte_fallback (a character the merges leave outside the vocabulary
# becomes its UTF-8 bytes as <0xXX> tokens).  llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_GEMMA4, escape_whitespaces) splits
# the text into lines and newline runs first ([^\n]+|[\n]+); no merge in the vocabulary joins a newline with anything
# else (checked on the 26B-A4B GGUF: 0 of 514,906), so that split gives the same tokens as one BPE over the whole text.
# A newline run that is itself a token (ids 107-137: 1-31 newlines) is emitted whole (llama.cpp PR #21343).
# add_bos: always (<bos> 2; llama.cpp overrides a false add_bos_token for Gemma 4).
# The `tekken-num3` pre-tokenizer (Mistral 5 / NemoChonk, LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3): tekken.json's config
# pattern verbatim - tekken's cased-letter runs, numbers in right-aligned groups of 3 (1234567 -> 1 / 234 / 567).
# Tekken is tiktoken-style rank BPE: a piece that is itself in the vocabulary is emitted whole (ignore_merges).
TEKKEN_NUM3_PATTERNS = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)
# The `tekken` pre-tokenizer (Mistral Nemo's tokenizer - NVIDIA's Nemotron-H / Cascade models use it;
# LLAMA_VOCAB_PRE_TYPE_TEKKEN): tokenizer.json's pattern verbatim - tekken-num3's with every digit its own piece.
TEKKEN_PATTERNS = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
    r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)
# The `llmjp4` tokenizer (llm-jp-4.x, GGUF tokenizer.ggml.model "t5" - llama.cpp's UGM): a SentencePiece Unigram model, not
# BPE.  tokenizer.json: the normalizer puts U+2581 before the text and in place of every space, no pre-tokenizer, the
# segmentation with the highest sum of token scores (Viterbi), a character no token covers as its UTF-8 bytes (<0xXX>;
# a newline or tab too).  The text between two special tokens is one text: each gets its own leading U+2581, and the
# first piece's leading space is dropped again when it is decoded (serve: HarmonyMessages)
GEMMA4_SPACE = "\u2581"
GEMMA4_SPLIT = r"[^\n]+|[\n]+"


def split_sequential(text: str, pats) -> list[str]:
    pieces = [text]
    for pat in pats:
        out = []
        for pc in pieces:
            pos = 0
            for m in pat.finditer(pc):
                if m.start() > pos:
                    out.append(pc[pos:m.start()])
                if m.end() > m.start():
                    out.append(m.group(0))
                pos = m.end()
            if pos < len(pc):
                out.append(pc[pos:])
        pieces = out
    return pieces


class Tokenizer:
    add_bos = False        # from_dir: the pack's tokenizer.json says the prompt starts with BOS (tekken packs)
    gguf_add_bos = False   # from_gguf: the file's tokenizer.ggml.add_bos_token

    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None = None,
                 pre: str = "qwen35", special_ids: dict[str, int] | None = None,
                 scores: list[float] | None = None):
        self.tokens = tokens
        self.pre = pre
        # Each supported scheme names a transcription of the vendored llama.cpp reference; an
        # unknown scheme is REFUSED rather than silently tokenized with the wrong splits.
        if pre in ("bailingmoe", "llada-moe"):
            pre = self.pre = "bailingmoe2"
        if pre == "inkling":   # (llama.cpp PR #32187's name for Inkling 2's: the same o200k vocabulary and splits)
            pre = self.pre = "inkling2"
        if pre == "qwen4":   # (Qwen4: the Qwen3.5 vocabulary, and tokenizer_config's pretokenize_regex is qwen35's verbatim)
            pre = self.pre = "qwen35"
        if pre == "hunyuan-dense":   # (Tencent Hy-MT3: llama-vocab.cpp gives it hy_v4's three expressions, no clean_spaces)
            pre = self.pre = "hy_v4"
        if pre in ("deepseek3", "deepseek-v3"):   # (peasantsmith's DeepSeek V4.1 Maya GGUFs: llama-vocab.cpp gives DeepSeek
            pre = self.pre = "joyai-llm"           # V3's pre the same three expressions as joyai-llm, no clean_spaces)
        if pre not in ("qwen35", "glm4", "glm5", "joyai-llm", "laguna", "hy_v4", "inkling2", "bailingmoe2", "raon",
                       "gigachat4", "ernie55", "gemma4", "llama-bpe", "tekken-num3", "tekken", "llmjp4"):
            raise ValueError("the %r pre-tokenizer is not transcribed; known: qwen35, glm4, glm5, joyai-llm, laguna, "
                             "hy_v4, inkling2, bailingmoe2, raon, gigachat4, ernie55, gemma4, llama-bpe, tekken-num3, tekken, llmjp4"
                             % pre)
        # gemma4: SentencePiece-style BPE over characters (GEMMA4_SPLIT above), no byte-level alphabet
        self.ugm = pre == "llmjp4"   # (a Unigram model: _encode_ugm; its spaces and byte tokens are written as gemma4's)
        self.spm = pre == "gemma4" or self.ugm
        self.scores = scores
        if self.ugm:
            if not scores or len(scores) != len(tokens) or not token_types:
                raise ValueError("llmjp4: the tokenizer needs a score and a type for every token")
            # what text may become: the NORMAL tokens (a control token's or <0xXX>'s spelling typed as text stays text)
            self._ugm = {t: (scores[i], i) for i, t in enumerate(tokens) if token_types[i] == 1}
            self._ugm_unk = min(s for s, _ in self._ugm.values()) - 10.0   # (tokenizers' and llama.cpp's penalty)
            self._ugm_max = max(len(t) for t in self._ugm)
            # two neighbouring characters no token holds side by side always part: the text is cut there and each piece
            # solved (and remembered) alone - the same answer as one pass over the whole text
            self._ugm_pairs = {t[k:k + 2] for t in self._ugm for k in range(len(t) - 1)}
        self.nfc = pre == "raon"   # (its tokenizer.json's NFC normalizer, on the text between special tokens)
        # glm4/glm5 and inkling2 set ignore_merges: an exact vocab hit emits the whole pre-token piece (Inkling 2's
        # tokenizer.json sets it; its o200k vocabulary has entries the merges cannot build - chffff, Aleksandr, VBORw)
        self.ignore_merges = pre in ("glm4", "glm5", "inkling2", "tekken-num3", "tekken")
        self.token_types = token_types
        self.special_ids = special_ids or {}
        self.ids = {t: i for i, t in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("vocabulary has duplicate tokens: %d entries, %d unique"
                             % (len(tokens), len(self.ids)))
        # Merge rules as (left, right) -> rank.  A merge list that is not a total order over its pairs, or one
        # naming a token that is not in the vocabulary, would make BPE silently produce different ids than the
        # model was trained with, so both are checked here rather than discovered as a bad answer later.
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) != 2:
                raise ValueError("merge %d is not a pair: %r" % (i, m))
            if parts[0] not in self.ids or parts[1] not in self.ids:
                raise ValueError("merge %d names a token outside the vocabulary: %r" % (i, m))
            self.ranks[(parts[0], parts[1])] = i
        self._re = regex.compile(GLM_PATTERN if pre in ("glm4", "glm5") else QWEN35_PATTERN)
        # (hy_v4, Tencent Hy4-flash: the same three expressions - its tokenizer.json lists them in this order)
        seq = (JOYAI_PATTERNS if pre in ("joyai-llm", "hy_v4") else LAGUNA_PATTERNS if pre == "laguna"
               else GPT4O_PATTERNS if pre == "inkling2" else BAILINGMOE_PATTERNS if pre == "bailingmoe2"
               else RAON_PATTERNS if pre == "raon" else GIGACHAT4_PATTERNS if pre == "gigachat4"
               else ERNIE55_PATTERNS if pre == "ernie55" else (GEMMA4_SPLIT,) if pre == "gemma4"
               else LLAMA3_PATTERNS if pre == "llama-bpe" else TEKKEN_NUM3_PATTERNS if pre == "tekken-num3"
               else TEKKEN_PATTERNS if pre == "tekken" else None)
        self._seq = [regex.compile(x) for x in seq] if seq else None

        # The literals matched directly instead of being run through BPE.  GGUF token types: 3 = CONTROL,
        # 4 = USER_DEFINED.  The two classes behave DIFFERENTLY and llama.cpp's own tokenizer settled which:
        #
        #   * type 4 (USER_DEFINED: `<think>`, `<tool_call>`, `<tool_response>`, ...) is matched ALWAYS,
        #     with or without parse_special.
        #   * type 3 (CONTROL: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, ...) is matched ONLY when
        #     parse_special is set.
        #
        # Measured, not assumed: with parse_special=False the oracle still emitted `<tool_response>` as one
        # token and mine emitted four, and the three disagreements were exactly the type-4 cases while every
        # type-3 case agreed.  Treating both classes alike costs 3 strings in 1229 and silently changes a chat
        # prompt, because `<|im_end|>` decomposed into ordinary pieces is not the token the model expects.
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        # Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.  `regex.escape` so a
        # token containing regex metacharacters (several do: `<|`, `[`, `(`) is matched literally.
        self._always_re = self._alt(always)
        self.user_defined = tuple(always)   # the tags matched in any text (<think>, <tool_call>, ...)
        self._special_re = self._alt(list(self.special_tokens))

    @staticmethod
    def _alt(literals: list[str]):
        if not literals:
            return None
        return regex.compile("|".join(regex.escape(s) for s in sorted(literals, key=len, reverse=True)))

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_dir(cls, path) -> "Tokenizer":
        """A pack's tokenizer/ directory (extract() below), with the pre-tokenizer its tokenizer.json names: built
        without it, a GLM pack was split the qwen35 way - every number one digit a token where GLM groups up to three
        (#27: numbers came back garbled in long prompts).  No tokenizer.json (never written by extract): qwen35."""
        t = pathlib.Path(path)
        vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for s, i in vocab.items():
            tokens[i] = s
        meta = json.loads((t / "tokenizer.json").read_text(encoding="utf-8")) if (t / "tokenizer.json").exists() else {}
        types = json.loads((t / "token_type.json").read_text()) if (t / "token_type.json").exists() else None
        if types and meta.get("pre") == "joyai-llm":   # DeepSeek V4 / V4.1: a pack exported by v1.3.29 kept the
            types = deepseek_special_types(tokens, types)   # ds4 GGUF's NORMAL chat tokens - fixed on load too
        # (merges.json: a vocabulary whose merges hold newlines - Gemma 4's newline runs - cannot be one merge a line)
        scores = json.loads((t / "scores.json").read_text()) if (t / "scores.json").exists() else None   # (llmjp4)
        merges = ([] if meta.get("pre") == "llmjp4" else json.loads((t / "merges.json").read_text(encoding="utf-8")) if (t / "merges.json").exists()
                  else (t / "merges.txt").read_text(encoding="utf-8").split("\n"))
        tk = cls(tokens, merges, types,
                 meta.get("pre", "qwen35"), meta.get("special_ids") or None, scores)
        # (extract() writes true for a tekken pack whose GGUF sets it: the server then starts a prompt with BOS)
        tk.add_bos = bool(meta.get("add_bos_token"))
        return tk

    @classmethod
    def from_gguf(cls, path) -> "Tokenizer":
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from gguf_reader import GGUFFile
        md = GGUFFile(pathlib.Path(path)).metadata
        need = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"]
        if md.get("tokenizer.ggml.model") == "t5":
            # (llm-jp-4's: the one Unigram vocabulary checked here - its spaces kept, a space put before the text, no
            # precompiled character map; T5's own files differ in all three)
            need = ["tokenizer.ggml.tokens", "tokenizer.ggml.scores", "tokenizer.ggml.token_type"]
            if (md.get("tokenizer.ggml.precompiled_charsmap") or md.get("tokenizer.ggml.remove_extra_whitespaces")
                    or not md.get("tokenizer.ggml.add_space_prefix")):
                raise ValueError("a Unigram tokenizer with a character map or other space rules than llm-jp-4's")
        missing = [k for k in need if k not in md]
        if missing:
            raise ValueError("GGUF is missing %s; it does not carry a tokenizer" % ", ".join(missing))
        model = md.get("tokenizer.ggml.model")
        if model not in ("gpt2", "gemma4", "t5"):
            raise ValueError("expected a byte-level BPE tokenizer (model 'gpt2'), Gemma 4's (model 'gemma4') or llm-jp-4's "
                             "Unigram one (model 't5'), got %r" % model)
        special = {k: int(md[k]) for k in md
                   if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
        tokens = list(md["tokenizer.ggml.tokens"])
        types = list(md.get("tokenizer.ggml.token_type") or []) or None
        # (not ERNIE 5.5's, a deepseek4-arch file with its own types: its vocabulary above 128000 is ordinary text)
        if types and md.get("general.architecture") in ("deepseek4", "deepseek41") and md.get("tokenizer.ggml.pre") != "ernie55":
            types = deepseek_special_types(tokens, types)
        pre = md.get("tokenizer.ggml.pre", "qwen35")
        if model == "gemma4":   # (its GGUFs carry no tokenizer.ggml.pre: the model names the scheme)
            pre = "gemma4"
        if md.get("general.architecture") == "ernie5_5" and pre == "ernie5":
            # (Xylolabs' ERNIE-5.5 GGUFs, llama.cpp PR #31925's name: the same vocabulary and merges as ours, checked
            # token by token - worklog 2026-11-28_ernie55-xylolabs.md)
            pre = "ernie55"
        if md.get("general.architecture") == "muse-glimmer" and pre == "llama4":
            # (Muse-Glimmer-1.5 GGUFs made by an older converter name the pre-tokenizer "llama4" - AtomicChat's
            # Uncensored: the vocabulary, merges and token types are Meta's file's, which names
            # "inkling2" - the same GPT-4o splits with ignore_merges, as the model's tokenizer.json sets it)
            pre = "inkling2"
        if model == "t5":
            pre = "llmjp4"
        tk = cls(tokens, list(md.get("tokenizer.ggml.merges") or []), types, pre, special,
                 [float(x) for x in md["tokenizer.ggml.scores"]] if model == "t5" else None)
        tk.gguf_add_bos = bool(md.get("tokenizer.ggml.add_bos_token"))   # (extract: a tekken pack's add_bos_token)
        return tk

    # -------------------------------------------------------------- the algorithm
    def _bpe(self, word: str) -> list[str]:
        """Merge `word` (already byte-mapped) by LOWEST RANK first, repeatedly - not left to right.

        Applying merges in list order rather than rank order is the classic BPE bug: it produces a different
        segmentation and a plausible token count.
        """
        parts = list(word)
        if self.spm and len(parts) > 48:   # (gemma4: a whole line is one word)
            return self._bpe_heap(parts)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        return parts

    def _bpe_heap(self, parts: list[str]) -> list[str]:
        """_bpe for a long word (Gemma 4 runs BPE over a whole line): the same lowest-rank-first merges, leftmost first
        on a tie, with a heap over the pairs and a linked list of symbols - O(n log n) instead of O(n^2)."""
        import heapq
        n = len(parts)
        sym = parts[:]
        nxt = list(range(1, n + 1))
        prv = list(range(-1, n - 1))
        nxt[-1] = -1
        heap = []
        rk = self.ranks
        for i in range(n - 1):
            r = rk.get((sym[i], sym[i + 1]))
            if r is not None:
                heap.append((r, i, sym[i], sym[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, a, b = heapq.heappop(heap)
            j = nxt[i]
            if sym[i] != a or j < 0 or sym[j] != b:
                continue   # (stale: a side merged since)
            sym[i] = a + b
            sym[j] = None
            nxt[i] = nxt[j]
            if nxt[j] >= 0:
                prv[nxt[j]] = i
            p = prv[i]
            if p >= 0:
                r2 = rk.get((sym[p], sym[i]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, sym[p], sym[i]))
            k = nxt[i]
            if k >= 0:
                r2 = rk.get((sym[i], sym[k]))
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, sym[i], sym[k]))
        out = []
        i = 0
        while i >= 0:
            out.append(sym[i])
            i = nxt[i]
        return out

    def _encode_spm(self, piece: str) -> tuple:
        """gemma4: one line or newline run (spaces already U+2581) -> ids; a whole-token newline run as it is, the
        rest BPE'd over characters, a symbol outside the vocabulary as its UTF-8 bytes (<0xXX>)."""
        if piece[0] == "\n" and piece in self.ids:
            return (self.ids[piece],)
        got = []
        for tok in self._bpe(piece):
            i = self.ids.get(tok)
            if i is not None:
                got.append(i)
                continue
            for b in tok.encode("utf-8"):
                bi = self.ids.get("<0x%02X>" % b)
                if bi is None:
                    raise KeyError("gemma4: no byte token for 0x%02X" % b)
                got.append(bi)
        return tuple(got)

    def _encode_ugm(self, piece: str) -> tuple:
        """llmjp4: one piece (spaces already U+2581) -> the ids of its best segmentation (HF tokenizers' Unigram: from
        the left, shorter tokens first, a later path only when it scores higher)."""
        vocab, n, top, unk = self._ugm, len(piece), self._ugm_max, self._ugm_unk
        best = [None] * (n + 1)   # (score, start, id) of the best path to each position
        best[0] = (0.0, 0, None)
        for a in range(n):
            base = best[a][0]
            one = False
            for b in range(a + 1, min(n, a + top) + 1):
                hit = vocab.get(piece[a:b])
                if hit is not None:
                    s = base + hit[0]
                    if best[b] is None or s > best[b][0]:
                        best[b] = (s, a, hit[1])
                    one = one or b == a + 1
            if not one:
                s = base + unk
                if best[a + 1] is None or s > best[a + 1][0]:
                    best[a + 1] = (s, a, None)
        out, at = [], n
        while at > 0:
            _, a, i = best[at]
            if i is None:
                out.extend(self.ids["<0x%02X>" % b] for b in reversed(piece[a:at].encode("utf-8", "replace")))
            else:
                out.append(i)
            at = a
        return tuple(reversed(out))

    def _ugm_pieces(self, text: str) -> list[str]:
        pairs, out, at = self._ugm_pairs, [], 0
        for k in range(1, len(text)):
            if text[k - 1:k + 1] not in pairs:
                out.append(text[at:k])
                at = k
        out.append(text[at:])
        return out

    def _encode_plain(self, text: str) -> list[int]:
        # a piece always encodes to the same ids, so they are remembered (a prompt repeats most of its words, and an
        # agent re-sends the whole conversation every turn); the memo is dropped whole when it grows past ~300K pieces
        memo = self.__dict__.setdefault("_piece_memo", {})
        if len(memo) > 300_000:
            memo.clear()
        out: list[int] = []
        if self.nfc:
            text = unicodedata.normalize("NFC", text)
        if self.ugm:
            if not text:
                return out
            for piece in self._ugm_pieces(GEMMA4_SPACE + text.replace(" ", GEMMA4_SPACE)):
                ids = memo.get(piece)
                if ids is None:
                    ids = memo[piece] = self._encode_ugm(piece)
                out.extend(ids)
            return out
        if self.spm:
            text = text.replace(" ", GEMMA4_SPACE)
        for piece in (split_sequential(text, self._seq) if self._seq else self._re.findall(text)):
            hit = memo.get(piece)
            if hit is not None:
                out.extend(hit)
                continue
            # The vocab is stored in the BYTE-LEVEL alphabet, so the ignore_merges whole-vocab
            # lookup (llama-vocab.cpp L633-637: an exact hit is emitted whole, only leftovers
            # reach BPE) must run on the byte-MAPPED piece - for ASCII the mapping is the
            # identity and the raw lookup agrees, for everything else it does not (x=Δy²: the
            # mapped piece 'Â²' is one token, the raw piece '²' is not in the vocab at all).
            if self.spm:
                ids = memo[piece] = self._encode_spm(piece)
                out.extend(ids)
                continue
            mapped = "".join(BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
            if self.ignore_merges and mapped in self.ids:
                ids = (self.ids[mapped],)
            else:
                got = []
                for tok in self._bpe(mapped):
                    i = self.ids.get(tok)
                    if i is None:
                        raise KeyError("BPE produced a token outside the vocabulary: %r" % tok)
                    got.append(i)
                ids = tuple(got)
            memo[piece] = ids
            out.extend(ids)
        return out

    def _encode_segment(self, text: str) -> list[int]:
        """_encode_plain, remembering long segments (the text between two special tokens: a message, a tool result):
        BPE never merges across a special token, so a re-sent conversation's earlier messages encode to the same ids
        and come from here (LRU, up to ~1M tokens)."""
        if len(text) < 2048:
            return self._encode_plain(text)
        cache = self.__dict__.get("_seg_cache")
        if cache is None:
            import collections
            import threading
            cache = self.__dict__["_seg_cache"] = collections.OrderedDict()
            self.__dict__["_seg_lock"] = threading.Lock()
            self.__dict__["_seg_tokens"] = 0
        lock = self.__dict__["_seg_lock"]
        with lock:
            hit = cache.get(text)
            if hit is not None:
                cache.move_to_end(text)
                return list(hit)
        ids = self._encode_plain(text)
        with lock:
            if text not in cache:
                cache[text] = tuple(ids)
                self.__dict__["_seg_tokens"] += len(ids)
                while self.__dict__["_seg_tokens"] > 1_000_000 and len(cache) > 1:
                    _, old = cache.popitem(last=False)
                    self.__dict__["_seg_tokens"] -= len(old)
        return ids

    def _encode_matching(self, text: str, pat) -> list[int]:
        """Encode `text`, emitting any literal `pat` matches as single tokens and BPE-ing the rest.

        The split happens on the RAW text, before the byte mapping, because a special token's string is a
        literal to match rather than bytes to decompose.  Everything between the matches is tokenized
        normally - which is why a near-miss like `<|im_star` still costs ordinary tokens.
        """
        if pat is None:
            return self._encode_segment(text)
        out: list[int] = []
        pos = 0
        for m in pat.finditer(text):
            if m.start() > pos:
                out.extend(self._encode_segment(text[pos:m.start()]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_segment(text[pos:]))
        return out

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        """Tokenize `text`.

        `parse_special` controls only the type-3 CONTROL literals such as `<|im_end|>`; the type-4
        USER_DEFINED ones such as `<think>` are matched either way.  See the note in `__init__`.
        """
        return self._encode_matching(text, self._special_re if parse_special else self._always_re)

    def encode_spans(self, text: str, plain: list[tuple[int, int]]) -> list[int]:
        """encode(text, parse_special=True), except inside the `plain` (start, end) character ranges (sorted, apart):
        no special or user-defined token is matched there, so that text is BPE'd as ordinary text together with the
        text around it - a chat prompt whose messages quote `<|im_end|>` or `</think>` (pasted source, a tool's
        output) keeps them as the characters they are.  No ranges: exactly encode(text, parse_special=True)."""
        pat = self._special_re
        if pat is None or not plain:
            return self.encode(text, parse_special=True)
        out: list[int] = []
        seg, start = 0, 0
        for a, b in list(plain) + [(len(text), len(text))]:
            for m in pat.finditer(text, start, a):      # the specials between two plain ranges only
                if m.start() > seg:
                    out.extend(self._encode_segment(text[seg:m.start()]))
                out.append(self.special_tokens[m.group(0)])
                seg = m.end()
            start = b
        if seg < len(text):
            out.extend(self._encode_segment(text[seg:]))
        return out

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        cache = self.__dict__.setdefault("_bytes_cache", {})
        b = cache.get(i)
        if b is None:
            if i < 0 or i >= len(self.tokens):
                raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
            raw = bytearray()
            if self.spm:   # gemma4: <0xXX> byte tokens (type 6) are their byte; U+2581 is a space
                t = self.tokens[i]
                if self.token_types and self.token_types[i] == 6 and len(t) == 6 and t.startswith("<0x"):
                    b = cache[i] = bytes([int(t[3:5], 16)])
                elif self.token_types and self.token_types[i] in (3, 4):
                    b = cache[i] = t.encode("utf-8")
                else:
                    b = cache[i] = t.replace(GEMMA4_SPACE, " ").encode("utf-8")
                return b
            if self.token_types and self.token_types[i] in (3, 4) and any(c not in UNICODE_TO_BYTE for c in self.tokens[i]):
                # a CONTROL / USER_DEFINED token stored as its literal text (DeepSeek's <｜end▁of▁sentence｜>, ...)
                b = cache[i] = self.tokens[i].encode("utf-8")
                return b
            for ch in self.tokens[i]:
                v = UNICODE_TO_BYTE.get(ch)
                if v is None:
                    raise KeyError("token %d contains a character outside the byte alphabet: %r" % (i, ch))
                raw.append(v)
            b = cache[i] = bytes(raw)
        return b

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        if self.ugm:   # (the space put before each text between special tokens is not the text's)
            out, first = bytearray(), True
            for i in ids:
                b = self.token_bytes(i)
                ctl = self.token_types[i] == 3
                out += b[1:] if first and not ctl and self.token_types[i] == 1 and b[:1] == b" " else b
                first = ctl
            return out.decode("utf-8", errors=errors)
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


# DeepSeek V4 / V4.1's added tokens (ids 128000 on): the ds4-layout V4.1 GGUFs (antirez's converter - Lucebox's,
# nazeshinjite's) mark them all NORMAL (1), so the chat template's <｜User｜> / <｜Assistant｜> / </think> went into the
# model as runs of plain characters and it answered with end markers written out as text.  The types unsloth's V4
# GGUF carries: CONTROL (3) for <｜...｜> and <|EOT|>, USER_DEFINED (4) for the tags matched in any text.
DEEPSEEK_USER_DEFINED = ("<think>", "</think>", "｜DSML｜", "<dsml:", "</dsml:", "<｜/table>｜")


def deepseek_special_types(tokens: list[str], types: list[int]) -> list[int]:
    out = list(types)
    for i in range(min(len(tokens), len(out))):
        # (NORMAL in most V4 / V4.1 GGUFs; USER_DEFINED for the chat and FIM markers in peasantsmith's Maya ones, where
        # every other V4.1 GGUF has them CONTROL: the same rule for both, so a reply never shows them as text)
        if i < 128000 or out[i] not in (1, 4):
            continue
        t = tokens[i]
        if t in DEEPSEEK_USER_DEFINED:
            out[i] = 4
        elif (t.startswith("<｜") and t.endswith("｜>")) or t == "<|EOT|>":
            out[i] = 3
        elif out[i] == 4 and t.startswith("<|") and t.endswith("|>"):   # (Maya's image placeholders: CONTROL elsewhere)
            out[i] = 3
    return out


# ------------------------------------------------------------------ the pack's tokenizer/ directory
def extract(gguf_path, out_dir) -> dict:
    """Write the tokenizer into `<out_dir>/tokenizer/` so the engine never opens the weight shards for it."""
    out = pathlib.Path(out_dir) / "tokenizer"
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_gguf(gguf_path)
    cfg = {
        "model": "gemma4" if tk.pre == "gemma4" else "t5" if tk.ugm else "gpt2",
        "pre": tk.pre,
        "vocab_size": len(tk.tokens),
        "n_merges": len(tk.ranks),
        "special_ids": tk.special_ids,
        # tekken (Nemotron-H / Cascade-3): the GGUF's add_bos_token - its ChatML template writes no BOS and llama.cpp
        # starts the prompt with <s>; the server does the same for a pack that says so (ChatTemplate.add_bos).  Every
        # other pre-tokenizer: false, as always (their templates write the BOS they want)
        "add_bos_token": tk.pre == "tekken" and bool(tk.gguf_add_bos),
        # The pattern is SHIPPED, not recomputed by the reader: it is transcribed from llama.cpp for the
        # declared `pre` type, and a C++ port that re-derived it would be free to get `\p{M}` wrong again.
        "ignore_merges": tk.ignore_merges,
        # (named by `pre`, not by ignore_merges: inkling2 sets the flag but splits the GPT-4o way)
        "pre_pattern": (GLM_PATTERN if tk.pre in ("glm4", "glm5") else list(JOYAI_PATTERNS) if tk.pre in ("joyai-llm", "hy_v4")
                        else list(LAGUNA_PATTERNS) if tk.pre == "laguna" else list(GPT4O_PATTERNS) if tk.pre == "inkling2"
                        else list(BAILINGMOE_PATTERNS) if tk.pre == "bailingmoe2"
                        else list(RAON_PATTERNS) if tk.pre == "raon"
                        else list(GIGACHAT4_PATTERNS) if tk.pre == "gigachat4"
                        else list(ERNIE55_PATTERNS) if tk.pre == "ernie55"
                        else [GEMMA4_SPLIT] if tk.pre == "gemma4" else [] if tk.ugm
                        else list(LLAMA3_PATTERNS) if tk.pre == "llama-bpe"
                        else list(TEKKEN_PATTERNS) if tk.pre == "tekken" else QWEN35_PATTERN),
        "pre_pattern_source": (".ref/llama.cpp src/llama-vocab.cpp L406 (LLAMA_VOCAB_PRE_TYPE_CHATGLM4; "
                               "glm4/glm5 set ignore_merges)" if tk.pre in ("glm4", "glm5") else
                               "llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O (inkling2; its tokenizer.json sets "
                               "ignore_merges)" if tk.pre == "inkling2" else
                               "llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_BAILINGMOE (bailingmoe2)" if tk.pre == "bailingmoe2" else
                               "Raon-1's tokenizer.json Split regex, NFC first (raon)" if tk.pre == "raon" else
                               "GigaChat4's tokenizer.json Split regex (= GPT-4o's; ignore_merges false)"
                               if tk.pre == "gigachat4" else
                               "ERNIE 5.5 tokenizer.json pre_tokenizer Sequence (ernie55)" if tk.pre == "ernie55" else
                               "llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4 (spaces as U+2581, BPE over characters, "
                               "<0xXX> byte fallback)" if tk.pre == "gemma4" else
                               "none: a Unigram model (llm-jp-4's tokenizer.json; scores.json)" if tk.ugm else
                               "llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_LLAMA3 (llama-bpe; Xing4.1-Preview's tokenizer.json "
                               "Split regex)" if tk.pre == "llama-bpe" else
                               "the model's tokenizer.json Split regex (tekken: LLAMA_VOCAB_PRE_TYPE_TEKKEN)"
                               if tk.pre == "tekken" else
                               ".ref/llama.cpp src/llama-vocab.cpp L396 (LLAMA_VOCAB_PRE_TYPE_QWEN35)"),
    }
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    merges = ["%s %s" % k for k, _ in sorted(tk.ranks.items(), key=lambda kv: kv[1])]
    if any("\n" in m for m in merges):
        # Gemma 4: merges of newline runs - merges.json holds them (from_dir reads it first); merges.txt stays (the
        # pack's file list names it) but empty, so a reader of the line format fails loudly instead of mis-merging
        (out / "merges.json").write_text(json.dumps(merges, ensure_ascii=False), encoding="utf-8")
        (out / "merges.txt").write_text("", encoding="utf-8")
    else:
        (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    if tk.ugm:
        (out / "scores.json").write_text(json.dumps(tk.scores), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    # the model's own chat template: fine-tunes change it (Swift 1.5 differs from Qwen3.8-Flash-Next's)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import GGUFFile
    tpl = GGUFFile(pathlib.Path(gguf_path)).metadata.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    return cfg


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
