"""tools/vision/gemma4v_patch.py - Gemma 4's image preprocessing in llama.cpp's mtmd, at the commit setup pins.

The pinned commit already has the projector "gemma4v" (Gemma 4 26B-A4B's vision tower: the encoder, the 3x3 pooler
and the projection are upstream's and unchanged).  Three of its hyperparameters are set here as llama.cpp later set
them (MIT), matching the HF model and processor:
  * the FFN activation is GELU (tanh) - the pinned commit fell back to quick GELU, since the mmproj has no
    clip.use_gelu key (row cosine min 0.44 on a picture that needs no resize)
  * the picture is resized to the 48-aligned size without a pad (PAD_NONE: stretched by the rounding, as HF's
    smart resize does) - the pinned commit fitted it inside that size and padded the rest black, which moved the rows
    far from the reference (row cosine 0.67 on llama.cpp's newspaper scan)
  * up to 280 image tokens a picture by default (HF's max_soft_tokens); --max-tokens N still sets another cap
Every edit is anchored and idempotent, as in glm5next_patch.py / hy4v_patch.py / dsv41v_patch.py.

    python gemma4v_patch.py <llama.cpp dir>
"""
from __future__ import annotations

import pathlib
import sys

MARK = "gemma4v"

OLD = """                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        if (model.proj_type == PROJECTOR_TYPE_GEMMA4UV) {"""
NEW = """                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        hparams.image_resize_pad  = PAD_NONE; // (gemma4v patch: as HF's processor, no pad)
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge, false);
                        if (model.proj_type == PROJECTOR_TYPE_GEMMA4UV) {"""
OLD3 = """                        hparams.rope_theta = 100.0f;
                        hparams.n_merge = 3; // pooling_kernel_size
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;"""
NEW3 = """                        hparams.rope_theta = 100.0f;
                        hparams.ffn_op = FFN_GELU; // (gemma4v patch: gelu_pytorch_tanh, not the quick-GELU default)
                        log_ffn_op = "gelu";
                        hparams.n_merge = 3; // pooling_kernel_size
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;"""
OLD2 = """                        hparams.set_limit_image_tokens(70, 1120);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup"""
NEW2 = """                        hparams.set_limit_image_tokens(70, 280); // (gemma4v patch: HF's max_soft_tokens; --max-tokens up to 1120)
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup"""


def edit(path: pathlib.Path, pairs: list[tuple[str, str]]):
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if new in s:
            continue                                   # already applied
        n = s.count(old)
        if n != 1:
            raise SystemExit(f"{MARK} patch: {path}: anchor found {n} times:\n{old}")
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8", newline="\n")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    root = pathlib.Path(argv[1])
    edit(root / "tools" / "mtmd" / "clip.cpp", [(OLD, NEW), (OLD2, NEW2), (OLD3, NEW3)])
    print(f"{MARK} patch: applied to {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
