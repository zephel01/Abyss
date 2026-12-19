"""tools/vision/musev_patch.py - Muse-Glimmer-1.5's vision tower in llama.cpp's mtmd, at the commit setup pins.

The pinned commit has the projector "muse-glimmer" (Muse-Glimmer-30B: a 50-block ViT with 2-D RoPE, block-diagonal
window attention in three of every four blocks, a 2x2 pixel shuffle and a three-layer adapter).  Muse-Glimmer-1.5's
mmproj (unsloth's mmproj-Muse-Glimmer-1.5-30B-BF16.gguf) names its projector "muse-glimmer-1.5" and keeps the patch
embedding's two time slices as two kernels (v.patch_embd.weight, v.patch_embd.weight.1) where the older file had their
sum; every other tensor has the older file's name and shape.  Four edits read it with the same graph:
  * the name "muse-glimmer-1.5" selects the muse-glimmer projector
  * a still picture is the same frame in both time slices: both kernels are applied and added (when the file has the
    second one; a file with the summed kernel is read as before)
  * the learned 32 x 32 position table is resampled with height and width swapped, as llama.cpp later did it ("to
    match the trainer reference", MIT) - on a square 32 x 32 grid nothing changes
  * up to 1,024 image tokens a picture by default (llama.cpp's later default); --max-tokens N still sets another cap
    (the tower's own limit is 4,096)
Every edit is anchored and idempotent, as in glm5next_patch.py / hy4v_patch.py / dsv41v_patch.py / gemma4v_patch.py.

    python musev_patch.py <llama.cpp dir>
"""
from __future__ import annotations

import pathlib
import sys

MARK = "musev"

# clip-impl.h: the projector's name
OLD_NAME = """static projector_type clip_projector_type_from_string(const std::string & str) {
    for (const auto & pair : PROJECTOR_TYPE_NAMES) {"""
NEW_NAME = """static projector_type clip_projector_type_from_string(const std::string & str) {
    if (str == "muse-glimmer-1.5") { // (musev patch: Muse-Glimmer-1.5's mmproj, the same graph)
        return PROJECTOR_TYPE_MUSE_GLIMMER;
    }
    for (const auto & pair : PROJECTOR_TYPE_NAMES) {"""

# clip.cpp: the default cap
OLD_CAP = """                        get_u32(KEY_SPATIAL_MERGE_SIZE,  hparams.n_merge,             false);
                        hparams.set_limit_image_tokens(1, 4096);
                        hparams.set_warmup_n_tokens(32*32);"""
NEW_CAP = """                        get_u32(KEY_SPATIAL_MERGE_SIZE,  hparams.n_merge,             false);
                        hparams.set_limit_image_tokens(1, 1024); // (musev patch: llama.cpp's later default; --max-tokens up to 4096)
                        hparams.set_warmup_n_tokens(32*32);"""

# models/muse-glimmer.cpp: both patch kernels, the position table's resampling
OLD_INP = """    ggml_tensor * x = build_inp();                                                     // [n_embd, n_tok, 1]
    x = ggml_add(ctx0, x, resize_position_embeddings(GGML_SCALE_MODE_BILINEAR));
    cb(x, "after_posemb", -1);"""
NEW_INP = """    // (musev patch) Muse-Glimmer-1.5: the patch embedding's two time slices as two kernels, the same frame in both
    ggml_tensor * inp_raw = build_inp_raw();
    ggml_tensor * x = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    if (model.patch_embeddings_1 != nullptr) {
        x = ggml_add(ctx0, x, ggml_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1));
    }
    x = ggml_reshape_3d(ctx0, x, n_patches, n_embd, n_batch);
    x = ggml_cont(ctx0, ggml_transpose(ctx0, x));                                      // [n_embd, n_tok, 1]
    if (model.patch_bias) {
        x = ggml_add(ctx0, x, model.patch_bias);
    }
    {
        // (musev patch) the position grid resampled with height and width swapped, as llama.cpp later did it
        const int n_per_side = (int) std::sqrt(model.position_embeddings->ne[1]);
        ggml_tensor * pos_embd = ggml_reshape_3d(ctx0, model.position_embeddings, n_embd, n_per_side, n_per_side);
        pos_embd = ggml_permute(ctx0, pos_embd, 2, 0, 1, 3);
        pos_embd = ggml_interpolate(ctx0, pos_embd, n_patches_y, n_patches_x, n_embd, 1, GGML_SCALE_MODE_BILINEAR);
        pos_embd = ggml_permute(ctx0, pos_embd, 1, 2, 0, 3);
        pos_embd = ggml_cont_2d(ctx0, pos_embd, n_embd, n_tok);
        x = ggml_add(ctx0, x, pos_embd);
    }
    cb(x, "after_posemb", -1);"""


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
    mtmd = pathlib.Path(argv[1]) / "tools" / "mtmd"
    edit(mtmd / "clip-impl.h", [(OLD_NAME, NEW_NAME)])
    edit(mtmd / "clip.cpp", [(OLD_CAP, NEW_CAP)])
    edit(mtmd / "models" / "muse-glimmer.cpp", [(OLD_INP, NEW_INP)])
    print(f"{MARK} patch: applied to {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
