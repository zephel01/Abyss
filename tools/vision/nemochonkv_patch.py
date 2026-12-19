"""tools/vision/nemochonkv_patch.py - NemoChonk's (Mistral 5 Nano's) image preprocessing in llama.cpp's mtmd, at the
commit setup pins.

The pinned commit already has the projector "pixtral" (the tower with 2-D RoPE, the 2x2 patch merger, the two-layer
projection and the [IMG_BREAK] rows are upstream's and unchanged).  NemoChonk's mmproj asks for a preprocessing the
pinned commit does not have; it is added here as llama.cpp later wrote it (MIT), for a pixtral mmproj that carries
both clip.vision.preproc_image_size and clip.vision.image_resize_algo = "bicubic_opencv" (any other pixtral file is
read as before):
  * a picture whose longer edge is above preproc_image_size (1540) is scaled down to it, the other edge rounded half
    to even (Python's round); a smaller picture is not scaled up
  * both edges then go up to the next multiple of patch x merge (28) and the picture is resized to that size without
    a pad, with OpenCV's bicubic (cv2.INTER_CUBIC: a = -0.75, no antialiasing, float pixels, no clipping)
  * up to 46 x 46 = 2,116 image tokens a picture by default (llama.cpp's default cap; plus an [IMG_BREAK] row a
    grid row); --max-tokens N sets another cap, up to the model's own (ceil(1540 / 28))^2 = 3,025
Every edit is anchored and idempotent, as in glm5next_patch.py / hy4v_patch.py / dsv41v_patch.py / gemma4v_patch.py.

    python nemochonkv_patch.py <llama.cpp dir>
"""
from __future__ import annotations

import pathlib
import sys

MARK = "nemochonkv"

# clip-model.h: the flag the preprocessor reads
H_OLD = """    pad_style image_resize_pad = PAD_CEIL; // padding style when resizing
"""
H_NEW = """    pad_style image_resize_pad = PAD_CEIL; // padding style when resizing
    bool image_resize_opencv = false; // (nemochonkv patch) longest edge capped, cv2.INTER_CUBIC, no pad
"""

# clip.cpp: the pixtral hyperparameters
C_OLD = """                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        hparams.set_limit_image_tokens(8, 1024);
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_LIGHTONOCR:"""
C_NEW = """                        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);
                        {   // (nemochonkv patch: NemoChonk's preprocessing, as llama.cpp later wrote it)
                            int nc_edge = 0;
                            std::string nc_algo;
                            get_u32(KEY_PREPROC_IMAGE_SIZE, nc_edge, false);
                            get_string("clip.vision.image_resize_algo", nc_algo, false);
                            const int nc_align = hparams.patch_size * hparams.n_merge;
                            if (nc_edge > 0 && nc_align > 0 && nc_edge <= 16384 && nc_algo == "bicubic_opencv") {
                                const int nc_side = (nc_edge + nc_align - 1) / nc_align;
                                hparams.image_longest_edge  = nc_edge;
                                hparams.image_resize_pad    = PAD_NONE;
                                hparams.image_resize_opencv = true;
                                // (as llama.cpp's default cap: the encoder's cost at 46 x 46 merged tokens)
                                hparams.set_limit_image_tokens(0, std::min(nc_side * nc_side, 46 * 46));
                            } else {
                                hparams.set_limit_image_tokens(8, 1024);
                            }
                        }
                        hparams.set_warmup_n_tokens(256); // avoid OOM on warmup
                    } break;
                case PROJECTOR_TYPE_LIGHTONOCR:"""

# mtmd.cpp: the preprocessor for such a file
M_OLD = """                    img_end = "[IMG_END]";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(ctx_v);"""
M_NEW = """                    img_end = "[IMG_END]";
                    if (clip_get_hparams(ctx_v)->image_resize_opencv) { // (nemochonkv patch)
                        image_preproc = std::make_unique<mtmd_image_preprocessor_longest_edge>(ctx_v);
                    } else
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(ctx_v);"""

# mtmd-image.cpp: the size rule and the resize
I_OLD = """mtmd_image_preproc_out mtmd_image_preprocessor_longest_edge::preprocess(const clip_image_u8 & img) const {
    GGML_ASSERT(hparams.image_longest_edge > 0);
"""
I_NEW = """// (nemochonkv patch) NemoChonk: the longer edge capped at image_longest_edge (round half to even), both edges up to
// the next multiple of patch x merge, cv2.INTER_CUBIC on float pixels (a = -0.75, no antialiasing, no clipping)
static mtmd_image_preproc_out nemochonkv_preprocess(const clip_hparams & hparams, const clip_image_u8 & img) {
    clip_image_size size = img.get_size();
    const double ratio = double(std::max(size.width, size.height)) / hparams.image_longest_edge;
    if (ratio > 1.0) {
        size.width  = std::max(1, static_cast<int>(std::nearbyint(size.width  / ratio)));
        size.height = std::max(1, static_cast<int>(std::nearbyint(size.height / ratio)));
    }
    const int align = hparams.patch_size * (hparams.n_merge == 0 ? 1 : hparams.n_merge);
    clip_image_size target = img_tool::calc_size_preserved_ratio(
        size,
        {
            /* align_size   */ align,
            /* min_pixels   */ std::max(0, hparams.image_min_pixels),
            /* max_pixels   */ std::max(0, hparams.image_max_pixels),
            /* longest_edge */ std::min(hparams.image_longest_edge, std::max(size.width, size.height)),
        });
    if (hparams.image_max_pixels > 0 && (int64_t) target.width * target.height > hparams.image_max_pixels) {
        // a very thin picture: its short edge was raised to the alignment, so the long edge is cut
        int & long_edge  = target.width > target.height ? target.width  : target.height;
        int & short_edge = target.width > target.height ? target.height : target.width;
        long_edge = std::max(align, hparams.image_max_pixels / short_edge / align * align);
    }

    mtmd_image_preproc_out output;
    clip_image_f32 resized;
    const clip_image_size src = img.get_size();
    if (src.width == target.width && src.height == target.height) {
        resized.from_u8(img);
        output.append(hparams, resized, true);
        return output;
    }
    resized.set_size(target, img.is_placeholder(), false);
    if (img.is_placeholder()) {
        output.append(hparams, resized, true);
        return output;
    }
    struct filter {
        int idx[4];
        float w[4];
    };
    auto filters = [](int in, int out) {
        std::vector<filter> result(out);
        const double scale = double(in) / out;
        constexpr float a = -0.75f;
        for (int i = 0; i < out; ++i) {
            const float pos = (i + 0.5) * scale - 0.5;
            const int base = int(std::floor(pos));
            const float x = pos - base;
            const float y = 1.0f - x;
            auto & f = result[i];
            for (int j = 0; j < 4; ++j) {
                f.idx[j] = std::max(0, std::min(base + j - 1, in - 1));
            }
            f.w[0] = a*x*y*y;
            f.w[1] = ((a + 2)*x - (a + 3))*x*x + 1;
            f.w[2] = ((a + 2)*y - (a + 3))*y*y + 1;
            f.w[3] = 1 - f.w[0] - f.w[1] - f.w[2];
        }
        return result;
    };
    const auto cols = filters(src.width,  target.width);
    const auto rows = filters(src.height, target.height);
    std::vector<float> buf((size_t) target.width * (size_t) target.height * 3);
    size_t offset = 0;
    for (const auto & row : rows) {
        for (const auto & col : cols) {
            float rgb[3] = {};
            for (int j = 0; j < 4; ++j) {
                for (int i = 0; i < 4; ++i) {
                    const auto pixel = img.get_pixel(col.idx[i], row.idx[j]);
                    const float w = col.w[i] * row.w[j];
                    for (int c = 0; c < 3; ++c) {
                        rgb[c] += pixel[c] * w;
                    }
                }
            }
            for (float v : rgb) {
                buf[offset++] = v / 255.0f;
            }
        }
    }
    resized.cpy_buf(buf);
    output.append(hparams, resized, true);
    return output;
}

mtmd_image_preproc_out mtmd_image_preprocessor_longest_edge::preprocess(const clip_image_u8 & img) const {
    GGML_ASSERT(hparams.image_longest_edge > 0);
    if (hparams.image_resize_opencv) {
        return nemochonkv_preprocess(hparams, img);
    }
"""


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
    edit(mtmd / "clip-model.h", [(H_OLD, H_NEW)])
    edit(mtmd / "clip.cpp", [(C_OLD, C_NEW)])
    edit(mtmd / "mtmd.cpp", [(M_OLD, M_NEW)])
    edit(mtmd / "mtmd-image.cpp", [(I_OLD, I_NEW)])
    print(f"{MARK} patch: applied to {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
