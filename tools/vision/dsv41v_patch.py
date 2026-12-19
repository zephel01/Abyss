"""tools/vision/dsv41v_patch.py - DeepSeek V4.1 Flash's vision tower in llama.cpp's mtmd, at the commit setup pins.

The projector type "deepseek41v" (the name unsloth's and llama.cpp's converters write into clip.projector_type) as
llama.cpp added it after the pinned commit (b11870): the same encoder and aligner as "deepseek4v" (already at the pinned
commit), a token block in plain reading order - [START] ([IMAGE] x w [NEWLINE]) x h [END], no lead pads, no pad row -
and V4.1's resize (one solve, up to 1,024 tokens a picture, a gray 127 pad around the aspect-preserving fit, the
normalized pixels rounded to bf16).  Ported from llama.cpp (MIT) for the pinned file layout (clip.cpp, mtmd-image.cpp);
the aligner's merge kernel is also given real strides, as upstream did, so CUDA runs it (the zero-stride view fell
back to the CPU).  Every edit is anchored and idempotent, as in glm5next_patch.py / hy4v_patch.py.

    python dsv41v_patch.py <llama.cpp dir>
"""
from __future__ import annotations

import pathlib
import sys

MARK = "dsv41v"


def edit(path: pathlib.Path, pairs: list[tuple[str, str]], count: int | None = 1):
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        if new in s:
            continue                                   # already applied
        n = s.count(old)
        if n == 0 or (count is not None and n != count):
            raise SystemExit(f"{MARK} patch: {path}: anchor found {n} times:\n{old}")
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8", newline="\n")


PREPROC_H = """
// DeepSeek-V4.1-Flash (deepseek41v): one resize solve, the block h * (w + 1) + 2 tokens (ref: image_processor.py, V4.1)
struct mtmd_image_preprocessor_deepseek41v : mtmd_image_preprocessor {
    mtmd_image_preprocessor_deepseek41v(const clip_ctx * ctx) : mtmd_image_preprocessor(ctx) {}
    mtmd_image_preproc_out preprocess(const clip_image_u8 & img) const override;
    static void plan_grid(int width, int height, int p, int r, int max_n_token, int min_pixels,
                          int & best_width, int & best_height);
};
"""

PREPROC_CPP = """
//
// DeepSeek-V4.1-Flash (deepseek41v), ported from llama.cpp (MIT)
//
// plan_image_grid / load_image from inference/image_processor.py (V4.1): block = h * (w + 1) + 2 tokens, no even-row
// rounding, a single solve, no stretch path
//

void mtmd_image_preprocessor_deepseek41v::plan_grid(int width, int height, int p, int r, int max_n_token, int min_pixels,
                                                    int & best_width, int & best_height) {
    auto n_tokens = [&](int bh, int bw) {
        const int n_llm_h = ((bh / p) + r - 1) / r;
        const int n_llm_w = ((bw / p) + r - 1) / r;
        return n_llm_h * (n_llm_w + 1) + 2;
    };
    if (min_pixels > 0 && (int64_t) width * height > 0 && (int64_t) width * height < min_pixels) {
        // python: ratio = (min_pixels / (w * h)) ** 0.5; int(w * ratio)
        const double ratio = std::sqrt((double) min_pixels / ((double) width * (double) height));
        width  = (int) (width  * ratio);
        height = (int) (height * ratio);
    }
    best_width  = CLIP_ALIGN(width,  p);
    best_height = CLIP_ALIGN(height, p);
    if (n_tokens(best_height, best_width) > max_n_token) {
        // solve_resize_ratio: the largest aspect-preserving size whose token block fits
        const double ratio   = (double) height / width;
        const double max_w_f = std::sqrt((max_n_token - 2) / ratio + 0.25) - 0.5;
        const double max_h_f = max_w_f * ratio;
        const int cell = p * r;
        if (max_w_f < 1.0) {
            best_height = (max_n_token - 2) / 2 * cell;
            best_width  = cell;
        } else if (max_h_f < 1.0) {
            best_height = cell;
            best_width  = (max_n_token - 3) * cell;
        } else {
            const double beta = std::min(std::floor(max_w_f) * cell / width, std::floor(max_h_f) * cell / height);
            best_height = (int) std::floor(height * beta / p) * p;
            best_width  = (int) std::floor(width  * beta / p) * p;
        }
        GGML_ASSERT(n_tokens(best_height, best_width) <= max_n_token);
    }
}

mtmd_image_preproc_out mtmd_image_preprocessor_deepseek41v::preprocess(const clip_image_u8 & img) const {
    mtmd_image_preproc_out out;

    const int p = hparams.patch_size;
    const clip_image_size orig = img.get_size();
    int best_width = 0, best_height = 0;
    plan_grid(orig.width, orig.height, p, hparams.n_merge, hparams.dsv4_max_n_token, hparams.image_min_pixels,
              best_width, best_height);

    // PIL ImageOps.pad(color=127): ImageOps.contain then a centered paste; python round is half to even
    auto round_half_even = [](double x) { return (int) std::nearbyint(x); };
    int new_w = best_width;
    int new_h = best_height;
    const double im_ratio   = (double) orig.width / orig.height;
    const double dest_ratio = (double) best_width / best_height;
    if (im_ratio != dest_ratio) {
        if (im_ratio > dest_ratio) {
            new_h = round_half_even((double) orig.height / orig.width * best_width);
        } else {
            new_w = round_half_even((double) orig.width / orig.height * best_height);
        }
    }
    clip_image_u8 resized;
    img_tool::resize(img, resized, {new_w, new_h}, hparams.image_resize_algo, PAD_NONE);

    clip_image_u8 padded;
    if (new_w == best_width && new_h == best_height) {
        padded = std::move(resized);
    } else {
        padded.set_size({best_width, best_height}, img.is_placeholder());
        if (!img.is_placeholder()) {
            img_tool::fill(padded, hparams.image_pad_color);
            const int off_x = round_half_even((best_width  - new_w) * 0.5);
            const int off_y = round_half_even((best_height - new_h) * 0.5);
            img_tool::composite(padded, resized, off_x, off_y);
        }
    }

    out.append(hparams, padded);

    // load_image rounds the normalized input to bf16 (round to nearest even)
    for (auto & e : out.entries) {
        if (e.is_placeholder()) {
            continue;
        }
        std::vector<float> buf = e.get_ro_buf();
        for (float & v : buf) {
            v = ggml_bf16_to_fp32(ggml_fp32_to_bf16(v));
        }
        e.cpy_buf(buf);
    }
    return out;
}
"""

HPARAMS = """                case PROJECTOR_TYPE_DEEPSEEK41V:
                    {
                        // ref: load_image in inference/image_processor.py (V4.1), PIL ImageOps.pad on gray 127
                        hparams.image_resize_algo = RESIZE_ALGO_BICUBIC;
                        hparams.image_pad_color   = {127, 127, 127};
                        hparams.rope_theta = 10000.0f;
                        get_u32(KEY_PROJ_SCALE_FACTOR, hparams.n_merge);
                        get_u32(KEY_IMAGE_MIN_PIXELS,  hparams.image_min_pixels);
                        // vision_max_n_token = 1024, vision_max_wh_ratio = null
                        hparams.dsv4_max_n_token  = 1024;
                        hparams.dsv4_max_wh_ratio = 0;
                        const int patch_area = hparams.patch_size * hparams.patch_size * hparams.n_merge * hparams.n_merge;
                        if (hparams.custom_image_min_tokens > 0) {
                            hparams.image_min_pixels = hparams.custom_image_min_tokens * patch_area;
                        }
                        if (hparams.custom_image_max_tokens > 0) {
                            // the cap is on the whole token block (newlines + start / end included)
                            hparams.dsv4_max_n_token = std::max(hparams.custom_image_max_tokens, 16);
                        }
                        hparams.image_max_pixels = hparams.dsv4_max_n_token * patch_area;
                        hparams.image_min_pixels = std::min(hparams.image_min_pixels, hparams.image_max_pixels);
                        const int warmup_side = (int) std::sqrt((double) std::min(256, hparams.dsv4_max_n_token));
                        hparams.set_warmup_n_tokens(warmup_side * warmup_side);
                    } break;
"""

SET_INPUT = """        case PROJECTOR_TYPE_DEEPSEEK41V:
            {
                // mrope layout, only the first 2 channels are used
                const int n_patches_per_row = image_size_width / patch_size;
                std::vector<int32_t> positions(n_pos * 4, 0);
                for (int i = 0; i < n_pos; i++) {
                    positions[i]         = i / n_patches_per_row;
                    positions[n_pos + i] = i % n_patches_per_row;
                }
                set_input_i32("positions", positions);

                // reading-order block: rows [0, n_grid) are the aligner output, then start / end / newline
                const int n_merge = hparams.n_merge;
                const int n_llm_w = CLIP_ALIGN(pos_w, n_merge) / n_merge;
                const int n_llm_h = CLIP_ALIGN(pos_h, n_merge) / n_merge;
                const int n_grid  = n_llm_w * n_llm_h;
                std::vector<int32_t> idx;
                idx.reserve(dsv41_n_block_tokens(n_llm_w, n_llm_h));
                idx.push_back(n_grid);         // IMAGE_START
                for (int r = 0; r < n_llm_h; r++) {
                    for (int c = 0; c < n_llm_w; c++) {
                        idx.push_back(r * n_llm_w + c);
                    }
                    idx.push_back(n_grid + 2); // IMAGE_NEW_LINE
                }
                idx.push_back(n_grid + 1);     // IMAGE_END
                set_input_i32("layout_idx", idx);
            } break;
"""


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = pathlib.Path(sys.argv[1])
    m = root / "tools" / "mtmd"
    if not (m / "clip.cpp").exists():
        raise SystemExit(f"{MARK} patch: {m / 'clip.cpp'} not found")
    edit(m / "clip-impl.h", [
        ("    PROJECTOR_TYPE_DEEPSEEK4V,\n", "    PROJECTOR_TYPE_DEEPSEEK4V,\n    PROJECTOR_TYPE_DEEPSEEK41V,\n"),
        ("    { PROJECTOR_TYPE_DEEPSEEK4V,        \"deepseek4v\"},\n",
         "    { PROJECTOR_TYPE_DEEPSEEK4V,        \"deepseek4v\"},\n"
         "    { PROJECTOR_TYPE_DEEPSEEK41V,       \"deepseek41v\"},\n"),
        ("// deepseek4v: layout of the LLM token block built from the aligner grid\n",
         "// deepseek41v: [START] ([IMAGE]*n_llm_w [NEWLINE])*n_llm_h [END], ref: num_image_tokens() in image_processor.py\n"
         "static inline int dsv41_n_block_tokens(int n_llm_w, int n_llm_h) {\n"
         "    return n_llm_h * (n_llm_w + 1) + 2;\n"
         "}\n\n"
         "// deepseek4v: layout of the LLM token block built from the aligner grid\n"),
    ])
    edit(m / "models" / "deepseek4v.cpp", [
        ("        ggml_tensor * kernel = ggml_view_3d(ctx0, cur, n_merge, n_merge, cur->ne[2], 0, 0, 0);\n",
         "        // contiguous kernel view: CUDA rejects a zero-stride one and im2col falls back to CPU\n"
         "        const size_t esz = ggml_element_size(cur);\n"
         "        ggml_tensor * kernel = ggml_view_3d(ctx0, cur, n_merge, n_merge, cur->ne[2],\n"
         "                                            n_merge*esz, n_merge*n_merge*esz, 0);\n"),
        ("        // rows n_grid + 0..3, keep in sync with the index computation in set_input\n"
         "        ggml_tensor * sentinels[] = {\n"
         "            model.token_embd_img_start,\n"
         "            model.token_embd_img_end,\n"
         "            model.image_newline,\n"
         "            model.token_embd_img_pad,\n"
         "        };\n"
         "        for (ggml_tensor * tok : sentinels) {\n"
         "            cur = ggml_concat(ctx0, cur, ggml_reshape_2d(ctx0, tok, n_embd_out, 1), 1);\n"
         "        }\n",
         "        // rows n_grid + 0..3, keep in sync with the index computation in set_input (deepseek41v: no pad)\n"
         "        const bool is_v41 = proj_type == PROJECTOR_TYPE_DEEPSEEK41V;\n"
         "        ggml_tensor * sentinels[] = {\n"
         "            model.token_embd_img_start,\n"
         "            model.token_embd_img_end,\n"
         "            model.image_newline,\n"
         "            is_v41 ? nullptr : model.token_embd_img_pad,\n"
         "        };\n"
         "        for (ggml_tensor * tok : sentinels) {\n"
         "            if (tok) {\n"
         "                cur = ggml_concat(ctx0, cur, ggml_reshape_2d(ctx0, tok, n_embd_out, 1), 1);\n"
         "            }\n"
         "        }\n"),
        ("        const int n_out   = dsv4_get_block_layout(n_llm_w, n_llm_h, img.lead_pad).n_out;\n",
         "        const int n_out   = is_v41 ? dsv41_n_block_tokens(n_llm_w, n_llm_h)\n"
         "                                   : dsv4_get_block_layout(n_llm_w, n_llm_h, img.lead_pad).n_out;\n"),
    ])
    edit(m / "clip.cpp", [
        # the graph
        ("        case PROJECTOR_TYPE_DEEPSEEK4V:\n"
         "            {\n"
         "                builder = std::make_unique<clip_graph_deepseek4v>(ctx, img);\n",
         "        case PROJECTOR_TYPE_DEEPSEEK4V:\n"
         "        case PROJECTOR_TYPE_DEEPSEEK41V:\n"
         "            {\n"
         "                builder = std::make_unique<clip_graph_deepseek4v>(ctx, img);\n"),
        # the hyperparameters
        ("                case PROJECTOR_TYPE_GEMMA3:\n"
         "                    {\n"
         "                        // default value (used by all model sizes in gemma 3 family)\n",
         HPARAMS +
         "                case PROJECTOR_TYPE_GEMMA3:\n"
         "                    {\n"
         "                        // default value (used by all model sizes in gemma 3 family)\n"),
        # the tensors (no IMAGE_PAD)
        ("                    model.token_embd_img_pad   = get_tensor(TN_TOK_IMG_PAD);\n"
         "                } break;\n",
         "                    model.token_embd_img_pad   = get_tensor(TN_TOK_IMG_PAD);\n"
         "                } break;\n"
         "            case PROJECTOR_TYPE_DEEPSEEK41V:\n"
         "                {\n"
         "                    model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 1, \"weight\"));\n"
         "                    model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 1, \"bias\"));\n"
         "                    model.mm_2_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, \"weight\"));\n"
         "                    model.mm_2_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, \"bias\"));\n"
         "                    // image_start / image_end / image_newline, written into the output block\n"
         "                    model.image_newline        = get_tensor(TN_IMAGE_NEWLINE);\n"
         "                    model.token_embd_img_start = get_tensor(TN_TOK_IMG_START);\n"
         "                    model.token_embd_img_end   = get_tensor(TN_TOK_IMG_END);\n"
         "                } break;\n"),
        # the output token count
        ("                n_patches = dsv4_get_block_layout(n_llm_w, n_llm_h, img->lead_pad).n_out;\n"
         "            } break;\n",
         "                n_patches = dsv4_get_block_layout(n_llm_w, n_llm_h, img->lead_pad).n_out;\n"
         "            } break;\n"
         "        case PROJECTOR_TYPE_DEEPSEEK41V:\n"
         "            {\n"
         "                const int out_patch_size = params.patch_size * params.n_merge;\n"
         "                const int n_llm_w = CLIP_ALIGN(img->nx(), out_patch_size) / out_patch_size;\n"
         "                const int n_llm_h = CLIP_ALIGN(img->ny(), out_patch_size) / out_patch_size;\n"
         "                n_patches = dsv41_n_block_tokens(n_llm_w, n_llm_h);\n"
         "            } break;\n"),
        # the inputs
        ("                idx.push_back(idx_end);\n"
         "                set_input_i32(\"layout_idx\", idx);\n"
         "            } break;\n",
         "                idx.push_back(idx_end);\n"
         "                set_input_i32(\"layout_idx\", idx);\n"
         "            } break;\n" + SET_INPUT),
        # the output width
        ("        case PROJECTOR_TYPE_DEEPSEEK4V:\n"
         "            return ctx->model.mm_2_w->ne[1];\n",
         "        case PROJECTOR_TYPE_DEEPSEEK4V:\n"
         "        case PROJECTOR_TYPE_DEEPSEEK41V:\n"
         "            return ctx->model.mm_2_w->ne[1];\n"),
    ])
    edit(m / "mtmd-image.h", [
        ("// custom llava-uhd slicing logic for MiniCPM-V\n",
         PREPROC_H.lstrip("\n") + "\n// custom llava-uhd slicing logic for MiniCPM-V\n"),
    ])
    edit(m / "mtmd-image.cpp", [
        ("mtmd_image_preproc_out mtmd_image_preprocessor_deepseekocr::preprocess(const clip_image_u8 & img) const {\n",
         PREPROC_CPP.lstrip("\n") +
         "\nmtmd_image_preproc_out mtmd_image_preprocessor_deepseekocr::preprocess(const clip_image_u8 & img) const {\n"),
    ])
    edit(m / "mtmd.cpp", [
        ("                    image_preproc = std::make_unique<mtmd_image_preprocessor_deepseek4v>(ctx_v);\n"
         "                } break;\n",
         "                    image_preproc = std::make_unique<mtmd_image_preprocessor_deepseek4v>(ctx_v);\n"
         "                } break;\n"
         "            case PROJECTOR_TYPE_DEEPSEEK41V:\n"
         "                {\n"
         "                    // as deepseek4v: the markers come from the encoder, no lead pads\n"
         "                    image_preproc = std::make_unique<mtmd_image_preprocessor_deepseek41v>(ctx_v);\n"
         "                } break;\n"),
    ])
    print(f"llama.cpp at {root}: {MARK} vision added")


if __name__ == "__main__":
    main()
