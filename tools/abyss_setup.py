#!/usr/bin/env python3
"""Abyss - set up DeepSeek V4 Flash / V4.1 Flash 1017 (run through ./setup-deepseek.sh, which makes the .venv first).

    ./setup-deepseek.sh                      everything below; each step is skipped when it is already done
    ./setup-deepseek.sh --quant UD-IQ3_XXS   another quant of unsloth/DeepSeek-V4-Flash-0731-GGUF
    ./setup-deepseek.sh --quant 32G96G       zephel01's V4 0731 GGUFs: 16G64G, 32G64G or 32G96G (the PC size)
    ./setup-deepseek.sh --model v41          DeepSeek V4.1 Flash 1017: zephel01's LDLQ GGUF for a 32 GB GPU + 96 GB RAM
                                             (--quant 132G, the default: speed; --quant 139G: quality); every V4.1 key
                                             below reads images too (NVIDIA, one GPU: unsloth's mmproj, asked)
    ./setup-deepseek.sh --model v41-gsq      DeepSeek V4.1 Flash 1017: ISTA-DASLab's GSQ-RCO IQ2_XXS (249 GB, 138 GB without
                                             the Engram table read from the SSD; --quant IQ1_M / IQ2_XS)
    ./setup-deepseek.sh --model v41-coder    DeepSeek V4.1 Flash 1017: ISTA-DASLab's GSQ-RCO Coder, 192 of 384 experts kept
                                             for code and agents (183 GB, 72 GB without the Engram table)
    ./setup-deepseek.sh --model v41-1214     DeepSeek V4.1 Flash 1214: zephel01's LDLQ GGUF made from DeepSeek's weights
                                             (--quant 132G, the default: speed; --quant 139G: quality; --dspark; BETA)
    ./setup-deepseek.sh --model v41-1214-gsq DeepSeek V4.1 Flash 1214: AtomicChat's GSQ-RCO IQ1_M (231 GB, 121 GB without the
                                             Engram table read from the SSD; --quant IQ2_XXS / IQ2_XS / Q2_K-Fast;
                                             --dspark: Lucebox's 1214 DSpark drafter, BETA)
    ./setup-deepseek.sh --model v41-1214-ista-gsq  DeepSeek V4.1 Flash 1214: ISTA-DASLab's GSQ-RCO IQ1_M (232 GB, 121 GB
                                             without the separate Engram file; --quant IQ1_S / IQ2_XXS; IQ1_S is 104 GB backbone +
                                             the Engram, with Q1_0 experts; --engram mxfp8: the 202.8 GB checkpoint table
                                             instead of the default 110.6 GB IQ4_NL, for every quant)
    ./setup-deepseek.sh --model v41-1214-ud  DeepSeek V4.1 Flash 1214: unsloth's UD-IQ1_M (250 GB, 140 GB without the Engram
                                             table; --quant UD-IQ1_S / UD-IQ2_XXS; --dspark as above, BETA;
                                             --quant list: every set of the repo, --quant <one of them> sets it
                                             up after a check of its tensor types from the headers - unverified)
    ./setup-deepseek.sh --model v41-1214-abl DeepSeek V4.1 Flash 1214 abliterated: orcarouter's Mix-128G (225 GB, 114 GB
                                             without the Engram table; gated - accept the terms first; --dspark, BETA)
    ./setup-deepseek.sh --model v41-1214-gsq-unc  DeepSeek V4.1 Flash 1214 Uncensored: AtomicChat's GSQ-RCO IQ1_M (231 GB; shards
                                             1-3, 111 GB, linked from v41-1214-gsq when there; --quant IQ2_XXS / IQ2_XS /
                                             Q2_K-Fast; --dspark, BETA)
    ./setup-deepseek.sh --model v41-1214-e312  DeepSeek V4.1 Flash 1214 Uncensored E312: genomechan's cut of the IQ2_XXS above to
                                             312 of 384 experts (224 GB, 114 GB without the Engram table, linked from
                                             v41-1214-ista-gsq when there; --dspark, BETA)
    ./setup-deepseek.sh --model v41-1214-gsq-hh  v41-1214-gsq's IQ1_M with huihui-ai's abliterated layers 8-28 (their 5.4 GB
                                             patch; 97 GB more on the disk; --dspark, BETA)
    ./setup-deepseek.sh --model v41-1214-huihui  DeepSeek V4.1 Flash 1214 abliterated: huihui-ai's UD-IQ1_M (250 GB; unsloth's
                                             with layers 8-28 abliterated - shards 4-5 linked from v41-1214-ud's if there;
                                             --quant UD-IQ1_S; --dspark, BETA)
    ./setup-deepseek.sh --model v41-1214-atomic  DeepSeek V4.1 Flash 1214: AtomicChat's Atomic-IQ2_XXS (214 GB, 149 GB
                                             without the Engram table; --quant AD-IQ1_M; --dspark, BETA)
    ./setup-deepseek.sh --model v41-1214-maya    DeepSeek V4.1 Flash 1214: peasantsmith's Maya-XS (278 GB, 117 GB without
                                             the Engram table; --quant Maya-S; --dspark, BETA)
    ./setup-deepseek.sh --model ornith       Ornith-1.5-122B, zephel01's IQ3_XXS-B for a 16 GB GPU + 64 GB RAM
                                             (--quant 24G64G: the IQ4_XS file for a 24-32 GB GPU + 64 GB RAM)
    ./setup-deepseek.sh --model ornith35     Ornith-1.5-35B-A3B, the official Q4_K_M for an 8-16 GB GPU + 32 GB RAM
    ./setup-deepseek.sh --model cyber-tiel-35b  Cyber-Tiel-Coder-35B-A3B (peculiar-ragdoll's security / coding Ornith-35B):
                                             its UD-Q4_K_XL (22.7 GB; --quant UD-IQ3_XXS: 13.6 GB for a 16 GB GPU)
    ./setup-deepseek.sh --model minicpmo55   MiniCPM-o 5.5 (OpenBMB, Qwen3.5-MoE 35B-A3B; text and tools only): its Q4_K_M
                                             (21.2 GB; --quant mix_q3gud_im: 15.5 GB, --quant Q8_0: 36.9 GB)
    ./setup-deepseek.sh --model qwen4-35b    Qwen4-35B-A3B (BETA), unsloth's UD-Q4_K_XL (25.1 GB + the 11.5 GB n-gram table read
                                             from the SSD; ~25 GB of VRAM; --quant UD-IQ2_XXS: 11.9 GB + the table, ~12 GB)
    ./setup-deepseek.sh --model qwen4-35b-ggml  Qwen4-35B-A3B (BETA), ggml-org's Q4_K_M (32.9 GB, 3 shards, the table inside; --quant Q8_0)
    ./setup-deepseek.sh --model dark-frost-35b  Dark-Frost-35B (Blackfrost-AI's Qwen4-35B-A3B derivative, experimental; agree to the
                                             repo's terms on Hugging Face first): UD-IQ4_XS (20.5 GB + the 11.5 GB table; MTP drafts)
    ./setup-deepseek.sh --model langcohesive-35b  Qwen4-35B-A3B-LangCohesive-v3.7 (pentacoxian-dev): Q4_K_M-Pro (36.6 GB, the table inside)
    ./setup-deepseek.sh --model qwen4-35b-gsq  Qwen4-35B-A3B, ISTA-DASLab's GSQ-RCO IQ3_XXS (15.5 GB + the 21.8 GB Q8_0 n-gram
                                             table; --quant IQ2_S: 13.4 GB, IQ3_S: 16.6 GB; MTP drafts)
    ./setup-deepseek.sh --model qwen4-35b-ja  Qwen4-35B-A3B-ja-clean (skillbridge's: answers that stay in Japanese) over
                                             unsloth's UD-Q4_K_XL (13 GB of its shards + qwen4-35b's files; --quant UD-IQ2_XXS)
    ./setup-deepseek.sh --model qwen4-35b-unc  Qwen4-35B-A3B Uncensored (AtomicChat's, refusals edited out by its maker),
                                             its AD-IQ4_XS (22.6 GB + the 12.8 GB n-gram table; --quant AD-IQ3_S / AD-IQ2_XXS /
                                             AD-Q4_K_M: 19.6 / 11.6 / 24.5 GB) with its Repair LoRA merged (--no-repair: without)
    ./setup-deepseek.sh --model agnes31-flash  Agnes-3.1-Flash (Agnes-AI's, Qwen4-35B-A3B's architecture with 48 layers), Numaro's
                                             Q4_K_M (26.0 GB + the 11.5 GB n-gram table, a 32 GB GPU; --quant IQ3_S: 18.8 GB,
                                             24 GB GPU, IQ2_XXS: 11.9 GB, 16 GB GPU, Q4_K_M-zephel01: our own,
                                             38.9 GB with the table, a 32 GB GPU), MTP drafts, images too
    ./setup-deepseek.sh --model agnes31-flash-abl  the same model abliterated: genomechan's GSQ-RCO Q4_K_XL (25.8 GB + the 21.8 GB
                                             n-gram table, a 32 GB GPU; --quant Q3_K_XL: 19.1 GB, 24 GB GPU, IQ2_S:
                                             13.0 GB, 16 GB GPU), MTP drafts, images too
    ./setup-deepseek.sh --model agnes31-pro  Agnes-3.1-Pro (Agnes-AI's, Qwen3.8-Flash-Next's architecture with 56 layers; Qwen
                                             Community License 1.0), by the PC's size: Me-Daniel's 67G (96.7 GB) or
                                             our Q4_K_M (114.3 GB, closer to the original), DFlash 2 drafts, images too
    ./setup-deepseek.sh --model laguna       Laguna-S-2.1 (poolside, 118B-A8B), unsloth's UD-IQ4_XS for a 16-32 GB GPU + 64 GB RAM
    ./setup-deepseek.sh --model inkling2mini  Inkling 2 Mini (Thinking Machines, 128x1.8B looped MoE), unsloth's UD-Q4_K_XL
                                             for a 12-32 GB GPU + 32 GB RAM (--quant UD-IQ3_XXS: the 11.7 GB file for an
                                             8-16 GB GPU; images too: ggml-org's mmproj, asked)
    ./setup-deepseek.sh --model inkling2mini-abl  the same model abliterated, orcarouter's Mix-16G (--quant Mix-12G: the
                                             11.6 GB file) for a 12-24 GB GPU + 32 GB RAM; images too
    ./setup-deepseek.sh --model inkling2mini-3d  the same model fine-tuned for Three.js scenes (ccore's 3D-Coder), its
                                             Q4_K_M (--quant Q8_0: the 27.8 GB file); images too
    ./setup-deepseek.sh --model inkling2mini-gsq  the same model, ISTA-DASLab's GSQ-RCO IQ3_S (11.4 GB) for a 12-16 GB GPU;
                                             images too
    ./setup-deepseek.sh --model inkling2mini-unc  the same model uncensored by AtomicChat, its AD-Q4_K (16.5 GB); images too
    ./setup-deepseek.sh --model inkling2mini-cyber  the same model fine-tuned for security / red-team work (sergiogmn's
                                             Cyber), its IQ4_NL (17.6 GB; --quant AP-Q3_K_XL / Q6_K / Q8_0: 13.6 /
                                             24.7 / 27.8 GB); images too
    ./setup-deepseek.sh --model inkling2mini-unbound  the same model with refusals removed and less looping (nokeepai's
                                             Unbound v3.1), its Q5_K_M (20.1 GB; --quant Q4_K_M: 17.8 GB); images too
    ./setup-deepseek.sh --model inkling2mini-huihui  the same model abliterated by huihui-ai, its IQ4_NL (17.6 GB); images too
    ./setup-deepseek.sh --model inkling2mini-huihui-gsq  the same over ISTA-DASLab's GSQ-RCO IQ3_S (11.4 GB) for a 12-16 GB
                                             GPU; images too
    ./setup-deepseek.sh --model inkling2mini-jp  huihui-ai's abliterated one tuned for Japanese by Aikimi (a test
                                             version), its UD-Q4_K_XL (17.6 GB; --quant UD-Q3_K_XL: 13.6 GB); images too
    ./setup-deepseek.sh --model inkling2mini-dsflash  the same model fine-tuned on DeepSeek V4.1 Flash's reasoning
                                             (Jackrong's DSFlash), its Q4_K_M (17.5 GB; --quant Q6_K: 23.5 GB); images too
    ./setup-deepseek.sh --model inkling2mini-ora  the same, Ora Computing's 2.6bpw (8.4 GB; --quant 2.4bpw: 7.8 GB) for an
                                             8-12 GB GPU; images too
    ./setup-deepseek.sh --model inkling2small  Inkling 2 Small (Thinking Machines, 594B MoE; NVIDIA only, text only),
                                             peasantsmith's IQ2_XXS-mix (150 GB) for a 32 GB GPU + 96-128 GB RAM, the rest
                                             read from the SSD
    ./setup-deepseek.sh --model ling32air   Ling-3.2-air (inclusionAI, 512 experts, KDA + MLA; BETA, images too), bartowski's
                                             Q4_K_M for a 24-32 GB GPU + 64-96 GB RAM
    ./setup-deepseek.sh --model ling33      Ling-3.3-flash (inclusionAI, 564B, 25B active; BETA, NVIDIA only, images too),
                                             Xylolabs' IQ2_M (194.4 GB): a 32 GB GPU; made for 192 GB of RAM, slower with less
    ./setup-deepseek.sh --model qwen38-27b   Qwen3.8-27B (dense), unsloth's UD-Q4_K_XL for an 8 GB+ GPU (FFN partly in RAM under ~20 GB)
    ./setup-deepseek.sh --model orcacyber-nano  OrcaCyber-Nano-1.0 (orcarouter's Qwen3.8-27B for defensive security work):
                                             its Mix-13G (--quant Mix-15.7G: the 15.7 GB file); its own DFlash 2 drafter
                                             and image encoder
    ./setup-deepseek.sh --model orcasaq2-cyber-unc  OrcaSAQ-2-Cyber-27B-Uncensored (orcarouter's Qwen3.8-27B, refusals
                                             removed by its maker): its one 15.7 GB file (text only)
    ./setup-deepseek.sh --model qwen38-27b-cyber  Qwen3.8-27B-Uncensored-Cyber (philbert440's, refusals removed by its
                                             maker): its Q4_K_M (19.0 GB; --quant Q8_0: 28.6 GB) + its NextN file; images too
    ./setup-deepseek.sh --model bonsai27b    Ternary Bonsai 2.5 27B (prism-ml, ternary Qwen3.8-27B, BETA): PTQ1_0 6.2 GB for an 8 GB+ GPU; images too
    ./setup-deepseek.sh --model loyal6gb     Loyal 6GB (LoyalAI, ternary Qwen3.8-27B, BETA): its 6.2 GB file for an 8 GB+ GPU
    ./setup-deepseek.sh --model loyal6gb-chips  Loyal 6GB CHiPS-Abliterated (Kujirachan's, refusals reduced, BETA): the
                                             same-size 6.2 GB file (--quant Q8_0-edits: the edited tensors as Q8_0)
                                             (rewritten once as PTQ1_0) + Qwen3.8-27B's NextN block (unsloth's, 1.4 GB)
    ./setup-deepseek.sh --model qwen35-9b-qsa  Qwen3.5-9B QSA (dense, zephel01's Q4_K_M with a QSA indexer) for an 11 GB+ GPU
    ./setup-deepseek.sh --model ornith-9b-qsa  Ornith-1.5-9B QSA (dense, zephel01's Q4_K_M with a QSA indexer) for an 11 GB+ GPU
    ./setup-deepseek.sh --model mimo-9b     MiMo-V2.6-Distill-Qwen-9B (dense, bartowski's Q4_K_M) for an 11 GB+ GPU
    ./setup-deepseek.sh --model mimo-9b-qsa  MiMo-V2.6-Distill-Qwen-9B QSA (zephel01's Q4_K_M with Qwen3.5-9B QSA's indexer) for an 11 GB+ GPU (128K: 12 GB)
    ./setup-deepseek.sh --model cyber-ornith-9b  Cyber-Ornith-1.5-9B-OBLITERATED (security work, refusals removed by its
                                             maker): mradermacher's i1-Q4_K_M (5.6 GB; --quant i1-Q6_K) for an 11 GB+ GPU
    ./setup-deepseek.sh --model sensenova-loop-9b  SenseNova-Loop-9B (looped dense, guideboardlabs' Q4_K_M) for a 10 GB+ GPU;
                                             images too (sensenova's mmproj, asked)
    ./setup-deepseek.sh --model qwen35       Qwen3.5-122B-A10B, zephel01's IQ3_XXS-B2 for a 16 GB GPU + 64 GB RAM
    ./setup-deepseek.sh --model qwen38       Qwen3.8-Flash-Next, zephel01's GGUFs: --quant 12G32G (12 GB GPU + 32 GB RAM),
                                             16G64G (the default) or 24G64G
    ./setup-deepseek.sh --model glm          GLM-5.3-Flash, zephel01's GGUFs: --quant 32G96G (the default) or 32G128G
    ./setup-deepseek.sh --model hydra        Hydra-1-Flash (Perplexity's RL fine-tune of GLM-5.3-Flash), zephel01's IQ2_XXS 32G96G (beta)
    ./setup-deepseek.sh --model nemochonk-flash  NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash; BETA, NVIDIA only,
                                             images too): Xylolabs' GSQ-RCO IQ2_XXS (124.7 GB; a 32 GB GPU + 96 GB RAM or
                                             more; decode 51-56 tok/s on an RTX 5090; --quant IQ2_XS: 138 GB, not measured)
    ./setup-deepseek.sh --model glm54            GLM-5.4 (754B; BETA, NVIDIA only, text only): AtomicChat's GSQ-RCO IQ1_M,
                                               185 GB; slow under 192 GB of RAM (--model glm54-unc: their uncensored one)
    ./setup-deepseek.sh --model nemochonk-nano  NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano; BETA, NVIDIA only, images
                                             too, a 131,072-token context in this version; Mistral 5 Ecosystem Open-Weight
                                             License; tested: --model nemochonk-nano-ud below, -lms and -ggml --quant
                                             MXFP4; the others load but are not fully measured): AtomicChat's
                                             IQ2_XXS (28.9 GB, all in VRAM on a 32 GB GPU; --quant Q4_K_M: 59.1 GB,
                                             a 24-32 GB GPU + 64 GB RAM)
    ./setup-deepseek.sh --model nemochonk-nano-unc  the same uncensored by AtomicChat (refusals edited out by its maker):
                                             its IQ2_XXS (28.9 GB; --quant Q4_K_M: 59.1 GB)
    ./setup-deepseek.sh --model nemochonk-nano-chips  the same with refusals reduced (Kujirachan's CHiPS-Abliterated:
                                             unsloth's files with 62 tensors rewritten): UD-Q4_K_XL (53.4 GB); --quant
                                             UD-Q8_K_XL (58.0), UD-Q3_K_XL (49.9), UD-IQ3_XXS (41.4), UD-Q2_K_XL (38.3),
                                             UD-IQ2_XXS (26.8 GB)
    ./setup-deepseek.sh --model nemochonk-nano-ggml  the same, ggml-org's IQ2_M (37.0 GB, a 32 GB GPU + 32 GB RAM;
                                             --quant MXFP4: 59.9 GB, BF16 + Mistral's own MXFP4 experts, the
                                             reference file; a 32 GB GPU + 64 GB RAM; measured, decode ~117 tok/s)
    ./setup-deepseek.sh --model nemochonk-nano-lms  the same, lmstudio-community's MXFP4_MOE (55.2 GB, the experts in
                                             Mistral's own MXFP4, the rest Q8_0; a 24-32 GB GPU + 64 GB RAM;
                                             measured, as fast as -ud)
    ./setup-deepseek.sh --model nemochonk-nano-ud  the same, unsloth's UD-Q4_K_XL (53.4 GB, 2 shards: the experts in
                                             Mistral's own MXFP4, the rest Q8_0; a 24-32 GB GPU + 64 GB RAM) - the
                                             measured file closest to the original
    ./setup-deepseek.sh --model nemochonk-nano-q6  the same, zephel01's Q6_K-MXFP4 (54.2 GB, 2 shards: Mistral's
                                             MXFP4 experts, the rest Q6_K; a 24-32 GB GPU + 64 GB RAM) - the
                                             recommended file: ~10% faster than -ud (171-173 tok/s on an RTX 5090),
                                             KL 0.0028 (-ud 0.0014; v1.3.287: remade with an imatrix)
    ./setup-deepseek.sh --model nemochonk-nano-q4  the same, zephel01's Q4_K-MXFP4 (53.4 GB, the rest Q4_K): ~6%
                                             faster than -q6 (180-184 tok/s), KL 0.0154 - further from the original.
                                             Images on every key: unsloth's mmproj (3.4 GB)
    ./setup-deepseek.sh --model memt-flash   MemT-1.0-Flash (MemTensor, DeepSeek V4 Flash 0731 with a native memory; BETA,
                                             NVIDIA only): zephel01's 9.3 GB overlay over the v4 --quant 32G96G (L97)
                                             shards, which it sets up too (kept when already there), for a 32 GB GPU +
                                             96 GB RAM
    ./setup-deepseek.sh --model memt-nano    MemT-1.0-Nano (MemTensor, Qwen3.6-35B-A3B with a native memory; BETA, NVIDIA
                                             only): zephel01's Q4_K_M (22.1 GB) for an 8-32 GB GPU (the experts that do not fit
                                             go to RAM) + 32 GB RAM or more
    ./setup-deepseek.sh --model hy4          Hy4-flash (Tencent, Engram n-gram table; BETA, NVIDIA only; images too):
                                             zephel01's 32G96G (92.9 GB, Q3_K / IQ2_XXS experts) for a 32 GB GPU + 96 GB RAM
    ./setup-deepseek.sh --model hy41         Hy4.1-flash (Hy4-flash's successor, the same architecture; BETA, NVIDIA
                                             only; images too): Xylolabs' IQ2_M (91.9 GB) for a 32 GB GPU + 96 GB RAM
    ./setup-deepseek.sh --model hy41-gsq     Hy4.1-flash GSQ-RCO: ISTA-DASLab's IQ2_S (54.1 GB; --quant IQ2_XXS, Q2_K_XL,
                                             Q3_K_S) + their Engram table (126.7 GB, read from the SSD; one file for all
                                             four; BETA, NVIDIA only; images too) for a 32 GB GPU + 64 GB RAM or more
    ./setup-deepseek.sh --model hy41-abl     Hy4.1-flash abliterated: orcarouter's Mix-128G (137.9 GB, 93 GB without the
                                             Engram table; gated - accept the terms first; BETA, NVIDIA only) for a
                                             32 GB GPU + 96 GB RAM or more
    ./setup-deepseek.sh --model xing41       Xing4.1-Preview (XingChen-AGI, MLA + DSA indexer; BETA, NVIDIA only, text
                                             only): zephel01's 32G96G (~92 GB, IQ2_XS experts) for a 32 GB GPU + 96 GB RAM
    ./setup-deepseek.sh --model xing41-flash Xing4.1-Flash (its successor, IndexShare; BETA, NVIDIA only, text only):
                                             zephel01's 32G96G (91 GB, IQ2_XS experts: speed) or 32G128G (117 GB,
                                             IQ3_XXS experts: quality), the one that suits the PC's RAM
    ./setup-deepseek.sh --model raon         Raon-1 mini (KRAFTON; BETA, NVIDIA only, text only): KRAFTON's Q4_K_M (19.7 GB)
                                             for an 8-32 GB GPU (the experts that do not fit go to RAM) + 32 GB RAM or more
    ./setup-deepseek.sh --model hymt3        Hy-MT3-30B-A3B (Tencent's translation model; BETA, NVIDIA only, text only):
                                             Tencent's Q4_K_M (19.5 GB, default) or Q8_0 (32.8 GB) for an 8-32 GB GPU (the
                                             experts that do not fit go to RAM) + 32 GB RAM or more
    ./setup-deepseek.sh --model giga4        GigaChat4-37B-A4B (ai-sage; BETA, NVIDIA only, text only; license: noncommercial
                                             use by individuals): ai-sage's Q4_K_M (23.3 GB) for an 8-32 GB GPU (the experts
                                             that do not fit go to RAM) + 32 GB RAM or more
    ./setup-deepseek.sh --model gemma4       Gemma 4 26B-A4B (Google; BETA, NVIDIA only, images too): unsloth's UD-Q4_K_XL
                                             (17.0 GB, default) for an 8-24 GB GPU (the experts that do not fit go to RAM)
                                             + 32 GB RAM or more; --quant Q8_0 (26.9 GB) or another UD quant of the repo
    ./setup-deepseek.sh --model muse-glimmer Muse-Glimmer-1.5-30B (Meta, dense; BETA, NVIDIA only, images too): unsloth's
                                             UD-Q4_K_XL (15.7 GB, default) for a 16-32 GB GPU (the FFN rows that do not
                                             fit go to RAM) + 32 GB RAM or more; --quant Q8_0 (29.6 GB)
    ./setup-deepseek.sh --model muse-glimmer-meta  the same, Meta's own GGUF: INT4-Q4_K (15.7 GB; its INT4 weights
                                             stored as Q4_K), images with its own mmproj (1.66 GB), --dflash its INT4
                                             drafter (1.88 GB); Apache-2.0 and Meta's use policy (USAGE_POLICY.md)
    ./setup-deepseek.sh --model muse-glimmer-unc  the same uncensored by AtomicChat (refusals edited out by its maker):
                                             its Q4_K_M (16.9 GB; --quant IQ4_XS: 15.2 GB); images too
    ./setup-deepseek.sh --model muse-glimmer-chips  the same with refusals reduced (Kujirachan's CHiPS-Abliterated:
                                             unsloth's UD-Q4_K_XL with 13 tensors rewritten, 15.7 GB); images too
    ./setup-deepseek.sh --model muse-glimmer-abl  the same abliterated by orcarouter (refusals removed by its maker;
                                             gated - accept the terms first): its Mix-18G (18.0 GB; --quant Mix-12G:
                                             12.0 GB, long reasoning and math clearly weaker); images with its own
                                             mmproj (Q8_0, 2.06 GB); Apache-2.0 and Meta's use policy (USAGE_POLICY.md)
    ./setup-deepseek.sh --model muse-glimmer-gsq  the same, ISTA-DASLab's GSQ-RCO IQ3_XXS (12.6 GB, ~10 GB on the GPU:
                                             a 12-16 GB GPU; --quant IQ2_XS 11.0 GB, IQ2_S 11.8 GB, IQ3_S 13.4 GB);
                                             images too
    ./setup-deepseek.sh --model muse-glimmer-ora  the same, Ora Computing's 3.1bpw (10.7 GB: a 12-16 GB GPU; --quant
                                             2.5bpw 8.9 GB); images too
    ./setup-deepseek.sh --model muse-glimmer-huihui  the same abliterated by huihui-ai (refusals removed by its maker):
                                             unsloth's UD-Q4_K_XL with 104 tensors rewritten (15.7 GB; --quant Q8_0
                                             29.6 GB); images too
    ./setup-deepseek.sh --model muse-glimmer-heretic  the same abliterated by synthetic0x (Heretic; refusals removed
                                             by its maker): its Q4_K_M (16.9 GB; --quant IQ4_XS: 15.2 GB); images too
    ./setup-deepseek.sh --model muse-glimmer-lucid  the same abliterated by mrfakename (with Lucid; refusals removed by
                                             its maker): its INT4-Q4_K (15.7 GB: Meta's INT4 file with the edit;
                                             --quant Q4_K_M: 16.9 GB); images too
    ./setup-deepseek.sh --model llmjp42-8b   llm-jp-4.2-8b-thinking (LLM-jp / NII, Japanese and English, dense; BETA,
                                             NVIDIA only, text only): its makers' Q4_K_M (5.5 GB) for an 8-32 GB GPU;
                                             --quant BF16 (17.2 GB, a 24-32 GB GPU)
    ./setup-deepseek.sh --model cascade3     Nemotron-Labs Cascade-3-30B-A3B (NVIDIA, Mamba-2 + attention + MoE; BETA,
                                             NVIDIA only, text only; OpenMDW-1.1): zephel01's IQ4_NL (18.9 GB, default)
                                             or --quant Q4_0 (18.9 GB) / Q5_0 (22.6 GB), the whole file in VRAM: a
                                             24-32 GB GPU (Q5_0: 32 GB)
    ./setup-deepseek.sh --model ernie55      ERNIE-5.5-Flash-Preview (Baidu; BETA, NVIDIA only, text only): Xylolabs'
                                             IQ2_XXS (5 parts, 82.84 GB) for a 24-32 GB GPU + 64 GB RAM or more; the
                                             prompt is read a token at a time in this version (~20 tok/s)
    ./setup-deepseek.sh --tools-only         only (re)create the Abyss-tools folder
    (no --quant: the PC-size file that suits this PC's VRAM + RAM is proposed - qwen38, glm, ornith; v4 keeps
     UD-Q2_K_XL and names zephel01's file for this size)
    ./setup-deepseek.sh --dspark             also DeepSeek's DSpark drafter (6.9 GB): faster answers (--no-dspark: off)
    ./setup-deepseek.sh --model qwen38 --dflash   also the DFlash 2 drafter (0.65 GB): faster code (--no-dflash: off)
    ./setup-deepseek.sh --model qwen38-27b   sets up Qwen3.8-27B's DFlash 2 drafter (1.14 GB) too where it fits in VRAM
                                             (a 24 GB+ GPU at UD-Q4_K_XL): faster code / reasoning (--no-dflash: off)
    ./setup-deepseek.sh --model qwen4-35b    sets up RadixArk's DFlash 2 drafter (0.79 GB) too where it fits in VRAM
                                             (NVIDIA, or an AMD card with its own VRAM): code +19-61%, Japanese about
                                             even (--no-dflash: off)

What it does:

  1. checks the PC: an NVIDIA GPU, nvcc, RAM
  2. Python packages into .venv; llama.cpp's source at the pinned commit (third_party/llama.cpp) - for the GPU
     engine's prompt MMQ kernels, which still compile ggml-cuda's sources, and for images (llama.cpp's mtmd)
  3. compiles the engine (build/abyss) for the GPU - arch 120a on RTX 50, whose MXFP4 kernels need it
  4. the model: unsloth's DeepSeek-V4-Flash-0731-GGUF quant into <data>/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/<quant>
     (--model v41: zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF, 132G or 139G)
     (--model memt-flash: L97's 3 shards into v4's 32G96G folder, the overlay's shard 1 into its own, and L97's
     shards linked beside it as shards 2-4 - a hard link or a copy where symlinks are not allowed)
     (asks first, or --download-model), every file checked against Hugging Face's SHA-256
  5. the pack next to the shards (tools/iq_pack.py --compat-bf16)
  6. the run config abyss-<name>.json and the start script run-abyss-<name>.sh in the Abyss folder
  7. the DSpark drafter (V4 only; asked when the config is new, or --dspark): bleysg's GGUF of DeepSeek's block drafter into
     <data>/models/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF, its path in the config's env (STRATA_DS4_DSPARK)
     (inkling2mini and its derivatives: unsloth's dspark-Inkling-2-Mini-Q8_0.gguf, not downloaded - when it is on
     disk the engine finds and keeps it if the experts fit beside it; --no-dspark: STRATA_INK_DSPARK=0 in the env)
  8. the Abyss-tools folder (abyss.sh start / stop / status / update / log / models) from ops/abyss-tools/

The data folder defaults to Abyss-data beside Abyss, the tools folder to Abyss-tools beside it.  The helpers (the PC
checks, pip, llama.cpp's source, resumable downloads) are setup.py's, inherited from Maya and Strata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WIN = os.name == "nt"
sys.path.insert(0, str(ROOT))
import setup as S  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
import prebuilt as P  # noqa: E402  the prebuilt CUDA engine (no toolkit / compiler needed)
import hf_quants as H  # noqa: E402  every quant of a repo ("any_quant" entries): the file list, the headers' types

REPO = "unsloth/DeepSeek-V4-Flash-0731-GGUF"
# Qwen3.8-27B UD-Q4_K_XL, the whole file in VRAM: the GPU size (GB, as the card reports it) each context needs.  RTX 5090
# with VRAM held back (2026-11-12): the engine takes 19.0 GB at 8K, 20.7 at 32K, 22.8 at 64K, ~27.7 at 128K (F16 KV,
# NextN drafter, a 4K prompt); short of that it stops at the start, or at the first prompt (20 GB free, 32K).  ~1 GB
# left for the desktop and the driver: a 24 GB card gets 32K (64K ran with nothing else on it), a 32 GB one 128K
DENSE27_VRAM = {8192: 21.0, 32768: 23.5, 65536: 26.0, 131072: 30.0, 262144: 40.0}   # (256K: +8.7 GB of caches, estimated)
# a smaller GPU (2026-11-12, v1.3.139): the engine keeps the FFN rows that do not fit in pinned RAM and computes them on
# the CPU; the GPU then needs the rest of the file, the caches and two staging buffers - the table less the FFN (9.9 GB)
# plus 0.4 GB (RTX 5090 capped: 8K started at 9.0 GB with no FFN in VRAM; 12 GB 27 tok/s, 16 GB 65, 20 GB all in VRAM)
DENSE27_FFN_GB = 9.5
# an 8 GB card (v1.3.142): the engine also keeps the head's last rows on the CPU and loads its kernels lazily - 8K
# only (RTX 5090 capped to 8 GB, 8K, the drafter: peak 7.8 GB, 15.7 tok/s; llama.cpp 8.0) with nothing else on the GPU
DENSE27_SMALL = (7.5, 8192)   # (the GPU size it takes as reported, the context it gets)
DENSE27_RAM_GB = 32   # (up to 10 GB of FFN pinned + the 6 GB headroom + the server)
# every file of unsloth/Qwen3.8-27B-GGUF the engine runs (2026-11-14): its size in GB and whether it carries the NextN
# draft block - the UD-IQ1 / UD-IQ2 files do not, and the setup fetches unsloth's separate one (MTP/, 1.4 GB) for them.
# The VRAM a context needs moves with the file's size (the table above is UD-Q4_K_XL's), the FFN part with its share
DENSE27_QUANTS = {
    "UD-IQ1_S": (6.19, False), "UD-IQ1_M": (6.73, False), "UD-IQ2_XXS": (7.21, False), "UD-IQ2_XS": (7.63, False),
    "UD-IQ2_S": (8.42, False), "UD-Q2_K_XL": (9.95, True), "UD-IQ3_XXS": (10.93, True), "UD-IQ3_S": (12.04, True),
    "UD-Q3_K_XL": (13.15, True), "UD-IQ4_XS": (14.35, True), "UD-Q4_K_S": (15.36, True), "Q4_0": (16.06, True),
    "UD-Q4_K_M": (16.56, True), "Q4_1": (17.54, True), "UD-Q4_K_XL": (17.66, True), "UD-Q5_K_S": (18.76, True),
    "UD-Q5_K_M": (19.87, True), "UD-Q5_K_XL": (20.98, True), "UD-Q6_K": (21.98, True), "UD-Q6_K_M": (23.09, True),
    "UD-Q6_K_L": (24.18, True), "UD-Q6_K_XL": (25.30, True), "UD-Q8_K_L": (28.05, True), "Q8_0": (29.05, True),
    "UD-Q8_K_XL": (31.46, True), "BF16": (54.66, True)}
# the files the PC-size proposal picks among (the largest that holds an 8K context all in VRAM)
DENSE27_PICKS = ("UD-IQ2_XXS", "UD-IQ3_XXS", "UD-Q4_K_XL", "UD-Q6_K", "Q8_0")
# unsloth's separate NextN block for the files without one, and the image encoder's weights (Qwen3.8-27B reads images)
DENSE27_MTP = "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"
DENSE27_MMPROJ = "mmproj-F16.gguf"
# orcarouter's OrcaCyber-Nano-1.0 (Qwen3.8-27B for defensive security work, license "other" (qwen), gated "auto": the
# setup sends the Hugging Face token): two files with their own NextN block (blk.64), its own DFlash 2 drafter and its
# own image encoder, all at the repo's top level, pinned to the commit measured (2026-12-01)
ORCANANO_REPO = "orcarouter/OrcaCyber-Nano-1.0"
ORCANANO_REV = "eeb942a4ca8d50d6ba4d55f5e952cbf343b5ba69"
ORCANANO_MMPROJ = ("mmproj-OrcaCyber-Nano-1.0-AI-Defense-F16.gguf", 927606848,
                   "f854eb8f1e4fdd133a7375b9aa78792548e561f6d8b95da7660e91db56f85382")
# its DFlash 2 drafter in place of z-lab's (RTX 5090, Mix-13G, 32K, code: 177.3 -> 193.2 tok/s, the same output; VRAM
# 19.4 -> 21.8 GB)
ORCANANO_DFLASH = {"repo": ORCANANO_REPO, "rev": ORCANANO_REV, "gb": 2.4,
                   "file": ("OrcaCyber-Nano-1.0-AI-Defense-DFlash2-Q8_0.gguf", 2056414112,
                            "1336ac755846f9be77abb9cca4de99f98bed05e98485cfa46affc4b789ab7f52"),
                   "note": ("orcarouter's DFlash 2 drafter for OrcaCyber-Nano proposes tokens beside the NextN block (the "
                            "answers are still the model's own): code +9% on an RTX 5090; ~2.4 GB of VRAM (--no-dflash: off)")}
# philbert440's Qwen3.8-27B-Uncensored-Cyber's own image encoder (its repo's BF16 mmproj at the pinned commit: the same
# tensors as unsloth's Qwen3.8-27B mmproj-BF16, checked 2026-12-19)
Q27CYBER_MMPROJ = ("mmproj-Qwen3.8-27B-Uncensored-Cyber-BF16.gguf", 931146272,
                   "560b365631576403a0a8be887ddeb0109309148cbc60785355da07d6dd17b4cb")
ORCA27 = ("orcacyber-nano", "orcasaq2-cyber-unc", "qwen38-27b-cyber")   # (Qwen3.8-27B derivatives: its tables, steps 7-9 as its own)
LING32_MMPROJ = "mmproj-Ling-3.2-air-f16.gguf"   # (bartowski's repo, top level: 0.87 GB, the vision tower + projector)
# Inkling 2 Mini's image encoder: ggml-org's BF16 mmproj (the vision tower + projector, 0.64 GB), pinned to the commit
# the encoder was checked against (abyss-vision's inkling2v; 2026-11-30, the IQ4_NL's commit); every quant of the Mini
# (unsloth's, ggml-org's) takes the same file, kept once in the repo's own folder
INK2M_MMPROJ = {"repo": "ggml-org/Inkling-2-Mini-GGUF", "revision": "0bdc580634ceac4c4d921f452777bf44228de9af",
                "file": ("mmproj-Inkling-2-Mini-BF16.gguf", 641805984,
                         "e914997fe07fb2066bfdce855ec7275c15bc2b624e5423149f1027839593d9cb")}
# Qwen4-35B-A3B's image encoder: unsloth's BF16 mmproj (the 27-block tower + the merger, 0.90 GB; projector type
# qwen3vl_merger, abyss-vision's ling3vl blocks with v.post_ln), pinned to the commit abyss-vision was checked against
# (tools/vision/qwen4v_ref.py, 2026-12-09); every Qwen4 GGUF set up here (unsloth's, ggml-org's, the derivatives) takes
# the same file, kept once in unsloth's folder
QWEN4_MMPROJ = {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "revision": "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
                "file": ("mmproj-BF16.gguf", 902822144,
                         "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e")}
# Agnes-3.1-Flash's own encoder (the same tower and merger layout, fine-tuned weights): the GGUFs' repo's BF16 mmproj
AGNES31_MMPROJ = {"repo": "Numaro/Agnes-3.1-Flash-NumaroQ-GGUF", "revision": "b015afcf227d2dc5e9b983dce5b93298d2ceee0b",
                  "file": ("mmproj-Agnes-3.1-Flash-BF16.gguf", 902822272,
                           "cc8a5ae760683e7bcf88de9d56a66d7d175f97f44c793dc60ee1af0a4603ad95")}
# ... and the abliterated one's own (its repo's file: the same size, other bytes)
AGNES31_ABL_MMPROJ = {"repo": "genomechan/Agnes-3.1-Flash-abliterated-GSQ-RCO-GGUF",
                      "revision": "f35c264b698ca1b29cfe6dea433b4331cad684d8",
                      "file": ("mmproj-Agnes-3.1-Flash-BF16.gguf", 902822272,
                               "3dbdacfda7a24da1cc243c9c4f1a044f8914fdaccca1973498390dd0d0c50f00")}
# Inkling 2 Mini and the derivatives set up as it is (the RAM note, the DSpark drafter); all but the abliterated one take
# the image encoder above (each derivative's own mmproj is the original projector)
INK2M_KEYS = ("inkling2mini", "inkling2mini-abl", "inkling2mini-3d", "inkling2mini-gsq", "inkling2mini-unc",
              "inkling2mini-cyber", "inkling2mini-unbound", "inkling2mini-huihui", "inkling2mini-huihui-gsq",
              "inkling2mini-ora", "inkling2mini-jp", "inkling2mini-dsflash")
INK2M_IMAGES = INK2M_KEYS   # (the abliterated one too: its repo has no mmproj, the original's reads its pictures)
# the Qwen3.5 / 3.8 MoE models' image encoders (projector type qwen3vl_merger: Qwen4's tower and merger, the merger's
# width the model's) for abyss-vision, each pinned to the commit checked (2026-12-19: abyss-vision vs llama.cpp's
# mtmd and the float64 reference, tools/vision/qwen4v_ref.py), kept once in the repo's folder.  Ornith-1.5-35B-A3B's
# and Cyber-Tiel-Coder's hold the same tensors; Qwen3.8-Flash-Next's is ISTA-DASLab's too (zephel01's repos have none)
QWEN35_MMPROJ = {
    # Agnes-3.1-Pro's own encoder (Flash-Next's tower layout, fine-tuned weights)
    "agnes31-pro": {"repo": "Me-Daniel/Agnes-3.1-Pro-GGUF", "revision": "6df1153d753445f1e280a67f664dd8599cfd0c29",
                    "file": ("mmproj-Agnes-3.1-Pro-BF16.gguf", 907542944,
                             "62ae3ba50b8dd838c2c5953fc6d078d8cfe59b4b3f72e07d889ab42f5552ee30")},
    "qwen38": {"repo": "unsloth/Qwen3.8-Flash-Next-GGUF", "revision": "f5d175de2cf7f720d45d6064019a81fcf056e986",
               "file": ("mmproj-BF16.gguf", 907542944,
                        "2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355")},
    "qwen35": {"repo": "unsloth/Qwen3.5-122B-A10B-GGUF", "revision": "51eab4d59d53f573fb9206cb3ce613f1d0aa392b",
               "file": ("mmproj-BF16.gguf", 912263904,
                        "c4f22a6b5101ac85930029e0eec321bfaa4c0b16851f569759d3bac3fa31c744")},
    "ornith35": {"repo": "ornith-ai/Ornith-1.5-35B-A3B-GGUF", "revision": "12393612fd4f730ff5aadc23e9b8f9648aa49ceb",
                 "file": ("mmproj-Ornith-1.5-35B-BF16.gguf", 902822240,
                          "1921a36a85aee56cd2abd27f46701802c9d85a33474792e600df6c3b282a135d")},
    "cyber-tiel-35b": {"repo": "peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP",
                       "revision": "04b28a94b55965c0124c87c4096e141017116338",
                       "file": ("mmproj-BF16.gguf", 902822016,
                                "d9ce31026d1cb1f3f8d5152e2e2a014d9d2b302b6c93a7dc07bb0a0487f52837")},
    # SenseNova-Loop-9B (v1.3.277): sensenova's own F16 mmproj (guideboardlabs' repo has none), the same qwen3vl_merger
    # layout at the model's width (4096); checked against the float64 reference and through the server on the loop path
    "sensenova-loop-9b": {"repo": "sensenova/SenseNova-Loop-9B-GGUF",
                          "revision": "921744aac9f0f2d4b55908b2e06def8056236867",
                          "file": ("mmproj-SenseNova-Loop-9B-F16.gguf", 918165984,
                                   "1bb6afd085020f555b3dca73b6d2139f3a7b28455228b0f07285d0f0ebc61481")}}
# Ternary Bonsai 2.5 27B (prism-ml, Apache-2.0; BETA): Qwen3.8-27B with ternary weights (one FP16 scale a 128) in a
# blockwise Hadamard basis (prism.hadamard.* in the GGUF: the engine rotates the activations, prism_path.cu).  Two files
# at the repo's top level: PTQ1_0 (6.23 GB, with the MTP block blk.64) and Q2_0 (7.67 GB, the same weights, no MTP).
# The GPU size each context needs, PTQ1_0, MTP on, 4K prompt (bench/bonsai/vram.txt, 2026-11-25, RTX 5090 capped:
# a cap short of it puts rows of 52 layers on the CPU, 4K prompt then 30.5 tok/s at 32K / 9 GB, 64.8 at 64K / 11 GB):
# at 8 / 9.5 / 11.75 / 16 GB for 8K / 32K / 64K / 128K only one layer's last 1,024 rows are on the CPU - decode 178.6
# (8K, median of 3) / 179.4 / 186.9 / 186.4 tok/s (one run each; bench/bonsai/vram2.txt), against 185.3 uncapped
BONSAI27_VRAM = {8192: 8.0, 32768: 9.5, 65536: 12.0, 131072: 16.0}
BONSAI27_QUANTS = {"PTQ1_0": (6.23, True), "Q2_0": (7.67, True)}   # (Q2_0 has no draft block: the engine runs without)
BONSAI27_FFN_GB = 3.7   # (64 layers x 3 x 5120 x 17408 trits at 28 bytes a 128)
# its image encoder: the repo's BF16 mmproj (unquantized; the same tensors as unsloth's Qwen3.8-27B mmproj-BF16,
# checked 2026-12-19), pinned to the repo's commit of that day (the model's own files are taken from main); strata-vision
# reads the vocabulary from a copy of the GGUF's header (llama.cpp does not know the PTQ1_0 / Q2_0 types: vocab_gguf)
BONSAI27_MMPROJ = ("Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf", 931145856,
                   "e287342d92332fa3577ed1d42e921dac9370c08da58ba9337fa450f6cc76cfd7")
BONSAI27_MMPROJ_REV = "28a7093cc25bc151cc2b284c5570f12ce343fdcf"
# Loyal 6GB (LoyalAI, Apache-2.0, a first checkpoint; BETA): Qwen3.8-27B with ternary weights in a blockwise Hadamard
# basis as Ternary Bonsai, but in TQ1_0 blocks (setup rewrites them as PTQ1_0 once: tools/tq1_repack.py, lossless,
# 6.16 -> 6.35 GB), sign_mode explicit-post (the signs after the transform), a plain Q3_K head and Q2_K embedding.  One
# file at the repo's top level, pinned.  Its header names a NextN layer (block_count 65) but the file holds none: the
# engine drafts with Qwen3.8-27B's NextN block (unsloth's MTP/ file, 1.37 GB, 254 MB of it in VRAM) - RTX 5090, 4K
# prompt + 512, median of 3: decode 144.1 tok/s (66% accepted) against 120.9 without it
LOYAL6_REV = "0508997ee518ecf7372cddf59200c83a694ab27f"
LOYAL6_FILE = ("loyal-6gb.gguf", 6163839520, "fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079")
LOYAL6_CHIPS_REV = "69fc5ea82026bcd211b42d9d2c97cc979a1b9c2c"
LOYAL6_CHIPS_FILES = (("loyal-6gb-CHiPS-Abliterated.gguf", 6163839520,
                       "29d7703ed9cdf4e2a8bafc42e838972a6fe6179dbdcacd0dfdad39c1af8092cf"),
                      ("loyal-6gb-CHiPS-Abliterated-Q8_0-edits.gguf", 6373677600,
                       "469463b8e0bbce1fa9b5f126594153bc3bd665b64dd4eec9eb37c4953468744d"))
LOYAL6_MTP = ("unsloth/Qwen3.8-27B-GGUF", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 1369590656,
              "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e")
# The GPU size each context needs, with the borrowed NextN block, 4K prompt + 512 (2026-12-17, RTX 5090 capped, one run
# each): at 8 / 9.5 / 12 / 16 GB for 8K / 32K / 64K / 128K only one layer's last 1,024-2,048 FFN rows are on the CPU -
# decode 149.9 / 149.4 / 149.8 / 149.5 tok/s (Ternary Bonsai's table holds)
LOYAL6_VRAM = {8192: 8.0, 32768: 9.5, 65536: 12.0, 131072: 16.0}
# Qwen3.5-9B QSA (zephel01's, BETA, v1.3.162): the GPU size each context needs.  Measured on an RTX 5090, Q4_K_M, MTP
# drafts on (bench/train9b/results.md, 2026-11-17): with no cap the engine peaks at 11.17 / 12.40 / 14.86 GB at 32K / 64K /
# 128K, 4 GB of it the prompt path's buffer, which it sizes from the free VRAM; capped with STRATA_GLM_VRAM_GB=15 a 128K
# context peaks at 11.65 GB, capped at 11 GB at 10.68 GB (0.77 GB of the FFN in RAM), at the same speed (decode 245
# tok/s).  So the table is that 11 GB cap, for every context up to 128K; longer ones are not measured.  Q8_0 is not
# measured for memory: it is taken to need its file size more (+4.0 GB, as dense_shift does for any other file)
QSA9_VRAM = {131072: 11.0}
QSA9_QUANTS = {"Q4_K_M": (5.85, True), "Q8_0": (9.86, True)}   # (GB; each file carries its NextN block, blk.32)
# Ornith-1.5-9B QSA ("ornith-9b-qsa") has the same shapes, indexer layout and uncapped peaks (GPU 11.17 / 12.40 / 14.86 GB at
# 32K / 64K / 128K) as Qwen3.5-9B QSA, so it uses QSA9_VRAM / gpu_min 11 from Qwen3.5-9B QSA's capped run (a VRAM cap was not
# measured on Ornith itself).  Files: Q4_K_M 5,853,504,192 bytes, Q8_0 9,859,474,112 bytes
# MiMo-V2.6-Distill-Qwen-9B ("mimo-9b", v1.3.168): Xiaomi's SFT of Qwen3.5-9B (MIT), bartowski's GGUFs.  Same shapes as
# Qwen3.5-9B, no NextN block in the files.  Measured on an RTX 5090, Q4_K_M, no cap (bench/mimo9b/results.md,
# 2026-11-17): GPU peaks 11.17 / 14.27 GB at 32K / 128K (15.11 GB at 128K with the borrowed draft block) - the same
# as Qwen3.5-9B's (11.33 GB at 32K), so the table is QSA9_VRAM (Qwen3.5-9B's 11 GB cap at 128K; a cap was not measured
# on MiMo itself).  Q8_0 is not measured: dense_shift adds its size.  Files: Q4_K_M 5,841,049,120 bytes, Q8_0
# 9,545,979,424 bytes
MIMO9_QUANTS = {"Q4_K_M": (5.84, True), "Q8_0": (9.55, True)}
# the draft block: Qwen3.5-9B's own NextN block (blk.32 of Qwen's Q4_K_M, 0.16 GB, Apache-2.0) drafts for MiMo with 76-78%
# accepted (decode 217 -> 273 tok/s at 4K, 186 -> 228 at 32K; without it MiMo drafts with n-grams only).  Fetched into
# MTP/ beside the GGUF, where the engine takes it by itself; when the repo does not have it (yet), MiMo runs without it
MIMO9_MTP_REPO = "zephel01/MiMo-V2.6-Distill-Qwen-9B-MTP-GGUF"
MIMO9_MTP = "mtp-Qwen3.5-9B-Q4_K_M.gguf"
# MiMo-V2.6-Distill-Qwen-9B QSA ("mimo-9b-qsa", BETA): bartowski's MiMo GGUFs with Qwen3.5-9B QSA's indexer added as it is
# (the same 7 layers, layer 3 dense, top_k 4096; not trained on MiMo).  RTX 5090, borrowed draft block on (bench/mimo9b/
# results.md, 2026-11-18): GPU peaks 11.67 / 15.36 GB at 32K / 128K uncapped (Q4_K_M).  Capped with STRATA_GLM_VRAM_GB, Q4_K_M:
# 32K at 11 GB all in VRAM (268 tok/s); 128K at 11 GB puts 1.32 GB of FFN in RAM (145 tok/s against 208 uncapped), at 12 GB
# one layer's last 256 rows (206 tok/s), at 13 GB none; Q8_0 128K at 15 GB 181 tok/s (= uncapped), which the +3.71 GB
# shift (dense_shift) covers.  Unlike Qwen3.5-9B QSA (128K at the same speed at 11 GB) the borrowed draft block and its
# verify window take the room, so the table is 11 GB for 32K, 12 GB for 128K.
# Files: Q4_K_M 5,914,462,912 bytes, Q8_0 9,619,393,216 bytes
MIMO9Q_VRAM = {32768: 11.0, 131072: 12.0}
MIMO9Q_QUANTS = {"Q4_K_M": (5.91, True), "Q8_0": (9.62, True)}
# SenseNova-Loop-9B ("sensenova-loop-9b", arch sensenova_loop): a looped Qwen3.5-9B (32 blocks run as 56 layer visits - blocks 4-27
# once more after the first pass, each visit with its own KV rows and linear-attention state - with two-stream mHC around
# the loop), guideboardlabs' GGUFs (Apache-2.0).  No NextN block: n-gram drafts.  Measured on an RTX 5090, Q4_K_M
# (bench/loop9b/results.md, 2026-11-18): with no cap the engine peaks at 10.2 / 12.0 / 13.8 / 17.3 GB at 8K / 32K / 64K /
# 128K (the prompt path's buffer sized from the free VRAM); capped with STRATA_GLM_VRAM_GB at 10 / 12 / 14 GB a 32K / 64K
# / 128K context peaks at 8.4 / 10.2 / 13.8 GB at the same decode speed (96.8 / 79.0 / 62.4 tok/s).  So the table is those
# caps; the other files are taken to need their size more or less (dense_shift)
LOOP9_VRAM = {32768: 10.0, 65536: 12.0, 131072: 14.0}
LOOP9_QUANTS = {"Q3_K_M": (4.64, True), "Q4_0": (5.33, True), "Q4_K_M": (5.63, True), "Q8_0": (9.54, True)}   # (GB)
# the models this setup installs: the repo, its default quant (a folder of the repo), the quants it offers when the repo
# is a fixed set, the config's model_name, the config name's prefix, the env the model's measurements were made with,
# the experts' size in GB at the default quant (for the RAM line)
# bartowski/Ling-3.2-air-GGUF's quants that are a folder of shards (the rest: one file at the repo's top level)
LING32_FOLDERS = ("IQ3_XXS", "IQ3_XS", "IQ3_M", "IQ4_XS", "IQ4_NL", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_0", "Q4_1",
                  "Q4_K_S", "Q4_K_M", "Q4_K_L", "Q5_K_S", "Q5_K_M", "Q6_K_S", "Q6_K", "Q8_0", "bf16")

# unsloth's Gemma 4 26B-A4B GGUFs at the commit the port was made with (c099eb4): quant -> (bytes, SHA-256), from Hugging
# Face's file list of that commit; each one file at the repo's top level.  (Not offered: MXFP4_MOE - the engine's
# expert kernels have no MXFP4 path checked on Gemma 4 - and BF16, two shards in a folder)
# Meta's Muse-Glimmer-1.5-30B, unsloth's GGUFs at commit 29b3d2c: quant -> (bytes, SHA-256) from Hugging Face's file
# list of that commit; one file each at the repo's top level.  (Not offered: BF16, NVFP4 - no NVFP4 path checked on this
# model; the dflash- drafter and the mmproj files are beside them, not read)
MUSE_FILES = {
    "UD-Q4_K_XL": (15686273120, "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"),
    "Q8_0": (29612982336, "3ecb6a111c87cd1ebf51898b2f5472d2d4faeb639ca9dfa058d34fac19a3e77f"),
}
# LLM-jp's llm-jp-4.2-8b-thinking, its own GGUFs at commit 65a67ff: quant -> (bytes, SHA-256) from Hugging Face's file list
# of that commit; one file each at the repo's top level (imatrix.gguf beside them is not a model)
LLMJP42_FILES = {
    "Q4_K_M": (5499921408, "4eed346a5cea7985be814051375852179cfc7f4afbb1ebf5eb30ecea2df6a6ef"),
    "BF16": (17185776416, "7405b84b4ff5ab86d9bb47963618b8338c02cccc58b932a525d95483fd303ef1"),
}
# Muse-Glimmer-1.5-30B from other makers, each repo at a pinned commit: key -> quant -> ((file, bytes, SHA-256),) from
# Hugging Face's file list of that commit; one file each at the repo's top level (MODELS below says what each is)
MUSE_VARIANT_FILES = {
    "muse-glimmer-meta": {
        "INT4-Q4_K": (("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 15686273440,
                       "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91"),)},
    "muse-glimmer-unc": {
        "Q4_K_M": (("Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf", 16935316192,
                    "8550cacbb313e343263de526873a3b2300da712b92e7600be4e3b1301c7381a3"),),
        "IQ4_XS": (("Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf", 15218454464,
                    "be1dfc821e7e89b16e372dff19dd22302385d3dde77ecf9c0e4290695734f9c7"),)},
    "muse-glimmer-chips": {
        "UD-Q4_K_XL": (("Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf", 15686273120,
                        "a88ad0ccadd5717d4ae8f3fb6bfa00ab637ff9685d4470f2c94cead00754d08c"),)},
    "muse-glimmer-abl": {
        "Mix-18G": (("Muse-Glimmer-1.5-30B-abliterated-Mix-18G.gguf", 17962908416,
                     "21d5602a58d5b7672508ed73b660c95b3c4437f7935d130b51dcd3cc88c3106c"),),
        "Mix-12G": (("Muse-Glimmer-1.5-30B-abliterated-Mix-12G.gguf", 11964754176,
                     "a52fbd72b9dc5a95f344181398c102c875eb45efb1b97cd39827cb3d8e1f85f8"),)},
    "muse-glimmer-gsq": {
        "IQ3_XXS": (("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", 12627774976,
                     "744d7b43e7b256047920671588dc3e6ad6fb23b99f5cc68e512cfc856c620762"),),
        "IQ2_XS": (("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf", 10989277440,
                    "06ad2611f6118d314d478f52d9b99bc74e58e6185b6f7fe923e3d97ce81f9484"),),
        "IQ2_S": (("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf", 11805729024,
                   "fe871ecf9420538c62023caaa024f77c023e8df0509a75ae6e57b7282d2281d0"),),
        "IQ3_S": (("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf", 13442362880,
                   "646f88d3fc5837a5d1c2a5e698c26669c800ca3a693ad069301708849ea984a5"),)},
    "muse-glimmer-ora": {
        "3.1bpw": (("Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf", 10740545472,
                    "96dafa5e967489dd0b4fdecd9a1854588f6b667bcc1e86de1534bd3ca9e63c52"),),
        "2.5bpw": (("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf", 8878685888,
                    "4d89510f733a0d9ef08eda22157f7ac7df6e1fdd0c3c3186085c9bb68a6567f8"),)},
    "muse-glimmer-huihui": {   # (in the repo's unsloth/ folder)
        "UD-Q4_K_XL": (("unsloth/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", 15686274784,
                        "3d4fcd75663decf3c268bb0e2f4099e18716dc9b842b2addf08802ad200d2987"),),
        "Q8_0": (("unsloth/Muse-Glimmer-1.5-30B-Q8_0.gguf", 29612982336,
                  "92d265f46155790a42f9dc5881769d24d84f335e32db5a91c81496e3952a6070"),)},
    "muse-glimmer-heretic": {
        "Q4_K_M": (("Muse-Glimmer-1.5-30B-Heretic-Q4_K_M.gguf", 16935316416,
                    "e9b5694be23fa282df3104d422de0f094bc5ea2198248f3e4d8ba77af9b76d2c"),),
        "IQ4_XS": (("Muse-Glimmer-1.5-30B-Heretic-IQ4_XS.gguf", 15218454464,
                    "4582d536d2db475ecd630bc6ff875b71615c5784866d3c2bbef27cd155528f2e"),)},
    "muse-glimmer-lucid": {
        "INT4-Q4_K": (("Muse-Glimmer-1.5-30B-abliterated-INT4-Q4_K.gguf", 15686273440,
                       "2fee3a36c36d6365262601ea786c433ed03e3e5f2a3c3858e5f1276da61d85a3"),),
        "Q4_K_M": (("Muse-Glimmer-1.5-30B-abliterated-Q4_K_M.gguf", 16935316096,
                    "3712b0120e79bc4803c1fbda239c291c3289a164576cbad8d0e41b93579a69b3"),)},
}
# NVIDIA's Nemotron-Labs Cascade-3-30B-A3B, zephel01's own GGUFs (made from NVIDIA's BF16 with our importance matrix):
# quant -> (file at the repo's top level, bytes, SHA-256), at the commit pinned in MODELS["cascade3"] (the repo's
# SHA256SUMS, and computed from the files).  The routed experts in the quant's type, every other matrix Q8_0.  (Not
# offered: the repo's Q8_0 file, 33.6 GB - with no RAM lane for this model it does not fit a 32 GB GPU)
CASCADE3_FILES = {
    "IQ4_NL": ("Cascade-3-30B-A3B-E_IQ4_NL-R_Q8_0-18.9G.gguf", 18898099424,
               "5f967d848a00a6e44abcc5024efa2819b7a8d794affdebc490c6b1bffbc98a77"),
    "Q4_0": ("Cascade-3-30B-A3B-E_Q4_0-R_Q8_0-18.9G.gguf", 18898099424,
             "4a76453b4e497308693a14ea5b77f9f6fe81f2c5d3e5cca697eb2eb2b15d8995"),
    "Q5_0": ("Cascade-3-30B-A3B-E_Q5_0-R_Q8_0-22.6G.gguf", 22569950432,
             "89e5b4c307d3e15f0bf58b0ed991a5a9ec295987e97829b915e46375c16bcace"),
}
# the license every file is under (NVIDIA's; LICENSE in the repo), as step 1 says it
CASCADE3_LICENSE = ("License: OpenMDW-1.1 (permissive: use, change and share, commercial use included; keep the "
                    "license and NVIDIA's notices - LICENSE in the repo)")
# What the GPU holds besides the file (GB, as the card reports it): the CUDA context, the activations, the prompt path's
# scratch and its 44-slot tail beside the expert pool; the KV cache comes on top (6 attention layers x 2 KV heads of 128,
# FP16: 6,144 bytes a token).  The engine has no CPU lane or layer split for this model yet, so the whole file has to
# be in one GPU: setup stops before anything is downloaded when it is not (cascade3_gpu_check)
CASCADE3_ROOM_GB = 2.5
CASCADE3_KV_BYTES = 6144
# its DFlash 2 drafter (leventct's, trained for Cascade-3; LeVraiCNL's Q8_0 GGUF of it; OpenMDW-1.1), at a pinned
# commit: (name, bytes, SHA-256) from Hugging Face's file list.  Opt-in (--dflash; STRATA_NH_DFLASH): up to 7 tokens a
# step, the verify window keeps the output the model's own.  CASCADE3_DFLASH_GB: its VRAM beside the model
CASCADE3_DFLASH = {"repo": "LeVraiCNL/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-GGUF",
                   "rev": "7c4af53f6846770f5f0e5c3af15ee0c77788bf83", "folder": "",
                   "file": ("Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-Q8_0.gguf", 569423424,
                            "3ff7329b689a6c2433347ab6424129eb6cfbe61047d7e075aba6981caf6a7ca9")}
CASCADE3_DFLASH_GB = 1.3
GEMMA4_FILES = {
    "UD-Q4_K_XL": (17010980576, "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"),
    "Q8_0": (26859861728, "5f7cbd0f4564e84342fc34321a09acb54b1a3da9215124e5bf444baa6dda152c"),
    "UD-IQ2_XXS": (9922480608, "52f98e6fc6df62438dff8f57ac049f60b4c36acf93786b6aeeedc129acc02343"),
    "UD-IQ2_M": (10014755296, "3fe245f4436ab44c103291222e81c514e53ca382871b555df24fea11e36b3c3a"),
    "UD-Q2_K_XL": (10546934240, "2a1d26dfe6ea00a467940a5728316af6edb366bbdba950d65b85d232392fb658"),
    "UD-IQ3_S": (11289671136, "878be93f9c238ea853b3fd1eb602637ce3cf1cddea56dc345d9a7bf2d6093e29"),
    "UD-IQ3_XXS": (11416548832, "3b7aec683e176e1d957d007e0fb590611d82aec4db358d99b7f9714b6bc7bfc2"),
    "UD-Q3_K_M": (12728497888, "811882f6df81c8ea204a5d382f196d6bd601245091786912d4c70df41cdfa052"),
    "UD-Q3_K_XL": (12907280096, "90a918830420e6a36e01c0d219e563f1d0ca7f223dffd90ad4e02ef4f3253fde"),
    "UD-IQ4_XS": (13597177568, "babd1e389d386352f71600765d37390f7dc993fbfad6725caccf996ffe34aecf"),
    "UD-IQ4_NL": (13613037280, "eeb867f279ea5a3d52a0dc15fe8ada677b3328a328530957f3f9a5da93cb10b8"),
    "UD-Q4_K_S": (16487610080, "675de4b188a3072c9da8260fe2eddfdb7d03b16f615b6619021989d929a51b2b"),
    "UD-Q4_K_M": (16947541728, "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f"),
    "UD-Q5_K_S": (18850707168, "ce87883f935900407ce0cb4b1fc4d423b6af8c2970392387cc4bc0ae8e572825"),
    "UD-Q5_K_M": (21150365408, "769d386a69d43782321c1bad04d41d29a2e84b2c06e6a277cd99fd6265ec0e80"),
    "UD-Q5_K_XL": (21217769184, "d7553b64566bcb0b8b7d712e12e80213f3f02e756ab17099628925ce2e39e597"),
    "UD-Q6_K": (23172478688, "76bf3eee49cca5b076b34a4b575ecd505dabc470512b46f1207b4f9da08385f0"),
    "UD-Q6_K_XL": (23295391456, "b01ee10a1423c17f9c4384f1fc569726b8782c5403557ff138ceb9468ca49d6b"),
    "UD-Q8_K_XL": (27636232928, "d4bf9791d727d7b88aeea89aba309c68086a4d51cf337047c4e51dde7e243058"),
}

# Mistral's NemoChonk-Nano-95B-A7B-Preview ("Mistral 5 Nano"; GGUF arch nemochonk, BETA).  One engine path for every
# file below (src/core/nemochonk_fast_path.cu); what it does not do yet is in the constants here, so the setup follows
# the engine with one edit each.
# The context: the engine has the DSA indexer (the 8 attention layers' lightning indexer, which the model uses past
# 2,048 tokens).  131,072 is the context the server was measured at (v1.3.282, unsloth's UD-Q4_K_XL on an RTX 5090:
# needles at 30K / 62K / 125K tokens found, English and Japanese, a picture with 70K tokens of text after it), the
# default and the most setup writes.  It costs little: the 8 attention layers keep one KV head of 256 (8 KB a token
# as FP16: 1.0 GB at 128K, mapped as the conversation grows - the elastic KV) and a 128-wide indexer key (0.27 GB at
# 128K, allocated at the start), so no int8 KV; with the GPU capped to 16 and 12 GB the 127K needle is found too
# (the prompt path shrinks its chunk, the CPU lane takes the experts).  ONE number: raise it when a longer context is
# measured through the server - the default context, the help text's number and the tests read it.
# NEMOCHONK_CONTEXT_MAX is the most --context gives: 262,144, measured through the server too (needles at 251K found,
# English and Japanese; a 251K prompt read at 4,448-4,510 tok/s and answered at 92; the model's own limit is
# 1,048,576).  Not the default: its KV and keys are 2.5 GB when full, and nothing past it is measured
NEMOCHONK_CONTEXT = 131072
NEMOCHONK_CONTEXT_MAX = 262144
# the license every file here is under (the base model's; LICENSE.md in each repo), as step 1 says it
NEMOCHONK_LICENSE = ("License: Mistral 5 Ecosystem Open-Weight License (LICENSE.md in the repo) - open for use and "
                     "self-hosting; offering the model as a service to others (MaaS), or use by an organisation with "
                     "more than $1B of yearly revenue, needs a commercial license from Mistral")
# the experts' bytes in each file, in GB (tools/iq_pack.py's native_experts.txt total, 28 MoE layers x 512 experts):
# what VRAM + the RAM tier hold between them; the rest of a file (~5-7 GB, served as stored) and the caches are VRAM's
NEMOCHONK_FLASH_EXPERTS_GB = {"IQ2_XXS": 112.6, "IQ2_XS": 126.1}   # (36 MoE layers x 512; IQ2_XS: the file less IQ2_XXS's rest)
NEMOCHONK_EXPERTS_GB = {"IQ2_XXS": 23.5, "Q4_K_M": 55.7, "IQ2_M": 29.8, "MXFP4_MOE": 47.9, "MXFP4": 47.9,
                        "UD-Q4_K_XL": 47.9, "Q6_K-MXFP4": 47.9, "Q4_K-MXFP4": 47.9,
                        "UD-IQ2_XXS": 23.8, "UD-Q2_K_XL": 34.3, "UD-IQ3_XXS": 37.3, "UD-Q3_K_XL": 45.5,
                        "UD-Q8_K_XL": 47.9}
# the model's own chat template (Mistral's, tokenizer v15: tools, [THINK] reasoning, [MODEL_SETTINGS] reasoning_effort
# low / high / max, high when absent - the one ggml-org's and lmstudio-community's files carry, 4,959 bytes).
# AtomicChat's files carry a simplified one (787 bytes: system / user / assistant text only - no tools, no [THINK],
# no images - reasoning_effort 'low' by default), which the server does not take for a Mistral template (no </s> stop,
# no reasoning split, no calls; a second turn fails on its eos_token): setup puts this one in their packs and keeps
# theirs beside it (template_step)
NEMOCHONK_TEMPLATE = ROOT / "tools" / "fixtures" / "nemochonk_chat_template.jinja"
# MiniCPM-o 5.5's template (openbmb/MiniCPM-o-5_5's chat_template.jinja, Apache-2.0; the Q4_K_M file's, byte for byte).
# The mix_q3gud_im file carries an older one that thinks unless told not to: with it the model called itself GPT-4
MINICPMO55_TEMPLATE = ROOT / "tools" / "fixtures" / "minicpmo55_chat_template.jinja"
# the files, pinned: (path in the repo, bytes, SHA-256) at each repo's commit of 2026-12-18 (Hugging Face's file list;
# the SHA-256 also computed from the downloaded files).  AtomicChat renamed its two repos that day (..-Preview-GGUF ->
# ..-GGUF; the old names redirect) and kept "Preview" in the folders and file names
NEMOCHONK_FILES = {
    "nemochonk-nano": {
        "IQ2_XXS": (("NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf", 28946523744,
                     "732e39afe86a93aadc70bb652716581f37943d619f45cb8ce36b851aeb47bd2d"),),
        "Q4_K_M": (("NemoChonk-Nano-95B-A7B-Preview-Q4_K_M/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-00001-of-00002.gguf",
                    32013085984, "3689ac1bfa0cc400892639db220d08e65f4c95b96ee8d0d87c735c058aa6ec3b"),
                   ("NemoChonk-Nano-95B-A7B-Preview-Q4_K_M/NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-00002-of-00002.gguf",
                    27039804640, "4d2c313b970968882139a7ef0d8143dcbee70786821947946eb489b96a8b4299"))},
    "nemochonk-nano-unc": {
        "IQ2_XXS": (("NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS/"
                     "NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_XXS.gguf", 28946523744,
                     "d1bcabf719aac75f2a6b6c5fe3a034ef9d1a925d4415ac73fd12ba594c8dd986"),),
        "Q4_K_M": (("NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M/"
                    "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M-00001-of-00002.gguf", 32013086016,
                    "8e4129ab2eb0d87583cdae291724da3ed44ed100a2796a61ac5d10df0d7d943e"),
                   ("NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M/"
                    "NemoChonk-Nano-95B-A7B-Preview-Uncensored-Q4_K_M-00002-of-00002.gguf", 27039804640,
                    "3770077687c52850dbcb764efdb085e9973c826d29ce781f3a9c51280e9d08b1"))},
    "nemochonk-nano-ggml": {
        "IQ2_M": (("NemoChonk-Nano-95B-A7B-Preview-IQ2_M.gguf", 37037981248,
                   "b5975acc173f6369ba9d2297e2716c54dc2081b31069f719de8e86eba7459a37"),),
        "MXFP4": (("NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", 59897383776,
                   "52fdf74c8b99e85edf99ba063331668c2001119cc6b1c3d505ac723499928115"),)},
    "nemochonk-nano-lms": {
        "MXFP4_MOE": (("NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00001-of-00002.gguf", 39453921216,
                       "564e768f1240b52ad3583981a81d21eb7f2cfb89baeb01457e471941b622436b"),
                      ("NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-00002-of-00002.gguf", 15728618464,
                       "a2079b76a0ed75eff702ccd087ff4d628caae7e82d11099c2ca0e32a46e9fbdd"))},
    "nemochonk-nano-ud": {
        "UD-Q4_K_XL": (("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", 49524185280,
                        "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d"),
                       ("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", 3858659584,
                        "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4"))},
    "nemochonk-nano-q6": {
        "Q6_K-MXFP4": (("Q6_K-MXFP4/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4-imat-54G-00001-of-00002.gguf",
                        47676783712, "8c0490a00218754a400295dbbe22200dd174ef092eb2ae3f492536a397e6c5b9"),
                       ("Q6_K-MXFP4/NemoChonk-Nano-95B-A7B-Preview-Q6_K-MXFP4-imat-54G-00002-of-00002.gguf",
                        6482822752, "e595343380bdbf7cd69850db70cb3747aedaaaf1edea1b2817fed6963483610c"))},
    "nemochonk-nano-q4": {
        "Q4_K-MXFP4": (("Q4_K-MXFP4/NemoChonk-Nano-95B-A7B-Preview-Q4_K-MXFP4-imat-53G-00001-of-00002.gguf",
                        47957426656, "7cf866817137e43171b80cf40c49627c6461928b9d9de422d57f9e6d166f84f6"),
                       ("Q4_K-MXFP4/NemoChonk-Nano-95B-A7B-Preview-Q4_K-MXFP4-imat-53G-00002-of-00002.gguf",
                        5461396864, "17e7882a728332709a712fd49f5bd9d00db0564e2b235f637d52d63537c315d5"))},
    # (Kujirachan's: Hugging Face's file list at the commit of 2026-12-22, the maker's own SHA-256 table the same)
    "nemochonk-nano-chips": {
        "UD-Q4_K_XL": (("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q4_K_XL-00001-of-00002.gguf",
                        49524185280, "770271c109ad686dd39f10202c591d447de70db07903e2bd0c0979bba6af91e6"),
                       ("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q4_K_XL-00002-of-00002.gguf",
                        3858659584, "43ef75f24aad7fce425efc8c299771490bab5b3fc736d287d5b530f670b84abf")),
        "UD-Q8_K_XL": (("UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q8_K_XL-00001-of-00002.gguf",
                        49963182176, "f8df7006516552ddd6aa17a2ac7a9ecc856ed917753687cc10a74e20e11a2252"),
                       ("UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q8_K_XL-00002-of-00002.gguf",
                        8061577568, "5af5e4a36c4b4b941103a5f7cc60eada8c887e319b8cf80337428f4a7579df20")),
        "UD-Q3_K_XL": (("NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q3_K_XL.gguf", 49906151968,
                        "3d0f7c1fba8697fbe5f7054f1b08fa1f0f29b7c81770301be2a823777bc8aaf1"),),
        "UD-IQ3_XXS": (("NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-IQ3_XXS.gguf", 41400149536,
                        "5e112341b944b4a7f3fca692d5c72160517763cc57d922d959ae714461ef1582"),),
        "UD-Q2_K_XL": (("NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-Q2_K_XL.gguf", 38325811744,
                        "1ba5a4f8af284f8ae79c02b9b57d1bbf6dc3eac608ad0111fdc81fc37bd2e922"),),
        "UD-IQ2_XXS": (("NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-UD-IQ2_XXS.gguf", 26760020512,
                        "22ca351ca3000f96892ea4c49de0f746f66d5e9a3c662b6dd3a72182409dce1a"),)},
}

# NemoChonk-Flash-422B-A24B (52 blocks 5,632 wide, 36 MoE of 512 experts in a 1,536 latent; the experts chosen by
# logit + bias): Xylolabs' GSQ-RCO files, the commit of 2026-12-22
NEMOCHONK_FLASH_FILES = {
    "nemochonk-flash": {
        "IQ2_XXS": (
            ("IQ2_XXS/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XXS-00001-of-00003.gguf", 43751090624,
             "2367ca05c749c17d72673e72abb5c37df8ae685a569f7c28a8c2e60f87e0544c"),
            ("IQ2_XXS/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XXS-00002-of-00003.gguf", 43996154016,
             "476bb5cbc9beeb87e6ee4d53e8baf6581e34b4a9ecc8edf412c6c50a4b2a4d10"),
            ("IQ2_XXS/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XXS-00003-of-00003.gguf", 36959990112,
             "71a9c63f6d85d43093cd5d13d8f1c1758968eb75c02492ef8816d02f036786db"),
        ),
        "IQ2_XS": (
            ("IQ2_XS/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XS-00001-of-00004.gguf", 44808055008,
             "bee5b9c4e09b1af3a5b652bfd862d65bde37c41b59f40db9b403d420ab6e6b80"),
            ("IQ2_XS/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XS-00002-of-00004.gguf", 44568676416,
             "e3676845ac9da9f6d1ab960c26ce54c8dddccd286e732920494bb34430c711b6"),
            ("IQ2_XS/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XS-00003-of-00004.gguf", 44994791936,
             "3e33e872e93cf75c7ba48968e03b307a7990019a12480e4808b3dc8d8eee1746"),
            ("IQ2_XS/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-IQ2_XS-00004-of-00004.gguf", 3826709760,
             "fcd9455b4903d9b655b2bd468851dd36b3c0ca9d70cff15ae728c85fa1319144"),
        ),
    },
}


# GLM-5.4 (754B, 256 experts top 8 on 75 of 78 layers, layers 26-53 run twice): AtomicChat's GSQ-RCO IQ1_M, plain and
# with the refusals edited out (153 dense tensors differ), the commits of 2026-12-23
GLM54_FILES = {
    "glm54": {
        "IQ1_M": (
            ("IQ1_M/GLM-5.4-GSQ-RCO-IQ1_M-00001-of-00005.gguf", 39978083040,
             "86892bdca33c46aceb0fb36fe06439b14a1100ad4f39446c638c363e10fe2269"),
            ("IQ1_M/GLM-5.4-GSQ-RCO-IQ1_M-00002-of-00005.gguf", 39617992864,
             "91886cf374108b11bee6400ee46025f680c191698db8b47616cfac1f03b80cf2"),
            ("IQ1_M/GLM-5.4-GSQ-RCO-IQ1_M-00003-of-00005.gguf", 39265825312,
             "b52e435f6f253a4e5efa39d7cd195972a51bd82dc434131b486cbed4c80e94f1"),
            ("IQ1_M/GLM-5.4-GSQ-RCO-IQ1_M-00004-of-00005.gguf", 39934980480,
             "34e36724f86b37987c00be58b96a8883d17fb6bc0bbb83feedfd4af506407468"),
            ("IQ1_M/GLM-5.4-GSQ-RCO-IQ1_M-00005-of-00005.gguf", 26199785280,
             "cef6aae6e53e78d2eb6300e7b25fc9764f52f4f241f36d01b8e8a2f0b53a09fd"),
        ),
    },
    "glm54-unc": {
        "IQ1_M": (
            ("GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00001-of-00005.gguf", 39978083040,
             "23a22501f794a41ab0651faed6746fde5ac731f352b108e2b0cf01e022737fab"),
            ("GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00002-of-00005.gguf", 39617992864,
             "875e517b05c0f8dcf075ce0f020eee8afe81779ac81f3f427266c43a50fa4585"),
            ("GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00003-of-00005.gguf", 39265825312,
             "b6afb5bcc5d97c0053dda0b373369a691fa57960cb694d4a4154102deb62d12f"),
            ("GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00004-of-00005.gguf", 39934980480,
             "4e270147a52c64d3aca7cb4ee26dbf92e3a8d37142e3130c2d4493dc6ffa596a"),
            ("GLM-5.4-Uncensored-GSQ-RCO-IQ1_M-00005-of-00005.gguf", 26199785280,
             "581cad285a73341711f46e703f07048b19b2b0a98a46065623b4a3c06035ebd4"),
        ),
    },
}
GLM54_EXPERTS_GB = 168.0
# Hy4.1-flash: Xylolabs' files at the commit MODELS["hy41"] pins
HY41_FILES = {
    "IQ2_M": (
        ("Hy4.1-flash-IQ2_M-00001-of-00002.gguf", 56261024768,
         "f6dce647e55d439f9f8a2c8514a76c1a1de989b621a10be54d0ccd7c4189aa1d"),
        ("Hy4.1-flash-IQ2_M-00002-of-00002.gguf", 35640346656,
         "8162019e0e7ed4ee74157c704f2179a333ffc55ea8a1b0afdc9fe0efebe552e9"),
    ),
}
# ISTA-DASLab's GSQ-RCO Hy4.1-flash: the model file of each build, and the Engram table (BF16, one file for all of them;
# the model file's hy_v4_flash.ple.file names it), at the commit MODELS["hy41-gsq"] pins
HY41_GSQ_ENGRAM = ("Hy4.1-flash-Engram-BF16.gguf", 126721232160,
                   "2062be9cf44f8295d9866d018d7be5da56154895097ddb2ff9807d0e75c3c6e6")
HY41_GSQ_FILES = {
    "IQ2_XXS": (("Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf", 44406053824,
                "b1afd7fb9e3bfcc50945a8dd52e5e706f4a08acaf05372b4da9aa3d7b7971c13"), HY41_GSQ_ENGRAM),
    "IQ2_S": (("Hy4.1-flash-GSQ-RCO-IQ2_S.gguf", 54102711232,
              "b3b093420b9c453b904dd09fc6762d2b22be46415f9d75aaff179a60cdff9e4c"), HY41_GSQ_ENGRAM),
    "Q2_K_XL": (("Hy4.1-flash-GSQ-RCO-Q2_K_XL.gguf", 58929880000,
                "0ea47dfef878162704df95767803e2f8e0bcfcd368a6f648477e6c75e42fa3fe"), HY41_GSQ_ENGRAM),
    "Q3_K_S": (("Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf", 68667235264,
               "a9174ebda6b92deacafd8a234a30793e71ce4594efac8f935b4b16d0234e01e5"), HY41_GSQ_ENGRAM),
}
# orcarouter's Hy4.1-flash abliterated: the files at the commit MODELS["hy41-abl"] pins
HY41_ABL_FILES = {
    "Mix-128G": (
        ("Hy4.1-flash-abliterated-Mix-128G-00001-of-00004.gguf", 44481419808,
         "364cf1213f661c258a5e24d396c80533c3a5fcddc9586d2a564819f5d7e2921c"),
        ("Hy4.1-flash-abliterated-Mix-128G-00002-of-00004.gguf", 44929858976,
         "7b72337120b938021f9ce655f5a310ceb407f79a91c973d3ab9c45fb931000f5"),
        ("Hy4.1-flash-abliterated-Mix-128G-00003-of-00004.gguf", 44968335680,
         "835416b56445d1cde881b450790e9b4c829fcc235fbe4f211859f1538f22f10c"),
        ("Hy4.1-flash-abliterated-Mix-128G-00004-of-00004.gguf", 3570380000,
         "db2d03ba9e76ff74df7a77383486fe05bae2f99dbe3a1d8de6e217c494cbfbcd"),
    ),
}
# Ling-3.3-flash: Xylolabs' files at this commit (2026-12-26), and the image encoder (Ling-3.2-air's projector type)
LING33_REVISION = "aa8ec468d3c27e29b0b0be79e78b8daf65d0d978"
LING33_FILES = {
    "IQ2_M": (
        ("Ling-3.3-flash-IQ2_M-00001-of-00005.gguf", 44871070304,
         "4a0708165fca6266b282554f010622c4a9313ec999641e59b8164915dbf54f21"),
        ("Ling-3.3-flash-IQ2_M-00002-of-00005.gguf", 44899033376,
         "8afaf6bc142f5ca96a96455462c7ad9a09e696069853a33b43108c32a93ab06d"),
        ("Ling-3.3-flash-IQ2_M-00003-of-00005.gguf", 44899033376,
         "0b4f142ebcb582182c00f811c7d2924ce2b5c72db00b9af380799b8afb12f0ae"),
        ("Ling-3.3-flash-IQ2_M-00004-of-00005.gguf", 44899033376,
         "8c2c98866ea420b82af6f07e33637b3fbe97c43d472a7db6e5f87ef469e9ff1f"),
        ("Ling-3.3-flash-IQ2_M-00005-of-00005.gguf", 14849293984,
         "56cdb69e55a2915d6c26f5425f217bf653366280ee2361827271f41977ad06a9"),
    ),
}
LING33_MMPROJ = {"repo": "Xylolabs/Ling-3.3-flash-GGUF", "revision": LING33_REVISION,
                 "file": ("mmproj-Ling-3.3-flash-F16.gguf", 909250496,
                          "349932480bbedcaebd9ce7ddae6e69224fc0fc4e473995cb1d7fdbb793a89075")}
LING33_EXPERTS_GB = 177.0
LING33_CONTEXT = 65536
GLM54_CONTEXT = 32768
# (2026-12-24, through the server; 8.8 on a prompt run again and again)
GLM54_SPEED_NOTE = ("  Measured: RTX 5090 (PCIe Gen4 x4), RAM tier 60 GB, half of the experts on the SSD: decode 4-5 tok/s in "
                    "chats, prompts 160-220 tok/s from 5K tokens. It thinks at full effort unless a request says "
                    "reasoning_effort low")


def glm54_entry(key: str, repo: str, revision: str, title: str, model_name: str) -> dict:
    """One GLM-5.4 entry of MODELS: AtomicChat's pinned files (GLM54_FILES[key]), the model's own sampling, the disk tail
    skip (the 4th-8th experts of a route left out when only the SSD has them), elastic KV from 4,096 positions (the rest of
    the 32K cache is expert slots until a conversation reaches it), NVIDIA only, one GPU."""
    files = GLM54_FILES[key]
    return {"repo": repo, "revision": revision, "quant": "IQ1_M", "quants": tuple(files), "files_by_quant": files,
            "folder": "", "model_name": model_name, "prefix": key, "title": title,
            "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "3", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                    "STRATA_GLM_KV_MIN": "4096"},
            "gb": math.ceil(sum(f[1] for f in files["IQ1_M"]) / 1e9), "pack_args": [], "context": GLM54_CONTEXT,
            "sampling": {"temperature": 1.0, "top_p": 0.95}, "nvidia_only": True,
            "nvidia_why": "GLM-5.4 runs on NVIDIA GPUs only in this version (CUDA; it has not run on an AMD GPU)",
            "one_gpu_why": "the engine has no layer split for GLM-5.4 (glm-loop)"}


def nemochonk_entry(key: str, repo: str, revision: str, quant: str, title: str, model_name: str, **more) -> dict:
    """One NemoChonk-Nano entry of MODELS: a repo's pinned files (NEMOCHONK_FILES[key], a quant each), and what every
    file of the model shares - the context the engine takes, the model card's sampling (temperature 1.0, top_p 1.0,
    min_p 0.005: the server's sampled path takes min_p), no pack flags (tools/iq_pack.py reads the arch), NVIDIA only,
    one GPU."""
    files = {**NEMOCHONK_FILES, **NEMOCHONK_FLASH_FILES}[key]
    return {"repo": repo, "revision": revision, "quant": quant, "quants": tuple(files), "files_by_quant": files,
            "folder": "", "model_name": model_name, "prefix": key, "title": title, "env": {},
            "gb": math.ceil(sum(f[1] for f in files[quant]) / 1e9),
            "gb_by_quant": {q: math.ceil(sum(f[1] for f in fs) / 1e9) for q, fs in files.items()},
            "pack_args": [], "context": NEMOCHONK_CONTEXT,
            "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
            "nvidia_only": True,
            "nvidia_why": "NemoChonk-Nano runs on NVIDIA GPUs only in this version (CUDA; it has not run on an AMD "
                          "GPU)",
            "one_gpu_why": "the engine has no layer split for NemoChonk", **more}


def muse_entry(key: str, repo: str, revision: str, quant: str, title: str, model_name: str, prefix_tmpl: str) -> dict:
    """One Muse-Glimmer-1.5-30B entry of MODELS for another maker's files (MUSE_VARIANT_FILES[key], a quant each) - what
    every file of the model shares with "muse-glimmer": the model card's sampling, no pack flags (tools/iq_pack.py
    reads the arch), NVIDIA only, one GPU."""
    files = MUSE_VARIANT_FILES[key]
    return {"repo": repo, "revision": revision, "quant": quant, "quants": tuple(files), "files_by_quant": files,
            "gb_by_quant": {q: math.ceil(fs[0][1] / 1e9) for q, fs in files.items()},
            "folder": "", "prefix_tmpl": prefix_tmpl, "model_name": model_name, "prefix": key, "title": title,
            "env": {}, "gb": math.ceil(files[quant][0][1] / 1e9), "pack_args": [],
            "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
            "nvidia_only": True,
            "nvidia_why": "Muse-Glimmer-1.5-30B runs on NVIDIA GPUs only in this version (CUDA; it has not run "
                          "on an AMD GPU)",
            "one_gpu_why": "the engine has no layer split for Muse-Glimmer"}


MODELS = {
    "v4": {"repo": REPO, "quant": "UD-Q2_K_XL", "quants": None, "model_name": "deepseek-v4-flash", "prefix": "dsv4",
           "title": "DeepSeek V4 Flash 0731", "env": {}, "gb": 97,
           # --quant 16G64G / 32G64G / 32G96G: zephel01's LDLQ GGUFs of the same model (2026-11-08, one repo a PC size;
           # any other --quant is a folder of unsloth's repo)
           "variants": {
               "16G64G": {"repo": "zephel01/DeepSeek-V4-Flash-0731-IQ1_S-16G64G-GGUF", "folder": "L62",
                          "prefix_file": "DeepSeek-V4-Flash-0731-L62-", "gb": 62, "vram": 16, "ram": 64},
               "32G64G": {"repo": "zephel01/DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G-GGUF", "folder": "L72",
                          "prefix_file": "DeepSeek-V4-Flash-0731-L72-", "gb": 72, "vram": 32, "ram": 64},
               "32G96G": {"repo": "zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF", "folder": "L97",
                          "prefix_file": "DeepSeek-V4-Flash-0731-L97-", "gb": 97, "vram": 32, "ram": 96}}},
    # zephel01's own LDLQ GGUF (2026-11-02, BETA): 132G = UD-IQ1_M's types with better rounding (speed), 139G = layers
    # 35-39 one step higher (quality).  The env is the model card's everyday settings (its speed and quality rows)
    "v41": {"repo": "zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF", "quant": "132G", "quants": ("132G", "139G"),
            "model_name": "deepseek-v4.1-flash-1017", "prefix": "dsv41", "title": "DeepSeek V4.1 Flash 1017",
            "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                    "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"}, "gb": 140},
    # zephel01's own LDLQ GGUF of the 1214 checkpoint (2026-12-15, BETA): made from DeepSeek's safetensors (no other
    # GGUF's bytes), the 1017 files' types - 132G (speed) / 139G (layers 35-39 IQ3_XXS, quality).  8 shards a quant:
    # shard 7 the Engram table alone (Q5_K, 135.2 GB) and shard 8 the same bytes in both quants (setup links them)
    "v41-1214": {"repo": "zephel01/DeepSeek-V4.1-Flash-1214-IQ2_XXS-32G96G-GGUF", "quant": "132G", "quants": ("132G", "139G"),
                 "revision": "5f996e572064f34e798dcc3823d6114028e9dc4d",
                 "files_by_quant": {
        "132G": (
            ("132G/DeepSeek-V4.1-Flash-1214-LDLQ-132G-00001-of-00008.gguf", 18266731648,
             "f26fe5c7651392932fdbefe1e958e9a431abb94174df3704a8876efbf75e1a7c"),
            ("132G/DeepSeek-V4.1-Flash-1214-LDLQ-132G-00002-of-00008.gguf", 19393414720,
             "9dc2f3084c366f4905922acc9b86f56100ece84276f26a7fec1c1ab61becad7e"),
            ("132G/DeepSeek-V4.1-Flash-1214-LDLQ-132G-00003-of-00008.gguf", 19676530240,
             "b3023226dfc7d7a70bb97c81c0b2847661a9eed1ee0623d26ecd2ab270e9e2e7"),
            ("132G/DeepSeek-V4.1-Flash-1214-LDLQ-132G-00004-of-00008.gguf", 25338840640,
             "25cd70d6cd50bacab4aeb03f5534c96a59b59f7ca01a4472cce342f7cd4e7982"),
            ("132G/DeepSeek-V4.1-Flash-1214-LDLQ-132G-00005-of-00008.gguf", 24631051840,
             "1b609a90a990ab41ef18fadce2c5d7d491e55d81840267287ac7e81a29cbef09"),
            ("132G/DeepSeek-V4.1-Flash-1214-LDLQ-132G-00006-of-00008.gguf", 24914167360,
             "2a201318c31d54e7f60e7761cf9cfadff04992f5328313531a0381700f598d5d"),
            ("132G/DeepSeek-V4.1-Flash-1214-LDLQ-132G-00007-of-00008.gguf", 135172021792,
             "1cab4390b8f3514329f78c687edac2ee4cf86dbba4156d74a115b3d7dd9c91a7"),
            ("132G/DeepSeek-V4.1-Flash-1214-LDLQ-132G-00008-of-00008.gguf", 8416265280,
             "89425168837ef58edee2cf327ce30138488fb5344b8c387c4894d32850c8d956"),
        ),
        "139G": (
            ("139G/DeepSeek-V4.1-Flash-1214-LDLQ-139G-00001-of-00008.gguf", 18266731648,
             "f26fe5c7651392932fdbefe1e958e9a431abb94174df3704a8876efbf75e1a7c"),
            ("139G/DeepSeek-V4.1-Flash-1214-LDLQ-139G-00002-of-00008.gguf", 19393414720,
             "9dc2f3084c366f4905922acc9b86f56100ece84276f26a7fec1c1ab61becad7e"),
            ("139G/DeepSeek-V4.1-Flash-1214-LDLQ-139G-00003-of-00008.gguf", 19676530240,
             "b3023226dfc7d7a70bb97c81c0b2847661a9eed1ee0623d26ecd2ab270e9e2e7"),
            ("139G/DeepSeek-V4.1-Flash-1214-LDLQ-139G-00004-of-00008.gguf", 25338840640,
             "25cd70d6cd50bacab4aeb03f5534c96a59b59f7ca01a4472cce342f7cd4e7982"),
            ("139G/DeepSeek-V4.1-Flash-1214-LDLQ-139G-00005-of-00008.gguf", 24631051840,
             "1b609a90a990ab41ef18fadce2c5d7d491e55d81840267287ac7e81a29cbef09"),
            ("139G/DeepSeek-V4.1-Flash-1214-LDLQ-139G-00006-of-00008.gguf", 32133613120,
             "99587c2e6aa56156e974ae82add8ce8a8faf3d99dfde2ca337e9cc4d58d43c2c"),
            ("139G/DeepSeek-V4.1-Flash-1214-LDLQ-139G-00007-of-00008.gguf", 135172021792,
             "1cab4390b8f3514329f78c687edac2ee4cf86dbba4156d74a115b3d7dd9c91a7"),
            ("139G/DeepSeek-V4.1-Flash-1214-LDLQ-139G-00008-of-00008.gguf", 8416265280,
             "89425168837ef58edee2cf327ce30138488fb5344b8c387c4894d32850c8d956"),
        ),
                 },
                 "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-LDLQ-{q}-", "model_name": "deepseek-v4.1-flash-1214",
                 "prefix": "dsv41-1214-ldlq", "title": "DeepSeek V4.1 Flash 1214 (zephel01 LDLQ)",
                 "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                         "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                 "gb": 141, "gb_by_quant": {"139G": 148}},
    # ISTA-DASLab's DeepSeek V4.1 Flash 1017 GSQ-RCO GGUFs (MIT): per-tensor types searched by RCO, GSQ scalar quants.
    # 5 backbone shards a quant (shard 1 metadata) + the Engram table as one file, DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf
    # (110.6 GB, the same for every quant and for the Coder below - setup links it from a folder set up before), which
    # llama.cpp and iq_pack.py read as shard 6: setup hard-links it under that name (ENGRAM_SHARD6).  IQ2_XXS is the
    # default (ISTA's pick: level with the base on AIME25 / GPQA-D / LCB v6); IQ1_M 121 GB, IQ2_XS 155 GB.  Pinned 2026-12-23.
    "v41-gsq": {"repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF", "quant": "IQ2_XXS",
                "quants": ("IQ2_XXS", "IQ1_M", "IQ2_XS"),
                "revision": "5c1f0ffd567c6c02d73f3165fb8402ff4bf2829a",
                "files_by_quant": {
        "IQ2_XXS": (("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf", 5780704,
                 "f356f198561f56df36f7ab92d7238a926646d76de992c34f15bcb939a5f529b9"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00006.gguf", 39535781184,
                 "25af3785ccf925f54137e1ead4c481a8952315dc0b1af6519a99407f67bce8f3"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00003-of-00006.gguf", 39736712000,
                 "8168d0998fc494def2e1952d83c131425a108660aae9d29190f5a8670ab62b48"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00006.gguf", 39036908384,
                 "9eb9b4de1968f150dfc207eb31c27be9cd9b5666a9a6246bde8a22b184b4bee0"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00005-of-00006.gguf", 19923784832,
                 "7e35f6b4e6fc46f6c4b152b593d84d683c5ece695ae6ad734f556198c041bec1"),
                ("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf", 110595290816,
                 "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3")),
        "IQ1_M": (("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00001-of-00006.gguf", 5780704,
                 "3e8ddd11441edd4bc19bacaef5dbe38818af2cbdf0820fb70f1d2d851fcc192a"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00002-of-00006.gguf", 39340012896,
                 "be4ceb1caf1bed28e886860cf6a52adc8f5ca9eb0d2098ade39bb4179d48b323"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00003-of-00006.gguf", 38698805888,
                 "758c66ba65236e8ce0820c21a7b6f9b2947681df8cc509f672a77722e8191b9a"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00004-of-00006.gguf", 39707055008,
                 "04a5bea2b38eb576f49efc19c0a677768d6e2a8ea5772d72fb6cb79e1733a212"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-00005-of-00006.gguf", 2969539840,
                 "7c8dbee99890f05dbc420eba6f44393f5228d06248fe61e1ae8ed002449c7549"),
                ("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf", 110595290816,
                 "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3")),
        "IQ2_XS": (("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00006.gguf", 5780704,
                 "0182a2a1f42d319a0dbc6e34aa82a063880c069fe3aafbbea86018f386e64e5f"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00002-of-00006.gguf", 39581533600,
                 "5c88039fa640460a9fc3465a6dfcd162a4083dd738d55e5b52e025be14555a08"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00003-of-00006.gguf", 39417972640,
                 "0fddebfd05f0a36cfd107ba5dfd2547e64df61adbab39560a5a5f5521ca099a5"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00004-of-00006.gguf", 39079187648,
                 "c577a43c6e6e615838a1655a0b162541edeac6f36542f08c4a9593a70dcaf500"),
                ("DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00005-of-00006.gguf", 37141423776,
                 "851d8605bf504962054d17ea8a0d9e2e0a228d085d396bd865a4de9f16d90fbd"),
                ("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf", 110595290816,
                 "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3")),
                },
                "prefix_tmpl": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-{q}-", "model_name": "deepseek-v4.1-flash-1017-gsq-rco",
                "prefix": "dsv41-gsq", "title": "DeepSeek V4.1 Flash 1017 GSQ-RCO (ISTA-DASLab)",
                "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                        "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                "gb": 138, "gb_by_quant": {"IQ1_M": 121, "IQ2_XS": 155}},
    # ISTA-DASLab's 1017 GSQ-RCO Coder (MIT): the IQ2_XXS build with 192 of each layer's 384 experts kept (RCO's pick
    # for code, tool use, long context and images), 72.1 GB + the same Engram file as shard 6.  Pinned 2026-12-23.
    "v41-coder": {"repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF", "quant": "IQ2_XXS",
                  "quants": ("IQ2_XXS",),
                  "revision": "dbc771c5553d03c9539037bba2fd7805ad8c4501",
                  "files_by_quant": {
        "IQ2_XXS": (("IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf", 5780704,
                 "108e63d27240da2d99846250727a7b282e05a7fdf2448435e81904b9a98d8a4a"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00002-of-00006.gguf", 19776064960,
                 "75079999eb3a492ad695f3466fd6a068a1cf1920980eac1c7f51406363fadf7a"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00003-of-00006.gguf", 19939989696,
                 "ea964e525922f36d3b984299c1a5bb8d896f50b9c2942364cd221c37863331f2"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00004-of-00006.gguf", 19682533472,
                 "2d95806d186597cb0ea32635c92f0b66a9a6afae1a399ff74b13aebaa4ac7a52"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00005-of-00006.gguf", 12719198624,
                 "3665b48c3bd46330780caf286ee40a087ac11499e5b7df8c943b098d10f426d4"),
                ("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf", 110595290816,
                 "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3")),
                  },
                  "prefix_tmpl": "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-{q}-", "model_name": "deepseek-v4.1-flash-1017-gsq-rco-coder",
                  "prefix": "dsv41-coder", "title": "DeepSeek V4.1 Flash 1017 GSQ-RCO Coder (ISTA-DASLab)",
                  "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                          "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                  "gb": 72},

    # AtomicChat's DeepSeek V4.1 Flash 1214 GSQ-RCO GGUFs (MIT; 2026-12-14): ISTA-DASLab's 1017 RCO per-tensor layouts
    # moved to the 1214 checkpoint, GSQ for the output layer.  7 shards a quant: shard 3 the Engram table alone (IQ4_NL,
    # 110.6 GB, the same bytes in every quant - setup links it from a quant set up before), the rest ~121 GB (IQ1_M) /
    # ~138 GB (IQ2_XXS) / ~182 GB (IQ2_XS) / ~193 GB (Q2_K-Fast).  Same engine path as v41; the Engram rows are read from
    # the SSD.  The repo's DeepSeek-V4.1-Flash-1214-DSpark.gguf is llama.cpp's dflash layout, not the drafter the engine
    # reads (Lucebox's deepseek41-dflash-draft): not downloaded; --dspark installs Lucebox's 1214 drafter (DSPARK_1214).  Pinned to the commit checked
    "v41-1214-gsq": {"repo": "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "quant": "IQ1_M",
                     "quants": ("IQ1_M", "IQ2_XXS", "IQ2_XS", "Q2_K-Fast"),
                     "revision": "1b39521753a0e10f9af9f232a2b3c9ce842c4a37",
                     "files_by_quant": {
        "IQ1_M": (("IQ1_M/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00007.gguf", 5779232,
                 "30c77997638e5dcff515f7653ea112e469901ee284594a60ca10a05bc6335e5c"),
                ("IQ1_M/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00007.gguf", 455086304,
                 "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
                ("IQ1_M/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00007.gguf", 110595290592,
                 "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
                ("IQ1_M/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00007.gguf", 32985007296,
                 "f1f75f1902bc38b4b529a8bf5aa201cbfeff0b65f863252fdc9a69de7b6a25d8"),
                ("IQ1_M/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00007.gguf", 32221841856,
                 "c2c9d58b1f379e9d792c69a4e39e55b3c43341e6d6faf258f168e46f7a8a0cd8"),
                ("IQ1_M/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00006-of-00007.gguf", 32085238592,
                 "6a424176f0221f9249a250d351b3fe886e5429bbfddcd35da64b883959ea3085"),
                ("IQ1_M/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00007-of-00007.gguf", 23125526112,
                 "d2dd519f7adf69251ef02a8a5c789f2e71000a09fb4259940b6b075cb22a84d6")),
        "IQ2_XXS": (("IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf", 5779232,
                 "6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00007.gguf", 455086304,
                 "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf", 110595290592,
                 "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00007.gguf", 37857465952,
                 "fe767d9528510fe33c1b41b0580cfbb66cfdbb8c1cae5c203542ca7bcc02fc09"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00007.gguf", 37282531776,
                 "fedaafc99b59a9366ea97a25bc9bc00e5c8e117fa1f6ce939f4921e0781f9417"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00006-of-00007.gguf", 36755743168,
                 "94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3"),
                ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00007-of-00007.gguf", 26039645760,
                 "5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e")),
        "IQ2_XS": (("IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00001-of-00007.gguf", 5779232,
                 "5ef51ba8a14107cb4d9f331f2cc2aa6135c35804747b59e8c71d39bf2e4182fa"),
                ("IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00002-of-00007.gguf", 455086304,
                 "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
                ("IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00003-of-00007.gguf", 110595290592,
                 "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
                ("IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00004-of-00007.gguf", 48206071360,
                 "0748bdc91ad7b6f1682f310576c588240c64092481d30266bfb9477ae97bc336"),
                ("IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00005-of-00007.gguf", 48308041888,
                 "adf70c61c3e41cbb74faab159f796ba5b3d4d86adca45f4c75db8427cd59b7a4"),
                ("IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00006-of-00007.gguf", 47699866560,
                 "827e3f0aeb9d9bfeaad5920a711c233ca7e1cf5771900fc5bfd91b2df8277e9d"),
                ("IQ2_XS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00007-of-00007.gguf", 36896523616,
                 "2e6b88991ec7d2a73e2b91520ecf08cc64d1d62ed2b3d599b43a80c132bb5b7d")),
        "Q2_K-Fast": (("Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00001-of-00007.gguf", 5779232,
                 "ae90552d2c00f310c0488c5fb4dc6819c1773b27c51b0fe40c9bf9ccec58b41c"),
                ("Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00002-of-00007.gguf", 455086304,
                 "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
                ("Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00003-of-00007.gguf", 110595290592,
                 "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
                ("Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00004-of-00007.gguf", 48968643904,
                 "6516c79565c8fe215890e872975281201458207124fb4ea69d700867d1e0ea53"),
                ("Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00005-of-00007.gguf", 48874817440,
                 "5221c75c3660224dc50ed5f585fba58c7407b885c9ab4faa050b14b0ddc1adb2"),
                ("Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00006-of-00007.gguf", 48209663168,
                 "6a6647d06d6c829b08c46d67513c93fa64372d4c729a2249dffd3508f19d990b"),
                ("Q2_K-Fast/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00007-of-00007.gguf", 46594336416,
                 "d7cfdb1dafd22b659466d27a4d3b67873d76bab1590d5dbb13fda52a254df845")),
                     },
                     "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-{q}-", "model_name": "deepseek-v4.1-flash-1214-gsq-rco",
                     "prefix": "dsv41-1214-gsq", "title": "DeepSeek V4.1 Flash 1214 GSQ-RCO",
                     "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                             "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                     "gb": 121, "gb_by_quant": {"IQ2_XXS": 138, "IQ2_XS": 182, "Q2_K-Fast": 193}},
    # ISTA-DASLab's DeepSeek V4.1 Flash 1214 GSQ-RCO GGUFs (MIT; 2026-12-22): root-level 5-shard backbones
    # (shard 1 metadata, shards 2-5 weights) plus one separate IQ4_NL Engram file (110.6 GB, identical for every quant).
    # --engram mxfp8 selects unsloth's pinned 202.8 GB checkpoint table instead, for every quant.  Unlike the 1017
    # layout the Engram file is not numbered as shard 6; iq_pack.py takes it with --engram (engram_file).
    # IQ1_M is 121.04 GB + Engram, IQ1_S 103.84 GB + Engram (52 Q1_0 expert tensors, type 41; the engine reads the
    # type since v1.3.322, now checked with this model), IQ2_XXS 138.81 GB + Engram.  Pinned 2026-12-30.
    "v41-1214-ista-gsq": {"repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "quant": "IQ1_M",
                          "quants": ("IQ1_M", "IQ1_S", "IQ2_XXS"),
                          "revision": "02631ea947c2548e52b520d72a8fe63d43804bf5",
                          "engram_file": "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
                          "engram_mxfp8": {"repo": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                                           "revision": "931179adaf9343a371ad5db25364c5e49b3a7cde",
                                           "file": ("engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file", 202758032592,
                                                    "74c016d8a6e0a60c42691bf811750b8de39001e46262bd93334d692270ebbb80")},
                          "files_by_quant": {
        "IQ1_M": (
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.gguf", 5779749,
             "d382675d3c36746e39bc332d8917df124b4f27c8383c4ae3700cf436d4dcbf60"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00005.gguf", 39906244064,
             "733b153bb47ba1e4e988f0ce4e293a2181c76379cdd8987342ef5aa204dc43e8"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00005.gguf", 39052700384,
             "d1847b0e7cffc0fca110de5107ecb17055c06dcce3140e84b30e28ad301291ca"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00005.gguf", 39715165312,
             "ce383262780b36df5e2ab1f0395b4c0eb0f95d37d1c722dfd5b543ab71f34665"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00005.gguf", 2359809152,
             "9d989b9513fee606692b72cbcd64ea443d99fec89cd634074c1beaa5f35fa105"),
            ("DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf", 110595290720,
             "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a")),
        "IQ1_S": (
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf", 5779749,
             "ff517301221edbf118db71da53ac416d99e2b0de1222eab9d75d633e1b44e3f2"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00002-of-00005.gguf", 20674880256,
             "57b587cdfea6fcb396cd8935a9accc7d696a062d7cf8c90e1861d28b364a806e"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00003-of-00005.gguf", 19119145088,
             "5579211f9f7efe8cbdeac62a7ddf322b614a2600f0dffb8a740be216036e30fe"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00004-of-00005.gguf", 39443632000,
             "888a290b3c3462187c3bd5ea44bc19c90c54f9e8decd8ebe8dad27ce1ec2e564"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00005-of-00005.gguf", 24596993728,
             "d7b32ac2e780d6fe4ccd9785c41d380df6c7b003d7d737f4f72c301152a15db8"),
            ("DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf", 110595290720,
             "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a")),
        "IQ2_XXS": (
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf", 5779751,
             "821a0a6fed78fd0e20cddb78a2fca1b48279dc68041f0d7d15b6b25dad69cbbf"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00005.gguf", 39822993184,
             "735a420392c1d334efeeb51d6e419aae7ddd8ed72489c8d2f9f35293933db723"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00005.gguf", 39185697280,
             "d1e2283185acfb61d0829f524f5397dbbdbdffaadd0491705c7b8415847099d7"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00005.gguf", 38856356416,
             "440ee858b909d66a2e1cb09a39dbda60901ad2a25ce2d919e777ff4249988735"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00005.gguf", 20934862400,
             "d94ab5ae0c9d0ec6807d1c47b485c1afd6af512b7202835c7ac459b63b4f4f5d"),
            ("DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf", 110595290720,
             "ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a")),
                          },
                          "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-{q}-",
                          "model_name": "deepseek-v4.1-flash-1214-ista-gsq-rco",
                          "prefix": "dsv41-1214-ista-gsq", "title": "DeepSeek V4.1 Flash 1214 GSQ-RCO (ISTA-DASLab)",
                          "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4",
                                  "STRATA_GLM_TAIL_SKIP_DISK": "1", "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                          "gb": 121, "gb_by_quant": {"IQ1_S": 104, "IQ2_XXS": 139}},
    # genomechan's DeepSeek V4.1 Flash 1214 Uncensored E312 (MIT, 2026-12-17; made for a DGX Spark): AtomicChat's Uncensored
    # GSQ-RCO IQ2_XXS with 312 of each layer's 384 experts kept (72 rarely routed ones out, no requantization), 113.6 GB
    # in six shards without the Engram table: ISTA-DASLab's IQ4_NL file of the same checkpoint beside them ("engram_from",
    # linked from v41-1214-ista-gsq when it is there) instead of unsloth's 208.9 GB Q8_0 the card names
    "v41-1214-e312": {"repo": "genomechan/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-E312-DGX-Spark-GGUF",
                      "quant": "IQ2_XXS", "quants": ("IQ2_XXS",),
                      "revision": "7d0657839db1265a7387994ed5770e412fa6c613",
                      "engram_from": "v41-1214-ista-gsq",
                      "engram_file": "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
                      "files_by_quant": {
        "IQ2_XXS": (
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-E312-00001-of-00006.gguf", 5779360,
             "29edaef117f4f37f6257e38e1ddf5e519c9cfa51f433dad239d6d4014b3e38be"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-E312-00002-of-00006.gguf", 455086304,
             "795aae3445cc01acb3ab27eab4a4b3a0a8f4916554a02a06f393fd74f41d6a28"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-E312-00003-of-00006.gguf", 31137889120,
             "c687e37a48cce1ca79e229cb0889475fc6c46b769d0c06583b2e0a6518edc54e"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-E312-00004-of-00006.gguf", 30564430080,
             "bca9e7d701d1864045dc41d152a397e401b0085c72aff983f0ca1a72f7c47df8"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-E312-00005-of-00006.gguf", 30112106752,
             "0e94b386333eb3317dc63f9d4aeafb4b5c6067447d3d081135ea29c35041dce1"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-E312-00006-of-00006.gguf", 21298194604,
             "4030849a2a11b48b2f2161f3bbf070390d194a0e68e0382a228585aa7becdeaa")),
                      },
                      "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-{q}-E312-",
                      "model_name": "deepseek-v4.1-flash-1214-uncensored-e312",
                      "prefix": "dsv41-1214-e312", "title": "DeepSeek V4.1 Flash 1214 Uncensored E312 (genomechan)",
                      "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                              "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                      "gb": 114},
    # unsloth's DeepSeek V4.1 Flash 1214 Dynamic GGUFs (2026-12-14): the llama.cpp layout of 1017's UD quants, which run on
    # the v41 path.  The last shard is the Engram table alone - IQ4_NL (110.6 GB) for UD-IQ1_S / UD-IQ1_M (the same file:
    # setup links it from a quant set up before), Q5_K (135.2 GB) for UD-IQ2_XXS; the rest 122.4 / 139.8 / 165.3 GB.
    # UD-IQ1_M is the default: 1017's pick for a 32 GB GPU + 96 GB RAM.  Pinned to the commit checked (2026-12-15)
    "v41-1214-ud": {"repo": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "quant": "UD-IQ1_M",
                    "quants": ("UD-IQ1_M", "UD-IQ1_S", "UD-IQ2_XXS"),
                    "revision": "d84dcdef7b153330554f89c54070152486b12b8f",
                    # (every other set of the repo at that commit by --quant too, its types checked from the headers
                    # before the download - tools/hf_quants.py; --quant list names them: unverified, beta)
                    "any_quant": "deepseek41",
                    "files_by_quant": {
        "UD-IQ1_S": (
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", 5782365,
             "db57d7c49eae10aeb69c8b15ebfe103716b22e8bebe247de19456f3396f8c6e8"),
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00005.gguf", 49120285760,
             "ca57e3c3ff9bb4181b349c55e8da6ccba8ee25fa8ae5366801a3c35d227a95c5"),
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00003-of-00005.gguf", 48899707968,
             "dc2afbeda2a6ffc1fa8a214efd8517c7f0a709885e1ae9cd8357dc29183231ce"),
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00004-of-00005.gguf", 24358546240,
             "389ee98fcaa99d103585c9bd869b8fbf9469b968697466a9b74333a79948481c"),
            ("UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf", 110595290592,
             "64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371"),
        ),
        "UD-IQ1_M": (
            ("UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf", 5782365,
             "0043c09c0d63783321477d5fafd0193f005630fb1c57e949b491e33548cbb183"),
            ("UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00002-of-00005.gguf", 49707334240,
             "36bc7270971093bad1e2300ef99302121973e85c5b124c96bbc5608fa4f406eb"),
            ("UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00003-of-00005.gguf", 49292779104,
             "630f1151db692d98b0f40d3c24c780233f741e5de2be0379454b51c57e3e3dc4"),
            ("UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00004-of-00005.gguf", 40803169120,
             "0d67a5048cb6c18923149553d6690c5baf0b7fa4870aaf356b88d43ffd06e751"),
            ("UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00005-of-00005.gguf", 110595290592,
             "64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371"),
        ),
        "UD-IQ2_XXS": (
            ("UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf", 5782365,
             "a8c9b1b8f47f2fbc3075988a8018fc18a65bb927c86aad9315143db7c36544d0"),
            ("UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00002-of-00006.gguf", 49955898528,
             "65de4f0f898ee8068f0817e8114f999dea63f4e06d51438632f0251a0f5627b0"),
            ("UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00003-of-00006.gguf", 49950677152,
             "bc677326ac1815424a424648bba16b00c9af13b1282c3ba9f45067f1265dd993"),
            ("UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00004-of-00006.gguf", 48971472032,
             "0ecbbb359fd4a513054055601ecd1b10b45d4fd8919960495f9aadeb7aafedb0"),
            ("UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00005-of-00006.gguf", 16419623840,
             "0ad37bcc349a6b025b689431a88cf6c90e60b2e7aa1649ba186225444c588773"),
            ("UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf", 135172021792,
             "f3bc6fdadc2a644899973fe3360753b521cf709faf2cf3b3d6ab8aea2efdc78e"),
        ),
                    },
                    "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-{q}-", "model_name": "deepseek-v4.1-flash-1214",
                    "prefix": "dsv41-1214", "title": "DeepSeek V4.1 Flash 1214 (unsloth)",
                    "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                            "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                    "gb": 140, "gb_by_quant": {"UD-IQ1_S": 122, "UD-IQ2_XXS": 165}},
    # orcarouter's DeepSeek V4.1 Flash 1214 abliterated (MIT, gated "auto": accept the terms on the repo's page with the
    # account setup's token is from; refusals removed - the card's disclaimer applies).  llama.cpp's layout as unsloth's:
    # shard 2 the Engram table alone (IQ4_NL, its own bytes), experts IQ1_S / IQ1_M / IQ2_XXS per layer.  Mix-128G only:
    # Mix-256G (235.8 GB in memory) is past a 32 GB GPU + 128 GB RAM
    "v41-1214-abl": {"repo": "orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF", "quant": "Mix-128G",
                     "quants": ("Mix-128G",),
                     "revision": "5eb4c98642af002456366f559d3b27419d2cc53b",
                     "files_by_quant": {
        "Mix-128G": (
            ("Mix-128G/DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00001-of-00005.gguf", 548776640,
             "9b3c015056f9e75055671f2856e6b34024721d9eb49697c4545b15ad7fff0898"),
            ("Mix-128G/DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00002-of-00005.gguf", 110595290592,
             "d90a83136e818002f95a8d57025748b87dcb2566a1572cd519f3f1a9db108277"),
            ("Mix-128G/DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00003-of-00005.gguf", 47934927328,
             "6d9b7eee64e56d480bc817652966587364d746e5feb94ab9f9d469da02c701cb"),
            ("Mix-128G/DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00004-of-00005.gguf", 47884362016,
             "d7fcfcf25c0139a19ca4ac3eed4a207ac30ed45d05e9e625bb6a8a8bf39b8709"),
            ("Mix-128G/DeepSeek-V4.1-Flash-1214-abliterated-Mix-128G-00005-of-00005.gguf", 17607926944,
             "d2632cae8fa114f92ad6e2e19960c889e959883743d5cdadc62ac69c7bc8ab99"),
        ),
                     },
                     "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-abliterated-{q}-",
                     "model_name": "deepseek-v4.1-flash-1214-abliterated",
                     "prefix": "dsv41-1214-abl", "title": "DeepSeek V4.1 Flash 1214 abliterated (orcarouter)",
                     "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                             "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                     "gb": 125},
    # AtomicChat's DeepSeek V4.1 Flash 1214 Uncensored GSQ-RCO (MIT, 2026-12; refusals edited out by its maker): v41-1214-gsq's
    # files with a rank-1 edit merged into 82 dense tensors (attn_output_b, ffn_down_shexp, 2 engram_kv), experts untouched.
    # Shards 1-3 (the Engram table, 111 GB) are v41-1214-gsq's own bytes, linked when that quant is set up (SAME_BYTES_REPOS);
    # shards 4-7 have the same names and sizes but other bytes.  The two builds with a Q2_K / Q3_K Engram table are left out
    "v41-1214-gsq-unc": {"repo": "AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF", "quant": "IQ1_M",
                         "quants": ("IQ1_M", "IQ2_XXS", "IQ2_XS", "Q2_K-Fast"),
                         "revision": "53ad6e0c5b747e9e882e6855289c1d16af5b6812",
                         "files_by_quant": {
        "IQ1_M": (
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00007.gguf", 5779232,
             "30c77997638e5dcff515f7653ea112e469901ee284594a60ca10a05bc6335e5c"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00007.gguf", 455086304,
             "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00003-of-00007.gguf", 110595290592,
             "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00004-of-00007.gguf", 32985007296,
             "faf348fcb2dda1b101a780c2278fb1297585b3439a881180a0870598a3204b06"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00005-of-00007.gguf", 32221841856,
             "eb027d6e37d6fd3a5b3e519f4dc8e2de710e69e04b1017f5503a963df105f953"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00006-of-00007.gguf", 32085238592,
             "0843c487f980fb6c8a5e8ddb983c652ad231a5ea4791d198a847292b065eaef1"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00007-of-00007.gguf", 23125526112,
             "0f7983dccf0135fa46d888d04777cd3a1b4739da66f5de981eafa60370eecf5e"),
        ),
        "IQ2_XXS": (
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00007.gguf", 5779232,
             "6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00007.gguf", 455086304,
             "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf", 110595290592,
             "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00004-of-00007.gguf", 37857465952,
             "39ce17dfcb4b96aa4d7cc4d46fd5f8d42545f154943b234008bb1589006746c2"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00005-of-00007.gguf", 37282531776,
             "4ea768091908ab3cd2109fb72da2a551401ad1560dd4bfce8b5ed41beaef1346"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00006-of-00007.gguf", 36755743168,
             "c1d54cb8c09d764cd831525adc0e3511c79c3cc2f0e181a1ad2cb1849cfcd6fa"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00007-of-00007.gguf", 26039645760,
             "36fc2ac30d44eee1025c250cd19218ffeaf12418dd17d5704fe05ff27bf70acd"),
        ),
        "IQ2_XS": (
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00001-of-00007.gguf", 5779232,
             "5ef51ba8a14107cb4d9f331f2cc2aa6135c35804747b59e8c71d39bf2e4182fa"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00002-of-00007.gguf", 455086304,
             "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00003-of-00007.gguf", 110595290592,
             "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00004-of-00007.gguf", 48206071360,
             "5ed8039e0d981727731e417130c085fda9417e2a9b532cf5196f514b101af30d"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00005-of-00007.gguf", 48308041888,
             "9bad3325918997991598b67483e225a7f2d2fedf3dde526aaad1505c7372b805"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00006-of-00007.gguf", 47699866560,
             "2f6c5fcc35608e2f1589746d87f60aa27820a12433beeb08e46ad3f70ea709cc"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XS-00007-of-00007.gguf", 36896523616,
             "0ed2ca84572b5dfa27ae46d089b3c70d6ec94ac556963da5f58fd04ccc3df8d8"),
        ),
        "Q2_K-Fast": (
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00001-of-00007.gguf", 5779232,
             "ae90552d2c00f310c0488c5fb4dc6819c1773b27c51b0fe40c9bf9ccec58b41c"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00002-of-00007.gguf", 455086304,
             "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00003-of-00007.gguf", 110595290592,
             "b3540b5769fe93263ecaad4d231cfc66cc68bc777b9f333193ba228578530b93"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00004-of-00007.gguf", 48968643904,
             "215d0a7dae6c7b23c65f34e57a9a931a40621eb466936c13bf5ad5df1a6b4c6f"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00005-of-00007.gguf", 48874817440,
             "27741c24e91591ed201affdede433ed9183a9cd0f62c0afd8e7c99acce370f8f"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00006-of-00007.gguf", 48209663168,
             "700221b44746a0ab7c95b4d3f8c8f7b0e5a1b40fe4bdfa434a40bbe39d25feb0"),
            ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00007-of-00007.gguf", 46594336416,
             "fc1c5a98e17d045da8035c3be72424f8dce8d22fc9d205f1ace8f23170e67654"),
        ),
                         },
                         "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-{q}-",
                         "model_name": "deepseek-v4.1-flash-1214-uncensored-gsq-rco",
                         "prefix": "dsv41-1214-gsq-unc", "title": "DeepSeek V4.1 Flash 1214 Uncensored GSQ-RCO (AtomicChat)",
                         "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                                 "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                         "gb": 121, "gb_by_quant": {"IQ2_XXS": 138, "IQ2_XS": 182, "Q2_K-Fast": 193}},
    # The same GSQ-RCO IQ1_M with huihui-ai's abliterated attn_output_b / ffn_down_shexp in layers 8-28 (42 tensors, the
    # layers of their own UD-IQ1_M): their 5.4 GB patch over v41-1214-gsq's files, by tools/gguf_tensor_patch.py into
    # <quant>-huihui/ (3 shards written, 97 GB; the others linked).  The decoded patch is byte for byte the tensors of
    # huihui-ai's finished UD-IQ1_M (2026-12-24); the 3 results are pinned
    "v41-1214-gsq-hh": {"repo": "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "quant": "IQ1_M", "quants": ("IQ1_M",),
                        "revision": "1b39521753a0e10f9af9f232a2b3c9ce842c4a37",
                        "tensor_patch": {
                            "repo": "huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF",
                            "revision": "7b26e8940a3041b479f1d328ab4450b42e79fd92",
                            "file": ("patch-unsloth/patch-unsloth-Q8/Huihui-DeepSeek-V4.1-Flash-1214-patch-Q8.gguf", 5399315776,
                                     "01acd7dfd80434f4a6c53aba135ff8fc7f499dc4a002f7a54bafcc47f392c480"),
                            "key": ("patch-unsloth/patch-unsloth-Q8/Huihui-DeepSeek-V4.1-Flash-1214-patch-Q8.gguf.key", 64,
                                    "fb479f77ad98a6f1c6765516111b421bc68bcc71c03b540b9019addf7f5e012f"),
                            "blocks": "8-28", "suffix": "-huihui",
                            "out": {4: "1eec70e4aab1f21b169291aea0ac94265e200358362eae6a77c29dc78ed37d20",
                                    5: "bc0ff36e27b06308020d7ab375b60da7f4594881d572a62b0b7d9ea0f9ef3b08",
                                    6: "d05ee6aa7be4983105dd3a5ef0f45cfdc8b4dbf4a735869549cd332b0a16c978"}},
                        "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-{q}-",
                        "model_name": "deepseek-v4.1-flash-1214-abliterated-gsq-rco",
                        "prefix": "dsv41-1214-gsq-hh", "title": "DeepSeek V4.1 Flash 1214 GSQ-RCO (AtomicChat) + huihui-ai's abliteration",
                        "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                                "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                        "gb": 121},
    # huihui-ai's DeepSeek V4.1 Flash 1214 abliterated (MIT, 2026-12-22; refusals removed - the card's warnings apply):
    # unsloth's UD-IQ1_M / UD-IQ1_S with the refusal direction taken out of layers 8-28, experts untouched.  Shards 4
    # and 5 (the last experts and the Engram table, 151 GB) are unsloth's own bytes (the same SHA-256): a setup that has
    # --model v41-1214-ud's set of the same quant hard-links them (SAME_BYTES_REPOS) and downloads shards 1-3 (99 GB)
    "v41-1214-huihui": {"repo": "huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF", "quant": "UD-IQ1_M",
                        "quants": ("UD-IQ1_M", "UD-IQ1_S"),
                        "revision": "e0aae218a84052ca00acb463398ef09f28c11b2a",
                        "files_by_quant": {
        "UD-IQ1_M": (
            ("unsloth/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf", 5782368,
             "4bd4af9b01e1852ef25163f3b5915749976cd4710d695146ea9531f5c35b7ad8"),
            ("unsloth/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00002-of-00005.gguf", 49707334496,
             "cfbf61b24a392840a9f843da897a7438622b5a062c73f262697972e7989acc41"),
            ("unsloth/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00003-of-00005.gguf", 49292779488,
             "298770be1b9b7660e5551e6ffd9ef7d1c458a5b3273e6101efcfcf2478196a1a"),
            ("unsloth/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00004-of-00005.gguf", 40803169120,
             "0d67a5048cb6c18923149553d6690c5baf0b7fa4870aaf356b88d43ffd06e751"),
            ("unsloth/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00005-of-00005.gguf", 110595290592,
             "64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371"),
        ),
        "UD-IQ1_S": (
            ("unsloth/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", 5782368,
             "334a8fc65f282a19b6e9b1eaae0e87e2f4752f1455c2f819e6566b04d4bacef3"),
            ("unsloth/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00005.gguf", 49120286048,
             "a6a5889f11afa63fd6aecd173cdfbce7e792a924cdbd6dc83edcd47dcc9584f2"),
            ("unsloth/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00003-of-00005.gguf", 48899708320,
             "50b4586dd6dbcc10325223c60519cde77e3e93ebed400f4b49113e27ea921c64"),
            ("unsloth/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00004-of-00005.gguf", 24358546240,
             "389ee98fcaa99d103585c9bd869b8fbf9469b968697466a9b74333a79948481c"),
            ("unsloth/UD-IQ1_S/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf", 110595290592,
             "64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371"),
        ),
                        },
                        "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-{q}-", "model_name": "deepseek-v4.1-flash-1214-abliterated",
                        "prefix": "dsv41-1214-hh", "title": "DeepSeek V4.1 Flash 1214 abliterated (huihui-ai)",
                        "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                                "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                        "gb": 140, "gb_by_quant": {"UD-IQ1_S": 122}},
    # AtomicChat's DeepSeek V4.1 Flash 1214 GGUFs (MIT, 2026-12-14): the repo beside GSQ-RCO.  Atomic-IQ2_XXS (213.5 GB:
    # the Engram table in shard 3, 64.5 GB) and AD-IQ1_M (261.5 GB: shard 3 the Engram table, 110.6 GB, its own bytes).
    # The local folder is the quant's name (the repo's IQ2_XXS/ is Atomic-IQ2_XXS here).  Pinned to the commit checked
    "v41-1214-atomic": {"repo": "AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF", "quant": "Atomic-IQ2_XXS",
                        "quants": ("Atomic-IQ2_XXS", "AD-IQ1_M"),
                        "revision": "b26cf7244a61c4590c8940ab4421694f4a483e33",
                        "files_by_quant": {
        "Atomic-IQ2_XXS": (
            ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-Atomic-IQ2_XXS-00001-of-00007.gguf", 5779232,
             "6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff"),
            ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-Atomic-IQ2_XXS-00002-of-00007.gguf", 542996704,
             "c516e804946f598f5bed1c569ba7194adc55524be1b525b73bd93035d7176801"),
            ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-Atomic-IQ2_XXS-00003-of-00007.gguf", 64513919616,
             "22c9b164d81537c9440d5cdd947264530ef76a56ba5c8d7a4fbf77509d32a218"),
            ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-Atomic-IQ2_XXS-00004-of-00007.gguf", 47368486240,
             "e900da4c52ad320069e59bb760c8f8156fc6df188ae9e1f94f98667a7e44e2d7"),
            ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-Atomic-IQ2_XXS-00005-of-00007.gguf", 47605430912,
             "2874d3777d6ad1e582e16a72dbfa12a94e734f3ed344c4264c4f34c6656b05d4"),
            ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-Atomic-IQ2_XXS-00006-of-00007.gguf", 47460328352,
             "b2f5190adf5aad48a2117e4603222a65910a81e123fa791ed9be4f107f2a9d27"),
            ("IQ2_XXS/DeepSeek-V4.1-Flash-1214-Atomic-IQ2_XXS-00007-of-00007.gguf", 6015173792,
             "3a573bb30e1aa798cf3b4ca4d52b70efd1a81e8af8fa8f42b8843a19dc4a3300"),
        ),
        "AD-IQ1_M": (
            ("AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-00001-of-00007.gguf", 5779232,
             "30c77997638e5dcff515f7653ea112e469901ee284594a60ca10a05bc6335e5c"),
            ("AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-00002-of-00007.gguf", 703303904,
             "aadfe2e773604091b523cf66b77e4dcd0dbe8821e941da655127c8cdf584fb26"),
            ("AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-00003-of-00007.gguf", 110595290592,
             "3ce217f45ad13cd81cb8d167226315132f5b6c9a569afec2ae4ce63707a3e0a3"),
            ("AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-00004-of-00007.gguf", 47791621344,
             "fb76ceda86e7e3265f16f25d4df2ebfac7ca38cf659caa42f98a14bef89eed74"),
            ("AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-00005-of-00007.gguf", 47666234368,
             "5e85385cde8a364b7cd3066386499dd3aa4519223a1fb9b19634aa99c987f541"),
            ("AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-00006-of-00007.gguf", 46749793184,
             "7df0b7a0a8bc6c9e761abc1bcc128700cedcedc6a493ee2151f8da691ed126a1"),
            ("AD-IQ1_M/DeepSeek-V4.1-Flash-1214-AD-IQ1_M-00007-of-00007.gguf", 7980348288,
             "49a7022fb22f154a186f949030e00a9db07f26a45373d9ab4f6ecb3820f0ca86"),
        ),
                        },
                        "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-{q}-", "model_name": "deepseek-v4.1-flash-1214-atomic",
                        "prefix": "dsv41-1214", "title": "DeepSeek V4.1 Flash 1214 (AtomicChat)",
                        "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                             "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                        "gb": 149, "gb_by_quant": {"AD-IQ1_M": 151}},
    # peasantsmith's DeepSeek V4.1 Flash 1214 Maya GGUFs (MIT, 2026-12-16): Maya-XS (IQ1_S experts, 278.1 GB) and Maya-S
    # (IQ2_XXS, 310.6 GB); the last two shards (80.6 GB each) hold the Engram table.  Pinned to the commit checked
    "v41-1214-maya": {"repo": "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF", "quant": "Maya-XS",
                      "quants": ("Maya-XS", "Maya-S"),
                      "revision": "44dab04ab9dabc68f7edc097e20ce43105bc9b1a",
                      "files_by_quant": {
        "Maya-XS": (
            ("Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00001-of-00005.gguf", 47592530496,
             "ed566685e50f25c854979ef00038eb2759f141a7c9803fbd32d1e3b9d8ace932"),
            ("Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00002-of-00005.gguf", 47886741408,
             "572adff86855eae959c7047c7aa24dbc3db54a03569464b708dbe90c730c7fe7"),
            ("Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00003-of-00005.gguf", 21359426432,
             "3b06f4d595663b54998d3a819d88d90bf29a39617a21cf616cb2c2f25652f5df"),
            ("Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf", 80641295472,
             "eb5522d10145c7fe7a292fd80d192d04695405ad875e17c33d224395d366d20a"),
            ("Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf", 80643503412,
             "f8312f9dbc60ce6442840e0dc6c3bb34c8d57b7d171d5fffc0e68a0a8d81f72c"),
        ),
        "Maya-S": (
            ("Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00001-of-00006.gguf", 47502366464,
             "75cd5c01adbb889bb8c47654c4abadfa6db3cf59137e6f1f3a2220379f033b10"),
            ("Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00002-of-00006.gguf", 47964269056,
             "d02610e6190d5d9c3c5479d39f7d812904a994dd8e3d0d77e0d932f32f565bb0"),
            ("Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00003-of-00006.gguf", 47955645344,
             "6c7606e90bc4e247f4b432dbda2c15c9fe79d25720e229774e9e9621795708a3"),
            ("Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00004-of-00006.gguf", 5893087808,
             "3ba2b18527180c9205ef79946f184ad86cd5c3e9c2321e1e3acea43938a36405"),
            ("Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00005-of-00006.gguf", 80641295472,
             "8eed2ce41ba40ac28459bbecb7973ed6b4fb3973a1900cad31e9baa29eec3e71"),
            ("Maya-S/DeepSeek-V4.1-Flash-1214-Maya-S-IQ2_XXS-00006-of-00006.gguf", 80643503412,
             "98b00639b9d132890c37f01d899e9461d1fc5467e42601022d9840c19055ef2d"),
        ),
                      },
                      "prefix_tmpl": "DeepSeek-V4.1-Flash-1214-{q}-", "model_name": "deepseek-v4.1-flash-1214-maya",
                      "prefix": "dsv41-1214", "title": "DeepSeek V4.1 Flash 1214 Maya (peasantsmith)",
                      "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1",
                             "STRATA_GLM_ROUTE_AFFINITY_RAM": "0.08"},
                      "gb": 117, "gb_by_quant": {"Maya-S": 150}},
    # zephel01's 16 GB GPU + 64 GB RAM quants of the two Qwen3.5-MoE 122B models (the files at the repo's top level;
    # the quant names the local folder).  Ornith's NextN drafter is in its second shard: the engine reads it there
    "ornith": {"repo": "zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF", "quant": "IQ3_XXS-B", "quants": ("IQ3_XXS-B", "24G64G", "32G128G", "16G64G"),
               "folder": "", "prefix_file": "Ornith-1.5-122B-IQ3_XXS-B-", "model_name": "ornith-1.5-122b",
               "prefix": "ornith", "title": "Ornith-1.5-122B", "env": {}, "gb": 52, "pack_args": [],
               "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
               # (--quant 24G64G: the IQ4_XS file for a 24-32 GB GPU + 64 GB RAM, 2026-11-08)
               "variants": {"IQ3_XXS-B": {"vram": 16, "ram": 64},
                            "24G64G": {"repo": "zephel01/Ornith-1.5-122B-IQ4_XS-24G64G-GGUF",
                                       "prefix_file": "Ornith-1.5-122B-24G64G-", "gb": 69, "vram": 24, "ram": 64},
                            # (--quant 32G128G: Ornith-1.5-397B, 10 experts a token, for a 32 GB GPU + 128 GB RAM, 2026-11-09)
                            "32G128G": {"repo": "zephel01/Ornith-1.5-397B-IQ2_XXS-32G128G-GGUF",
                                        "prefix_file": "Ornith-1.5-397B-32G128G-", "model_name": "ornith-1.5-397b",
                                        "title": "Ornith-1.5-397B", "gb": 114, "vram": 32, "ram": 128},
                            # (--quant 16G64G: Ornith-1.5-397B with a lighter dense part (Q5_K / IQ4_XS) so 128K starts on a
                            # 16 GB GPU + 64 GB RAM, 2026-11-12, #44; ~9 tok/s, SSD-bound - the 122B is ~5x faster)
                            "16G64G": {"repo": "zephel01/Ornith-1.5-397B-IQ2_XXS-16G64G-GGUF",
                                       "prefix_file": "Ornith-1.5-397B-16G64G-", "model_name": "ornith-1.5-397b",
                                       "title": "Ornith-1.5-397B", "gb": 111, "vram": 16, "ram": 64}}},
    # Ornith-1.5-35B-A3B (same qwen35moe engine path): the official GGUFs, one file a quant at the repo's top level.
    # For an 8-16 GB GPU (2026-11-12, RTX 5090 capped: Q4_K_M decode 156 / 209 / 262 tok/s at 8 / 12 / 16 GB, llama.cpp
    # 106 / 133 / 173); NextN drafter from the file
    "ornith35": {"repo": "ornith-ai/Ornith-1.5-35B-A3B-GGUF", "quant": "Q4_K_M", "quants": ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"),
                 "folder": "", "prefix_tmpl": "Ornith-1.5-35B-{q}.", "model_name": "ornith-1.5-35b-a3b",
                 "prefix": "ornith35", "title": "Ornith-1.5-35B-A3B", "env": {}, "gb": 22, "pack_args": [],
                 "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
    # peculiar-ragdoll's Cyber-Tiel-Coder-35B-A3B (MIT; a security / coding fine-tune of huihui's abliterated
    # Ornith-1.5-35B-A3B, the "Sharp" chat template in the GGUF): unsloth-made UD files with the NextN block, one a quant
    # at the repo's top level, pinned to the commit checked.  Same engine path as ornith35 (its F32 ssm_alpha / beta take
    # the F32 path, v1.3.243).  2026-12-03, RTX 5090, 32K, 512 tokens greedy, decode code / Japanese: UD-Q4_K_XL 344.6 /
    # 326.6 tok/s (27.5 GB), UD-IQ3_XXS 362.9 / 317.5 (18.7 GB), 81% of the NextN drafts accepted; the card's sampling
    "cyber-tiel-35b": {"repo": "peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP", "quant": "UD-Q4_K_XL",
                       "quants": ("UD-Q4_K_XL", "UD-IQ3_XXS"),
                       "revision": "04b28a94b55965c0124c87c4096e141017116338",
                       "files_by_quant": {
                           "UD-Q4_K_XL": (("Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf", 22749880640,
                                           "0bbcf3cc9be4c976bad20e641baf629dad9c178d39ebdc9cd72129179943c06a"),),
                           "UD-IQ3_XXS": (("Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf", 13600579904,
                                           "d60adb32312166b49ceffbd10aed297aee69626b45ec4e720700450ee048bd0e"),)},
                       "folder": "", "prefix_tmpl": "Cyber-Tiel-Coder-35B-A3B-MTP-{q}.",
                       "model_name": "cyber-tiel-coder-35b-a3b", "prefix": "cyber-tiel-35b",
                       "title": "Cyber-Tiel-Coder-35B-A3B", "env": {}, "gb": 23, "gb_by_quant": {"UD-IQ3_XXS": 14},
                       "pack_args": [], "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
    # OpenBMB's MiniCPM-o 5.5 (Apache-2.0): the language model of a full-duplex speech / vision model, Qwen3.5-35B-A3B's
    # layout (gguf arch qwen35moe, ornith35's engine path; no NextN block in the files: n-gram drafts).  Text and tools
    # only: the vision / audio / tts / token2wav files are not used.  Thinking is off unless a request asks for it (the
    # maker's default; serve/frontend.py minicpmo).  The repo's LCO-* files (experts packed for the maker's own runtime,
    # blk.N.moe_exps_packed) are not read here
    "minicpmo55": {"repo": "openbmb/MiniCPM-o-5_5-gguf", "quant": "Q4_K_M", "quants": ("Q4_K_M", "mix_q3gud_im", "Q8_0"),
                   "revision": "002d2dcc2976b2a8619b6ee9d8fd6e9898a9557b",
                   "files_by_quant": {
                       "Q4_K_M": (("MiniCPM-o-5_5-Q4_K_M.gguf", 21166323776,
                                   "20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b"),),
                       "mix_q3gud_im": (("MiniCPM-o-5_5-mix_q3gud_im.gguf", 15504013792,
                                         "7354163f4b4a0bead0727d789b60d503c025357b6de007182a42f5a128bd6f66"),),
                       "Q8_0": (("MiniCPM-o-5_5-Q8_0.gguf", 36902474176,
                                 "daac3b0b06c8f5b0c87d84dab83f60ea3c2008b02d5b2fc1c274c75e34a9ae57"),)},
                   "folder": "", "prefix_tmpl": "MiniCPM-o-5_5-{q}.", "model_name": "minicpm-o-5.5",
                   "prefix": "minicpmo55", "title": "MiniCPM-o 5.5", "env": {}, "gb": 22,
                   "gb_by_quant": {"mix_q3gud_im": 16, "Q8_0": 37}, "pack_args": [], "text_only": True,
                   "chat_template": MINICPMO55_TEMPLATE,
                   "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
    # Qwen4-35B-A3B (Qwen, Apache-2.0; gguf arch qwen4exp - Qwen3.8-Flash-Next's engine path, n_embd 2048, PLE on layer
    # 1): unsloth's GGUFs, a folder a quant of two shards whose shard 2 holds only the n-gram (PLE) table, the same
    # 11.5 GB IQ4_NL table its engram/ folder ships once - setup takes that file in place of shard 2 (tools/iq_pack.py
    # finds it beside shard 1 and writes ple_table.txt).  The table's rows are read from the SSD (direct reads and a row
    # cache), never from VRAM.  Text only; the MTP block in shard 1 is not run (n-gram drafts).  Pinned to the commit
    # checked.  2026-12-04, RTX 5090, all in VRAM, 4K prompt + 512 greedy, decode median of 3: UD-Q4_K_XL 220.9 tok/s
    # (~25 GB of VRAM), UD-IQ2_XXS 240.5 (~12 GB); ggml-org's Q4_K_M 222.0 (~23 GB)
    "qwen4-35b": {"repo": "unsloth/Qwen4-35B-A3B-GGUF", "quant": "UD-Q4_K_XL", "quants": ("UD-Q4_K_XL", "UD-IQ2_XXS"),
                  "revision": "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
                  "files_by_quant": {
                      "UD-Q4_K_XL": (("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 25096552544,
                                      "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce"),
                                     ("engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", 11520258240,
                                      "da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b")),
                      "UD-IQ2_XXS": (("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", 11876524128,
                                      "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b"),
                                     ("engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", 11520258240,
                                      "da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b"))},
                  "folder": "", "prefix_tmpl": "Qwen4-35B-A3B-{q}-", "model_name": "qwen4-35b-a3b", "prefix": "qwen4-35b",
                  "title": "Qwen4-35B-A3B", "env": {}, "gb": 26, "gb_by_quant": {"UD-IQ2_XXS": 12},
                  "pack_args": ["--fast"], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # the same model from ggml-org (llama.cpp's own conversion): three shards a quant since its 2026-12-07 re-upload (shard 1
    # the metadata only, shard 2 the n-gram table at IQ4_NL + most of the experts, shard 3 the rest), pinned to the commit
    # checked.  Before that it was one file with the table inside (Q5_0 at Q4_K_M, Q8_0 at Q8_0), a commit since removed
    "qwen4-35b-ggml": {"repo": "ggml-org/Qwen4-35B-A3B-GGUF", "quant": "Q4_K_M", "quants": ("Q4_K_M", "Q8_0"),
                       "revision": "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11",
                       "files_by_quant": {
                           "Q4_K_M": (("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10948032,
                                       "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"),
                                      ("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", 27989660224,
                                       "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"),
                                      ("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", 4897230240,
                                       "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7")),
                           "Q8_0": (("Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf", 10948032,
                                     "b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97"),
                                    ("Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf", 42619392576,
                                     "3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7"),
                                    ("Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf", 6373625248,
                                     "1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d"))},
                       "folder": "", "prefix_tmpl": "Qwen4-35B-A3B-{q}-", "model_name": "qwen4-35b-a3b",
                       "prefix": "qwen4-35b-ggml", "title": "Qwen4-35B-A3B", "env": {}, "gb": 33,
                       "gb_by_quant": {"Q8_0": 50}, "pack_args": ["--fast"],
                       "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # Blackfrost-AI's Dark-Frost-35B (Apache-2.0, an experimental Qwen4-35B-A3B derivative; the repo asks to agree to its
    # terms on Hugging Face first - setup sends the token): only layer 1's PLE bridge is retuned (blk.1.ple_*, BF16 / F16),
    # the experts, the table and Qwen's 12-07 MTP block (blk.40, in shard 1) as Qwen's.  unsloth's layout: shard 2 is the
    # n-gram table only (IQ4_NL, the same rows as unsloth's engram/ file), gate / up experts IQ4_XS.  Same engine path as
    # qwen4-35b.  2026-12-09, RTX 5090, 32K, 512 tokens greedy, mean of 2: code n-gram 260.2 / MTP 356.1 / DFlash 2
    # 339.7 tok/s, Japanese 256.1 / 280.0 / 260.3, 4K prompt 3,651 tok/s, ~24 GB of VRAM - the MTP block is the default
    "dark-frost-35b": {"repo": "Blackfrost-AI/Dark-Frost-35B-GGUF", "quant": "UD-IQ4_XS", "quants": ("UD-IQ4_XS",),
                       "revision": "0064976a00cf90a715ae3da5b20127b99ec52baf",
                       "files_by_quant": {
                           "UD-IQ4_XS": (("UD-IQ4_XS/Dark-Frost-35B-UD-IQ4_XS-00001-of-00002.gguf", 20516282624,
                                          "fca4bdf9fb3cc5c8a52c1672ff2067f24a8974e5bf299ee8e5d7589355ea6c34"),
                                         ("UD-IQ4_XS/Dark-Frost-35B-UD-IQ4_XS-00002-of-00002.gguf", 11520261024,
                                          "d9ec6054a68d5a9b54b9607ac06d26a49c95a59f173cdcc43545b3b11f1e106f"))},
                       "folder": "", "prefix_tmpl": "Dark-Frost-35B-{q}-", "model_name": "dark-frost-35b",
                       "prefix": "dark-frost-35b", "title": "Dark-Frost-35B", "env": {}, "gb": 33,
                       "pack_args": ["--fast"], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # pentacoxian-dev's Qwen4-35B-A3B-LangCohesive-v3.7 (Apache-2.0): Qwen4-35B-A3B with edits for answers that stay in
    # the asked language (lm_head rank-1, some mlp.gate layers, o_proj); its "Pro" GGUFs keep sensitive tensors at a
    # higher precision.  One file with the n-gram table inside (Q5_0); the MTP block is Qwen's earlier one (before
    # 12-07).  2026-12-09, RTX 5090, 32K, 512 tokens greedy, mean of 2: code n-gram 282.6 / MTP 330.0 / DFlash 2 371.6
    # tok/s, Japanese 272.7 / 284.4 / 276.8, 4K prompt 3,691 tok/s, ~26 GB of VRAM - DFlash 2 where it fits (its
    # IQ3_S-Pro / IQ3_XXS-Pro are not checked)
    "langcohesive-35b": {"repo": "pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF", "quant": "Q4_K_M-Pro",
                         "quants": ("Q4_K_M-Pro",),
                         "revision": "7f0b054289471dc83125d54fc20238408c7d52e2",
                         "files_by_quant": {
                             "Q4_K_M-Pro": (("Qwen4-35B-A3B-LangCohesive-v3.7-Q4_K_M-Pro.gguf", 36621767072,
                                             "943f6b2dd030f25803f72ed50686816fca960a20c90b059262b592da6320ccb3"),)},
                         "folder": "", "prefix_tmpl": "Qwen4-35B-A3B-LangCohesive-v3.7-{q}.",
                         "model_name": "langcohesive-35b", "prefix": "langcohesive-35b",
                         "title": "Qwen4-35B-A3B-LangCohesive-v3.7", "env": {}, "gb": 37,
                         "pack_args": ["--fast"], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO GGUFs (Apache-2.0): Qwen's weights quantized with GSQ (a learned rotation +
    # GPTQ-style rounding) and per-tensor allocations (RCO); Qwen's 12-07 MTP block in shard 1 (the repo patched its
    # files in place).  No shard 2 is uploaded: the n-gram table is ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf (21.8 GB, also a
    # BF16 copy), which tools/iq_pack.py finds beside shard 1.  2026-12-09, RTX 5090, 32K, 512 tokens greedy, mean of 2,
    # IQ3_XXS: code n-gram 286.6 / MTP 383.1 / DFlash 2 381.2 tok/s, Japanese 279.4 / 296.4 / 290.7, 4K prompt
    # 3,434 tok/s, ~19 GB of VRAM - the MTP block is the default
    "qwen4-35b-gsq": {"repo": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "quant": "IQ3_XXS",
                      "quants": ("IQ3_XXS", "IQ2_S", "IQ3_S"),
                      "revision": "5ad37d0645bfce69cab202c1077fad1243e25bed",
                      "files_by_quant": {
                          "IQ3_XXS": (("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15537914144,
                                       "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
                                      ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616,
                                       "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")),
                          "IQ2_S": (("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf", 13386391840,
                                     "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"),
                                    ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616,
                                     "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")),
                          "IQ3_S": (("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16613949728,
                                     "4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6"),
                                    ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616,
                                     "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"))},
                      "folder": "", "prefix_tmpl": "Qwen4-35B-A3B-GSQ-RCO-{q}-", "model_name": "qwen4-35b-a3b-gsq",
                      "prefix": "qwen4-35b-gsq", "title": "Qwen4-35B-A3B GSQ-RCO", "env": {}, "gb": 38,
                      "gb_by_quant": {"IQ2_S": 36, "IQ3_S": 39},
                      "pack_args": ["--fast"], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # skillbridge's Qwen4-35B-A3B-ja-clean (satost112/Qwen4-35B-A3B-ja-clean, Apache-2.0, 2026-12-08): Qwen4-35B-A3B with
    # lm_head and layers 34-39's attention projections (q/k/v/o, the delta net's in_proj_z / out_proj) re-trained so a
    # Japanese answer stays Japanese - the experts, layers 0-33 and the MTP block untouched.  Its repo is BF16
    # safetensors (70 GB); setup takes the 4 of its 33 shards that hold those tensors (13 GB, "hf_files") and writes them
    # over unsloth's file of the same quant (qwen4-35b's, downloaded or found in its folder): tools/q4_overlay.py, Q8_0
    # there (UD-Q4_K_XL keeps these projections Q8_0; the head Q6_K -> Q8_0), unsloth's n-gram table linked beside.
    # Measured 2026-12-09 (bench/jaclean, below in docs/MANUAL.md)
    "qwen4-35b-ja": {"repo": "satost112/Qwen4-35B-A3B-ja-clean", "quant": "UD-Q4_K_XL", "quants": ("UD-Q4_K_XL", "UD-IQ2_XXS"),
                     "revision": "9f4c8d2cf062098499558ab7fb4307ef39143a60", "ja_overlay": "qwen4-35b",
                     "hf_files": (("config.json", 3831,
                                   "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"),
                                  ("model-00030-of-00033.safetensors", 3221242576,
                                   "e740b7b0c20952d7b1469da82fe041473f8e5527b93f71781b4c894050ffc865"),
                                  ("model-00031-of-00033.safetensors", 3990681344,
                                   "9d2e6a3fc221ceac62ce3cf331059a853ce613ffe7a535d9ec997a0563ea9a01"),
                                  ("model-00032-of-00033.safetensors", 3983571640,
                                   "5609a14bf15737ee9bc80e245c996da6ace3a78c702a538fc013dbfc9e2596d7"),
                                  ("model-00033-of-00033.safetensors", 1775812056,
                                   "b2a134ed40a49702d38757fa8a87a61a15d9e644f639ad47868ca7685486d735")),
                     "folder": "", "prefix_tmpl": "Qwen4-35B-A3B-ja-clean-{q}-", "model_name": "qwen4-35b-a3b-ja-clean",
                     "prefix": "qwen4-35b-ja", "title": "Qwen4-35B-A3B-ja-clean", "env": {"STRATA_LANG": "ja-auto"}, "gb": 25,
                     "gb_by_quant": {"UD-IQ2_XXS": 12},
                     "pack_args": ["--fast"], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # Agnes-AI's Agnes-3.1-Flash (Apache-2.0): Qwen4-35B-A3B's architecture (qwen4exp) with 48 layers - by its weights a
    # fine-tune of Qwen4-35B-A3B that holds layers 16-19 three times - so the same engine path.  Numaro's NumaroQ GGUFs,
    # pinned to the commit checked: a folder a quant of two shards, shard 2 the n-gram table only (the same bytes in every
    # quant), the MTP block blk.48 in shard 1.  2027-01-01, RTX 5090, 32K, up to 512 greedy
    # tokens, MTP drafts: Q4_K_M 250-661 tok/s (Japanese - rewriting a file), IQ3_S 250-580 (held to 24 GB: 246-488), IQ2_XXS
    # 322-694 (held to 16 GB: 280-523); KL to the Q8_0 over 3 x 1,199 tokens 0.031 / 0.071 / 0.335 - IQ2_XXS is clearly
    # weaker, Japanese most (the same first choice 62% of the time).  Qwen4's DFlash 2 drafter gave no gain
    "agnes31-flash": {"repo": "Numaro/Agnes-3.1-Flash-NumaroQ-GGUF", "quant": "Q4_K_M",
                      "quants": ("Q4_K_M", "IQ3_S", "IQ2_XXS", "Q4_K_M-zephel01"),
                      "revision": "b015afcf227d2dc5e9b983dce5b93298d2ceee0b",
                      "files_by_quant": {
                           "Q4_K_M": (("Q4_K_M/Agnes-3.1-Flash-NumaroQ-Q4_K_M-00001-of-00002.gguf", 25971121696,
                                       "a5e9da2728463155fdc51dfa33ae21fbd279c7f43a9bbc473558da02b166d827"),
                                      ("Q4_K_M/Agnes-3.1-Flash-NumaroQ-Q4_K_M-00002-of-00002.gguf", 11531207872,
                                       "480705c10d0f8bfcd580f7eaf0add13f5c7350b0dcc25e472bf63e1ded41ee45")),
                           "IQ3_S": (("IQ3_S/Agnes-3.1-Flash-NumaroQ-IQ3_S-00001-of-00002.gguf", 18837544480,
                                       "015d7ebb148995b13d33db3d04071386391b0c266051f40360fc74985b2c139d"),
                                      ("IQ3_S/Agnes-3.1-Flash-NumaroQ-IQ3_S-00002-of-00002.gguf", 11531207872,
                                       "480705c10d0f8bfcd580f7eaf0add13f5c7350b0dcc25e472bf63e1ded41ee45")),
                           "IQ2_XXS": (("IQ2_XXS/Agnes-3.1-Flash-NumaroQ-IQ2_XXS-00001-of-00002.gguf", 11943083552,
                                       "fdc6d197cbce1067fc5aa7db845d1dfa4cdc4b373d669ea83c02902cf6ad81b2"),
                                      ("IQ2_XXS/Agnes-3.1-Flash-NumaroQ-IQ2_XXS-00002-of-00002.gguf", 11531207872,
                                       "480705c10d0f8bfcd580f7eaf0add13f5c7350b0dcc25e472bf63e1ded41ee45"))},
                      "folder": "", "prefix_tmpl": "Agnes-3.1-Flash-NumaroQ-{q}-", "model_name": "agnes-3.1-flash",
                      "prefix": "agnes31-flash", "title": "Agnes-3.1-Flash", "env": {}, "gb": 38,
                      "gb_by_quant": {"IQ3_S": 31, "IQ2_XXS": 24, "Q4_K_M-zephel01": 39},
                      # our own Q4_K_M from the BF16 checkpoint (mostly Japanese imatrix), one file with the table inside:
                      # KL 0.029, 266-625 tok/s - level with Numaro's Q4_K_M, 1.4 GB larger
                      "quant_repo": {"Q4_K_M-zephel01": {"repo": "zephel01/Agnes-3.1-Flash-GGUF",
                                                         "revision": "f5a9e1c5d812db0819ee5f5ea84aac15c1dc9229",
                                                         "files": (("Agnes-3.1-Flash-Q4_K_M.gguf", 38926626464,
                                                                    "a85a5322189b7f77d2c1e95f5d95f847d7d6cd2b6004ffb05909593be96f7171"),)}},
                      "pack_args": ["--fast"], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # genomechan's Agnes-3.1-Flash-abliterated GSQ-RCO GGUFs (Apache-2.0, 2027-01-01; refusals edited out by its maker):
    # Agnes-3.1-Flash's architecture and MTP block, per-tensor types searched by RCO, a size for a 32 / 24 / 16 GB GPU;
    # one Q8_0 n-gram table for all three, linked from a quant set up before
    "agnes31-flash-abl": {"repo": "genomechan/Agnes-3.1-Flash-abliterated-GSQ-RCO-GGUF", "quant": "Q4_K_XL",
                          "quants": ("Q4_K_XL", "Q3_K_XL", "IQ2_S"),
                          "revision": "f35c264b698ca1b29cfe6dea433b4331cad684d8",
                          "files_by_quant": {
                              "Q4_K_XL": (("Q4_K_XL/Agnes-3.1-Flash-Uncensored-GSQ-RCO-32GB-Q4_K_XL-00001-of-00002.gguf", 25770301504,
                                       "1cf3189ec3c76ed00b78fff9c88f0866d5796b7476db5e53c6c187a69afa4d78"),
                                      ("engram/Agnes-3.1-Flash-engram-Q8_0.gguf_file", 21760487648,
                                       "787acb50f6a8334a1b36a6a42c213d2be09cd304b2cefc704f9c976da1340cb1")),
                              "Q3_K_XL": (("Q3_K_XL/Agnes-3.1-Flash-Uncensored-GSQ-RCO-24GB-Q3_K_XL-00001-of-00002.gguf", 19084440512,
                                       "cc63ebfd20e6debb372648d6641fce589b9fa8f84ca86c4ee13b4399a8c75a13"),
                                      ("engram/Agnes-3.1-Flash-engram-Q8_0.gguf_file", 21760487648,
                                       "787acb50f6a8334a1b36a6a42c213d2be09cd304b2cefc704f9c976da1340cb1")),
                              "IQ2_S": (("IQ2_S/Agnes-3.1-Flash-Uncensored-GSQ-RCO-16GB-IQ2_S-00001-of-00002.gguf", 12995760064,
                                       "3870288b0d4b8ee079d7302c9461843fd33d0623be1815137486bc09ebb653e3"),
                                      ("engram/Agnes-3.1-Flash-engram-Q8_0.gguf_file", 21760487648,
                                       "787acb50f6a8334a1b36a6a42c213d2be09cd304b2cefc704f9c976da1340cb1"))},
                          "folder": "", "prefix_tmpl": "Agnes-3.1-Flash-Uncensored-GSQ-RCO-{q}-",
                          "model_name": "agnes-3.1-flash-abliterated", "prefix": "agnes31-flash-abl",
                          "title": "Agnes-3.1-Flash abliterated (genomechan)", "env": {}, "gb": 48,
                          "gb_by_quant": {"Q3_K_XL": 41, "IQ2_S": 35},
                          "pack_args": ["--fast"], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # Agnes-AI's Agnes-3.1-Pro (Qwen Community License 1.0): Qwen3.8-Flash-Next's architecture (qwen4exp) with 56 layers -
    # by its weights Flash-Next with layers 20-23 three times - so the same engine path; 147B + a 51B n-gram table, no MTP
    # block.  Two files, the one that suits the PC: Me-Daniel's 67G (speed) and our Q4_K_M (quality), both pinned.
    # 2027-01-01, RTX 5090 + 192 GB DDR5-5200, 64K, up to 512 greedy tokens, KL to the Q8_0 over 3 x 1,199 tokens:
    # 67G 0.090, 127-131 (Japanese) / 144 (chat) / 183 (code) / 206 (JSON) tok/s with the DFlash 2 drafter below, held to
    # 24 GB + 46 GB of RAM for the experts 104-110 / 110 / 121 / 137; Q4_K_M 0.043, 108-109 / 112 / 134 / 156, with 62 GB
    # of RAM for the experts (a 96 GB PC) 107 / 98 / 107 / 126.  36K prompts 10,308 / 6,656 / 9,666 / 9,388 tok/s
    "agnes31-pro": {"quant": "67G", "quants": ("67G", "Q4_K_M"), "model_name": "agnes-3.1-pro", "prefix": "agnes31-pro",
                    "title": "Agnes-3.1-Pro", "env": {}, "pack_args": ["--fast"],
                    "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                    "variants": {
                        "67G": {"repo": "Me-Daniel/Agnes-3.1-Pro-GGUF", "folder": "", "prefix_file": "Agnes-3.1-Pro-67G-",
                                "revision": "6df1153d753445f1e280a67f664dd8599cfd0c29", "gb": 97, "vram": 24, "ram": 64,
                                "files": (("Agnes-3.1-Pro-67G-00001-of-00003.gguf", 44837042080,
                                           "e5ec9dde8013fe2e5890ca12e4f5678650f09ee1f38a704e594eb52a19975a08"),
                                          ("Agnes-3.1-Pro-67G-00002-of-00003.gguf", 23111283360,
                                           "3be375e5cc2e7b24cc99f2dd92fd031ede23d300ba7de03bfeaf17b2fad9d5f7"),
                                          ("Agnes-3.1-Pro-67G-00003-of-00003.gguf", 28800141696,
                                           "cfdd79f88c96329d83110f781f976c8c95bf4928de62c0ff0da4c77667d0c0a7"))},
                        "Q4_K_M": {"repo": "zephel01/Agnes-3.1-Pro-GGUF", "folder": "", "prefix_file": "Agnes-3.1-Pro-Q4_K_M-",
                                   "revision": "fa88bfe0d78b16ef74ac63f8cfce8792f32626ed", "gb": 115, "vram": 32, "ram": 96,
                                   "files": (("Agnes-3.1-Pro-Q4_K_M-00001-of-00003.gguf", 44737373632,
                                               "9acd513becfb903b6e96d36e8d074b71b07105dd7624e7b9d06710e727508776"),
                                              ("Agnes-3.1-Pro-Q4_K_M-00002-of-00003.gguf", 44546548960,
                                               "cc0502bfb0d120a9bce91ad8ae6f1cac52ab644a612ada74135ce38636a5fdc0"),
                                              ("Agnes-3.1-Pro-Q4_K_M-00003-of-00003.gguf", 24977450560,
                                               "49672fe93ff88452c804022726d3b1a4f698204ac0b2d7451f2510f9997147bb"))}}},
    # AtomicChat's Qwen4-35B-A3B-Uncensored (refusals edited out by its maker: a projected per-layer edit at scale 1.8, v6
    # shared experts), pinned to the commit checked.  A quant is 2 shards at the repo's top level: shard 2 holds only the
    # n-gram table (Q4_0 at AD-IQ2_XXS / AD-IQ3_S, Q4_1 at AD-IQ4_XS - read since this release - Q5_0 at AD-Q4_K_M).
    # The repo's optional Repair LoRA (rank 8 on output.weight, the maker's v6 + Repair recipe) is merged into shard 1 by
    # tools/q4_lora_merge.py by default, into <quant>-repair/ beside the plain files (--no-repair: the GGUF as it is).
    # 2026-12-13, RTX 5090: KL against llama.cpp (CPU) over 3 x 479 tokens AD-IQ4_XS 0.024, AD-Q4_K_M 0.023, AD-IQ3_S 0.037,
    # AD-IQ2_XXS 0.061 (llama.cpp's own CPU against CUDA: 0.026 at AD-IQ3_S, 0.035 at AD-IQ2_XXS - this file moves more with
    # rounding than unsloth's UD-IQ2_XXS, 0.0074); the merge against llama.cpp's --lora: KL 0.00006.  VRAM (32K, MTP):
    # ~26 / 23 / 16 / 28 GB
    "qwen4-35b-unc": {"repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "quant": "AD-IQ4_XS",
                      "quants": ("AD-IQ4_XS", "AD-IQ3_S", "AD-IQ2_XXS", "AD-Q4_K_M"),
                      "revision": "dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd",
                      "files_by_quant": {
                          "AD-IQ4_XS": (("Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf", 22629933344,
                                     "75b95aff33b71cbe5d90eb971aa3e98864f77eb46bb27321ff096f10f5f51135"),
                                    ("Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf", 12800286912,
                                     "e9fc67c0527a3c4f3e38f58da39378a276bd32f9b4583968964c75e45ac0b1f4")),
                          "AD-IQ3_S": (("Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf", 19568091424,
                                     "62aff77b4b3e26b23c6e1e50c3e9eb6f185585a4b9d5f2361789377de966d0dc"),
                                    ("Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00002-of-00002.gguf", 11520258240,
                                     "49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089")),
                          "AD-IQ2_XXS": (("Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00001-of-00002.gguf", 11619170592,
                                     "826c0e808837462bef133e96af5e3d32d36ad73d2b55aa73287af796e2ae1597"),
                                    ("Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-00002-of-00002.gguf", 11520258240,
                                     "49b857ad091ade192fedea77effbb613853803ec78cfef2a021d0502106ad089")),
                          "AD-Q4_K_M": (("Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf", 24496398624,
                                     "0348b2cef11d8364a3c24da4ff85bcedda56e1d2bf32a8c6920f3045b107eb82"),
                                    ("Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00002-of-00002.gguf", 14080315584,
                                     "4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651"))},
                      "repair_lora": ("Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", 4006208,
                                      "3b7dcd443e382f838a2e39a8a20d499bee2adf2f1095d1e99e263975618fb1ae"),
                      "folder": "", "prefix_tmpl": "Qwen4-35B-A3B-Uncensored-{q}-", "model_name": "qwen4-35b-a3b-uncensored",
                      "prefix": "qwen4-35b-unc", "title": "Qwen4-35B-A3B Uncensored", "env": {}, "gb": 36,
                      "gb_by_quant": {"AD-IQ3_S": 32, "AD-IQ2_XXS": 24, "AD-Q4_K_M": 39},
                      "pack_args": ["--fast"], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # Laguna-S-2.1 (poolside, gguf arch laguna: the qwen35moe engine path's laguna layers): unsloth's GGUFs, a folder a
    # quant (3 shards).  For a 16-32 GB GPU + 64 GB RAM (the experts are 53 GB at UD-IQ4_XS); no drafter in the file
    "laguna": {"repo": "unsloth/Laguna-S-2.1-GGUF", "quant": "UD-IQ4_XS", "quants": ("UD-IQ4_XS",),
               "prefix_tmpl": "Laguna-S-2.1-{q}-", "model_name": "laguna-s-2.1", "prefix": "laguna",
               "title": "Laguna-S-2.1", "env": {}, "gb": 58, "pack_args": [],
               "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 20}},
    # Inkling 2 Mini (Thinking Machines, gguf arch inkling2_loop - llama.cpp master's layout, which unsloth's top-level
    # files use since 2026-11-23 (its older inkling2 files moved to Old_Support) and ggml-org's too; the engine reads
    # both): unsloth's GGUFs, one file a quant at the repo's top level.  17.6 GB at UD-Q4_K_XL (NVFP4 experts): all in VRAM on a 24-32 GB GPU, a 12-16 GB GPU + 32 GB RAM holds
    # the rest in the RAM tier.  Text only; no drafter in the file; the prompt runs token by token for now
    # --quant IQ4_NL (v1.3.230): ggml-org's imatrix IQ4_NL (layers 0-19's experts IQ4_NL, 20-23's and the rest Q8_0,
    # the loop controllers F32), pinned to the commit it was measured with.  2026-11-30, RTX 5090, a 4K prompt + 512,
    # median of 3, the drafter off: prompts +28% (6,545 vs 5,123 tok/s), decode 197.9 vs 193.6 (16 GB: 154.4 vs 144.7);
    # KL against the ggml-org Q8_0 about twice UD-Q4_K_XL's (0.0124 vs 0.0058) - opt-in, the default stays UD-Q4_K_XL
    "inkling2mini": {"repo": "unsloth/Inkling-2-Mini-GGUF", "quant": "UD-Q4_K_XL",
                     "quants": ("UD-Q4_K_XL", "UD-IQ3_XXS", "IQ4_NL"),
                     "folder": "", "prefix_tmpl": "Inkling-2-Mini-{q}.", "model_name": "inkling-2-mini",
                     "prefix": "inkling2mini", "title": "Inkling 2 Mini", "env": {}, "gb": 18,
                     "gb_by_quant": {"UD-IQ3_XXS": 12}, "pack_args": [],
                     "quant_repo": {"IQ4_NL": {"repo": "ggml-org/Inkling-2-Mini-GGUF",
                                               "revision": "0bdc580634ceac4c4d921f452777bf44228de9af",
                                               "files": (("Inkling-2-Mini-IQ4_NL.gguf", 17627940768,
                                                          "cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"),)}},
                     "sampling": {"temperature": 1.0, "top_k": 50}},
    # Inkling 2 Small (Thinking Machines, 594B: 48 layers, hidden 4,608, 384 experts top 8; gguf arch inkling2 in
    # llama.cpp PR #32187's layout - tools/iq_pack.py writes its F32 tensors in master's names and form):
    # peasantsmith's IQ2_XXS-mix (IQ2_XXS gate / up, IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS down; 4 shards at the repo's top
    # level, 150.0 GB), pinned to the commit it was measured with (the files' SHA-256 below).  The experts that do not
    # fit VRAM + the RAM tier are read from the SSD (keep it on a fast NVMe).  NVIDIA, one GPU, text only; no drafter
    # (the repo's MTP block, arch inkling2-mtp, is not read yet).  RAM tier: RAM - 34 GB (v41_ram_tier).  2026-11-29,
    # RTX 5090 (Gen4 x4) + 123 GB RAM, iGPU off, 64K, 512 tokens, median of 3: tier 89 decode 31.2 tok/s after 4K (80:
    # 28.9), 30.8 after 8K, 28.8 after 32K; prompts 409 / 636 / 1,539 tok/s (docs/inkling/README.md)
    "inkling2small": {"repo": "peasantsmith/Inkling-2-Small-GGUF", "quant": "IQ2_XXS-mix", "quants": ("IQ2_XXS-mix",),
                      "revision": "929dc580eef5d7bbf32c53bcbce1c2280813f3c7",
                      "files": tuple(("Inkling-2-Small-IQ2_XXS-mix-0000%d-of-00004.gguf" % (i + 1), n, h) for i, (n, h) in
                                     enumerate(((47542073792, "a6db219302258a24624b8fc30d66767d3d940a4c37aacd13e5d65a7822661355"),
                                                (47737423904, "6142dea565316e1d1f71689fa04ade629f4b71f11d3242e042f0bf7c09c56594"),
                                                (47672469440, "79ef9c2084c348a5d163f950baf8960a50554c7d245029d383d7875e51e4f43a"),
                                                (7060083040, "8b819c2bcee20f0176e27356408dafa5481be9562794545e73c9189667bd4d2f")))),
                      "folder": "", "prefix_tmpl": "Inkling-2-Small-{q}-", "model_name": "inkling-2-small",
                      "prefix": "inkling2small", "title": "Inkling 2 Small", "env": {}, "gb": 150, "pack_args": [],
                      "sampling": {"temperature": 1.0, "top_p": 1.0}, "nvidia_only": True,
                      "nvidia_why": "Inkling 2 Small runs on NVIDIA GPUs only in this version (CUDA; the HIP build compiles "
                                    "its path, but it has not run on an AMD GPU)",
                      "one_gpu_why": "the engine has no layer split for Inkling 2"},
    # Inkling 2 Mini abliterated (orcarouter, 2026-11-24): the same inkling2_loop layout with mixed stock llama.cpp types
    # (Mix-16G: NVFP4 / IQ4_XS / Q5_K gate_up over IQ4_NL / Q5_1 down; Mix-12G: IQ2_XXS..IQ3_S gate_up over IQ4_NL down),
    # one file a quant at the repo's top level.  All in VRAM on a 16-24 GB GPU; unsloth's drafter fits it too
    "inkling2mini-abl": {"repo": "orcarouter/Inkling-2-Mini-abliterated-GGUF", "quant": "Mix-16G",
                         "quants": ("Mix-16G", "Mix-12G"), "folder": "", "prefix_tmpl": "Inkling-2-Mini-abliterated-{q}.",
                         "model_name": "inkling-2-mini-abliterated", "prefix": "inkling2mini-abl",
                         "title": "Inkling 2 Mini abliterated", "env": {}, "gb": 16, "pack_args": [],
                         "sampling": {"temperature": 1.0, "top_k": 50}},
    # Inkling 2 Mini 3D-Coder (ccore, Apache-2.0, 2026-11-30): Inkling 2 Mini with a LoRA for Three.js scenes (a scene
    # description in, one standalone HTML out; the card's system prompt: Three.js core 0.160.0 from cdnjs, no addons),
    # merged - the same inkling2_loop layout.  ccore's stock Q4_K_M / Q8_0 in the repo's gguf/, pinned to the commit
    # measured; images with the same mmproj as ggml-org's (the repo's copy has the same SHA-256)
    "inkling2mini-3d": {"repo": "ccore/Inkling-2-Mini-3D-Coder", "quant": "Q4_K_M", "quants": ("Q4_K_M", "Q8_0"),
                        "revision": "4f0da7ac82069f402dc4efe401c40374c288350a",
                        "files_by_quant": {
                            "Q4_K_M": (("gguf/Inkling-2-Mini-3D-Coder-Q4_K_M.gguf", 17478093984,
                                        "6b86d32c6cdf22b2322de03bed030bd7165459d5cf5008406140dfdf7fa1de2b"),),
                            "Q8_0": (("gguf/Inkling-2-Mini-3D-Coder-Q8_0.gguf", 27820099104,
                                      "5b557773c2d9c910830e2cb1eeee40b15a6be49f86b1901fbd52b0119e519a3e"),)},
                        "folder": "", "prefix_tmpl": "Inkling-2-Mini-3D-Coder-{q}.",
                        "model_name": "inkling-2-mini-3d-coder", "prefix": "inkling2mini-3d",
                        "title": "Inkling 2 Mini 3D-Coder", "env": {}, "gb": 18, "gb_by_quant": {"Q8_0": 28},
                        "pack_args": [], "sampling": {"temperature": 0.9, "top_k": 50}},
    # Inkling 2 Mini derivatives (2026-12-01, all Apache-2.0, the same inkling2_loop layout; one file at each repo's top
    # level, pinned to the commit measured with its size and SHA-256).  Images with ggml-org's mmproj as inkling2mini
    # (each repo's own copy is the original projector: nokeepai's has ggml-org's SHA-256, the other cards say unchanged);
    # unsloth's drafter beside them as with inkling2mini-abl.  ISTA-DASLab's GSQ-RCO IQ3_S (11.4 GB; GSQ + RCO, a
    # non-uniform mix of IQ types): the base model all in VRAM on a 12-16 GB GPU
    "inkling2mini-gsq": {"repo": "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF", "quant": "IQ3_S", "quants": ("IQ3_S",),
                         "revision": "f0da1097633dd7c2f5733e4077cff861be122245",
                         "files_by_quant": {"IQ3_S": (("Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", 11425259648,
                                                       "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb"),)},
                         "folder": "", "prefix_tmpl": "Inkling-2-Mini-GSQ-RCO-{q}.", "model_name": "inkling-2-mini-gsq-rco",
                         "prefix": "inkling2mini-gsq", "title": "Inkling 2 Mini GSQ-RCO", "env": {}, "gb": 12,
                         "pack_args": [], "sampling": {"temperature": 1.0, "top_k": 50}},
    # AtomicChat's Uncensored (a rank-1 LoRA merged by its maker) at AD-Q4_K (16.5 GB)
    "inkling2mini-unc": {"repo": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "quant": "AD-Q4_K", "quants": ("AD-Q4_K",),
                         "revision": "08c8d66f208fc48bb0d801cd5374e38fc691cfd3",
                         "files_by_quant": {"AD-Q4_K": (("Inkling-2-Mini-Uncensored-AD-Q4_K.gguf", 16525559776,
                                                         "36e99f1f56ca33cb356f19d7e3822938f65af1cde978ad13170238928d4c955f"),)},
                         "folder": "", "prefix_tmpl": "Inkling-2-Mini-Uncensored-{q}.",
                         "model_name": "inkling-2-mini-uncensored", "prefix": "inkling2mini-unc",
                         "title": "Inkling 2 Mini Uncensored", "env": {}, "gb": 17, "pack_args": [],
                         "sampling": {"temperature": 1.0, "top_k": 50}},
    # sergiogmn's Cyber (a security / red-team fine-tune: a LoRA on layers 4-23's attention output spliced into
    # ggml-org's IQ4_NL, the experts byte for byte ggml-org's) at IQ4_NL (17.6 GB); its AP-Q3_K_XL / Q6_K / Q8_0 (13.6 /
    # 24.7 / 27.8 GB) from the same commit
    "inkling2mini-cyber": {"repo": "sergiogmn/Inkling-2-Mini-Cyber-GGUF", "quant": "IQ4_NL",
                           "quants": ("IQ4_NL", "AP-Q3_K_XL", "Q6_K", "Q8_0"),
                           "revision": "927509d8d084d9fd5db8fea347e66c67635c8ce5",
                           "files_by_quant": {
                               "IQ4_NL": (("Inkling-2-Mini-Cyber-IQ4_NL.gguf", 17627940768,
                                           "cecf2592f6f6b78be470ca1cb39fa81642e7047fef7a8d50ce70336fab41b8d9"),),
                               "AP-Q3_K_XL": (("Inkling-2-Mini-Cyber-AP-Q3_K_XL.gguf", 13638631840,
                                               "a8dfa12d01129078fce2333a0f476579470680f3c54734e51e6c0ee54e2b157f"),),
                               "Q6_K": (("Inkling-2-Mini-Cyber-Q6_K.gguf", 24699073600,
                                         "d72b15d2f8944bf6a335fd609e0efaa52afaa9161d2ad9e5d7f3657b216f1154"),),
                               "Q8_0": (("Inkling-2-Mini-Cyber-Q8_0.gguf", 27820099264,
                                         "cf1bd6b16c1e49663a8275bde63a3f41db9b22c9a4644a3c599918c32ce9b168"),)},
                           "folder": "", "prefix_tmpl": "Inkling-2-Mini-Cyber-{q}.", "model_name": "inkling-2-mini-cyber",
                           "prefix": "inkling2mini-cyber", "title": "Inkling 2 Mini Cyber", "env": {}, "gb": 18,
                           "gb_by_quant": {"AP-Q3_K_XL": 14, "Q6_K": 25, "Q8_0": 28},
                           "pack_args": [], "sampling": {"temperature": 1.0, "top_k": 50}},
    # nokeepai's Unbound v3.1 (refusals removed by its maker, plus a small add-on trained against looping) at Q5_K_M
    # (20.1 GB), or Q4_K_M (17.8 GB: a 24 GB GPU with room for the context); its card's temperature 0.6
    "inkling2mini-unbound": {"repo": "nokeepai/Inkling-2-Mini-Unbound-GGUF", "quant": "Q5_K_M",
                             "quants": ("Q5_K_M", "Q4_K_M"),
                             "revision": "6b0dba38f61bee699689542ec2a9a82750f04341",
                             "files_by_quant": {"Q5_K_M": (("Inkling-2-Mini-Unbound-v3.1-Q5_K_M.gguf", 20136468000,
                                                            "44de8d71fd7b3108d41938a2cbdf09dae4037276deaaf38d432343217f9322ff"),),
                                                "Q4_K_M": (("Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf", 17782517280,
                                                            "8234fa1ac69423f6370e4d32684b103b56286bb9ade33cdfd73fea1475ff99df"),)},
                             "folder": "", "prefix_tmpl": "Inkling-2-Mini-Unbound-v3.1-{q}.",
                             "model_name": "inkling-2-mini-unbound", "prefix": "inkling2mini-unbound",
                             "title": "Inkling 2 Mini Unbound v3.1", "env": {}, "gb": 20, "gb_by_quant": {"Q4_K_M": 18},
                             "pack_args": [],
                             "sampling": {"temperature": 0.6, "top_k": 50}},
    # huihui-ai's abliterated Inkling 2 Mini (2026-12-01, Apache-2.0; refusals removed by its maker in layers 8-12's
    # attention, the experts untouched, written into existing GGUFs): two of its files, each in a folder of the repo at a
    # pinned commit.  ggml-org's IQ4_NL (17.6 GB) and ISTA-DASLab's GSQ-RCO IQ3_S (11.4 GB, the ablated weights at Q8_0)
    # for a 12-16 GB GPU; images with ggml-org's mmproj, unsloth's drafter beside them as inkling2mini
    "inkling2mini-huihui": {"repo": "huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF", "quant": "IQ4_NL",
                            "quants": ("IQ4_NL",), "revision": "f515aae0ec64f62740090a87b471abbd5b7f6465",
                            "files_by_quant": {"IQ4_NL": (("ggml-org/Huihui-Inkling-2-Mini-abliterated-IQ4_NL.gguf",
                                                           17627940896,
                                                           "a4a64857b9e4ae2519de6c8349b162894b9b623c35453399f729818602b13ec3"),)},
                            "folder": "ggml-org", "prefix_tmpl": "Huihui-Inkling-2-Mini-abliterated-{q}.",
                            "model_name": "huihui-inkling-2-mini-abliterated", "prefix": "inkling2mini-huihui",
                            "title": "Huihui Inkling 2 Mini abliterated", "env": {}, "gb": 18, "pack_args": [],
                            "sampling": {"temperature": 1.0, "top_k": 50}},
    "inkling2mini-huihui-gsq": {"repo": "huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF", "quant": "IQ3_S",
                                "quants": ("IQ3_S",), "revision": "f515aae0ec64f62740090a87b471abbd5b7f6465",
                                "files_by_quant": {"IQ3_S": (("GSQ-RCO/Huihui-Inkling-2-Mini-abliterated-GSQ-RCO-IQ3_S.gguf",
                                                              11432116480,
                                                              "2c687e58494b6822d64a5b0a02b41e5e65a8e251aa6356f9122677cd8430c28a"),)},
                                "folder": "GSQ-RCO", "prefix_tmpl": "Huihui-Inkling-2-Mini-abliterated-GSQ-RCO-{q}.",
                                "model_name": "huihui-inkling-2-mini-abliterated-gsq-rco", "prefix": "inkling2mini-huihui-gsq",
                                "title": "Huihui Inkling 2 Mini abliterated GSQ-RCO", "env": {}, "gb": 12, "pack_args": [],
                                "sampling": {"temperature": 1.0, "top_k": 50}},
    # Aikimi's Japanese tuning of huihui-ai's abliterated Inkling 2 Mini (2026-12-02, Apache-2.0, a test version: the
    # final norm and 1,008 output-vocabulary rows retuned on Aya / OASST1 / JaQuAD; its card: Japanese PPL -12.1% on
    # UD-Q4_K_XL, refusals as huihui-ai's).  Two of its unsloth-folder files at a pinned commit: UD-Q4_K_XL (17.6 GB,
    # the card's reference) and UD-Q3_K_XL (13.6 GB); images with ggml-org's mmproj, unsloth's drafter as inkling2mini
    "inkling2mini-jp": {"repo": "Aikimi/Inkling-2-Mini-Abliterated-JP-GGUF", "quant": "UD-Q4_K_XL",
                        "quants": ("UD-Q4_K_XL", "UD-Q3_K_XL"), "revision": "6c62b5eb5e1dfd2a726e30a5071c2b0bc6bfbf62",
                        "files_by_quant": {
                            "UD-Q4_K_XL": (("unsloth/Inkling-2-Mini-JP-test-UD-Q4_K_XL.gguf", 17629760864,
                                            "5e13cdfcf38754328ad851b2d3bb9ff866d4d095cc857a19d060e636e04bb044"),),
                            "UD-Q3_K_XL": (("unsloth/Inkling-2-Mini-JP-test-UD-Q3_K_XL.gguf", 13631779424,
                                            "abf60866e4b22e13e445009f7cd9e8511549ea65166d64d11032383452195b72"),)},
                        "folder": "unsloth", "prefix_tmpl": "Inkling-2-Mini-JP-test-{q}.",
                        "model_name": "inkling-2-mini-abliterated-jp", "prefix": "inkling2mini-jp",
                        "title": "Inkling 2 Mini Abliterated JP", "env": {}, "gb": 18, "gb_by_quant": {"UD-Q3_K_XL": 14},
                        "pack_args": [], "sampling": {"temperature": 1.0, "top_k": 50}},
    # Jackrong's DSFlash (2026-12-02, Apache-2.0, experimental): a LoRA fine-tune on DeepSeek V4.1 Flash 1017 / V4 Pro
    # reasoning traces merged into BF16, at Q4_K_M (17.5 GB) / Q6_K (23.5 GB); its card's sampling (temperature 1.0,
    # top_k off).  Images take the original projector, as the other derivatives (its own mmproj is untested there)
    "inkling2mini-dsflash": {"repo": "Jackrong/Inkling-2-Mini-DSFlash-GGUF", "quant": "Q4_K_M", "quants": ("Q4_K_M", "Q6_K"),
                             "revision": "9afe72734d947b5a4c30b95c6c629076a511c219",
                             "files_by_quant": {
                                 "Q4_K_M": (("Inkling-2-Mini-DSFlash-Q4_K_M.gguf", 17478094208,
                                             "af256ff332b0bfbb1a43a97ea831acd890215f7f12217399244e0f6fad78e398"),),
                                 "Q6_K": (("Inkling-2-Mini-DSFlash-Q6_K.gguf", 23489841120,
                                           "9d04798d4c7d054043bf32ffc4c5a119ad216986142c09e803cc02e9a6026b8a"),)},
                             "folder": "", "prefix_tmpl": "Inkling-2-Mini-DSFlash-{q}.", "model_name": "inkling-2-mini-dsflash",
                             "prefix": "inkling2mini-dsflash", "title": "Inkling 2 Mini DSFlash", "env": {}, "gb": 18,
                             "gb_by_quant": {"Q6_K": 24}, "pack_args": [], "sampling": {"temperature": 1.0, "top_k": 0}},
    # Ora Computing's Inkling 2 Mini (2026-12-01, Apache-2.0): its own low-bit mixes of the original (IQ1_M / IQ1_S ..
    # IQ2_S gate_up over Q2_0 / NVFP4 down, IQ4_XS embeddings and head), one file a size at the repo's top level, pinned
    # to the commit checked.  2.6bpw (8.4 GB) and 2.4bpw (7.8 GB) for an 8-12 GB GPU (2026-12-01, RTX 5090 capped at
    # 8 GB, 32K: decode 158-192 tok/s); KL against Abyss's run of the ggml-org Q8_0 0.100 / 0.134 (unsloth's UD-IQ2_XXS,
    # 8.5 GB, 0.078).  Images with ggml-org's mmproj, unsloth's drafter beside them as inkling2mini (the repo's own
    # mmproj / drafter are not used)
    "inkling2mini-ora": {"repo": "oracomputing/Inkling-2-Mini-Ora-GGUF", "quant": "2.6bpw", "quants": ("2.6bpw", "2.4bpw"),
                         "revision": "bb3f8842fbaa865e000796de404d737b604b2728",
                         "files_by_quant": {
                             "2.6bpw": (("Inkling-2-Mini-Ora-2.6bpw.gguf", 8449059776,
                                         "c301933ae1023faae1831c0fac38b0605a442d23cf98435de5505ab1b1e8bd3b"),),
                             "2.4bpw": (("Inkling-2-Mini-Ora-2.4bpw.gguf", 7764270688,
                                         "f81ccaa973398ca861ddbd84b7cfe951730454f3dcdd7febd15b854f7cd35a51"),)},
                         "folder": "", "prefix_tmpl": "Inkling-2-Mini-Ora-{q}.", "model_name": "inkling-2-mini-ora",
                         "prefix": "inkling2mini-ora", "title": "Inkling 2 Mini Ora", "env": {}, "gb": 9,
                         "gb_by_quant": {"2.4bpw": 8}, "pack_args": [], "sampling": {"temperature": 1.0, "top_k": 50}},
    # Ling-3.2-air (inclusionAI, gguf arch bailingmoe3: the qwen35moe engine path's ling layers - KDA + MLA, 512 experts,
    # BETA; images with bartowski's mmproj and abyss-vision): bartowski's GGUFs, a folder of shards a quant (the small
    # ones one file at the repo's top level).
    # 80.4 GB at Q4_K_M: a 24-32 GB GPU + 64-96 GB RAM holds the experts in VRAM + RAM.  No MTP drafter yet; the file's
    # rope.dimension_sections (llama.cpp's VL conversion) is ignored - the engine rotates the model's interleaved pairs.
    # (bartowski's file keeps that order; the Ling-3.3 converter reorders q_b / kv_a: Glm5Geometry::ling_halves)
    # 2026-11-24, RTX 5090 + RAM: decode 171 tok/s after a 4K prompt, prompts 2.2K tok/s at 4K, 3.3K at 16K
    "ling32air": {"repo": "bartowski/Ling-3.2-air-GGUF", "quant": "Q4_K_M", "quants": ("Q4_K_M", "IQ3_XS"),
                  # (Q4_K_M and IQ3_XS (58.6 GB: a 24 GB GPU + 64 GB RAM, #62 - IQ3_S gate + Q4_K up in some layers) are
                  # the ones checked here: their folders of shards,
                  # as the other folder quants - IQ1_S .. Q2_K are single files at the top level)
                  "quant_folders": {q: "Ling-3.2-air-" + q for q in LING32_FOLDERS}, "folder": "",
                  "prefix_tmpl": "Ling-3.2-air-{q}.",
                  "model_name": "ling-3.2-air", "prefix": "ling32air", "title": "Ling-3.2-air", "env": {}, "gb": 81, "gb_by_quant": {"IQ3_XS": 59},
                  "pack_args": [], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
    # Ling-3.3-flash (inclusionAI, bailingmoe3 again: 63 KDA + 9 MLA layers, these with a q LoRA and the CSA indexer - past
    # 2,048 positions the 512 best pools of 4; ling_csa.cu; BETA): Xylolabs' IQ2_M (experts 176.3 GB, ~18 GB of the GPU for
    # the rest).  2026-12-26, RTX 5090 (PCIe Gen4 x4), RAM tier 60: llama.cpp's logits to within its own spread (KL 0.013-
    # 0.016, llama.cpp 0.015-0.016), decode 9-24 tok/s with much of the experts on the SSD, prompts 252-914 tok/s
    "ling33": {"repo": "Xylolabs/Ling-3.3-flash-GGUF", "revision": LING33_REVISION, "quant": "IQ2_M",
               "quants": tuple(LING33_FILES), "files_by_quant": LING33_FILES, "folder": "", "model_name": "ling-3.3-flash",
               "prefix": "ling33", "title": "Ling-3.3-flash",
               "env": {"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "3", "STRATA_GLM_TAIL_SKIP_DISK": "1"},
               "gb": math.ceil(sum(f[1] for f in LING33_FILES["IQ2_M"]) / 1e9), "pack_args": [], "context": LING33_CONTEXT,
               "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "nvidia_only": True,
               "nvidia_why": "Ling-3.3-flash runs on NVIDIA GPUs only in this version (CUDA; it has not run on an AMD GPU)",
               "one_gpu_why": "Ling-3.3-flash's layer split is not checked"},
    # Qwen3.8-27B (a dense qwen35: every layer a dense FFN, no experts): unsloth's GGUFs, one file a quant at the repo's
    # top level, NextN drafter from the file.  This first version runs the whole file in one GPU's VRAM (no RAM tier,
    # no layer split): "vram" is the GPU size each context needs (dense_context).  2026-11-12, RTX 5090, UD-Q4_K_XL:
    # decode 131.6 tok/s with the drafter, 72.7 without (llama.cpp 72.1)
    "qwen38-27b": {"repo": "unsloth/Qwen3.8-27B-GGUF", "quant": "UD-Q4_K_XL", "quants": tuple(DENSE27_QUANTS),
                   "quant_gb": DENSE27_QUANTS, "picks": DENSE27_PICKS, "quant_folders": {"BF16": "BF16"},
                   "folder": "", "prefix_tmpl": "Qwen3.8-27B-{q}.", "model_name": "qwen3.8-27b",
                   "prefix": "qwen38-27b", "title": "Qwen3.8-27B", "env": {}, "gb": 18, "pack_args": [],
                   "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                   "vram_ctx": DENSE27_VRAM, "ffn_gb": DENSE27_FFN_GB, "ram_min": DENSE27_RAM_GB,
                   "small_gpu": DENSE27_SMALL, "gpu_min": 8},
    # orcarouter's OrcaCyber-Nano-1.0 (ORCANANO_* above): Qwen3.8-27B's shapes, so Qwen3.8-27B's tables - measured on
    # the 17.7 GB UD-Q4_K_XL, so on the safe side for these 13.0 / 15.7 GB files.  Mix-13G is the one measured
    # (2026-12-01, RTX 5090, 32K, 512 tokens greedy: code 177.3 tok/s, Japanese prose 128.9, 19.4 GB; with its drafter
    # code 193.2, 21.8 GB); Mix-15.7G is not measured here.  Images with its own mmproj; the card's sampling
    "orcacyber-nano": {"repo": ORCANANO_REPO, "quant": "Mix-13G", "quants": ("Mix-13G", "Mix-15.7G"),
                       "revision": ORCANANO_REV,
                       "files_by_quant": {
                           "Mix-13G": (("OrcaCyber-Nano-1.0-AI-Defense-Mix-13G.gguf", 12993304352,
                                        "6d383a195b96d5a77c186f9ff8b71ab2356c7ea6e0b446992244371b8c75a21b"),),
                           "Mix-15.7G": (("OrcaCyber-Nano-1.0-AI-Defense-Mix-15.7G.gguf", 15695148832,
                                          "4214beb4c3ee2323d97d19a5c6a3327f25d969c7db26956e2fc917cf297dc289"),)},
                       "folder": "", "prefix_tmpl": "OrcaCyber-Nano-1.0-AI-Defense-{q}.",
                       "model_name": "orcacyber-nano-1.0", "prefix": "orcacyber-nano", "title": "OrcaCyber-Nano-1.0",
                       "env": {}, "gb": 13, "gb_by_quant": {"Mix-15.7G": 16}, "pack_args": [],
                       "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                       "mmproj": ORCANANO_MMPROJ, "dflash27": ORCANANO_DFLASH,
                       "vram_ctx": DENSE27_VRAM, "ffn_gb": DENSE27_FFN_GB, "ram_min": DENSE27_RAM_GB,
                       "small_gpu": DENSE27_SMALL, "gpu_min": 8},
    # orcarouter's OrcaSAQ-2-Cyber-27B-Uncensored (Apache-2.0, gated "auto"): Qwen3.8-27B with refusals removed by its
    # maker, one mixed IQ4_XS / Q5_K / Q6_K file with its own NextN block.  Text only (the card: no vision tower); no
    # DFlash 2 drafter (OrcaCyber-Nano's gave no gain on it: 181.4 -> 179.8 tok/s).  Qwen3.8-27B's tables as above
    # (2026-12-01, RTX 5090, 32K, 512 tokens greedy: code 181.4 tok/s, Japanese prose 123.8, 20.9 GB)
    "orcasaq2-cyber-unc": {"repo": "orcarouter/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF", "quant": "SAQ2", "quants": ("SAQ2",),
                           "revision": "06d9f1b87e8fdb5bc041f460b02a4effc7747293",
                           "files_by_quant": {
                               "SAQ2": (("OrcaSAQ-2-27B-Uncensored.gguf", 15676553472,
                                         "4ab6bdf8a9008869abf1630fb92d04b5439805f96b56692962fa240b1d439977"),)},
                           "folder": "", "prefix_tmpl": "OrcaSAQ-2-27B-Uncensored.",
                           "model_name": "orcasaq2-cyber-27b-uncensored", "prefix": "orcasaq2-cyber-unc",
                           "title": "OrcaSAQ-2-Cyber-27B-Uncensored", "env": {}, "gb": 16, "pack_args": [],
                           "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                           "text_only": True, "dflash27": None,
                           "vram_ctx": DENSE27_VRAM, "ffn_gb": DENSE27_FFN_GB, "ram_min": DENSE27_RAM_GB,
                           "small_gpu": DENSE27_SMALL, "gpu_min": 8},
    # philbert440's Qwen3.8-27B-Uncensored-Cyber (Apache-2.0; v3 of 2026-12-01): Qwen3.8-27B with refusals removed by its
    # maker and a security fine-tune, one file a quant at the repo's top level, pinned to the commit checked.  Its NextN
    # block is a separate file of the repo (mtp-*-Q4_0, 1.68 GB, v1.3.244), set up beside the GGUF; images with its own
    # mmproj (Q27CYBER_MMPROJ, v1.3.277).  Qwen3.8-27B's tables, the files' sizes for the shift (2026-12-03, RTX 5090, 32K, 512 tokens greedy,
    # decode code / Japanese: Q4_K_M 73.3 / 71.9 tok/s, with the NextN block 102.8 / 116.0 (71-74% accepted, the same
    # output), 23.8 GB; Q8_0 55.6 / 56.5 -> 79.2 / 93.1, 30.1 GB).  It thinks long: on the 30-question cyber set 5 answers
    # ran to 8K tokens
    "qwen38-27b-cyber": {"repo": "philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF", "quant": "Q4_K_M", "quants": ("Q4_K_M", "Q8_0"),
                         "revision": "52bdd5ab4e9ba97ca8238436919764c093c51299",
                         "files_by_quant": {
                             "Q4_K_M": (("Qwen3.8-27B-Uncensored-Cyber-Q4_K_M.gguf", 18973870912,
                                         "60b10e2f663ed80a6f5dbc7e0f8f8e49d261db1770b90cf26dda5219b43f1daa"),),
                             "Q8_0": (("Qwen3.8-27B-Uncensored-Cyber-Q8_0.gguf", 28595764032,
                                       "8ddf869874b09adc88576a6ad07621964cd18524a68bb373eb1523bbabbe1273"),)},
                         "quant_gb": {"Q4_K_M": (18.97, True), "Q8_0": (28.60, True)},   # (True: no unsloth NextN fetch)
                         "picks": ("Q4_K_M", "Q8_0"),
                         "folder": "", "prefix_tmpl": "Qwen3.8-27B-Uncensored-Cyber-{q}.",
                         "model_name": "qwen3.8-27b-uncensored-cyber", "prefix": "qwen38-27b-cyber",
                         "title": "Qwen3.8-27B-Uncensored-Cyber", "env": {}, "gb": 19, "gb_by_quant": {"Q8_0": 29},
                         "pack_args": [], "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                         "mtp_file": ("mtp-Qwen3.8-27B-Uncensored-Cyber-Q4_0.gguf", 1680272000,
                                      "1bba9e0d2df8dc5e90a5bfdb4b6b4af903ad352a03d4d0295d50de8879dbb56c"),
                         "mmproj": Q27CYBER_MMPROJ, "dflash27": None,
                         "vram_ctx": DENSE27_VRAM, "ffn_gb": DENSE27_FFN_GB, "ram_min": DENSE27_RAM_GB,
                         "small_gpu": DENSE27_SMALL, "gpu_min": 8},
    # Ternary Bonsai 2.5 27B (prism-ml; BETA): a dense qwen35 like qwen38-27b (BONSAI27_VRAM above); images with the
    # repo's mmproj (BONSAI27_MMPROJ, v1.3.277); the card's sampling.  An 8 GB GPU keeps a part of the FFN on the CPU lane
    "bonsai27b": {"repo": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "quant": "PTQ1_0", "quants": tuple(BONSAI27_QUANTS),
                  "quant_gb": BONSAI27_QUANTS, "picks": ("PTQ1_0",), "folder": "",
                  "prefix_tmpl": "Ternary-Bonsai-2.5-27B-{q}", "model_name": "ternary-bonsai-2.5-27b",
                  "prefix": "bonsai27b", "title": "Ternary Bonsai 2.5 27B", "env": {}, "gb": 7, "pack_args": [],
                  "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                  "mmproj": BONSAI27_MMPROJ, "mmproj_rev": BONSAI27_MMPROJ_REV, "vision_vocab": True,
                  "vram_ctx": BONSAI27_VRAM, "ffn_gb": BONSAI27_FFN_GB, "ram_min": 16, "gpu_min": 8},
    # Loyal 6GB (LoyalAI; BETA): a dense qwen35 like bonsai27b (LOYAL6_* above); text only (no image projector in the
    # repo); the card's sampling (its presence penalty 1.5 for tool conversations is left to the request).  The TQ1_0 file
    # is rewritten as PTQ1_0 before the pack ("tq1_repack"); the draft block is Qwen3.8-27B's ("mtp_borrow")
    "loyal6gb": {"repo": "LoyalAI/loyal-6gb", "quant": "TQ1_0", "quants": ("TQ1_0",), "revision": LOYAL6_REV,
                 "files_by_quant": {"TQ1_0": (LOYAL6_FILE,)}, "quant_gb": {"TQ1_0": (6.35, True)}, "picks": ("TQ1_0",),
                 "folder": "", "prefix_tmpl": "loyal-6gb", "model_name": "loyal-6gb", "prefix": "loyal6gb",
                 "title": "Loyal 6GB", "env": {}, "gb": 7, "pack_args": [], "tq1_repack": True, "mtp_borrow": LOYAL6_MTP,
                 "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "text_only": True,
                 "vram_ctx": LOYAL6_VRAM, "ffn_gb": BONSAI27_FFN_GB, "ram_min": 16, "gpu_min": 8},
    # Loyal 6GB CHiPS-Abliterated (Kujirachan's, Apache-2.0, a preview, 2026-12-17; BETA): Loyal 6GB with six tensors
    # rewritten by CHiPS to reduce refusals (the outputs of attention / linear-attention blocks 19, 30, 35, 36, 38 and
    # ffn_down 35), the rest of the file and its header byte for byte LoyalAI's.  TQ1_0: the same-size file, every weight
    # still ternary (the edit rounded onto the trits); Q8_0-edits: the six tensors as Q8_0 (+0.21 GB), in the same
    # rotated basis.  Run as loyal6gb (the TQ1_0 tensors rewritten as PTQ1_0, Qwen3.8-27B's NextN block borrowed).
    "loyal6gb-chips": {"repo": "Kujirachan/Loyal-6GB-CHiPS-Abliterated-GGUF", "quant": "TQ1_0",
                       "quants": ("TQ1_0", "Q8_0-edits"), "revision": LOYAL6_CHIPS_REV,
                       "files_by_quant": {"TQ1_0": (LOYAL6_CHIPS_FILES[0],), "Q8_0-edits": (LOYAL6_CHIPS_FILES[1],)},
                       "quant_gb": {"TQ1_0": (6.35, True), "Q8_0-edits": (6.56, True)}, "picks": ("TQ1_0",),
                       "folder": "", "prefix_tmpl": "loyal-6gb-CHiPS-Abliterated", "model_name": "loyal-6gb-chips",
                       "prefix": "loyal6gb-chips", "title": "Loyal 6GB CHiPS-Abliterated", "env": {}, "gb": 7,
                       "pack_args": [], "tq1_repack": True, "mtp_borrow": LOYAL6_MTP,
                       "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}, "text_only": True,
                       "vram_ctx": LOYAL6_VRAM, "ffn_gb": BONSAI27_FFN_GB, "ram_min": 16, "gpu_min": 8},
    # Qwen3.5-9B QSA (a dense qwen35 like the 27B, with a QSA indexer trained at home; BETA): zephel01's GGUFs, one file
    # a quant at the repo's top level, each with its NextN drafter.  The engine reads the QSA layers from the file (7
    # of 8 attention layers, layer 3 dense: compress_ratios 0) from v1.3.162; no env.  Text only: the file has no
    # image projector.  Whole file in one GPU (QSA9_VRAM above); 2026-11-17, RTX 5090, 128K prompt: decode 240 tok/s
    # (132 dense)
    "qwen35-9b-qsa": {"repo": "zephel01/Qwen3.5-9B-QSA-GGUF", "quant": "Q4_K_M", "quants": tuple(QSA9_QUANTS),
                      "quant_gb": QSA9_QUANTS, "picks": tuple(QSA9_QUANTS), "folder": "",
                      "prefix_tmpl": "Qwen3.5-9B-QSA-{q}.", "model_name": "qwen3.5-9b-qsa", "prefix": "qwen35-9b-qsa",
                      "title": "Qwen3.5-9B QSA", "env": {}, "gb": 6, "pack_args": [],
                      "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                      "vram_ctx": QSA9_VRAM, "gpu_min": 11},
    # Ornith-1.5-9B QSA (v1.3.166, BETA): the same as qwen35-9b-qsa (Qwen3.5-9B QSA) with Ornith's weights and its own chat
    # template in the GGUF.  The VRAM table / gpu_min are Qwen3.5-9B QSA's (same shapes, same uncapped peaks).  Sampling: the
    # base model ornith-ai/Ornith-1.5-9B has no generation_config.json, so the qwen35 values (= the model card's coding
    # preset, the same as the other Ornith entries).  Text only
    "ornith-9b-qsa": {"repo": "zephel01/Ornith-1.5-9B-QSA-GGUF", "quant": "Q4_K_M", "quants": tuple(QSA9_QUANTS),
                      "quant_gb": QSA9_QUANTS, "picks": tuple(QSA9_QUANTS), "folder": "",
                      "prefix_tmpl": "Ornith-1.5-9B-QSA-{q}.", "model_name": "ornith-1.5-9b-qsa", "prefix": "ornith-9b-qsa",
                      "title": "Ornith-1.5-9B QSA", "env": {}, "gb": 6, "pack_args": [],
                      "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                      "vram_ctx": QSA9_VRAM, "gpu_min": 11},
    # MiMo-V2.6-Distill-Qwen-9B (v1.3.168): bartowski's GGUFs, one file a quant at the repo's top level; the chat template
    # (MiMo v2.6's: the model opens <think> itself) and the sampling (temperature 0.6, top_p 0.95, top_k 20) are the
    # GGUF's.  Drafts with Qwen3.5-9B's NextN block (MIMO9_MTP) when it can be fetched.  Text only
    "mimo-9b": {"repo": "bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF", "quant": "Q4_K_M", "quants": tuple(MIMO9_QUANTS),
                "quant_gb": MIMO9_QUANTS, "picks": tuple(MIMO9_QUANTS), "folder": "",
                "prefix_tmpl": "MiMo-V2.6-Distill-Qwen-9B-{q}.", "model_name": "mimo-v2.6-distill-qwen-9b",
                "prefix": "mimo-9b", "title": "MiMo-V2.6-Distill-Qwen-9B", "env": {}, "gb": 6, "pack_args": [],
                "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                "vram_ctx": QSA9_VRAM, "gpu_min": 11},
    # MiMo-V2.6-Distill-Qwen-9B QSA (BETA): zephel01's GGUFs, one file a quant at the repo's top level - mimo-9b's files
    # with Qwen3.5-9B QSA's indexer grafted on.  The engine reads the QSA layers from the file (as qwen35-9b-qsa); drafts
    # with the same borrowed block as mimo-9b; MiMo's chat template and sampling.  Text only
    "mimo-9b-qsa": {"repo": "zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF", "quant": "Q4_K_M", "quants": tuple(MIMO9Q_QUANTS),
                    "quant_gb": MIMO9Q_QUANTS, "picks": tuple(MIMO9Q_QUANTS), "folder": "",
                    "prefix_tmpl": "MiMo-V2.6-Distill-Qwen-9B-QSA-{q}.", "model_name": "mimo-v2.6-distill-qwen-9b-qsa",
                    "prefix": "mimo-9b-qsa", "title": "MiMo-V2.6-Distill-Qwen-9B QSA", "env": {}, "gb": 6,
                    "pack_args": [], "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                    "vram_ctx": MIMO9Q_VRAM, "gpu_min": 11},
    # mradermacher's imatrix GGUFs of Cyber-Ornith-1.5-9B-OBLITERATED (DuoNeural, Apache-2.0: Ornith-1.5-9B with refusals
    # removed by its maker, tuned for security work), one file a quant at the repo's top level, pinned to the commit checked.
    # Qwen3.5-9B's shapes, no NextN block (n-gram drafts), so QSA9_VRAM as mimo-9b.  2026-12-03, RTX 5090, 32K, 512 tokens
    # greedy, decode code / Japanese: i1-Q4_K_M 221.6 / 240.5 tok/s (11.0 GB), i1-Q6_K 178.9 / 207.6 (12.4 GB).  The card
    # gives no sampling: Ornith's
    "cyber-ornith-9b": {"repo": "mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF", "quant": "i1-Q4_K_M",
                        "quants": ("i1-Q4_K_M", "i1-Q6_K"),
                        "revision": "5936e88f1885b856b54520c372f2cd41e71819fd",
                        "files_by_quant": {
                            "i1-Q4_K_M": (("Cyber-Ornith-1.5-9B-OBLITERATED.i1-Q4_K_M.gguf", 5629111872,
                                           "5b7bdec6919db868e517e9ab9a05ce8be096f6f139798a7b94a3aa3d2d1eab28"),),
                            "i1-Q6_K": (("Cyber-Ornith-1.5-9B-OBLITERATED.i1-Q6_K.gguf", 7359262272,
                                         "0a43704d7b18c2eb62fdc6d67b4cf32d5fd4d7a147e1bf0b00d3dc75d88822fd"),)},
                        "quant_gb": {"i1-Q4_K_M": (5.63, True), "i1-Q6_K": (7.36, True)},
                        "picks": ("i1-Q4_K_M", "i1-Q6_K"), "folder": "",
                        "prefix_tmpl": "Cyber-Ornith-1.5-9B-OBLITERATED.{q}.", "model_name": "cyber-ornith-1.5-9b",
                        "prefix": "cyber-ornith-9b", "title": "Cyber-Ornith-1.5-9B-OBLITERATED", "env": {}, "gb": 6,
                        "gb_by_quant": {"i1-Q6_K": 8}, "pack_args": [],
                        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                        "vram_ctx": QSA9_VRAM, "gpu_min": 11},
    # SenseNova-Loop-9B: guideboardlabs' GGUFs, one file a quant at the repo's top level; the chat template and the sampling
    # (temperature 1.0, top_p 0.95: general.sampling in the GGUF) are the file's.  One GPU only (the engine runs the loop
    # on one device).  Text only
    "sensenova-loop-9b": {"repo": "guideboardlabs/SenseNova-Loop-9B-GGUF", "quant": "Q4_K_M", "quants": tuple(LOOP9_QUANTS),
                "quant_gb": LOOP9_QUANTS, "picks": tuple(LOOP9_QUANTS), "folder": "",
                "prefix_tmpl": "SenseNova-Loop-9B-{q}.", "model_name": "sensenova-loop-9b",
                "prefix": "sensenova-loop-9b", "title": "SenseNova-Loop-9B", "env": {}, "gb": 6, "pack_args": [],
                "sampling": {"temperature": 1.0, "top_p": 0.95},
                "vram_ctx": LOOP9_VRAM, "gpu_min": 10},
    # MemTensor's MemT-1.0-Nano (Apache-2.0; native memory, BETA, v1.3.204): Qwen3.6-35B-A3B (the qwen35moe path, Ornith-
    # 1.5-35B-A3B's shapes) with a memory block in each of its 10 full-attention layers.  zephel01's Q4_K_M (tools/
    # memt_convert.py, Ornith's per-tensor types; the memory blocks BF16 / F32), one file at the repo's top level.
    # NVIDIA only, one GPU; no drafter (MemT has no MTP weights).  2026-11-25, RTX 5090 held to 32 / 16 / 12 / 8 GB
    # (STRATA_GLM_VRAM_GB; the rest in the RAM tier + CPU lane), 123 GB RAM, 4K prompt + 512, median of 3, decode memory
    # off / on: 298.2 / 270.0, 256.2 / 244.3, 237.1 / 211.8, 184.2 / 175.3 tok/s (8 GB: 17.7 GB of experts in RAM).
    # A 32 GB-RAM PC and a DDR5 desktop are not measured.
    # 16K context and the generation_config's sampling, as the manual's config
    "memt-nano": {"repo": "zephel01/MemT-1.0-Nano-Q4_K_M-GGUF", "quant": "Q4_K_M", "quants": ("Q4_K_M",), "folder": "",
                  "prefix_tmpl": "MemT-1.0-Nano-{q}.", "model_name": "memt-1.0-nano", "prefix": "memt-nano",
                  "title": "MemT-1.0-Nano", "env": {}, "gb": 22, "pack_args": [],
                  "sampling": {"temperature": 0.7, "top_p": 0.95, "top_k": 40},
                  "nvidia_only": True, "context": 16384},
    # MemTensor's MemT-1.0-Flash (MIT; native memory, BETA, v1.3.205): DeepSeek V4 Flash 0731 with a memory block in each
    # of its 20 CSA layers.  zephel01's overlay is ONE file, shard 1 of 4 (L97's keys, MemT's own non-expert backbone in
    # L97's types, the memory weights Q8_0; 9.27 GB): shards 2-4 are the v4 --quant 32G96G (L97) shards as they are -
    # MemT's experts are 0731's - so "base" fetches those into v4's own folder (L97 already set up is not downloaded
    # again) and setup links them beside the overlay under its name (iq_pack.py and the engine find the siblings by
    # the -0000N-of-00004 pattern; the pack is --first-wins: shard 1's backbone shadows L97's).  NVIDIA only, one GPU; no
    # drafters (the verify windows do not read the memory).  RTX 5090, 4K prompt + 512: decode 77.5 tok/s memory off,
    # 68.2 on (L97 alone 78.9).  16K context as the manual's config; sampling the default (MemT-1.0-Flash's
    # generation_config was not fetched: the memory blocks and config.json only)
    "memt-flash": {"repo": "zephel01/MemT-1.0-Flash-32G96G-GGUF", "quant": "32G96G", "quants": ("32G96G",), "folder": "",
                   "prefix_file": "MemT-1.0-Flash-32G96G-", "model_name": "memt-1.0-flash", "prefix": "memt-flash",
                   "title": "MemT-1.0-Flash", "env": {}, "gb": 106, "pack_args": ["--compat-bf16", "--first-wins"],
                   "base": ("v4", "32G96G"), "nvidia_only": True, "context": 16384,
                   # MemTensor/MemT-1.0-Flash generation_config.json (2026-11-25): temperature 1.0, top_p 1.0
                   "sampling": {"temperature": 1.0, "top_p": 1.0}},
    # Tencent's Hy4-flash (Tencent Hy License; BETA, v1.3.177+, our GGUF v1.3.199+): arch hy_v4_flash - gated MLA with
    # sinks, 4 hyper-connection streams, a latent MoE and an Engram n-gram table (per_layer_token_embd, IQ4_NL here) read
    # through the page cache from the SSD.  zephel01's 32G96G (2026-11-21): Q3_K experts on the 18 layers that matter
    # most for Japanese, IQ2_XXS on the rest, 2 shards at the repo's top level (the imatrix file beside them is not
    # needed to run: quant_files skips it).  The pack as the model card's command (no --compat-bf16).  NVIDIA only: the
    # HIP build compiles the Hy4 path (an F32 prompt attention in place of the tensor-core one, the router on
    # gb::router_f32) but it has never run on an AMD GPU; one GPU (the engine refuses a layer split for Hy4); images
    # with AngelSlim's mmproj (HY4_MMPROJ, v1.3.277); no drafter (the DFly2 drafter is not in the file).  RTX 5090
    # (Gen4 x4), RAM tier 60 GB, iGPU off, mix459 + 512, median of 3: decode 52.2 tok/s (v1.3.199, the model card).
    # The RAM tier as V4.1's (the Engram rows keep the page cache full: RAM - 34 GB, 60 on 94); sampling the card's
    "hy4": {"repo": "zephel01/Hy4-flash-32G96G-GGUF", "quant": "32G96G", "quants": ("32G96G",), "folder": "",
            "prefix_file": "Hy4-flash-32G96G-", "model_name": "hy4-flash", "prefix": "hy4", "title": "Hy4-flash",
            "env": {}, "gb": 93, "pack_args": [], "sampling": {"temperature": 0.9, "top_p": 1.0},
            "nvidia_only": True,
            "nvidia_why": "Hy4-flash runs on NVIDIA GPUs only in this version (CUDA; the HIP build compiles its path, "
                          "but it has not run on an AMD GPU)",
            "one_gpu_why": "the engine has no layer split for Hy4"},
    # Tencent's Hy4.1-flash (Tencent Hy License 1.0; BETA, v1.3.297): Hy4-flash's architecture, tokenizer and chat
    # template with new weights.  Xylolabs' IQ2_M, pinned: IQ2_S experts (IQ3_S down on layers 1-5), Q8_0 projections
    # (the indexer's too), the Engram table IQ4_NL; images with their mmproj (HY41_MMPROJ).  Measured beside an own
    # 32G96G in hy4's layout (92.9 GB, 2026-12-24, reference Q8_0): KL 0.465 against 0.517, the use tests a tie - so no
    # file of ours.  (That was their file before they replaced shard 1 the same day; the new one is pinned)
    "hy41": {"repo": "Xylolabs/Hy4.1-flash-GGUF", "revision": "0cfc17175cba0420b0ac29a4e621f0ec1ad2fb29",
             "quant": "IQ2_M", "quants": tuple(HY41_FILES), "files_by_quant": HY41_FILES, "folder": "",
             "model_name": "hy4.1-flash", "prefix": "hy41", "title": "Hy4.1-flash",
             "env": {}, "gb": 92, "pack_args": [], "sampling": {"temperature": 0.9, "top_p": 1.0},
             "nvidia_only": True,
             "nvidia_why": "Hy4.1-flash runs on NVIDIA GPUs only in this version (CUDA; the HIP build compiles its path, "
                           "but it has not run on an AMD GPU)",
             "one_gpu_why": "the engine has no layer split for Hy4"},
    # ISTA-DASLab's Hy4.1-flash GSQ-RCO (Tencent Hy License 1.0): the expert types searched per layer and matrix; the IQ
    # builds carry Q1_0 experts (1 bit; read since v1.3.322).  The Engram table is a file of its own at BF16
    # (HY41_GSQ_ENGRAM, 126.7 GB on the SSD, shared by the builds)
    "hy41-gsq": {"repo": "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF", "revision": "3391f58804da748d8eb037a9c9be68d99726088e",
                 "quant": "IQ2_S", "quants": tuple(HY41_GSQ_FILES), "files_by_quant": HY41_GSQ_FILES, "folder": "",
                 "model_name": "hy4.1-flash-gsq", "prefix": "hy41-gsq", "title": "Hy4.1-flash GSQ-RCO (ISTA-DASLab)",
                 "env": {}, "gb": 181,
                 "gb_by_quant": {q: math.ceil(sum(f[1] for f in fs) / 1e9) for q, fs in HY41_GSQ_FILES.items()},
                 "pack_args": [], "sampling": {"temperature": 0.9, "top_p": 1.0},
                 "nvidia_only": True,
                 "nvidia_why": "Hy4.1-flash runs on NVIDIA GPUs only in this version (CUDA; the HIP build compiles its "
                               "path, but it has not run on an AMD GPU)",
                 "one_gpu_why": "the engine has no layer split for Hy4"},
    # orcarouter's Hy4.1-flash abliterated (Tencent Hy License, gated "auto": accept the terms on the repo's page with the
    # account setup's token is from; refusals removed by its maker).  Shard 1 the Engram table alone (Q5_0), the
    # experts mixed per layer and per matrix (IQ3_S / IQ4_XS / Q5_K / Q6_K, 87 GB), attn_k_b Q5_1, the indexer pooling
    # Q8_0 (iq_pack widens it to F32).  Mix-128G only: Mix-256G (Q8_0 experts) is past a 32 GB GPU + 128 GB RAM.  No
    # mmproj in the repo - the card leaves the image tower as it was, so HY41_MMPROJ is the one asked for
    "hy41-abl": {"repo": "orcarouter/Hy4.1-flash-abliterated-GGUF", "revision": "eaf181ff88bbdffbe4edb1228cceb1fc4e0166bc",
                 "quant": "Mix-128G", "quants": tuple(HY41_ABL_FILES), "files_by_quant": HY41_ABL_FILES, "folder": "",
                 "model_name": "hy4.1-flash-abliterated", "prefix": "hy41-abl",
                 "title": "Hy4.1-flash abliterated (orcarouter)",
                 "env": {}, "gb": 138, "pack_args": [], "sampling": {"temperature": 0.9, "top_p": 1.0},
                 "nvidia_only": True,
                 "nvidia_why": "Hy4.1-flash runs on NVIDIA GPUs only in this version (CUDA; the HIP build compiles its "
                               "path, but it has not run on an AMD GPU)",
                 "one_gpu_why": "the engine has no layer split for Hy4"},
    # XingChen-AGI's Xing4.1-Preview (Apache-2.0; BETA): GGUF arch deepseek32 (tools/xing41_convert.py from the official
    # FP8 checkpoint, upcast to BF16) - DeepseekV32's shape: 45 layers of MLA with a DSA indexer (past index_topk 2,048
    # positions a query attends to its best 2,048), the first 3 dense, 256 experts top-8 + a shared one on the other 42.
    # zephel01's 32G96G: IQ2_XS routed experts on all 42 MoE layers (our imatrix: 421,888 tokens, Japanese-heavy chats in
    # Xing's own template + en / zh / ja / code / math), everything else Q8_0; the MTP layer (blk.45) is kept in the
    # file (IQ4_XS experts) but not read yet - iq_pack drops it.  2 shards at the repo's top level (the imatrix file
    # beside them is not needed to run: quant_files skips it).  The pack as the plain command (no --compat-bf16).
    # NVIDIA only (the ds32 path is CUDA's; it has not run on an AMD GPU); one GPU (no layer split for ds32); one
    # conversation (no slots: the indexer keys are not in the snapshot yet); text only; no drafter.  32K context: what
    # the beta was checked at (the MLA caches cost VRAM on all 45 layers - 128K takes ~6 GB more than 32K).  The RAM
    # tier as V4.1's / Hy4's (RAM - 34 GB, 60 on 94): the SSD experts keep the page cache full.  Sampling the model
    # card's / generation_config's (temperature 0.8, top_p 0.95); its repetition_penalty 1.05 is left out: the engine's
    # --glm-pack path does not apply penalties.  "gb": 92 (91.9 GB: 2 shards of 47.5 + 44.4 GB)
    "xing41": {"repo": "zephel01/Xing4.1-Preview-32G96G-GGUF", "quant": "32G96G", "quants": ("32G96G",), "folder": "",
               "prefix_file": "Xing4.1-Preview-32G96G-", "model_name": "xing4.1-preview", "prefix": "xing41",
               "title": "Xing4.1-Preview", "env": {}, "gb": 92, "pack_args": [],
               "sampling": {"temperature": 0.8, "top_p": 0.95},
               "nvidia_only": True, "context": 32768,
               "nvidia_why": "Xing4.1-Preview runs on NVIDIA GPUs only in this version (CUDA; it has not run on an AMD "
                             "GPU)",
               "one_gpu_why": "the engine has no layer split for Xing4.1 (deepseek32)"},
    # Xing4.1-Flash (2026-12, Apache-2.0): the same shape with IndexShare - 12 of the 45 layers have a DSA indexer, the
    # other 33 attend the positions the last one chose (deepseek32.attention.indexer.types).  zephel01's own GGUFs from
    # the official checkpoint, one repo, a folder a PC size; everything but the routed experts Q8_0, the MTP layer kept.
    # 2027-01-01, RTX 5090 + 192 GB DDR5-5200, KL to the Q8_0 (4 x 1,199 positions, ja / en text and chats): 32G96G
    # 0.695, 32G128G 0.255; decode 34-41 / 23-28 tok/s, prompts 1,400-1,650 / 1,270-1,680 tok/s
    "xing41-flash": {"quant": "32G96G", "quants": ("32G96G", "32G128G"), "model_name": "xing4.1-flash",
                     "prefix": "xing41-flash", "title": "Xing4.1-Flash", "env": {}, "pack_args": [],
                     "sampling": {"temperature": 0.8, "top_p": 0.95},
                     "nvidia_only": True, "context": 32768,
                     "nvidia_why": "Xing4.1-Flash runs on NVIDIA GPUs only in this version (CUDA; it has not run on an "
                                   "AMD GPU)",
                     "one_gpu_why": "the engine has no layer split for Xing4.1 (deepseek32)",
                     "variants": {
                         "32G96G": {"repo": "zephel01/Xing4.1-Flash-GGUF", "folder": "32G96G",
                                    "prefix_file": "Xing4.1-Flash-32G96G-", "gb": 91, "vram": 32, "ram": 96},
                         "32G128G": {"repo": "zephel01/Xing4.1-Flash-GGUF", "folder": "32G128G",
                                     "prefix_file": "Xing4.1-Flash-32G128G-", "gb": 117, "vram": 32, "ram": 128}}},
    # KRAFTON's Raon-1 mini (Apache-2.0 per the model card; BETA, v1.3.211): GGUF arch raon1 - Raon-mHC (4 residual
    # streams), 18 RDA linear-attention layers and 7 NoPE gated MLA layers, 128 experts top-6, SiTU FFNs, and a
    # reasoning-effort steering vector the engine applies per request (GEN effort=).  KRAFTON's own Q4_K_M, one file at
    # the repo's top level (its SHA-256 on Hugging Face = the repo's SHA256SUMS line).  NVIDIA only: the HIP build
    # compiles the raon path but it has never run on an AMD GPU (and the prompt attention's tensor-core kernel is
    # CUDA's: HIP would read prompts a row at a time); one GPU (the engine refuses a layer split for raon); text only;
    # the DFlash drafter in the repo is not used yet.  2026-11-26, RTX 5090 (Gen4 x4), 123 GB RAM, iGPU off, 4K prompt +
    # 512, one run each, held to 32 (all in VRAM) / 16 / 12 / 8 GB (STRATA_GLM_VRAM_GB): decode 173 / 169 / 162 / 142
    # tok/s, the 4K prompt 6,480 / 3,610 / 3,130 / 2,500 tok/s.  The card's sampling for chat (temperature 1.0, top_p
    # 0.95, top_k 20); its presence_penalty 1.5 is left out: the engine's --glm-pack path does not apply penalties
    "raon": {"repo": "KRAFTON/Raon-1-mini-gguf", "quant": "Q4_K_M", "quants": ("Q4_K_M",), "folder": "",
             "prefix_tmpl": "raon-1-mini-{q}.", "model_name": "raon-1-mini", "prefix": "raon", "title": "Raon-1 mini",
             "env": {}, "gb": 20, "pack_args": [],
             "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
             "nvidia_only": True,
             "nvidia_why": "Raon-1 mini runs on NVIDIA GPUs only in this version (CUDA; the HIP build compiles its path, "
                           "but it has not run on an AMD GPU)",
             "one_gpu_why": "the engine has no layer split for Raon-1"},
    # Tencent's Hy-MT3-30B-A3B (Apache-2.0; a translation model, BETA): GGUF arch hy_v3 - every layer plain GQA with
    # q / k norms, 128 experts top-8 behind a sigmoid router, an ungated shared expert, the first layer dense (the
    # engine's laguna layers without the output gate).  Tencent's own Q4_K_M (default) and Q8_0, one file each at the
    # repo's top level.  NVIDIA only (the HIP build compiles the path, never run on an AMD GPU); text only; no drafter in
    # the files.  The card's sampling for the 30B (temperature 0.7, top_p 1.0, no top_k); its template's default
    # reasoning_effort no_think stays the server's default for this model
    "hymt3": {"repo": "tencent/Hy-MT3-30B-A3B-GGUF", "quant": "Q4_K_M", "quants": ("Q4_K_M", "Q8_0"), "folder": "",
              "prefix_tmpl": "Hy-MT3-30B-A3B-{q}.", "model_name": "hy-mt3-30b-a3b", "prefix": "hymt3",
              "title": "Hy-MT3-30B-A3B", "env": {}, "gb": 20, "gb_by_quant": {"Q4_K_M": 20, "Q8_0": 33}, "pack_args": [],
              "sampling": {"temperature": 0.7, "top_p": 1.0},
              "nvidia_only": True,
              "nvidia_why": "Hy-MT3 runs on NVIDIA GPUs only in this version (CUDA; the HIP build compiles its path, "
                            "but it has not run on an AMD GPU)",
              "one_gpu_why": "Hy-MT3's layer split is not checked yet"},
    # ai-sage's GigaChat4-37B-A4B (license: noncommercial use by individuals - LICENSE.txt in the repo; BETA): GGUF arch
    # gigachat4 - 24 gated delta-net layers and 8 MLA layers with a DSA indexer, every norm a GatedNorm, 192 experts
    # top-8 + a shared one, a logit softcap.  ai-sage's own Q4_K_M, one file in the repo's GigaChat4-37B-A4B-Q4_K_M
    # folder.  NVIDIA only (the HIP build compiles the giga path, it has not run on an AMD GPU); one GPU (no layer split
    # for giga); text only; the NextN (MTP) block in the file is not used yet.  The sampling of the model card's evals (temperature
    # 1.0, top_p 0.95)
    "giga4": {"repo": "ai-sage/GigaChat4-37B-A4B-GGUF", "quant": "Q4_K_M", "quants": ("Q4_K_M",),
              "folder": "GigaChat4-37B-A4B-Q4_K_M", "prefix_tmpl": "GigaChat4-37B-A4B-{q}.",
              "model_name": "gigachat4-37b-a4b", "prefix": "giga4", "title": "GigaChat4-37B-A4B",
              "env": {}, "gb": 24, "pack_args": [], "sampling": {"temperature": 1.0, "top_p": 0.95},
              "nvidia_only": True,
              "nvidia_why": "GigaChat4-37B-A4B runs on NVIDIA GPUs only in this version (CUDA; the HIP build compiles its "
                            "path, but it has not run on an AMD GPU)",
              "one_gpu_why": "the engine has no layer split for GigaChat4"},
    # Google's Gemma 4 26B-A4B-it (Apache-2.0; BETA): GGUF arch gemma4 - 30 layers, 25 sliding-window (1,024) and 5
    # full-attention ones (unified K = V there), 128 experts top-8 + a dense FFN in every layer, a logit softcap.
    # unsloth's GGUFs pinned to commit c099eb4 (GEMMA4_FILES); the default UD-Q4_K_XL (17.0 GB: 14.4 GB of experts,
    # 2.6 GB the rest), Q8_0 and the other UD quants by --quant.  The experts that do not fit the GPU go to RAM.  NVIDIA
    # only (the gemma4 path is CUDA's; never run on an AMD GPU); one GPU; images with the repo's mmproj (GEMMA4_MMPROJ);
    # the repo's MTP drafter beside the model (GEMMA4_MTP; the engine finds it there).  The card's sampling (temperature 1.0, top_p 0.95, top_k 64); thinking off
    # unless the request asks for it (its template's default).  Speed (RTX 5090, UD-Q4_K_XL, 4K prompt): 202 tok/s decode all in
    # VRAM, 194 held to 16 GB, 173 to 12 GB; prompts token by token (~200 tok/s)
    "gemma4": {"repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "quant": "UD-Q4_K_XL", "quants": tuple(GEMMA4_FILES),
               "revision": "c099eb48e663fd284577b04978a94ffccb261841",
               "files_by_quant": {q: (("gemma-4-26B-A4B-it-%s.gguf" % q, n, h),) for q, (n, h) in GEMMA4_FILES.items()},
               "gb_by_quant": {q: math.ceil(n / 1e9) for q, (n, h) in GEMMA4_FILES.items()},
               "folder": "", "prefix_tmpl": "gemma-4-26B-A4B-it-{q}.", "model_name": "gemma-4-26b-a4b-it",
               "prefix": "gemma4", "title": "Gemma 4 26B-A4B", "env": {}, "gb": 18, "pack_args": [],
               "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
               "nvidia_only": True,
               "nvidia_why": "Gemma 4 runs on NVIDIA GPUs only in this version (CUDA; it has not run on an AMD GPU)",
               "one_gpu_why": "the engine has no layer split for Gemma 4"},
    # Meta's Muse-Glimmer-1.5-30B (Apache-2.0; BETA): GGUF arch muse-glimmer - dense 28B, 52 layers: 39 sliding-window
    # (2,048, RoPE) and 13 full-attention ones (no RoPE), GQA 32 / 2 with q / k norms, a sigmoid output gate per
    # channel, sandwich norms, a normed embedding, a logit scale and softcap (the engine's laguna layers, dense).
    # unsloth's GGUFs pinned to commit 29b3d2c (MUSE_FILES): UD-Q4_K_XL (default, 15.7 GB) or Q8_0 (29.6 GB).  The FFN
    # rows that do not fit the GPU go to RAM.  NVIDIA only (the path is CUDA's; never run on an AMD GPU); one GPU; images
    # with the repo's mmproj (MUSE_MMPROJ); the repo's DFlash-2 drafter opt-in (--dflash: MUSE_DFLASH,
    # STRATA_MUSE_DFLASH).  The card's sampling (temperature
    # 1.0, top_p 0.95, top_k 64); reasoning_effort xhigh unless the request asks for another (its template's default)
    "muse-glimmer": {"repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF", "quant": "UD-Q4_K_XL", "quants": tuple(MUSE_FILES),
                     "revision": "29b3d2c34632b7d5f2df1a915c00cba1657d00b2",
                     "files_by_quant": {q: (("Muse-Glimmer-1.5-30B-%s.gguf" % q, n, h),) for q, (n, h) in
                                        MUSE_FILES.items()},
                     "gb_by_quant": {q: math.ceil(n / 1e9) for q, (n, h) in MUSE_FILES.items()},
                     "folder": "", "prefix_tmpl": "Muse-Glimmer-1.5-30B-{q}.", "model_name": "muse-glimmer-1.5-30b",
                     "prefix": "muse-glimmer", "title": "Muse-Glimmer-1.5-30B", "env": {}, "gb": 16, "pack_args": [],
                     "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                     "nvidia_only": True,
                     "nvidia_why": "Muse-Glimmer-1.5-30B runs on NVIDIA GPUs only in this version (CUDA; it has not run "
                                   "on an AMD GPU)",
                     "one_gpu_why": "the engine has no layer split for Muse-Glimmer"},
    # Muse-Glimmer-1.5-30B from other makers (v1.3.284; all Apache-2.0, BETA, the same engine path, sampling and
    # server template as "muse-glimmer"; MUSE_VARIANT_FILES pins each file):
    #   muse-glimmer-meta   Meta's own GGUF at commit 916bf4e: the INT4 weights of its quantization-aware training
    #                       stored as Q4_K (the file's own description), 15.7 GB; images with the repo's own mmproj
    #                       (MUSE_META_MMPROJ: Q4_1 / Q8_0, 1.66 GB), --dflash with the repo's INT4 drafter
    #                       (MUSE_META_DFLASH: Q4_K, its conv projections and selector BF16 - the engine serves those as
    #                       Q8_0 rows).  The repo also carries Meta's use policy (USAGE_POLICY.md: MUSE_META_LICENSE)
    #   muse-glimmer-unc    AtomicChat's Uncensored (refusals edited out by its maker) at commit 8ef2a4b: Q4_K_M (16.9
    #                       GB: Q4_K / Q6_K) or IQ4_XS (15.2 GB: IQ4_XS, attn_v Q5_K, the head Q6_K).  Its BF16 mmproj
    #                       is byte for byte unsloth's (the same SHA-256): MUSE_MMPROJ
    #   muse-glimmer-chips  Kujirachan's CHiPS-Abliterated (refusals reduced by its maker) at commit db97750: unsloth's
    #                       UD-Q4_K_XL with 13 of its 731 tensors rewritten (attn_output of 11 layers in 18-31, ffn_down
    #                       of layers 23 and 28).  No mmproj in the repo: MUSE_MMPROJ
    # AtomicChat's files name the pre-tokenizer "llama4"; the vocabulary, merges and token types are Meta's - tools/strata_tokenizer.py reads them as "inkling2", the name Meta's and unsloth's files carry.
    "muse-glimmer-meta": muse_entry(
        "muse-glimmer-meta", "meta-models/Muse-Glimmer-1.5-30B-GGUF", "916bf4e6737f6e99751310a7d4c569f21da516aa",
        "INT4-Q4_K", "Muse-Glimmer-1.5-30B INT4", "muse-glimmer-1.5-30b-int4", "Muse-Glimmer-1.5-30B-{q}."),
    "muse-glimmer-unc": muse_entry(
        "muse-glimmer-unc", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        "8ef2a4b676103e8541a885c86f28203a9b0e49d4", "Q4_K_M", "Muse-Glimmer-1.5-30B Uncensored",
        "muse-glimmer-1.5-30b-uncensored", "Muse-Glimmer-1.5-30B-Uncensored-{q}."),
    "muse-glimmer-chips": muse_entry(
        "muse-glimmer-chips", "Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF",
        "db97750adb89ea93fd3a4c0f612034ce87b877c8", "UD-Q4_K_XL", "Muse-Glimmer-1.5-30B CHiPS-Abliterated",
        "muse-glimmer-1.5-30b-chips-abliterated", "Muse-Glimmer-1.5-30B-CHiPS-Abliterated-{q}."),
    # orcarouter's abliterated (Apache-2.0, gated "auto": accept the terms on the repo's page with the account setup's
    # token is from; refusals removed by its maker - the card's disclaimer applies) at commit 0b33827: mixed stock
    # llama.cpp types with an importance matrix, Mix-18G (18.0 GB: attn_q IQ3_S in layers 0-17, else Q4_K; attn_k
    # Q5_K, attn_v Q6_K, the gate Q4_K; the FFN Q4_K / Q5_K / Q6_K, ffn_down IQ3_S in layers 0-3; the head Q5_K) or
    # Mix-12G (12.0 GB: IQ2_S / IQ3_XXS / IQ3_S / Q4_K matrices, attn_v Q5_K, the embedding Q3_K - read on the host -
    # and the head Q4_K; its maker: long reasoning and math clearly degrade).  Images with the repo's own mmproj
    # (MUSE_ABL_MMPROJ: Q8_0; its BF16 one has unsloth's tensors byte for byte, only the header's name differs).
    # The repo also carries Meta's use policy (USAGE_POLICY.md, the same bytes as Meta's repo's: MUSE_ABL_LICENSE).
    # Its files name the pre-tokenizer "llama4" as AtomicChat's do
    "muse-glimmer-abl": muse_entry(
        "muse-glimmer-abl", "orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF",
        "0b338279be2651a266a42f470bd71a278ab0371c", "Mix-18G", "Muse-Glimmer-1.5-30B abliterated (orcarouter)",
        "muse-glimmer-1.5-30b-abliterated", "Muse-Glimmer-1.5-30B-abliterated-{q}."),
    # ISTA-DASLab's GSQ-RCO GGUFs (Apache-2.0 and Meta's use policy; 2026-12-21) at commit 50d3ef7: Meta's weights, each
    # of the 313 searched matrices given its own type of 14 (IQ1_S .. Q6_K, Q2_0 among them: GSQ rounding, an RCO
    # search under a size budget), attn_k / attn_v Q8_0, the token embedding BF16 (read on the host).  IQ3_XXS (3.00
    # bpw, the card's 99.7% of the base's task average) by default; IQ2_XS (2.50), IQ2_S (2.75), IQ3_S (3.24).  Images
    # with unsloth's mmproj (the repo's BF16 one is its own conversion of the same encoder), --dflash with Meta's drafter
    "muse-glimmer-gsq": muse_entry(
        "muse-glimmer-gsq", "ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "50d3ef7c9a9df569ab7ada95cb9bd816bb9279e1",
        "IQ3_XXS", "Muse-Glimmer-1.5-30B GSQ-RCO", "muse-glimmer-1.5-30b-gsq-rco", "Muse-Glimmer-1.5-30B-GSQ-RCO-{q}."),
    # Ora Computing's GGUFs (Apache-2.0; 2026-12-22) at commit 58f7004: Meta's weights, each layer given a stock llama.cpp
    # type by a sensitivity-measured allocation under a size budget, then post-training quantization on calibration
    # data.  3.1bpw (10.7 GB; the card: 100.1% of the original's average over eight benchmarks, KL 0.050) by default,
    # 2.5bpw (8.9 GB, 98.9%).  Images with unsloth's mmproj (the repo has none); the repo's drafter is Meta's INT4 one
    # byte for byte (MUSE_META_DFLASH's SHA-256), which --dflash sets up from Meta's repo
    "muse-glimmer-ora": muse_entry(
        "muse-glimmer-ora", "oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF", "58f7004c2a7fec4c466aa8ea4522209f01e1b626",
        "3.1bpw", "Muse-Glimmer-1.5-30B Ora", "muse-glimmer-1.5-30b-ora", "Muse-Glimmer-1.5-30B-Ora-{q}."),
    # huihui-ai's abliterated (Apache-2.0; 2026-12-25) at commit fe43a2f: unsloth's quants edited in place, attn_output
    # and ffn_down of all 52 layers (104 of the 731 tensors) rewritten in unsloth's own types - and written with four
    # dimensions, [.., .., 1, 1].  UD-Q4_K_XL by default, Q8_0.  The repo's mmproj is unsloth's byte for byte
    # (MUSE_MMPROJ's SHA-256); --dflash with Meta's drafter
    "muse-glimmer-huihui": muse_entry(
        "muse-glimmer-huihui", "huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF",
        "fe43a2fd3bd3045da5ad4df7fac0a5e3969d4ddc", "UD-Q4_K_XL", "Muse-Glimmer-1.5-30B abliterated (huihui-ai)",
        "muse-glimmer-1.5-30b-huihui-abliterated", "Muse-Glimmer-1.5-30B-{q}."),
    # synthetic0x's Heretic (Apache-2.0; refusals removed by its maker) at commit 80365b3: 30 stock llama.cpp types with
    # an importance matrix made on the edited weights; offered here: Q4_K_M (16.9 GB, default) and IQ4_XS (15.2 GB)
    "muse-glimmer-heretic": muse_entry(
        "muse-glimmer-heretic", "synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF",
        "80365b3aefedb605a56026973f8fdb8c0263517e", "Q4_K_M", "Muse-Glimmer-1.5-30B Heretic (synthetic0x)",
        "muse-glimmer-1.5-30b-heretic", "Muse-Glimmer-1.5-30B-Heretic-{q}."),
    # mrfakename's abliterated (Apache-2.0; refusals removed by its maker with the Lucid toolkit: a rank-2 subspace out of
    # attn_output and ffn_down of all 52 layers) at commit 765cb7a: INT4-Q4_K, Meta's own INT4 file with those 104
    # tensors rewritten as Q4_K (15.7 GB, default), or Q4_K_M from the edited BF16 (16.9 GB).  The repo's mmproj and drafter
    # are Meta's byte for byte (MUSE_META_MMPROJ's and MUSE_META_DFLASH's SHA-256), set up from Meta's repo
    "muse-glimmer-lucid": muse_entry(
        "muse-glimmer-lucid", "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF",
        "765cb7ae2727d12af19b7b1ab97ff3bab1cf8e64", "INT4-Q4_K", "Muse-Glimmer-1.5-30B abliterated (mrfakename)",
        "muse-glimmer-1.5-30b-lucid-abliterated", "Muse-Glimmer-1.5-30B-abliterated-{q}."),
    # LLM-jp's llm-jp-4.2-8b-thinking (Apache-2.0; BETA): GGUF arch llama - dense 8B, 32 layers, GQA 32 / 8, a SwiGLU FFN,
    # RoPE to 65,536 tokens (the engine's laguna layers, dense, without gate and q / k norms: from_gguf_llama).  The makers'
    # GGUFs pinned to commit 65a67ff (LLMJP42_FILES).  A Unigram tokenizer (pre llmjp4) and OpenAI's Harmony format
    # (HarmonyMessages): reasoning_effort low / medium / high, "medium" when absent, no thinking off.  The card's
    # sampling (temperature 0.8, top_p 1.0, top_k 64).  NVIDIA only (never run on an AMD GPU), one GPU, no drafter:
    # repeats are copied up to 7 tokens a window.  2026-12-28, RTX 5090: bench/llmjp-20261228
    "llmjp42-8b": {"repo": "llm-jp/llm-jp-4.2-8b-thinking-GGUF", "quant": "Q4_K_M", "quants": tuple(LLMJP42_FILES),
                   "revision": "65a67ffcb6a89e8227fde913a473d7eeb86db184",
                   "files_by_quant": {q: (("llm-jp-4.2-8b-thinking-%s.gguf" % q, n, h),) for q, (n, h) in
                                      LLMJP42_FILES.items()},
                   "gb_by_quant": {q: math.ceil(n / 1e9) for q, (n, h) in LLMJP42_FILES.items()},
                   "folder": "", "prefix_tmpl": "llm-jp-4.2-8b-thinking-{q}.", "model_name": "llm-jp-4.2-8b-thinking",
                   "prefix": "llmjp42-8b", "title": "llm-jp-4.2-8b-thinking", "env": {}, "gb": 6, "pack_args": [],
                   "sampling": {"temperature": 0.8, "top_p": 1.0, "top_k": 64},
                   "text_only": True, "nvidia_only": True,
                   "nvidia_why": "llm-jp-4.2-8b-thinking runs on NVIDIA GPUs only in this version (CUDA; it has not run "
                                 "on an AMD GPU)",
                   "one_gpu_why": "the engine has no layer split for llm-jp-4.2"},
    # NVIDIA's Nemotron-Labs Cascade-3-30B-A3B (OpenMDW-1.1; BETA): GGUF arch nemotron_h_moe - 52 layers: 23 Mamba-2
    # mixers, 23 MoE layers (128 experts top-6 + a shared expert, ReLU^2) and 6 attention layers without positions.
    # zephel01's own GGUFs pinned to commit 5ef65e7 (CASCADE3_FILES): IQ4_NL (default), Q4_0 or Q5_0 experts, the rest
    # Q8_0.  NVIDIA only (the nemotron_h path is CUDA's; never run on an AMD GPU); one GPU, the whole file in VRAM (no
    # CPU lane for its experts yet: cascade3_gpu_check); text only; no drafter in the files (--dflash: CASCADE3_DFLASH).  The chat template is the
    # GGUF's (ChatML with <think>: thinking on unless the request turns it off; Qwen3-Coder style tool calls).
    # NVIDIA's sampling (temperature 1.0, top_p 0.95).  2026-12-20, RTX 5090, IQ4_NL: prompts 512 / 2,048 / 8,192 at
    # 6,344 / 14,830 / 18,661 tok/s, decode 348 tok/s
    "cascade3": {"repo": "zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF", "quant": "IQ4_NL",
                 "quants": tuple(CASCADE3_FILES), "revision": "5ef65e7e1899374e4e4e3d5d9bae85dba8c42063",
                 "files_by_quant": {q: (f,) for q, f in CASCADE3_FILES.items()},
                 "gb_by_quant": {q: math.ceil(f[1] / 1e9) for q, f in CASCADE3_FILES.items()},
                 "folder": "", "prefix_tmpl": "Cascade-3-30B-A3B-E_{q}-R_Q8_0-",
                 "model_name": "nemotron-labs-cascade-3-30b-a3b", "prefix": "cascade3",
                 "title": "Nemotron-Labs Cascade-3-30B-A3B", "env": {}, "gb": 19, "pack_args": [], "context": 65536,
                 "sampling": {"temperature": 1.0, "top_p": 0.95}, "nvidia_only": True,
                 "nvidia_why": "Nemotron-Labs Cascade-3-30B-A3B runs on NVIDIA GPUs only in this version (CUDA; it has "
                               "not run on an AMD GPU)",
                 "one_gpu_why": "the engine has no layer split for Nemotron-H"},
    # Baidu's ERNIE-5.5-Flash-Preview (Apache-2.0; BETA): Xylolabs' GGUFs for llama.cpp PR #31925, arch ernie5_5 - HCA
    # layers with VHA and a gate, 6 MLA + DSA layers, a latent MoE (512 experts top-10, two routers), SiTU, MultiMax on
    # the logits.  Xylolabs' IQ2_XXS (IQ2_XXS gate / up, IQ2_XS down; 5 parts at the repo's top level, 82.84 GB; the
    # SHA-256 from Hugging Face's file list); the pack is --compat-bf16 (iq_pack.py splits the router and joins k_b /
    # v_b, tools/test_iq_pack_ernie5.py).  NVIDIA only (the HIP build compiles the ernie path, never run on an AMD GPU);
    # one GPU (no layer split for ernie); text only; the batched prompt path (its attention a row at a time).
    # no drafter (the files have no DSpark head).  2026-11-28, RTX 5090 (Gen4 x4), 123 GB RAM, iGPU off, RAM tier 36 GB,
    # 4K prompt + 512, median of 3: decode 21.7 tok/s, the prompt (a token at a time) ~20.7; 24 GB 14.3 / ~13.8;
    # the batched prompt path 90 tok/s at 4,020 and 15,847 tokens (11.1 ms/tok, 24 GB not measured).  The 16K
    # context: the runs were 8K (the needle at 4.6K; the 15,847-token prompt at 20K).  Sampling the GGUF's general.sampling (temperature 1.0, top_p 0.95)
    "ernie55": {"repo": "Xylolabs/ERNIE-5.5-Flash-Preview-GGUF", "quant": "IQ2_XXS", "quants": ("IQ2_XXS",),
                "folder": "", "prefix_tmpl": "ERNIE-5.5-Flash-Preview-{q}-", "model_name": "ernie-5.5-flash-preview",
                "prefix": "ernie55", "title": "ERNIE-5.5-Flash-Preview", "env": {}, "gb": 83,
                "pack_args": ["--compat-bf16"], "sampling": {"temperature": 1.0, "top_p": 0.95},
                "nvidia_only": True, "context": 16384,
                "nvidia_why": "ERNIE-5.5-Flash-Preview runs on NVIDIA GPUs only in this version (CUDA; the HIP build "
                              "compiles its path, but it has not run on an AMD GPU)",
                "one_gpu_why": "the engine has no layer split for ERNIE 5.5"},
    "qwen35": {"repo": "zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF", "quant": "IQ3_XXS-B2", "quants": ("IQ3_XXS-B2",),
               "folder": "", "prefix_file": "Qwen3.5-122B-A10B-IQ3_XXS-B2-", "model_name": "qwen3.5-122b-a10b",
               "prefix": "qwen35", "title": "Qwen3.5-122B-A10B", "env": {}, "gb": 51, "pack_args": [],
               "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
    # zephel01's Qwen3.8-Flash-Next and GLM-5.3-Flash GGUFs: one repo a PC size, so each quant (the size) names its
    # repo, the folder inside it and the shards' file prefix ("variants").  Qwen3.8's MTP drafter is in the shards
    "qwen38": {"quant": "16G64G", "quants": ("12G32G", "16G64G", "24G64G"), "model_name": "qwen3.8-flash-next",
               "prefix": "qwen38", "title": "Qwen3.8-Flash-Next", "env": {}, "pack_args": ["--fast"],
               "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
               "variants": {
                   "12G32G": {"repo": "zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF", "folder": "L448",
                              "prefix_file": "Qwen3.8-Flash-Next-12G32G-L448-", "gb": 67, "vram": 12, "ram": 32},
                   "16G64G": {"repo": "zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF", "folder": "",
                              "prefix_file": "Qwen3.8-Flash-Next-16G64G-", "gb": 87, "vram": 16, "ram": 64},
                   "24G64G": {"repo": "zephel01/Qwen3.8-Flash-Next-IQ3_M-24G64G-GGUF", "folder": "",
                              "prefix_file": "Qwen3.8-Flash-Next-24G64G-", "gb": 94, "vram": 24, "ram": 64}}},
    "glm": {"quant": "32G96G", "quants": ("32G96G", "32G128G"), "model_name": "glm-5.3-flash", "prefix": "glm",
            "title": "GLM-5.3-Flash", "env": {}, "sampling": {"temperature": 1.0, "top_p": 0.95},
            "variants": {
                "32G96G": {"repo": "zephel01/GLM-5.3-Flash-IQ2_XS-32G96G-GGUF", "folder": "S1",
                           "prefix_file": "GLM-5.3-Flash-S1-", "gb": 94, "vram": 32, "ram": 96},
                "32G128G": {"repo": "zephel01/GLM-5.3-Flash-IQ3_XXS-32G128G-GGUF", "folder": "Q120d",
                            "prefix_file": "GLM-5.3-Flash-Q120d-", "gb": 128, "vram": 32, "ram": 128}}},
    # Perplexity's Hydra-1-Flash (a multi-agent RL fine-tune of GLM-5.3-Flash, MIT): zephel01's GGUF made from the FP8
    # release (GPTQ, own calibration). Same engine path as "glm" (glm5-next); 2026-12-18, RTX 5090, RAM tier 60:
    # 8K prompt 1,104 tok/s, decode 51.9 tok/s; review set100 79% (GLM-5.3 32G96G 77%), LegalBench 166/200 (165)
    "hydra": {"quant": "32G96G", "quants": ("32G96G",), "model_name": "hydra-1-flash", "prefix": "hydra",
              "title": "Hydra-1-Flash", "env": {}, "sampling": {"temperature": 1.0, "top_p": 0.95},
              "variants": {
                  "32G96G": {"repo": "zephel01/Hydra-1-Flash-IQ2_XXS-32G96G-GGUF", "folder": "IQ2_XXS",
                             "prefix_file": "Hydra-1-Flash-IQ2_XXS-", "gb": 97, "vram": 32, "ram": 96}}},
    # Mistral's NemoChonk-Nano-95B-A7B-Preview ("Mistral 5 Nano", Mistral 5 Ecosystem Open-Weight License; BETA): GGUF
    # arch nemochonk - 40 blocks, 32 gated-delta-product mixers and 8 MQA attention blocks over 3 residual streams, a
    # latent MoE (512 experts top-10, ReLU^2) in 28 of them.  Third-party GGUFs as their makers quantized them (the
    # matrices served as stored: Q8_0, or Q4_K / Q6_K in the Q4_K_M files; nothing requantized), each pinned:
    #   nemochonk-nano       AtomicChat's IQ2_XXS (28.9 GB: experts IQ2_XXS, Q2_K down in 2 layers) and Q4_K_M (59.1 GB,
    #                        2 shards: experts Q4_K / Q6_K); no MTP block in the files; AtomicChat's own chat template
    #                        is simplified (NEMOCHONK_TEMPLATE: setup puts Mistral's in the pack)
    #   nemochonk-nano-unc   AtomicChat's Uncensored (refusals edited out by its maker), the same two quants and layout
    #   nemochonk-nano-ggml  ggml-org's IQ2_M (37.0 GB: experts IQ2_S / IQ3_S; llama.cpp's own conversion, MTP block kept
    #                        in the file and dropped by the pack) and MXFP4 (59.9 GB, one file: every matrix BF16, the
    #                        experts in Mistral's own MXFP4 - the unquantized reference, the same conversion as ours)
    #   nemochonk-nano-lms   lmstudio-community's MXFP4_MOE (55.2 GB, 2 shards: the experts in Mistral's own MXFP4)
    #   nemochonk-nano-ud    unsloth's UD-Q4_K_XL (53.4 GB, 2 shards in the repo's UD-Q4_K_XL/ folder: the experts in
    #                        Mistral's own MXFP4, every other matrix Q8_0, no MTP block in the file - the repo has it
    #                        apart, mtp/, not taken; unsloth's chat template is its own text (10,060 bytes) and renders
    #                        the 35 golden requests of tools/fixtures/nemochonk_chat_golden.json as Mistral's does)
    #   nemochonk-nano-q6    zephel01's Q6_K-MXFP4 (54.2 GB, 2 shards in the repo's Q6_K-MXFP4/ folder): our BF16 +
    #                        MXFP4 conversion with every dense matrix requantized to Q6_K (token embedding Q8_0, output
    #                        Q6_K), the experts Mistral's own MXFP4 as released.  The dense weights are read whole for
    #                        every token: 3.45 GB instead of 4.28 at Q8_0.  2026-12-22 (repo commit c2e03b4): remade
    #                        with an importance matrix (llama-imatrix, 400 x 512 tokens of mixed calibration text, not
    #                        the KL text) - the -imat- files; the first upload (no imatrix, -54G- files) is at 2816f1b.
    #                        RTX 5090, RAM tier 60, a 128K context, plain decode: 168-173 tok/s (UD-Q4_K_XL 156);
    #                        against llama.cpp on our BF16 + MXFP4 file (8-bit activations, 9 chunks): KL 0.0028, same
    #                        top-1 97.1%, PPL 11.718 (no imatrix: 0.0034, 96.2%, 11.739; UD-Q4_K_XL on the same base:
    #                        KL 0.0014, 97.8%, 11.723; the base 11.716)
    #   nemochonk-nano-q4    zephel01's Q4_K-MXFP4 (53.4 GB, the same repo's Q4_K-MXFP4/ folder; 2026-12-22): the same
    #                        with the dense matrices Q4_K (imatrix).  180-184 tok/s, KL 0.0154, same top-1 93.2%, PPL
    #                        11.878 (no imatrix it was 0.0196 / 91.9%) - faster, further from the original
    #   nemochonk-nano-chips Kujirachan's CHiPS-Abliterated (refusals reduced by its maker) at commit 82a2f5f: unsloth's
    #                        six main quants with 62 of 1,048 tensors rewritten in the same types and sizes (the
    #                        outputs of attention / the mixers, the shared expert and the latent MoE in layers 13-36;
    #                        the routed experts are unsloth's bytes).  UD-Q4_K_XL's header is unsloth's, tensor for
    #                        tensor and key for key, so its speed is nemochonk-nano-ud's
    # The engine in this version (2026-12-19): a batched prompt path (chunked gated delta product, the DSA indexer, the
    # lend shadow), decode with the CPU lane on by default (the RAM tier's experts computed on the CPU; off:
    # STRATA_NC_CPU_LANE=0), context NEMOCHONK_CONTEXT, MTP drafts opt-in only (STRATA_NC_MTP=1, unsloth's mtp/ folder
    # read when beside the quant's; from v1.3.282 their window keeps the CPU lane: code and short answers +12-14%, long
    # prose and Japanese within 2% of plain decode - no default), images on every key with unsloth's
    # mmproj (NEMOCHONK_MMPROJ), one NVIDIA GPU.  The tested file is
    # nemochonk-nano-ud (RTX 5090 at PCIe Gen4 x4, 121 GB RAM, RAM tier 60): llama.cpp PPL 11.7226; against llama.cpp
    # on the same file KL 0.00134, same top-1 98.0%; decode 156-159 tok/s (llama.cpp 90.9, -ncmoe 19); ~65 s to the
    # server ready; the server's checks (Japanese, effort low / high, a tool round trip, a JSON schema, needles at 14K
    # and 21.8K in a 32K context; v1.3.282, a 128K context: needles at 30K / 62K / 125K, a picture before 70K tokens of
    # text, a 125K prompt read at 5,838 tok/s and answered at 107-108 - llama-server 183 and 73) pass.  Earlier: our BF16 + MXFP4 conversion (not on Hugging Face) against llama.cpp,
    # KL 0.00059, same top-1 98.9%.  Also measured (2026-12-19, same machine and method, each against llama.cpp on
    # its own file; the server's checks Japanese / effort / tool round trip / JSON schema pass): lmstudio's MXFP4_MOE
    # (the same layout as unsloth's) PPL 11.7216, KL 0.00141 decode / 0.00114 prompt, same top-1 97.6-97.8%, decode
    # 157-160 tok/s (llama.cpp 90.5, -ncmoe 19), prompts 8K 3,171 / 32K 5,670 tok/s; ggml-org's MXFP4 (BF16) PPL
    # 11.7124, KL 0.00055 / 0.00054, same top-1 99.0%, decode 116-117 tok/s (llama.cpp 69.8, -ncmoe 23), prompts 8K
    # 2,826 / 32K 5,498 tok/s.  The other files load (AtomicChat's IQ2_XXS all in VRAM, a 22.0 GB pool) but are
    # not fully measured - the VRAM / RAM sizes named for them are computed from the files' sizes
    "nemochonk-nano": nemochonk_entry(
        "nemochonk-nano", "AtomicChat/NemoChonk-Nano-95B-A7B-GGUF", "00da9f5e09de51131679705f0e655ecf7e0412be",
        "IQ2_XXS", "NemoChonk-Nano", "nemochonk-nano-95b-a7b", chat_template=NEMOCHONK_TEMPLATE),
    "nemochonk-nano-unc": nemochonk_entry(
        "nemochonk-nano-unc", "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF",
        "82f4e9c59bfe0e04dbf76d3c650d07094358c7b4", "IQ2_XXS", "NemoChonk-Nano Uncensored",
        "nemochonk-nano-95b-a7b-uncensored", chat_template=NEMOCHONK_TEMPLATE),
    "nemochonk-nano-ggml": nemochonk_entry(
        "nemochonk-nano-ggml", "ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        "5b23cecc099385045e5a93341377e3996b42a536", "IQ2_M", "NemoChonk-Nano", "nemochonk-nano-95b-a7b"),
    "nemochonk-nano-lms": nemochonk_entry(
        "nemochonk-nano-lms", "lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        "57dea295ebb07c8b4c0c60aaf1503f641a84a5f1", "MXFP4_MOE", "NemoChonk-Nano", "nemochonk-nano-95b-a7b"),
    "nemochonk-nano-ud": nemochonk_entry(
        "nemochonk-nano-ud", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
        "25d0e9572ce7fec24a70273d1b1e745f5f052290", "UD-Q4_K_XL", "NemoChonk-Nano", "nemochonk-nano-95b-a7b"),
    "nemochonk-nano-q6": nemochonk_entry(
        "nemochonk-nano-q6", "zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF", "c2e03b4b32e5abfb926410e0c8f0521dc0de7cf8", "Q6_K-MXFP4",
        "NemoChonk-Nano", "nemochonk-nano-95b-a7b"),
    "nemochonk-nano-q4": nemochonk_entry(
        "nemochonk-nano-q4", "zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF", "c2e03b4b32e5abfb926410e0c8f0521dc0de7cf8", "Q4_K-MXFP4",
        "NemoChonk-Nano", "nemochonk-nano-95b-a7b"),
    "nemochonk-nano-chips": nemochonk_entry(
        "nemochonk-nano-chips", "Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF",
        "82a2f5fbd88cf35797a47271f5ddaf3bf5b003c5", "UD-Q4_K_XL", "NemoChonk-Nano CHiPS-Abliterated",
        "nemochonk-nano-95b-a7b-chips-abliterated"),
    # Mistral 5 Flash (BETA): 422B, 24B active.  Xylolabs' GSQ-RCO IQ2_XXS (124.7 GB: experts 112.6, the rest ~12 on the GPU).
    # 2026-12-24, RTX 5090 at PCIe Gen4 x4, 121 GB RAM, RAM tier 60: the llama.cpp logits to within llama.cpp's own
    # ubatch-to-ubatch spread (KL 0.055 / 0.050 token / prompt path, llama.cpp 1024 vs 256 0.055); decode 51-56 tok/s
    # with the disk tail skip (without it 37-44, KL 0.055 -> 0.096); review set100 with thinking 95% (effort low) / 96%
    # (high), V4.1 1214 96%.  The files carry no chat template: Mistral's (the Nano's; the same tokenizer) goes in the pack
    "nemochonk-flash": nemochonk_entry(
        "nemochonk-flash", "Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF",
        "01ce8997f37bad80e45c7df6ffd4919e7f45c5f6", "IQ2_XXS", "NemoChonk-Flash", "nemochonk-flash-422b-a24b",
        chat_template=NEMOCHONK_TEMPLATE,
        env={"STRATA_GLM_DISK_READERS": "8", "STRATA_GLM_TAIL_SKIP": "4", "STRATA_GLM_TAIL_SKIP_DISK": "1"},
        nvidia_why="NemoChonk-Flash runs on NVIDIA GPUs only in this version (CUDA; it has not run on an AMD GPU)"),
    # Z.ai's GLM-5.4 (BETA, text only): ~7.2 GB of experts a token, so slow wherever they are not in RAM
    "glm54": glm54_entry("glm54", "AtomicChat/GLM-5.4-GSQ-RCO-GGUF", "2779be73fd2c6dbd188cd04635d0fcd39867277a",
                         "GLM-5.4", "glm-5.4"),
    "glm54-unc": glm54_entry("glm54-unc", "AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF",
                             "d58ff8c1ef297a4dc7328c0249effa51aa1068a2", "GLM-5.4 Uncensored", "glm-5.4-uncensored"),
}
HF_FILE = "https://huggingface.co/{repo}/resolve/main/{path}"


def engram_option(model: dict, choice: str | None) -> dict | None:
    """The non-default Engram descriptor selected by --engram; None for the default IQ4_NL table."""
    if not choice or choice == "iq4nl":
        return None
    opt = model.get("engram_" + choice)
    if not opt:
        raise ValueError(f"--engram {choice} is not available for {model['title']}")
    return opt


def engram_files(model: dict, files, opt: dict | None) -> list:
    """The quant's files without the default separate Engram tuple when an alternative table is selected."""
    if not opt:
        return list(files)
    default = Path(model["engram_file"]).name
    return [f for f in files if Path(f[0]).name != default]


def engram_from_group(model: dict, mdir: Path) -> tuple:
    """fetch_files' group for a model whose Engram table is another entry's separate file ("engram_from": its key):
    (that repo, this model's folder, [the file]) - linked when that entry was set up before."""
    src = MODELS[model["engram_from"]]
    f = next(f for f in src["files_by_quant"][src["quant"]] if Path(f[0]).name == model["engram_file"])
    return src["repo"], mdir, [f]


def iq_pack_args(model: dict, mdir: Path, engram_path: Path | None = None) -> list[str]:
    """tools/iq_pack.py options after --out: the model's pack_args and, where the Engram table is a separate GGUF,
    --engram <its path> (ISTA-DASLab's 1214 layout; its file is not numbered as a backbone shard)."""
    args = list(model.get("pack_args", ["--compat-bf16"]))
    if engram_path is not None:
        args += ["--engram", str(engram_path)]
    elif model.get("engram_file"):
        args += ["--engram", str(mdir / Path(model["engram_file"]).name)]
    return args


def pack_source_differs(pack: Path, first: str) -> bool:
    """True when the pack's index names a different GGUF than `first` (iq_pack.py writes "... from <file>" on its first
    line): a file remade in the same folder under a new name.  No index, or no name in it: False (nothing to compare)"""
    try:
        with open(pack / "index.txt", encoding="utf-8") as f:
            head = f.readline()
    except OSError:
        return False
    if " from " not in head:
        return False
    return head.rsplit(" from ", 1)[1].strip() != first
HF_TREE = "https://huggingface.co/api/models/{repo}/tree/main/{folder}"
# what step 2 says about Inkling 2 Small (2026-11-29, RTX 5090 Gen4 x4 + 123 GB RAM, tier 89 GB, 64K, median of 3)
INK2S_NOTE = ("Inkling 2 Small IQ2_XXS-mix on an RTX 5090 (PCIe Gen4 x4) + 123 GB RAM (RAM tier 89 GB): decode 31.2 "
              "tok/s after a 4K prompt, 28.8 after 32K; prompts 409 tok/s at 4K, 1,539 at 32K")
# DeepSeek V4.1 Flash entries (one engine path: the RAM / prefill tiers and the drafter note of "v41")
V41_KEYS = ("v41", "v41-gsq", "v41-coder", "v41-1214", "v41-1214-gsq", "v41-1214-ista-gsq", "v41-1214-ud", "v41-1214-abl", "v41-1214-huihui", "v41-1214-gsq-unc", "v41-1214-gsq-hh", "v41-1214-atomic", "v41-1214-maya", "v41-1214-e312")
V41_1017_KEYS = ("v41", "v41-gsq", "v41-coder")   # (the 1017 checkpoint: its image tower)
XING41_KEYS = ("xing41", "xing41-flash")   # Xing4.1-Preview and -Flash (deepseek32, one engine path)
HY4_KEYS = ("hy4", "hy41", "hy41-gsq", "hy41-abl")   # Hy4-flash and Hy4.1-flash (one engine path)
HY41_DFLY_KEYS = ("hy41", "hy41-gsq")   # ... with the DFly2.1 drafter (HY41_DFLY; hy41-abl: not measured)
NEMOCHONK_KEYS = tuple(NEMOCHONK_FILES)   # NemoChonk-Nano's files (one engine path)
NEMOCHONK_FLASH_KEYS = tuple(NEMOCHONK_FLASH_FILES)   # NemoChonk-Flash's: the same path, larger than GPU + RAM on most PCs
GLM54_KEYS = tuple(GLM54_FILES)
DSPARK_1214_KEYS = ("v41-1214", "v41-1214-gsq", "v41-1214-ista-gsq", "v41-1214-ud", "v41-1214-abl", "v41-1214-huihui", "v41-1214-gsq-unc", "v41-1214-gsq-hh", "v41-1214-atomic", "v41-1214-maya", "v41-1214-e312")   # (--dspark: Lucebox's 1214 drafter)
# DeepSeek V4.1's image encoders (projector deepseek41v, strata-vision with tools/vision/dsv41v_patch.py): unsloth's BF16
# mmproj of each checkpoint, pinned (2026-12-19).  The 1214 tower is retrained (all 298 tensors differ from 1017's,
# weight cosine ~0.996): the 1214 keys take 1214's.  Checked against llama.cpp's own mtmd (full-precision attention:
# row cosine >= 0.998, mean 0.99998) and through the server on zephel01's 1214 132G, unsloth's UD-IQ1_M, AtomicChat's Atomic-IQ2_XXS and the
# 1017 132G.  The image rows route with exp_probs_b_vl, which iq_pack.py writes beside the pack from the GGUF (every
# V4.1 GGUF setup takes carries it - the same values in all of them, 1017 and 1214)
DS41_MMPROJ = {
    "1017": {"repo": "unsloth/DeepSeek-V4.1-Flash-1017-GGUF", "revision": "dfcee0ec8d6b874c6663eca0fc55d90ab32534c8",
             "file": ("mmproj-BF16.gguf", 972208288,
                      "9a1ef7c40d0d702c7ed8c5f863f60abae64091387ba3fce0ad19ce9beeda3bf9")},
    "1214": {"repo": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", "revision": "d84dcdef7b153330554f89c54070152486b12b8f",
             "file": ("mmproj-BF16.gguf", 972208288,
                      "22fac260c90f56b49f7395c53a039670e18c8add620fbc295419919d8aacf346")}}
# Hy4-flash's image encoder (projector hy_v4_flash, strata-vision with tools/vision/hy4v_patch.py): AngelSlim's BF16
# mmproj, pinned (2026-12-19; the same tower as peasantsmith's Maya mmproj files, at full precision).  Checked against
# the float64 reference (tools/vision/hy4v_ref.py: row cosine >= 0.998, mean 0.99997) and through the server on
# peasantsmith's Maya-S (the same engine path as the 32G96G file)
HY4_MMPROJ = {"repo": "AngelSlim/Hy4-flash-GGUF", "revision": "c50d4dd30be42f2b91138e5731de0e2f32ad56b2",
              "file": ("mmproj-Hy4-flash-bf16.gguf", 1044397440,
                       "8c33a48ef57480abf4854126964058a2015b5da3b773b14c847c995cf8899bda")}
# Hy4.1-flash's (2026-12-25): the same tower and file layout with retrained weights (up to 5% off Hy4's in the projector),
# so Hy4's file is not used for it - Xylolabs' BF16 at the commit the model is pinned to
HY41_MMPROJ = {"repo": "Xylolabs/Hy4.1-flash-GGUF", "revision": "0cfc17175cba0420b0ac29a4e621f0ec1ad2fb29",
               "file": ("mmproj-Hy4.1-flash-BF16.gguf", 1044397760,
                        "58d69c5afe5d3afd571483213e80f41670f60d17865025b71e2d3c44de11122d")}
# Gemma 4 26B-A4B's MTP drafter (GGUF arch gemma4-assistant, 4 layers, Q8_0), at the commit the GGUFs are pinned to
GEMMA4_MTP = {"repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "rev": "c099eb48e663fd284577b04978a94ffccb261841",
              "file": ("mtp-gemma-4-26B-A4B-it.gguf", 461766816,
                       "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")}
# Hy4.1-flash's DFly2.1 drafter (GGUF arch hy_v4_next_dfly, 5 layers, Q8_0; up to 7 tokens a step), at the commit
# MODELS["hy41-gsq"] pins; Xylolabs' Hy4.1 uses it too (the same model)
HY41_DFLY = {"repo": "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF", "rev": "3391f58804da748d8eb037a9c9be68d99726088e",
             "file": ("dfly-Hy4.1-flash-Q8_0.gguf", 910535456,
                      "fc0a3f8a28edb5e52aee5bcb2f678ab033017c125cd5432222e6e6f3baaa210d")}
# Gemma 4 26B-A4B's image encoder (projector gemma4v, upstream in the pinned llama.cpp; strata-vision with
# tools/vision/gemma4v_patch.py: the preprocessing and the activation as llama.cpp later set them): unsloth's BF16
# mmproj at the commit the GGUFs are pinned to (2026-12-19).  Checked against a current llama.cpp's mtmd on the same
# file (pictures decoded the same way: whole-output cosine 0.9984-0.99998) and, with the engine's image rows, against
# llama-server on the UD-Q4_K_XL (the greedy answers' top-20 log-probs: KL 0.000006-0.0045).  A picture is 70-280
# rows by default (the HF processor's max_soft_tokens; "max_tokens" in the config's "vision" raises it, up to 1,120)
GEMMA4_MMPROJ = {"repo": "unsloth/gemma-4-26B-A4B-it-GGUF", "revision": "c099eb48e663fd284577b04978a94ffccb261841",
                 "file": ("mmproj-BF16.gguf", 1194828256,
                          "41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d")}
# NemoChonk-Nano's image encoder (projector pixtral - a 30-block ViT of width 2,048 with 2-D rotary positions, a 2x2
# patch merger, a two-layer projection and the [IMG_BREAK] rows - upstream in the pinned llama.cpp; strata-vision with
# tools/vision/nemochonkv_patch.py: the model's preprocessing as llama.cpp later wrote it): unsloth's BF16 mmproj at
# the commit its GGUFs are pinned to (2026-12-19; 3.4 GB).  The rows go in as [IMG] tokens' embeddings, causally, at the
# text's own positions, then [IMG_END].  A picture is up to 2,116 image tokens by default (46 x 46, llama.cpp's
# default cap; "max_tokens" in the config's "vision" raises it, up to the model's own 3,025), plus a row a grid row.
# Every NemoChonk-Nano key takes it (NEMOCHONK_VISION_KEYS): the tower is the base model's and the text quantizers do
# not touch it, so AtomicChat's, ggml-org's and lmstudio-community's files read unsloth's rows too (checked through
# the server on each file; ggml-org's and lmstudio-community's repos carry mmproj files of their own, not used)
NEMOCHONK_MMPROJ = {"repo": "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
                    "revision": "25d0e9572ce7fec24a70273d1b1e745f5f052290",
                    "file": ("mmproj-BF16.gguf", 3375479264,
                             "6bbdcc3e5c69bc909d19fbd9f7eaaf35096018354398ec723198d932b0b1087b")}
NEMOCHONK_VISION_KEYS = NEMOCHONK_KEYS
# NemoChonk-Flash's own tower and projector (into 5,632): ggml-org's Q8_0 mmproj at the commit of 2026-12-19 (1.9 GB)
NEMOCHONK_FLASH_MMPROJ = {"repo": "ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF",
                          "revision": "0ae3ff0111b4c61970dbc979d863cb626a465179",
                          "file": ("mmproj-NemoChonk-Flash-422B-A24B-Preview-Q8_0.gguf", 1856446432,
                                   "69a40f5f796cc887cc50f19219398a8c3da85df95c0ba2a4fa501af3512e3b4b")}
NEMOCHONK_IMAGE_TOKENS = 2116
# Muse-Glimmer-1.5-30B's image encoder (projector "muse-glimmer-1.5": a 50-block ViT of width 1536 with 2-D RoPE and
# window attention, a 2x2 pixel shuffle, a three-layer adapter into the model's 6,656): unsloth's BF16 mmproj at the
# commit the GGUFs are pinned to (2026-12-19), 3.85 GB.  strata-vision reads it with tools/vision/musev_patch.py (the
# pinned llama.cpp's "muse-glimmer" graph: the name, the two patch kernels, the position grid, 1,024 rows a picture by
# default - "max_tokens" in the config's "vision" raises it, up to 4,096).  The model is dense - no expert cache to
# lend the encoder - so the encoder stays resident on a GPU that holds the file, the encoder (MUSE_VISION_GB: 4.6 GB
# resident at 1,024 rows on an RTX 5090) and MUSE_VISION_ROOM_GB (the 64K context, the prompt path's work, the
# activations: the engine holds 19.9 GB with the 15.7 GB file); else it runs on the CPU (4-17 s a new picture, the
# text as fast as without images).  Measured: a 24 GB card with the encoder resident would keep 2.1 GB of the FFN in
# RAM (61 tok/s against 95), Q8_0 on a 32 GB card 2.8 GB (41 against 53) - there the CPU is the better place
MUSE_MMPROJ = {"repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF", "revision": "29b3d2c34632b7d5f2df1a915c00cba1657d00b2",
               "file": ("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", 3852786720,
                        "96ae317bb6741636efe642451abe709c223b6d435977b0ba3134e0483ad2f057")}
MUSE_VISION_GB, MUSE_VISION_ROOM_GB = 4.7, 4.5
# Muse-Glimmer-1.5-30B's DFlash-2 drafter (the repo's dflash/ folder, Q8_0), at the commit the GGUFs are pinned to:
# (name, bytes, SHA-256) from Hugging Face's file tree.  Opt-in (--dflash; STRATA_MUSE_DFLASH): up to 7 tokens a step,
# the verify window keeps the output the model's own.  MUSE_DFLASH_GB: its VRAM (the weights, the context ring, the
# draft's buffers and the window's packed activations - measured beside UD-Q4_K_XL on an RTX 5090)
MUSE_DFLASH = {"repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF", "rev": "29b3d2c34632b7d5f2df1a915c00cba1657d00b2",
               "folder": "dflash",
               "file": ("dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf", 2959526912,
                        "39f9f578c3a57b6280387c65c9f7092ec25d9c72239a3656506bd666c2d2e164")}
MUSE_DFLASH_GB = 3.1
# Meta's own files for its INT4 GGUF ("muse-glimmer-meta"), at the commit that entry is pinned to: the image encoder
# (the same 810 tensors and projector name as unsloth's: 200 matrices Q4_1, 100 Q8_0, 3 BF16 - 1.66 GB; strata-vision
# reads it as it reads the BF16 file) and the DFlash-2 drafter trained beside the INT4 weights (Q4_K; the conv
# projections and the selector's three matrices BF16, which the engine rounds to Q8_0 rows at load - 1.88 GB), both at
# the repo's top level
MUSE_META_MMPROJ = {"repo": "meta-models/Muse-Glimmer-1.5-30B-GGUF", "revision": "916bf4e6737f6e99751310a7d4c569f21da516aa",
                    "file": ("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 1664293760,
                             "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827")}
MUSE_META_DFLASH = {"repo": "meta-models/Muse-Glimmer-1.5-30B-GGUF", "rev": "916bf4e6737f6e99751310a7d4c569f21da516aa",
                    "folder": "",
                    "file": ("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 1883980192,
                             "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2")}
# the Muse-Glimmer entries (one engine path), each one's image encoder, and the drafter --dflash sets up: unsloth's
# Q8_0 for unsloth's files, Meta's INT4 one for Meta's file and for those with refusals edited out - measured on
# each of them (2026-12-20, RTX 5090, 256 greedy tokens after a code / an explanation / a Japanese prompt, tok/s with
# the n-gram drafts -> unsloth's drafter / Meta's; the same tokens every time):
#   muse-glimmer-meta   91 / 92 / 86 -> 195 / 153 / 134 and 200 / 164 / 139
#   muse-glimmer-unc    82 / 84 / 85 -> 156 / 149 / 147 and 151 / 153 / 150 (Q4_K_M)
#   muse-glimmer-chips  87 / 90 / 87 -> 170 / 165 / 108 and 173 / 173 / 107
#   muse-glimmer-abl    76 / 79 / 74 -> 133 / 130 / 104 and 134 / 140 / 109 (Mix-18G); Mix-12G 97 / 100 / 94 ->
#                       152 / 142 / 132 and 160 / 163 / 129 (2026-12-21)
#   muse-glimmer-gsq    103 / 106 / 100 -> 149 / 131 / 103 and 144 / 132 / 106 (IQ3_XXS, 2026-12-22)
#   muse-glimmer-ora    103 / 104 / 98 -> 158 / 134 / 95 and 153 / 134 / 95 (3.1bpw, 2026-12-23)
#   muse-glimmer-huihui 91 / 92 / 94 -> 183 / 153 / 123 and 196 / 160 / 136 (UD-Q4_K_XL, 2026-12-25)
#   on another PC (Ryzen 9 9950X, the same GPU), Meta's drafter only, 2026-12-27:
#   muse-glimmer-heretic 88 / 90 / 92 -> 165 / 162 / 160 (Q4_K_M); 95 / 99 / 92 -> 179 / 174 / 140 (IQ4_XS)
#   muse-glimmer-lucid  96 / 98 / 92 -> 220 / 203 / 140 (INT4-Q4_K); 87 / 90 / 85 -> 170 / 156 / 131 (Q4_K_M)
# so the edited weights keep most of the drafts, and Meta's drafter is as fast or faster and 1.1 GB smaller
# orcarouter's own image encoder for "muse-glimmer-abl", at the commit that entry is pinned to: unsloth's 810 tensors
# and projector name, the 303 matrices Q8_0 (2.06 GB; 2.9 GiB resident instead of BF16's 4.6, the same answers on the
# picture checks).  The repo's BF16 file is unsloth's tensors byte for byte (checked 2026-12-21)
MUSE_ABL_MMPROJ = {"repo": "orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF",
                   "revision": "0b338279be2651a266a42f470bd71a278ab0371c",
                   "file": ("mmproj-Muse-Glimmer-1.5-30B-abliterated-Q8_0.gguf", 2055298080,
                            "ee80aa388049941cda3c4a062614874c40b65ef6fd14c22ed0607ba7506fbcd0")}
MUSE_KEYS = ("muse-glimmer", *MUSE_VARIANT_FILES)
MUSE_MMPROJ_BY_KEY = {k: MUSE_META_MMPROJ if k in ("muse-glimmer-meta", "muse-glimmer-lucid") else MUSE_ABL_MMPROJ if k == "muse-glimmer-abl"
                      else MUSE_MMPROJ for k in MUSE_KEYS}
MUSE_DFLASH_BY_KEY = {k: MUSE_DFLASH if k == "muse-glimmer" else MUSE_META_DFLASH for k in MUSE_KEYS}
# what step 2 says about each (2026-12-20, RTX 5090, all in VRAM; decode after a short chat prompt without drafts and a
# 2K prompt, llama.cpp's llama-bench on the same file beside them; KL against llama.cpp on the same file, 4,599
# positions, the token path / the prompt path.  AtomicChat's two files have one position of the 4,599 where the
# model's own output flips - llama.cpp against itself at another batch size moves there by a KL of 11-12 too; the
# means leave that position out (with it: 0.0030 on the path it falls on))
MUSE_VARIANT_NOTE = {
    "muse-glimmer-meta": "RTX 5090, all in VRAM: decode ~87 tok/s (llama.cpp 87; 139-200 with --dflash), a 2K prompt "
                         "~4,490 tok/s (llama.cpp 4,220); KL against llama.cpp 0.00037",
    "muse-glimmer-unc": "Refusals edited out by its maker.  RTX 5090, all in VRAM: Q4_K_M decodes ~79 tok/s (llama.cpp "
                        "82; 150-153 with --dflash), a 2K prompt ~4,250 tok/s (llama.cpp 4,000); IQ4_XS ~88 (91) and "
                        "~4,400 (4,510); KL against llama.cpp 0.0005",
    "muse-glimmer-chips": "Refusals reduced by its maker.  RTX 5090, all in VRAM: decode ~87 tok/s (llama.cpp 87; "
                          "107-173 with --dflash), a 2K prompt ~4,460 tok/s (llama.cpp 4,210); KL against llama.cpp "
                          "0.00042",
    "muse-glimmer-abl": "Refusals removed by its maker.  RTX 5090, all in VRAM: Mix-18G decodes ~74 tok/s (llama.cpp "
                        "78; 109-140 with --dflash), a 2K prompt ~3,910 tok/s (llama.cpp 3,930); Mix-12G ~94 (98; "
                        "129-163) and ~4,130 (4,000); KL against llama.cpp 0.00049 / 0.00056",
    "muse-glimmer-gsq": "RTX 5090, all in VRAM: IQ3_XXS decodes ~102 tok/s (llama.cpp 107; 106-144 with --dflash), a "
                        "2K prompt ~3,030 tok/s (llama.cpp 3,710); IQ2_XS ~114 (119), IQ2_S ~108 (113), IQ3_S ~96 "
                        "(102); KL against llama.cpp 0.0004 on each",
    "muse-glimmer-ora": "RTX 5090, all in VRAM: 3.1bpw decodes ~100 tok/s (llama.cpp 102; 95-158 with --dflash), a 2K "
                        "prompt ~3,750 tok/s (llama.cpp 3,860); 2.5bpw ~114 (115) and ~4,000 (3,890); KL against "
                        "llama.cpp 0.0005 / 0.0006",
    "muse-glimmer-huihui": "Refusals removed by its maker.  RTX 5090, all in VRAM: UD-Q4_K_XL decodes ~87 tok/s "
                           "(llama.cpp 87; 136-196 with --dflash), a 2K prompt ~4,460 tok/s (llama.cpp 4,190); Q8_0 "
                           "~53 (53) and ~4,230 (4,120); KL against llama.cpp 0.0004 on each",
    "muse-glimmer-heretic": "Refusals removed by its maker.  RTX 5090, all in VRAM: Q4_K_M decodes ~84 tok/s (llama.cpp 87; "
                            "160-165 with --dflash), a 2K prompt ~5,050 tok/s (llama.cpp 4,810); IQ4_XS ~92 (96; "
                            "140-179) and ~5,280 (5,470); KL against llama.cpp 0.0006",
    "muse-glimmer-lucid": "Refusals removed by its maker.  RTX 5090, all in VRAM: INT4-Q4_K decodes ~92 tok/s (llama.cpp "
                          "93; 140-220 with --dflash), a 2K prompt ~5,280 tok/s (llama.cpp 4,990); Q4_K_M ~84 (87; "
                          "131-170) and ~5,010 (4,760); KL against llama.cpp 0.0005 / 0.0008",
}
MUSE_META_LICENSE = ("License: Apache-2.0; Meta's repo also carries a use policy (USAGE_POLICY.md in the repo) - read "
                     "it before you use the model")
MUSE_ABL_LICENSE = ("License: Apache-2.0; the repo also carries Meta's use policy (USAGE_POLICY.md, the same as Meta's "
                    "repo's) - read it before you use the model.  The repo is gated: accept its terms on Hugging Face "
                    "with the account of your token first")
# (huihui-ai's patch goes over v41-1214-gsq's own files)
MODELS["v41-1214-gsq-hh"]["files_by_quant"] = {"IQ1_M": MODELS["v41-1214-gsq"]["files_by_quant"]["IQ1_M"]}

# a repo whose files setup takes at a fixed commit (a model entry's "revision"; its "files" pin the sizes and SHA-256)
REVISIONS = {m["repo"]: m["revision"] for m in MODELS.values() if m.get("revision")}
# (a quant from another repo - "quant_repo": Inkling 2 Mini's IQ4_NL from ggml-org - at its own pinned commit)
REVISIONS.update({r["repo"]: r["revision"] for m in MODELS.values() for r in (m.get("quant_repo") or {}).values()
                  if r.get("revision")})
REVISIONS.update({v["repo"]: v["revision"] for m in MODELS.values() for v in (m.get("variants") or {}).values()
                  if v.get("revision")})


# files kept at an earlier commit than the rest of their repo.  unsloth's Dynamic v3.5 UD-IQ2_XXS (2026-12-28, 12.4 GB) is
# further from Q8_0 than the 11.9 GB file it replaced: KL 0.204 against 0.171 (English, Japanese, code, Markdown; worse in each)
FILE_REVISIONS = {("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"):
                  "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"}


def hf_file(repo: str, path: str) -> str:
    """the download URL of a repo's file: at the commit FILE_REVISIONS or REVISIONS pins, else main"""
    rev = FILE_REVISIONS.get((repo, path)) or REVISIONS.get(repo, "main")
    return HF_FILE.replace("/main/", "/" + rev + "/").format(repo=repo, path=path)


def live_url(url: str, sha: str) -> str:
    """The URL to download a pinned file from.  A maker can squash a repo's history (Xylolabs' Hy4.1-flash, 2026-12-24:
    the old commit left the list but still answered) and the Hub may drop the old commit later (404): then the repo's
    current file, if it is still the one with the pinned SHA-256 - a replaced file stops the setup."""
    m = re.fullmatch(r"https://huggingface\.co/([^/]+/[^/]+)/resolve/([0-9a-f]{40})/(.+)", url)
    if not m or not sha:
        return url
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=S.hf_headers(url)), timeout=60).close()
        return url
    except OSError as e:
        if getattr(e, "code", None) != 404:
            return url   # (S.download tries again and says what is wrong)
    repo, rev, path = m.groups()
    tree = HF_TREE.format(repo=repo, folder=path.rpartition("/")[0])
    try:
        with urllib.request.urlopen(urllib.request.Request(tree, headers=S.hf_headers(tree)), timeout=60) as f:
            now = {i["path"]: (i.get("lfs") or {}).get("oid") for i in json.load(f)}
    except (OSError, ValueError):
        now = {}
    if now.get(path) == sha:
        S.say(f"  {repo}: the pinned commit {rev[:8]} is gone, the same file is on main")
        return HF_FILE.format(repo=repo, path=path)
    S.fail(f"{repo} no longer has the {path} this version of Abyss was tested with (commit {rev[:8]} is gone and the file "
           "on main is another one, or there is none)", "update Abyss (a newer version may pin the new file), or report it: "
           "https://github.com/zephel01/Abyss/issues")
# the quant this setup was tested with; its files are known even without the Hugging Face API
KNOWN = {
    "UD-Q2_K_XL": [
        ("UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf", 5257664,
         "de65c5bb660817b95cc281bf54935f9d1bcc3b22535f2eae63b35a14c7c5724b"),
        ("UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00002-of-00003.gguf", 49437013568,
         "c8728a298862cd8736782e2e4056e5e3e03c415ba552a38173264494e41ef327"),
        ("UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00003-of-00003.gguf", 47390237120,
         "a4bae0788c025c1b2388754592c98fefa1372981748ac9875039bf6a30e6eeb4"),
    ],
}
# DeepSeek's DSpark block drafter for V4-Flash-0731 (v1.3.43): bleysg's GGUF of the official drafter (3 layers over the
# target's layers 40-42, Q2_K experts, the Markov head in Q8_0; MIT), pinned to the commit it was measured with.  The
# engine loads it from the config's STRATA_DS4_DSPARK (src/core/dspark.cu) and takes ~6.5 GB of VRAM for it
DSPARK_REPO = "bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF"
DSPARK_REV = "57fae967d0c5dac1f32a444ea8884ec46459247b"
DSPARK_FILE = ("DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf", 6940214304,
               "d2025be3a4351f20d9f3d4c58eda9d8577cfda878bee7377bbb71af2087d9181")
DSPARK_URL = "https://huggingface.co/{repo}/resolve/{rev}/{file}"
# DeepSeek V4.1 Flash 1214's DSpark drafter (BETA): Lucebox's deepseek41-dflash-draft GGUF for the 1214 checkpoint
# (the layout src/core/dspark.cu reads for V4.1; the dflash GGUFs of unsloth / AtomicChat / ggml-org are llama.cpp's
# and are not read), with the chain threshold of the 1017 drafter's measurements
DSPARK_1214 = {"repo": "Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF", "rev": "8b218357ba980f6f20a235683ab4084b402a58a3",
               "file": ("DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf", 4923041440,
                        "8c7f297ec5675c5c722c898ee9ce8370922012cc3c12aef7f829914a16ed034c"),
               "env": {"STRATA_DS4_DSPARK_CHAIN": "0.6"}}
# Qwen3.8-Flash-Next's DFlash 2 block drafter (v1.3.125, opt-in): nazeshinjite's Q8_0 GGUF of incoai's drafter (5 dense
# layers over the target's layers 6/16/26/36/46; Apache-2.0), pinned to the commit it was measured with.  The engine
# loads it from the config's STRATA_Q4X_DFLASH (src/core/dflash2.cu, ~0.76 GB of VRAM) in place of the MTP layer
DFLASH_REPO = "nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF"
DFLASH_REV = "cbe1b23f1466458b9d839f6cbaef7d3b52d8cc9b"
DFLASH_FILE = ("Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf", 652101056,
               "5e7163abcbee4f348adced14c0f545fa4f2c5a1fdfd4d0a914b176e1c866ac9e")
# Agnes-3.1-Pro's DFlash 2 drafter: Flash-Next's (incoai's) tuned on Agnes-3.1-Pro by Dyluhn (Apache-2.0), on by default on one
# NVIDIA GPU: the BF16 checkpoint downloaded and converted to a Q8_0 GGUF (tools/agnes_dflash2_convert.py, 0.64 GB; ~1 GB of VRAM)
DFLASH_PRO_REPO = "Dyluhn/Agnes-3.1-Pro-DFlash2"
DFLASH_PRO_REV = "192efa07c2bf435f97929196131a57e446f7c0c6"
DFLASH_PRO_FILES = (("model.safetensors", 1206140008, "498cb60b03ea25aa7a89d9c7dd819e44a13ee4acd661585983fe94995bbae246"),
                    ("config.json", 1257, "5f538d666157c3b4eb7b1771fd9116626e43f236290924734215b1c17c77552d"))
DFLASH_PRO_GGUF = "Agnes-3.1-Pro-DFlash2-Q8_0.gguf"
DFLASH_PRO_NOTE_HIP = ("67G on a Radeon AI PRO R9700: code 46 -> 79-92 tok/s, JSON 50-52 -> 78-88, chat 47 -> 62-65, "
                       "Japanese 48-49 -> 56-61")
DFLASH_PRO_NOTE = ("RTX 5090, up to 512 greedy tokens: 67G code 111 -> 183 tok/s, chat 112 -> 144, Japanese 114-119 -> 127-131; "
                   "rewriting a file 167 -> 155")
# Qwen3.8-27B's DFlash 2 block drafter (v1.3.171, on by default where it fits): z-lab's Q4_K_M GGUF (5 layers over the
# target's layers 6/20/34/48/62; Apache-2.0), pinned to the commit it was measured with.  The engine loads it from the
# config's STRATA_Q35_DFLASH (src/core/dflash2.cu, ~1.4 GB of VRAM) beside the NextN block and drops it when the FFN
# would not all fit in VRAM beside it
DFLASH27_REPO = "z-lab/Qwen3.8-27B-DFlash2-GGUF"
DFLASH27_REV = "2d9571f8ce46e151f61c6499c99dee6079e1d610"
DFLASH27_FILE = ("Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 1143006816,
                 "1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd")
DFLASH27_GB = 1.4   # (its VRAM: weights, context ring, the draft's buffers - 1.33 GB + the pending rows, measured)
# Qwen4-35B-A3B's DFlash 2 block drafter (RadixArk's BF16 checkpoint for SGLang, 5 causal layers over the target's
# layers 19-35; its repo names no license), pinned to the commit measured.  Setup downloads its model.safetensors and
# config.json and converts them to a Q8_0 GGUF (tools/q4_dflash2_convert.py, ~0.42 GB); the engine loads it from the
# config's STRATA_Q4X_DFLASH (src/core/dflash2.cu, ~0.5 GB of VRAM) where the whole model fits in VRAM beside it
DFLASH_Q4_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
DFLASH_Q4_REV = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
DFLASH_Q4_FILES = (("model.safetensors", 790326352, "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
                   ("config.json", 2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"))
DFLASH_Q4_GGUF = "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"
DFLASH_Q4_NOTE = ("RTX 5090, 512 greedy tokens: code 232.7 -> 374.1 tok/s (UD-Q4_K_XL), 250.5 -> 311.4 (UD-IQ2_XXS); "
                  "a 4K English prompt +7-20%; Japanese about even (-1 to -3%)")
DFLASH_Q4_NOTE_HIP = ("Radeon AI PRO R9700, UD-Q4_K_XL, 512 greedy tokens, v1.3.255: code 99.8 -> 118.7 tok/s, Japanese "
                      "99.5 -> 100.9")
QWEN4_KEYS = ("qwen4-35b", "qwen4-35b-ggml", "dark-frost-35b", "langcohesive-35b", "qwen4-35b-gsq", "qwen4-35b-ja",
              "qwen4-35b-unc", "agnes31-flash", "agnes31-flash-abl")   # the qwen4exp models
# the files with an MTP block of their own (--mtp); Dark-Frost-35B's is Qwen's 12-07 one and its default drafter
QWEN4_MTP_IN_FILE = ("qwen4-35b", "dark-frost-35b", "langcohesive-35b", "qwen4-35b-gsq", "qwen4-35b-ja", "qwen4-35b-unc",
                     "agnes31-flash", "agnes31-flash-abl")
AGNES31_FLASH_KEYS = ("agnes31-flash", "agnes31-flash-abl")
MTP_Q4_DEFAULT = ("UD-IQ2_XXS",)   # the quants whose setup picks the MTP block over DFlash 2 (measured, RTX 5090)
MTP_Q4_NOTE = ("RTX 5090, 512 greedy tokens, n-gram / DFlash 2 / MTP: UD-Q4_K_XL Japanese 217 / 226 / 254 tok/s, a 4K "
               "prompt 205 / 225 / 239, code 223 / 359 / 306; UD-IQ2_XXS 236 / 247 / 265, 237 / 260 / 282, 238 / 290 / 293")
AGNES31_MTP_NOTE = ("RTX 5090, Q4_K_M, up to 512 greedy tokens, n-gram / MTP: Japanese 237 / 277 tok/s, chat 236 / 366, "
                    "code 265 / 451, JSON 305 / 507, rewriting a file 693 / 667")
DFLASH_Q4_GB = 0.6   # (its VRAM: 0.50 GB loaded, measured, + the verify windows' 8 columns)
# the VRAM each Qwen4-35B-A3B file takes all in VRAM (measured, RTX 5090, 32K context); others: not on by default
QWEN4_VRAM_GB = {"UD-Q4_K_XL": 25.0, "UD-IQ2_XXS": 12.0, "Q4_K_M": 23.0, "UD-IQ4_XS": 24.0, "Q4_K_M-Pro": 26.0, "IQ3_XXS": 19.0, "IQ2_S": 17.0, "IQ3_S": 20.0,
                 "AD-IQ4_XS": 26.0, "AD-IQ3_S": 23.0, "AD-IQ2_XXS": 16.0, "AD-Q4_K_M": 28.0}
# files a repo replaced in place (same name, new bytes): the current SHA-256 -> the earlier ones, which setup
# keeps with a note instead of failing (they still run).  unsloth's Qwen4-35B-A3B shard 1: 2026-12-07 Qwen's new MTP
# block (blk.40, "Update MTP weights (1207)"), 2026-12-28 Dynamic v3.5 (new values and sizes: the head and token_embd
# became Q8_0 in UD-Q4_K_XL)
SUPERSEDED_SHA = {
    "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce":                                    # UD-Q4_K_XL
        ("df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
         "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8"),
    "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b":
        ("514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295",),   # UD-IQ2_XXS
}
SUPERSEDED_NOTE = {
    "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce":
        "before Unsloth Dynamic v3.5 of 2026-12-28; the new file is closer to the unquantized model",
    "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b":
        "Qwen's MTP block before its 2026-12-07 update; the new one drafts faster, the answers are the same"}
TOOL_TEMPLATES = ROOT / "ops" / "abyss-tools"
MANAGED = ("abyss.sh", "common.sh")        # replaced when the template changes (the old one kept as .bak)
ONCE = ("README.md", "README.ja.md")       # written only when missing: the user's own notes go there


def quant_files(quant: str, repo: str = REPO, folder: str | None = None, prefix: str = "") -> list[tuple[str, int, str]]:
    """(path in the repo, size, sha256) of a quant's GGUF files, from Hugging Face's file list (the quant's folder, or
    `folder` with the files whose names start with `prefix`)."""
    try:
        url = HF_TREE.format(repo=repo, folder=quant if folder is None else folder)
        req = urllib.request.Request(url, headers=S.hf_headers(url))
        items = json.load(urllib.request.urlopen(req, timeout=60))
        files = sorted((i["path"], int(i["size"]), (i.get("lfs") or {}).get("oid", ""))
                       for i in items if i.get("type") == "file" and i["path"].endswith(".gguf")
                       and i["path"].rsplit("/", 1)[-1].startswith(prefix) and "imatrix" not in i["path"])
        if files:
            return files
    except OSError as e:
        if repo != REPO or quant not in KNOWN:
            S.fail(f"cannot read the file list of {repo}/{quant} ({e})", "check the internet connection, or the quant's name")
    if repo == REPO and quant in KNOWN:
        return KNOWN[quant]
    S.fail(f"{repo} has no quant {quant!r}", "names are the folders on https://huggingface.co/" + repo)


ISSUES = "https://github.com/zephel01/Abyss/issues"


def quant_list(key: str) -> int:
    """--quant list: the quants --model takes.  An "any_quant" entry: every GGUF set of its repo at the pinned commit
    (Hugging Face's public file list, no token sent), the ones this setup was tested with marked verified."""
    model = MODELS[key]
    if not model.get("any_quant"):
        S.say(f"--model {key}: --quant {', '.join(model['quants'] or (model['quant'],))} (default {model['quant']})")
        return 0
    try:
        sets = H.entry_quants(model)
    except (OSError, ValueError) as e:
        S.fail(f"cannot read the file list of {model['repo']} ({e})", "check the internet connection; the verified "
               "quants need no list: --quant " + " / ".join(model["quants"]))
    S.say(f"{model['title']}: {model['repo']} at commit {model['revision'][:12]}")
    for line in H.list_lines(model, sets):
        S.say("  " + line)
    S.say("  verified: set up and measured with this version.  unverified (beta): --quant <name> checks the set's tensor")
    S.say("  types from its headers (a few MB) before the download and refuses a set the engine cannot run; its quality")
    S.say(f"  and speed are not measured - please report how it runs: {ISSUES}")
    return 0


def any_quant_files(key: str, quant: str, data: Path) -> dict | None:
    """An "any_quant" entry's quant outside its tested ones: {"files": [(path, size, sha256)], "cached": the list a
    setup run before checked, when it is there} from the repo's file list at the pinned commit - None when the repo
    has no such set.  Without the network the checked list beside the files is taken."""
    model = MODELS[key]
    cached = H.load_cache(data / "models" / model["repo"] / quant, model["revision"], quant)
    try:
        sets = H.entry_quants(model)
    except (OSError, ValueError) as e:
        if cached:
            return {"files": cached["files"], "cached": cached, "names": []}
        S.fail(f"cannot read the file list of {model['repo']} ({e})", "check the internet connection; the verified "
               "quants need no list: --quant " + " / ".join(model["quants"]))
    if quant not in sets:
        return {"files": None, "names": list(sets)}
    if cached and cached["files"] != sets[quant]:
        cached = None
    return {"files": sets[quant], "cached": cached, "names": list(sets)}


def any_quant_step(a, model: dict, quant: str, found: dict, gpus, mdir: Path) -> None:
    """Step 1 for a quant this setup was not tested with: the warning, the set's tensor types from its headers (range
    requests, nothing downloaded) against the engine's lists - a set outside them stops here - and what this PC holds
    of it."""
    files = found["files"]
    total = sum(f[1] for f in files)
    S.warn(f"--quant {quant} is unverified (beta): {model['repo']} has it, this setup was not tested with it - its "
           f"quality and speed are unknown.  Please report how it runs: {ISSUES}")
    cached = found.get("cached")
    if cached and all((mdir / Path(f[0]).name).exists() for f in files):
        weights = cached["weights"]
        S.ok(f"{quant}: {len(files)} file{'s' if len(files) != 1 else ''}, {total / 1e9:.1f} GB (its tensor types were "
             "checked when it was set up)")
    else:
        try:
            rep = H.check_set(model["any_quant"], len(files), H.set_headers(model["repo"], model["revision"], files))
        except (OSError, ValueError) as e:
            S.fail(f"cannot read the headers of {model['repo']} {quant} ({e})",
                   "check the internet connection and run again: an unverified quant is not downloaded unchecked")
        if rep["problems"]:
            S.fail(f"{model['repo']} {quant} has tensors this version of Abyss cannot run ({len(rep['problems'])}; "
                   "nothing was downloaded):\n" + "\n".join("         " + x for x in H.problem_lines(rep["problems"])),
                   f"another quant: --quant list names them; or report it: {ISSUES}")
        weights = rep["weights"]
        S.ok(f"{quant}: {len(files)} file{'s' if len(files) != 1 else ''}, {total / 1e9:.1f} GB; the engine has kernels "
             f"for every tensor type ({H.types_line(rep['types'])}; {rep['bytes'] / 1e6:.1f} MB of headers read)")
        for note in rep["notes"]:
            S.say("  (" + note + ")")
        H.save_cache(mdir, model["revision"], quant, files, weights)
    # what VRAM + RAM hold of it (the Engram table's shard is read from the SSD row by row and is not counted): the
    # rule of the PC-size files - under 80% of the weights, a smaller file suits the PC better
    wgb = sum(files[i][1] for i in weights) / 1e9
    vram = sum((g.get("vram_gb") or 0) for g in gpus or [])
    have = S.ram_gb() + vram
    if wgb < total / 1e9:
        S.say(f"  ({wgb:.0f} GB of weights + a {total / 1e9 - wgb:.0f} GB table read from the SSD - keep it on a fast NVMe)")
    if have < wgb * 0.8:
        S.warn(f"this PC's VRAM + RAM ({have:.0f} GB) hold {100 * have / wgb:.0f}% of the {wgb:.0f} GB of weights: the "
               "experts that do not fit are read from the SSD at every token (slow); a smaller quant suits it better "
               "(--quant list)")
    missing = sum(f[1] for f in files if not (mdir / Path(f[0]).name).exists())
    where = mdir if mdir.exists() else next(p for p in mdir.parents if p.exists())
    free = shutil.disk_usage(where).free
    if missing > free:
        S.fail(f"{quant} needs {missing / 1e9:.0f} GB on {where}'s disk, {free / 1e9:.0f} GB is free",
               "free the space, or --data-dir on a larger disk; or a smaller quant (--quant list)")


def link_mirror(flat: Path, mdir: Path, paths: list[str]) -> bool:
    """When every file is already in `flat`, a plain mirror of the Hugging Face repo (each at its repo path, e.g. a
    quant's file at the repo's top level), link them into `mdir` - setup's quant folder, where the pack and the config
    go - and say True.  Nothing is moved; with any file missing nothing is linked."""
    if not paths or not all((flat / p).is_file() for p in paths):
        return False
    mdir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        dst = mdir / Path(p).name
        if not dst.exists():
            dst.symlink_to((flat / p).resolve())
    return True


def link_file(src: Path, dst: Path) -> str:
    """dst as another name of src: a symlink, else (Windows without the developer mode's symlinks) a hard link - the
    same disk - else a copy.  An existing dst that is src already (or a whole copy of it) is kept; a stale link is
    replaced.  Says how ("symlink", "hard link", "copy", "kept")."""
    if dst.exists():
        if os.path.samefile(src, dst) or (not dst.is_symlink() and dst.stat().st_size == src.stat().st_size):
            return "kept"
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        dst.symlink_to(src.resolve())
        return "symlink"
    except OSError:
        pass
    try:
        os.link(src.resolve(), dst)
        return "hard link"
    except OSError:
        pass
    S.say(f"  (no symlink or hard link here: copying {src.name}, {src.stat().st_size / 1e9:.1f} GB, to {dst.name})")
    shutil.copyfile(src, dst)
    return "copy"


# Repos whose Engram table is one file the GGUF names as its last shard: hard-linked as <stem>-0000N-of-0000N.gguf
ENGRAM_SHARD6 = {"ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF": "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
                 "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF": "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"}
# Repos whose files are partly another repo's own bytes: a file of the second, set up before and checked against the
# same SHA-256, is hard-linked instead of downloaded (huihui-ai's 1214 abliterated keeps unsloth's shards 4-5)
SAME_BYTES_REPOS = {"ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF": ("ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",),
                    "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF": ("ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF",),
                    "huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF": ("unsloth/DeepSeek-V4.1-Flash-1214-GGUF",),
                    "AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF":
                        ("AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF",)}


def same_file_linked(repo_dir: Path, mdir: Path, f) -> bool:
    """A file another quant folder of the same repo already holds - checked against this SHA-256 before (its .sha256
    mark) - is hard-linked here (with its mark) instead of downloaded again: AtomicChat's V4.1 1214 quants share one
    110.6 GB Engram shard under each quant's own name.  False when there is none (or no hard link on this disk)."""
    path, size, sha = f
    if not sha or not repo_dir.is_dir():
        return False
    for mark in repo_dir.glob("*/*.sha256"):
        src = mark.with_name(mark.name[:-len(".sha256")])
        try:
            if src.parent == mdir or not mark.read_text().startswith(sha + " ") or src.stat().st_size != size \
                    or not marked(src, sha):
                continue
            dst = mdir / Path(path).name
            mdir.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            shutil.copyfile(mark, dst.with_name(dst.name + ".sha256"))
        except OSError:
            continue
        S.ok(f"{dst.name}: the same file as {src.parent.name}/{src.name} (SHA-256), hard-linked - not downloaded again")
        return True
    return False


def fetch_files(a, data: Path, groups) -> None:
    """Step 4's downloads: each (repo, local folder, files from quant_files) - a file already there (or in a plain
    mirror of the repo, link_mirror) is not fetched again, the rest is asked once for all (or --download-model); every
    file is checked against Hugging Face's SHA-256 and as a whole GGUF."""
    todo = []
    for repo, mdir, files in groups:
        total = sum(f[1] for f in files)
        S.say(f"  {repo}: {len(files)} file{'s' if len(files) != 1 else ''}, {total / 1e9:.1f} GB -> {mdir}")
        missing = [f for f in files if not (mdir / Path(f[0]).name).exists()]
        if missing:
            missing = [f for f in missing if not any(same_file_linked(data / "models" / r, mdir, f)
                                                     for r in (repo, *SAME_BYTES_REPOS.get(repo, ())))]
        if missing and link_mirror(data / "models" / repo, mdir, [f[0] for f in missing]):
            S.ok(f"the files are in {data / 'models' / repo} (a mirror of the repo): linked into {mdir}")
            missing = []
        todo += [(mdir, f) for f in missing]
    if todo:
        where = todo[0][0]
        free = shutil.disk_usage(where.parent if where.parent.exists() else data.parent).free
        S.say(f"  files to download: {sum(f[1] for _, f in todo) / 1e9:.1f} GB "
              f"(free on that disk: {free / 1e9:.0f} GB; separate side files are listed individually)")
        if not a.download_model and S.ask("  Download it now?", ["y", "n"], "n", a.yes) != "y":
            S.fail("the model is not downloaded", "run again with --download-model, or put the files into " +
                   " / ".join(str(g[1]) for g in groups))
    for repo, mdir, files in groups:
        for path, size, sha in files:
            dst = mdir / Path(path).name
            if dst.exists() and not S.done(dst) and size and dst.stat().st_size == size:
                S.mark(dst)    # put there by hand (a browser download, a gated repo): the size matches, SHA-256 below
            S.download(hf_file(repo, path) if dst.exists() else live_url(hf_file(repo, path), sha), dst, dst.name)
            if not sha:
                continue
            olds = SUPERSEDED_SHA.get(sha, ())
            got = verified_any(dst, (sha,) + olds) if olds else (sha if verified(dst, sha) else None)
            if got is None:
                S.fail(f"{dst.name} does not match Hugging Face's SHA-256", "delete it and run again")
            if got != sha:
                # an earlier upload of the same file, downloaded before the repo replaced it: it still runs
                S.warn(f"{dst.name} is the earlier upload ({SUPERSEDED_NOTE.get(sha, 'superseded')}); it is kept - "
                       "delete it and run setup again for the current one")
        S.check_shards([mdir / Path(f[0]).name for f in files] + engram_shard_link(repo, mdir, files))
    S.ok("every file checked")


def engram_shard_link(repo: str, mdir: Path, files) -> list[Path]:
    """ISTA-DASLab's V4.1 1017 builds: the Engram file, the GGUF's last shard, hard-linked under that shard's name
    (<stem>-00006-of-00006.gguf beside shard 1) - the name iq_pack.py and the engine open.  [] for other repos."""
    eng = ENGRAM_SHARD6.get(repo)
    if not eng:
        return []
    m = next((m for m in (re.search(r"^(.*)-00001-of-(\d{5})\.gguf$", Path(f[0]).name) for f in files) if m), None)
    if m is None:
        S.fail(f"{repo}: no shard 1 among the files", "run setup again after `git pull`")
    n = int(m.group(2))
    dst, src = mdir / f"{m.group(1)}-{n:05d}-of-{n:05d}.gguf", mdir / eng
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            dst.symlink_to(src.name)
        S.ok(f"{dst.name}: the Engram table ({eng}), linked as shard {n}")
    return [dst]


def overlay_links(mdir: Path, first: str, base_dir: Path, base_files) -> list[Path]:
    """An overlay GGUF's shards 2..N (MemT-1.0-Flash: shard 1 is the repo's one file, 2-4 are L97's three): linked
    beside shard 1 under its name, <stem>-0000k-of-0000N.gguf -> the base's shard k-1, so iq_pack.py and the engine
    find them by that pattern.  Returns every shard, 1 first."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first)
    n = int(m.group(2)) if m else 0
    if not m or int(m.group(1)) != 1 or n != len(base_files) + 1:
        S.fail(f"{first}: not shard 1 of {len(base_files) + 1} (the base has {len(base_files)} shards)",
               "the overlay and its base do not belong together - run setup again after `git pull`")
    stem = first[:m.start()]
    out = [mdir / first]
    how = set()
    for k, (path, _, _) in enumerate(base_files, start=2):
        dst = mdir / f"{stem}-{k:05d}-of-{n:05d}.gguf"
        how.add(link_file(base_dir / Path(path).name, dst))
        out.append(dst)
    S.ok(f"shards 2-{n}: the base's ({', '.join(sorted(how))}) in {mdir}")
    S.check_shards(out)
    return out


def ja_overlay_step(a, data: Path, model: dict, quant: str, mdir: Path) -> list:
    """Qwen4-35B-A3B-ja-clean: the base's files (qwen4-35b at the same quant, in its own folder: a base set up before
    is only checked), the fine-tune's safetensors shards that hold the re-trained tensors (data/models/<repo>, shared
    by the quants), then tools/q4_overlay.py writes them over the base's shard 1 into mdir and links the base's n-gram
    table beside it.  Returns the step's file list, the written shard 1 first (what the pack and images read)."""
    bm = MODELS[model["ja_overlay"]]
    bfiles = list(bm["files_by_quant"][quant])
    bdir = data / "models" / bm["repo"] / quant
    hdir = data / "models" / model["repo"]
    S.say(f"  {model['title']} is {bm['title']} {quant} with 17 tensors re-trained: both are needed")
    fetch_files(a, data, [(bm["repo"], bdir, bfiles)])
    hf = list(model["hf_files"])
    hdir.mkdir(parents=True, exist_ok=True)
    todo = [f for f in hf if not (hdir / f[0]).exists() or not marked(hdir / f[0], f[2])]
    if todo:
        S.say(f"  {model['repo']}: {len(hf)} files, {sum(f[1] for f in hf) / 1e9:.1f} GB -> {hdir}")
        if not a.download_model and S.ask("  Download them now?", ["y", "n"], "n", a.yes) != "y":
            S.fail("the fine-tune's shards are not downloaded", f"run again with --download-model, or put them into {hdir}")
    for path, size, sha in hf:
        dst = hdir / path
        if dst.exists() and not S.done(dst) and dst.stat().st_size == size:
            S.mark(dst)
        S.download(hf_file(model["repo"], path), dst, dst.name)
        if not verified(dst, sha):
            S.fail(f"{dst.name} does not match Hugging Face's SHA-256", "delete it and run again")
    S.ok(f"{model['repo']}: the {len(hf) - 1} shards checked")
    mdir.mkdir(parents=True, exist_ok=True)
    first = model["prefix_tmpl"].format(q=quant) + "00001-of-00002.gguf"
    out = mdir / first
    if not out.exists():
        tmp = out.with_name(out.name + ".part")
        S.run([sys.executable, ROOT / "tools" / "q4_overlay.py", bdir / Path(bfiles[0][0]).name, hdir, tmp,
               f"--name={model['title']} {quant}"], quiet=True)
        tmp.rename(out)
    S.check_shards([out])
    for path, _, _ in bfiles[1:]:   # (unsloth's n-gram table, read from there)
        link_file(bdir / Path(path).name, mdir / Path(path).name)
    S.ok(f"{first}: {bm['title']} {quant} with ja-clean's tensors ({mdir})")
    return [(first, 0, "")] + [(Path(p).name, s, h) for p, s, h in bfiles[1:]]


def repair_step(a, data: Path, model: dict, mdir: Path, files: list) -> tuple[Path, list]:
    """AtomicChat's Qwen4-35B-A3B-Uncensored: its Repair LoRA (rank 8 on output.weight) merged into shard 1 by
    tools/q4_lora_merge.py, into <quant>-repair/ beside the plain files, with shard 2 (the n-gram table) linked there.
    Abyss has no run-time LoRA; the merge is llama.cpp's --lora written once (KL 0.00006 against it, 2026-12-13).
    Returns the folder and the file list the pack and the images read, the merged shard 1 first."""
    path, size, sha = model["repair_lora"]
    lora = mdir / path
    fetch_files(a, data, [(model["repo"], mdir, [(path, size, sha)])])
    rdir = mdir.with_name(mdir.name + "-repair")
    rdir.mkdir(parents=True, exist_ok=True)
    first = Path(files[0][0]).name
    out = rdir / first
    if not out.exists():
        tmp = out.with_name(out.name + ".part")
        S.run([sys.executable, ROOT / "tools" / "q4_lora_merge.py", mdir / first, lora, tmp,
               f"--name={model['title']} {mdir.name} + Repair LoRA"], quiet=True)
        tmp.rename(out)
    S.check_shards([out])
    for p, _, _ in files[1:]:
        link_file(mdir / Path(p).name, rdir / Path(p).name)
    S.ok(f"{first}: the Repair LoRA merged ({rdir}; --no-repair: the file as it is)")
    return rdir, [(first, 0, "")] + [(Path(p).name, s_, h) for p, s_, h in files[1:]]


def tensor_patch_step(a, data: Path, model: dict, mdir: Path, files: list) -> tuple[Path, list]:
    """A maker's patch GGUF (whole tensors) over another maker's set: the shards it changes written into
    <quant><suffix>/ by tools/gguf_tensor_patch.py and checked against the pinned results, the others linked there; the
    base's own folder is not touched.  Returns the folder and the file list the pack reads."""
    tp = model["tensor_patch"]
    pdir = data / "models" / tp["repo"]
    patch, key = (side_file(a, tp["repo"], tp[k][0], pdir, f"{tp['repo']}'s {what}", tp[k], tp["revision"])
                  for k, what in (("file", "patch"), ("key", "patch key")))
    rdir = mdir.with_name(mdir.name + tp["suffix"])
    rdir.mkdir(parents=True, exist_ok=True)
    names = [Path(f[0]).name for f in files]
    todo = [i for i in tp["out"] if not (rdir / names[i - 1]).exists()]
    if todo:
        need, free = sum(files[i - 1][1] for i in todo), shutil.disk_usage(rdir).free
        if free < need * 1.02:
            S.fail(f"the patched shards need {need / 1e9:.0f} GB, {free / 1e9:.0f} GB free in {rdir}", "free some space and run again")
        S.say(f"  writing {len(todo)} patched shards, {need / 1e9:.0f} GB, into {rdir} ...")
        S.run([sys.executable, ROOT / "tools" / "gguf_tensor_patch.py", patch, key, rdir,
               *(mdir / names[i - 1] for i in todo), f"--blocks={tp['blocks']}"], quiet=True)
    for i, n in enumerate(names, 1):
        if i not in tp["out"]:
            link_file(mdir / n, rdir / n)
        elif not verified(rdir / n, tp["out"][i]):
            S.fail(f"{rdir / n} is not the file this patch makes (SHA-256)", "delete it and run again")
    S.check_shards([rdir / n for n in names])
    S.ok(f"{model['title']}: layers {tp['blocks']} patched ({rdir})")
    return rdir, [(names[0], 0, "")] + [(n, f[1], "") for n, f in zip(names[1:], files[1:])]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(16 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def marked(path: Path, sha: str) -> bool:
    """An earlier check found the file matching this SHA-256 and the file has not changed since (no reading)."""
    mark = path.with_name(path.name + ".sha256")
    st = path.stat()
    return mark.exists() and mark.read_text().strip() == f"{sha} {st.st_size} {int(st.st_mtime)}"


def verified(path: Path, sha: str) -> bool:
    """The file matches Hugging Face's SHA-256 (a <name>.sha256 mark keeps the answer while the file is unchanged)."""
    return verified_any(path, (sha,)) == sha


def verified_any(path: Path, shas) -> str | None:
    """Which of these SHA-256s the file matches (the file read once at most; a <name>.sha256 mark keeps the answer
    while the file is unchanged), or None."""
    for sha in shas:
        if marked(path, sha):
            return sha
    st = path.stat()
    S.say(f"  checking {path.name} ({st.st_size / 1e9:.1f} GB) ...")
    got = sha256_of(path)
    if got not in shas:
        return None
    path.with_name(path.name + ".sha256").write_text(f"{got} {st.st_size} {int(st.st_mtime)}")
    return got


def cuda_archs(arch: str | None, gpus) -> str:
    """The CUDA architectures to compile for: --arch, else every chosen GPU's (RTX 50: 120a, DGX Spark's GB10: 121a) -
    "86;120a" for an RTX 3090 beside an RTX 5090."""
    if arch:
        return arch
    out = []
    for g in gpus:
        # RTX 50 (12.0) and GB10 (12.1): the MXFP4 MMQ kernels use Blackwell's FP4 MMA, the arch-specific target's
        cc = {"120": "120a", "121": "121a"}.get(g["arch"], g["arch"])
        if cc not in out:
            out.append(cc)
    return ";".join(sorted(out, key=lambda c: int(c.rstrip("a"))))


def configured_archs() -> str | None:
    cache = ROOT / "build" / "CMakeCache.txt"
    if not cache.exists():
        return None
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith("CMAKE_CUDA_ARCHITECTURES:"):
            return line.split("=", 1)[1].strip()
    return None


def nvcc_major(nvcc: str) -> int:
    """The CUDA toolkit's major version, from `nvcc --version` ("release 12.9, V12.9.86"); 0 when unknown."""
    import re
    import subprocess
    try:
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=60).stdout
    except OSError:
        return 0
    m = re.search(r"release (\d+)\.", out)
    return int(m.group(1)) if m else 0


def venv_bin(name: str, windows: bool | None = None) -> Path:
    """A program in Abyss's .venv: .venv/Scripts/<name>.exe on Windows (setup-deepseek.bat makes it there),
    .venv/bin/<name> elsewhere (issue #39: the Linux layout was hard-wired)."""
    win = WIN if windows is None else windows
    return ROOT / ".venv" / ("Scripts" if win else "bin") / (name + (".exe" if win else ""))


def build_engine(arch: str | None, gpus, nvcc_arg: str | None = None) -> Path:
    exe = S.engine_path(ROOT / "build")
    cmake = venv_bin("cmake")
    ninja = venv_bin("ninja")
    cc = cuda_archs(arch, gpus)
    nvcc = nvcc_arg or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    conf = [cmake, "-S", ROOT, "-B", ROOT / "build", "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}",
            "-DCMAKE_BUILD_TYPE=Release", "-DSTRATA_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cc}",
            "-DSTRATA_NATIVE_EXPERTS=ON", "-DSTRATA_BUILD_TESTS=OFF", f"-DCMAKE_CUDA_COMPILER={nvcc}",
            f"-DSTRATA_GGML_DIR={ROOT / 'third_party' / 'llama.cpp'}"] + S.ggml_libs_flag()
    # (configured again when the GPUs need other architectures - a second card of another generation - or --nvcc names
    # another toolkit than build/ was configured with; then from scratch, S.cmake_fresh)
    if (not (ROOT / "build" / "build.ninja").exists() or configured_archs() not in (None, cc)
            or nvcc_arg and S.cmake_cached(ROOT / "build", "CMAKE_CUDA_COMPILER") not in (None, nvcc_arg)):
        if not Path(nvcc).exists():
            S.fail("nvcc (the CUDA toolkit) was not found", "install the CUDA toolkit (12.8 or newer for RTX 50)")
        # V100 (sm_70): CUDA 13 compiles for Turing (sm_75) and newer only - the V100 needs a CUDA 12 toolkit
        # (12.9 builds sm_70 next to sm_120a, so a V100 beside an RTX 50 builds with it too)
        if any(int(c.rstrip("a")) < 75 for c in cc.split(";")) and nvcc_major(nvcc) >= 13:
            S.fail(f"{nvcc} is CUDA {nvcc_major(nvcc)}, which cannot compile for the V100 (compute capability 7.0)",
                   "install a CUDA 12 toolkit (12.9) beside it and pass --nvcc /usr/local/cuda-12.9/bin/nvcc")
        names = " + ".join(g["name"] for g in gpus)
        S.say(f"  Configuring for {names} (CUDA arch {cc}) ...")
        S.run(conf + S.cmake_fresh(ROOT / "build", conf), quiet=True)
    S.say("  Compiling the engine (a few minutes the first time, only what changed later) ...")
    S.run([cmake, "--build", ROOT / "build", "--target", "strata", "abyss_gpu_tune", "abyss_vision", "-j",
           str(max(2, (os.cpu_count() or 4)))],
          quiet=True)
    S.ok(f"engine: {exe}")
    return exe


def find_nvcc(nvcc_arg: str | None = None) -> str | None:
    """The nvcc build_engine would take, when it is there."""
    c = nvcc_arg or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    return c if Path(c).exists() else None


def use_prebuilt(a, gpus) -> bool:
    """The prebuilt engine (tools/prebuilt.py): --prebuilt, or no nvcc / C++ compiler here.  Checks what it needs -
    an archive for this OS and these GPUs, the NVIDIA driver - and stops with the reason when it cannot be used."""
    compiler = S.find_vcvars() is not None if WIN else shutil.which("g++") is not None
    if not P.want_prebuilt(a.prebuilt, find_nvcc(a.nvcc), compiler):
        return False
    how = "install the CUDA toolkit (12.8 or newer for RTX 50) and a C++ compiler to compile the engine"
    if P.asset_name() is None:
        S.fail("nvcc (the CUDA toolkit) was not found, and no prebuilt engine is made for this OS / CPU "
               "(Windows x64 and Linux x64)", how)
    bad = P.unsupported(g["arch"] for g in gpus)
    if bad:
        S.fail(("" if a.prebuilt else "nvcc (the CUDA toolkit) was not found, and ") + "the prebuilt engine has no code "
               "for compute capability " + ", ".join(f"{x // 10}.{x % 10}" for x in bad) + " (sm_" +
               ", sm_".join(str(x) for x in P.ARCHS) + ": RTX 30 / 40 / 50)", how)
    verdict, msg = P.driver_verdict(P.driver_version())
    if verdict == "stop":
        S.fail(msg)
    (S.warn if verdict == "warn" else S.ok)(msg)
    S.ok("the engine: the prebuilt one from the GitHub release (" + ("--prebuilt" if a.prebuilt else
         "no CUDA toolkit / C++ compiler here") + ")")
    return True


def prebuilt_engine(gpus) -> Path:
    """The prebuilt engine into build/ (abyss.py's install_prebuilt: the same stamp, so ./abyss.sh knows it)."""
    import abyss as M   # noqa: E402  (constants and functions only)
    M.select_build_backend("cuda")
    meta = M.read_json(M.STAMP)
    if M.EXE.exists() and P.current(meta):
        S.ok(f"prebuilt engine {meta['prebuilt']} already here: {M.EXE}")
        return M.EXE
    M.install_prebuilt(S.source_hash(S.ENGINE_SOURCES), [g["index"] for g in gpus])
    return M.EXE


def hip_engine(a):
    """AMD (--backend hip): the GPU check, ROCm and the engine (build-hip/abyss) by abyss.py's HIP helpers (Maya's
    installer: gfx1100, gfx1201, gfx1151; system ROCm 7 on Linux).  Returns (gpus, the config's extra fields)."""
    import argparse as _ap
    sys.path.insert(0, str(ROOT))
    import abyss as M   # noqa: E402  (constants and functions only)
    M.select_build_backend("hip")
    pc = M.check_hip_pc(_ap.Namespace(gpu=a.gpu, gpus=a.gpus if a.gpus != "all" else None, check=False, yes=a.yes))
    llama = Path(S.get_llama_cpp())
    src = S.source_hash(S.ENGINE_SOURCES)
    meta = M.read_json(M.STAMP)
    if not (M.EXE.exists() and meta.get("backend") == "hip" and meta.get("src") == src
            and meta.get("archs") == pc["archs"] and meta.get("rocm") == pc["rocm"]):
        meta = M.compile_engine_hip(pc, llama, src)
    else:
        S.ok(f"HIP engine already compiled: {M.EXE}")
    gpus = pc["gpus"]
    # (as abyss.py's HIP configs: two hardware queues, room for the desktop, one card unless two are chosen, an APU's
    # prompt budget)
    env = {"STRATA_GLM_RAM_HEADROOM_GB": "16", "GPU_MAX_HW_QUEUES": "2"}
    if any(g.get("display", True) for g in gpus):   # (no screen on it - an eGPU beside an APU's desktop: the default)
        env["STRATA_GLM_RESERVE_MB"] = "3072"
    if len(gpus) == 1:
        env["STRATA_GLM_SPLIT"] = "0"
    if any(M.hip_unified_memory(g) for g in gpus):
        env.update({"STRATA_GLM_RESERVE_MB": "1024", "STRATA_GLM_PREFILL_SUB": "1024",
                    "STRATA_GLM_PREFILL_MB": "6144" if S.ram_gb() >= 96 else "4096"})
    elif min(g.get("vram_gb", 0) for g in gpus) >= 20:
        env.update({"STRATA_GLM_PREFILL_SUB": "1024", "STRATA_GLM_PREFILL_MB": "4096"})
    if os.name == "nt" and not any(M.hip_unified_memory(g) for g in gpus):
        # Windows counts the pinned RAM tier against the commit limit (RAM + pagefile) and the 16 GB headroom comes off
        # that: with a small pagefile experts go to the SSD while RAM is free.  The defaults stay safe; this is the
        # tuning that kept every expert resident on an RX 7900 XT + 128 GB (issue #4) - it needs the bigger pagefile.
        S.say("  Windows: if the log's RAM tier holds fewer experts than your RAM allows, a larger pagefile (e.g. 64 GB)")
        S.say("  plus STRATA_GLM_RAM_HEADROOM_GB=4, STRATA_GLM_RESERVE_MB=512 (no display on this card) and --prefill 8192")
        S.say("  in the config kept all experts resident on an RX 7900 XT + 128 GB (github.com/zephel01/Abyss/issues/4)")
    extra = {"exe": str(M.EXE), "backend": "hip", "gpu": [g["index"] for g in gpus],
             "lib_dirs": (meta or {}).get("lib_dirs") or [], "env": env}
    if all(g.get("pci") for g in gpus):   # (Linux) the same cards when HIP numbers them otherwise after a reboot
        extra["gpu_pci"] = [g["pci"] for g in gpus]
    return gpus, extra


# the run config's server settings (serve/server.py reads them; the user sets them by hand): --rewrite-config writes
# the model's part again and keeps these (Maya #1089: a setup run again lost the port, the API key and the host)
SERVER_KEYS = ("port", "host", "api_key", "allow_shutdown", "reasoning_effort", "thinking_budget", "fit_max_tokens",
               "mcp", "mcp_servers", "mcpServers", "parallel")


def config_pack_differs(cfg: Path, pack: Path) -> bool:
    """Whether an existing run config names a different pack (so a new Engram selection cannot keep a stale one)."""
    try:
        args = json.loads(cfg.read_text(encoding="utf-8")).get("args") or []
        return args[args.index("--glm-pack") + 1] != str(pack)
    except (OSError, ValueError, TypeError, IndexError):
        return False


def config_rewrite_mode(cfg: Path, pack: Path, explicit: bool, auto: bool) -> tuple[bool, bool, bool]:
    """(write, fresh, preserve-user) for an explicit rewrite or an automatic pack-path mismatch.
    auto: only a model with a choice of Engram tables; elsewhere a pack path edited by hand is the user's."""
    differs = auto and config_pack_differs(cfg, pack)
    return explicit or differs, explicit or not cfg.exists(), differs and not explicit


def write_config(name: str, pack: Path, ctx: int, port: int | None, rewrite: bool, gpus=None,
                 extra: dict | None = None, model: dict | None = None,
                 preserve_user: bool = False) -> tuple[Path, Path]:
    """port None: the existing config's (--rewrite-config), else 8082; a port given wins."""
    model = model or MODELS["v4"]
    cfg = ROOT / f"abyss-{name}.json"
    run = ROOT / f"run-abyss-{name}.sh"
    if cfg.exists() and not rewrite:
        S.ok(f"{cfg.name} kept (--rewrite-config writes it again)")
        # ... with the libraries of the engine just checked or compiled: after a switch to another ROCm (setup again
        # with ROCM_PATH) the old one's lib first in LD_LIBRARY_PATH would load its runtime into the new engine - ROCm 7
        # and 10 share the sonames (libamdhip64.so.7, libhsa-runtime64.so.1) and the engine has no RUNPATH
        if S.migrate_config_exe(cfg):              # (v1.3.164: build/strata -> build/abyss, once it is there)
            S.ok(f"{cfg.name}: the engine is now {json.loads(cfg.read_text(encoding='utf-8'))['exe']}")
        kept = json.loads(cfg.read_text(encoding="utf-8"))
        if (extra or {}).get("lib_dirs") and kept.get("lib_dirs") != extra["lib_dirs"]:
            kept["lib_dirs"] = extra["lib_dirs"]
            cfg.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
            S.ok(f"{cfg.name}: lib_dirs {', '.join(extra['lib_dirs'])} (the libraries the engine was compiled with)")
    else:
        old = {}
        if cfg.exists():
            try:
                old = json.loads(cfg.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
            if not isinstance(old, dict):
                old = {}
            elif not preserve_user:
                old = {k: old[k] for k in SERVER_KEYS if k in old}
            if preserve_user and old:
                S.migrate_config_exe(cfg)
                old = json.loads(cfg.read_text(encoding="utf-8"))
        port = port if port is not None else old.get("port", 8082)
        new = {
            "exe": str(S.engine_path(ROOT / "build")),
            "args": ["--glm-pack", str(pack), "--max-context", str(ctx), "--prefill", "auto"],
            "cwd": str(ROOT),
            "tokenizer": str(pack / "tokenizer"),
            "model_name": model["model_name"],
            # (several: a layer split across them, the first the main card - serve/server.py adds --layer-split auto)
            **({"gpu": [g["index"] for g in gpus]} if gpus else {}),
            "sampling": model.get("sampling", {"temperature": 1.0, "top_p": 0.95}),
            "port": port,
            "log": str(ROOT / f"abyss-{name}.log"),
            **(extra or {}),
            **{k: v for k, v in old.items() if k != "port"},
        }
        if preserve_user and old:
            # An automatic pack mismatch is not --rewrite-config: keep the user's context and settings.
            new = dict(old)
            args = list(new.get("args") or [])
            try:
                old_pack = Path(args[args.index("--glm-pack") + 1])
                args[args.index("--glm-pack") + 1] = str(pack)
            except (ValueError, IndexError):
                old_pack = None
                args = ["--glm-pack", str(pack), "--max-context", str(ctx), "--prefill", "auto"]
            new["args"] = args
            new["tokenizer"] = str(pack / "tokenizer")
            new["port"] = port
            vision = new.get("vision")
            if old_pack is not None and isinstance(vision, dict) and \
                    Path(vision.get("model") or "") == old_pack / "vision-vocab.gguf":
                new["vision"] = {**vision, "model": str(pack / "vision-vocab.gguf")}
            if (extra or {}).get("lib_dirs"):
                new["lib_dirs"] = extra["lib_dirs"]
        cfg.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
        kept = [k for k in old if k != "port" or old[k] == port]
        try:
            written_ctx = new["args"][new["args"].index("--max-context") + 1]
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            written_ctx = ctx
        S.ok(f"{cfg.name} written (context {written_ctx}, port {port})" +
             (f" - kept from the old one: {', '.join(kept)}" if kept else ""))
    py = venv_bin("python")
    run.write_text("#!/bin/sh\n"
                   f"# {model['title']} ({name}) on Abyss: the dashboard and API (written by setup-deepseek.sh)\n"
                   f'cd "{ROOT}" || exit 1\n'
                   f'exec "{py}" "{ROOT / "serve" / "server.py"}" --engine strata "--config" "{cfg}" '
                   f'"--port" "{json.loads(cfg.read_text())["port"]}" "$@"\n', encoding="utf-8")
    run.chmod(0o755)
    S.ok(f"{run.name} written")
    return cfg, run


# the run-time refusal-direction edits Abyss ships (--abl-build on zephel01's IQ2_XXS 132G of each; one a base model:
# measured on other quants of it too - docs/UNCENSOR.md)
ABL_FILES = {"v41": "dsv41-1017.abl", "v41-1214": "dsv41-1214.abl", "v41-1214-gsq": "dsv41-1214.abl",
             "v41-1214-ud": "dsv41-1214.abl", "v41-1214-atomic": "dsv41-1214.abl", "v41-1214-maya": "dsv41-1214.abl"}


def uncensor_step(a, cfg: Path) -> None:
    """--uncensor / --no-uncensor: the config's "uncensor" (the server passes it as --uncensor; requests switch it)."""
    c = json.loads(cfg.read_text(encoding="utf-8"))
    if a.no_uncensor:
        if c.pop("uncensor", None) is not None:
            cfg.write_text(json.dumps(c, indent=1) + "\n", encoding="utf-8")
        S.ok(f"{cfg.name}: no refusal-direction edit")
        return
    f = ABL_FILES.get(a.model)
    if f is None:
        S.warn("--uncensor: Abyss ships the edit for DeepSeek V4.1 1017 and 1214 only (" +
               ("this one is abliterated already" if a.model in ("v41-1214-abl", "v41-1214-huihui", "v41-1214-gsq-unc",
                                                                       "v41-1214-gsq-hh", "v41-1214-e312") else
                "for this model make one with --abl-build: docs/UNCENSOR.md") + "); the config stays as it is")
        return
    c["uncensor"] = str(ROOT / "data" / "abl" / f)
    cfg.write_text(json.dumps(c, indent=1) + "\n", encoding="utf-8")
    S.ok(f"{cfg.name}: the refusal-direction edit data/abl/{f} on (a request with \"uncensor\": false runs without it; "
         "--no-uncensor takes it out)")


def ling_nextn_step(first: Path, pack: Path) -> None:
    """Ling-3.2-air: the GGUF's NextN block (blk.42) into <pack>/nextn.gguf, the file STRATA_LING_MTP=1 drafts with
    (bartowski's Q4_0 experts repacked to Q5_0 with the same values, no ggml; ~2.1 GB).  Drafting stays off by default
    (measured on one box only); a failure here leaves the model as it is, without the file."""
    out = pack / "nextn.gguf"
    if out.exists():
        S.ok(f"MTP block: {out} (already made; STRATA_LING_MTP=1 drafts with it)")
        return
    tmp = pack / "nextn.gguf.part"
    r = S.run([sys.executable, ROOT / "tools" / "nextn_pack.py", "--gguf", first, "--out", tmp, "--experts", "q5_0"],
              check=False, quiet=True)
    if r.returncode == 0 and tmp.exists():
        os.replace(tmp, out)
        S.ok(f"MTP block: {out} ({out.stat().st_size / 1e9:.2f} GB; off by default - STRATA_LING_MTP=1 in the config's "
             "env turns it on, docs/MANUAL.md)")
        return
    try:
        tmp.unlink()
    except OSError:
        pass
    S.warn(f"MTP block: not written (nextn_pack.py exit {r.returncode}); the model runs without it - "
           f"tools/nextn_pack.py --gguf {first} --out {out} --experts q5_0 makes it by hand")


def vram_tier_env(model: str, backend: str, vram_gb: float, ram_gb: float) -> dict:
    """The env the setup writes per VRAM / RAM tier (v1.3.228; worklog/2026-11-29_vram-tier-plan-v2.md §9-§10: RTX 5090
    capped with STRATA_GLM_VRAM_GB, the RAM tier the setup writes, CUDA only, 3 x 512 tokens):
    - GLM-5.3-Flash's verify window (STRATA_GLM_WINDOW=2; the engine turns it on from 24 GB) from 12 GB on a PC with
      80 GB of RAM or more: S1, RAM tier 62, 16 GB: edit 21.2 -> 22.6 tok/s, prose 28.5 -> 28.9, swe 23.8 -> 23.6, a short
      append's first token 483 -> 392 ms; 12 GB: edit 18.6 -> 19.0, the append 528 -> 453 ms. Same tokens (md5).
    - STRATA_GLM_PREFILL_DENSE_TIER=1 on cards under 20 GB: DeepSeek V4.1 (32K prompts 1,046 -> 1,375 tok/s at RAM tier
      62, 817 -> 1,013 at 30; decode level) and DeepSeek V4 0731 with 80 GB of RAM or more (1,879 -> 2,432 tok/s, decode
      44.0 -> 47.7; on a 64 GB PC its decode fell 9%). Only the prompt's summing order changes (V4.1 KL, V4 nll the
      same as between two runs without it). Not GLM: its nll moved more than between two runs (3.73 -> 3.82)."""
    env = {}
    if backend != "cuda" or not vram_gb:
        return env
    if model in ("glm", "hydra") and ram_gb >= 80 and vram_gb >= 11.5:
        env["STRATA_GLM_WINDOW"] = "2"
    if vram_gb < 20 and (model in V41_KEYS or (model == "v4" and ram_gb >= 80)):
        env["STRATA_GLM_PREFILL_DENSE_TIER"] = "1"
    return env


def v41_ram_tier(ram_gb: float, drafter_bytes: int = 0) -> int:
    """STRATA_GLM_RAM_GB for V4.1 / Hy4 / Xing4.1 below 160 GB of RAM: RAM - 34, floor 16 (94 -> 60, 123 -> 89, 128 -> 94).
    v1.3.212 capped it at 65% of RAM (123 -> 80) after systemd-oomd killed three V4.1 132G loads at 89; since then
    the engine drops the shards' mappings and page cache after the load on Linux (~12 GB less page cache on V4.1), and
    on a 123 GB box 89 loaded and ran both V4.1 packs (UD-IQ2_XXS, our 132G; CLI and server) with another process
    taking 12 GB, at least 9.6 GB still available; 98 with the same 12 GB was OOM-killed.  A drafter whose weights sit
    in host RAM at load (its file size, rounded up to whole GB) comes off the tier too."""
    tier = round(ram_gb) - 34
    tier -= math.ceil(drafter_bytes / 1e9) if drafter_bytes else 0
    return max(16, tier)


def ernie_ram_tier(ram_gb: float) -> int:
    """STRATA_GLM_RAM_GB for ERNIE-5.5-Flash-Preview IQ2_XXS: the generic margins (RAM - 12 under 48 GB, - 18 under
    80, - 34 above: the OS, the page cache the SSD experts go through, the server), floor 12, at most 60 - the experts
    a 24 GB GPU leaves (72.6 GB of experts, 13.1 GB of them in VRAM there) fit in 60 GB.  48 -> 30, 64 -> 46,
    96 -> 60, 128 -> 60.  Measured: 36 (decode 21.7 tok/s) and 60 on a 123 GB box; the others computed."""
    ram = round(ram_gb)
    return min(60, max(12, ram - (12 if ram < 48 else 18 if ram < 80 else 34)))


def nemochonk_ram_tier(ram_gb: float) -> int:
    """STRATA_GLM_RAM_GB for NemoChonk-Nano: the generic margins (RAM - 12 under 48 GB, - 18 under 80, - 34 above: the
    OS, the page cache, the server), floor 12, at most 60 - every expert of the largest file (Q4_K_M: 55.7 GB,
    NEMOCHONK_EXPERTS_GB) fits in 60 GB even with none in VRAM, so more only takes RAM from the rest of the PC.
    32 -> 20, 64 -> 46, 96 -> 60, 121 -> 60, 128 -> 60.  Measured: 60 on a 121 GB box (our BF16 + MXFP4 file: 23.8 GB
    of it used beside a 21.3 GB VRAM pool, no disk reads); the others computed."""
    ram = round(ram_gb)
    return min(60, max(12, ram - (12 if ram < 48 else 18 if ram < 80 else 34)))


def nemochonk_flash_ram_tier(ram_gb: float, experts_gb: float) -> int:
    """STRATA_GLM_RAM_GB for NemoChonk-Flash: v41_ram_tier's margin (RAM - 34: 96 -> 62, 121 -> 87), at most every
    expert of the file (IQ2_XXS 113, IQ2_XS 130: a 192 GB PC reads nothing from the SSD)."""
    return min(math.ceil(experts_gb), v41_ram_tier(ram_gb))


def template_step(pack: Path, src: Path, title: str) -> bool:
    """The pack's chat template replaced by `src` (a model entry's "chat_template": the model's own one, where the
    GGUF carries a cut-down one the server does not recognise - AtomicChat's NemoChonk-Nano files).  The GGUF's
    template is kept beside it as chat_template.gguf.jinja, once.  True when it wrote; a pack that has `src` already,
    or a missing `src`, is left as it is."""
    dst = pack / "tokenizer" / "chat_template.jinja"
    if src.is_file() and not dst.is_file() and dst.parent.is_dir():   # (a GGUF without one: Xylolabs' NemoChonk-Flash)
        dst.write_bytes(src.read_bytes())
        S.ok(f"chat template: {src.name} (the GGUF carries none)")
        return True
    if not src.is_file() or not dst.is_file():
        S.warn(f"{title}: the chat template is not replaced ({src if not src.is_file() else dst} is missing)")
        return False
    want = src.read_bytes()
    if dst.read_bytes() == want:
        S.ok(f"chat template: {src.name} (already in the pack)")
        return False
    keep = dst.with_name("chat_template.gguf.jinja")
    if not keep.exists():
        dst.replace(keep)
    dst.write_bytes(want)
    why = ("an older one, which thinks unless told not to" if src == MINICPMO55_TEMPLATE else
           "a simplified one - text only, no tools, no [THINK] reasoning, reasoning_effort low by default - which the "
           "server does not read as the model's")
    S.ok(f"chat template: {src.name} in place of the GGUF's ({title}'s file carries {why}; it is kept as {keep.name})")
    return True


def gemma4_context(vram_gb: float) -> int:
    """The context Gemma 4 26B-A4B gets without --context: 128K on a 20 GB+ GPU, 64K under it (the model takes 256K).
    Its KV cache is small - the 25 sliding-window layers keep 1,024 positions (~0.2 GB), the 5 full-attention ones
    ~20 KB a token (2 KV heads x 512 x K + V x 2 bytes x 5): 64K ~1.5 GB, 128K ~2.8 GB, 256K ~5.4 GB.  What the KV cache
    takes the experts lose: on a 24 GB GPU UD-Q4_K_XL (17.0 GB) + 128K (~2.8 GB) is ~20 GB; on 12-16 GB most of the
    14.4 GB of experts are in RAM either way, and 64K keeps ~1.3 GB more of them in VRAM than 128K.  (Computed from
    the file's shapes, not measured; the engine's own buffers are not counted)"""
    return 131072 if vram_gb >= 19.5 else 65536


def dspark_step(a, data: Path, cfg: Path, fresh: bool, had: str | None, gpus, backend: str, spec: dict | None = None) -> None:
    """The DSpark drafter: --dspark downloads it (SHA-256 checked) and names it in the config's env; --no-dspark takes
    it out.  A new config asks (default no); a config that has it keeps it - also through --rewrite-config."""
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    env = conf.setdefault("env", {})
    have = env.get("STRATA_DS4_DSPARK") or None

    def save(what: str) -> None:
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(what)

    if a.no_dspark:
        if have:
            del env["STRATA_DS4_DSPARK"]
            save(f"DSpark drafter off in {cfg.name} (the file stays: {have})")
        else:
            S.ok("DSpark drafter: off")
        return
    if len(gpus) > 1:   # (the engine runs the drafter on one device only)
        S.ok("DSpark drafter: not with a layer split" + (" - left out of the config" if have else ""))
        if have:
            del env["STRATA_DS4_DSPARK"]
            save(f"{cfg.name} written without STRATA_DS4_DSPARK")
        return
    if have and not a.dspark:
        S.ok(f"DSpark drafter: on ({have})")
        return
    if had and not a.dspark and Path(had).exists():   # (--rewrite-config: the old config's drafter)
        env["STRATA_DS4_DSPARK"] = had
        save(f"DSpark drafter: on, as before ({had})")
        return
    repo, rev, (name, size, sha) = (spec["repo"], spec["rev"], spec["file"]) if spec else (DSPARK_REPO, DSPARK_REV, DSPARK_FILE)
    dst = data / "models" / repo / name
    if spec and not a.dspark:   # (V4.1 1214, BETA: opt-in, no question)
        S.ok(f"DSpark drafter: off (./setup-deepseek.sh --model {a.model} --dspark downloads Lucebox's 1214 drafter, "
             f"{size / 1e9:.1f} GB, and turns it on - BETA)")
        return
    if not a.dspark:
        if not fresh:
            S.ok("DSpark drafter: off (./setup-deepseek.sh --dspark downloads it, 6.9 GB, and turns it on)")
            return
        S.say("  DeepSeek's DSpark drafter (6.9 GB) proposes up to 5 tokens a step, and the model checks them in one pass")
        S.say("  (the answers are still the model's own): on an AI PRO R9700 + 94 GB RAM, swe-bench coding tasks ran at")
        S.say("  61.9 tok/s against 48.4. It takes ~6.5 GB of VRAM from the experts" +
              (" (measured on AMD; the NVIDIA build compiles, not yet measured)" if backend == "cuda" else ""))
        if min((g.get("vram_gb") or 0) for g in gpus) < 30:
            S.say("  (measured on a 32 GB card; on a smaller one it takes a larger share of the experts' room)")
        if S.ask("  Download it and turn it on?", ["y", "n"], "n", a.yes) != "y":
            S.ok("DSpark drafter: off (./setup-deepseek.sh --dspark turns it on later)")
            return
    S.say(f"  {name}, {size / 1e9:.2f} GB -> {dst.parent}")
    S.download(DSPARK_URL.format(repo=repo, rev=rev, file=name), dst, name)
    if not verified(dst, sha):
        S.fail(f"{dst.name} does not match Hugging Face's SHA-256", "delete it and run again")
    env["STRATA_DS4_DSPARK"] = str(dst)
    env.update((spec or {}).get("env", {}))
    save(f"DSpark drafter on in {cfg.name} (STRATA_DS4_DSPARK)")


# Inkling 2 Mini's DSpark drafter (v1.3.192): unsloth's dspark-Inkling-2-Mini-Q8_0.gguf (the repo's dspark/ folder,
# 0.6 GB in VRAM; src/core/ink_dspark.cu, CUDA, one GPU).  Setup does not download it.  The engine finds it itself
# beside the pack (inkd_find: the hf layout next to the model's folder, or the folder itself) and keeps it when the
# expert pool comes out the same with it; the config's env names it only by hand (STRATA_INK_DSPARK=<file>: loaded
# whatever the VRAM) or turns it off (=0, --no-dspark).  Since 2026-11-23 unsloth's file under INK_DSPARK_NAME is a
# newer dflash layout (markov_w2, no dspark_fuse; ISTA-DASLab's GSQ-RCO repo ships it under that name too), the older
# one is kept there as INK_DSPARK_OLD (the repo's top folder).  The engine reads both (v1.3.213); INK_DSPARK_OLD wins
# when both are in one place (on par measured: RTX 5090, 512 tokens, code / edit within -5..+5% either way, the older
# one's draft 0.05 ms shorter)
INK_DSPARK_NAME = "dspark-Inkling-2-Mini-Q8_0.gguf"
INK_DSPARK_OLD = "dspark-Inkling-2-Mini-Q8_0_Old.gguf"


def ink_dspark_found(mdir: Path) -> Path | None:
    """Where the engine finds the drafter for a pack in mdir (the same places and order, ink_dspark.cu's inkd_find)."""
    ud = mdir.parents[2] / "unsloth" / "Inkling-2-Mini-GGUF"
    return next((d / n for d in (mdir.parent / "dspark", mdir.parent, mdir, ud / "dspark", ud)
                 for n in (INK_DSPARK_OLD, INK_DSPARK_NAME) if (d / n).is_file()), None)


def ink_dspark_new_layout(p: Path) -> bool:
    """True for the newer dflash drafter layout (unsloth's since 2026-11-23, ISTA-DASLab's: markov_w2, no dspark_fuse),
    which the engine reads since v1.3.213 (the same checkpoint exported another way)."""
    try:
        import gguf_io
        names = {t.name for t in gguf_io.Reader(p, data=False).tensors}
    except Exception:
        return False
    return "markov_w2.weight" in names and "dspark_fuse.weight" not in names


def ink_dspark_step(a, mdir: Path, cfg: Path, gpus, backend: str) -> None:
    """Inkling 2 Mini's DSpark drafter: on by default when its file is on disk where the engine finds it (mdir/../dspark/,
    mdir/.., mdir, unsloth's folder beside an abliterated model's) - the engine keeps it when the expert pool holds as
    many experts with it as without.  --no-dspark writes STRATA_INK_DSPARK=0 (the file stays).  A config that names
    the file setup found (v1.3.195-v1.3.199 wrote it: loaded whatever the VRAM) loses the line, so the engine's check
    applies; one that names another file keeps it.  CUDA and one GPU only (the engine's drafter runs there)."""
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    env = conf.setdefault("env", {})
    have = env.get("STRATA_INK_DSPARK") or None

    def save(what: str) -> None:
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(what)

    found = ink_dspark_found(mdir)
    if a.no_dspark:
        if have != "0":
            env["STRATA_INK_DSPARK"] = "0"
            save(f"DSpark drafter off in {cfg.name} (STRATA_INK_DSPARK=0; the file stays" +
                 (f": {have})" if have else ")"))
        else:
            S.ok("DSpark drafter: off (--no-dspark)")
        return
    if backend != "cuda" or len(gpus) > 1:
        if have and have != "0":
            del env["STRATA_INK_DSPARK"]
            save(f"DSpark drafter: NVIDIA and one GPU only - {cfg.name} written without STRATA_INK_DSPARK")
        else:
            S.ok("DSpark drafter: NVIDIA and one GPU only")
        return
    if have == "0":
        S.ok(f"DSpark drafter: off ({cfg.name} sets STRATA_INK_DSPARK=0; take the line out to turn it on)")
        return
    if have and (found is None or Path(have) != found):
        S.ok(f"DSpark drafter: on ({have}, named in {cfg.name}: loaded whatever the VRAM)")
        return
    if have:
        del env["STRATA_INK_DSPARK"]
        save(f"DSpark drafter: the engine finds {found} itself - {cfg.name} no longer names it, so it is kept only "
             "when the experts fit beside it")
        return
    if found is None:
        S.ok(f"DSpark drafter: off - put unsloth's {INK_DSPARK_OLD} (the repo's top folder) or {INK_DSPARK_NAME} in "
             f"{mdir.parent / 'dspark'} and the engine loads it")
        return
    layout = "the newer layout" if ink_dspark_new_layout(found) else "the older layout"
    S.ok(f"DSpark drafter: on ({found}, {layout}; the engine keeps it when the experts fit beside it, --no-dspark "
         "turns it off)")


def dflash_step(a, data: Path, cfg: Path, gpus) -> None:
    """Qwen3.8's DFlash 2 drafter, opt-in: --dflash downloads it (SHA-256 checked) and names it in the config's env;
    --no-dflash takes it out.  Without either the config stays as it is."""
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    env = conf.setdefault("env", {})
    have = env.get("STRATA_Q4X_DFLASH") or None

    def save(what: str) -> None:
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(what)

    if a.no_dflash or (have and len(gpus) > 1):   # (the engine runs it on one device only)
        if have:
            del env["STRATA_Q4X_DFLASH"]
            save(f"DFlash 2 drafter off in {cfg.name} (the file stays: {have})")
        return
    if not a.dflash:
        if have:
            S.ok(f"DFlash 2 drafter: on ({have})")
        return
    if len(gpus) > 1:
        S.ok("DFlash 2 drafter: not with a layer split")
        return
    name, size, sha = DFLASH_FILE
    dst = data / "models" / DFLASH_REPO / name
    S.say(f"  {name}, {size / 1e9:.2f} GB -> {dst.parent}")
    S.download(DSPARK_URL.format(repo=DFLASH_REPO, rev=DFLASH_REV, file=name), dst, name)
    if not verified(dst, sha):
        S.fail(f"{dst.name} does not match Hugging Face's SHA-256", "delete it and run again")
    env["STRATA_Q4X_DFLASH"] = str(dst)
    save(f"DFlash 2 drafter on in {cfg.name} (STRATA_Q4X_DFLASH)")


def dflash_pro_step(a, data: Path, cfg: Path, gpus, backend: str) -> None:
    """Agnes-3.1-Pro's DFlash 2 drafter, on by default on one NVIDIA or AMD GPU: Dyluhn's checkpoint downloaded
    (SHA-256 checked), converted to the GGUF the engine reads and named in the config's env; --no-dflash takes it out
    (the files stay)."""
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    env = conf.setdefault("env", {})
    have = env.get("STRATA_Q4X_DFLASH") or None

    def save(what: str) -> None:
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(what)

    if a.no_dflash or (have and len(gpus) > 1):   # (the engine runs it on one device only)
        if have:
            del env["STRATA_Q4X_DFLASH"]
            save(f"DFlash 2 drafter off in {cfg.name} (the file stays: {have})")
        else:
            S.ok("DFlash 2 drafter: off (--no-dflash)")
        return
    if len(gpus) > 1:
        S.ok("DFlash 2 drafter: not with a layer split")
        return
    if have and Path(have).exists():
        S.ok(f"DFlash 2 drafter: on ({have})")
        return
    if backend not in ("cuda", "hip"):
        S.ok("DFlash 2 drafter: off (it needs an NVIDIA or AMD GPU)")
        return
    src = data / "models" / DFLASH_PRO_REPO
    S.say("  Dyluhn's DFlash 2 drafter for Agnes-3.1-Pro proposes tokens (the answers are still the model's own):")
    S.say("  " + (DFLASH_PRO_NOTE_HIP if backend == "hip" else DFLASH_PRO_NOTE) + " (--no-dflash: off)")
    for name, size, sha in DFLASH_PRO_FILES:
        dst = src / name
        S.say(f"  {name}, {size / 1e9:.2f} GB -> {src}")
        S.download(DSPARK_URL.format(repo=DFLASH_PRO_REPO, rev=DFLASH_PRO_REV, file=name), dst, name)
        if not verified(dst, sha):
            S.fail(f"{dst.name} does not match Hugging Face's SHA-256", "delete it and run again")
    out = src / DFLASH_PRO_GGUF
    if not out.exists():
        S.say(f"  converting to {out.name} (tools/agnes_dflash2_convert.py) ...")
        tmp = out.with_name(out.name + ".part")
        import subprocess
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "agnes_dflash2_convert.py"), str(src), str(tmp)])
        if r.returncode != 0 or not tmp.exists():
            S.fail("the drafter's conversion failed", "run the setup again, or --no-dflash")
        tmp.replace(out)
    env["STRATA_Q4X_DFLASH"] = str(out)
    save(f"DFlash 2 drafter on in {cfg.name} (STRATA_Q4X_DFLASH)")


def dflash27_step(a, data: Path, cfg: Path, gpus, fits: bool, drafter: dict | None = None) -> None:
    """Qwen3.8-27B's DFlash 2 drafter, on by default where the whole file and the drafter fit in one GPU's VRAM: the
    file downloaded (SHA-256 checked) and named in the config's env; --no-dflash takes it out (the file stays),
    --dflash sets it up on a smaller GPU too (the engine drops it there unless STRATA_Q35_DFLASH_KEEP=1).
    drafter: a derivative's own one in place of z-lab's (OrcaCyber-Nano: {"repo", "rev", "file", "gb", "note"})."""
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    env = conf.setdefault("env", {})
    have = env.get("STRATA_Q35_DFLASH") or None

    def save(what: str) -> None:
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(what)

    if a.no_dflash or (have and len(gpus) > 1):   # (the engine runs it on one device only)
        if have:
            del env["STRATA_Q35_DFLASH"]
            save(f"DFlash 2 drafter off in {cfg.name} (the file stays: {have})")
        else:
            S.ok("DFlash 2 drafter: off (--no-dflash)")
        return
    if len(gpus) > 1:
        S.ok("DFlash 2 drafter: not with a layer split")
        return
    if have and Path(have).exists():
        S.ok(f"DFlash 2 drafter: on ({have})")
        return
    gb = drafter["gb"] if drafter else DFLASH27_GB
    if not a.dflash and not fits:
        S.ok(f"DFlash 2 drafter: off - the model and the drafter (~{gb} GB) do not both fit in this GPU's VRAM "
             "(--dflash sets it up anyway; the engine then drops it while the model's FFN does not fit beside it)")
        return
    repo, rev = (drafter["repo"], drafter["rev"]) if drafter else (DFLASH27_REPO, DFLASH27_REV)
    name, size, sha = drafter["file"] if drafter else DFLASH27_FILE
    dst = data / "models" / repo / name
    if drafter:
        S.say("  " + drafter["note"])
    else:
        S.say("  z-lab's DFlash 2 drafter proposes up to 7 tokens a step beside the NextN block (the answers are still the")
        S.say("  model's own): code +15-21%, reasoning +13-16% on an RTX 5090; ~1.4 GB of VRAM (--no-dflash: off)")
    S.say(f"  {name}, {size / 1e9:.2f} GB -> {dst.parent}")
    S.download(DSPARK_URL.format(repo=repo, rev=rev, file=name), dst, name)
    if not verified(dst, sha):
        S.fail(f"{dst.name} does not match Hugging Face's SHA-256", "delete it and run again")
    env["STRATA_Q35_DFLASH"] = str(dst)
    save(f"DFlash 2 drafter on in {cfg.name} (STRATA_Q35_DFLASH)")


def muse_dflash_step(a, data: Path, cfg: Path, gpus, fits: bool, pin: dict = MUSE_DFLASH,
                     var: str = "STRATA_MUSE_DFLASH", gb: float = MUSE_DFLASH_GB) -> None:
    """Muse-Glimmer-1.5-30B's DFlash-2 drafter, opt-in: --dflash downloads the drafter (pin: unsloth's Q8_0 for
    unsloth's files, Meta's INT4 one for the other keys - MUSE_DFLASH_BY_KEY; size and
    SHA-256 checked) and names it in the config's env (STRATA_MUSE_DFLASH); --no-dflash takes it out (the file stays).
    Without either the config stays as it is.  fits: the model's file, the image encoder if resident and the drafter
    in one GPU's VRAM - said when not (the engine drops the drafter while the FFN does not fit beside it).
    Cascade-3's drafter takes the same step with its own pin, var (STRATA_NH_DFLASH) and gb."""
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    env = conf.setdefault("env", {})
    have = env.get(var) or None

    def save(what: str) -> None:
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(what)

    if a.no_dflash or (have and len(gpus) > 1):   # (the engine runs it on one device only)
        if have:
            del env[var]
            save(f"DFlash 2 drafter off in {cfg.name} (the file stays: {have})")
        return
    if not a.dflash:
        if have:
            S.ok(f"DFlash 2 drafter: on ({have})")
        return
    if len(gpus) > 1:
        S.ok("DFlash 2 drafter: not with more than one GPU")
        return
    if not fits:
        S.warn(f"the model and the drafter (~{gb} GB) do not both fit in this GPU's VRAM: the engine "
               "drops the drafter while the model's FFN does not fit beside it")
    name, size, sha = pin["file"]
    sub = pin["folder"] + "/" if pin["folder"] else ""   # (unsloth's in the repo's dflash/ folder, Meta's at the top)
    dst = data / "models" / pin["repo"] / sub / name
    if not (dst.exists() and dst.stat().st_size == size):   # (one already there - a plain mirror of the repo, Meta's
        # model folder for muse-glimmer-meta - is checked below, not fetched or asked about again)
        S.say(f"  {name}, {size / 1e9:.2f} GB -> {dst.parent}")
        S.download(DSPARK_URL.format(repo=pin["repo"], rev=pin["rev"], file=sub + name), dst, name)
    if dst.stat().st_size != size or not verified(dst, sha):
        S.fail(f"{dst.name} does not match Hugging Face's size and SHA-256", "delete it and run again")
    env[var] = str(dst)
    save(f"DFlash 2 drafter on in {cfg.name} ({var})")


def gemma4_mtp_step(data: Path, gguf: Path) -> None:
    """Gemma 4 26B-A4B's MTP drafter (GEMMA4_MTP: 0.46 GB) beside the model's GGUF, where the engine looks for
    mtp-*.gguf; STRATA_GEM4_MTP=0 in the config's env runs without it."""
    drafter_file_step(data, gguf, GEMMA4_MTP, "MTP drafter")


def hy41_dfly_step(data: Path, gguf: Path) -> None:
    """Hy4.1-flash's DFly2.1 drafter (HY41_DFLY: 0.91 GB) beside the model's GGUF, where the engine looks for
    dfly-*.gguf; STRATA_HY4_DFLY=0 in the config's env runs without it."""
    drafter_file_step(data, gguf, HY41_DFLY, "DFly2.1 drafter")


def drafter_file_step(data: Path, gguf: Path, spec: dict, what: str) -> None:
    """A drafter that is a file of its own (size and SHA-256 checked), beside the model's GGUF."""
    name, size, sha = spec["file"]
    flat = data / "models" / spec["repo"] / name
    if not (flat.exists() and flat.stat().st_size == size):
        S.say(f"  {name}, {size / 1e9:.2f} GB -> {flat.parent}")
        S.download(DSPARK_URL.format(repo=spec["repo"], rev=spec["rev"], file=name), flat, name)
    if flat.stat().st_size != size or not verified(flat, sha):
        S.fail(f"{flat.name} does not match Hugging Face's size and SHA-256", "delete it and run again")
    dst = gguf.parent / name
    if not dst.exists():
        try:
            os.link(flat, dst)
        except OSError:
            shutil.copyfile(flat, dst)
    S.ok(f"{what}: {dst}")


def dflash_q4_step(a, data: Path, cfg: Path, gpus, backend: str, quant: str) -> None:
    """Qwen4-35B-A3B's DFlash 2 drafter, on by default where the whole file and the drafter fit in one GPU's VRAM - an
    NVIDIA GPU, or an AMD card with VRAM of its own (an APU's shared memory: not measured, off): the checkpoint downloaded (SHA-256 checked), converted to the GGUF the engine reads and named in the config's
    env; --no-dflash takes it out (the files stay), --dflash sets it up on a smaller GPU too."""
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    env = conf.setdefault("env", {})
    have = env.get("STRATA_Q4X_DFLASH") or None

    def save(what: str) -> None:
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(what)

    if getattr(a, "model", "") in AGNES31_FLASH_KEYS and not (have or a.dflash or a.no_dflash):
        S.ok("DFlash 2 drafter: off - trained on Qwen4-35B-A3B, it did not make Agnes-3.1-Flash faster (--dflash sets "
             "it up)")
        return
    if a.no_dflash or (have and len(gpus) > 1):   # (the engine runs it on one device only)
        if have:
            del env["STRATA_Q4X_DFLASH"]
            save(f"DFlash 2 drafter off in {cfg.name} (the file stays: {have})")
        else:
            S.ok("DFlash 2 drafter: off (--no-dflash)")
        return
    if len(gpus) > 1:
        S.ok("DFlash 2 drafter: not with a layer split")
        return
    if have and Path(have).exists():
        S.ok(f"DFlash 2 drafter: on ({have})")
        return
    need = QWEN4_VRAM_GB.get(quant)
    vram = (gpus[0].get("vram_gb") or 0.0) if gpus else 0.0
    own_vram = backend == "cuda" or (backend == "hip" and bool(gpus) and not _shared_memory(gpus[0]))
    fits = own_vram and need is not None and vram - need >= 1.5 + DFLASH_Q4_GB
    if not a.dflash and not fits:
        S.ok(f"DFlash 2 drafter: off - the {quant} file and the drafter (~{DFLASH_Q4_GB} GB) do not both fit in this "
             "GPU's VRAM, or not measured there (--dflash sets it up anyway)")
        return
    if backend not in ("cuda", "hip"):
        S.ok("DFlash 2 drafter: NVIDIA / AMD only")
        return
    src = data / "models" / DFLASH_Q4_REPO
    S.say("  RadixArk's DFlash 2 drafter proposes up to 7 tokens a step (the answers are still the model's own):")
    S.say("  " + (DFLASH_Q4_NOTE_HIP if backend == "hip" else DFLASH_Q4_NOTE) + " (--no-dflash: off)")
    for name, size, sha in DFLASH_Q4_FILES:
        dst = src / name
        S.say(f"  {name}, {size / 1e9:.2f} GB -> {src}")
        S.download(DSPARK_URL.format(repo=DFLASH_Q4_REPO, rev=DFLASH_Q4_REV, file=name), dst, name)
        if not verified(dst, sha):
            S.fail(f"{dst.name} does not match Hugging Face's SHA-256", "delete it and run again")
    out = src / DFLASH_Q4_GGUF
    if not out.exists():
        S.say(f"  converting to {out.name} (tools/q4_dflash2_convert.py) ...")
        tmp = out.with_name(out.name + ".part")
        import subprocess
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "q4_dflash2_convert.py"), str(src), str(tmp)])
        if r.returncode != 0 or not tmp.exists():
            S.fail("the drafter's conversion failed", "run the setup again, or --no-dflash")
        tmp.replace(out)
    env["STRATA_Q4X_DFLASH"] = str(out)
    save(f"DFlash 2 drafter on in {cfg.name} (STRATA_Q4X_DFLASH)")


def mtp_q4_step(a, cfg: Path, model_key: str, quant: str = "", backend: str = "cuda", gpus=None) -> bool:
    """Qwen4-35B-A3B's MTP block as the drafter: STRATA_Q4X_MTP=1 in the config - unsloth's files carry the block
    (blk.40), so nothing is downloaded - and the DFlash 2 drafter out (the engine runs one of them).  On by default for
    UD-IQ2_XXS on one NVIDIA GPU (faster than DFlash 2 on Japanese, code and long prompts there) and for
    Agnes-3.1-Flash on one GPU, AMD too (R9700, abliterated Q4_K_XL: code 100 -> 162 tok/s); --mtp sets it for
    any unsloth file, --no-mtp / --dflash keep it off.  True when the MTP block is the config's drafter (the DFlash step
    is skipped)."""
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    env = conf.setdefault("env", {})
    have = env.get("STRATA_Q4X_MTP") or None

    def save(what: str) -> None:
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(what)

    if getattr(a, "no_mtp", False):
        if have:
            del env["STRATA_Q4X_MTP"]
            save(f"MTP drafter off in {cfg.name}")
        return False
    default = ((model_key == "qwen4-35b" and quant in MTP_Q4_DEFAULT or model_key in ("dark-frost-35b", "qwen4-35b-gsq", "qwen4-35b-ja", "qwen4-35b-unc", *AGNES31_FLASH_KEYS))
               and (backend == "cuda" or backend == "hip" and model_key in AGNES31_FLASH_KEYS) and len(gpus or [None]) <= 1 and not getattr(a, "dflash", False))
    if getattr(a, "dflash", False):
        if have:
            del env["STRATA_Q4X_MTP"]
            save(f"MTP drafter off in {cfg.name} (--dflash)")
        return False
    if not getattr(a, "mtp", False) and not default:
        if have:
            S.ok(f"MTP drafter: on (STRATA_Q4X_MTP={have}; --no-mtp: off)")
        return bool(have)
    if model_key not in QWEN4_MTP_IN_FILE:
        S.warn("--mtp: ggml-org's model files carry no MTP block - download its mtp-Qwen4-35B-A3B-Q8_0.gguf and set "
               "STRATA_Q4X_MTP=<that file> in the config (docs/MANUAL.md, Qwen4-35B-A3B)")
        return False
    env["STRATA_Q4X_MTP"] = "1"
    if env.pop("STRATA_Q4X_DFLASH", None):
        S.ok("DFlash 2 drafter off (the engine runs one drafter; the file stays)")
    S.say("  " + (AGNES31_MTP_NOTE if model_key in AGNES31_FLASH_KEYS else MTP_Q4_NOTE))
    save(f"MTP drafter on in {cfg.name} (STRATA_Q4X_MTP=1: the file's own MTP block, nothing downloaded)")
    return True


def make_tools(tools: Path) -> None:
    """The Abyss-tools folder from ops/abyss-tools: abyss.sh and common.sh follow the template (a changed one is kept
    as .bak), README.md and its Japanese mirror README.ja.md are written once."""
    tools.mkdir(parents=True, exist_ok=True)
    (tools / "logs").mkdir(exist_ok=True)
    for name in MANAGED + ONCE:
        text = (TOOL_TEMPLATES / name).read_text(encoding="utf-8").replace("@ABYSS@", str(ROOT))
        dst = tools / name
        if dst.exists():
            old = dst.read_text(encoding="utf-8")
            if old == text:
                continue
            if name in ONCE:
                S.ok(f"{dst} kept (yours)")
                continue
            dst.with_name(name + ".bak").write_text(old, encoding="utf-8")
            S.warn(f"{dst} updated from the template (the previous one: {name}.bak)")
        dst.write_text(text, encoding="utf-8")
        if name.endswith(".sh"):
            dst.chmod(0o755)
    S.ok(f"tools: {tools}  ({tools / 'abyss.sh'} start | stop | status | update | log | models)")


def _shared_memory(g) -> bool:
    """A GPU without memory of its own: an APU (Ryzen AI Max's Radeon 8060S, gfx1151) or DGX Spark's GB10 - its VRAM
    is the system RAM (as abyss.py's hip_unified_memory, plus setup.py's "integrated")."""
    return g.get("arch") == "gfx1151" or bool(g.get("integrated")) or bool(
        re.search(r"Ryzen AI Max|Radeon(?:\s*\(TM\))?\s+80[4-6]\dS", g.get("name", ""), re.I))


def pc_memory(gpus, ram: float) -> tuple[float, float, bool]:
    """(VRAM, RAM, shared) in GB for picking a PC-size file: the chosen GPUs' VRAM (a layer split's cards add up), the
    RAM.  An APU's memory is counted once, as RAM (shared=True when there is no GPU memory of its own): an AMD APU's
    BIOS carve-out (sysfs / the registry's "VRAM") is not in the OS's RAM, so it is added to it; DGX Spark's "VRAM" is
    the RAM itself."""
    vram, shared = 0.0, False
    for g in gpus or []:
        if _shared_memory(g):
            shared = True
            if g.get("vendor") == "amd" and (g.get("driver") == "amdgpu" or g.get("source") == "registry"):
                ram += g.get("vram_gb") or 0.0
        else:
            vram += g.get("vram_gb") or 0.0
    return vram, ram, shared and vram == 0


def fit_quant(key: str, vram: float, ram: float, shared: bool = False) -> dict | None:
    """The PC-size file ("variants") that suits a PC best: the largest one whose GPU size is at most this VRAM (+1 GB:
    a 16 GB card reports 15.9) and whose RAM size at most this RAM (+2 GB, or 4% - a 128 GB PC with an iGPU shows ~123),
    among the default model's files (Ornith: the 122B; the 397B ones are "extra", the largest that fits).  An APU
    (shared) holds both parts in one memory: GPU + RAM size at most its RAM.  When none fits, the smallest
    (fits=False).  None for a model without PC-size files."""
    model = MODELS[key]
    variants = model.get("variants") or {}
    if not variants:
        return None

    def size(q):
        v = variants[q]
        return (v.get("gb", model.get("gb", 0)), v["vram"] + v["ram"])

    def fits(q):
        v = variants[q]
        slack = max(2.0, 0.04 * v["ram"])
        if shared:
            return v["vram"] + v["ram"] <= ram + slack + 1
        return v["vram"] <= vram + 1 and v["ram"] <= ram + slack

    base = model["model_name"]
    family = sorted((q for q in variants if variants[q].get("model_name", base) == base), key=size)
    ok = [q for q in family if fits(q)]
    pick = ok[-1] if ok else family[0]
    extra = [q for q in sorted(variants, key=size) if q not in family and fits(q)]
    return {"quant": pick, "fits": bool(ok), "others": [q for q in family if q != pick],
            "extra": extra[-1] if extra else None}


def dense_shift(key: str, quant: str | None) -> tuple[float, float]:
    """Another file of a model that runs all in VRAM: (GB more than the default file the tables were measured with,
    its size relative to that file) - (0, 1) for the default or an unknown name."""
    m = MODELS[key]
    q = m.get("quant_gb") or {}
    if quant is None or quant not in q or m["quant"] not in q:
        return 0.0, 1.0
    return q[quant][0] - q[m["quant"]][0], q[quant][0] / q[m["quant"]][0]


def dense_need(key: str, ctx: int, quant: str | None = None) -> float | None:
    """A model that runs all in VRAM ("vram_ctx"): the GPU size (GB) a context needs - the measured context at or above
    it; None above the longest measured."""
    need = MODELS[key]["vram_ctx"]
    at = [c for c in need if c >= ctx]
    return need[min(at)] + dense_shift(key, quant)[0] if at else None


def dense_context(key: str, vram: float, ctx: int, quant: str | None = None) -> int | None:
    """The context to write for a model that runs all in VRAM: `ctx` when this GPU holds it, else the longest measured
    one below it that it holds; None when it holds none (+0.5 GB: a 24 GB card reports 23.6-24.0)."""
    n = dense_need(key, ctx, quant)
    if n is not None and vram + 0.5 >= n:
        return ctx
    shift = dense_shift(key, quant)[0]
    fits = [c for c, g in MODELS[key]["vram_ctx"].items() if vram + 0.5 >= g + shift and c < ctx]
    return max(fits) if fits else None


def dense_split_context(key: str, vram: float, ctx: int, quant: str | None = None) -> int | None:
    """dense_context for a GPU smaller than the file: the FFN rows that do not fit stay in RAM ("ffn_gb" less VRAM)."""
    m = MODELS[key]
    return dense_context(key, vram + m.get("ffn_gb", 0.0) * dense_shift(key, quant)[1], ctx, quant) \
        if m.get("ffn_gb") else None


def dense_pick(key: str, vram: float) -> str | None:
    """The file of a model that runs all in VRAM ("picks") this GPU suits: the largest that holds an 8K context all in
    VRAM (dense_gpu_check then gives it the longest context it holds); None when none does (the default file, its FFN
    partly in RAM)."""
    ok = [q for q in MODELS[key].get("picks") or () if dense_context(key, vram, 8192, q) == 8192]
    return ok[-1] if ok else None


def dense_gpu_check(a, key: str, gpus, backend: str, shared: bool, ram: float | None = None,
                    quant: str | None = None) -> int:
    """Step 1 for a dense model ("vram_ctx"): one GPU that holds the file, the KV cache and the prompt path - or, on a
    smaller GPU, all but the FFN rows the engine keeps in RAM (slower).  Returns the context to write (shorter than
    --context when this GPU holds only a shorter one); stops on a GPU too small for the shortest, or too little RAM
    for the rows it leaves there, before anything is downloaded or compiled."""
    model = MODELS[key]
    need = model["vram_ctx"]
    if len(gpus) > 1:
        S.fail(f"{model['title']} runs on one GPU in this version (no layer split across GPUs yet)",
               "set it up without --gpus (--gpu picks the card)")
    if backend == "hip":
        S.warn(f"{model['title']} is measured on NVIDIA only so far (RTX 5090): on AMD it is untested")
    if shared:
        S.say(f"  ({model['title']} on a GPU that shares the RAM: untested so far; the whole file goes into that memory)")
        return a.context
    vram = gpus[0].get("vram_gb") or 0.0
    shift, scale = dense_shift(key, quant)
    quant = quant or model["quant"]
    ctx = dense_context(key, vram, a.context, quant)
    table = ", ".join(f"{c // 1024}K: {g + shift:.0f} GB" for c, g in sorted(need.items()))
    if ctx == a.context:
        S.ok(f"{model['title']}: the whole file in VRAM - this {vram:.0f} GB GPU holds a {ctx // 1024}K context "
             f"(the GPU size a context needs: {table})")
        return ctx
    # short of that: the FFN rows that do not fit in RAM, on the CPU (the context asked for, or the longest it holds)
    sctx = dense_split_context(key, vram, a.context, quant)
    small = model.get("small_gpu")
    ffn_gb = model.get("ffn_gb", 0.0) * scale
    # (an 8 GB card holds the rest of the default file; the rest of a larger one needs that much more)
    if sctx is None and ctx is None and small and vram >= small[0] + max(0.0, shift - (scale - 1) * model.get("ffn_gb", 0.0)):
        sctx = small[1]   # (an 8 GB card: 8K, the head partly on the CPU too)
    if sctx is not None and (ctx is None or sctx > ctx):
        ram = S.ram_gb() if ram is None else ram
        if ram + 0.5 < model.get("ram_min", 0):
            S.fail(f"{model['title']} on this {vram:.0f} GB GPU keeps part of its FFN in RAM (up to "
                   f"~{ffn_gb:.0f} GB, pinned): it needs {model['ram_min']} GB of RAM, and this PC has {ram:.0f} GB",
                   f"a PC with {model['ram_min']} GB of RAM or more, or a GPU that holds the file (24 GB or more)")
        S.ok(f"{model['title']}: this {vram:.0f} GB GPU holds a {sctx // 1024}K context with part of the FFN in RAM "
             + (f"(the engine computes those rows on the CPU: slower than all in VRAM - RTX 5090 capped to 12 / 16 GB: "
                f"~16 / ~27 / ~65 tok/s with the drafter at 8 / 12 / 16 GB, 20 GB and up all in VRAM ~130)"
                if key == "qwen38-27b" else "(the engine computes those rows on the CPU: slower than all in VRAM)"))
        if small and sctx == small[1] and vram < 9.0:
            S.warn(f"an {vram:.0f} GB GPU runs {model['title']} with ~0.2 GB to spare at 8K: keep other programs "
                   "(a browser, the desktop on another GPU if you can) off it")
        if sctx < a.context:
            S.warn(f"--context {a.context} is longer than this GPU holds: the config gets {sctx} (a larger GPU holds more)")
        return sctx
    if ctx is None:
        gb = (model.get("quant_gb") or {}).get(quant, ((model.get("gb_by_quant") or {}).get(quant, model["gb"]),))[0]
        least = model.get("gpu_min", 8)
        S.fail(f"{model['title']} needs a GPU with {least} GB or more: the {quant} file (~{gb:.0f} GB) runs "
               + (f"from VRAM, its FFN partly from RAM, and this GPU has {vram:.0f} GB (the GPU size a context needs "
                  f"all in VRAM: {table}; ~{ffn_gb:.0f} GB less with the FFN in RAM)" if model.get("ffn_gb") else
                  f"from VRAM, and this GPU has {vram:.0f} GB (the GPU size a context needs: {table}; less is not "
                  "measured)"),
               f"a GPU with {least} GB or more; on a smaller one, Qwen3.8-Flash-Next (--model qwen38) or "
               "Ornith-1.5-35B-A3B (--model ornith35) run from VRAM + RAM")
    S.ok(f"{model['title']}: the whole file in VRAM - this {vram:.0f} GB GPU holds a {ctx // 1024}K context "
         f"(the GPU size a context needs: {table})")
    n = dense_need(key, a.context, quant)
    S.warn(f"--context {a.context} " + (f"needs a ~{n:.0f} GB GPU" if n else "is longer than measured") +
           f": the config gets {ctx} (--context {ctx} says so; a larger GPU holds more)")
    return ctx


def cascade3_need(quant: str, ctx: int) -> float:
    """Nemotron-Labs Cascade-3-30B-A3B: the GPU size (GB, as the card reports it) the whole `quant` file and a `ctx`
    context need - the file, CASCADE3_ROOM_GB, and the FP16 KV cache of the 6 attention layers."""
    return CASCADE3_FILES[quant][1] / 1e9 + CASCADE3_ROOM_GB + ctx * CASCADE3_KV_BYTES / 1e9


def cascade3_gpu_check(quant: str, ctx: int, gpus) -> None:
    """Step 1 for Cascade-3: the engine keeps every expert in VRAM (no CPU lane for this model yet), so the GPU has to
    hold the whole file and the context - else setup stops here, before anything is downloaded or compiled, and names
    the smaller file when that one fits (+0.5 GB: a 24 GB card reports 23.6-24.0)."""
    vram = (gpus[0].get("vram_gb") or 0.0) if gpus else 0.0
    need = cascade3_need(quant, ctx)
    if vram + 0.5 >= need:
        S.ok(f"Nemotron-Labs Cascade-3-30B-A3B: the whole {quant} file in VRAM - this {vram:.0f} GB GPU holds it and a "
             f"{ctx:,}-token context (~{need:.1f} GB)")
        return
    smaller = [q for q in CASCADE3_FILES if q != quant and vram + 0.5 >= cascade3_need(q, ctx)]
    S.fail(f"Nemotron-Labs Cascade-3-30B-A3B runs with the whole file in VRAM in this version (no CPU lane for its "
           f"experts yet): the {quant} file and a {ctx:,}-token context need ~{need:.1f} GB, and this GPU has "
           f"{vram:.0f} GB",
           (f"--quant {smaller[0]} (~{cascade3_need(smaller[0], ctx):.1f} GB) fits this GPU" if smaller else
            "a GPU with 24 GB or more (32 GB for --quant Q5_0); on a smaller one, Ornith-1.5-35B-A3B "
            "(--model ornith35) runs from VRAM + RAM"))


def pc_line(vram: float, ram: float, shared: bool) -> str:
    if shared:
        return f"this PC: {ram:.0f} GB shared memory (an APU: GPU and RAM in one)"
    return f"this PC: {vram:.0f} GB GPU + {ram:.0f} GB RAM" if vram else f"this PC: no GPU memory + {ram:.0f} GB RAM"


def choose_quant(a, key: str, gpus) -> str:
    """--quant when given; else the PC-size file for this PC (fit_quant), asked with it as the default (--yes takes it).
    DeepSeek V4 keeps unsloth's UD-Q2_K_XL (the default since v1.3.0) and only names zephel01's file that suits the PC;
    a file of this model already set up (its config there, --name not given) is kept and the better one named."""
    model = MODELS[key]
    if a.quant:
        if model.get("quant_gb") and a.quant not in model["quant_gb"]:
            S.fail(f"{model['title']} has no file {a.quant!r}", "one of: " + ", ".join(model["quant_gb"]))
        return a.quant
    vram, ram, shared = pc_memory(gpus, S.ram_gb())
    if model.get("picks"):
        # (a model all in VRAM: the default stays the tested file - a setup run again must not start another download -
        # and the file this GPU holds best is named)
        pick = dense_pick(key, vram) if not shared else None
        if pick and pick != model["quant"]:
            gb = model["quant_gb"][pick][0]
            S.say(f"  {pc_line(vram, ram, shared)} -> --quant {pick} (~{gb:.0f} GB) is the largest of "
                  f"{', '.join(model['picks'])} this GPU holds all in VRAM; the default stays {model['quant']} "
                  f"(every file of {model['repo']} runs: --quant names it)")
        return S.ask(f"  Quant ({model['quant']} or {pick})" if pick and pick != model["quant"] else
                     f"  Quant ({model['quant']})", [model["quant"], *([pick] if pick and pick != model["quant"] else [])],
                     model["quant"], a.yes)
    rec = fit_quant(key, vram, ram, shared)
    if rec is None:
        return model["quant"]
    variants = model["variants"]
    v = variants[rec["quant"]]
    why = "" if rec["fits"] else (f"  (less than every file here is made for: {rec['quant']}, the smallest, is for a "
                                  f"{v['vram']} GB GPU + {v['ram']} GB RAM - it runs, with more of it read from the SSD: "
                                  "slower)")
    note = ""
    if rec["extra"]:
        x = variants[rec["extra"]]
        note = (f"  ({x.get('title', model['title'])} fits this PC too: --quant {rec['extra']} - a bigger model, "
                "slower: more of it is read from the SSD)")
    others = f" (the others: {', '.join(rec['others'])})" if rec["others"] else ""
    if key == "v4":
        # (the default stays: a setup run again after `git pull` must not start another ~60-100 GB download)
        S.say(f"  {pc_line(vram, ram, shared)} -> zephel01's --quant {rec['quant']} is the file made for this size"
              f"{others}; the default stays {model['quant']} (unsloth's, the tested one)")
        if why:
            S.say(why)
        return S.ask(f"  Quant ({model['quant']} or {', '.join(variants)})", [model["quant"], *variants],
                     model["quant"], a.yes)
    have = [] if a.name else [q for q in variants if (ROOT / f"abyss-{model['prefix']}-{q.lower()}.json").exists()]
    default = rec["quant"]
    if have and default not in have:
        # (set up before: kept, so a setup run again after `git pull` does not start another download)
        default = model["quant"] if model["quant"] in have else have[-1]
        S.say(f"  {pc_line(vram, ram, shared)} -> --quant {rec['quant']}{others}; already set up here: {default} "
              f"(kept; --quant {rec['quant']} sets up the other)")
    else:
        S.say(f"  {pc_line(vram, ram, shared)} -> --quant {rec['quant']}{others}")
        if why:
            S.say(why)
    if note:
        S.say(note)
    return S.ask(f"  Quant ({', '.join(variants)})", list(variants), default, a.yes)


def side_file(a, repo: str, path: str, mdir: Path, what: str, known: tuple | None = None, rev: str | None = None) -> Path:
    """A file of the model's repo beside the GGUF (unsloth's MTP/ block, the mmproj): size and SHA-256 from Hugging
    Face's file list (or `known`, a pinned entry's (path, size, sha256) - downloaded at the pinned commit), checked
    after the download like the model's files.  A pinned one already in a plain mirror of its own or the source repo,
    or checked beside another quant or model in the data folder, is linked, not fetched again.  rev: the
    commit to fetch it at when the repo's own files are not pinned (Ternary Bonsai's mmproj).  Returns where it is."""
    if known:
        got = [known]
    else:
        folder, _, fname = path.rpartition("/")
        got = [f for f in quant_files(folder or "", repo, folder, fname) if f[0] == path]
    if not got:
        S.fail(f"{repo} has no {path}", "check the repo on https://huggingface.co/" + repo)
    _, size, sha = got[0]
    dst = mdir / path
    if known and not dst.exists():
        mirrors = [mdir.parent / path]
        if len(mdir.parents) > 2:
            mirrors.append(mdir.parents[2] / repo / path)   # a plain mirror of the source repo, not only the model's
        for src in mirrors:
            if src.is_file() and src.stat().st_size == size:
                link_file(src, dst)
                break
    if known and sha and not dst.exists() and len(mdir.parents) > 2:
        # the same pinned file set up before beside another quant or model (Loyal 6GB and both CHiPS files borrow one
        # NextN block) and checked there: linked, not fetched again
        for other in sorted(mdir.parents[2].glob(f"*/*/*/{path}")):
            if other.is_file() and other.stat().st_size == size and marked(other, sha):
                link_file(other, dst)
                break
    if not dst.exists() or dst.stat().st_size != size:
        S.say(f"  {what}: {path}, {size / 1e9:.2f} GB")
        if not a.download_model and S.ask("  Download it now?", ["y", "n"], "n", a.yes) != "y":
            S.fail(f"{path} is not downloaded", "run again with --download-model, or put it into " + str(dst.parent))
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        free = shutil.disk_usage(dst.parent).free
        need = max(0, size - have)
        if need > free:
            S.fail(f"{dst.name} needs {need / 1e9:.2f} GB on disk {dst.parent}, "
                   f"{free / 1e9:.2f} GB is free", "free some space or use --data-dir on a larger disk")
        S.download(HF_FILE.replace("/main/", "/" + rev + "/").format(repo=repo, path=path) if rev else hf_file(repo, path),
                   dst, dst.name)
    if dst.stat().st_size != size or (sha and not verified(dst, sha)):
        S.fail(f"{dst.name} does not match Hugging Face's size / SHA-256", "delete it and run again")
    S.ok(f"{path} checked")
    return dst


def tq1_repack_name(src: Path) -> Path:
    """The PTQ1_0 copy of a TQ1_0 GGUF beside it (tools/tq1_repack.py's output): <stem>-PTQ1_0.gguf."""
    return src.with_name(src.stem + "-PTQ1_0.gguf")


def tq1_repack_step(src: Path) -> Path:
    """Loyal 6GB: its TQ1_0 tensors rewritten as PTQ1_0 once (the same ternary values; ~1.5 minutes, +0.19 GB), kept
    beside the downloaded file, which stays as it is (its SHA-256 is the repo's).  Made again when the source is newer."""
    dst = tq1_repack_name(src)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        S.ok(f"{dst.name} (the TQ1_0 tensors as PTQ1_0, already made)")
        return dst
    S.say(f"  rewriting {src.name}'s TQ1_0 tensors as PTQ1_0 (lossless, the form the engine reads; ~1-2 minutes) ...")
    S.run([sys.executable, ROOT / "tools" / "tq1_repack.py", "--gguf", src, "--out", dst], quiet=True)
    S.ok(f"{dst.name} written")
    return dst


def borrowed_mtp(a, repo: str, fname: str, mdir: Path, title: str) -> Path | None:
    """A draft block from another repo (MiMo-9B borrows Qwen3.5-9B's NextN block): into MTP/ beside the GGUF, where the
    engine takes it by itself (size and SHA-256 from Hugging Face's file list, checked like the model's files).  None,
    with a note, when the repo does not have it or cannot be read: the model then runs without it (n-gram drafts)."""
    dst = mdir / "MTP" / fname
    try:
        url = HF_TREE.format(repo=repo, folder="")
        req = urllib.request.Request(url, headers=S.hf_headers(url))
        items = json.load(urllib.request.urlopen(req, timeout=60))
        got = [(int(i["size"]), (i.get("lfs") or {}).get("oid", "")) for i in items
               if i.get("type") == "file" and i.get("path") == fname]
    except (OSError, ValueError):
        got = []
    if not got:
        if dst.exists():
            S.ok(f"draft block: {dst} (already here; {repo} cannot be read now)")
            return dst
        S.ok(f"draft block: not available ({repo}/{fname} cannot be read) - {title} runs without it "
             "(n-gram drafts only: ~20-25% slower decode); setup again fetches it once it is there")
        return None
    size, sha = got[0]
    if not dst.exists() or dst.stat().st_size != size:
        S.say(f"  the draft block: {repo}/{fname}, {size / 1e9:.2f} GB")
        if not a.download_model and S.ask("  Download it now?", ["y", "n"], "y", a.yes) != "y":
            S.ok(f"draft block: not downloaded - {title} runs without it (setup again asks)")
            return None
        dst.parent.mkdir(parents=True, exist_ok=True)
        S.download(hf_file(repo, fname), dst, dst.name)
    if dst.stat().st_size != size or (sha and not verified(dst, sha)):
        S.fail(f"{dst.name} does not match Hugging Face's size / SHA-256", "delete it and run again")
    S.ok(f"draft block: MTP/{fname} checked")
    return dst


def vocab_gguf(src: Path) -> Path:
    """A copy of a GGUF's header without its tensors (<stem>-vocab.gguf beside it, written again when the source is
    newer): what strata-vision's vocab-only load reads, for a file whose tensor types llama.cpp does not know (Ternary
    Bonsai's PTQ1_0 / Q2_0 - llama.cpp refuses the whole file)."""
    dst = src.with_name(src.stem + "-vocab.gguf")
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(src, "rb") as f:
        magic, ver, _, nkv = struct.unpack("<IIQQ", f.read(24))
        if magic != 0x46554747 or ver != 3:
            raise ValueError(f"{src.name}: not a GGUF v3 file")
        for _ in range(nkv):
            f.seek(struct.unpack("<Q", f.read(8))[0], 1)   # (the key)
            t = struct.unpack("<I", f.read(4))[0]
            et, n = (t, 1) if t != 9 else struct.unpack("<IQ", f.read(12))
            for _ in range(n):
                f.seek(struct.unpack("<Q", f.read(8))[0] if et == 8 else sizes[et], 1)
        kv_end = f.tell()
        f.seek(24)
        kv = f.read(kv_end - 24)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(struct.pack("<IIQQ", magic, ver, 0, nkv) + kv)
    tmp.replace(dst)
    return dst


# the stand-in text models strata-vision's vocab-only load opens for a model whose architecture the pinned llama.cpp
# does not know (VISION_VOCAB_ARCH[key] = (architecture, its keys)): the tokenizer as stored, under a known architecture
# of the model's width (mtmd checks it against the projector's) - DeepSeek V4.1 as a plain llama (1-D positions: the
# image rows in reading order), Hy4-flash as qwen2vl (M-RoPE, so mtmd lays the picture out as a grid; hy4v_ref.py's)
VISION_VOCAB_ARCH = {
    "dsv41": ("llama", {"context_length": 65536, "embedding_length": 5120, "block_count": 1,
                        "feed_forward_length": 5120, "attention.head_count": 40,
                        "attention.layer_norm_rms_epsilon": 1e-5}),
    "hy4": ("qwen2vl", {"context_length": 65536, "embedding_length": 3072, "block_count": 1,
                        "feed_forward_length": 3072, "attention.head_count": 24,
                        "attention.layer_norm_rms_epsilon": 1e-5, "rope.dimension_sections": [12, 10, 10, 0]}),
    # NemoChonk-Nano as a plain llama of its width (1-D positions; the pinned llama.cpp does not know arch nemochonk)
    "nemochonk": ("llama", {"context_length": 65536, "embedding_length": 3072, "block_count": 1,
                            "feed_forward_length": 3072, "attention.head_count": 16,
                            "attention.layer_norm_rms_epsilon": 1e-5}),
    "nemochonk-flash": ("llama", {"context_length": 65536, "embedding_length": 5632, "block_count": 1,
                                  "feed_forward_length": 5632, "attention.head_count": 32,
                                  "attention.layer_norm_rms_epsilon": 1e-5}),
    # Muse-Glimmer-1.5: the pinned llama.cpp knows the architecture but not the file's pre-tokenizer ("inkling2")
    "muse": ("llama", {"context_length": 65536, "embedding_length": 6656, "block_count": 1,
                       "feed_forward_length": 6656, "attention.head_count": 32,
                       "attention.layer_norm_rms_epsilon": 1e-5}),
}


def vision_vocab_gguf(src: Path, which: str, dst: Path | None = None) -> Path:
    """A vocab-only GGUF for strata-vision (<stem>-vision-vocab.gguf beside src unless dst; written again when the source
    is newer): src's tokenizer.* keys as stored (the pre-tokenizer named "default": strata-vision tokenizes only its
    media marker, the server tokenizes prompts itself) under VISION_VOCAB_ARCH[which] - the pinned llama.cpp does not
    know deepseek41 / hy_v4_flash and refuses a vocab-only load of their files."""
    arch, keys = VISION_VOCAB_ARCH[which]
    dst = dst or src.with_name(src.stem + "-vision-vocab.gguf")
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def s_(v: str) -> bytes:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv_(k: str, v) -> bytes:
        if isinstance(v, str):
            return s_(k) + struct.pack("<I", 8) + s_(v)
        if isinstance(v, float):
            return s_(k) + struct.pack("<If", 6, v)
        if isinstance(v, list):
            return s_(k) + struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
        return s_(k) + struct.pack("<II", 4, v)

    out = [kv_("general.architecture", arch), kv_("general.name", "vocabulary for strata-vision")]
    out += [kv_(f"{arch}.{k}", v) for k, v in keys.items()]
    with open(src, "rb") as f:
        magic, ver, _, nkv = struct.unpack("<IIQQ", f.read(24))
        if magic != 0x46554747 or ver != 3:
            raise ValueError(f"{src.name}: not a GGUF v3 file")
        for _ in range(nkv):
            at = f.tell()
            key = f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
            t = struct.unpack("<I", f.read(4))[0]
            et, n = (t, 1) if t != 9 else struct.unpack("<IQ", f.read(12))
            for _ in range(n):
                f.seek(struct.unpack("<Q", f.read(8))[0] if et == 8 else sizes[et], 1)
            if key == "tokenizer.ggml.pre":
                out.append(kv_(key, "default"))
            elif key.startswith("tokenizer."):
                end = f.tell()
                f.seek(at)
                out.append(f.read(end - at))
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(struct.pack("<IIQQ", magic, ver, 0, len(out)) + b"".join(out))
    tmp.replace(dst)
    return dst


def vision_27b_step(a, repo: str, mdir: Path, gguf: Path, cfg: Path, gpus, backend: str, resident: bool = False,
                    mmproj_file: tuple | None = None, rev: str | None = None, vocab: bool = False) -> None:
    """Qwen3.8-27B reads images: unsloth's mmproj-F16.gguf (0.93 GB) and strata-vision (llama.cpp's image library,
    built once like ./abyss.sh's for GLM-5.3-Flash) - asked, default yes; the config's "vision" entry names them (the
    encoder reads only the vocabulary of the model's GGUF).  --no-vision, or an AMD GPU (text only for now), skips it.
    mmproj_file: a derivative's own encoder file, (path, size, sha256) at the repo's pinned commit (OrcaCyber-Nano,
    Qwen3.8-27B-Uncensored-Cyber) or at `rev` (Ternary Bonsai); vocab: the encoder reads the vocabulary from a copy of
    the GGUF's header (vocab_gguf: Ternary Bonsai's tensor types are not llama.cpp's)."""
    S.step(9, "images (the vision encoder)")
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    if getattr(a, "no_vision", False):
        S.ok("skipped (--no-vision): the model reads text only")
        return
    if backend != "cuda":
        S.ok("images: NVIDIA only for now - the model reads text only")
        return
    import abyss as M   # noqa: E402  (its vision build: llama.cpp's mtmd with tools/vision)
    if getattr(a, "_prebuilt", False) and not M.VEXE.exists():
        S.ok("images: not with the prebuilt engine yet (the vision encoder is compiled: the CUDA toolkit) - the model "
             "reads text only")
        return
    if conf.get("vision") and Path(conf["vision"].get("exe", "")).exists() and Path(conf["vision"].get("mmproj", "")).exists():
        S.ok(f"images: {conf['vision']['mmproj']} (already set up)")
        return
    if S.ask("  Set up images (the vision encoder: a 0.93 GB download and a 10-20 minute build, once)?", ["y", "n"], "y",
             a.yes) != "y":
        S.ok("images: not set up - the model reads text only (setup again asks)")
        return
    mmproj = side_file(a, repo, mmproj_file[0] if mmproj_file else DENSE27_MMPROJ, mdir, "the image encoder's weights",
                       mmproj_file, rev)
    nvcc = a.nvcc or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    pc = {"archs": cuda_archs(a.arch, gpus).split(";"), "nvcc": nvcc, "backend": backend}
    src = S.source_hash(("tools/vision",))
    vmeta = M.read_json(M.VSTAMP)
    if not (M.VEXE.exists() and vmeta.get("src") == src and set(pc["archs"]) <= set(vmeta.get("archs", []))):
        if not M.compile_vision(pc, {}, S.get_llama_cpp(S.llama_cpp_reasons(gpu_engine=False, images=True)), src):
            S.warn("the vision encoder did not compile (the reason is above): the model reads text only - setup again "
                   "tries again")
            return
    # (the dense model has no expert cache to lend the encoder: on a GPU with ~1.5 GB to spare beside the model and its
    # context the encoder stays resident there (~1 GB), else it runs on the CPU)
    conf["vision"] = {"exe": str(M.VEXE), "mmproj": str(mmproj), "model": str(vocab_gguf(gguf) if vocab else gguf),
                      **({"gpu": True, "resident": True} if resident else {"gpu": False})}
    cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
    S.ok(f"images: {M.VEXE} with {mmproj.name} ({cfg.name})")


def vision_ink_step(a, data: Path, gguf: Path, cfg: Path, gpus, backend: str, pin: dict | None = None,
                    prep: str = "inkling2v") -> None:
    """(pin=QWEN4_MMPROJ, prep="qwen3vl_merger": Qwen4-35B-A3B and its derivatives, unsloth's mmproj-BF16.gguf, 0.90 GB,
    the same way; pin=LING33_MMPROJ, prep="ling3vl": Ling-3.3-flash.)  Inkling 2 Mini reads images: ggml-org's mmproj-Inkling-2-Mini-BF16.gguf (0.64 GB, at the pinned commit, size and
    SHA-256 checked) and abyss-vision's inkling2v encoder (compiled with the engine) - asked, default yes.  The file goes
    to <data>/models/ggml-org/Inkling-2-Mini-GGUF/ once, for every quant.  The encoder starts while a request's pictures
    are encoded, in GPU memory the model lends it, as Ling-3.2-air's does.  --no-vision, an AMD GPU, more than one GPU
    or a prebuilt engine without abyss-vision skip it."""
    S.step(9, "images (the vision encoder)")
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    if getattr(a, "no_vision", False):
        S.ok("skipped (--no-vision): the model reads text only")
        return
    if backend != "cuda" or len(gpus or []) > 1:
        S.ok("images: one NVIDIA GPU only for now - the model reads text only")
        return
    exe = Path(conf["exe"]).with_name("abyss-vision" + (".exe" if WIN else ""))
    if not exe.exists():
        S.ok("images: this engine has no abyss-vision (the prebuilt engine does not carry it yet) - the model reads "
             "text only")
        return
    if conf.get("vision") and Path(conf["vision"].get("mmproj", "")).exists():
        S.ok(f"images: {conf['vision']['mmproj']} (already set up)")
        return
    pin = pin or INK2M_MMPROJ
    fname, size, sha = pin["file"]
    dst = data / "models" / pin["repo"] / fname
    if not (dst.exists() and dst.stat().st_size == size):
        if S.ask(f"  Set up images (the vision encoder's weights: a {size / 1e9:.2f} GB download, once)?", ["y", "n"],
                 "y", a.yes) != "y":
            S.ok("images: not set up - the model reads text only (setup again asks)")
            return
        if not a.download_model and S.ask("  Download it now?", ["y", "n"], "y", a.yes) != "y":
            S.ok("images: not downloaded - the model reads text only (setup again asks)")
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        S.download(live_url(HF_FILE.replace("/main/", "/" + pin["revision"] + "/").format(repo=pin["repo"], path=fname),
                            sha), dst, fname)
    if dst.stat().st_size != size or not verified(dst, sha):
        S.fail(f"{dst.name} does not match Hugging Face's size / SHA-256", "delete it and run again")
    conf["vision"] = {"exe": str(exe), "mmproj": str(dst), "model": str(gguf), "gpu": True, "prep": prep}
    cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
    S.ok(f"images: {exe.name} with {dst.name} ({cfg.name})")


def vision_ling_step(a, repo: str, mdir: Path, gguf: Path, cfg: Path, backend: str) -> None:
    """Ling-3.2-air reads images: bartowski's mmproj-Ling-3.2-air-f16.gguf (0.87 GB) and abyss-vision, Abyss's own
    encoder (src/vision/abyss_vision.cu, compiled with the engine - no llama.cpp) - asked, default yes.  The encoder
    starts while a request's pictures are encoded, in GPU memory the model lends it (the expert cache's tail), as
    GLM-5.3-Flash's does.  --no-vision, an AMD GPU (untested) or a prebuilt engine without abyss-vision skip it."""
    S.step(9, "images (the vision encoder)")
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    if getattr(a, "no_vision", False):
        S.ok("skipped (--no-vision): the model reads text only")
        return
    if backend != "cuda":
        S.ok("images: NVIDIA only for now - the model reads text only")
        return
    exe = Path(conf["exe"]).with_name("abyss-vision" + (".exe" if WIN else ""))
    if not exe.exists():
        S.ok("images: this engine has no abyss-vision (the prebuilt engine does not carry it yet) - the model reads "
             "text only")
        return
    if conf.get("vision") and Path(conf["vision"].get("mmproj", "")).exists():
        S.ok(f"images: {conf['vision']['mmproj']} (already set up)")
        return
    if S.ask("  Set up images (the vision encoder's weights: a 0.87 GB download, once)?", ["y", "n"], "y", a.yes) != "y":
        S.ok("images: not set up - the model reads text only (setup again asks)")
        return
    mmproj = side_file(a, repo, LING32_MMPROJ, mdir, "the image encoder's weights")
    conf["vision"] = {"exe": str(exe), "mmproj": str(mmproj), "model": str(gguf), "gpu": True, "prep": "ling3vl"}
    cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
    S.ok(f"images: {exe.name} with {mmproj.name} ({cfg.name})")


def vision_sv_step(a, data: Path, gguf: Path, pack: Path, cfg: Path, gpus, backend: str, pin: dict, which: str,
                   title: str, extra: dict | None = None, resident: bool | None = None) -> None:
    """A model whose architecture the pinned llama.cpp does not know reads images through strata-vision (DeepSeek V4.1:
    pin = DS41_MMPROJ[...], which = "dsv41"; Hy4-flash: HY4_MMPROJ, "hy4"; NemoChonk-Nano: NEMOCHONK_MMPROJ,
    "nemochonk") - asked, default yes.  Gemma 4 26B-A4B too
    (GEMMA4_MMPROJ, "gemma4"): the pinned llama.cpp knows its architecture, so the encoder reads the vocabulary from the
    model's own GGUF (which not in VISION_VOCAB_ARCH: no vision-vocab.gguf).  The pinned mmproj
    goes to <data>/models/<its repo>/ once (size and SHA-256 checked), strata-vision is built once (llama.cpp's mtmd with
    tools/vision's towers), and the encoder reads the vocabulary from <pack>/vision-vocab.gguf (vision_vocab_gguf: the
    model's tokenizer under an architecture llama.cpp knows).  The encoder starts when a picture arrives, in GPU memory
    the engine lends it from its expert cache.  DeepSeek V4.1 also needs the pack's exp_probs_b_vl.f32 (the image rows'
    router bias).  --no-vision, an AMD GPU, more than one GPU or the prebuilt engine skip it.
    resident (Muse-Glimmer-1.5-30B, MUSE_MMPROJ, "muse": a dense model has no expert cache to lend): True - the encoder
    stays loaded on the GPU beside the model ("resident"); False - it runs on the CPU ("gpu": false)."""
    S.step(9, "images (the vision encoder)")
    conf = json.loads(cfg.read_text(encoding="utf-8"))
    if getattr(a, "no_vision", False):
        S.ok("skipped (--no-vision): the model reads text only")
        return
    if backend != "cuda" or len(gpus or []) > 1:
        S.ok("images: one NVIDIA GPU only for now - the model reads text only")
        return
    if which == "dsv41" and not (pack / "exp_probs_b_vl.f32").exists():
        S.ok(f"images: {title}'s GGUF has no exp_probs_b_vl (the image rows' router bias) - the model reads text only")
        return
    import abyss as M   # noqa: E402  (its vision build: llama.cpp's mtmd with tools/vision)
    if getattr(a, "_prebuilt", False) and not M.VEXE.exists():
        S.ok("images: not with the prebuilt engine yet (the vision encoder is compiled: the CUDA toolkit) - the model "
             "reads text only")
        return
    vision = conf.get("vision") or {}
    encoder_ready = bool(vision and vision.get("exe") and vision.get("mmproj")
                         and Path(vision["exe"]).exists() and Path(vision["mmproj"]).exists())
    vision_model = Path(vision.get("model") or "")
    if encoder_ready and vision.get("model") and vision_model.exists():
        S.ok(f"images: {vision['mmproj']} (already set up)")
        return
    expected_vocab = pack / "vision-vocab.gguf" if which in VISION_VOCAB_ARCH else gguf
    if encoder_ready and vision_model == expected_vocab:
        vocab = vision_vocab_gguf(gguf, which, expected_vocab) if which in VISION_VOCAB_ARCH else gguf
        conf["vision"] = {**vision, "model": str(vocab)}
        cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
        S.ok(f"images: {vision['mmproj']} (vocabulary refreshed for {pack.name})")
        return
    fname, size, sha = pin["file"]
    dst = data / "models" / pin["repo"] / fname
    if S.ask(f"  Set up images (the vision encoder: a {size / 1e9:.2f} GB download and a 10-20 minute build, once)?",
             ["y", "n"], "y", a.yes) != "y":
        S.ok("images: not set up - the model reads text only (setup again asks)")
        return
    if not (dst.exists() and dst.stat().st_size == size):
        if not a.download_model and S.ask("  Download it now?", ["y", "n"], "y", a.yes) != "y":
            S.ok("images: not downloaded - the model reads text only (setup again asks)")
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        S.download(live_url(HF_FILE.replace("/main/", "/" + pin["revision"] + "/").format(repo=pin["repo"], path=fname),
                            sha), dst, fname)
    if dst.stat().st_size != size or not verified(dst, sha):
        S.fail(f"{dst.name} does not match Hugging Face's size / SHA-256", "delete it and run again")
    nvcc = a.nvcc or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    pc = {"archs": cuda_archs(a.arch, gpus).split(";"), "nvcc": nvcc, "backend": backend}
    src = S.source_hash(("tools/vision",))
    vmeta = M.read_json(M.VSTAMP)
    if not (M.VEXE.exists() and vmeta.get("src") == src and set(pc["archs"]) <= set(vmeta.get("archs", []))):
        if not M.compile_vision(pc, {}, S.get_llama_cpp(S.llama_cpp_reasons(gpu_engine=False, images=True)), src):
            S.warn("the vision encoder did not compile (the reason is above): the model reads text only - setup again "
                   "tries again")
            return
    vocab = vision_vocab_gguf(gguf, which, pack / "vision-vocab.gguf") if which in VISION_VOCAB_ARCH else gguf
    where = {} if resident is None else {"resident": True} if resident else {"gpu": False}
    conf["vision"] = {"exe": str(M.VEXE), "mmproj": str(dst), "model": str(vocab), "gpu": True, **(extra or {}), **where}
    cfg.write_text(json.dumps(conf, indent=1) + "\n", encoding="utf-8")
    S.ok(f"images: {M.VEXE} with {dst.name} ({cfg.name})" +
         ("" if resident is None else " - the encoder stays on the GPU beside the model" if resident else
          " - the encoder runs on the CPU (this GPU has no room for it beside the model: a picture takes longer)"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Set up DeepSeek V4 Flash / V4.1 Flash 1017 on Abyss")
    ap.add_argument("--model", choices=tuple(MODELS), default="v4", help="v4: DeepSeek V4 Flash 0731 (unsloth's GGUF, "
                    "the default); v41: DeepSeek V4.1 Flash 1017 (zephel01's LDLQ GGUF for a 32 GB GPU + 96 GB RAM, BETA; every V4.1 key reads images too on NVIDIA); "
                    "ornith: Ornith-1.5-122B, ornith35: Ornith-1.5-35B-A3B (the official Q4_K_M, for an 8-16 GB GPU; images too on NVIDIA), minicpmo55: MiniCPM-o 5.5 (OpenBMB, 35B-A3B; text and tools only), cyber-tiel-35b: Cyber-Tiel-Coder-35B-A3B (peculiar-ragdoll's security / coding fine-tune of Ornith-35B: its UD-Q4_K_XL, a 24-32 GB GPU, or a 12-16 GB GPU + 32 GB RAM, or UD-IQ3_XXS for a 16 GB GPU; images too on NVIDIA), qwen4-35b: Qwen4-35B-A3B (BETA, images too on NVIDIA: unsloth's UD-Q4_K_XL, all in VRAM on a 32 GB GPU (~25 GB), on smaller GPUs the rest of the experts in RAM, or UD-IQ2_XXS, ~12 GB, for a 16 GB GPU; the n-gram table read from the SSD, not VRAM), qwen4-35b-ggml: the same, ggml-org's Q4_K_M (or Q8_0), dark-frost-35b: Dark-Frost-35B (Blackfrost-AI's Qwen4-35B-A3B derivative, experimental: its UD-IQ4_XS, a 32 GB GPU; agree to the repo's terms on Hugging Face first), langcohesive-35b: Qwen4-35B-A3B-LangCohesive-v3.7 (pentacoxian-dev's: its Q4_K_M-Pro, a 32 GB GPU), qwen4-35b-gsq: Qwen4-35B-A3B, ISTA-DASLab's GSQ-RCO IQ3_XXS (a 24 GB GPU; IQ2_S for a 20 GB GPU, or IQ3_S; MTP drafts), qwen4-35b-ja: Qwen4-35B-A3B-ja-clean (skillbridge's fine-tune for answers that stay in Japanese, over unsloth's UD-Q4_K_XL, or UD-IQ2_XXS for a 16 GB GPU; MTP drafts, images too on NVIDIA), agnes31-flash: Agnes-3.1-Flash (Agnes-AI, Qwen4-35B-A3B's architecture, 48 layers; Numaro's Q4_K_M for a 32 GB GPU, IQ3_S for 24 GB, IQ2_XXS for 16 GB; images too), agnes31-flash-abl: the same model abliterated (genomechan's GSQ-RCO: Q4_K_XL for a 32 GB GPU, Q3_K_XL for 24 GB, IQ2_S for 16 GB; images too), qwen4-35b-unc: Qwen4-35B-A3B Uncensored (AtomicChat's, refusals edited out by its maker: its AD-IQ4_XS, a 32 GB GPU (~26 GB), or AD-IQ3_S for a 24 GB GPU, AD-IQ2_XXS for a 16-20 GB GPU, AD-Q4_K_M for a 32 GB GPU; the Repair LoRA merged, MTP drafts, images too on NVIDIA), laguna: Laguna-S-2.1 (unsloth's UD-IQ4_XS, a 16-32 GB GPU + 64 GB RAM), inkling2mini: Inkling 2 Mini (unsloth's UD-Q4_K_XL, a 12-32 GB GPU + 32 GB RAM, or UD-IQ3_XXS for an 8-16 GB GPU; images too), inkling2mini-abl: the same abliterated (orcarouter's Mix-16G, a 16-24 GB GPU; images too), inkling2mini-3d: the same fine-tuned for Three.js scenes (ccore's Q4_K_M, a 24-32 GB GPU, or a 12-16 GB GPU + 32 GB RAM; images too), inkling2mini-gsq: the same, ISTA-DASLab's GSQ-RCO IQ3_S (a 12-16 GB GPU; images too), inkling2mini-unc: the same uncensored (AtomicChat's AD-Q4_K, a 24-32 GB GPU, or a 12-16 GB GPU + 32 GB RAM; images too), inkling2mini-cyber: the same fine-tuned for security work (sergiogmn's IQ4_NL, the same GPUs, or AP-Q3_K_XL for a 16 GB GPU, Q6_K / Q8_0 for a 32 GB GPU; images too), inkling2mini-unbound: the same with refusals removed (nokeepai's Unbound v3.1 Q5_K_M, a 24-32 GB GPU, or a 12-16 GB GPU + 32 GB RAM, or Q4_K_M; images too), inkling2mini-huihui: the same abliterated by huihui-ai (ggml-org's IQ4_NL with its edit, the same GPUs; images too), inkling2mini-huihui-gsq: the same over ISTA-DASLab's GSQ-RCO IQ3_S (a 12-16 GB GPU; images too), inkling2mini-ora: the same, Ora Computing's 2.6bpw or 2.4bpw (an 8-12 GB GPU; images too), inkling2mini-jp: huihui-ai's abliterated one tuned for Japanese by Aikimi (a test version: its UD-Q4_K_XL, a 24-32 GB GPU, or a 12-16 GB GPU + 32 GB RAM, or UD-Q3_K_XL for a 16 GB GPU; images too), inkling2mini-dsflash: the same fine-tuned on DeepSeek V4.1 Flash's reasoning (Jackrong's Q4_K_M, a 24-32 GB GPU, or a 12-16 GB GPU + 32 GB RAM, or Q6_K for a 32 GB GPU; images too), inkling2small: Inkling 2 Small (peasantsmith's IQ2_XXS-mix, a 32 GB GPU + 96-128 GB RAM, the rest from the SSD; NVIDIA only, text only), ling32air: Ling-3.2-air (bartowski's Q4_K_M, a 24-32 GB GPU + 64-96 GB RAM, or IQ3_XS for a 24 GB GPU + 64 GB RAM; BETA, images too), qwen38-27b: Qwen3.8-27B (unsloth's UD-Q4_K_XL, an 8 GB+ GPU, the FFN partly in RAM under 20 GB), orcacyber-nano: OrcaCyber-Nano-1.0 (orcarouter's Qwen3.8-27B for security work: its Mix-13G, an 8 GB+ GPU as qwen38-27b; images too), orcasaq2-cyber-unc: OrcaSAQ-2-Cyber-27B-Uncensored (orcarouter's Qwen3.8-27B, refusals removed by its maker: its 15.7 GB file, an 8 GB+ GPU as qwen38-27b; text only), qwen38-27b-cyber: Qwen3.8-27B-Uncensored-Cyber (philbert440's Qwen3.8-27B, refusals removed by its maker: its Q4_K_M, an 8 GB+ GPU as qwen38-27b, or Q8_0; images too), bonsai27b: Ternary Bonsai 2.5 27B (prism-ml's PTQ1_0, an 8 GB+ GPU, BETA; images too), loyal6gb: Loyal 6GB (LoyalAI's ternary Qwen3.8-27B, an 8 GB+ GPU, text only, BETA), loyal6gb-chips: the same with refusals reduced (Kujirachan's CHiPS-Abliterated preview: its same-size file, or Q8_0-edits; BETA), qwen35-9b-qsa: Qwen3.5-9B QSA (zephel01's Q4_K_M, an 11 GB+ GPU, text only), ornith-9b-qsa: Ornith-1.5-9B QSA (the same, text only), mimo-9b: MiMo-V2.6-Distill-Qwen-9B (bartowski's Q4_K_M, an 11 GB+ GPU, text only), mimo-9b-qsa: the same with a QSA indexer (zephel01's), cyber-ornith-9b: Cyber-Ornith-1.5-9B-OBLITERATED (mradermacher's i1-Q4_K_M, an 11 GB+ GPU, text only), sensenova-loop-9b: SenseNova-Loop-9B (guideboardlabs' Q4_K_M, a 10 GB+ GPU; images too on NVIDIA), qwen35: Qwen3.5-122B-A10B (zephel01's IQ3_XXS for a 16 GB GPU + 64 GB RAM; images too on NVIDIA), memt-flash: MemT-1.0-Flash (native memory, BETA, NVIDIA only: zephel01's overlay over the v4 32G96G L97 shards, which it sets up too, a 32 GB GPU + 96 GB RAM), memt-nano: MemT-1.0-Nano (native memory, BETA, NVIDIA only: zephel01's Q4_K_M, an 8-32 GB GPU), hy4: Hy4-flash (BETA, NVIDIA only, images too: zephel01's 32G96G, a 32 GB GPU + 96 GB RAM), hy41: Hy4.1-flash (BETA, NVIDIA only, images too: Xylolabs' IQ2_M, a 32 GB GPU + 96 GB RAM), hy41-gsq: Hy4.1-flash GSQ-RCO (BETA, NVIDIA only, images too: ISTA-DASLab's four builds with their BF16 Engram table), hy41-abl: Hy4.1-flash abliterated (orcarouter, gated; BETA, NVIDIA only), xing41-flash: Xing4.1-Flash (BETA, NVIDIA only, text only: zephel01's own GGUFs, a size a PC), xing41: Xing4.1-Preview (BETA, NVIDIA only, text only: zephel01's 32G96G, a 32 GB GPU + 96 GB RAM), raon: Raon-1 mini (BETA, NVIDIA only, text only: KRAFTON's Q4_K_M, an 8-32 GB GPU), hymt3: Hy-MT3-30B-A3B (Tencent's translation model, BETA, NVIDIA only, text only: its Q4_K_M or Q8_0, an 8-32 GB GPU), giga4: GigaChat4-37B-A4B (BETA, NVIDIA only, text only, noncommercial use by individuals: ai-sage's Q4_K_M, an 8-32 GB GPU), ernie55: ERNIE-5.5-Flash-Preview (BETA, NVIDIA only, text only: Xylolabs' IQ2_XXS, a 24-32 GB GPU + 64 GB RAM; the prompt read a token at a time), gemma4: Gemma 4 26B-A4B (BETA, NVIDIA only, images too: unsloth's UD-Q4_K_XL, a 12-24 GB GPU + 32 GB RAM), muse-glimmer: Muse-Glimmer-1.5-30B (Meta's dense 30B; BETA, NVIDIA only, images too: unsloth's UD-Q4_K_XL, a 16-32 GB GPU + 32 GB RAM, or Q8_0), muse-glimmer-meta: the same, Meta's own INT4-Q4_K (its own image encoder and DFlash-2 drafter; Apache-2.0 and Meta's use policy), muse-glimmer-unc: the same uncensored (AtomicChat's, refusals edited out by its maker: its Q4_K_M, or IQ4_XS; images too), muse-glimmer-chips: the same with refusals reduced (Kujirachan's CHiPS-Abliterated UD-Q4_K_XL; images too), muse-glimmer-abl: the same abliterated (orcarouter's, refusals removed by its maker: its Mix-18G, or Mix-12G - long reasoning and math clearly weaker; gated - accept the terms first; images too), muse-glimmer-gsq: the same, ISTA-DASLab's GSQ-RCO IQ3_XXS (a 12-16 GB GPU; IQ2_XS, IQ2_S or IQ3_S; images too); muse-glimmer-ora: the same, Ora Computing's 3.1bpw (a 12-16 GB GPU; 2.5bpw; images too), muse-glimmer-huihui: the same abliterated by huihui-ai (unsloth's UD-Q4_K_XL with its edit, or Q8_0; images too), muse-glimmer-heretic: the same abliterated by synthetic0x (Heretic: Q4_K_M or IQ4_XS; images too), muse-glimmer-lucid: the same abliterated by mrfakename (Meta's INT4 file with the edit, or Q4_K_M; images too), llmjp42-8b: llm-jp-4.2-8b-thinking (LLM-jp's dense 8B for Japanese and English; BETA, NVIDIA only, text only: its makers' Q4_K_M or BF16); cascade3: Nemotron-Labs Cascade-3-30B-A3B (NVIDIA's Mamba-2 + MoE coder; BETA, NVIDIA only, text only, OpenMDW-1.1: zephel01's IQ4_NL, the whole file in VRAM on a 24-32 GB GPU, or Q4_0, or Q5_0 for a 32 GB GPU); "
                    "qwen38: Qwen3.8-Flash-Next (images too on NVIDIA), agnes31-pro: Agnes-3.1-Pro (the same architecture, 56 layers; images too on NVIDIA), glm: GLM-5.3-Flash (zephel01's GGUFs, --quant picks the PC size), "
                    "hydra: Hydra-1-Flash (Perplexity's RL fine-tune of GLM-5.3-Flash; zephel01's IQ2_XXS 32G96G), "
                    "nemochonk-nano: NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano; BETA, NVIDIA only, images too, a "
                    f"{NEMOCHONK_CONTEXT}-token context; Mistral 5 Ecosystem Open-Weight License; tested: "
                    "nemochonk-nano-ud, nemochonk-nano-lms and nemochonk-nano-ggml's MXFP4, the others load but are not "
                    "fully measured: AtomicChat's IQ2_XXS, all in VRAM "
                    "on a 32 GB GPU, or Q4_K_M, a 24-32 GB GPU + 64 GB RAM), nemochonk-nano-unc: the same uncensored "
                    "(AtomicChat's, refusals edited out by its maker: IQ2_XXS or Q4_K_M), nemochonk-nano-chips: the same with "
                    "refusals reduced (Kujirachan's: unsloth's UD-Q4_K_XL, or --quant UD-IQ2_XXS to UD-Q8_K_XL), nemochonk-nano-ggml: the same, "
                    "ggml-org's IQ2_M (a 32 GB GPU + 32 GB RAM; or MXFP4), nemochonk-nano-lms: the same, lmstudio-community's "
                    "MXFP4_MOE (a 24-32 GB GPU + 64 GB RAM), nemochonk-nano-ud: the same, unsloth's UD-Q4_K_XL (MXFP4 "
                    "experts, the rest Q8_0; a 24-32 GB GPU + 64 GB RAM - measured, the closest to the original), "
                    "nemochonk-nano-q6: the same, zephel01's Q6_K-MXFP4 (MXFP4 experts, the rest Q6_K; a 24-32 GB GPU + "
                    "64 GB RAM - the recommended file, ~10%% faster than nemochonk-nano-ud), nemochonk-nano-q4: the "
                    "same with the rest Q4_K (~6%% faster again, further from the original)")
    ap.add_argument("--quant", help="list: the quants --model takes (v41-1214-ud: every set of the repo, verified or "
                    "not), and nothing else is done; v4: a folder of " + REPO + " (default UD-Q2_K_XL, the tested one), or zephel01's 16G64G / 32G64G / 32G96G; v41: 132G "
                    "(default, speed) or 139G (quality); ornith: IQ3_XXS-B, 24G64G, 32G128G (Ornith-1.5-397B) or 16G64G (Ornith-1.5-397B on a 16 GB GPU); ornith35: Q4_K_M (default), Q5_K_M, Q6_K or Q8_0; minicpmo55: Q4_K_M (default), mix_q3gud_im or Q8_0; cyber-tiel-35b: UD-Q4_K_XL (default) or UD-IQ3_XXS; qwen4-35b: UD-Q4_K_XL (default) or UD-IQ2_XXS; agnes31-flash: Q4_K_M (default), IQ3_S, IQ2_XXS or Q4_K_M-zephel01; agnes31-flash-abl: Q4_K_XL (default), Q3_K_XL or IQ2_S; agnes31-pro: 67G (speed) or Q4_K_M (quality), by the PC's size; qwen4-35b-ggml: Q4_K_M (default) or Q8_0; dark-frost-35b: UD-IQ4_XS; langcohesive-35b: Q4_K_M-Pro; qwen4-35b-gsq: IQ3_XXS (default), IQ2_S or IQ3_S; laguna: UD-IQ4_XS; inkling2mini: UD-Q4_K_XL (default) or UD-IQ3_XXS; inkling2mini-abl: Mix-16G (default) or Mix-12G; inkling2mini-3d: Q4_K_M (default) or Q8_0; inkling2mini-gsq: IQ3_S; inkling2mini-unc: AD-Q4_K; inkling2mini-cyber: IQ4_NL (default), AP-Q3_K_XL, Q6_K or Q8_0; inkling2mini-unbound: Q5_K_M (default) or Q4_K_M; inkling2mini-huihui: IQ4_NL; inkling2mini-huihui-gsq: IQ3_S; inkling2mini-ora: 2.6bpw (default) or 2.4bpw; inkling2mini-jp: UD-Q4_K_XL (default) or UD-Q3_K_XL; inkling2mini-dsflash: Q4_K_M (default) or Q6_K; inkling2small: IQ2_XXS-mix; ling32air: Q4_K_M (default) or IQ3_XS; qwen38-27b: any file of unsloth/Qwen3.8-27B-GGUF (UD-IQ1_S .. UD-Q8_K_XL, Q4_0, Q4_1, Q8_0, BF16; default UD-Q4_K_XL); orcacyber-nano: Mix-13G (default) or Mix-15.7G; orcasaq2-cyber-unc: SAQ2; qwen38-27b-cyber: Q4_K_M (default) or Q8_0; cyber-ornith-9b: i1-Q4_K_M (default) or i1-Q6_K; bonsai27b: PTQ1_0 (default, with the MTP block) or Q2_0; loyal6gb: TQ1_0; loyal6gb-chips: TQ1_0 (default, every weight ternary) or Q8_0-edits; qwen35-9b-qsa / ornith-9b-qsa / mimo-9b / mimo-9b-qsa: Q4_K_M (default) or Q8_0; sensenova-loop-9b: Q4_K_M (default), Q3_K_M, Q4_0 or Q8_0; qwen38: 12G32G, 16G64G or 24G64G; glm: 32G96G or 32G128G; memt-flash: 32G96G; memt-nano: Q4_K_M; hy4: 32G96G; hy41: IQ2_M; hy41-gsq: IQ2_S (default), IQ2_XXS, Q2_K_XL or Q3_K_S; xing41-flash: 32G96G (speed) or 32G128G (quality), by the RAM; xing41: 32G96G; raon: Q4_K_M; hymt3: Q4_K_M (default) or Q8_0; giga4: Q4_K_M; ernie55: IQ2_XXS; gemma4: UD-Q4_K_XL (default), Q8_0 or any UD file of unsloth/gemma-4-26B-A4B-it-GGUF (UD-IQ2_XXS .. UD-Q8_K_XL); muse-glimmer: UD-Q4_K_XL (default) or Q8_0; muse-glimmer-meta: INT4-Q4_K; muse-glimmer-unc: Q4_K_M (default) or IQ4_XS; muse-glimmer-chips: UD-Q4_K_XL; muse-glimmer-abl: Mix-18G (default) or Mix-12G; muse-glimmer-gsq: IQ3_XXS (default), IQ2_XS, IQ2_S or IQ3_S; muse-glimmer-ora: 3.1bpw (default) or 2.5bpw; muse-glimmer-huihui: UD-Q4_K_XL (default) or Q8_0; muse-glimmer-heretic: Q4_K_M (default) or IQ4_XS; muse-glimmer-lucid: INT4-Q4_K (default) or Q4_K_M; llmjp42-8b: Q4_K_M (default) or BF16; cascade3: IQ4_NL (default), Q4_0 or Q5_0; nemochonk-nano / nemochonk-nano-unc: IQ2_XXS (default) or Q4_K_M; nemochonk-nano-ggml: IQ2_M (default) or MXFP4; nemochonk-nano-lms: MXFP4_MOE; nemochonk-nano-ud: UD-Q4_K_XL; nemochonk-nano-q6: Q6_K-MXFP4; nemochonk-nano-q4: Q4_K-MXFP4.  Without it, the PC-size file that suits this PC's VRAM + RAM is "
                    "proposed (and taken with --yes; a file set up before is kept); v4 keeps UD-Q2_K_XL and names the one that suits")
    ap.add_argument("--engram", choices=("iq4nl", "mxfp8"), help="(v41-1214-ista-gsq) the separate Engram table: "
                    "iq4nl (default, 110.6 GB) or mxfp8 (unsloth's lossless checkpoint table, 202.8 GB), for every quant")
    ap.add_argument("--name", help="the model's name in abyss-<name>.json / run-abyss-<name>.sh (default dsv4-<quant>, "
                                   "dsv41-<quant>)")
    ap.add_argument("--data-dir", default=str(ROOT.parent / "Abyss-data"), help="where the models go (default: Abyss-data beside Abyss)")
    ap.add_argument("--tools-dir", default=str(ROOT.parent / "Abyss-tools"), help="the tools folder (default: Abyss-tools beside Abyss)")
    ap.add_argument("--context", type=int, help="the context in tokens (default 65536; memt-flash / memt-nano: 16384; "
                    f"nemochonk-nano and its other files: {NEMOCHONK_CONTEXT}, and {NEMOCHONK_CONTEXT_MAX} is the most setup "
                    "writes for it in this version - the longest context the server was measured at)")
    ap.add_argument("--port", type=int, help="the server's port (default 8082; --rewrite-config keeps the config's)")
    ap.add_argument("--backend", choices=("cuda", "hip"), help="cuda (NVIDIA) or hip (AMD: RX 7900 XT / XTX, RX 9070 / "
                    "AI PRO R9700, Ryzen AI Max's Radeon 8060S; ROCm 7). Default: cuda when an NVIDIA GPU is there, else hip")
    ap.add_argument("--gpu", type=int, help="the GPU, as nvidia-smi numbers it (default: the one with the most VRAM)")
    ap.add_argument("--gpus", help="several GPUs for a layer split, as nvidia-smi numbers them (\"0,1\"; the first is "
                                   "the main card), or \"all\": every NVIDIA GPU (default: one GPU, --gpu)")
    ap.add_argument("--no-vision", action="store_true", help="qwen38-27b, orcacyber-nano, ling32air, ling33, inkling2mini (and its derivatives): skip the "
                    "image encoder (text only)")
    ap.add_argument("--arch", help="the CUDA architecture to compile for (default: the GPU's; 120a on RTX 50)")
    ap.add_argument("--nvcc", help="the CUDA compiler to build with (default: nvcc on PATH, else /usr/local/cuda); a V100 "
                                   "needs a CUDA 12 one, e.g. /usr/local/cuda-12.9/bin/nvcc")
    ap.add_argument("--prebuilt", action="store_true", help="download the prebuilt engine from the GitHub release "
                    "instead of compiling it (taken by itself when nvcc or the C++ compiler is missing; RTX 30 / 40 / "
                    "50, NVIDIA driver 580+, 610+ recommended)")
    ap.add_argument("--download-model", action="store_true", help="download the model without asking")
    ap.add_argument("--yes", action="store_true", help="the defaults for every question (the download still needs --download-model)")
    ap.add_argument("--rewrite-config", action="store_true", help="write abyss-<name>.json again")
    ap.add_argument("--dspark", action="store_true", help="(V4; V4.1 1214: Lucebox's 1214 drafter, 4.9 GB, BETA) download DeepSeek's DSpark drafter (6.9 GB) and turn it on in "
                    "the config: drafts checked a step at a time, ~+28%% on swe-bench tasks on an AI PRO R9700 (~6.5 GB "
                    "of VRAM; one GPU, DeepSeek V4 Flash 0731). Asked when the config is new")
    ap.add_argument("--no-dspark", action="store_true", help="turn the DSpark drafter off in the config (the file stays; "
                    "inkling2mini and its derivatives: its drafter, on when the file is on disk - STRATA_INK_DSPARK=0)")
    ap.add_argument("--uncensor", action="store_true", help="(DeepSeek V4.1 1017 / 1214) add the run-time refusal-direction "
                    "edit Abyss ships for that model (data/abl/, 82 KB) to the config: requests then run with it, a request "
                    "with \"uncensor\": false without it (docs/UNCENSOR.md)")
    ap.add_argument("--no-uncensor", action="store_true", help="take the refusal-direction edit out of the config again")
    ap.add_argument("--dflash", action="store_true", help="(qwen38) download the DFlash 2 drafter (0.65 GB) and turn it on "
                    "in the config instead of the MTP layer: faster code and lists, slower prose (docs/MANUAL.md, "
                    "Qwen3.8-Flash-Next); one GPU.  (cascade3) download its DFlash 2 drafter (0.57 GB, ~1.3 GB of VRAM) and "
                    "turn it on: faster code and JSON, the same output.  (qwen38-27b) set up its DFlash 2 drafter (1.14 GB) also where it does "
                    "not fit in VRAM beside the model (it is set up by default where it fits); orcacyber-nano: the same with its own "
                    "drafter (2.06 GB); qwen4-35b (and dark-frost-35b, langcohesive-35b): RadixArk's DFlash 2 drafter (0.79 GB, converted to a 0.42 GB GGUF), the same; "
                    "muse-glimmer: download the repo's DFlash 2 drafter (2.96 GB, ~3.1 GB of VRAM) and turn it on - 1.2-2.3x "
                    "the n-gram drafts' speed on an RTX 5090, the same output; muse-glimmer-meta / -unc / -chips / -abl: "
                    "the same with Meta's INT4 drafter (1.88 GB)")
    ap.add_argument("--no-dflash", action="store_true", help="turn the DFlash 2 drafter off in the config (the file stays); "
                    "qwen38-27b / orcacyber-nano / qwen4-35b: do not set it up; muse-glimmer (every key), cascade3: take it out of the config")
    ap.add_argument("--mtp", action="store_true", help="(qwen4-35b, dark-frost-35b, langcohesive-35b) the model file's own MTP block as the drafter "
                    "instead of DFlash 2 (STRATA_Q4X_MTP=1, nothing downloaded; the default for UD-IQ2_XXS, dark-frost-35b and agnes31-flash*): faster "
                    "Japanese and long-prompt answers, slower code than DFlash 2 at UD-Q4_K_XL (docs/MANUAL.md, Qwen4-35B-A3B)")
    ap.add_argument("--no-mtp", action="store_true", help="(qwen4-35b) take the MTP drafter out of the config (UD-IQ2_XXS: "
                    "DFlash 2 where it fits instead)")
    ap.add_argument("--no-repair", action="store_true", help="(qwen4-35b-unc) the GGUF as it is, without AtomicChat's "
                    "Repair LoRA merged into its output layer (the default merges it: the maker's v6 + Repair recipe)")
    ap.add_argument("--tools-only", action="store_true", help="only create / update the Abyss-tools folder")
    a = ap.parse_args()
    if a.dspark and a.no_dspark:
        ap.error("--dspark and --no-dspark together")
    if a.dflash and a.no_dflash:
        ap.error("--dflash and --no-dflash together")
    tools = Path(a.tools_dir).expanduser().resolve()
    if a.tools_only:
        make_tools(tools)
        return 0
    model = MODELS[a.model]
    if a.quant == "list":
        return quant_list(a.model)
    any_found = None   # (an "any_quant" entry: a set of the repo outside the tested ones, its files from the repo's list)
    if a.model == "cascade3" and a.quant and a.quant.upper() in ("Q8_0", "BF16"):
        ap.error(f"--model cascade3 --quant {a.quant}: not set up - the engine keeps every expert of this model in VRAM "
                 "(no CPU lane for it yet), and the repo's Q8_0 file (33.6 GB) does not fit a 32 GB GPU; the most "
                 "accurate file that does is --quant Q5_0 (22.6 GB)")
    if a.quant and model["quants"] and a.quant not in model["quants"]:
        if model.get("any_quant"):
            any_found = any_quant_files(a.model, a.quant, Path(a.data_dir).expanduser().resolve())
        if not any_found or not any_found["files"]:
            ap.error(f"--model {a.model} has the quants {', '.join(model['quants'])}" +
                     (f"; {model['repo']} has {', '.join(any_found['names'])} (--quant list)" if any_found else ""))
    try:
        engram_opt = engram_option(model, a.engram)
    except ValueError as e:
        ap.error(str(e))
    if a.dspark and a.model not in ("v4", *DSPARK_1214_KEYS):
        ap.error("--dspark: the DSpark drafter is set up for DeepSeek V4 and V4.1 1214 only (V4.1 1017: docs/deepseek41/README.md)")
    if (a.dflash or a.no_dflash) and a.model not in ("qwen38", "agnes31-pro", "qwen38-27b", "orcacyber-nano", "cascade3") + QWEN4_KEYS + MUSE_KEYS:
        ap.error("--dflash: the DFlash 2 drafters are Qwen3.8-Flash-Next's, Agnes-3.1-Pro's, Qwen3.8-27B's, OrcaCyber-Nano's, "
                 "Qwen4-35B-A3B's and Muse-Glimmer-1.5-30B's (--model qwen38 / agnes31-pro / qwen38-27b / orcacyber-nano / qwen4-35b "
                 "and its derivatives / muse-glimmer and its other makers' files)")
    if a.mtp and a.no_mtp:
        ap.error("--mtp and --no-mtp together")
    if a.no_repair and not model.get("repair_lora"):
        ap.error("--no-repair: the Repair LoRA is qwen4-35b-unc's (AtomicChat's)")
    if (a.mtp or a.no_mtp) and a.model not in QWEN4_KEYS:
        ap.error("--mtp: Qwen4-35B-A3B's MTP block (--model qwen4-35b / dark-frost-35b / langcohesive-35b / agnes31-flash / agnes31-flash-abl)")
    if a.mtp and a.dflash:
        ap.error("--mtp and --dflash together: the engine runs one drafter")
    data = Path(a.data_dir).expanduser().resolve()

    S.step(1, "the PC")
    gpu = S.gpu_info(a.gpu) if a.backend != "hip" else None
    backend = a.backend or ("cuda" if gpu is not None else "hip" if S.amd_gpus() else None)
    if backend is None:
        S.fail("no NVIDIA or supported AMD GPU found", "Abyss runs on NVIDIA GPUs (CUDA), or AMD ones with --backend hip")
    if model.get("nvidia_only") and backend != "cuda":
        # (MemT's memory / Hy4's kernels build for HIP but have not run there: stopped before ROCm or the engine is touched)
        S.fail(model.get("nvidia_why") or
               f"{model['title']}'s native memory runs on NVIDIA GPUs only in this version (CUDA; on AMD it is untested)",
               "an NVIDIA GPU (RTX 30 / 40 / 50); on AMD, DeepSeek V4 Flash 0731 (--model v4 --quant 32G96G) or "
               "Ornith-1.5-35B-A3B (--model ornith35) run" + ("" if a.model in (*HY4_KEYS, *XING41_KEYS, "raon", "hymt3", "giga4", "ernie55", "gemma4", *MUSE_KEYS, "llmjp42-8b", "cascade3", *NEMOCHONK_KEYS, *NEMOCHONK_FLASH_KEYS, *GLM54_KEYS, "ling33") else " without the memory"))
    hip_extra = None
    if backend == "hip":
        gpus, hip_extra = hip_engine(a)
        S.ok(f"RAM {S.ram_gb():.0f} GB")
    if backend == "cuda" and gpu is None:
        S.fail("no NVIDIA GPU found (nvidia-smi)", "with an AMD GPU: --backend hip")
    gpus = [gpu] if backend == "cuda" else gpus
    if a.gpus and backend == "cuda":
        found = {g["index"]: g for g in S.gpus()}
        want = sorted(found) if a.gpus.strip() == "all" else [int(x) for x in a.gpus.split(",") if x.strip()]
        missing = [i for i in want if i not in found]
        if missing:
            S.fail(f"there is no GPU {missing[0]}: " + ", ".join(f"{i} = {g['name']}" for i, g in found.items()))
        gpus = [found[i] for i in want]
    for g in gpus if backend == "cuda" else []:
        S.ok(f"GPU {g['index']}: {g['name']}, {g['vram_gb']:.0f} GB, compute capability {g['arch']}")
    if model.get("nvidia_only") and len(gpus) > 1:
        S.fail(f"{model['title']} runs on one GPU ({model.get('one_gpu_why', 'a layer split is off for MemT')})",
               "set it up without --gpus (--gpu picks the card)")
    a._prebuilt = backend == "cuda" and use_prebuilt(a, gpus)
    if backend == "cuda" and len(gpus) == 1 and gpu.get("count", 1) > 1:
        S.say(f"  ({gpu['count']} NVIDIA GPUs here: --gpus all (or --gpus 0,1) splits the layers across them)")
    # a model that runs all in VRAM (Qwen3.8-27B): one GPU that holds it, and the context it holds - checked first
    # (no --context: 64K, MemT 16K - the context its numbers were measured at)
    a.context = a.context or (gemma4_context((gpus[0].get("vram_gb") or 0.0) if gpus else 0.0) if a.model == "gemma4"
                              else model.get("context", 65536))
    if a.model in (*NEMOCHONK_KEYS, *NEMOCHONK_FLASH_KEYS) and a.context > NEMOCHONK_CONTEXT_MAX:
        S.warn(f"--context {a.context}: {model['title']} is set up for up to {NEMOCHONK_CONTEXT_MAX} tokens in this version "
               f"(the context the server was measured at; longer ones are not measured): {NEMOCHONK_CONTEXT_MAX} it is")
        a.context = NEMOCHONK_CONTEXT_MAX
    ctx = a.context
    # the quant: --quant, else the PC-size file that suits this PC's VRAM + RAM (choose_quant)
    quant = choose_quant(a, a.model, gpus)
    if model.get("vram_ctx"):
        ctx = dense_gpu_check(a, a.model, gpus, backend, pc_memory(gpus, S.ram_gb())[2], quant=quant)
    own = quant in model.get("variants", {})   # (the quant is a PC size and picks zephel01's repo for it)
    if own:
        model = {**model, **model["variants"][quant]}
    if "prefix_tmpl" in model:
        model = {**model, "prefix_file": model["prefix_tmpl"].format(q=quant)}
    if quant in (model.get("quant_repo") or {}):
        model = {**model, **model["quant_repo"][quant]}   # (another repo's file at its pinned commit)
    repo = model["repo"]
    name = a.name or model["prefix"] + "-" + quant.lower().removeprefix("ud-") + \
        ("-norepair" if model.get("repair_lora") and a.no_repair else "") + ("-" + a.engram if engram_opt else "")
    mdir = data / "models" / repo / quant
    if any_found:   # (a set of the repo this setup was not tested with: checked from its headers before anything else)
        S.ok(f"RAM {S.ram_gb():.0f} GB")
        any_quant_step(a, model, quant, any_found, gpus, mdir)
    elif own and a.model != "ornith" or quant in ("24G64G", "32G128G", "16G64G"):
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is made for a {model['vram']} GB GPU + {model['ram']} GB RAM: with "
             f"VRAM, ~{model['gb']} GB holds every expert; less reads from the SSD)")
        if S.ram_gb() + (gpus[0].get("vram_gb") or 0 if gpus else 0) < model["gb"] * 0.8:
            S.say(f"  (this PC has less: a smaller --quant ({', '.join(model['variants'])}) may suit it better)")
    elif a.model == "v4":
        S.ok(f"RAM {S.ram_gb():.0f} GB (with VRAM, ~100 GB holds every expert of the 97 GB quant; less reads from the SSD)")
    elif a.model == "laguna":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB: a 16 GB GPU + 64 GB RAM holds every expert; "
             "less reads from the SSD)")
    elif a.model in INK2M_KEYS:
        # (the abliterated Mix-12G: 11.6 GB and UD-IQ3_XXS: 11.7 GB, all in VRAM on a 16 GB GPU)
        gb = {"Mix-12G": 12}.get(quant, (model.get("gb_by_quant") or {}).get(quant, model["gb"]))
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{gb} GB: all in VRAM on a {16 if gb < 17 else 24}-32 GB GPU; "
             "a 12-16 GB GPU + 32 GB RAM holds the rest in RAM)")
    elif a.model == "inkling2small":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB: the experts that do not fit the GPU go to RAM, "
             "the rest are read from the SSD - keep the model on a fast NVMe)")
        S.say("  " + INK2S_NOTE)
        if (gpus[0].get("vram_gb") or 0) < 30 or S.ram_gb() < 90:
            S.warn("Inkling 2 Small is measured on a 32 GB GPU + 123 GB RAM only: with less, more experts come from the "
                   "SSD and decode is slower")
    elif a.model == "ling32air":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb_by_quant'].get(quant, model['gb'])} GB: a 24-32 GB "
             "GPU + 64-96 GB RAM holds every "
             "expert; less reads from the SSD)")
    elif a.model == "ling33":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB, {LING33_EXPERTS_GB:.0f} GB of it experts: what the "
             "GPU and RAM do not hold is read from the SSD - keep the model on a fast NVMe)")
        S.say(f"  Ling-3.3-flash (564B, 25B active) is new in this version (BETA): a context of {LING33_CONTEXT:,} tokens, images "
              "too; no drafts yet")
        S.say("  Measured: RTX 5090 (PCIe Gen4 x4), RAM tier 60 GB, much of the experts on the SSD: decode 9-24 tok/s, prompts "
              "252 tok/s at 5.6K tokens, 914 at 24K")
        if S.ram_gb() < 180:
            S.warn(f"Ling-3.3-flash: {LING33_EXPERTS_GB:.0f} GB of experts do not fit this PC's RAM: some are read from the SSD "
                   "for every token (slower)")
        if ((gpus[0].get("vram_gb") or 0.0) if gpus else 0.0) < 30:
            S.warn("Ling-3.3-flash is measured on a 32 GB GPU only: ~18 GB of it stay on the GPU beside the experts' cache")
    elif a.model in ("ornith35", "cyber-tiel-35b", "minicpmo55"):
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb_by_quant'].get(quant, model['gb']) if model.get('gb_by_quant') else model['gb']} GB: VRAM + RAM hold it all on an 8-16 GB GPU + "
             "32 GB RAM PC)")
    elif a.model in QWEN4_KEYS:
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model.get('gb_by_quant', {}).get(quant, model['gb'])} GB: VRAM + RAM "
             "hold the model; the n-gram table's rows are read from the SSD, not VRAM - keep it on an NVMe)")
    elif a.model == "memt-flash":
        S.ok(f"RAM {S.ram_gb():.0f} GB (made for a 32 GB GPU + 96 GB RAM, as its base L97: with VRAM, ~100 GB holds every "
             "expert; less reads from the SSD)")
        if (gpus[0].get("vram_gb") or 0) < 30:
            S.say("  MemT-1.0-Flash on an RTX 5090 held to 24 GB: decode 67.7 tok/s without a memory, 61.2 with one; the write")
            S.say("  (~4.1 GB at the end of the expert pool) worked there")
            if (gpus[0].get("vram_gb") or 0) < 23:
                S.warn("MemT-1.0-Flash under 24 GB is not measured: writing a memory needs ~4.1 GB at the end of the expert pool"
                       " - with less the engine refuses the write with a message")
    elif a.model == "memt-nano":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB: the experts that do not fit the GPU go to RAM)")
        if (gpus[0].get("vram_gb") or 0) < 30:
            S.say("  MemT-1.0-Nano on an RTX 5090 held to 16 / 12 / 8 GB decoded 256 / 237 / 184 tok/s without a memory,")
            S.say("  244 / 212 / 175 with one (123 GB RAM; at 8 GB 17.7 GB of experts in RAM - a 32 GB-RAM PC is not measured);")
            S.say("  an RTX 3090 (24 GB) 148 / 140 tok/s")
        if S.ram_gb() < 30:
            S.warn("MemT-1.0-Nano keeps the experts that do not fit the GPU in RAM: with under 32 GB of RAM it is not measured")
    elif a.model == "hymt3":
        gb = model["gb_by_quant"].get(quant, model["gb"])
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{gb} GB: the experts that do not fit the GPU go to RAM)")
        S.say("  Hy-MT3 Q4_K_M on an RTX 5090 (123 GB RAM): decode 176 tok/s all in VRAM, 133 held to 12 GB;")
        S.say("  a 4K prompt ~10,000 / ~3,600 tok/s")
        if S.ram_gb() < 30:
            S.warn("Hy-MT3 keeps the experts that do not fit the GPU in RAM: with under 32 GB of RAM it is not measured")
    elif a.model == "raon":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB: the experts that do not fit the GPU go to RAM)")
        S.say("  Raon-1 mini on an RTX 5090 decoded 173 tok/s all in VRAM, 169 / 162 / 142 held to 16 / 12 / 8 GB")
        S.say("  (4K prompt + 512, one run each, 123 GB RAM; a 32 GB-RAM PC and other GPUs are not measured)")
        if S.ram_gb() < 30:
            S.warn("Raon-1 mini keeps the experts that do not fit the GPU in RAM: with under 32 GB of RAM it is not measured")
    elif a.model == "giga4":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB: the experts that do not fit the GPU go to RAM)")
        S.say("  GigaChat4-37B-A4B on an RTX 5090 (short prompts): ~250-360 tok/s all in VRAM with its MTP block,")
        S.say("  ~185-230 with 16 GB, ~150-180 with 12 GB; a 5K prompt ~11,300 tok/s")
        S.say("  (192 GB RAM; a 32 GB-RAM PC and other GPUs are not measured)")
        S.say("  License: noncommercial use by individuals only (LICENSE.txt in the repo)")
        if S.ram_gb() < 30:
            S.warn("GigaChat4-37B-A4B keeps the experts that do not fit the GPU in RAM: with under 32 GB of RAM it is not "
                   "measured")
    elif a.model == "gemma4":
        gb = model["gb_by_quant"].get(quant, model["gb"])
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{gb} GB: the experts that do not fit the GPU go to RAM)")
        S.say("  Gemma 4 26B-A4B on an RTX 5090 (UD-Q4_K_XL, short prompts): ~270-460 tok/s all in VRAM with the drafter"
              " (~208 without), ~220-310 with 12 GB;"
              " prompts run token by token (~200 tok/s: a 32K prompt takes ~3 minutes)")
        if S.ram_gb() < 30:
            S.warn("Gemma 4 keeps the experts that do not fit the GPU in RAM: with under 32 GB of RAM it is not measured")
    elif a.model in MUSE_VARIANT_FILES:
        gb = model["gb_by_quant"].get(quant, model["gb"])
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{gb} GB: the FFN rows that do not fit the GPU go to RAM)")
        S.say(f"  {model['title']} is new in this version (BETA): one NVIDIA GPU, images too; reasoning_effort xhigh unless")
        S.say("  the request sets low / medium / high.  " + MUSE_VARIANT_NOTE[a.model])
        if a.model == "muse-glimmer-meta":
            S.say("  " + MUSE_META_LICENSE)
        if a.model == "muse-glimmer-abl":
            S.say("  " + MUSE_ABL_LICENSE)
            if quant == "Mix-12G":
                S.say("  Mix-12G: its maker says long reasoning and math clearly degrade at this size - Mix-18G is "
                      "the one for those")
        if S.ram_gb() < 30:
            S.warn("Muse-Glimmer keeps the FFN rows that do not fit the GPU in RAM: with under 32 GB of RAM it is not "
                   "measured")
    elif a.model == "muse-glimmer":
        gb = model["gb_by_quant"].get(quant, model["gb"])
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{gb} GB: the FFN rows that do not fit the GPU go to RAM)")
        S.say("  Muse-Glimmer-1.5-30B is new in this version (BETA): one NVIDIA GPU, images too; reasoning_effort xhigh")
        S.say("  unless the request sets low / medium / high.  RTX 5090, all in VRAM: UD-Q4_K_XL decodes ~87 tok/s (more")
        S.say("  where the n-gram drafts hit; 120-180 with the opt-in DFlash-2 drafter), Q8_0 ~53; prompts ~4,400 tok/s")
        S.say("  at 2K, ~4,300 at 8K, ~3,900 at 32K (Q8_0 ~4,200 / 4,050 / 3,800)")
        if S.ram_gb() < 30:
            S.warn("Muse-Glimmer keeps the FFN rows that do not fit the GPU in RAM: with under 32 GB of RAM it is not "
                   "measured")
    elif a.model == "llmjp42-8b":
        gb = model["gb_by_quant"].get(quant, model["gb"])
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{gb} GB: the FFN rows that do not fit the GPU go to RAM)")
        S.say("  llm-jp-4.2-8b-thinking is new in this version (BETA): one NVIDIA GPU, text only, Japanese and English, tool")
        S.say("  calls; reasoning_effort medium unless the request sets low / high (thinking off is its low).  RTX 5090, all")
        S.say("  in VRAM, Q4_K_M: decode 248 tok/s (~680 while it rewrites a file it was given), prompts")
        S.say("  16,250 tok/s at 2K, 14,370 at 8K, 9,100 at 32K; BF16: decode 98, prompts 6,970 / 9,510 / 6,590")
    elif a.model == "cascade3":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb_by_quant'][quant]} GB, all of it in VRAM: RAM holds "
             "the server and the page cache)")
        S.say("  Nemotron-Labs Cascade-3-30B-A3B is new in this version (BETA): one NVIDIA GPU, text only; thinking on unless")
        S.say("  a request turns it off; tool calls; a response_format schema is not written into its prompt.  RTX 5090,")
        S.say("  IQ4_NL: prompts 512 / 2K / 8K tokens at 6,344 / 14,830 / 18,661 tok/s, decode 348 tok/s")
        S.say("  " + CASCADE3_LICENSE)
        cascade3_gpu_check(quant, ctx, gpus)
    elif a.model in NEMOCHONK_KEYS:
        gb, exp = model["gb_by_quant"].get(quant, model["gb"]), NEMOCHONK_EXPERTS_GB.get(quant, 0.0)
        vram = (gpus[0].get("vram_gb") or 0.0) if gpus else 0.0
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{gb} GB, {exp:.1f} GB of it experts: the experts that do not "
             "fit the GPU go to RAM)")
        S.say(f"  {model['title']} is new in this version (BETA): a context of {NEMOCHONK_CONTEXT:,} tokens, "
              "images too (unsloth's mmproj), "
              "the RAM tier's experts computed on the CPU lane; MTP drafts opt-in (STRATA_NC_MTP=1: faster on code and short answers, even on long prose)")
        S.say("  Measured on an RTX 5090 + RAM tier 60 GB: zephel01's Q6_K-MXFP4 (--model nemochonk-nano-q6, the "
              "recommended file) decodes 168-173 tok/s, its Q4_K-MXFP4 (--model nemochonk-nano-q4) 180-184, unsloth's UD-Q4_K_XL (--model nemochonk-nano-ud) 156-159, lmstudio's MXFP4_MOE 157-160, ggml-org's MXFP4 116-117; the other files load but "
              "are not fully measured (their sizes are computed)")
        S.say("  " + NEMOCHONK_LICENSE)
        if model.get("chat_template"):
            S.say("  AtomicChat's files carry a simplified chat template (no images, no tools, no [THINK] reasoning, "
                  "reasoning_effort low by default): setup puts Mistral's own in the pack (tools, reasoning, effort "
                  "high by default) and keeps theirs beside it")
        if vram < 23:
            S.warn(f"{model['title']} is measured on a 32 GB GPU only: with less, more experts come from RAM (slower; "
                   "not measured)")
        # (what the GPU holds beside ~10 GB of everything else, and the RAM tier: short of the experts, the SSD)
        if exp - max(0.0, vram - 10.0) > nemochonk_ram_tier(S.ram_gb()):
            S.warn(f"{quant}: {exp:.0f} GB of experts are more than this GPU and RAM hold together - the rest is read "
                   "from the SSD for every token (slow; not measured)" +
                   (f"; --quant {model['quant']} is smaller" if quant != model["quant"] else ""))
    elif a.model in NEMOCHONK_FLASH_KEYS:
        exp = NEMOCHONK_FLASH_EXPERTS_GB[quant]
        vram = (gpus[0].get("vram_gb") or 0.0) if gpus else 0.0
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb_by_quant'][quant]} GB, {exp:.0f} GB of it experts: "
             "what the GPU and RAM do not hold is read from the SSD - keep the model on a fast NVMe)")
        S.say(f"  NemoChonk-Flash-422B-A24B-Preview (Mistral 5 Flash) is new in this version (BETA): a context of "
              f"{NEMOCHONK_CONTEXT:,} tokens, images too (ggml-org's mmproj), tools, reasoning effort low / high / max "
              "(no off); no MTP drafts yet")
        S.say("  Measured: IQ2_XXS on an RTX 5090 + RAM tier 60 GB, decode 51-56 tok/s, an 8K prompt at 720 tok/s; IQ2_XS is "
              "not measured (for 160 GB+ of RAM)")
        S.say("  " + NEMOCHONK_LICENSE)
        if vram < 23:
            S.warn(f"{model['title']} is measured on a 32 GB GPU only: ~12 GB of it stay on the GPU beside the experts' cache")
        if exp - max(0.0, vram - 14.0) > nemochonk_flash_ram_tier(S.ram_gb(), exp) + 40:
            S.warn(f"{quant}: {exp:.0f} GB of experts are far more than this GPU and RAM hold - many are read from the SSD for "
                   "every token (slow; not measured)")
    elif a.model in GLM54_KEYS:
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB, {GLM54_EXPERTS_GB:.0f} GB of it experts: what the "
             "GPU and RAM do not hold is read from the SSD - keep the model on a fast NVMe)")
        S.say(f"  {model['title']} (754B) is new in this version (BETA): text only, one conversation, a context of "
              f"{GLM54_CONTEXT:,} tokens; no drafts yet")
        S.say(GLM54_SPEED_NOTE)
        if S.ram_gb() < 180:
            S.warn(f"{model['title']}: {GLM54_EXPERTS_GB:.0f} GB of experts do not fit this PC's RAM: many are read from the SSD "
                   "for every token (slow)")
        if ((gpus[0].get("vram_gb") or 0.0) if gpus else 0.0) < 30:
            S.warn(f"{model['title']} is measured on a 32 GB GPU only: ~18 GB of it stay on the GPU beside the experts' cache")
    elif a.model == "ernie55":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB: the experts that do not fit the GPU go to RAM, "
             "the rest are read from the SSD - keep the model on a fast NVMe)")
        S.say("  ERNIE-5.5-Flash-Preview IQ2_XXS on an RTX 5090 (PCIe Gen4 x4) + a 36 GB RAM tier: decode 21.7 tok/s,")
        S.say("  14.3 held to 24 GB; prompts ~90 tok/s (a 4K prompt ~45 s, a 16K one ~3 min)")
        if (gpus[0].get("vram_gb") or 0) < 23:
            S.warn("ERNIE-5.5-Flash-Preview is measured on 24 and 32 GB of VRAM only: with less, more experts come from "
                   "RAM and the SSD (slower; not measured)")
        if S.ram_gb() < 60:
            S.warn("ERNIE-5.5-Flash-Preview with under 64 GB of RAM is not measured: more experts come from the SSD")
    elif a.model in HY4_KEYS:
        if a.model == "hy41-gsq":
            S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} model file is ~{HY41_GSQ_FILES[quant][0][1] / 1e9:.0f} GB, the Engram table "
                 "127 GB more, read from the SSD: keep both on a fast NVMe)")
        else:
            S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB, made for a 32 GB GPU + 96 GB RAM: the experts "
                 "that do not fit there and the Engram table are read from the SSD - keep the model on a fast NVMe)")
        if a.model == "hy41-gsq":
            S.say("  Hy4.1-flash GSQ-RCO on an RTX 5090 + a Ryzen 9 9950X (dual-channel DDR5), with the drafter: IQ2_XXS 121, "
                  "IQ2_S 99 tok/s")
        else:
            S.say("  Hy4-flash 32G96G on an RTX 5090 (PCIe Gen4 x4) + a 60 GB RAM tier decoded 52.2 tok/s;"
                  if a.model == "hy4" else
                  "  Hy4.1-flash abliterated Mix-128G on an RTX 5090 (PCIe Gen4 x4) + a 60 GB RAM tier decoded 32-37 tok/s;"
                  if a.model == "hy41-abl" else
                  "  Hy4.1-flash IQ2_M on an RTX 5090 (PCIe Gen4 x4) + a 60 GB RAM tier decoded 48-64 tok/s before the drafter;")
            S.say("  the missed experts ran on a Ryzen AI Max+ 395's LPDDR5X - a dual-channel DDR5 desktop computes them slower")
        if (gpus[0].get("vram_gb") or 0) < 30 or S.ram_gb() < 90:
            S.warn(f"{model['title']} {quant} is measured on a 32 GB GPU + 94 GB RAM only: with less, more experts come from the "
                   "SSD (slower)")
    elif a.model == "xing41":
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file is ~{model['gb']} GB, made for a 32 GB GPU + 96 GB RAM: the experts "
             "that do not fit there are read from the SSD - keep the model on a fast NVMe)")
        S.say("  Xing4.1-Preview 32G96G on an RTX 5090 (PCIe Gen4 x4) + a 60 GB RAM tier: decode 30.8 tok/s, a 4K")
        S.say("  prompt 590 tok/s; no conversation slots yet (a conversation set aside is not kept); weak at Japanese proper")
        S.say("  nouns - for Japanese, --model v41 or a Qwen3.8 suits better")
        if (gpus[0].get("vram_gb") or 0) < 30 or S.ram_gb() < 90:
            S.warn("Xing4.1-Preview 32G96G is measured on a 32 GB GPU + 94 GB RAM only: with less, more experts come "
                   "from the SSD (slower)")
    elif model.get("vram_ctx"):
        gb = (model.get("quant_gb") or {}).get(quant, ((model.get("gb_by_quant") or {}).get(quant, model["gb"]),))[0]
        S.ok(f"RAM {S.ram_gb():.0f} GB (the {quant} file, ~{gb:.0f} GB, runs in VRAM: RAM holds the server and the "
             "page cache)")
    elif a.model in ("ornith", "qwen35"):
        S.ok(f"RAM {S.ram_gb():.0f} GB (made for a 16 GB GPU + 64 GB RAM: with VRAM, ~60 GB holds every expert of the "
             f"{model['gb']} GB file; less reads from the SSD)")
    else:
        S.ok(f"RAM {S.ram_gb():.0f} GB (made for a 32 GB GPU + 96 GB RAM: the experts that do not fit there and the "
             "Engram table are read from the SSD - keep the model on a fast NVMe)")

    S.step(2, "Python packages and llama.cpp's source")
    S.pip_install(S.PY_PACKAGES, ", ".join(S.PY_PACKAGES))
    why = S.llama_cpp_reasons(gpu_engine=not a._prebuilt)   # (images fetch it in their own step)
    S.ok(f"llama.cpp: {S.get_llama_cpp(why)} ({'; '.join(why)})" if why else "llama.cpp's source: not needed")

    S.step(3, "the engine")
    if backend == "cuda" and a._prebuilt:
        prebuilt_engine(gpus)
    elif backend == "cuda":
        build_engine(a.arch, gpus, a.nvcc)

    S.step(4, f"the model: {repo} {quant}")
    # (a pinned entry - Inkling 2 Small: its files at the commit it was measured with, no file list asked for)
    # (ja-clean: the base's files with ja-clean's tensors written over them - ja_overlay_step lists them)
    files = [] if model.get("ja_overlay") else list(model["files"]) if model.get("files") else \
        list(model["files_by_quant"][quant]) if quant in (model.get("files_by_quant") or {}) else \
        list(any_found["files"]) if any_found else \
        quant_files(quant, repo, (model.get("quant_folders") or {}).get(quant, model.get("folder")),
                    model.get("prefix_file", "") if quant not in (model.get("quant_folders") or {})
                    else model["prefix_file"].rstrip(".") + "-")
    files = engram_files(model, files, engram_opt)
    groups = [(repo, mdir, files)] if not model.get("ja_overlay") else []
    if model.get("engram_from"):   # (E312: another entry's separate Engram file, beside this model's shards)
        groups.append(engram_from_group(model, mdir))
    if model.get("ja_overlay"):
        files = ja_overlay_step(a, data, model, quant, mdir)
    if model.get("base"):
        # (an overlay - MemT-1.0-Flash: its base's shards first, in the base's own setup folder, so a base set up before
        # is only checked; then the overlay's shard 1, and the base's shards linked beside it as shards 2..N)
        bkey, bq = model["base"]
        bm = {**MODELS[bkey], **MODELS[bkey]["variants"][bq]}
        bdir = data / "models" / bm["repo"] / bq
        bfiles = quant_files(bq, bm["repo"], bm["folder"], bm["prefix_file"])
        S.say(f"  {model['title']} is one file over {bm['title']} {bq} ({bm['folder']}): both are needed")
        groups.insert(0, (bm["repo"], bdir, bfiles))
    if groups:
        fetch_files(a, data, groups)
    engram_path = None
    if engram_opt:
        engram_rel, engram_size, engram_sha = engram_opt["file"]
        engram_path = side_file(a, engram_opt["repo"], engram_rel, mdir, f"the {a.engram} Engram table",
                                known=(engram_rel, engram_size, engram_sha), rev=engram_opt["revision"])
    if model.get("base"):
        overlay_links(mdir, Path(files[0][0]).name, bdir, bfiles)
    if model.get("repair_lora") and not a.no_repair:
        mdir, files = repair_step(a, data, model, mdir, files)
    if model.get("tensor_patch"):
        mdir, files = tensor_patch_step(a, data, model, mdir, files)
    mtp = None
    if (model.get("quant_gb") or {}).get(quant, (0, True))[1] is False:
        mtp = side_file(a, repo, DENSE27_MTP, mdir, "the NextN draft block (this file has none)")
    elif model.get("mtp_file"):   # (a repo that keeps its NextN block in a separate file at the top level, pinned)
        mtp = side_file(a, repo, model["mtp_file"][0], mdir, "the NextN draft block (a separate file in the repo)",
                        model["mtp_file"])
    elif model.get("mtp_borrow"):   # (a file with no NextN block: its base model's, from another repo - Loyal 6GB)
        brepo, bpath, bsize, bsha = model["mtp_borrow"]
        mtp = side_file(a, brepo, bpath, mdir, f"the NextN draft block ({brepo}'s: {model['title']} has none)",
                        (bpath, bsize, bsha))
    if a.model in ("mimo-9b", "mimo-9b-qsa"):
        mtp = borrowed_mtp(a, MIMO9_MTP_REPO, MIMO9_MTP, mdir, model["title"])

    S.step(5, "the pack")
    pack_name = "pack-dsv4" if a.model == "v4" else "pack"
    if engram_opt:
        pack_name += "-" + a.engram
    pack = mdir / pack_name
    pack_args = iq_pack_args(model, mdir, engram_path)
    if model.get("tq1_repack"):   # (the TQ1_0 tensors as PTQ1_0, the engine's kernels' form: the file the pack names)
        first_rp = tq1_repack_step(mdir / Path(files[0][0]).name)
    stale = a.model in NEMOCHONK_KEYS and pack_source_differs(pack, Path(files[0][0]).name)
    if stale:   # (zephel01's Q6_K-MXFP4 was remade in place, v1.3.287: a pack of the old shards is set aside, not used)
        old = pack.with_name(pack.name + ".old")
        if not old.exists():
            pack.rename(old)
            S.say(f"  the pack was made from another file of this folder (an earlier upload): kept as {old}, "
                  "packing the new file")
        else:
            S.fail(f"{pack} was made from another file and {old} already exists: move one of them away and rerun")
    if (pack / "native_experts.txt").exists() and (pack / "tokenizer" / "chat_template.jinja").exists():
        S.ok(f"pack: {pack} (already made)")
    else:
        first = first_rp if model.get("tq1_repack") else mdir / Path(files[0][0]).name
        S.run([sys.executable, ROOT / "tools" / "iq_pack.py", "--gguf", first, "--out", pack, *pack_args], quiet=True)
        S.ok(f"pack: {pack}")
    if a.model == "ling32air":
        ling_nextn_step(mdir / Path(files[0][0]).name, pack)
    if model.get("chat_template"):
        template_step(pack, model["chat_template"], model["title"])

    S.step(6, "the run config")
    cfg_path = ROOT / f"abyss-{name}.json"
    rewrite, fresh, preserve_user = config_rewrite_mode(cfg_path, pack, a.rewrite_config,
                                                        bool(model.get("engram_mxfp8")))
    had = None
    if cfg_path.exists():
        try:
            had = (json.loads(cfg_path.read_text(encoding="utf-8")).get("env") or {}).get("STRATA_DS4_DSPARK")
        except (OSError, ValueError):
            pass
    extra = dict(hip_extra or {})
    if model["env"]:
        extra["env"] = {**model["env"], **extra.get("env", {})}
    if a.model in ("qwen38", "agnes31-pro", "glm", "hydra", "ornith35", "cyber-tiel-35b", "minicpmo55", *QWEN4_KEYS, "laguna", "ling32air",
                   "gemma4") and S.ram_gb() < 160:
        # the RAM tier the model cards were measured with: 64 GB PC -> 46, 32 GB -> 20, 96 GB -> 60 (the rest for the OS,
        # the page cache - Qwen3.8's PLE table is read from the SSD through it - and the server)
        ram = S.ram_gb()
        extra.setdefault("env", {})["STRATA_GLM_RAM_GB"] = str(max(12, round(ram) - (12 if ram < 48 else 18 if ram < 80 else 34)))
    if a.model == "ornith" and quant == "16G64G" and S.ram_gb() < 160:
        # Ornith-1.5-397B 16G64G: the model card's RAM tier (44 GB on a 64 GB PC: the rest for the OS and the page cache
        # the SSD experts go through)
        extra.setdefault("env", {})["STRATA_GLM_RAM_GB"] = str(max(16, round(S.ram_gb()) - 20))
    if a.model == "ernie55":
        extra.setdefault("env", {})["STRATA_GLM_RAM_GB"] = str(ernie_ram_tier(S.ram_gb()))
    if a.model in NEMOCHONK_KEYS:
        extra.setdefault("env", {})["STRATA_GLM_RAM_GB"] = str(nemochonk_ram_tier(S.ram_gb()))
    if a.model in NEMOCHONK_FLASH_KEYS:
        extra.setdefault("env", {})["STRATA_GLM_RAM_GB"] = str(
            nemochonk_flash_ram_tier(S.ram_gb(), NEMOCHONK_FLASH_EXPERTS_GB[quant]))
    if a.model in GLM54_KEYS:
        extra.setdefault("env", {})["STRATA_GLM_RAM_GB"] = str(min(math.ceil(GLM54_EXPERTS_GB), v41_ram_tier(S.ram_gb())))
    if a.model == "ling33":
        extra.setdefault("env", {})["STRATA_GLM_RAM_GB"] = str(min(math.ceil(LING33_EXPERTS_GB), v41_ram_tier(S.ram_gb())))
    if a.model in (*V41_KEYS, *HY4_KEYS, *XING41_KEYS, "inkling2small") and S.ram_gb() < 160:
        # V4.1's (and Hy4's) Engram rows and SSD experts keep the page cache full, and without a cap systemd-oomd stops
        # the server or the session that started it: see v41_ram_tier (60 GB on 94 GB, the cards' value; 89 on 123)
        drafter = (extra.get("env") or {}).get("STRATA_DS4_DSPARK")
        try:
            dbytes = Path(drafter).stat().st_size if drafter else 0
        except OSError:
            dbytes = 0
        extra.setdefault("env", {})["STRATA_GLM_RAM_GB"] = str(v41_ram_tier(S.ram_gb(), dbytes))
    for k, v in vram_tier_env(a.model, backend, (gpus[0].get("vram_gb") or 0.0) if gpus else 0.0, S.ram_gb()).items():
        extra.setdefault("env", {}).setdefault(k, v)
    if mtp is not None:
        # (the engine also finds MTP/ beside the GGUF by itself; the config names it)
        extra.setdefault("env", {})["STRATA_GLM_MTP_GGUF"] = str(mtp)
    # (one card named with --gpu goes into the config too: without "gpu" the server leaves the choice to CUDA's own
    # order, which need not be nvidia-smi's - on a PC with two cards --gpu 1 could run on the other one)
    cfg, _ = write_config(name, pack, ctx, a.port, rewrite,
                          gpus if (len(gpus) > 1 or a.gpu is not None) and backend == "cuda" else None, extra or None, model,
                          preserve_user=preserve_user)

    if a.uncensor or a.no_uncensor:
        uncensor_step(a, cfg)

    # the engine's per-GPU kernel choices measured on these GPUs (./abyss.sh --gpu-tune; under a minute a GPU, no
    # model): a faster one goes into the config's env.  Never stops the setup
    S.say()
    S.say("  Checking the engine's per-GPU kernel choices on this GPU (./abyss.sh --gpu-tune) ...")
    try:
        import abyss as M   # noqa: E402  (constants and functions only)
        M.gpu_tune(argparse.Namespace(backend=backend, gpu=None, gpus=None))
    except (SystemExit, Exception) as e:   # (fail() exits)
        S.warn(f"the GPU check did not run ({e or 'see above'}): the engine's own choices stay")

    S.step(7, "the DSpark drafter")
    if a.model == "v4" and own and not a.dspark:
        # (the model cards: on a 32 GB GPU the drafter's ~6.5 GB push experts to the SSD - 69.1 -> 62.5 tok/s at 4K)
        S.ok("DSpark drafter: off - zephel01's V4 GGUFs run faster without it on a discrete GPU (--dspark turns it on)")
    elif a.model == "v4":
        dspark_step(a, data, cfg, fresh, had, gpus, backend)
    elif a.model in DSPARK_1214_KEYS:
        dspark_step(a, data, cfg, fresh, had, gpus, backend, DSPARK_1214)
    elif a.model in INK2M_KEYS:
        ink_dspark_step(a, mdir, cfg, gpus, backend)
    else:
        S.ok("DSpark drafter: set up for DeepSeek V4 only" + (" (V4.1: by hand, docs/deepseek41/README.md)" if a.model in V41_KEYS
             else " (Ornith drafts with its own NextN block from the shards)" if a.model in ("ornith", "ornith35")
             else " (Qwen3.8 drafts with its own MTP block from the shards)" if a.model == "qwen38"
             else (" (Qwen3.8-27B drafts with unsloth's separate NextN block, MTP/)" if mtp else
                   " (Qwen3.8-27B drafts with its own NextN block from the file)") if a.model == "qwen38-27b"
             else f" ({model['title']} drafts with its own NextN block from the file)" if a.model in ORCA27 + ("cyber-tiel-35b",)
                  and a.model != "qwen38-27b-cyber"
             else " (Qwen3.8-27B-Uncensored-Cyber drafts with the repo's separate NextN block, MTP file beside the GGUF)"
                  if a.model == "qwen38-27b-cyber"
             else " (Cyber-Ornith-1.5-9B: no draft block - n-gram drafts)" if a.model == "cyber-ornith-9b"
             else (" (Ternary Bonsai drafts with the MTP block in its PTQ1_0 file)" if quant == "PTQ1_0" else
                   " (Ternary Bonsai Q2_0: no draft block in the file)") if a.model == "bonsai27b"
             else " (Loyal 6GB drafts with Qwen3.8-27B's NextN block, MTP/: the file has none)" if a.model in ("loyal6gb", "loyal6gb-chips")
             else " (Qwen3.5-9B QSA drafts with its own NextN block from the file)" if a.model == "qwen35-9b-qsa"
             else " (Ornith-1.5-9B QSA drafts with its own NextN block from the file)" if a.model == "ornith-9b-qsa"
             else (" (MiMo-V2.6-Distill-Qwen-9B drafts with Qwen3.5-9B's NextN block, MTP/)" if mtp else
                   " (MiMo-V2.6-Distill-Qwen-9B: no draft block - n-gram drafts)") if a.model in ("mimo-9b", "mimo-9b-qsa")
             else " (SenseNova-Loop-9B: no draft block - n-gram drafts)" if a.model == "sensenova-loop-9b"
             else " (Ling-3.2-air: its MTP block drafts opt-in, STRATA_LING_MTP=1 with the pack's nextn.gguf - docs/MANUAL.md)" if a.model == "ling32air"
             else f" ({model['title']}: the DFly2.1 drafter, up to 7 tokens a step; STRATA_HY4_DFLY=0 turns it off)" if a.model in HY41_DFLY_KEYS
             else f" ({model['title']}: no drafter)" if a.model in HY4_KEYS
             else f" ({model['title']}: text that repeats is copied; the MTP layer in the file drafts opt-in, STRATA_DS32_MTP=1)" if a.model in XING41_KEYS
             else " (Raon-1 mini: the repo's DFlash drafter is not used yet)" if a.model == "raon"
             else " (Hy-MT3: no drafter in the files)" if a.model == "hymt3"
             else " (GigaChat4-37B-A4B: the MTP block in the file, up to 2 tokens a step; STRATA_GIGA_MTP=0 turns it off)" if a.model == "giga4"
             else " (ERNIE-5.5-Flash-Preview: Xylolabs' files have no DSpark head)" if a.model == "ernie55"
             else " (Gemma 4: the repo's MTP drafter, up to 4 tokens a step; STRATA_GEM4_MTP=0 turns it off)" if a.model == "gemma4"
             else " (Cascade-3: text that repeats is copied; a DFlash 2 drafter is opt-in - setup with --dflash downloads it)" if a.model == "cascade3"
             else " (MiniCPM-o 5.5: no drafter in the files - text that repeats is copied)" if a.model == "minicpmo55"
             else " (llm-jp-4.2: no drafter - text that repeats is copied, up to 7 tokens a window)" if a.model == "llmjp42-8b"
             else (" (Muse-Glimmer: the repo's DFlash-2 drafter is opt-in - setup with --dflash downloads it and turns "
                   "it on; the n-gram drafts are on)") if a.model == "muse-glimmer"
             else (" (Muse-Glimmer: Meta's DFlash-2 drafter is opt-in - setup with --dflash downloads it and turns "
                   "it on; the n-gram drafts are on)") if a.model in MUSE_KEYS
             else (" (NemoChonk-Nano: AtomicChat's files have no MTP block)" if model.get("chat_template") else
                   " (NemoChonk-Nano: MTP drafts are opt-in, STRATA_NC_MTP=1 - faster on code, even on long prose: docs/MANUAL.md)")
             if a.model in NEMOCHONK_KEYS
             else " (NemoChonk-Flash: its MTP block did not make it faster, so it is not set up: docs/MANUAL.md)" if a.model in NEMOCHONK_FLASH_KEYS
             else f" ({model['title']}: no draft block in the files)" if a.model in GLM54_KEYS
             else " (Ling-3.3-flash: no drafter yet - the repo's DSpark file is not used)" if a.model == "ling33"
             else " (Inkling 2 Small: the repo's MTP block, arch inkling2-mtp, is not read yet)" if a.model == "inkling2small"
             else " (MemT: drafting is off - the draft checks do not read the memory)" if model.get("nvidia_only")
             else ""))
    if a.model == "qwen38":
        dflash_step(a, data, cfg, gpus)
    if a.model == "agnes31-pro":
        dflash_pro_step(a, data, cfg, gpus, backend)
    if a.model in V41_KEYS:   # (strata-vision with the checkpoint's own tower; full-precision attention: fp16 K / V
        # moved a few rows of a page of text to cosine 0.63 vs llama.cpp's mtmd on 1017's tower, 0.9995 without)
        vision_sv_step(a, data, mdir / Path(files[0][0]).name, pack, cfg, gpus, backend,
                       DS41_MMPROJ["1017" if a.model in V41_1017_KEYS else "1214"], "dsv41", model["title"],
                       {"no_flash_attn": True})
    if a.model in HY4_KEYS:   # (strata-vision's hy4v tower; the rows on the M-RoPE grid, as GENI places them)
        vision_sv_step(a, data, mdir / Path(files[0][0]).name, pack, cfg, gpus, backend,
                       HY4_MMPROJ if a.model == "hy4" else HY41_MMPROJ, "hy4",
                       model["title"])
    if a.model in HY41_DFLY_KEYS:
        hy41_dfly_step(data, mdir / Path(files[0][0]).name)
    if a.model == "gemma4":
        gemma4_mtp_step(data, mdir / Path(files[0][0]).name)
    if a.model == "gemma4":   # (strata-vision's gemma4v tower, upstream's; the rows between <|image> and <image|>, an
        # image's run read both ways by the window layers - gemma4_fast_path.cu; 280 rows a picture, the HF default)
        vision_sv_step(a, data, mdir / Path(files[0][0]).name, pack, cfg, gpus, backend, GEMMA4_MMPROJ, "gemma4",
                       model["title"], {"max_tokens": 280})
    if a.model in NEMOCHONK_VISION_KEYS:   # (strata-vision's pixtral tower with NemoChonk's preprocessing; the rows as
        # [IMG] embeddings then [IMG_END], causal, into each residual stream - generate.cpp's glm_image_rows)
        vision_sv_step(a, data, mdir / Path(files[0][0]).name, pack, cfg, gpus, backend, NEMOCHONK_MMPROJ, "nemochonk",
                       model["title"], {"max_tokens": NEMOCHONK_IMAGE_TOKENS})
    if a.model in NEMOCHONK_FLASH_KEYS:
        vision_sv_step(a, data, mdir / Path(files[0][0]).name, pack, cfg, gpus, backend, NEMOCHONK_FLASH_MMPROJ,
                       "nemochonk-flash", model["title"], {"max_tokens": NEMOCHONK_IMAGE_TOKENS})
    if a.model in MUSE_KEYS:   # (strata-vision's muse-glimmer tower + musev_patch.py; the rows between
        # <|image_start|> and <|image_end|>, read as text rows.  Dense: the encoder resident where it fits, else the CPU)
        file_gb = model["files_by_quant"][quant][0][1] / 1e9
        fits = bool(gpus) and (gpus[0].get("vram_gb") or 0.0) + 0.5 >= file_gb + MUSE_VISION_GB + MUSE_VISION_ROOM_GB
        vision_sv_step(a, data, mdir / Path(files[0][0]).name, pack, cfg, gpus, backend, MUSE_MMPROJ_BY_KEY[a.model],
                       "muse", model["title"], {"max_tokens": 1024}, resident=fits)
        # (the drafter beside the file and the resident encoder: 27.9 GB of an RTX 5090's 32 with UD-Q4_K_XL)
        muse_dflash_step(a, data, cfg, gpus, bool(gpus) and backend == "cuda" and (gpus[0].get("vram_gb") or 0.0) + 0.5 >=
                         file_gb + (MUSE_VISION_GB if fits else 0.0) + MUSE_VISION_ROOM_GB + MUSE_DFLASH_GB,
                         MUSE_DFLASH_BY_KEY[a.model])
    if a.model == "cascade3":
        muse_dflash_step(a, data, cfg, gpus, bool(gpus) and (gpus[0].get("vram_gb") or 0.0) + 0.5 >=
                         cascade3_need(quant, ctx) + CASCADE3_DFLASH_GB, CASCADE3_DFLASH, "STRATA_NH_DFLASH",
                         CASCADE3_DFLASH_GB)
    if a.model in QWEN4_KEYS:
        if not mtp_q4_step(a, cfg, a.model, quant, backend, gpus):
            dflash_q4_step(a, data, cfg, gpus, backend, quant)
        vision_ink_step(a, data, mdir / Path(files[0][0]).name, cfg, gpus, backend,
                        AGNES31_ABL_MMPROJ if a.model == "agnes31-flash-abl" else AGNES31_MMPROJ if a.model == "agnes31-flash"
                        else QWEN4_MMPROJ, "qwen3vl_merger")
    if a.model in QWEN35_MMPROJ:   # (Qwen3.8-Flash-Next, Qwen3.5-122B, Ornith-35B, Cyber-Tiel, SenseNova-Loop-9B:
        # abyss-vision as Qwen4's)
        vision_ink_step(a, data, mdir / Path(files[0][0]).name, cfg, gpus, backend, QWEN35_MMPROJ[a.model],
                        "qwen3vl_merger")
    if a.model == "bonsai27b":   # (Qwen3.8-27B's encoder as qwen38-27b's: strata-vision, resident where ~1.5 GB is spare)
        need = dense_need(a.model, ctx, quant)
        vision_27b_step(a, repo, mdir, mdir / Path(files[0][0]).name, cfg, gpus, backend,
                        bool(gpus) and need is not None and (gpus[0].get("vram_gb") or 0.0) - need >= 1.5,
                        model["mmproj"], model.get("mmproj_rev"), model.get("vision_vocab", False))
    if a.model == "qwen38-27b" or a.model in ORCA27:
        need = dense_need(a.model, ctx, quant)
        resident = bool(gpus) and need is not None and (gpus[0].get("vram_gb") or 0.0) - need >= 1.5
        if model.get("text_only"):
            S.step(9, "images (the vision encoder)")
            S.ok(f"{model['title']} reads text only (its repo has no image encoder)")
        else:
            vision_27b_step(a, repo, mdir, mdir / Path(files[0][0]).name, cfg, gpus, backend, resident,
                            model.get("mmproj"))
        # (the drafter: on where the whole file, its context and the drafter fit - an NVIDIA GPU; dflash2.cu is CUDA;
        # OrcaCyber-Nano its own, OrcaSAQ-2 none)
        drafter = model.get("dflash27")
        if drafter is not None or a.model == "qwen38-27b":
            fits = (resident and backend == "cuda" and
                    (gpus[0].get("vram_gb") or 0.0) - need >= 1.5 + (drafter["gb"] if drafter else DFLASH27_GB))
            dflash27_step(a, data, cfg, gpus, fits, drafter)
        else:
            S.ok(f"DFlash 2 drafter: none for {model['title']} (OrcaCyber-Nano's gave no gain on it; its NextN block drafts)")
    if a.model == "ling32air":
        vision_ling_step(a, repo, mdir, mdir / files[0][0], cfg, backend)
    if a.model == "ling33":
        vision_ink_step(a, data, mdir / Path(files[0][0]).name, cfg, gpus, backend, LING33_MMPROJ, "ling3vl")
    if a.model in INK2M_IMAGES:
        vision_ink_step(a, data, mdir / Path(files[0][0]).name, cfg, gpus, backend)

    S.step(8, "Abyss-tools")
    make_tools(tools)

    S.say()
    S.say(f"Done. Start it with:  {tools / 'abyss.sh'} start {name}")
    S.say(f"then open http://127.0.0.1:{json.loads(cfg.read_text(encoding='utf-8')).get('port', 8082)}/  (the manual: {ROOT / 'docs' / 'MANUAL.md'})")
    if a.model.startswith("memt-"):
        sec = "memt-10-flash-native-memory-beta" if a.model == "memt-flash" else "memt-10-nano-native-memory-beta"
        S.say('The memory: "memory": {"id": "<name>", "commit": true} in a chat request reads that memory and writes the '
              f"turn into it; without it the model answers without one (docs/MANUAL.md#{sec})")
    if not model.get("vram_ctx") and a.model not in (*NEMOCHONK_KEYS, "llmjp42-8b", "cascade3"):   # (a model all in VRAM has no CPU
        # lane or PCIe split to tune - Cascade-3 too; NemoChonk's CPU lane is on by default and --calibrate is not set up
        # for it)
        if backend == "hip":
            S.say(f"Once, with it stopped: {tools / 'abyss.sh'} --bench --deep  measures where a token's time goes and "
                  "sweeps the PCIe / CPU-lane share for this PC (--calibrate is the CUDA engine's; docs/BENCH.md)")
        else:
            S.say(f"Once, with it stopped: {tools / 'abyss.sh'} --calibrate  tunes the CPU lane / PCIe split for this PC "
                  "(~10-15 minutes; +12% on an RTX 4090, issue #39)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
