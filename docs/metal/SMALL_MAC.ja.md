# abyss-metal を 16 / 24 / 32 / 36 GB の Mac で動かす設計（実装担当への指示書）

対象コード：`~/llm/apps/Abyss-metal-host`（branch metal-host、7c2a1b4）。参考：CUDA/HIP 版 `~/llm/apps/Abyss`（main、da58fda）、
llama.cpp `~/llm/apps/llama.cpp`（6e782a1）。どれも読んだだけで、変更していません。実機では何も動かしていません。

印：【確認】コードか GGUF ヘッダーで確かめたこと／【推定】計算や記憶による見積もり（実機で確かめる）。

## 0. 結論

1. **足りないのは 2 つ。** engram（PLE 表、11.52 GB）を GPU に常駐させない経路と、IQ 系のカーネル。どちらも今のコードの形にそのまま入る。
2. **要る型は 7 つで、Q2_K と Q3_K は要らない。** 7 本の UD ファイルが使う新しい型は IQ4_XS・IQ3_S・IQ3_XXS・IQ2_S・IQ2_XS・IQ2_XXS・IQ1_M だけ【確認】。
   「UD-Q2_K_XL」「UD-Q3_K_XL」も中身は IQ3/IQ4_XS と Q4_K。新しい型が出てくるのは専門家（gate/up/down）だけで、密な行列は既存の型で足りる。
3. **型を足す順番（小さい機種から。6 節）**：IQ2_XXS・IQ2_XS・IQ2_S・IQ3_XXS の 4 つで UD-IQ2_XXS（16 GB 機）が動く。IQ3_S を足すと UD-IQ2_M（24 GB 機）、IQ4_XS を足すと UD-Q3_K_XL・UD-IQ4_XS・UD-Q2_K_XL（32 GB 機）が動く。
   16 GB 機の UD-IQ2_XXS には IQ2_XXS・IQ2_XS・IQ2_S・IQ3_XXS の 4 つが要る。
4. **engram はホストで読む。** ホストが 1 トークンあたり 16 行（1 行 72 B、計 1152 B）を mmap から小さい共有バッファに写し、GPU は今と同じ式で量子化を戻す。
   出力のビットは今と同じになる（md5 で確かめられる）。1 トークンの遅れは、行の位置を計算してページを読む時間だけ【推定：ページキャッシュに当たれば数十 µs、SSD から読むと 0.1〜0.3 ms】。
   PLE は 1 層目（ple.layers=[1]）なので、0 層目を走らせている間に隠せる。
5. **メモリ（engram をホストで読み、ctx 8192、ubatch 512）**：36 GB は UD-Q4_K_XL が既定の上限のまま入る。32 GB は UD-IQ4_XS、24 GB は UD-IQ2_M か UD-Q2_K_XL。
   16 GB は UD-IQ2_XXS を「MTP なし・ctx 4096・ubatch 256」に絞っても 11.5 GB で、上限（約 11.45 GB【推定】）にわずかに届かない。
   `iogpu.wired_limit_mb` を上げる必要があり、試験扱いとする。
6. **既定値は実測から決める。** エンジンがヘッダーから必要量を正確に計算する（`--plan`）。それを `recommendedMaxWorkingSetSize`・搭載量・今空いている量と比べて、ファイル・engram の扱い・ubatch・ctx を選ぶ。
   start.sh にある 48 GB の決め打ち（start.sh:75-80）はやめる。

## 1. 対象ファイルの中身【確認：HF の範囲指定で先頭 12 MB だけ取り、ヘッダーを解析】

解析スクリプト：docs/metal/small_mac/hdr_parse.py と budget.py。どのファイルも 911 テンソルで、ヘッダーは約 11 MB（トークナイザーを含む）。
-00002 は全部 per_layer_token_embd（IQ4_NL、128 × 160,003,584、11,520,258,240 B）で、engram/…IQ4_NL.gguf_file と同じ。
ple.layers=[1]、ngram 3、heads_per_ngram 8、head_vocab_sizes は約 1000 万行 × 16。

役割ごとの「型 個数/GB」です（F32・F16・BF16 の小さいものは除く）。各役割で最後に出てくる Q4_K/Q5_K の 1 個は MTP 層（blk.40）。

| ファイル（00001 の大きさ） | 専門家 gate（up も同じ） | 専門家 down | 共有専門家 | attn | delta-net | hc | output | token_embd |
|---|---|---|---|---|---|---|---|---|
| UD-IQ1_M（10.83 GB） | IQ2_XXS 32/2.21, IQ1_M 8/0.47 | IQ2_XS 24/1.86, IQ2_S 8/0.69, IQ2_XXS 8/0.55 | Q5_K 120/0.09 | Q5_K 40/0.19 | Q4_K 60/0.57, Q8_0 30 | Q8_0 80/0.18, Q4_K 86/0.10 | Q4_K 0.29 | IQ4_NL 0.29 |
| UD-IQ2_XXS（11.88） | IQ2_XXS 24/1.66, IQ2_S 8/0.69, IQ2_XS 8/0.62 | IQ2_XS 24/1.86, IQ3_XXS 8/0.82, IQ2_S 8/0.69 | Q8_0 120/0.13 | Q6_K 40/0.22 | Q4_K 30/0.42, Q6_K 30/0.21 | Q8_0 80, Q4_K 86 | Q5_K 0.35 | IQ4_NL |
| UD-IQ2_M（15.09） | IQ3_XXS 32/3.29, IQ2_S 8/0.69 | IQ3_S 32/3.69, IQ3_XXS 8/0.82 | Q5_K 120/0.09 | Q8_0 40/0.29 | Q4_K 30, Q6_K 30 | Q8_0 80, Q6_K 80 | Q5_K 0.35 | IQ4_NL |
| UD-Q2_K_XL（16.16） | IQ3_XXS 40/4.11 | IQ3_S 24/2.77, IQ4_XS 16/2.28 | Q5_K 120 | Q8_0 40 | Q5_K 30/0.52, Q8_0 60/0.27 | Q8_0 160/0.36 | Q6_K 0.42 | IQ4_NL |
| UD-IQ3_XXS（17.21） | IQ3_XXS 24/2.47, IQ4_XS 8/1.14, IQ3_S 8/0.92 | IQ3_S 24/2.77, Q4_K 9/1.36, IQ4_XS 8/1.14 | Q8_0 120 | Q8_0 40 | Q6_K 30/0.62, Q8_0 60 | Q8_0 160 | Q6_K | IQ4_NL |
| UD-Q3_K_XL（19.36） | IQ3_S 24/2.77, IQ4_XS 16/2.28 | Q4_K 41/6.19 | Q8_0 120 | Q8_0 40 | Q8_0 90/1.07 | Q8_0 160 | Q6_K | IQ4_NL |
| UD-IQ4_XS（20.52） | IQ4_XS 40/5.70 | Q4_K 40/6.04 | Q8_0 120 | Q8_0 40 | Q5_K 30, Q8_0 60 | Q8_0 80, Q6_K 80 | Q6_K | **Q5_K 0.35** |
| （参考）UD-Q4_K_XL（24.72） | Q4_K 24/3.62, Q5_K 17/3.14 | Q6_K 24/5.28, Q5_K 17/3.14 | Q8_0 | Q8_0 | Q8_0 90 | Q8_0 160 | Q6_K | IQ4_NL |

ファイルごとの数字（GB）：

| ファイル | 新しく要る型 | MTP 層 blk.40 | token_embd | 専門家の合計 | 生成 1 トークンで読む量（密な部分＋専門家の 8/256） |
|---|---|---|---|---|---|
| UD-IQ1_M | IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S | 0.49 | 0.29 | 8.47 | 1.83 |
| UD-IQ2_XXS | IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS | 0.49 | 0.29 | 9.31 | 2.07 |
| UD-IQ2_M | IQ2_S, IQ3_S, IQ3_XXS | 0.49 | 0.29 | 12.47 | 2.23 |
| UD-Q2_K_XL | IQ3_XXS, IQ3_S, IQ4_XS | 0.49 | 0.29 | 13.27 | 2.52 |
| UD-IQ3_XXS | IQ3_XXS, IQ3_S, IQ4_XS | 0.49 | 0.29 | 14.18 | 2.70 |
| UD-Q3_K_XL | IQ3_S, IQ4_XS | 0.49 | 0.29 | 16.14 | 2.94 |
| UD-IQ4_XS | IQ4_XS（＋token_embd の Q5_K） | 0.59 | 0.35 | 17.45 | 2.66 |
| UD-Q4_K_XL | なし | 0.59 | 0.29 | 21.39 | 3.11 |

- データの並びは blk.0 … blk.39 → blk.40（MTP、テンソル番号 879〜908 が続いている）→ output → token_embd の順【確認】。
  MTP 層を常駐させない場合も、連続した 1 区間を外すだけで済む。
- 密な行列は Q4_K・Q5_K・Q6_K・Q8_0 で、今のカーネルで扱える。ただし Q4_K/Q5_K の `_cN` カーネルと、hc の Q4_K/Q6_K 用の速い経路はない（2.4 節）。
- zephel01/Qwen4-35B-A3B-ja-clean-GGUF は、同じファイルの 17 テンソルを Q8_0 に置き換えたもの。Q8_0 は扱えるので、追加の作業はない。
  ただし大きさが少し変わるので、必要量はファイル名ではなくヘッダーから計算する（5 節）。

## 2. 問 1：量子化の型

### 2.1 今の仕組み【確認】

- 型の判定：forward.mm:14-31 `gemv_kernel()`。forward.mm:106-125 で、すべての重みにカーネルがあるかを見る。ない型は「not handled」で止まる。
- 生成（decode）の GEMV：gemv.metal:158-190 `gemv_t<Q>`。1 レーンが 32 要素の単位 u を受け持ち、型ごとの部品は `Dq*::dot32(row, u, xv, sx)`（gemv.metal:8-117）。
  専門家は同じカーネルを ids 付きで使う（forward.mm:418-461、`batch = k`）。
- 専門家の gate＋up＋SwiGLU をまとめたもの：`GU_INST`（gemv.metal:262-310）。forward.mm:373-389 の `gu_kernel`/`gu_ok` は gate と up が同じ型のときだけ使う。
  使えない型は gate・up・swiglu を別々に流す（forward.mm:1018-1036）。ビットは同じ。
- prefill の GEMM：mm.metal の `Mq*::deq16(row, u, h, o[16])`（mm.metal:13-104）と `MM_ALL`（mm.metal:206-223）。専門家の GEMM は `MMID_ALL`（mm.metal:306-322）。
  forward.mm:1404-1426 `mm_kernel`、forward.mm:1655-1662 `idk`。カーネルがない型は列ごとの gemv に落ちる（forward.mm:1438-1448, 1673-1680, 1694-1697）。動くが遅い。
- MTP の多列カーネル（`_cN`）：forward.mm:504-508 で使える型が決まっている（F32/F16/BF16/Q8_0/Q6_K、gu は Q8_0/Q4_K/Q5_K）。それ以外は 1 列ずつに落ちる（ビットは同じ）。
  union（`_un`）は既定で切ってある（union_min=9、forward.h:171-173）。
- 埋め込み：model.mm:165 で token_embd は IQ4_NL だけを受け付ける。カーネルは ops.metal:6-13 `embed_iq4nl` と ops.metal:1030 の `_t` 版。

**結論：1 つの型を足す最小の作業は「Dq 構造体 1 つ＋GEMV_INST 1 行＋gemv_kernel の case 1 つ」。** これだけで decode も prefill もすべての経路が動く（遅い経路を含む）。
速くするには Mq 構造体＋MM_ALL/MMID_ALL（prefill）と GU_INST（decode の gate/up）を足す。どれも IQ 型の 256 要素のブロックが「32 要素の単位 × 8」に分かれるので、今の u/h の形にそのまま合う。

### 2.2 ブロックの形と参照先（数式は llama.cpp と同じにする）

参照：llama.cpp `ggml/src/ggml-metal/kernels/dequantize.h:582-790`（`dequantize_*`）、表は `ggml/src/ggml-common.h`（ksigns_iq2xs:513、iq2xxs_grid:560、iq2xs_grid:627、iq2s_grid:758、iq3xxs_grid:1017、iq3s_grid:1052、IQ1M_DELTA:1133、iq1s_grid:1135、iq1s_grid_gpu:1650）。
CUDA 版も同じ表を `third_party/ggml/ggml-common.h` からそのまま使っている（src/kernels/cuda/iq_kernels.cu:1-15）。

| 型 | バイト / 256 | 32 要素（単位 u）の中身 | 値 | 表 | 作業量の見込み |
|---|---|---|---|---|---|
| IQ4_XS | 136 | d f16、scales_h u16、scales_l[4]、qs[128]。単位 j は qs+16j。バイト i に要素 i と i+16 が入る（IQ4_NL と同じ） | d·(ls−32)·kvalues_iq4nl[q]。ls = 6 ビット（下位 4 ＋ 上位 2） | 既存の kvalues_iq4nl | 0.5 日 |
| IQ3_S | 110 | d、qs[64]、qh[8]、signs[32]、scales[4]。単位 j：qs 8 個（9 ビット目は qh[j]）、signs 4 バイト、scale は 4 ビット | d·(1+2s)·grid·±1 | iq3s_grid 512×u32 | 1 日（表の用意を含む） |
| IQ3_XXS | 98 | d、qs[64]（表の番号）、その後ろに 8×u32（7 ビットの符号番号 × 4 ＋ 4 ビットの scale） | d·(0.5+s)·0.5·grid·±1 | iq3xxs_grid 256×u32、ksigns | 0.5 日 |
| IQ2_S | 82 | d、qs[32]（表の下位 8 ビット）、signs[32]、qh[8]、scales[8] | d·(0.5+s)·0.25·grid·±1 | iq2s_grid 1024×u64 | 0.5 日 |
| IQ2_XS | 74 | d、qs[32]×u16（9 ビットの表の番号 ＋ 7 ビットの符号番号）、scales[8]（16 要素ごとに 4 ビット） | 同上 | iq2xs_grid 512×u64 | 0.5 日 |
| IQ2_XXS | 66 | d、単位ごとに u16×4 = 表の番号 4 バイト ＋ u32（符号番号 7 ビット × 4、scale 4 ビット） | 同上 | iq2xxs_grid 256×u64 | 0.5 日 |
| IQ1_M | 56 | qs[32]、qh[16]、scales[8]。d は scales の 4 個の u16 の上位 4 ビットをつないだ f16 | dl·grid＋ml（delta 0.125） | iq1s_grid_gpu 2048×u32 | 1 日 |
| Q2_K / Q3_K | – | 対象ファイルに出てこない | – | – | 0（作らない） |

- 揃え：66・74・82・98・110 B のブロックは 2 バイト単位の揃えしかない。u32 で読まず、llama.cpp と同じく u16 を 2 つつなぐ。IQ4_XS は 136 B で 8 バイト揃え。
- 表は新しいヘッダー `metal/shaders/iq_tables.h` に、ggml-common.h から写す。MIT ライセンスなので、出典とライセンスの文をファイルの先頭に書く。（CUDA 版はすでに third_party/ggml/ggml-common.h を同梱して同じ表を使っている。Abyss も MIT なので、同じやり方でよい）
  今のコードは「考え方だけ参考にした独自のコード」としている（mm.metal:2-5）。表はデータなので写すしかない。この点は利用者に一言確かめる。
- 符号は ksigns_iq2xs[7 ビット] で 8 ビットに広げ、kmask_iq2xs で 1 要素ずつ見る（llama.cpp と同じ）。

### 2.3 型ごとに作るもの

| 部品 | 使う場所 | 必須か |
|---|---|---|
| `Dq<T>::dot32` ＋ `GEMV_INST("gemv_<t>")` ＋ forward.mm:14 の case | decode、専門家（ids）、すべての逃げ道 | **必須** |
| `GU_INST("gemv_gu_<t>")` ＋ forward.mm:373 の case | decode の専門家 gate/up（1 dispatch で済む） | 速さ。gate と up が同じ型の層だけ |
| `Mq<T>::deq16` ＋ `MM_ALL`・`MMID_ALL` ＋ forward.mm:1404 と :1655 の case | prefill の専門家 GEMM | **事実上必須**（ないと prefill は列ごとの gemv で、M3 Max で約 190 tok/s：README.ja.md:224） |
| `_cN`・`_un` | MTP の検証列 | 不要。新しい型は専門家だけで、専門家は列ごとに回す（forward.mm:1009-1016, 1038-1043） |
| `embed_q5_k`（と `_t`）＋ model.mm:165 の緩和 | UD-IQ4_XS の token_embd | UD-IQ4_XS だけで必須 |

- Dq の最初の版は表を constant メモリから読む（llama.cpp の `dequantize_*` と同じ）。
  llama.cpp の gemv は表を threadgroup メモリに写してから使う（mul_mv.metal:2035-2045）。速さの段階（2.4）で `gemv_tg_t<Q>` を作り、先頭で表を写す。
  threadgroup メモリは最大 iq1s 用の 8 KB（2048 × u32）と ksigns の 128 B で、上限 32 KB に収まる。
- 専門家の down は K=512 なので、1 行は 16 単位しかなく、1 simdgroup の半分のレーンが空く。今の Q4_K/Q6_K の down も同じ形。
  速くするなら、llama.cpp の split（`FC_mul_mv_split`、mul_mv.metal:2017-2024）のように 1 simdgroup で 2 行を回す。
- mm の W タイルは half（mm.metal:6-7）。IQ の値（grid ≤ 62 × d × scale）は half に収まる。

### 2.4 速さの段階（正しさが揃ってから）

1. 表を threadgroup メモリに置く版の gemv と gu。
2. K=512 の down で 1 simdgroup に 2 行。
3. 密な Q4_K/Q5_K 用の `GEMV_NC_ALL`（gemv.metal:915-921 に 2 行、forward.mm:505 に型を追加）。小さい量子化は delta-net と attn が Q4_K/Q5_K/Q6_K なので、MTP の検証で効く。
4. hc の Q4_K/Q6_K（IQ1_M・IQ2_XXS・IQ2_M の hc の半分）は、今は遅い経路（forward.mm:705-718：gemv＋hc_lo＋gemv＋hc_combine）を通る。必要なら `hc_up8_t`（gemv.metal:755-799）を K 系にも実体化する。

### 2.5 どこまで一致すればよいか

- **量子化を戻した値は完全に一致させる。** テスト用の `dq_<t>` カーネル（行を float で書き出す）を足し、C で書いた参照（ggml の `dequantize_row_*` を tests/kernels.mm:117 の `dequant()` に写す）とビット単位で比べる。
  比べるのは、乱数のブロック（tests/kernels.mm:205 の `qrows`。IQ はどのバイト列でも正しいブロックになるので、d だけ小さくする）と、実ファイルから取った 1000 行。
  式の掛け算の順番も ggml と同じにする（例：`d * (0.5f + s) * 0.25f` を先に計算して、grid と符号を掛ける）。
- **GEMV は今の基準のまま**：倍精度の参照との相対誤差 1e-5 以下（tests/kernels.mm:243-276）。scale を和の外に出すので、ビットは「戻してから内積」とは一致しない。足す順番は固定なので、Metal 版どうしの md5 は一致する。
- **mm と mm_id** は今の test_mm・test_mm_id の基準（half のタイル）。
- **モデル全体**は同じファイルの llama.cpp（Metal）と比べる。STAGE1.ja.md:106-109, 124 と同じで、7 本で 1 位の一致率の差が −1.0 ポイント以内、KL の差が ±0.003 以内または ±10% 以内。
  llama.cpp の値は `metal/tools/llama_baseline.sh` の M・E を差し替えて取る。
- **CUDA 版とはビットで比べない。** CUDA 版は活性を q8_1 に量子化してから内積を取る（iq_kernels.cu:3、llama.cpp の vecdotq）。
  一致するのは量子化を戻した値だけ（CUDA 版の iq_parity.cpp:1-6 も、値の一致と活性の丸め程度の差を基準にしている）。
  CUDA 版の `tools/iq_fixture.py`（gguf-py で実際の行を戻す）は、値の参照を作るのにそのまま使える。

## 3. 問 2：engram（PLE 表）を常駐させない

### 3.1 今の読み方【確認】

- 表はファイルごと no-copy の MTLBuffer にし（model.mm:168-179、mtl.mm:144-158）、residency set に入れる（mtl.mm:191-206）。11.52 GB が常駐量に入る。
- decode：0 層目のあと、`l.ple` の層（il=1）で `ple()` を呼ぶ（forward.mm:1158 → 1082-1111）。`ple_gather` が 16 個の threadgroup（`nh = hpn·(ngram−1)` = 16）で、
  hist[p−2..p] から行の番号を計算する（ops.metal:762-780 の `ple_row`：64 ビットの掛け算と xor、`% size[hh] + off[hh]`、eos で切る）。
  行（128 個の IQ4_NL ＝ 72 B）を戻して emb_ に入れ、ple_key・ple_value の GEMV と ple_mix に渡す。
- prefill：`ple_ub()`（forward.mm:1715-1739）が `ple_gather_t` を (16, T) の格子で流す。T トークン × 16 行。
- MTP：MTP 層（blk.40）に PLE はない（model.mm:101）。ただし検証の列 q+2 は、下書き d（GPU が hist[q+2] に書く、main.mm:697）の行を読む。
- 1 トークンで読むのは 16 × 72 B = 1152 B。表全体は 11.5 GB。行は頭ごとに約 720 MB の区間に散らばるので、16 行はほぼ必ず別々のページ（16 KB）に当たる。

### 3.2 「常駐させない no-copy バッファ」は使えない見込み【推定、手順 0 で確かめる】

Metal は、command buffer が使うバッファを丸ごと常駐させてから実行する。residency set から外しても、使った時点で 11.5 GB 全体が固定される見込み。
部分的に常駐させるには sparse／placement sparse のバッファが要る（新しい macOS だけ）。macOS 15 と M1〜M3 を対象にする限り使えない。
そこで、**ホストが必要な行だけを小さい共有バッファに写す**形にする（CUDA 版と同じ考え方）。
CUDA 版はホストで番号を計算し、SSD から直接読み、行のキャッシュを持つ（include/strata/kernels/ngram.hpp:1-22, 122-134、src/core/qwen35_fast_path.cu:663-667）。

### 3.3 設計

- **staging バッファ**：`ple_stage_`（Shared）。形は `[slot][col][16][row_bytes]`。decode と MTP 用に 4 slot × NCOL（8）列で 37 KB。prefill 用に 2 slot × ub 列で、ub 2048 なら 4.7 MB。
- **新しいカーネル** `ple_gather_staged`（と `_t`）：番号は計算せず、staging の行を同じ `dq_iq4nl`（ops.metal:783-787）で emb_ に戻す。emb_ のビットは今と同じになる。
- **ホスト側の番号計算**：`ple_row` を C++ に写す（`metal/host/ple_host.cpp`）。eos の扱いはそのまま（自分自身の eos では切らない。前のトークンに eos があれば、それとそれより前を eos にする）。
- **読み方**：
  - (a) ページキャッシュに当たる場合：mmap から memcpy する。`madvise(MADV_RANDOM)` を付ける。
  - (b) 外れる場合：GCD の `dispatch_apply` で 16 行を並列に読む（mmap に触る、または pread）。
  - (c) 行キャッシュ：CLOCK 方式、既定 64 MB（約 90 万行）。CUDA 版の既定は 1M 行（ngram.hpp:134）。
  - (d) RAM に余裕がある機種（48 GB 以上で engram を GPU に置かない場合）には `ABYSS_PLE_RAM=1` を用意する。表全体を、固定しない通常のメモリに読み込む。
  - CUDA 版の判断は「統合メモリでは RAM 版を切る」（qwen35_fast_path.cu:763-770）。Mac では空きメモリで決める（5 節）。
- **同期**：MTLSharedEvent `pev_`（GPU → ホスト）と `pgate_`（ホスト → GPU）。encode() の中で PLE 層の直前に次を入れる。
  ```
  [enc_ endEncoding]; [cb_ encodeWaitForEvent:pgate_ value:v]; enc_ = 新しい encoder; hz_.reset();
  ```
  待ちは同じ command buffer の encoder の間に置く。Engine::end は enc_ を閉じるので、呼び出し側の enc は使わない（forward.mm:318-323）。
  ホストは行を書き終えたら `pgate_.signaledValue = v` を立てる。今の `gate()`／`open_gate()`（forward.h:113-121）と同じ仕組みで、場所だけが違う。
- **トークンをホストが知る時点と、隠せる量**：

| 経路 | 行の番号に要るトークン | ホストが知る時点 | 隠せる量 |
|---|---|---|---|
| prefill（encode_ub） | プロンプト（hist に memcpy 済み、main.mm:468） | 符号化の前 | すべて。ubatch k+1 の行を、GPU が k を走らせている間に読む。slot は 2 つ |
| decode、サンプリング（`sm`） | ホストが選んだトークン | `pick()` のあと（main.mm:516-518） | 行を書いてから open() する。0 層目の間に隠れる |
| decode、greedy | GPU の argmax（`out(t&1)`、hist に GPU が書く） | 前の cb が終わったとき | 前の cb の終わりに listener（`MTLSharedEventListener`）で番号を計算して写す。GPU は次の cb の embed と 0 層目を先に走らせる |
| MTP の検証（main.mm:681-705） | 列 q+1 は既知、列 q+2 は下書き d | 下書きを書いた直後 | 下書きのあと `pev_` を signal する。ホストが d を読み、2 列分を写して gate を開ける。この待ちは隠せない（1 回あたり wake＋数十 µs） |
| prefix の再利用 | hist[L−2..] | 復元の時点 | ple_ring_ はスナップショットに入っている（forward.mm:1205-1210）。行キャッシュは要求をまたいで残るので、同じ会話では当たりやすい |

- **遅れの見積もり**【推定】：
  - decode では 1 トークン 1152 B。番号の計算と memcpy で 10 µs 未満。listener が起きるのに 20〜100 µs。SSD から読む場合は、16 ページを並列に読んで 0.1〜0.3 ms。
  - 0 層目（GDN）の時間は 1 トークンの約 1/41 で、小さい機種なら 25〜50 ms の 1/41 ＝ 0.6〜1.2 ms。ほとんど隠れる。
  - prefill は T=2048 で 32768 行（2.4 MB）。キャッシュがすべて外れると最大 32768 ページ（16 KB × 32768 ＝ 0.5 GB）を読む。
    並列読みで 0.1〜0.3 秒、GPU 側は小さい機種で 10 秒前後なので、重ねれば見えない。
  - MTP は 1 回あたり 0.05〜0.3 ms（小さい機種の 1 回 30〜50 ms の 1% 未満）。
- **ページを追い出されたとき**：常駐させていないので、macOS は表のページを自由に捨てる。16〜24 GB 機ではページキャッシュがほとんど残らず、毎トークン SSD から読む前提で作る。
  対策：(c) の行キャッシュ。prefill の前に `madvise(MADV_WILLNEED)` を行ごとのページ範囲に出す。遅れの記録（p50/p99、「GPU が gate で待った時間」）を `TIME` の行に足す。
  いま main.mm:157-166 は enc・wait・gpu・gap・wake を出しているので、ここに `ple_wait` を足す。
- **token_embd**（0.29〜0.35 GB）は 1 トークン 1 行（1152 B）で、同じ仕組みでホストに出せる。ただし embed は cb の最初の処理なので、遅れは隠せない。16 GB の「絞った構成」だけで使う任意の機能とする。
- **モード**：`ABYSS_PLE=gpu|host|auto`（既定は auto、5 節）。gpu は今の動き。host では表を wrap も track もしないので、`tracked_bytes()` から外れる（main.mm:1013）。

## 4. 問 3：メモリの予算【推定：上限の値と OS の取り分】

作業用バッファは forward.mm:130-262 の確保をそのまま数えた（docs/metal/small_mac/bufcalc.py）。

| ctx | ubatch | scratch | KV（11 層） | GDN の状態 | 合計 |
|---|---|---|---|---|---|
| 8192 | 2048 | 0.99 GB | 0.24 | 0.13 | 1.37 GB |
| 8192 | 1024 | 0.51 | 0.24 | 0.13 | 0.88 |
| 8192 | 512 | 0.26 | 0.24 | 0.13 | 0.64 |
| 4096 | 256 | 0.14 | 0.12 | 0.13 | 0.39 |

- prefix のスナップショットは 1 個 66.4 MB（既定 6 個、確保は 7 個）。staging は 5 MB 以下。KV と状態の合計（ctx 8192）は 374 MB で、mac_compat.md の 377 MB と合う。
- `recommendedMaxWorkingSetSize` の見込み：32 GB 以下は搭載量の 2/3、36 GB 以上は 75%。16 → 11.45 GB、24 → 17.18、32 → 22.9、36 → 29.0、48 → 38.65、64 → 51.5（開発機の実測は 53,084 MB ＝ 55.7 GB で、式より大きい）。

常駐量（GB。A：engram を GPU、ctx 8192・ub 512／B：engram をホスト、ctx 8192・ub 512／C：B ＋ MTP 層なし ＋ token_embd をホスト ＋ ctx 4096・ub 256）

| ファイル | A | B | C |
|---|---|---|---|
| UD-IQ1_M | 23.0 | 11.5 | 10.5 |
| UD-IQ2_XXS | 24.0 | 12.5 | 11.5 |
| UD-IQ2_M | 27.3 | 15.7 | 14.7 |
| UD-Q2_K_XL | 28.3 | 16.8 | 15.8 |
| UD-IQ3_XXS | 29.4 | 17.9 | 16.8 |
| UD-Q3_K_XL | 31.5 | 20.0 | 19.0 |
| UD-IQ4_XS | 32.7 | 21.2 | 20.0 |
| UD-Q4_K_XL | 36.9（ub 2048 で 37.6） | 25.4 | 24.2 |

機種ごとの推奨。「OS 側」は macOS とほかのアプリに残る量（＝搭載量 − 常駐量）。Python のサーバー（約 0.4 GB【推定】）と行キャッシュはここから使う。

| 搭載量 | 上限（見込み） | 推奨 | 常駐量 | 上限を上げるか | OS 側 | 生成の見込み（MTP なし） |
|---|---|---|---|---|---|---|
| 16 GB | 11.45 | UD-IQ2_XXS、C（試験扱い） | 11.5 | 要：`iogpu.wired_limit_mb=12800` | 4.5 GB（実際は 3.5 GB ほど） | M1（68 GB/s）で約 21 tok/s |
| 16 GB（上げない場合） | 11.45 | UD-IQ1_M、C | 10.5 | 不要 | 5.5 | 品質は低い |
| 24 GB | 17.18 | UD-IQ2_M、B（または UD-Q2_K_XL、B） | 15.7（16.8） | 不要（Q2_K_XL は余裕 0.4） | 8.3（7.2） | M2/M3（100 GB/s）で約 29（25） |
| 24 GB（質を上げる） | 17.18 | UD-IQ3_XXS、C | 16.8 | 不要だが余裕 0.4、上げるなら 19000 | 7.2 | 約 24 |
| 32 GB | 22.9 | UD-IQ4_XS、B（または UD-Q3_K_XL） | 21.2（20.0） | 不要 | 10.8 | M1/M2 Pro（200 GB/s）で約 48 |
| 32 GB（Q4_K_XL） | 22.9 | UD-Q4_K_XL、B | 25.4 | 要：27500 | 6.6 | 約 41 |
| 36 GB | 29.0 | UD-Q4_K_XL、B（ub 2048 で 26.1） | 25.4 | 不要 | 10.6 | M3 Pro（150 GB/s）で約 31 |
| 48 GB | 38.65 | UD-Q4_K_XL、B（空きがあれば A） | 25.4（A 37.6） | 不要 | 22.6（A 10.4） | M3 Max 30 コアで約 60 |
| 64 GB | 51.5〜55.7 | UD-Q4_K_XL、A（今と同じ） | 37.6 | 不要 | 26 | 約 80（実測） |

- 生成の見込みは「公称帯域 × 0.64 ÷ 1 トークンで読む量（1 節の表）」で出した。0.64 は M3 Max の実測（80 tok/s × 3.2 GB ÷ 400 GB/s）から取った。
  小さい GPU で IQ の戻しが計算で頭打ちになると、これより下がる（6 節のリスク）。
- B と C では、engram のページキャッシュが「OS 側」の空きを使う。捨てられるメモリなので、足りなくなるのは速さだけで、止まりはしない。
- `maxBufferLength`（搭載量の 55〜60% の見込み）は、16 GB 機では 11.88 GB のファイル 1 本より小さい見込み。**重みの wrap を分割する**（手順 1）。
  llama.cpp と同じく、最大のテンソル（output 0.42 GB）の分だけ重ねて分ける（ggml-metal-device.m:2374-2386）。分割した区間の重なりを `tracked_bytes()` に二重に数えないようにする。
- C では、MTP 層（blk.40）と token_embd を wrap の区間から外す（1 節：データは後ろの方に続いている）。

## 5. 問 4：既定値を実測から決める

### 5.1 測るもの

- エンジンに `--probe` を足す：JSON 1 行で次を出す。
  - `hw.memsize`
  - `recommendedMaxWorkingSetSize` と `maxBufferLength`（main.mm:836-856 の log_system がすでに読んでいる）
  - `iogpu.wired_limit_mb`
  - 空き（`host_statistics64` の free＋inactive＋speculative＋purgeable。start.sh:107-111 の `free_mb` と同じ定義）
  - `vm.swapusage`
  - `gpu_cores`（mtl.mm:44-56）と GPU ファミリー
- `--plan --model M [--ple E] [--max-context C]`：ヘッダーだけを読み、モード A/B/C と ub 2048/1024/512/256 の組ごとに、正確な常駐量を JSON で出す。
  Engine::init の確保の式を「大きさだけ数える」関数に分けて、両方から使う。ファイルの大きさの代わりに、wrap する区間の合計を使う。

### 5.2 決め方（エンジンの `ABYSS_AUTO`、既定でオン。環境変数を明示した項目はそれを優先する）

1. `reserve = max(3.5 GB, 0.2 × 搭載量)` を macOS とアプリに残す。`budget = min(rec_ws, 搭載量 − reserve)`。
   rec_ws を超えて搭載量 − reserve 以内なら、今の案内（main.mm:1046-1050）を出す。ただし今の「必要量＋2 GB＋6 GB ≤ 搭載量」という条件（main.mm:1046）は、この reserve に置き換える。
2. engram：`need_A ≤ budget − 1 GB` かつ `空き ≥ need_A − （すでにキャッシュにある分）＋ 2 GB` なら gpu。そうでなければ host。
   host で `空き ≥ 表 ＋ 4 GB` なら `ABYSS_PLE_RAM=1`。
3. ubatch：2048 → 1024 → 512 → 256 の順に、`need ≤ budget` になる最大を取る。さらに GPU が小さい機種では上限を付ける：10 コア以下は 512、16 コア以下は 1024。
   ub_split は最初の prefill の cb ごとの GPU 時間（main.mm:187 で取っている）で調整する。0.5 秒を超えたら半分にし、1 層まで下げても超えるなら ubatch を半分にする。
4. ctx：8192 のまま。入らないときだけ 4096 にし、その旨を 1 行出す。
5. それでも入らなければ C（MTP なし・token_embd をホスト）にする。それでもだめなら「このファイルには小さすぎる。より小さいファイルは …」と出して止まる。
- 決めた内容と理由は 1 行で出す。例：`auto: engram host (need_A 37.6 GB > budget 36.6 GB), ubatch 512 (10 GPU cores), ctx 8192`。
  ABYSS_LOG の `engine` の記録にも `*_src=auto` で残す（main.mm:999-1010 の形）。

### 5.3 start.sh

- start.sh:75-84 の 48 GB の決め打ちを消す。代わりに `--probe` を走らせ、手元の GGUF それぞれに `--plan` を走らせ、budget に入る最も大きいファイルを選ぶ。
- ダウンロード前の案内用に、HF の tree API（大きさが入っている）から作った「ファイル → 常駐量 A/B/C」の表（この文書の 4 節の数字を `--plan` で作り直したもの）を同梱する。
  搭載量と rec_ws から「あなたの Mac には UD-IQ2_M（15.1 GB）」と案内する。決め手は実測の上限と表の常駐量で、機種名ではない。
- 今の空きの確認（start.sh:101-121）は、ファイルの大きさではなく `--plan` の常駐量と比べるように直す。

## 6. 問 5：作業の順番と合否の条件

**優先順位（2026-12-12 決定）**：16 GB の Mac まで Abyss で動かす（「制限があるから llama.cpp を使って」とは案内しない）。持っている人の多い小さい機種から先に動かす。順番は、手順 0〜3（土台：engram をホストで読む、重みのバッファの分割。36 GB と 48 GB はここで使える）→ 手順 4（16 GB：UD-IQ2_XXS が使う 4 つの型を一度に）→ 手順 5（24 GB：＋IQ3_S で UD-IQ2_M）で一区切り（ここまでで 16 GB 以上のすべての Mac で動く。32 GB 機も UD-IQ2_M を使える）。手順 6（32 GB で質を上げる：＋IQ4_XS）と手順 7（IQ1_M：16 GB で上限を上げたくない人向け）は、要望が来てから。8 GB 機はどの型でも収まらないので対象外。

**合格の線（2026-12-12 決定）**：小さい Mac は「動くこと」と「それなりに使えること」が目標。Mac の利用者も無理のある構成だと分かっている。正しさ（2.5 節の top-1・KL）は譲らないが、速さは汎用の部品（Dq と GEMV_INST、既存の fallback）だけで、同じファイルの llama.cpp の 8 割ほど出ていればよい。型ごとの速い経路（手順 8）は、遅いという報告が来てから。

実機は M3 Max 64 GB の 1 台だけ（ほかの Mac は利用者の報告）。小さい機種は `ABYSS_TEST_WSET_MB`（main.mm:1021-1023、既存）と、新しく作る `ABYSS_TEST_MEM_MB`・`ABYSS_TEST_MAXBUF_MB` で真似る。
M1〜M3（Apple7〜9）で動くことが条件なので、M5 だけの機能は使わない。

| # | 作業 | 合否の条件 |
|---|---|---|
| 0 | 下調べ：(a) engram の no-copy バッファを residency set から外し、1 トークン流したあとの `vm_stat` の wired を見る。(b) 今の `TIME`（greedy と sampled）の gap と wake を記録する | (a) で 11.5 GB が固定されれば 3.2 節が正しい。結果を記録する。(b) の値が gate の費用の基準になる |
| 1 | 重みの wrap を分割する（maxBufferLength）。常駐量は区間の合計で数える | `ABYSS_TEST_MAXBUF_MB=4096` で UD-Q4_K_XL の gen_ja／gen_code／p4k の md5 が今と一致。`ABYSS_MEM=1` の合計がファイルの大きさと 1% 以内で合う |
| 2 | engram をホストで読む（staging、`ple_gather_staged`、ホストの番号計算、gate は cb の先頭） | (i) 単体テスト：C++ の ple_row と GPU の ple_row が、eos を混ぜた乱数の hist 1 万件で一致。staged と今の gather で emb_ がビット単位で一致。(ii) `ABYSS_PLE=host` と `gpu` で、出力の md5 と `ABYSS_STATE_MD5` が一致（MTP あり／なし、sampled、prefill の ub 512/2048）。(iii) `ABYSS_PREFIX=1 ABYSS_PREFIX_CHECK=1` が通る。(iv) host では `ABYSS_MEM` に engram が出ない |
| 3 | 遅れを隠す（PLE 層の前で待つ、listener、行キャッシュ、prefill の先読み） | M3 Max で生成の tok/s が gpu モードの −2% 以内（MTP なし）、−3% 以内（MTP あり）。`sudo purge` の直後でも p99 の `ple_wait` が 0.5 ms 未満。prefill の tok/s が −2% 以内 |
| 4 | 16 GB 機：IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS（Dq、GEMV_INST、`gemv_kernel` の case、テスト用の `dq_` カーネル、iq_tables.h）と、4 節の C（MTP 層を読み込まない、token_embd をホスト、ctx 4096・ub 256） | 単体テスト：戻した値が C の参照とビット単位で一致（乱数のブロックと、実ファイルの 1000 行）。gemv は 1e-5、mm と mm_id は既存の基準。UD-IQ2_XXS の 7 本で、llama.cpp（同じファイル）と比べて 2.5 節の基準を満たす。C を `ABYSS_TEST_MEM_MB=16384` で真似て起動できる |
| 5 | 24 GB 機：＋IQ3_S | 同じ単体テスト。UD-IQ2_M で 7 本が基準を満たす。**ここで一区切り** |
| 6 | 【要望が来てから】32 GB 機で質を上げる：＋IQ4_XS と `embed_q5_k`（UD-IQ4_XS の token_embd が Q5_K） | 同じ単体テスト。UD-Q3_K_XL、UD-IQ4_XS、UD-Q2_K_XL、UD-IQ3_XXS で 7 本が基準を満たす |
| 7 | 【要望が来てから】IQ1_M（16 GB で上限を上げない場合） | 同上。UD-IQ1_M（llama.cpp でも質が低いので、llama.cpp との差だけを見る） |
| 8 | 速さ（2.4 節の 1〜4） | 各変更で md5 が前の版と一致（足す順番を変えないもの）、または 7 本の基準を満たす。生成と prefill の tok/s を、同じファイルの llama.cpp と並べて記録する |
| 9 | `--probe`、`--plan`、`ABYSS_AUTO`、start.sh の書き換え | `ABYSS_TEST_MEM_MB` と `ABYSS_TEST_WSET_MB` で 16／24／32／36／48／64 GB を真似る。選ばれた組（ファイル、モード、ub、ctx）が 4 節の表と一致し、理由の 1 行が出る |
| 10 | ub_split の自動調整（タイムアウト対策） | M3 Max で `ABYSS_UBATCH=2048 ABYSS_UB_SPLIT=0`（以前タイムアウトした組、PREFILL_GEMM.ja.md:437）でも、自動調整で失敗せずに prefill が終わる。出力の md5 は分け方によらず同じ |
| 11 | 利用者向けの確認手順（`abyss-metal-test` を配布物に入れる、`ABYSS_LOG=1` のログを集める） | M1/M2 の 16〜24 GB 機の報告で、単体テストがすべて通り、`auto:` の行と `TIME` の行がそろう |

### リスク

- **小さい GPU での command buffer のタイムアウト**（8〜10 コア）：今の既定（ub 2048 × 10 層）で 1 個 2〜3 秒の見込み【推定、mac_compat.md 3.1】。
  IQ の mm_id は Q4_K より戻しが重いので、さらに延びる。手順 10 の自動調整と、GPU コア数で上限を付ける既定（5.2 節の 3）で避ける。
  画面を描いている GPU では「Impacting Interactivity」で止められることもある。
- **小さい型のカーネルが計算で頭打ちになる**：IQ2 系は 1 要素あたりの表引きと符号の処理が多い。M1 の 8 コアでは帯域を使い切れない可能性がある。
  表を threadgroup メモリに置く版（2.4 節の 1）と、llama.cpp の tok/s との比較で確かめる。M3 Max で llama.cpp の 0.8 倍を下回るなら、先に直す（合格の線）。
- **16 GB は実用の境目**：固定メモリが 12 GB を超え、macOS に 3.5 GB ほどしか残らない。ブラウザーを開くと圧縮とスワップが起きる。
  試験扱いとし、README で「ほかのアプリを閉じる」「上限は再起動で戻る」と書く。
- **engram のページを追い出す**：3.3 節。`ple_wait` を記録し、p99 が大きければ行キャッシュを大きくする。
- **MTP の検証は待ちが 1 回増える**：受理率が低い文章では、MTP なしより遅くなる可能性がある。手順 3 で計る。ABYSS_AUTO は小さい機種（C）では MTP を切る。
- **表のライセンス**：ggml-common.h の表（MIT）を写す。出典を書く（2.2 節）。
- **gate と up の型が層ごとに違うファイル**：gu と gid（forward.mm:1661）は同じ型を前提にしている。対象ファイルでは個数がそろっている【確認：表】が、層ごとの一致は `--tensors` で確かめる。違えば逃げ道（別々に流す）で動く。
- **実機が 1 台**：M1・M2 の Apple7/8 での速さと上限の値は、利用者の報告に頼る。上限の見込み（2/3 と 75%）は新しい macOS で違う可能性がある（開発機は 81%）。だから式ではなく実測の値で決める。

## 7. 16〜24 GB の Mac（やり方・使い方・制限）

16 GB は手順 4（と 7）、24 GB は手順 5 で対応する。README とリリースノートに書く内容を先にまとめておく。数字は 4 節の見積もりで、実機では確かめていない。

### 7.1 今の状態

- 今の abyss-metal は 16〜24 GB の Mac では動かない。start.sh がメモリを確かめて止める（--force で飛ばしても、エンジンが起動時の検査で断る）。
- 対応するファイル：unsloth の小さい量子化（UD-IQ2_XXS・UD-IQ2_M・UD-Q2_K_XL・UD-IQ3_XXS）と、日本語向けの
  zephel01/Qwen4-35B-A3B-ja-clean-GGUF（同じ量子化に、日本語の混入を抑えたテンソルを Q8_0 で上書きしたもの。追加の作業はない）。

### 7.2 Abyss で対応するときのやり方

- 型：16 GB は手順 4（IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS）、24 GB は手順 5（＋IQ3_S）。IQ1_M（手順 7）は質が低いので、16 GB で上限を上げたくない人向け。
- engram は手順 2〜3 のホスト読み（必須）。16 GB はさらに 4 節の C（MTP 層を読み込まない、token_embd もホスト、ctx 4096、ubatch 256）。
- 重みのバッファの分割（手順 1）が必須。16 GB では、1 本のバッファの上限（maxBufferLength）がファイル 1 本より小さい見込み。
- 既定値は `ABYSS_AUTO`（5 節）が、実際の上限と空きメモリから選ぶ。機種名では決めない。

### 7.3 使い方（対応したときの想定）

| 搭載量 | ファイル | 起動 | 上限を上げる設定 |
|---|---|---|---|
| 24 GB | UD-IQ2_M（または UD-Q2_K_XL）、日本語なら ja-clean の同じもの | `./start.sh --model <gguf> --ple <engram>`（auto が B を選ぶ） | 不要 |
| 24 GB（質を上げる） | UD-IQ3_XXS | 同上（auto が C を選ぶ） | 余裕 0.4 GB。足りなければ `sudo sysctl iogpu.wired_limit_mb=19000` |
| 16 GB | UD-IQ2_XXS | 同上（auto が C を選ぶ） | 要：`sudo sysctl iogpu.wired_limit_mb=12800` |
| 16 GB（上げない） | UD-IQ1_M | 同上 | 不要（質は大きく落ちる） |

- `iogpu.wired_limit_mb` は再起動で元に戻る。start.sh は値を変えない（利用者が自分で打つ）。足りないときはエンジンが必要な値を 1 行で示す（main.mm の起動時の検査）。

### 7.4 制限（README とリリースノートに書く内容）

- **質**：IQ2 系は Q4 より答えの質が落ちる。IQ1_M は大きく落ちる。混ざる文字の数は ja-clean の README の表を参照（どの量子化でも抑えられているが、文章の質は測っていない）。
- **メモリの残り**：16 GB は macOS とほかのアプリに 3.5 GB ほどしか残らない。ブラウザを開いたまま使うのは無理。24 GB は 7〜8 GB で、ブラウザは数タブまで。
  開発しながら使うなら 32 GB 以上（このための優先順位）。
- **上限を上げる危険**：`iogpu.wired_limit_mb` を上げすぎると、macOS 自体のメモリが足りなくなり、固まったり再起動したりすることがある。4 節の値より上げない。
- **速さ**：見込みは 16 GB（M1、68 GB/s）で約 21 tok/s、24 GB（M2/M3、100 GB/s）で 25〜29 tok/s。小さい GPU では IQ の戻しが計算で頭打ちになり、これより下がることがある。
  MTP は使わない（16 GB）。文脈は 4096（16 GB）か 8192（24 GB）まで。
- **engram の読み出し**：メモリが足りなくなると engram のページが捨てられ、SSD から読み直す。1 トークンで 1 KB ほどなので止まりはしないが、遅くなる。
- **8〜10 コアの GPU**：長い prefill でコマンドバッファの時間切れが起きることがある（手順 10 の自動分割で対処する）。
- **macOS の停止**：64 GB 機と同じく、1000 トークンに数回 0.4〜0.6 秒止まる。メモリが少ない機種ほど増える可能性がある（未測定）。

## 8. 根拠の場所（このほかは本文中）

- 起動時のメモリの確認は、この branch では main.mm:1012-1062（指示にあった 800-840 ではない）。token_embd の型の確認は model.mm:165。engram の wrap は model.mm:168-185。
- ple_ring_ の確保は forward.mm:170。decode のループは main.mm:481-545。MTP のループは main.mm:664-705。gate は forward.h:113-121。
- CUDA 版：PLE をホストで読む部分は qwen35_fast_path.cu:663-667, 760-840。IQ は src/kernels/qtypes.cpp:635-643 と cuda/iq_kernels.cu。
- llama.cpp：iq2_xxs の gemv は mul_mv.metal:1993-2068。mm／mm_id の実体化は mul_mm.metal:783-791, 857-865。
- この文書の数字を作ったスクリプト：docs/metal/small_mac/hdr_parse.py、budget.py、bufcalc.py。ヘッダーは HF から先頭 12 MB を範囲指定（curl -r 0-12582911）で取り、hdr_parse.py に渡す。

## 9. 実装の記録

### 手順 0：下調べ（2026-12-12、M3 Max 64 GB、Chrome 使用中）

**(a) engram を residency set から外す**：試験用の変更（コミットしない）で、engram の no-copy バッファだけを residency set から外し、gen_ja で 256 トークンを 3 回生成した。その間の `vm_stat` の wired の最大を見た。

| 条件 | 始まる前の wired | 最大の wired | 増えた量 | md5 |
|---|---|---|---|---|
| 今のまま（engram も residency set） | 12.77 GB | 50.59 GB | +37.8 GB | fafa07f9 |
| engram だけ外す | 12.95 GB | 50.77 GB | +37.8 GB | fafa07f9 |

増えた量はどちらも、重み 24.7 GB、engram 11.5 GB、エンジンのバッファの合計と同じだった。residency set から外しても、使った時点で engram の 11.5 GB 全体が固定される。3.2 節の見立ては正しい。engram はホストで必要な行だけを読む（手順 2）。

**(b) 今の TIME**（ms、1 トークンあたり。MTP は 1 反復あたり）：

| 経路 | tok/s | gap | wake |
|---|---|---|---|
| greedy、MTP なし | 45.5〜72.9 | 1.8〜13.1 | 0.14〜9.3 |
| sampled、MTP なし | 62.4〜69.1 | 2.5〜4.0 | 1.7〜3.2 |
| greedy、MTP あり | 87.4〜88.1 | 0.95〜1.02 | 0.14〜0.17 |
| sampled、MTP あり | 86.9〜87.5 | 1.33〜1.35 | 0.135〜0.141 |

停止がないときの wake は約 0.14 ms で、これがホストの待ちの費用の基準になる。MTP なしの値が大きく揺れるのは、停止（完了の知らせの遅れ）が平均に入るため。手順 3 の比較は、クリーンな状態で gpu と host を交互に流して行う。

### 手順 1：重みのバッファの分割（2026-12-12）

**変えたところ**

- `Mtl::max_buf()`：上限は、maxBufferLength と `ABYSS_TEST_MAXBUF_MB` の小さい方。
- `Model::wrap_file()`：
  - ファイルが上限に収まるなら、今と同じく 1 つのバッファで包む。64 GB 機の UD-Q4_K_XL はこちらで、動きは変わらない。
  - 収まらないときは、テンソルをファイルの順に並べ、上限を超えない範囲で区間に分ける。区間はテンソルの最初のページから最後のページまでなので、どのテンソルも 1 つの区間に丸ごと入る。隣の区間とは 1 ページ未満だけ重なる。
  - 上限より大きいテンソルがあれば、名前と大きさを出して止める。例：`weights: tensor output.weight is 417177600 bytes (397 MB), over the largest Metal buffer 314572800 bytes (300 MB)`。
- `Model::ref()`：テンソルが入っている区間のバッファと、その中での位置を返す。
- カーネルは変えていない。どの重みも自分のバッファを個別に渡していて、2 つのテンソルの位置の差を使う箇所はない。gate と up をまとめて読むところも、2 つのバッファを別々に渡している。
- 区間はすべて residency set に入れる。重なりのページは、`tracked_bytes`（起動時のメモリの確認）と `ABYSS_MEM` で 1 回だけ数える。`ABYSS_MEM=1` は区間ごとに `MEM   wrap weights [lo, hi)` の行を出す。
- engram は 1 つのテンソルなので、実機の maxBufferLength だけを当てる。`ABYSS_TEST_MAXBUF_MB` は本体の重みにだけ効く。maxBufferLength を超える機種では起動の時点で止まり、手順 2 のホスト版で片づける。

**結果**

| 確認 | 結果 |
|---|---|
| 区間の数 | 上限なし 1、4096 MB で 6、1024 MB で 26 |
| md5（9 構成 × 2 回 × 上限 3 通り） | すべて今と一致（gemv 340dd112 / d3001c78 / 8c29e913、gemm と gemm+MTP fafa07f9 / f523bef4 / bb0ba00f） |
| `ABYSS_MEM` の重みの合計 | 36228 MB。ファイル（本体＋engram）の 36239 MB と 0.03% の差。差は、最初のテンソルより前のヘッダーで、区間に含めていない分 |
| abyss-metal-test、host のテスト、test_docs_pairs | 579 件、70290 件、OK |

**速さ**（MTP なし、gen_ja で 256 トークン、上限の 3 通りを交互に 5 巡。Chrome 使用中で、Chrome のヘルパーが CPU の約 20%、WindowServer が約 33% を使っていた）

| 上限 | gpu ms/tok | 中央値 | 上限なしとの差 |
|---|---|---|---|
| なし | 16.93 / 13.70 / 16.44 / 15.46 / 14.42 | 15.46 | — |
| 4096（6 区間） | 18.44 / 16.21 / 14.01 / 15.12 / 14.16 | 15.12 | −2.2% |
| 1024（26 区間） | 17.87 / 15.96 / 14.98 / 14.31 / 13.12 | 14.98 | −3.1% |

分けたほうが遅くなる傾向は見えない。ただ、同じ条件の中で ±15% 揺れているので、合否（4096 が上限なしの 2% 以内）は、下のクリーンな状態で決めた。

**速さ（クリーン）**：Chrome を閉じ、同じ手順で測り直した。

| 上限 | gpu ms/tok | 中央値 | 上限なしとの差 | tok/s の中央値 |
|---|---|---|---|---|
| なし | 11.80 / 11.88 / 11.87 / 11.94 / 11.83 | 11.87 | — | 80.5 |
| 4096（6 区間） | 11.83 / 11.81 / 11.86 / 11.91 / 11.89 | 11.86 | −0.1% | 80.1 |
| 1024（26 区間） | 11.83 / 11.90 / 11.88 / 11.90 / 11.90 | 11.90 | +0.2% | 72.6 |

**合格**：4096 の gpu ms/tok は上限なしと 0.1% の差。

1024 は、gpu の時間は同じで、tok/s の中央値だけが低い。64〜72 tok/s まで落ちる回は上限なしにもあった（2 巡目と 4 巡目）。このため、分割のせいではなく、完了の知らせの遅れによる停止が、5 巡のうちたまたま 1024 の回に多く重なったものと見ている。バインドの数は区間の数によらず同じで（テンソルごとに 1 つ）、residency set の要素が 2 から 27 に増えても、GPU の時間に差は出ていない。

### 手順 2：engram をホストで読む（2026-12-12）

**変えたところ**（`ABYSS_PLE=host`。既定は `gpu` で、動きは今と同じ）

- `metal/host/ple_host.cpp`：GPU の `ple_row`（n-gram の番号計算）を C++ に移したもの。整数の計算は同じ。`ple_stage` は、位置ごとに nh 行（16 行 × 72 バイト）を、表の mmap から staging の ring にコピーする。
- engram は Metal のバッファで包まない。residency set にも `tracked_bytes` にも入らない。表は mmap のまま読み、`madvise(MADV_RANDOM)` を付ける。MLX のフォルダと host の組み合わせはエラーで止める。
- staging（`ple_stage`、共有バッファ）：計画の「slot」ではなく、位置の ring にした。大きさは `min(ctx+1, max(2·ub, 1024))` 位置で、ub 2048 で 4.7 MB。位置 p はスロット `p % ring` に入る。スロットごとに、最後に読むコマンドバッファの event 値を持ち、上書きの前にその完了を待つ。1 つのコマンドバッファの中で ring が足りないときは止める（起こらない大きさにしてある）。
- カーネル：`ple_gather_staged`、`ple_gather_staged_t`。staging の行を、今の gather と同じ `dq_iq4nl` で戻す。テスト用に `ple_rows` も足した。
- トークンがまだ決まっていない位置（生成中の次のトークン）は、gate をコマンドバッファの先頭に置く。前のバッファが終わってトークンが決まったら、ホストが行を書いてから gate を開ける。greedy も、sampled と同じ gate の経路を通る。
- MTP は、host では必ず split（`ABYSS_MTP_SPLIT` と同じ形）にする。下書きのバッファが終わって下書きのトークンが決まってから行を書き、検証のバッファの gate を開ける。stderr の `TIME` に、この待ち（`pgate`：下書きの GPU 終了 → 検証の GPU 開始、p50 と p99）を足した。host の MTP では、`enc` にもこの待ちが入る。
- PLE 層の直前で待つ形、listener、行キャッシュ、prefill の先読みは手順 3。

**結果**（Chrome 使用中。速さは測っていない）

| 確認 | 結果 |
|---|---|
| (i) 単体テスト | `ple_row`：GPU と C++ が 1 万件で一致（eos を 1/16 混ぜた乱数の hist、表の大きさは約 100 万行）。`ple_gather_staged` と `ple_gather_staged_t`（ring が回り込む場合を含む）が、今の gather とビット単位で一致。abyss-metal-test 582 件（＋3） |
| (ii) md5 と `ABYSS_STATE_MD5` | gen_ja／gen_code／p4k × 7 構成（gemv、gemm、gemm+MTP、ub 512 の gemm と gemm+MTP、sampled、sampled+MTP）× 2 回、256 トークン。21 構成すべてで、host と gpu の出力 md5 と状態の md5（K、V、ik、pooled、ssm、conv、ple）が一致。gpu 側の md5 は手順 1 と同じ |
| (iii) `ABYSS_PREFIX=1 ABYSS_PREFIX_CHECK=1` | 20 リクエストを 3 構成で。gemv（MTP なし・あり）：検査 13 回とも差 0。gemm+MTP：host と gpu で md5 と検査の値がすべて一致 |
| (iv) メモリ | host：`engram_mb=0.0`、`total_mb` が 35867 → 24885 MB。`ABYSS_MEM` に `wrap engram` が出ず、`ple_stage 4.72 MB` が出る。常駐は 37.6 → 26.1 GB |
| host のテスト、test_docs_pairs | 70313 件（＋23）、OK |

(iii) の gemm+MTP では、チェックポイントからの再開（16、20、211、351、421 の位置）でも検査に差が出た。手順 2 の前の版（54d01fe）でも同じ値が出るので、手順 2 によるものではない。PREFIX.ja.md の表（gemm のチェックポイントは差 0）とは違うので、別に調べる。4030 からの再開は差 0。

**速さ（クリーン、2026-12-12）**：Chrome を閉じ、温度状態 0 を待って、gen_ja で 1024 トークン。gpu と host を交互に回した。MTP なしは `ABYSS_TIME_TRACE` を付けている。停止は t5 − t1 > 50 ms。

| 構成 | モード | 回 | 停止（1000 トークンあたり） | tok/s | gpu ms/tok | gap（ms） |
|---|---|---|---|---|---|---|
| greedy | gpu | 3 | 2.9 / 2.0 / 2.9 | 69.3 / 71.8 / 69.7 | 11.90 | 2.0–2.6 |
| greedy | host | 3 | 0 / 0 / 0 | 78.2 / 78.2 / 77.9 | 12.46 | 0.35 |
| sampled | gpu | 2 | 1.0 / 0 | 74.0 / 77.9 | 11.92 | 0.9–1.6 |
| sampled | host | 2 | 0 / 0 | 77.1 / 76.8 | 12.41 | 0.57–0.59 |

- 停止は host で増えていない（gpu は 0〜2.9、host は 0）。
- host の gpu ms/tok が 0.5 ms ほど多いのは、コマンドバッファの先頭の gate を待つ時間が GPU の時間に入るため（gap の 0.35 ms とほぼ同じ）。
- greedy の tok/s は host のほうが高い。ただ、gpu の greedy は `ABYSS_TIME_TRACE` を付けると gap が 2 ms 台に伸びる（手順 1 の付けない測定では 80.5 tok/s）。このため、この tok/s は速さの比較には使わない。速さの合否は、手順 3 で trace なしで決める。

MTP（gemm、trace なし）。m3 は gpu と host の両方で GPU の時間が 2〜3 割伸びた回なので、平均から外した。

| 回 | gpu tok/s | host tok/s | 差 | host の pgate（1 回の繰り返しあたり、平均 / p50 / p99 ms） |
|---|---|---|---|---|
| m1 | 83.2 | 81.2 | −2.4% | 0.339 / 0.327 / 0.766 |
| m2 | 83.0 | 81.3 | −2.0% | 0.337 / 0.327 / 0.691 |
| m3（外す） | 63.8 | 71.7 | — | 0.367 / 0.354 / 0.764 |

- 受理率（344/679）と md5 は gpu と同じ。
- 繰り返し 1 回は約 17.2 ms で、そのうち GPU が CPU を待つのは 0.33 ms（約 2%）。差の −2.2% はほぼこの待ち。
- 手順 3 の −3% には、今の時点で届いている。PLE 層の直前で待つ形にすれば、この 0.33 ms は下書きの後ろの層と重ねて隠せる見込み。

### 手順 3：遅れを隠す（2026-12-13）

**変えたところ**（`ABYSS_PLE=host` のときだけ。gpu の動きは変わらない）

- PLE 層の前で待つ：gate をコマンドバッファの先頭ではなく、PLE 層の直前に置いた（`Engine::ple_gate`、`ple_split`）。そこまでの encoder を fence 付きで閉じ、`encodeWaitForEvent` を挟んで、fence を待つ新しい encoder で続ける。embed と PLE 層より前の層は、ホストが行を書くあいだに進む。
- 起こし方（`ABYSS_PLE_WAKE`）：
  - `spin`（既定）：イベントを 64 回見たあとは、`ABYSS_PLE_SLEEP_US`（既定 20 µs）ずつ眠りながら見る。
  - `listener`：`MTLSharedEventListener` のブロックで行を書き、gate を開ける。greedy の MTP なしだけ。sampled と MTP は、ホストの仕事が同じスレッドにあるので spin のまま。
- 行キャッシュ（`ABYSS_PLE_CACHE_MB`、既定 64、0 で使わない）：CLOCK で入れ替える（Strata の ngram.hpp の行キャッシュを参考）。外れた行は、`ABYSS_PLE_PAR`（既定 8）行以上あるとき GCD の `dispatch_apply` で並べてコピーする。SSD から読むときに重なる。書く中身は手順 2 の `ple_stage` と同じバイト。
- prefill の先読み：prefill のトークンは先に分かっているので、行はエンコードのうちに ring に書いておく（手順 2 と同じ）。外れた行の並列コピーとキャッシュで、別のスレッドは使わずに済んだ（下の p4k で −0.1%）。
- MTP：
  - host の既定は split。下書きのバッファの終わりで行を書き、検証の PLE 層の gate を開ける。
  - `ABYSS_MTP_SPLIT=0` にすると 1 つのバッファになる。下書きの終わりを `ple_signal`（バッファの中のイベント）で知らせ、ホストが行を書く。
  - 測ったところ、1 つのバッファのほうが遅かった（下の表）。
- `TIME` に足したもの：
  - `ple_late`（GPU 終了 → gate を開けるまで、p50 と p99）
  - `ple_hit`（キャッシュに当たった行の割合）
- `ABYSS_STATE_MD5`：試験用。`--serve` でも、リクエストごとに stderr に状態を出す。

**止まったときの扱い（■B）**

- gpu の greedy は、トークンが決まる前に CB t+1 を投入する。止まるとき（EOS、長さ、STOP）は CB t+1 の終わりを待ち、その 1 歩も数える。
- host も同じ形にした。PLE の gate は、止まるかどうかを見る前に開ける。
  - spin：CB t が終わったとき。
  - listener：ブロックの中。
  - エラー：`open()` が gate、pgate、lgate をすべて開ける。
- このため、どの止まり方でも、次のリクエストの状態が gpu と同じになる。

**結果**

| 確認 | 結果 |
|---|---|
| md5 と `ABYSS_STATE_MD5` | gen_ja／gen_code／p4k × 7 構成 × 2 回、256 トークン。21 構成すべてで、host と gpu の出力 md5 と状態の md5 が一致。gpu 側の md5 は手順 2 と同じ |
| 変形（host だけ、gpu の行と比べる） | listener、キャッシュなし、並列コピーなし、MTP の 1 つのバッファ（`ABYSS_MTP_SPLIT=0`）、MTP＋並列コピーなし、sampled＋listener。MTP なしの spin、listener、キャッシュなし、並列コピーなし、sampled の spin と listener も。すべて一致 |
| 止まり方（engine の wire、`--serve`） | MTP なし／あり × greedy／sampled の 4 構成。止まり方は長さ、EOS、STOP（12 トークン後、1 トークン後）。どれも、止まったあとに次のリクエストを送った。出力 md5 と STATE が host と gpu ですべて一致。どれも止まったまま固まらず、終了は 0 |
| HTTP の切断（serve/server.py 経由） | 下の表 |
| `ABYSS_PREFIX=1 ABYSS_PREFIX_CHECK=1` | 20 リクエストを gemv／gemm × MTP なし／あり の 4 構成で。host と gpu で、md5 と検査の値がすべて一致。gemv は差 0 |
| abyss-metal-test | 582 件、OK |
| host のテスト、test_docs_pairs | 70328 件（＋15、行キャッシュ）、OK |

HTTP の切断。トークナイザーは GGUF から作った（`tools/strata_tokenizer.py`）。server.py は手を入れずに使った。

- 切断：curl を 1 秒または 3 秒で切り（`-m`）、同じリクエストを送り直した。
- 送り直しの答えの md5 が、host と gpu で一致した（MTP なし・あり）。
- 固まらなかった。サーバーの終了は 0。

| リクエスト | 内容 | 結果（host、gpu とも） |
|---|---|---|
| cut1、cut3 | 1 秒、3 秒で切断 | 送り直しの答え 85adb2c1 |
| eos | EOS で終わる | b7c7f7fe（finish stop） |
| len | max_tokens 40 | 考え中に終わる（content は空） |

切断のあとの STATE は、切れるまでに進んだトークンの数で変わる（時刻しだい）。このため、比べたのは答えの md5 だけ。状態の一致は、上の engine の wire の試験で確かめている。

**速さ（クリーン、2026-12-13）**：Chrome を閉じ、温度状態 0 を待って測った。gen_ja で 1024 トークン、gpu と host を交互に回した。

trace なし、MTP なし：

| 構成 | モード | tok/s | 中央値 | gpu との差 | gpu ms/tok | gap（ms） | `ple_late` p50 / p99（ms） |
|---|---|---|---|---|---|---|---|
| greedy | gpu | 75.8 / 78.6 / 74.0 | 75.8 | — | 11.87–11.95 | 0.78–1.61 | — |
| greedy | host spin | 84.1 / 83.9 / 82.4 | 83.9 | +10.7% | 11.71–11.93 | 0.19–0.20 | 0.083–0.108 / 0.130–0.153 |
| greedy | host listener | 80.5 / 78.8 / 78.8 | 78.8 | +4.0% | 12.21–12.47 | 0.22 | 0.164–0.170 / 0.254–0.257 |
| sampled | gpu | 70.0 / 74.1 | — | — | 11.92–11.94 | 1.57–2.34 | — |
| sampled | host spin | 77.7 / 76.8 | — | +5.4%（平均） | 12.37–12.52 | 0.50 | 0.414–0.438 / 0.538–0.565 |

- greedy の host は、gpu より遅くならない。gpu の gap（完了の知らせを待つ時間）より、host の spin の待ちのほうが短い。
- sampled の `ple_late` には、ホストでのトークンの選択（0.23 ms/pick）が入っている。この時間は gpu でも同じだけかかる。
- spin と listener の比較：
  - listener は `ple_late` が 2 倍（0.17 ms）で、gpu ms/tok も 0.5 ms 多い。
  - 起きてから行を書くまでが、spin より遅い。
  - **既定は spin のまま**にする。

MTP（gemm、trace なし）：

| 回 | gpu | host、1 つのバッファ | host、split | split の pgate p50 / p99（ms） |
|---|---|---|---|---|
| m1 | 83.6 | 81.0（−3.1%） | 82.1（−1.8%） | 0.153 / 0.365 |
| m2 | 83.4 | 80.1（−4.0%） | 80.5（−3.5%） | 0.160 / 0.462 |
| m3 | 76.0 | 78.7 | 81.1 | 0.181 / 0.457 |
| 中央値 | 83.4 | 80.1（−4.0%） | 81.1（−2.8%） | — |

- 1 つのバッファでは、ホストが下書きの終わりを待つ時間が `enc` に入る（2.3 ms、split は 1.8 ms）。このため遅い。host の既定を split にした。
- split の pgate は、手順 2（p50 0.33、p99 0.69〜0.77 ms）から p50 0.15〜0.18、p99 0.37〜0.46 ms に縮んだ。PLE 層の前で待つようにしたため。
- m3 の gpu は、gap が 2.1 ms に伸びた回（手順 2 の m3 と同じ種類）。
- 受理率（344/679）と md5 は gpu と同じ。

prefill（p4k、4028 トークン、MTP なし）：

| モード | tok/s | 中央値 |
|---|---|---|
| gpu | 835.0 / 876.0 / 873.7 | 873.7 |
| host | 852.7 / 874.7 / 872.5 | 872.5（−0.1%） |

停止（`ABYSS_TIME_TRACE`、t5 − t1 > 50 ms、1000 トークンあたり）：

| 構成 | gpu | host spin | host listener |
|---|---|---|---|
| greedy（2 回） | 2.0 / 2.0 | 0 / 0 | 0 / 0 |
| sampled（2 回） | 1.0 / 1.0 | 0 / 0 | — |

`sudo purge` のあと（greedy、MTP なし、1 回ずつ。パスワードは人が入れた）：

| モード | tok/s | gpu ms/tok | gap（ms） | 停止 | `ple_late` p50 / p99 / max（ms） | major fault（CPU） |
|---|---|---|---|---|---|---|
| host | 83.2 | 11.81 | 0.21 | 0 | 0.40 / 0.59 / 2.06 | 14205（1 トークンあたり約 14） |
| gpu | 78.5 | 11.92 | 0.82 | 1.0 | — | 1（engram の読みは GPU 側） |

- 冷えた engram では、16 行のうち約 14 行が SSD から読まれ、gate を開けるのが 0.4 ms ほど遅れる。
- `ple_late` は、前のバッファの GPU 終了から gate を開けるまでの時間。GPU は、そのあいだに embed と PLE 層より前の層を進めている。GPU が実際に待つのは、それで覆えない分だけ。
- gpu ms/tok、gap、tok/s は温かいときと変わらず、停止も 0 だった。このため、SSD の読みは隠れていると見ている。
- 16 GB の Mac では engram（11.5 GB）がページキャッシュに残らないので、この冷えた状態がふつうになる。手順 4 で、毎回 SSD から読む条件を作って測る。

**合否**

| 条件 | 結果 |
|---|---|
| tok/s、MTP なし：gpu の −2% 以内 | 合格（greedy +10.7%、sampled +5.4%） |
| tok/s、MTP：gpu の −3% 以内 | 合格（split の中央値 −2.8%。1 回ごとでは m2 が −3.5%） |
| prefill：−2% 以内 | 合格（−0.1%） |
| 停止：gpu より増えない（クリーン） | 合格（host 0、gpu 1.0〜2.0） |
| `sudo purge` のあとの `ple_late` p99 < 0.5 ms | 字面では超えた（0.59 ms）。GPU 側の指標は温かいときと差なし（下）。記録して先へ進む（2026-12-13 に決定） |
| listener と spin の比較 | spin のほうが速い。既定は spin |

**残り**（手順 3 では調べない）

- gemm のチェックポイントからの再開で、prefix の検査に差が出る（手順 2 の (iii)）。今回、gemm の MTP なしでも出た（16 の位置で ssm の最大差 0.0467 など）。host と gpu で同じ値なので、手順 2・3 によるものではない。PREFIX.ja.md の「差 0」と合わないので、別に調べる。
- `pfx.py` は、トークナイザーがないと動かない。GGUF から作れる：`python3 tools/strata_tokenizer.py --gguf <00001.gguf> --out <dir>/tok`。

### 手順 4：16 GB の Mac（UD-IQ2_XXS）（2026-12-13）

**A：4 つの型**（b19e8fe）。IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS の Dq（gemv）、GU、Mq（prefill の mm と mm_id）と、テスト用の `dq_<t>` カーネル。表は `metal/shaders/iq_tables.h`（ggml-common.h から写した表だけ、出典と MIT の文つき。カーネルは自分で書いた）。`abyss-metal-test` は 658 件すべて通過（戻した値は C の参照とビット単位で一致、gemv は 1e-5、mm と mm_id は今の基準）。

**D：llama.cpp との比較**（同じファイル、`llama_baseline.sh` と `metal_score.sh`、UD-IQ2_XXS、Metal は既定の gemm）

| 本 | top-1 llama.cpp | top-1 abyss-metal | 差（pt） | KL llama.cpp | KL abyss-metal | 差 |
|---|---|---|---|---|---|---|
| kl_code | 82.97% | 83.37% | +0.40 | 0.18705 | 0.18809 | +0.6% |
| kl_en | 88.65% | 88.45% | −0.20 | 0.13958 | 0.13923 | −0.2% |
| kl_ja | 74.76% | 73.78% | −0.98 | 0.22467 | 0.22868 | +1.8% |
| kl_md | 81.60% | 81.02% | −0.58 | 0.12209 | 0.12295 | +0.7% |
| gen_ja | 70.70% | 70.70% | 0.00 | 0.59847 | 0.59927 | +0.1% |
| gen_code | 85.94% | 85.35% | −0.59 | 0.17268 | 0.17280 | +0.1% |
| gen_p4k | 88.48% | 88.09% | −0.39 | 0.13938 | 0.14247 | +2.2% |

7 本とも合格（top-1 の差 −1.0 pt 以内、KL の差 ±10% 以内）。kl_ja の −0.98 pt は線のすぐ内側。

**B：小さい Mac の設定**（f091c20）。`ABYSS_MTP=0` で MTP 層を読み込まない、`ABYSS_EMBED=host`（token_embd の行を CPU が写す）、`ABYSS_CTX`。エンジンのメモリの確認は、上限を超えても警告して続ける。start.sh は 36 GB 未満で UD-IQ2_XXS、MTP なし、token_embd を CPU、ctx 4096、ub 256 にし、GPU の上限より大きいときは `sudo sysctl iogpu.wired_limit_mb=12800`（16 GB）を案内して止まる（`--force` で続ける）。

| UD-IQ2_XXS の設定 | GPU に常駐する量 |
|---|---|
| 既定（MTP あり、ctx 8192） | 12.76 GB |
| MTP 層なし、ctx 4096、ub 256 | 11.76 GB |
| ＋ token_embd を CPU | 11.48 GB（16 GB の Mac の上限の見込み 11.45 GB をわずかに超える） |

出力の md5 は設定によらず同じ（ja 22bd2372、code abab2686）。`ABYSS_TEST_MEM_MB` と `ABYSS_TEST_WSET_MB` で 8／16／24／32／36／64 GB を真似て、start.sh の分かれ方を確かめた。16 GB の実機では試していない。

**C：毎回 SSD から読む**（`ABYSS_PLE_NOCACHE=1`）。engram を `F_NOCACHE` で開き、64 MB の行キャッシュにない行を、行を含むページごと pread する。`sudo purge` のあと、クリーン、3 巡の中央値。md5 はすべてキャッシュありと同じ。

| 構成 | prefill tok/s | 生成 tok/s | ple_late p50 / p99（ms） | 行キャッシュの当たり率 | キャッシュあり（README の表） |
|---|---|---|---|---|---|
| Q4 ja、MTP なし | – | 83.6 | 0.38 / 0.54 | 0.011 | 83.7 |
| Q4 ja、MTP あり | – | 87.3 | 0.54 / 0.72 | 0.019 | 87.1 |
| Q4 code、MTP なし | – | 83.2 | 0.38 / 0.53 | 0.238 | 83.7 |
| Q4 code、MTP あり | – | 95.5 | 0.51 / 1.20 | 0.226 | 95.7 |
| Q4 p4k、MTP なし | 826.2 | 75.1 | 0.38 / 0.63 | 0.138 | 874.2 / 75.4 |
| Q4 p4k、MTP あり | 730.1 | 83.8 | 0.51 / 0.70 | 0.138 | 767.4 / 84.6 |
| IQ2、16 GB の設定、ja | – | 88.2 | 0.45 / 0.71 | 0.045 | – |
| IQ2、16 GB の設定、code | – | 89.2 | 0.39 / 0.97 | 0.184 | – |

- 生成は 1% 以内で変わらない。p4k の prefill は約 5% 遅い（prefill はトークンあたりの GPU の時間が短く、行の読み込みが隠れきらないためと見ている。調べてはいない）。
- 測ったのは M3 Max の内蔵 SSD。256 GB の機種などは SSD が遅いことがあり、確かめていない（1 トークンに 16 行なので、間に合う見込みは高い）。
- IQ2 の 88 tok/s は M3 Max（400 GB/s）で 16 GB の設定を真似た値で、16 GB の Mac の速さではない。16 GB の Mac の見込みは 4 節の式（帯域 × 0.64 ÷ 1 トークンに読む量）で、M1（68 GB/s）が約 21 tok/s、M4（約 120 GB/s）が約 37 tok/s（小さい GPU では IQ の戻しの計算で頭打ちになり、これより下がることがある）。どれも測っていない。

### 手順 5：24 GB の Mac（UD-IQ2_M）（2026-12-13）

**A：IQ3_S**。UD-IQ2_M の新しい型は IQ3_S だけ（ffn_down_exps の 32 本。ほかは IQ3_XXS 72 本、IQ2_S 16 本、Q5_K などで、手順 4 までに入っている）。Dq（gemv）、GU、Mq（mm、mm_id）と `dq_iq3_s` を IQ3_XXS と同じ形で足した。表 `iq3s_grid`（512 × u32）は ggml-common.h から変えずに写し、`iq_tables.h` にほかの表と同じく出典と MIT の文つきで置いた。読む側のコードは自分で書いた。

| テスト | 結果 |
|---|---|
| `abyss-metal-test` | 678 件すべて通過（658 から 20 件増。IQ3_S の gemv 1e-8 程度、dq と gemv_gu はビット単位で一致、mm／mm_xf32、down と同じ形の mm_id 512×2048 T300 E256） |
| 実ファイルの 1000 行（`ABYSS_TEST_IQ_GGUF`、UD-IQ2_M） | 14 件通過。**IQ3_S（ffn_down_exps 32 本）1000 行 × 512** を含め、C の参照とビットの差 0 |
| 同じく UD-IQ2_XXS | 16 件通過、すべて差 0 |

**D：llama.cpp との比較**（同じファイル、UD-IQ2_M、Metal は既定の gemm）

| 本 | top-1 llama.cpp | top-1 abyss-metal | 差（pt） | KL llama.cpp | KL abyss-metal | 差 |
|---|---|---|---|---|---|---|
| kl_code | 85.52% | 85.52% | 0.00 | 0.11313 | 0.11163 | −1.3% |
| kl_en | 91.19% | 91.59% | +0.40 | 0.09057 | 0.09214 | +1.7% |
| kl_ja | 76.91% | 76.52% | −0.39 | 0.15001 | 0.15096 | +0.6% |
| kl_md | 86.50% | 86.89% | +0.39 | 0.07026 | 0.07494 | +6.7% |
| gen_ja | 79.10% | 78.71% | −0.39 | 0.30367 | 0.30339 | −0.1% |
| gen_code | 89.26% | 89.26% | 0.00 | 0.08415 | 0.08429 | +0.2% |
| gen_p4k | 91.41% | 91.60% | +0.19 | 0.06837 | 0.06866 | +0.4% |

7 本とも合格（top-1 の差 1.0 pt 以内、KL の差 ±10% 以内）。UD-IQ2_XXS（手順 4）より、7 本すべてで top-1 が上がり KL が下がった（kl_ja 73.78% → 76.52%、KL 0.229 → 0.151）。

**B：24〜35 GB の設定**。start.sh は 24〜35 GB で UD-IQ2_M、MTP なし、ctx 8192、ub 512（token_embd と engram は今までどおり。engram はホスト）。UD-IQ2_M がなく UD-IQ2_XXS があるときは、UD-IQ2_XXS を同じ設定で使い、UD-IQ2_M のダウンロードを 1 行で案内する。どちらもなければ止まる。16〜23 GB は手順 4 のまま。

| UD-IQ2_M の設定（ctx 8192、ub 512） | GPU に常駐する量 |
|---|---|
| MTP 層あり | 15.73 GB（見積もり 15.7 GB） |
| MTP 層なし：start.sh の設定 | 15.21 GB |

- `ABYSS_TEST_MEM_MB=24576` と `32768` の真似た起動で測った（上限は 24 GB で 17.18 GB、32 GB で 21.8 GB）。24 GB で上限との差は 1.97 GB。sysctl は要らない。
- 設計では MTP ありだったが、測ると MTP なしのほうが速かったので外した。M3 Max、UD-IQ2_M、ub 512、512 トークン、出力の md5 は MTP あり／なしで同じ：

| 本 | MTP あり tok/s（受け入れ率） | MTP なし tok/s |
|---|---|---|
| gen_code | 86.9（0.780） | 92.0 |
| gen_p4k | 90.7（0.875） | 92.1 |
| gen_ja | 72.0（0.471） | 90.4 |

  IQ の重みは戻す計算が重く、2 列の検証で読む量が減っても計算が増える分を取り返せない（Q4_K_XL では MTP のほうが速い）。小さい Mac（M2：10 コア、100 GB/s）は M3 Max（40 コア、400 GB/s）と GPU と帯域の比がほぼ同じなので、同じ傾向の見込み（測っていない）。
- 速さの 90 tok/s は M3 Max で 24 GB の設定を真似た値で、24 GB の Mac の速さではない。見込みは 4 節の式で M2・M3（100 GB/s）が約 29 tok/s。24・32 GB の実機では試していない。
- 同じ確認で、start.sh の空きメモリの警告が、engram をホストで読む小さい Mac の設定でも engram の 11.5 GB を足していたのを直した（v0.2.3 から。GPU に置くとき（`ABYSS_PLE=gpu`、MLX）だけ足す）。
