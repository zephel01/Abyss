# abyss-metal の MTP（設計）

CUDA 版 Abyss の MTP（`src/core/q4x_drafter.cu` の `q4x_mtp_load_gguf` / `q4x_mtp_forward_gguf`、`src/core/dsv4_verify.cu` の qwen4exp の検証窓と `verify_rewind_q35`）を Metal に移す。Strata のコードは写さない。考え方を参考にした箇所はコメントに「Strata の〇〇を参考」と書く。

## MTP 層（blk.40）の形（GGUF から読んだもの）

`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`：block_count 41、nextn_predict_layers 1、embedding_length 2048、head_count 16、head_count_kv 2、key_length 256、expert_count **256**、expert_used_count **8**、expert_feed_forward_length 512、expert_shared_feed_forward_length 512。形は GGUF の並び（[入力, 出力(, 専門家)]）。

| テンソル | 形 | 型 | 使い方 |
|---|---|---|---|
| nextn.enorm.weight | [2048] | F32 | 次のトークンの埋め込みの rms |
| nextn.hnorm.weight | [8192] | F32 | 本体の最終残差（4 stream × 2048 を 1 行）の rms |
| nextn.eh_proj.weight | [4096, 2048] | Q5_K | stream ごとに [enorm(e) ｜ hnorm(h)_c] → R_c |
| hc_attn_norm.weight | [8192] | F32 | 注意の hyper-connection |
| hc_attn_down_inject.weight | [8192, 260] | Q5_K | down 256 + inject 4（本体と同じ並び） |
| hc_attn_up.weight | [256, 8192] | Q5_K | |
| attn_q.weight | [2048, 8192] | Q5_K | 16 頭 × 256 × 2（gate の半分を含む） |
| attn_k.weight / attn_v.weight | [2048, 512] | Q5_K | 2 頭 × 256 |
| attn_q_norm / attn_k_norm.weight | [256] | F32 | |
| attn_output.weight | [4096, 2048] | Q5_K | |
| indexer.q_proj / k_proj / q_norm / k_norm | [2048, 512] / [2048, 128] / [128] / [128] | BF16 / F32 | **使わない**（CUDA 版と同じく、MTP のキャッシュは全セルを見る） |
| hc_ffn_norm / hc_ffn_down_inject / hc_ffn_up | [8192] / [8192, 260] / [256, 8192] | F32 / Q5_K / Q5_K | MLP の hyper-connection |
| ffn_gate_inp.weight | [2048, 256] | F32 | router（256 専門家、top-8） |
| ffn_gate_exps / ffn_up_exps.weight | [2048, 512, 256] | Q5_K | gemv_guq5w_r2s4 がそのまま使える |
| ffn_down_exps.weight | [512, 2048, 256] | Q5_K | gemv_q5w_r2s4 |
| ffn_gate_inp_shexp.weight | [2048] | F32 | 共有専門家の sigmoid gate |
| ffn_gate_shexp / ffn_up_shexp / ffn_down_shexp | [2048, 512] / [2048, 512] / [512, 2048] | Q5_K | |
| nextn.hc_head_norm / hc_head_down / hc_head_up | [8192] / [8192, 256] / [256, 8192] | F32 / Q5_K / Q5_K | 最後の mixer（inject なし） |

head と埋め込みは本体のものを使う。本体の hc の GEMV は Q8_0 専用（gemv_q8w_r1s1、hc_up8_a4）なので、MTP 層の hc は Q5_K の gemv（と fuse しない hc の経路）で流す。

## 下書きの 1 段（q4x_mtp_forward_gguf を移す）

1. e = 次のトークンの埋め込み、enorm。h = 本体の最終残差（4 × 2048）、hnorm（1 行として）。
2. stream c ごとに eh_proj([e ｜ h_c]) → R_c（4 列の GEMV）。
3. hc_attn の mix → x。q / k / v、q・k のノルムと RoPE、MTP 層の KV キャッシュの位置 p の行に k / v を書く。全セル（0..p）の注意、gate、attn_output。
4. hc_ffn の mix → router の top-8、専門家（gate・up・down）、共有専門家、足し合わせ。
5. hc_head の mix → head → argmax が下書きのトークン。R が連鎖の次の段の残差（下書き 2 個以上のとき）。

「rows」モード：採った位置について、MTP 層の k / v の行だけを書く（2〜3 の k / v まで）。

## 検証窓（T 列）

位置 p0 .. p0+T−1 の T 列を本体に通し、列ごとに argmax を取る。列 0 のトークンは確定済み。列 t の argmax が列 t+1 のトークン（下書き）と一致すれば列 t+1 を採る。

### 状態の戻し方

| 状態 | 書かれ方 | 外れた列の扱い |
|---|---|---|
| GDN の状態（30 層、1 層 32 × 128 × 128 × 4 B = 2 MB、計 60 MB） | 今すでに 2 つのバッファ `ssm_st_[p & 1]`：位置 p は `[(p−1) & 1]` を読んで `[p & 1]` に書く | **写しなし**。T=2 では列 0 は必ず採られる。列 0 の後の状態は `[p0 & 1]`、列 1 の後は `[(p0+1) & 1]`。列 1 が外れたら、次の位置 p0+1 は `[p0 & 1]`（列 0 の後）を読んで `[(p0+1) & 1]` に上書きするので、何もしなくてよい。T ≥ 3 ではバッファを N = T 個にして `p % N` で切り替える（列 0 は必ず採られるので、窓の前の状態は上書きしてよい） |
| gdn_conv の状態（`conv_st_[p & 1]`） | 同じ | 同じ |
| 注意の KV（`kc_` / `vc_` の位置 p の行）、indexer の `ikc_` 行 | 位置の行に書く | 何もしない。注意は 0..p しか読まないので、外れた行は次にその位置を流すときに書き直される |
| indexer の `pooled_`（G 位置ごとのまとめ） | ブロックが埋まった位置で書く | 何もしない。外れた列がブロックを埋めて書いても、そのブロックを読むのは位置がブロックの終わりを越えてからで、それより前に採られた列が書き直す |
| PLE の ring（16 位置） | 位置 p % 16 に書く | 同じく書き直される |
| `hist_[p+1]` | 列ごとに argmax を書く | ホストが確定したトークンで上書きする |
| MTP 層の KV | 下書きの段が位置 p の行を書く | 採った位置は rows モードで本体の列の残差から書き直す（CUDA 版の `q35_mtp_rows` / `pend_set` と同じ）。最後に採った列の行は、その次のトークンが決まってから書く |

### 段（段ごとに metal ブランチへコミット）

1. **検証窓（1 列ずつ）**：今の `encode(p)` を T 回、1 つのコマンドバッファで流す。bits は作り方から 1 行ずつと同じ。GDN と conv の状態バッファを N 個にする（T=2 では今と同じ）。
2. **MTP 層**：blk.40 の読み込み、下書きの 1 段と rows モード。MTP 層だけの単体の確かめ（同じ入力で CUDA 版の下書きと top-1 が合うか）。
3. **つなぐ**：`ABYSS_MTP=1`。受理率（ja、code、p4k）と、MTP あり・なしの md5 の一致を報告する。
4. **複数列の GEMV**：列の数 nc を引数にする（2 に決め打ちしない。あとでプロンプトの読み込みにも使う）。重みは 1 回読み、各列の足す順番と simd_sum は 1 列と同じ。Q5_K（down、gu）、Q4_K、Q8_0（hc を含む）、F32 の router。単体テストで列ごとの bits が 1 列と一致。検証 1 回のコストが 1 列の何倍か、tok/s を報告する。

### 見込み

受理率 0.6、検証が 1 列の 1.3 倍なら、1 回の検証で 1.6 トークン、約 95 tok/s（MTP なし 80 tok/s）。検証が 1.6 倍を超えると速くならない。そうなったら報告する。段 1〜3 は 1 列ずつ流すので検証は約 2 倍で、速くはならない（受理率と bits の確かめのための段）。

### 確かめ方

- 段 1：検証窓の各列の logits が 1 行ずつ流したときと bits で一致。
- 段 3：MTP ありの貪欲出力の md5 が MTP なしと同じ（ja 340dd112、code d3001c78、p4k 8c29e913）。
- 段 4：複数列の GEMV の単体テストで列ごとの bits が一致。md5 は変わらない。
- 受理率と tok/s を CUDA（57%）、Strata on M3 Max（0.56〜0.70、71〜82 tok/s）と並べる。

## 段 1〜3 の結果

`ABYSS_MTP=1`。1 回の反復は 1 つのコマンドバッファ：[採った前の列の MTP rows] + [MTP の下書き（argmax を GPU が hist[q+2] に書く）] + [本体の列 q+1、q+2 を 1 列ずつ（head あり、R を Rsave に写す）]。ホストが a0 と下書きを比べる。段 1〜3 は、bits と受理率を確かめるためにまとめて入れた（md5 の確かめには 3 つともそろっている必要がある）。

- 本体の R（最後の層の後、保留の残差を足したもの）は、head の hc_pre の後で `copy_f32` で Rsave（4 枠）に写す。head のない位置（プロンプト）では hc_pre だけを流して保留を足してから写す。
- MTP 層：blk.40 を `layers[L]` として読み込む（GDN でない注意の層、PLE なし）。KV / ikc / pooled のバッファも L+1 層ぶん。注意は dense（`attn(il, p, dense)` で use_sel = 0、0..p の全セル）。rows モードは attn_prep まで。
- 入力：`embed_iq4nl`（hc=1、hist[p+1]）→ `rms_rows`（enorm、E）と `rms_rows`（hnorm、Rsave を 8192 の 1 行として）→ `mtp_cat`（流れ c ごとに [e | h_c]）→ eh_proj を 4 列のバッチの GEMV → R。あとは本体の層と同じ mix / attn / mix / moe、最後に `nextn.hc_head_*`（inject なし）と本体の output。

| prompt | md5（MTP なし） | md5（MTP あり） | 受理率（全下書き） | 確信度 ≥ 0.75 の下書き | その受理率 | GPU ms / 反復 | GPU ms / トークン | MTP なし GPU ms / トークン |
|---|---|---|---|---|---|---|---|---|
| ja | 340dd112 | 340dd112 | 100/156 = 0.641 | 90/156 | 0.833 | 25.25 | 15.45 | 11.85 |
| code | d3001c78 | d3001c78 | 112/144 = 0.778 | 98/144 | 0.918 | 25.27 | 14.27 | — |
| p4k | 8c29e913 | 8c29e913 | 105/151 = 0.695 | 96/151 | 0.875 | 26.47 | 15.67 | — |

- 256 トークン、1 回ずつ。確信度は下書きの logits の softmax の最大値（`ABYSS_MTP_CONF=1`、logits を別のバッファに写してホストで計算）。
- CUDA の受理率（57%、K=1 で ja 71% / code 86% / p4k 89%）は、確信度 0.75 未満で下書きを出さない（`STRATA_Q35_MTP_MIN`、qwen4exp の既定 0.75）。上の「確信度 ≥ 0.75 の下書きの受理率」がそれに近い数え方。CUDA の p4k は 147 トークン目から繰り返しに入るので、受理率が高く出る。
- ABYSS_UNFUSE=hc、conc でも、64 トークンの md5 は MTP あり・なしで一致（ce21e614）。単体テスト 213 件は通る。
- 1 回の反復は 25.3 ms で、1 列（11.9 ms）の約 2.1 倍。下書きと rows がおよそ 1.3〜1.5 ms。このため段 1〜3 は MTP なしより遅い（予定どおり）。段 4 で列をまとめて流す。
