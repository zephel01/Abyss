# prefill を GEMM で作り直す（設計）

状態：設計のみ。実装はこの文書の確認のあと。

## なぜ

| | pp512 (tok/s) | 出典 |
|---|---|---|
| llama.cpp Metal（llama-bench, 仮計測：Chrome 起動中） | 886.8 | b 1.1.1, M3 Max 40 コア |
| abyss-metal, PREFILL_NC=8（GEMV を 8 列） | 約 183 | p4k |
| abyss-metal, PREFILL_NC=1 | 約 60 | ja |

llama.cpp は 4.8 倍。2 倍を超えたので、利用者の条件どおり GEMM での作り直しを設計する。

今の prefill は「8 列の GEMV」で、重みを読む回数は 1/8 になったが、どの演算も GEMV のまま（1 要素ずつ掛けて足す）。GEMV は帯域で決まるので、8 列では足りず、
列を増やしても kernel が 8 列までしかない。GEMM（simdgroup の 8×8 行列演算）なら、32〜512 トークンで重みを 1 回読み、計算の速さで決まるところまで行ける。

### 今の時間の内訳（decode の 2 列のプロファイルから。prefill の内訳は測っていない）

| 種類 | 2 列あたり ms | 割合 | GEMM にしたとき |
|---|---|---|---|
| 密な GEMV（qkv_gate・ssm_out・attn_out・hc の up/down・shared・q など、Q8_0 が主） | 約 7 | 約 33% | GEMM |
| 専門家の GEMV（gate/up Q4_K・Q5_K、down Q6_K・Q5_K） | 約 5.2 | 約 25% | 専門家ごとに並べた GEMM |
| 1 トークンずつの小さい kernel（hc_pre・hc_up8・gdn・topk・attn_*・swiglu・combine） | 約 4.6 | 約 22% | T 列をまとめて 1 回の dispatch に |
| head（output 2048×248320） | 約 2.4 | — | prefill では使わない（最後の 1 トークンだけ） |

GEMM にすると小さい kernel の割合が大きくなる。T=512 で 1 トークンずつ dispatch すると、1 層で数千回になる。
なので、行列の演算だけでなく、小さい kernel も T 列をまとめる（grid の y をトークンにする）ことを同じ設計に入れる。

### 目標

- 最低：pp512 が 2.5 倍（約 450 tok/s 以上）。
- 狙い：600〜800 tok/s（llama.cpp の 7〜9 割）。
- 見積もりの根拠：
  - 1 トークンあたり約 3B の有効パラメータで、6.6 GFLOP。
  - M3 Max 40 コアの fp32/fp16 は約 14 TFLOPS。実効 50% で約 1000 tok/s。
  - llama.cpp は 887 tok/s。

## 守ること（利用者の条件）

- GEMM は `simdgroup_multiply_accumulate` を使う。32〜512 トークンをまとめて流す。
- 次の 2 つを参考にする。コメントには「llama.cpp の kernel_mul_mm を参考」「llama.cpp の kernel_mul_mm_id を参考」と書く。コードは写さない。
  - 密な行列：llama.cpp の kernel_mul_mm
  - 専門家：llama.cpp の kernel_mul_mm_id
- 専門家は、トークンを専門家ごとに並べ替えてから GEMM にする。
- md5 は今と一致しなくてよい。足す順番と、入力を half にする丸めが変わるため。
  - 品質は `--score` で確かめる。llama.cpp との top-1 と KL を、GDN のときと同じ相対の基準で比べる。
  - 新しい md5 を基準にする。
- 毎回同じ結果になること。2 回流して md5 が一致すること。
  - 浮動小数の和に atomic は使わない。
  - 専門家の並べ替えも、決まった順番（トークン順）にする。
- 今の GEMV の prefill（PREFILL_NC）は、比べるための参照として残す。
  - `ABYSS_PREFILL=gemv` で今の経路を選ぶ。
  - 既定は、全段が揃って品質が通ったときに GEMM に切り替える。
- 段ごとに metal ブランチへコミットして push する。main には触れない。

## 形（このモデル）

| 部分 | 行列（K×M） | 型 | 層 |
|---|---|---|---|
| GDN qkvz | 2048×12288 | Q8_0 | 30 |
| GDN ba | 2048×64 | Q8_0 | 30 |
| GDN ssm_out | 4096×2048 | Q8_0 | 30 |
| attn q / k / v / o | 2048×8192, 2048×512 ×2, 4096×2048 | Q8_0 | 10 |
| indexer q / k | 2048×512, 2048×128 | BF16 | 10 |
| hc up / down_inject（attn と ffn で 2 組） | 256×8192, 8192×260 | Q8_0 | 40 |
| router（+ shared gate） | 2048×256 (+2048) | F32 | 40 |
| shared expert gate / up / down | 2048×512 ×2, 512×2048 | Q8_0 | 40 |
| 専門家 gate / up（256 個、top-8） | 2048×512 | Q4_K（24 層）, Q5_K（17 層） | 40 |
| 専門家 down | 512×2048 | Q6_K（24 層）, Q5_K（17 層） | 40 |
| engram（PLE）key / value | 2048×8192, 2048×2048 | BF16 | 1 |
| MTP（blk.40） | 上と同じ形 | Q5_K | 1 |

- 専門家の Q5_K は、読み込み時に Q5W へ並べ替えている。GEMM も Q5W をそのまま読む。

## kernel

### 1. 密な GEMM：`mm_<型>`（llama.cpp の kernel_mul_mm を参考）

- 出力：Y[T×M] = X[T×K] · Wᵀ。W は量子化した M 行×K。X は列ごとの scratch（今の Scr と同じ並び）。
- 1 つの threadgroup が、出力の 64 行（M）× 32 トークン（T）を受け持つ。
  - 4 simdgroup、128 スレッド。
  - K は 32 ずつ進める。
- 1 回の K の段：
  - W の 64×32 を、量子化をほどいて threadgroup メモリに half で置く。
    - 量子化をほどく部分は、gemv.metal の `Ld<Dq…>`（自前、3bbd0dd）を使い回す。
  - X の 32×32 を float から half にして置く。
  - 各 simdgroup は、8×8 の行列で 32×16 を受け持つ（`simdgroup_half8x8` を掛け、`simdgroup_float8x8` に足す）。
- 足すのは float。K の順番は固定なので、毎回同じ結果になる。
- トークンの端（T が 32 の倍数でない）では、threadgroup メモリを経由して書き、余りを捨てる。
- 型：Q8_0、Q4_K、Q5_K（Q5W）、Q6_K、BF16、F32。F32 は router だけで、小さいので GEMV のままでもよい。測って決める。
- 診断用に `ABYSS_MM_XF32=1` を用意する。X を half にせず float の行列で掛ける（遅い）。half にした丸めが品質にどれだけ効くかを切り分けるため。

### 2. 専門家の並べ替え：`moe_map`（llama.cpp の kernel_mul_mm_id を参考）

- 入力：T トークン × top-8 の専門家番号（topk の出力）。
- 出力：
  - 専門家ごとのトークン数 cnt[e]
  - 開始位置 off[e]（prefix sum）
  - 並べた行のリスト list[off[e]+i] = token×8 + slot
  - 32 行ずつの仕事のリスト work[j] = (e, 開始)
    - 仕事の数は ≤ T·8/32 + 256。
- 1 つの threadgroup、256 スレッド（1 スレッド = 1 専門家）。
  - 各スレッドが T×8 をトークン順に見て、自分の専門家を拾う。
  - 順番はトークン順に決まる。atomic を使わない。
  - T=512 なら、1 スレッド 4096 回読む。小さい。
- この方法で、空の専門家に threadgroup を出さずに済む（grid = 仕事の数）。

### 3. 専門家の GEMM：`mm_id_<型>`

- grid.x：出力 64 行のタイル。gate/up は 512/64 = 8、down は 2048/64 = 32。
- grid.y：仕事のリストの番号。
- 1 つの threadgroup の流れ：
  1. 専門家 e の重みを、kernel 1 と同じやり方で読む。
  2. X は list の行（token）から集める。
  3. 結果は (token, slot) の行に書く。gate/up なら act、down なら d。
- gate と up は 2 回流し、SwiGLU は T 列まとめた swiglu で行う。
  - 1 回にまとめる（2 つの出力を 1 つの threadgroup で）のは、測ってから。
- combine：
  - トークンごとに slot 0..7 と shared を、決まった順番で足す。
  - 今の moe_combine を T 列にする。
- T=512 では 4096 行が 256 専門家に分かれ、1 専門家あたり平均 16 行。
  - 32 行のタイルは半分空くが、llama.cpp も同じ。
  - 測って、16 行のタイルを足すか決める。

### 4. GDN：`gdn_seq`（ggml の kernel_gated_delta_net を参考）

- qkvz と ba は GEMM で T 列まとめて出す。
- conv と再帰は、1 つの kernel の中でトークン順に回す。
  - 1 つの threadgroup が 1 ヘッドを受け持つ。状態はレジスタ。今の gdn_t4 の置き方を使う。
  - p..p+T-1 を順に処理する。
- 終わったときの状態は、最後の位置 p+T-1 の `p&1` のバッファに書く（ssm と conv の両方）。
  - 今の約束（位置 q の状態は q&1）をそのまま守る。
  - なので、後ろの decode と MTP は変えなくてよい。
- conv の窓（4 タップ）は、T 列の qkvz と、前の conv 状態から作る。
- ssm_out は GEMM。

### 5. 注意（attention）層

- q、k、v、indexer q/k、o は GEMM。
- attn_prep（rope、norm、KV と indexer の行を書く、pooled）は、T 列を 1 回の dispatch にする（grid.y = トークン）。
  - 全トークンの KV 行を先に書く。
  - 位置 c の問い合わせは、n = p+c+1 までしか読まない。今の kernel がそうなっているので、因果は崩れない。
- indexer の選択（qsa_score/rank/list）と attn_split/merge：
  - 最初は今の kernel をトークンごとに回す（段 G1）。
  - p4k で時間の多くを取るなら、T 個の問い合わせをまとめる kernel を段 G3 で作る。
- pooled（G 個ごとの要約）の行は、グループが埋まったときに書かれる。
  - T 列まとめても、書く順番（位置順）は変えない。

### 6. hc（4 本の流れ）と小さい kernel

- hc_pre、mix、resid_add、topk、swiglu、moe_combine、embed、PLE の mix を、T 列で 1 回の dispatch にする（grid.y = トークン）。
- 中の計算は今と同じ。列ごとの和の順番も同じ。
- hc の up（256×8192）と down_inject（8192×260）は GEMM。

### 7. engram（PLE, 1 層）と MTP

- PLE の key/value は BF16 の GEMM。
- ple_conv1d は時間方向の 4 タップなので、gdn_seq と同じくトークン順に回す。
  - 最初は今の kernel をトークンごとに回す。
- MTP（ABYSS_MTP=1）のプロンプト側：
  - 今は、列ごとに trunk の R を Rsave に取り、encode_mtp の rows モードで MTP の KV 行を書いている。
  - G1/G2 では、R を T 列の scratch から取り、rows モードはトークンごとに回す。
  - G4 で、eh_proj などを GEMM にしてまとめる。

## 流れ（Runner::prefill）

- `prefill(a, b)` の中で、[a, b) を ubatch（既定 512、`ABYSS_UBATCH`）ごとに `encode_ub(p, T)` する。
  - 1 つの ubatch = 1 つの command buffer。
  - head は使わない。今と同じく、最後の位置は decode 側で head つきで流す。
- scratch は T 列ぶん。1 トークンあたり約 340 KB なので、T=512 で約 170 MB。
  - GEMM の prefill を使うときだけ確保する。
  - 起動時のメモリの見積もり（リリース前の項目 3）にも入れる。
- ubatch の大きさは、結果に影響しない設計にする。
  - 各トークンの各出力の足す順番は T によらない。
  - GDN もトークン順。
  - よって T=512 と T=256 で md5 が同じになるはず。これも確かめる（要件ではない）。

## 段（それぞれコミット・push）

| 段 | 内容 | 合格の条件 |
|---|---|---|
| G0 | `mm_<型>`（6 型）と単体テスト（CPU の参照と比べる）。マイクロベンチ：Q8_0 2048×12288 と Q4_K の専門家形で、T = 32/64/128/256/512 の TFLOPS | テスト合格。Q8_0 2048×12288, T=512 で実効 4 TFLOPS 以上（足りなければタイルを見直してから先へ） |
| G1 | `encode_ub`：密な行列をすべて GEMM、小さい kernel を T 列まとめ、gdn_seq。専門家は仮に今の列ごとの GEMV、注意の中身は列ごと | `--score` が基準内、2 回で md5 一致、prefill tok/s |
| G2 | moe_map + mm_id（gate/up/down）、combine を T 列 | 同上、pp512 を llama-bench と同じ条件で |
| G3 | 内訳を見て、注意の中身（indexer の選択 + split/merge）を T 問い合わせまとめにする。p4k で 15% 未満なら飛ばす | 同上、pp4096 |
| G4 | MTP のプロンプト側をまとめる。ubatch とタイルの調整。最後の表（llama.cpp と並べる）、新しい md5 の基準を記録 | 全部 |

## 確かめ方

- 単体テスト（abyss-metal-test）：
  - 各型の mm と mm_id を CPU の参照（double で足す）と比べる。
  - T の端（1, 31, 33, 511）も入れる。
  - moe_map の順番も確かめる。
- 品質：`--score` で gen_ja / gen_code / gen_p4k / kl_* を測る。
  - llama.cpp との top-1 の差と KL の差で判定する。STAGE1 の GDN のときと同じ相対の基準。
  - p4k は `--rows` で区間ごとにも見る。誤差がたまっていないかを確かめるため。
- 決まった結果：各段で ja / code / p4k を 2 回流し、md5 が一致すること。
- 参照：
  - `ABYSS_PREFILL=gemv` の md5 は今と同じであること（340dd112 / d3001c78 / 8c29e913）。
  - MTP あり・なしで、生成の md5 が同じであること。
- 速さ：
  - abyss の prefill を、ubatch=512 で p512 と p4k について測る。
  - llama-bench（pp512, pp4096, tg128）と同じ日・同じ条件（Chrome と Teams を閉じ、冷えた状態）で並べる。

## 危ないところ

- X を half にすると、大きな値があふれるかもしれない（act は SwiGLU のあと）。
  - G0 のテストで実際の層の値の最大を記録する。
  - あふれるなら、その行列だけ float の行列にする（ABYSS_MM_XF32 の仕組みを使う）。
- 専門家のタイルが半分空く。16 行のタイルか、gate/up を 1 回にまとめるかは、測ってから。
- 注意の中身をトークンごとに回すと、p4k で遅い部分が残る。G3 で扱う。
- prefill の途中の状態（KV、pooled、ssm/conv、PLE ring）の md5 は、今の経路と一致しなくなる。
  - 代わりに、`ABYSS_STATE_MD5` が 2 回で一致することを確かめる。
