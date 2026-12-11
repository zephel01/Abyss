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
- bfloat には頼らない（M1 も動かす範囲に入れるため）。X は half、足すのは float。
- 診断用に `ABYSS_MM_XF32=1` を用意する。タイルを half にせず float で持つ（W も X も float、遅い）。half のタイルにした丸めが品質にどれだけ効くかを切り分けるため。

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
  - 1 つの ubatch = 1 つの command buffer（G1 の設計。0c で数層ごとに分けた）。
  - head は使わない。今と同じく、最後の位置は decode 側で head つきで流す。
- scratch は T 列ぶん。1 トークンあたり約 529 KB なので、T=512 で約 264 MiB（詳しくは「T ごとの作業用メモリ」）。
  - GEMM の prefill を使うときだけ確保する。
  - 起動時のメモリの見積もり（リリース前の項目 3）にも入れる。
- ubatch の大きさは、結果に影響しない設計にする。
  - 各トークンの各出力の足す順番は T によらない。
  - GDN もトークン順。
  - よって T=512 と T=256 で md5 が同じになるはず。これも確かめる（要件ではない）。


## まとまりの中で前の位置を読むもの（T = 32〜2048）

このモデルの値（GGUF から）：

| 値 | 値 |
|---|---|
| PLE の n-gram | 3 |
| PLE の conv の長さ | 4 |
| PLE の conv の間隔 | 3（n-gram と同じ） |
| PLE の ring | 16 位置 |
| indexer の G（何位置で 1 ブロックにするか） | 4 |
| indexer の top_k | 2048（512 ブロック） |
| GDN の conv | 4 |

### PLE の ring（16 位置）

- 今の ple_mix は 1 トークンずつ、次の順に処理する。
  1. 自分の位置の normed を ring[p % 16] に書く。
  2. p−3・p−6・p−9 の normed を ring から読んで conv する（戻るのは最大 (4−1)×3 = 9）。
- T 列を 1 回の dispatch でまとめると、2 つ問題が起きる。
  1. 位置 p+c と p+c+16 が ring の同じ場所に書く（T > 16 で起きる）。
  2. まとまりの中で前の位置の normed が、まだ書かれていないかもしれない。
- ring を大きくするのではなく、まとまりの中は 3 段に分ける。T がいくつでも動き、ring は 16 のまま。
  1. `ple_mix_a`（grid.y = トークン）：各トークンの gate、gv、normed を計算し、T 列の作業用バッファ（stage）に書く。
     - トークンどうしで依存しない。
  2. `ple_mix_b`（grid.y = トークン）：conv と R の更新。
     - 戻り先がまとまりの中（c − back ≥ 0）なら stage[c − back] を読む。
     - まとまりより前なら ring[(p + c − back) % 16] を読む。
     - ring にはまだ、まとまりの前の 16 位置が残っている。戻るのは最大 9 なので足りる。
  3. `ple_ring_put`：stage の最後の min(T, 16) 位置を ring[(p + c) % 16] に書く。
     - 次のまとまりと decode は、今と同じ ring を読む。
- 足す順番（conv の k の順）は今と同じ。なので PLE の値は今と同じ bits になるはず。
- 確かめ方：
  - 単体テストで、T = 1, 9, 10, 16, 17, 512, 2048 と、まとまりの始まり p = 0, 5, 16 の組み合わせを試す。
  - 今の ple_mix を 1 トークンずつ流したものと、R と ring が bits で一致すること。

### indexer の pooled（G = 4）

- 今の attn_prep は、自分の位置で G の区切りが閉じると（(p+1) % 4 == 0）、pooled を計算する。
  - ikc から同じブロックの前の 3 行を読み、平均・norm・RoPE をかける。
- T 列をまとめると、前の 3 行が同じ dispatch の別の threadgroup で書かれる。なので、読むときにまだ書かれていないかもしれない。
- まとめるときは 2 段に分ける。
  1. `attn_prep_ub`（grid.y = トークン）：q・K/V の行・indexer の q・ikc の行を書く。pooled は書かない。
  2. `pool_ub`（1 threadgroup = 1 ブロック）：[p, p+T) の中で閉じるブロック b = (q+1)/4 − 1 の pooled を計算する。
     - 前のまとまりにまたがるブロックも同じ。ikc はキャッシュ全体なので、前の行も残っている。
- 足す順番（j = 0..3）は今と同じ。なので pooled は今と同じ bits になるはず。単体テストで確かめる。
- 閉じていない最後のブロック（T が 4 の倍数でないとき）は、今と同じく、閉じる位置が来たときに計算される。

### GDN の conv（4）と再帰

- gdn_seq が 1 つの kernel の中でトークン順に回すので、まとまりの中の依存は kernel の中で解ける。
- 前のまとまりから引き継ぐのは、conv 状態（3 位置）と ssm 状態だけ。どちらも今の p&1 のバッファ。

## T ごとの作業用メモリ

- 今の scratch（NCOL = 8 列）は、列ごとに 64 語へ切り上げて確保している。
- GEMM の prefill では、これを T 列にする。
- 1 トークンあたりの量（4 本の hyper-connection の流れを含む）：

| 種類 | 中身 | 1 トークンあたり |
|---|---|---|
| hyper-connection（4 本 × 2048） | R、xn、u、PLE の key、PLE の stage（normed と gv） | 192 KB |
| 密な行列の入出力 | x、y、qkvz、ba、h、gy、qg、k/v/iq/ik の raw、qr、iqr、og、t、lo | 約 211 KB |
| 専門家（top-8 + shared） | g、up、act（9 × 512）、d（9 × 2048）、router、eid、ewt、sgr | 約 125 KB |
| その他 | PLE の emb・value、moe_map の行のリスト | 約 17 KB |
| 合計 |  | 約 529 KB |

- 注意の中身は、問い合わせ 64 個ずつで回す。なので、その作業用メモリは T によらない。
  - part_o：64 × 16 ヘッド × 8 区間 × 256 = 8 MiB
  - indexer の sc/sel/list：64 × 3 × ctx/4 語。ctx 8k で 6 MiB、32k で 24 MiB
- T ごとの合計：

| T | 列ごとの scratch | 注意（ctx 8k / 32k） | 合計（ctx 8k / 32k） |
|---|---|---|---|
| 32 | 16.5 MiB | 14 / 32 MiB | 31 / 49 MiB |
| 256 | 132 MiB | 14 / 32 MiB | 146 / 164 MiB |
| 512 | 264 MiB | 14 / 32 MiB | 278 / 296 MiB |
| 1024 | 529 MiB | 14 / 32 MiB | 543 / 561 MiB |
| 2048 | 1058 MiB | 14 / 32 MiB | 1072 / 1090 MiB |

- 減らす余地がある。GEMM の経路では、g・up・h・u・t・lo を使わない（1 トークンあたり約 108 KB）。
  - 必要なら G4 で外す。そうすると約 421 KB/トークン、T=512 で約 211 MiB。
- 既定の T の決め方：
  - G2 のあとに、T = 512 / 1024 / 2048 で prefill の tok/s と、実際に確保したメモリ（Metal の allocatedSize）を測る。
  - 速さの伸びが 5% 未満なら、小さい方を既定にする。
- 起動時の確認と README：
  - 必要なメモリの計算（モデル + engram + KV + 作業用）に、この表の「合計」を加える。既定の T と、指定された `--max-context` で計算する。
  - `ABYSS_UBATCH` で T を下げればメモリが減ることも、README に書く。

## 注意（attention）を、まとまりの中で因果的に計算する方法（G1 で決める）

G3（T 個の問い合わせを 1 つのタイルで処理する kernel）を作るかどうかに関係なく、G1 で次の方法にする。
G3 は、この方法のまま kernel の中身を速くするだけ。

1. 書く段（T 列まとめて）：
   - 射影は GEMM。
   - `attn_prep_ub` が、まとまりの全位置の K/V の行・ikc の行・q・indexer の q を、キャッシュとトークンごとの scratch に書く。
   - そのあと `pool_ub` が、閉じたブロックの pooled を書く。
2. 読む段（問い合わせ 64 個ずつ。grid.z = 問い合わせ）：
   - 位置 q = p + c の問い合わせは、次の範囲だけを読む。
     - セル数：n = q + 1
     - 閉じたブロック：complete = (q + 1) / 4
   - 今の attn_split / attn_merge と qsa_* は、すでに n と complete で範囲を切っている。
     - なので、「n と complete を問い合わせごとに grid.z から計算する」ように変えるだけ。
   - 書く段のあとなので、q より前の行と、q までに閉じたブロックは、すべて書かれている。
   - q より後の行もキャッシュにあるが、読まない。これで因果が保たれる。
3. indexer の選択（complete > 512、つまり位置 2048 以降）：
   - qsa_score / rank / list を、問い合わせごとの sc/sel/list（64 列）で回す。
   - 位置 2048 より前は dense なので、選択はしない。
4. 足す順番：
   - 各問い合わせの split の区間の分け方と、merge の順番は、今と同じにする（区間は n から決まる）。
   - なので、注意の出力は今の 1 トークンずつと同じ bits になるはず。
   - G1 の単体テストで、1 トークンずつ流した og と比べる。
- dispatch の数：
  - 注意の層 1 つ・問い合わせ 64 個につき、split・merge（位置 2048 以降は qsa の 3 つも）。
  - 1 トークンずつの dispatch はなくなる。
- G3 を作るとき：
  - 同じ KV ヘッドを使う 8 つの q ヘッドと、隣り合う問い合わせで、K/V のタイルを共有する（flash attention の形）。
  - 因果の境界は、タイルの中で n を超えるセルを捨てるだけ。上の 1・2 の段の分け方は変えない。

## 段（それぞれコミット・push）

| 段 | 内容 | 合格の条件 |
|---|---|---|
| G0 | `mm_<型>`（6 型）と単体テスト（CPU の参照と比べる）。マイクロベンチ：Q8_0 2048×12288 と Q4_K の専門家形で、T = 32/64/128/256/512 の TFLOPS | テスト合格。Q8_0 2048×12288, T=512 で実効 4 TFLOPS 以上（足りなければタイルを見直してから先へ） |
| G1 | `encode_ub`：密な行列をすべて GEMM、小さい kernel を T 列まとめ、gdn_seq。専門家は仮に今の列ごとの GEMV、注意の中身は列ごと | `--score` が基準内、2 回で md5 一致、prefill tok/s |
| G2 | moe_map + mm_id（gate/up/down）、combine を T 列。そのあと T = 512 / 1024 / 2048 で prefill の tok/s とメモリを測り、既定の T を決める | 同上、pp512 を llama-bench と同じ条件で |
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

## G1 の結果（ABYSS_PREFILL=gemm、M3 Max）

- 埋め込みから MoE まで、まとまり（ubatch）ごとに 1 つの command buffer で流す。ただし、専門家（routed experts）は列ごとの gemv のまま。mm_id は G2 で入れる。
- ubatch の大きさは ABYSS_UBATCH で決める。既定は 512。G1・G2 では上限 1024 だった（2048 以上では p4k で GPU のタイムアウトが起きた）。0c で command buffer を層ごとに分けたので、今は上限がない（下限 8）。
- 注意（attention）の読み出しは、QCH = 64 列ずつに分けて行う。作業用メモリが 64 列分しかないため、1 回で全列を処理すると後の列が前の列を上書きした。
- 結果は ubatch の大きさに依らない。p4k では、ub 8 / 64 / 128 / 512 の `--score` がすべて同じだった。

| prompt | gemv | gemm |
|---|---|---|
| p4k prefill | 191.9 tok/s | 389.0 tok/s（ub512）、391.8 tok/s（ub1024） |
| p512 prefill | 92.7 tok/s | 391.7 tok/s |

| set | gemv top-1 / KL | gemm top-1 / KL |
|---|---|---|
| ja | 94.53% / 0.0396 | 93.55% / 0.0423 |
| code | 94.73% / 0.0143 | 94.73% / 0.0151 |
| p4k | 96.09% / 0.0144 | 96.68% / 0.0151 |
| kl_en | 95.69% / 0.0167 | 96.09% / 0.0177 |
| kl_ja | 88.06% / 0.0538 | 88.26% / 0.0542 |
| kl_code | 92.17% / 0.0309 | 92.37% / 0.0316 |
| kl_md | 91.98% / 0.0188 | 93.15% / 0.0186 |

## G2 の結果（moe_map + mm_id、M3 Max）

- 専門家（routed experts）の gate・up・down を `mm_id_<型>` の GEMM にした。
  - 並べ替えは `moe_map`（1 つの threadgroup、原子操作なし。llama.cpp の kernel_mul_mm_id を参考）。
  - 専門家ごとに 32 行ずつの「切れ端」を作り、グリッドの y で回す。
- MTP のプロンプト側（MTP 層の K/V の行）も ubatch の経路に載せた（G4 の予定を前倒し）。
  - trunk の T 列のあと、残っていた residual の書き込みを R に適用する。
  - そのあと、R の列 c から MTP の行を 1 列ずつ書く（`encode_mtp` の rcol）。
- `ABYSS_MM_ID=0` で G1 の形（専門家は列ごとの gemv）に戻せる。G1 の md5 と一致する。
- 単体テスト：488 件合格（G2 の 24 件を含む）。moe_map の切れ端と行は完全一致、mm_id は double の参照と比べた。

### 品質（`--score`、llama.cpp Metal の同じ参照の値と比べる）

基準：top-1 は llama.cpp −1.0 ポイント以内、KL は ±0.003 または ±10% 以内。

| set | gemm（G2）top-1 / KL | llama.cpp top-1 / KL | 差 | 判定 |
|---|---|---|---|---|
| gen_ja | 93.75 / 0.042601 | 94.14 / 0.041331 | −0.39 / +3.1% | 合格 |
| gen_code | 95.31 / 0.013243 | 94.73 / 0.015659 | +0.58 / −0.0024（−15.4%） | 合格（±0.003 の側） |
| gen_p4k | 97.85 / 0.013597 | 96.48 / 0.014583 | +1.37 / −6.8% | 合格 |
| kl_en | 95.89 / 0.019921 | 96.48 / 0.017341 | −0.59 / +0.00258（+14.9%） | 合格（±0.003 の側。いちばん線に近い） |
| kl_ja | 88.26 / 0.052201 | 88.06 / 0.054013 | +0.20 / −3.4% | 合格 |
| kl_code | 92.37 / 0.030005 | 92.37 / 0.030964 | 0 / −3.1% | 合格 |
| kl_md | 92.76 / 0.018128 | 91.59 / 0.017987 | +1.17 / +0.8% | 合格 |
| gen_ja（G1 gemm） | 93.55 / 0.042300 | 94.14 / 0.041331 | −0.59 / +2.3% | 合格 |

- KL が gemv より少し上がるのは、X を half に丸めるため。`ABYSS_MM_XF32=1`（タイルを float、W も X も）では kl_en 0.017193、gen_ja 0.039867 で、gemv（0.016688、0.0396）に近づく。
- `--score` の制限：プロンプトの先頭（kl_* は 16 トークン、gen_p4k は 4027 トークン）だけが GEMM を通り、採点する行は 1 トークンずつ流す。採点の行まで GEMM にするには、head を encode_ub の中で mm にする必要がある（G4 の候補）。

### MTP の受理率（gen 256、greedy、2 回で同じ）

| prompt | gemv の prefill | gemm の prefill | gemm、MTP の行を書かない（診断） |
|---|---|---|---|
| ja | 100/156（0.641） | 93/162（0.574） | 92/164（0.561） |
| code | 112/144（0.778） | 108/147（0.735） | 108/147（0.735） |
| p4k | 105/151（0.695） | 111/145（0.766） | 106/149（0.711） |

- gemm と gemv では生成する文が違う（md5 が違う）ので、受理率の差はその違いも含む。また、MTP の行を書かなくても受理率はあまり下がらない。なので、受理率だけでは KV の正しさを判定できない。
- そこで、prefill のあとの K/V を直接比べた（gemv の値に対する相対差、p4k は行ごとの中央値）：

| | trunk の最後の注意層 | MTP 層 |
|---|---|---|
| ja（全体） | 0.043 | 0.018 |
| code（全体） | 0.095 | 0.038 |
| p4k（行の中央値、K） | 0.061 | 0.055 |
| p4k、ABYSS_MM_XF32=1（行の中央値、K） | 0.037 | 0.032 |
| MTP の行を書かない | — | 1.000 |

- MTP 層の差は trunk の差と同じ大きさで、trunk の R に沿っている。p4k の差は X を float にしても半分以上残るので、主な原因は足す順番の違いが 40 層と長い文脈で広がることで、MTP の書き方の誤りではない。

### 速さ（同じ日・同じ条件：Chrome と Teams なし、冷えてから、3 回の中央値）

| | p512 prefill | p4k prefill | 生成（p512 のあと / p4k のあと） |
|---|---|---|---|
| llama.cpp Metal（llama-completion、-fa on、-b 4096 -ub 512） | 1083.6 | 1025.0 | 60.9 / 60.0 |
| abyss gemv | 195.1 | 188.9 | 80.4 / 76.4 |
| abyss gemm ub 512 | 773.4 | 727.7 | 80.8 / 77.6 |
| abyss gemm ub 1024 | 774.2 | 829.1 | 80.1 / 77.2 |

- 単位は tok/s。生成は 128 トークン、MTP なし。
- llama-bench と llama-batched-bench は、engram（`--ple`）を読めないので使えない（分割ファイルの 2 つ目として読ませても、分割番号が合わず失敗する）。STAGE0 と同じ llama-completion で、プロンプトを 1 つのまとまりで流した。
- gemm は llama.cpp の 0.71 倍（p512）、0.81 倍（p4k, ub 1024）。残りは注意（attention）の中身を列ごとに回している部分で、G3 で扱う。

### ubatch の大きさと作業用メモリ（ctx 8192、ABYSS_MEM=1 で実際に確保した量）

| ub | 作業用（scratch） | 持ち続ける状態（KV、ik、pooled、ssm、conv、rope） | 重み（モデル 24.72 GB + engram 11.52 GB） | 合計 |
|---|---|---|---|---|
| gemv（ub なし） | 13 MB | 377 MB | 36.24 GB | 36.63 GB |
| 128 | 79 MB | 377 MB | 36.24 GB | 36.70 GB |
| 512 | 262 MB | 377 MB | 36.24 GB | 36.88 GB |
| 1024 | 506 MB | 377 MB | 36.24 GB | 37.12 GB |

- 1 トークンあたり約 476 KB（設計の見積もりは約 529 KB）。
- 既定は 512 のまま。ub 1024 は p4k で 14% 速く、決め方（5% 以上なら大きい方）では 1024 になる。ただ、長い文脈（ctx 32k）での GPU のタイムアウトをまだ確かめていない。下の候補を入れたあとで決める。

### まとまりを数層ごとに別の command buffer に分ける（G2 のあとの修正 0c で入れた）

- G2 までは 1 つのまとまり（ubatch）を 1 つの command buffer で流していた。T が大きいと 1 つの command buffer が長くなり、GPU のタイムアウトに当たった（p4k で ub 2048）。そのため上限を 1024 にしていた。
- 今は `ABYSS_UB_SPLIT` 層ごと（既定 10、0 で分けない）に command buffer を分ける。MTP の行は別の command buffer にする。上限 1024 は外した。
  - 境目を越えて持ち越すのは R と、まだ書いていない残差（pend_ と、その値が入っている y_ か d_、inj_、ewt_、sgr_）。どれも消えないバッファにあり、command buffer の順番は共有のイベントで決まる。
  - 境目では commit だけして待たないので、GPU が前の command buffer を流している間に CPU が次を encode する。
  - 1 つの command buffer は最小で 1 層。T が非常に大きく文脈も長いと、1 層でもタイムアウトに当たる可能性は残る。
- mm_id の対応表（moe_map）は T × 専門家数 ≤ 16384 行まで（ub 2048 まで）。それを超える ub では専門家が列ごとの gemv（G1）に戻り、起動時にそう表示する。
- prefill の command buffer は最大 32 個まで持ち、それを超えたら古いものから待って状態を確かめる（キューは 64 個まで）。失敗したら生成を止めてエラーを返す。
- 長い文脈での既定の ub も、これを入れてから決める。

## 確かめ方を強くした結果（G2 のあとの 1-1〜1-5）

### 1-1・1-2：GEMM の prefill から出した logits を、gemv と対にして比べる

- `ABYSS_SCORE=gemm`（`ABYSS_PREFILL=gemm` と一緒に使う）で、採点する文全体を GEMM の prefill で流す。その最後の残差から、列ごとに encode() と同じ kernel で head を流して logits を出す。head を列ごとにするのは、比べる差に head の half の丸めを入れないため。
- gemv の `--score --out` を基準（`--ref`）にして、gemm の KL と top-1 一致を出す。llama.cpp との比較も今までどおり残す。
- ubatch の境目の置き方を 3 通り（ub 512、ub 128 で最初が 50、ub 512 で最初が 300）にしても、どの行の値も同じだった。列ごとの計算は境目の場所によらない。

| 文（528 トークン、17 から） | gemv 対 llama | gemm half 対 gemv：KL / top-1 | gemm XF32 対 gemv：KL / top-1 |
|---|---|---|---|
| kl_ja | 0.05384 | 0.016754 / 92.37% | 0.000126 / 99.80% |
| kl_code | 0.03094 | 0.010088 / 96.09% | 0.000141 / 100% |
| kl_en | 0.01669 | 0.005011 / 97.65% | 0.000726 / 99.22% |
| kl_md | 0.01885 | 0.010026 / 95.30% | 0.000394 / 99.22% |
| p4k（1800〜4539 の 2740 行） | — | 0.120 / 92.88% | 0.056 / 95.44% |

- 短い文では、half と gemv の差はほとんど X を half にした丸めから来る（XF32 にすると KL が約 100 分の 1）。
- p4k の KL は行の中央値 0.0013 で、ところどころ大きく跳ねる（50 行で 0.5 を超え、最大 11）。`ABYSS_ATTN_DENSE=1`（測定用：indexer の選択をやめて全部読む）でも変わらない。原因は 1-3 で分かった。MoE の専門家の入れ替わりで、配線の誤りではない。

### 1-3：層ごとの R（encode と encode_ub）

- `--rcmp`（`ABYSS_LAYERS=k`）で、k 層のあとの R を 1 位置ずつ（encode）とまとめて（encode_ub）比べる。最後の層で選ばれた専門家の集合も比べる。
- ja（64 位置）は XF32 で 40 層まで rel 2e-5 以下で、なめらかに増える。

| p4k（2130 位置）、XF32 | rel | 最も離れた位置 | 専門家の集合が違う位置 |
|---|---|---|---|
| 3 層 | 2.0e-6 | — | 0 |
| 4 層 | 1.1e-3 | 1160（3.8e-2） | 1（1160、gemv のルーター差 1.24e-5） |
| 5 層 | 1.9e-3 | 1160 | — |
| 40 層 | 1.1e-1 | — | — |

- 差が跳ねるのは、ルーターの k 番目と k+1 番目の差が 1e-5 程度の位置で、選ばれる専門家が 1 つ入れ替わったとき。そこから GDN の再帰と注意を通して後ろの位置に広がる。half では 1 層目だけで 2130 位置中 6 か所が入れ替わる（差 1.8e-5〜6.3e-5）。
- 位置が多いほど入れ替わる機会が増えるので、長い文では KL が跳ねる。足す順番が違う実装どうし（gemv と llama.cpp も）では避けられない差。

### 1-4：gemm の経路の順番の確かめ

| | ja の状態 md5（k / ssm / ple） | p4k の状態 md5（k / ssm / ple） | 生成 md5 |
|---|---|---|---|
| gemm | 2f03e261 / 2eceda7b / 17877b65 | 6f5627d5 / 2bb52e97 / 9a540481 | 同じ |
| ABYSS_BARRIER=1 | 同じ | 同じ | 同じ |
| ABYSS_UNFUSE=conc | 同じ | 同じ | 同じ |

（k、v、ik、pooled、ssm、conv、ple の 7 つとも一致。）

### 1-5：活性の最大値（ABYSS_ACT_MAX=1、gemv の経路、prefill のあと）

| GEMV の入力（重みの形） | ja | code | p4k |
|---|---|---|---|
| hc t（lo = silu(t / hc)） | 328.3 | 368 | 404.9 |
| hc down xn 8192 | 311.7 | 311.7 | 311.7 |
| Q6_K 512x2048 | 304.1 | 304.1 | 181.9 |
| Q8_0 512x2048 | 52.29 | 50.37 | 95.46 |
| Q8_0 2048x8192 / 2048x512、BF16 2048x512 / 2048x128 | 90.23 | 90.23 | 90.23 |
| Q5_K 512x2048 | 76.43 | 76.43 | 76.43 |
| Q8_0 2048x12288 / 2048x64 | 48.56 | 48.56 | 48.56 |
| router 2048x256、専門家の gate/up | 20.79 | 20.79 | 16.49 |
| BF16 2048x8192 / 2048x2048 | 1.136 | 1.286 | 2.035 |

- どれも half の上限 65504 の 1% 未満。X を half にしてもあふれない。half の差は丸めだけから来る。

### X の型（2 の決め方は、試験版では測らずに half のまま）

- 既定は half（W も X もタイルは half、和は float）。llama.cpp との基準に合格している。
- `ABYSS_MM_X=float`：W は half、X は float のタイル（`mm_<型>_xf`、`mm_id_<型>_xf`）。ja の gen 256 は md5 e79cc1d7（2 回で同じ）。
- `ABYSS_MM_XF32=1`：W も X も float（診断用）。ja の gen 256 は md5 340dd112 で、gemv と同じ出力になった。

## 試験版の既定（2026-12-11）

- prefill の既定を gemm にした。`ABYSS_PREFILL=gemv` で 1 位置ずつの経路（基準）に戻る。gemv の md5 は変わらない（340dd112 / d3001c78 / 8c29e913）。
- ubatch の既定は 2048（`ABYSS_UBATCH` で変えられる。文脈より広くはしない）。X は half のまま。
- 文脈の長さは既定・上限とも 8192。超えると `ERR context N > 8192` を出して止まる（`ABYSS_CTX_UNCHECKED=1` で警告つきで通す）。

8k の確認（プロンプト 7900 トークン、生成 256、各 2 回。M3 Max 64GB）：

| 設定 | prefill（1 回目 / 2 回目） | 生成 | md5（2 回） | 常駐メモリ |
|---|---|---|---|---|
| ub 2048、MTP なし | 835 / 783 tok/s | 58.1 tok/s | 99294018 一致 | 37.61 GB |
| ub 2048、MTP あり | 647 / 623 tok/s | 100.0 tok/s | 99294018 一致 | 37.61 GB |
| ub 512、MTP なし | 611 / 616 tok/s | 60.1 tok/s | 99294018 一致 | 36.88 GB |
| ub 512、MTP あり | 576 / 564 tok/s | 91.3 tok/s | 99294018 一致 | 36.88 GB |

- どれもタイムアウトやエラーはなかった。ub 2048 で問題ないので既定は 2048 にした。
