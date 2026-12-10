# Abyss Metal 段階 1：骨組みと正しさ（設計）

作成 2026-12-10。計画書は [PLAN.ja.md](PLAN.ja.md)、基準と内訳は [STAGE0.ja.md](STAGE0.ja.md)。

## 決めたこと

| 項目 | 決定 | 理由 |
|---|---|---|
| 言語 | **C++17＋Objective-C++（`.mm`、ARC）**。Metal に触るのは数ファイルの `.mm` だけにし、残りは C++ で書く | 外部ヘッダが要らない（metal-cpp は取り込みと手動の参照カウントが要る）。`MTLResidencySet` などの新しい API をそのまま使える。ggml の Metal と同じ作り |
| ビルド | `metal/CMakeLists.txt`（ルートの CUDA 用 CMake とは別）。`.metal` はビルド時に `xcrun metal` → `metallib` で `abyss.metallib` にする | Xcode があることを確認済み（`/Applications/Xcode.app`）。読み込み時にソースからコンパイルしないので、起動が速い |
| 実行ファイル | `build-metal/abyss-metal` | サーバーからは CUDA 版と同じ `--serve` で起動する |
| 1 トークン | **コマンドバッファ 1 本。間接コマンドバッファは使わない** | encode は 1 ディスパッチ 0.07〜0.3 µs で、GPU（依存つき 1.1〜1.3 µs）より 4〜15 倍速い（STAGE0 の追記）。間接コマンドバッファは、encode が GPU より遅いと分かってから考える |
| エンコーダ | 1 本のコマンドバッファの中に、serial dispatch のコンピュートエンコーダを 1 本置く。依存のない演算を並べる区間だけ concurrent＋バリアにする | serial が一番安い（1.11 µs、バリアは 1.27 µs） |
| 先行投入 | トークン N の GPU が終わる前に、N+1 のコマンドバッファを encode して投入する | 境目の CPU 1.2 ms を GPU の裏に隠す |

## GGUF を mmap して、コピーせずに MTLBuffer にする

試した結果（`~/abyss-bench/stage0/chain/mm.swift`）：

| 項目 | 値 |
|---|---|
| `maxBufferLength` | 41.7 GB（モデル 24.7 GB、engram 11.5 GB のどちらも 1 本に入る） |
| `recommendedMaxWorkingSetSize` | 55.7 GB |
| `mmap(PROT_READ, MAP_SHARED)` → `newBufferWithBytesNoCopy` | 2 ファイルで 1.3 ms。`contents()` は mmap の先頭と同じアドレス |
| `MTLResidencySet` に 2 本を入れて `requestResidency` | 6.5 s（ページキャッシュに載っている状態で）、36.2 GB |
| GPU から末尾付近の 64 か所を読み、CPU と比べた | 一致 |

作り：

1. ファイルごとに `open` → `mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0)` で全体を map する。`len` はファイルサイズを 16 KiB（ページ）に切り上げた値。
   - mmap の先頭はページ境界なので、no-copy の条件（先頭と長さがページの倍数）を満たす。
   - 末尾の端数ページのうちファイルの外側は GPU が読まない（テンソルはファイルの中にある）。
2. `newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked deallocator:nil` でバッファにする。
3. テンソルは「(バッファ番号, オフセット)」で持ち、カーネルには `setBuffer:offset:` で渡す。GGUF のデータ領域は 32 バイト境界に揃っている。
4. 重み・engram・作業用バッファ（活性、KV、GDN の状態）を 1 つの `MTLResidencySet` に入れて、コマンドキューに付ける。エンコーダごとの `useResource` は要らない。
5. 分割 GGUF（`-0000N-of-0000M`）は、ファイルごとにバッファ 1 本。手元の UD-Q4_K_XL は 1 ファイル（24.7 GB）。

メモリ：重み＋engram で 36.2 GB が常駐する（64 GB の Mac で余裕あり）。engram は 1 トークンで数行しか読まないが、GPU で引き当てるには常駐が要る。16 GB・24 GB の Mac で engram を常駐させない作りは、後の段階で考える。

## 1 トークンの流れと先行投入

GPU 側のバッファ：

| バッファ | 置き場 | 中身 |
|---|---|---|
| `hist` | shared | トークン列（プロンプト＋生成）。位置 p の入力は `hist[p]` |
| 活性・KV・GDN の状態 | private | 1 トークン分の作業領域、full attention 10 層の KV と indexer のキー、GDN 30 層の状態（各 2 MB）と conv の状態 |
| `ev` | `MTLSharedEvent` | コマンドバッファ N の最後で値 N を立てる。N+1 の先頭はそれを待つ |

位置 p のコマンドバッファ：

1. 先頭で `ev` ≥ p−1 を待つ（同じキュー内でも、追跡しないバッファは順序が保証されないため）。
2. `hist[p]` から埋め込みを引き、engram の n-gram の行を `hist[p−k..p]` から GPU で引き当てる（IQ4_NL を展開）。CPU の `madvise` もコピーもない。
3. 40 層 → output → **argmax（同点なら小さい ID）**。
4. `p+1 ≥ プロンプト長` なら、結果を `hist[p+1]` に書く。プロンプトを読んでいる間は書かない（`hist[p+1]` は CPU が先に入れたプロンプトの値）。
5. `ev` に p を立てる。

位置は CPU が前もって分かっているので、`setBytes` で渡す。データで決まるのはトークン ID だけで、それは GPU の `hist` の中で次に渡る。

CPU のループ（深さ 2）：

```
GEN を受けたら hist[0..n) にプロンプトを書き、p = 0 から：
  cb[p] を encode・commit
  loop:
    if p+1 < 上限: cb[p+1] を encode・commit        ← 先行投入
    cb[p] の完了を待つ
    p+1 ≥ n なら t = hist[p+1] を読み、"T t" を出す
    t が止める ID か、STOP が来たか、max_new に達したら抜ける
    p += 1
  先行投入した 1 本の完了を待ち、その出力は捨てる
DONE を出す
```

- 止める判断は 1 トークン遅れる。余分の 1 本は捨てる。max_new は CPU が前もって分かるので、上限を超えて投入しない。余分が出るのは止める ID と STOP のときだけ。
- **捨てた 1 本で GDN の状態が 1 歩進んでしまう。** そこで、GDN と conv の状態は位置の偶奇で 2 面を交互に使う（p 番目は面 p%2 を読み、面 (p+1)%2 に書く）。1 トークン戻すときは、面の番号を戻すだけで済む。
  - 書く量は書き換えでも別の面でも同じなので、速さは変わらない。メモリは 60 MB 増える。
  - 後の MTP の巻き戻しにも同じ考えが使える。
  - KV と `hist` は位置で書くので、捨てた分は次の書き込みで上書きされる。
- 段階 1 のプロンプトは、上と同じコマンドバッファで 1 トークンずつ読む（4K プロンプトで 1 分強。プロンプトの速さは段階 4）。GEN ごとに状態を初期化し、会話のキャッシュは持たない。

## 標準入出力（GEN プロトコル）

`serve/server.py` の `StrataEngine` が読む形に合わせる。段階 1 で対応するのは、その一部。

起動：`abyss-metal --serve --model <gguf> --ple <engram> [--max-context N]`

| 向き | 行 | 段階 1 |
|---|---|---|
| 出力 | `INFO engine=abyss-metal-<版> ...` | 起動時 |
| 出力 | `READY <max_context> stop` | 読み込み・常駐が終わったら。`stop` は STOP に対応する印 |
| 入力 | `GEN <max_new> [key=value ...] <id,id,...>` | 対応する。キーは `temperature=0` と `stop_ids=` だけを使う。`stop_ids` がなければ GGUF の EOS・EOT で止める |
| 入力 | `temperature>0` などの標本化のキー | まだ対応しない。`NOTE` で知らせて greedy で動く |
| 入力 | `STOP` | 対応する（標準入力を読むスレッドが旗を立てる）。終わりは `cancel` |
| 入力 | `GENI`、`BIAS` など | `ERR unsupported` を返す |
| 出力 | `PP <read> <total> <ms> <tok_s>` | プロンプトを読んでいる間、一定の間隔で出す |
| 出力 | `T <id>` | 生成した 1 トークンごと。止める ID も出す（CUDA 版と同じ） |
| 出力 | `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish>` | `finish` は `stop`、`length`、`cancel` のいずれか |
| 出力 | `ERR <msg>` | 失敗したとき |

検証用のスコアのモード（サーバーは使わない）：`abyss-metal --score --model ... --ple ... --ids <file> --from <c> [--ref <ref.top20>] [--out <own.top20>]`。正解のトークンを 1 つずつ与え、位置 c-1 から末尾の 1 つ前までを採点する。ref と比べた 1 位の一致率と KL を 1 行で出し、自分の上位 20 個を ref と同じ形（`STRATA_GLM_SCORE_TOPK`）で書き出す。計算は `metal/tools/topk_score.h`（CUDA 版 `generate.cpp` の `STRATA_GLM_SCORE_TOPK` と同じ式）。llama.cpp（Metal）は同じヘッダーを使う `metal/tools/llama_score.cpp` で同じように計る。

## 正しさの確かめ方

1. **カーネルごと**：CPU の参照（ggml の各形式の展開を C++ で書いたもの。Abyss の `src/kernels/*_parity.cpp`（GDN、hc4、ルーター、QSA の indexer・top-k、PLE）があるものはそれを使う）と、各カーネルの出力を比べる単体テスト（`metal/tests/`）。
2. **全体（2026-12-10 に基準を変更、同日に 93% を llama.cpp との差に変更）**：`~/abyss-bench/ref/`（CUDA 版 Abyss、README.ja.md）の 7 本（kl_code／en／ja／md の 511 行、gen_ja／code／p4k の 512 行）を、スコアのモードで同じトークン列を与えて比べる。
   - 1 位の一致率が、llama.cpp（Metal、1 トークンずつ流す経路、`llama_score --one`）を同じ方法で比べた値との差 **−1.0 ポイント以内**（固定の 93% にはしない。kl_code・kl_ja・kl_md は llama.cpp でも 88〜93%）。
   - 上位 20 個の外を 1 つにまとめた KL の平均が、llama.cpp との差 **±0.003 以内、または ±10% 以内**。
   - 基準にする llama.cpp の値は `~/abyss-bench/stage1/llama_metal_one/`（2026-12-10 に計測。下の手順 1 の結果の表）。
   - greedy の出力（md5）が CUDA 版・llama.cpp と一致することは求めない。1 位と 2 位が近い位置で選ぶトークンが入れ替わると、そこから先は別の文章になるため。
3. **決定論**：atomics を使った足し合わせはせず、足す順を固定する。同じ入力を 3 回流して md5 が一致することを確かめる（Metal 版どうし）。

## 手順 1・2 の実装計画

意味の参照先は CUDA 版の `src/core/qwen35_fast_path.cu`、`src/kernels/cuda/qwen35_fast.cu`、`ple.cu`、`glm_hc.cu`、`native_qsa_indexer.cu`。

### 手順 1：骨組み（まず遅くてよいので、正しく全層を通す）

| # | 作るもの | 終わりの条件 |
|---|---|---|
| 1a | `metal/` の CMake、GGUF の読み込み（ヘッダ・メタデータ・テンソル表）、mmap → no-copy、常駐 | テンソル表が `stage0/tensors.txt` と一致する。読み込みから READY まで 10 s 以内（ページキャッシュに載っている状態で） |
| 1b | v0 のカーネル（1 演算 1 ディスパッチ、素直な書き方）：埋め込み、engram の行の引き当て（IQ4_NL）、RMSNorm、行列×ベクトル（F32・BF16・Q8_0・Q4_K・Q5_K・Q6_K）、hc の pre/post、conv1d＋GDN、rope、indexer＋top-k、attention、ルーター＋top-8、専門家の行列×ベクトル（専門家 ID は GPU のバッファから読む。CPU に戻さない）、SwiGLU、argmax | 各カーネルが単体テストで CPU の参照と一致する（相対誤差 1e-5 程度、argmax は完全一致） |
| 1c | 1 トークンの順伝播、2 面の GDN の状態、先行投入のループ、GEN プロトコル、`--dump` | `serve/server.py` から起動して 1 往復できる |
| 1d | 正しさ：上の「全体」の比べ方 | 7 本すべてで、1 位の一致率が llama.cpp（1 トークンずつ）との差 −1.0 ポイント以内、KL が差 ±0.003 以内または ±10% 以内。決定論で、Metal 版どうしの md5 が一致する |
| 1e | 速さを計る（STAGE0 と同じ条件で 3 周の中央値） | 数字を記録する。v0 なので llama.cpp より遅くてよい |

### 手順 2：GEMV（範囲を絞る。2026-12-10 に変更）

段階 0 の見込みでは GEMV の改善で縮むのは約 0.2 ms なので、時間をかけない。作るのは 2a・2b の 2 つまで（2c は確認だけ）。

| # | 作るもの | 終わりの条件 |
|---|---|---|
| 2a | 1b の積み残し：カーネルごとの CPU 参照との単体テスト（`metal/tests/kernels.mm`）。差し替えるカーネルは差し替える前に入れる。手順 3 でまとめる前に、全カーネル分を必ず揃える | 各カーネルが CPU 参照と一致する（相対誤差 1e-5 程度、argmax・top-k は完全一致） |
| 2b | output（Q6_K 2048→248320）を ggml 並みにする（argmax と 1 本にまとめるのは手順 3 へ回した：縮むのは数 µs） | マイクロベンチで約 390 GB/s。単体テストで v0 と一致。1d の基準を満たす |
| 2c | `serve/server.py` から abyss-metal を起動して 1 往復 | 応答が返る |

Q8_0 の大きい GEMV（qkv_gate など）の差し替えはやらない（手順 3 でまとめるときに作り直す）。

### 手順 2.5：長い文脈の attention（split-K）

p4k の生成が v0 で 46 tok/s（短い文脈は 58 tok/s）。attention を 1 ヘッド 1 スレッドグループ（16 個）でしか並べていないのが疑わしい。

| # | 作るもの | 終わりの条件 |
|---|---|---|
| 2.5a | attention（attn_prep、qsa_score／qsa_rank、attn_decode）にかかる時間を、p4k の位置で測る | 1 トークンあたりの ms を記録する |
| 2.5b | KV を区間に分けて並列に計算し、最後に合わせる（split-K、区間の数は固定。合わせる順も固定） | 単体テストで v0 と一致（相対誤差 1e-5 程度）。1d の基準を満たす。Metal 版どうしで md5 が一致。p4k の生成の tok/s を記録する |

手順 2・2.5 の後、手順 3（小さい演算をまとめる）に進む。

### 手順 3：小さい演算をまとめる（設計、2026-12-10）

**ねらい**：GPU 16.2 ms/tok（ja）を合格ライン 12.8 ms に近づける。測った内訳（[STRATA_SURVEY.ja.md](STRATA_SURVEY.ja.md) 2a）：小さい演算 8 種 433 本で 1.8〜2.6 ms、hyper-connection の GEMV 161 本で約 1.3 ms。ディスパッチは 1133 本、serial encoder なのでバリアの区切りも 1133。

**約束**：まとめても、足し算の順番と式は今と同じにする。だから **出力の md5 は手順 2.5（`1b5fed7`）と一致する** のを終わりの条件にする（KL や一致率で見るより厳しい）。Strata のコードは写さない。考え方を参考にした箇所は、コメントに「Strata の〇〇を参考」と書く。

| # | 作るもの | 減る本数 | 参考 |
|---|---|---|---|
| 3a | concurrent encoder ＋ 依存があるところだけバリア。各ディスパッチが読む／書くバッファを宣言し、書かれたばかりのバッファを読むときだけ `memoryBarrier` を入れる（自動）。`ABYSS_BARRIER=1` は今と同じ全部バリア（確認用） | 区切り 1133 → 約 750 | Strata の nb_ とバリアの区切り |
| 3b | hyper-connection の読みを 5 本 → 3 本：`hc_pre`（保留中の書き込み R_c += inj_c·y を適用してから RMSnorm、y は attention の出力か MoE の結合 Σ wt_r d_r ＋ σ(sg) d_sh）、down の GEMV（今のまま）、`hc_up`（threadgroup の中で lo = silu(t/hc) を作り、up の GEMV、σ(u)·xn の平均で x、inj も書く）。resid_add と moe_combine は無くなる（engram の層の直前だけ moe_combine を残す） | −322 | Strata の gr_norm2（書き込みを遅らせて適用）、gr_up |
| 3c | 専門家の gate＋up＋SwiGLU を 1 本（同じ専門家の gate 行と up 行を同じ simdgroup で計算して act を書く。Q4_K・Q5_K・Q8_0）。共有専門家の gate＋up も 1 本（Q8_0） | −120 | Strata の moe_gu、gemv_pair |
| 3d | conv を gdn_step に入れる（値ヘッドの threadgroup が、その q・k・v の窓を自分で計算する。conv の状態はキーヘッドごとに 1 つの threadgroup だけが書く） | −30 | Strata の gdn_step |
| 3e | ルーター（F32 2048→256）と共有専門家のゲート（2048→1）を 1 本の GEMV に | −40 | |
| 3f | 計測：`ABYSS_COUNT`、ja / code / p4k の 3 巡の中央値（熱の記録つき）、7 本の KL | | |

- 合計で 1133 → 約 620 本。見込みは 1.5〜2.2 ms（まとめた分）＋ 0.5〜1 ms（同時に走る GEMV）で、13〜14 ms。12.8 ms に届かない分は、3f の内訳を見て、hyper-connection の GEMV（Strata でも 111 GB/s しか出ていない）と専門家 GEMV の読み方を次に詰める。
- 3a を最初にやる。並べ方を変えるだけで計算は変わらないので、md5 一致の確認が簡単で、3b〜3e の土台になる。
- 窓の組み立てを使い回す（Strata の wcache_）のは、CPU の積み込みが GPU より遅いと分かったときだけ。今はトークンの境目が 0.29 ms で、積み込みは隠れている。
- 各項目の終わりの条件：新しいカーネルは単体テストで、まとめる前のカーネルを順に走らせた結果とビット単位で一致。全体で、ja / code / p4k の 512 トークンの md5 が `1b5fed7` と一致、7 本の一致率と KL が変わらない。速さを記録する。
- 手順 3 の後は、MTP（段階 3：CUDA 版の `src/core/q4x_drafter.cu` を Metal に移す。GGUF の blk.40 を使い、出力は MTP なしと一致させる）、その後にプロンプトをまとめて処理する経路（段階 4）。

## 手順 1 の結果（2026-12-10）

v0（1 演算 1 ディスパッチ、`metal/src/forward.mm`）で全 40 層を通した。テンソル表は `stage0/tensors.txt` と一致（engram の表 1 行が増えるだけ）。読み込みから READY まで 0.6〜1.6 s。GEN プロトコルで 2 往復できた（最初の 8 トークンは CUDA 版の生成と一致）。

### 正しさ（`metal/tools/metal_score.sh`、ref に対する 1 位の一致率 / 上位 20 外をまとめた KL の平均）

| | Metal 版 v0 | llama.cpp Metal（1 トークンずつ） | llama.cpp Metal（プロンプト一括） |
|---|---|---|---|
| kl_code | 91.98% / 0.0310 | 92.37% / 0.0310 | 92.17% / 0.0281 |
| kl_en | 95.89% / 0.0167 | 96.48% / 0.0173 | 97.26% / 0.0148 |
| kl_ja | 88.06% / 0.0539 | 88.06% / 0.0540 | 88.26% / 0.0547 |
| kl_md | 91.98% / 0.0183 | 91.59% / 0.0180 | 93.93% / 0.0191 |
| gen_ja | 94.34% / 0.0399 | 94.14% / 0.0413 | 93.75% / 0.0406 |
| gen_code | 94.73% / 0.0143 | 94.73% / 0.0157 | 94.92% / 0.0135 |
| gen_p4k | 96.09% / 0.0146 | 96.48% / 0.0146 | 96.88% / 0.0132 |

- KL は 7 本すべてで llama.cpp（Metal）と同程度（差は ±0.003 以内）。
- 1 位の一致率は kl_code・kl_ja・kl_md で 93% を下回るが、llama.cpp（Metal）も同じ 3 本で 88〜94%。基準を llama.cpp（1 トークンずつ）との差に直した（差 −1.0 ポイント以内：最も差が大きいのは kl_en の −0.59）。7 本すべて合格。
- kl の 4 本は 528 トークンで、採点は 17 番目のトークン（位置 16 の予測）から（README の「511 行」と合う）。

### 決定論（greedy 512 トークン、3 回）

| | md5（3 回とも同じ） | `ABYSS_BARRIER=1` でも同じ |
|---|---|---|
| ja | 2b14983cf95b3bc4e2002b47569634b6 | ○ |
| code | 80243386bc7257a5af2ef2ff0add4a6a | ○ |
| p4k | ac9e0f2f2163cd3ac5bb2c91b9518766 | ○ |

### 速さ（tok/s、3 回の中央値、生成 512 トークン）

| | ja | code | p4k |
|---|---|---|---|
| Metal 版 v0 の生成 | 57.9 | 58.2 | 46.2 |
| llama.cpp（STAGE0） | 60.3 | 58.2 | 58.4 |
| Metal 版 v0 のプロンプト（1 トークンずつ） | 63 | 64 | 58 |
| llama.cpp のプロンプト（STAGE0） | 481 | 516 | 854 |

- 短い文脈では v0 のままで llama.cpp と同じ速さ。p4k は 20% 遅い（attention が 1 ヘッド 1 スレッドグループで 16 個しか並ばないのが疑わしい。未計測）。
- プロンプトは 1 トークンずつ流しているので llama.cpp の 1/8〜1/14。まとめて流す経路は段階 1 の範囲外。
- 1b の単体テストは、まだカーネルが組めることの確認だけ（`abyss-metal-test`）。全体の比較（上の表）が llama.cpp と同程度なので、CPU 参照との個別比較は手順 2 でカーネルを差し替えるときに足す。

## 手順 2 の結果（2026-12-10）

### 2a：単体テスト（`build-metal/abyss-metal-test [グループ名]`）

全カーネルを CPU 参照（double で計算、ggml と同じ並びの逆量子化）と比べる。76 件すべて合格。

| グループ | 中身 | 最大の誤差 |
|---|---|---|
| gemv | f32・f16・bf16・q8_0・iq4_nl・q4_k・q5_k・q6_k（K2048 M37、ids 付き K512 M21 3 本、x・y の飛び飛び）、Q6_K K2048 M1003 と K768 M3、Q8_0 K2048 M1003 と K4096 M64 | 1e-8 程度（行ごとに Σ\|w·x\| で割る） |
| embed・rms・hc | embed、rms_rows、hc_lo／hc_combine／resid_add | 1e-7 程度 |
| gdn | gdn_conv・gdn_step（最初と 2 回目以降） | 1e-7 程度 |
| attn | attn_prep（p=0、6、7：ブロックが埋まってプールされる所）、qsa_score、qsa_rank（同点あり）、attn_decode（n5、n1003、n1003 選択あり、n4099 選択あり） | 1e-7 程度（K を half で持つ所は 4e-4、許容 1e-3）。V・ik キャッシュ・順位は完全一致 |
| moe | moe_topk（n256 k8、n128 k4、同点あり）、swiglu、moe_combine | top-k の id は完全一致 |
| ple | ple_gather（p=0、1、4、6、12：窓の中に eos）、ple_mix（p=2、20） | 完全一致／1e-7 程度 |
| argmax | 普通、同点、NaN、すべて −inf、チャンクを 1 つ越えた所 | 完全一致 |

### 2b：output の Q6_K GEMV（2048→248320、M3 Max、`abyss-metal-test --bench`、50 回の中央値）

ggml と同じ形（1 スレッドが 16 値ずつ、4 本の SWAR で 6 ビットを組み立て、−32 は x の和でまとめて引く）に書き直した。行の数（NR）と simdgroup の数（NSG）を振った結果。

| カーネル | GB/s |
|---|---|
| v0 | 318（1.31 ms） |
| r1s2 / r1s4 / r1s8 | 355 / 336 / 390 |
| **r2s4（採用）** | **402〜403（1.036 ms）** |
| r2s2 / r2s8 | 399 / 402 |
| r4s2 / r4s4 | 397 / 394 |

- 採用した r2s4 は v0 と同じ投入の形（NR=2、NSG=4）なので、`forward.mm` は変えていない。24 層の ffn_down_exps（Q6_K、K=512、ids 付き）も同じカーネルを通る。
- どの形も単体テストに合格。

正しさ（`metal_score.sh`、1 位の一致率 / KL の平均）は v0 と同じで、7 本すべて合格。

| | 手順 2 | v0 |
|---|---|---|
| kl_code | 91.98% / 0.0310 | 91.98% / 0.0310 |
| kl_en | 95.89% / 0.0167 | 95.89% / 0.0167 |
| kl_ja | 88.06% / 0.0539 | 88.06% / 0.0539 |
| kl_md | 91.98% / 0.0183 | 91.98% / 0.0183 |
| gen_ja | 94.34% / 0.0399 | 94.34% / 0.0399 |
| gen_code | 94.73% / 0.0143 | 94.73% / 0.0143 |
| gen_p4k | 96.09% / 0.0146 | 96.09% / 0.0146 |

決定論：md5 は ja・code・p4k とも v0 と同じ値で、3 回とも同じ。ja は `ABYSS_BARRIER=1` でも同じ。

速さ（tok/s、生成 512 トークン、3 回の中央値）：

| | ja | code | p4k |
|---|---|---|---|
| 手順 2 の生成 | 57.1 | 57.0 | 50.3 |
| v0 の生成（手順 1 の表） | 57.9 | 58.2 | 46.2 |
| 手順 2 のプロンプト | 65 | 66 | 62 |

- この日は WindowServer が CPU 44% で画面の描画に GPU を使っていて、絶対値は揺れる。そこで ja で v0 と交互に走らせた（2 回ずつ 3 巡）：v0 48.5 / 50.8 / 48.4、手順 2 51.9 / 52.9 / 53.3。手順 2 がどの巡でも 4〜10% 速い。
- argmax と output をまとめるのは、縮むのが数 µs（1 MB の読み出しと 1 ディスパッチ）なので手順 3 へ回した。

### 2c：`serve/server.py` から 1 往復

GGUF からトークナイザを書き出し（`tools/strata_tokenizer.py --gguf ... --out ...`。`regex` が要る）、設定に `exe`＝`build-metal/abyss-metal`、`args`＝`--model ... --ple ...`、`tokenizer` を書いて `python -m serve.server --engine strata --config ...` で起動した。

| 要求 | 結果 |
|---|---|
| /health | `status: ok`、max_context 32768 |
| /v1/chat/completions「日本の首都はどこですか？一文で答えてください。」 | 「日本の首都は東京です。」、思考 30 トークン（モデルが閉じた）、finish stop、1.7 s |
| 同じ API で stream=true（英語のコード質問） | 182 個の data 行 |
| max_tokens 200 | finish length、200 トークン |

- サーバーは `jinja2` も要る（この Mac の python3 には入っていなかったので、作業用の venv に入れた）。

## 手順 2.5 の結果（2026-12-10）

### 2.5a：attention にかかる時間（`abyss-metal-test --bench-attn n`、1 層あたり GPU ms、50 回の中央値）

| n（文脈の長さ） | attn_prep | qsa_score | qsa_rank | attn_decode | 合計 | full attention 10 層分 |
|---|---|---|---|---|---|---|
| 4100（p4k の位置） | 0.007 | 0.005 | 0.061 | 0.168 | 0.24 | 2.4 ms |
| 16400 | – | – | 0.239 | 0.414 | 0.68 | 6.8 ms |

- p4k と短い文脈の差（1 トークンあたり約 2.4 ms）は、ほぼ attention で説明できる。
- attn_decode は全セルをなめて、選ばれていないブロックを飛ばしている。並ぶのは 1 ヘッド 1 スレッドグループの 16 個だけ。
- qsa_rank は 1 ブロック 1 スレッドで O(n²)。

### 2.5b：split-K

| カーネル | 中身 |
|---|---|
| qsa_rank_sg | 1 ブロックを 1 simdgroup で数える（qsa_rank と完全に同じ順位） |
| qsa_list | 残すブロックの番号を位置の順に詰める（1024 スレッド、prefix sum） |
| attn_split | (区間, ヘッド) ごとに online softmax。論理セル＝残したブロックのセル＋末尾の埋まっていないブロック。区間の数は `ATTN_NSEG`＝8 で固定 |
| attn_merge | 区間 0→7 の固定順で合わせ、出力ゲートを掛ける |

`ABYSS_ATTN_V0=1` で v0（qsa_rank＋attn_decode）に戻せる。

区間の数を振った結果（n=4100、1 層あたり GPU ms）：

| | rank | list | split（区間 4 / 8 / 16 / 32） | merge | 合計 |
|---|---|---|---|---|---|
| v0 | 0.061 | – | 0.168（attn_decode） | – | 0.24 |
| split-K | 0.0074 | 0.0049 | 約 0.038（4〜16 は横ばい） | 0.005〜0.010 | 0.07〜0.076 |

n=16400 では split-K が 0.137 ms、v0 は 0.70 ms。

単体テストは 113 件すべて合格。

| テスト | 結果 |
|---|---|
| qsa_rank_sg・qsa_list（37 ブロック、1025、8192、3000、同点あり） | v0 と完全一致 |
| attn_split＋merge（n1、5、1003、1003 選択あり、4099 H16 選択あり、区間 1・8・7） | CPU 参照との差 2e-7、v0 との差 4.4e-7 以下 |

正しさ（`metal_score.sh`）は 7 本すべて合格。

| | split-K | llama.cpp Metal（1 トークンずつ） | 1 位の差 |
|---|---|---|---|
| kl_code | 92.17% / 0.0309 | 92.37% / 0.0310 | −0.20 |
| kl_en | 95.69% / 0.0169 | 96.48% / 0.0173 | −0.79 |
| kl_ja | 88.06% / 0.0539 | 88.06% / 0.0540 | 0 |
| kl_md | 91.98% / 0.0188 | 91.59% / 0.0180 | +0.39 |
| gen_ja | 94.34% / 0.0399 | 94.14% / 0.0413 | +0.20 |
| gen_code | 94.73% / 0.0143 | 94.73% / 0.0157 | 0 |
| gen_p4k | 96.09% / 0.0145 | 96.48% / 0.0146 | −0.39 |

決定論（greedy 512 トークン）：

| | md5 | v0 との比較 |
|---|---|---|
| ja | 2b14983cf95b3bc4e2002b47569634b6 | 同じ（2048 以下は選択なし） |
| code | 80243386bc7257a5af2ef2ff0add4a6a | 同じ |
| p4k | 5c93f1d2baafb7c3979c94a092b472a6 | 変わった（v0 は ac9e0f2f…。足す順が変わったため） |

p4k は 3 回とも同じで、`ABYSS_BARRIER=1` でも同じ。

速さ：p4k を v0 と交互に走らせた（生成 512 トークン）。GPU 時間は、command buffer の `GPUEndTime − GPUStartTime` を 2 トークン目以降で平均したもの（GEN 行の `gpu ... ms/tok`）。

| 巡 | v0 の生成 | v0 の GPU | split-K の生成 | split-K の GPU | split-K のプロンプト | v0 のプロンプト |
|---|---|---|---|---|---|---|
| 1 | 52.5 tok/s | 18.73 ms | 58.8 tok/s | 16.68 ms | 65.7 tok/s | 61.4 tok/s |
| 2 | 52.4 | 18.76 | 55.0 | 16.71 | 65.8 | 61.5 |
| 3 | 51.5 | 19.09 | 45.8 | 21.52 | 60.0 | 61.5 |

- 巡 1・2 では、1 トークンあたりの GPU 時間が 2.05 ms 縮んだ（−11%）。bench の見込み（10 層で約 1.7 ms）と合う。
- 巡 3 と、続けて走らせた ja・code（48.6・47.4 tok/s、GPU 20.3〜20.8 ms）は、そろって遅かった。
  - 同時に動いていた Teams・WindowServer が GPU を取り合ったためとみる。
  - この負荷は、GPU 時間にも出る。
- 静かな巡では、p4k の split-K（16.7 ms）と短い文脈（手順 2 の ja、16.5 ms ≈ 60.6 tok/s）がほぼ同じ。p4k の遅れはほぼ消えた。

## 手順 3 の結果（2026-12-10）

### 3a〜3e：正しさと本数

| # | 中身 | `ABYSS_UNFUSE` | 単体テスト | md5（ja / code / p4k、各 3 回） | commit |
|---|---|---|---|---|---|
| 3a | concurrent encoder。各ディスパッチが読む／書く範囲を記録し、同じ区切りの中で書かれた範囲に触るときだけ `memoryBarrier`（`metal/src/hazard.h`、Strata の barrier group を参考） | `conc` | 8 件（RAW・WAR・WAW・読み同士・別範囲、serial との GPU 比較） | `1b5fed7` と一致 | 8653049 |
| 3b | `hc_pre`（保留中の残差の書き込み＋流れごとの RMSnorm）と `hc_up`（lo＋up の GEMV＋σ(u)·xn の平均＋inj）。resid_add と moe_combine は engram の層の直前を除いて無くなる | `hc` | 4 件（保留 0/1/2、inject 0/1） | 一致 | 95c83e4 |
| 3c | `gemv_gu`：gate と up の行を同じ simdgroup で計算し、SwiGLU まで書く（Q4_K・Q5_K・Q8_0。専門家と共有専門家） | `gu` | 4 件（M が半端、行の間に隙間） | 一致 | 66dc228 |
| 3d | `gdn_conv_step`：値ヘッドの threadgroup が自分の q・k・v の conv を計算。q・k の conv の状態は j < HK の threadgroup だけが書く | `conv` | 4 件（HK 2/16/3、HV 4/32/3、first） | 一致 | d8374e5 |
| 3e | `gemv_rg`：ルーター（2048→256）と共有専門家のゲート（2048→1）を 1 本に | `router` | 5 件（f32・f16・q8_0、ゲートの行が同じ simdgroup） | 一致 | e90cad6 |

- 新しいカーネルは、まとめる前のカーネルを順に走らせた結果とすべてビット単位で一致した。単体テストは計 138 件。
- 3b でも足す順番は変わらなかった（1 要素ずつの式と GEMV のレーン・行の割り当てをそのまま使った）ので、md5 は 5 つとも手順 2.5 と同じ。

ディスパッチの本数（p4k、`ABYSS_COUNT=1`）：

| 外したもの（`ABYSS_UNFUSE`） | 入っている手順 | ディスパッチ | バリアの区切り |
|---|---|---|---|
| conc,hc,gu,conv,router | 手順 2.5 と同じ | 1163 | 1163 |
| hc,gu,conv,router | 3a | 1163 | 891 |
| gu,conv,router | 3a〜3b | 922 | 650 |
| conv,router | 3a〜3c | 802 | 610 |
| router | 3a〜3d | 772 | 580 |
| なし | 3a〜3e | 732 | 580 |

3e は本数が 40 減ったが、区切りは減らない。ルーターとゲートは、もともと同じ区切りの中で走っていたため。

### 3f：速さ（GEN 行の GPU ms/tok）

流し方（`~/abyss-bench/stage1/bench3.sh`、結果は同じ場所の `bench3.tsv`・`pmset.log`）：

- 6 つの構成を 1 巡の中で交互に流した。プロンプトごとに 6 構成を続けて流し、偶数巡は構成の順を逆にした。
- 1 回 1 プロセス、生成 512 トークン、全 54 回。電源につなぎ、`caffeinate -dims`。
- Chrome・Teams は全回とも動いていない（pgrep で確認）。
- 各回の前に `pmset -g therm` を記録した。警告は全回なし。
- 熱の状態（thermalState）は、巡 1 の p4k から 1（fair）になり、最後まで 1 のままだった。
- md5 は 54 回とも、構成によらず `1b5fed7` と一致した。

熱の状態 0 の回（巡 1 の ja・code）：

| 外したもの | 入っている手順 | ja | code |
|---|---|---|---|
| conc,hc,gu,conv,router | 手順 2.5 と同じ | 16.86 | 17.83 |
| hc,gu,conv,router | 3a | **16.21** | **15.72** |
| gu,conv,router | 3a〜3b | 16.46 | 15.78 |
| conv,router | 3a〜3c | 16.70 | 15.88 |
| router | 3a〜3d | 16.75 | 15.78 |
| なし | 3a〜3e | 17.37 | 15.81 |

熱の状態 1 の回（中央値。ja・code は巡 2・3 の 2 回、p4k は 3 回）。長く使い続けたときの実際の速さとして残す：

| 外したもの | 入っている手順 | ja | code | p4k |
|---|---|---|---|---|
| conc,hc,gu,conv,router | 手順 2.5 と同じ | 17.30 | 17.18 | 17.68 |
| hc,gu,conv,router | 3a | 16.53 | 16.54 | 17.51 |
| gu,conv,router | 3a〜3b | 16.84 | 16.77 | 17.81 |
| conv,router | 3a〜3c | 16.79 | 16.77 | 17.74 |
| router | 3a〜3d | 16.76 | 16.73 | 17.40 |
| なし | 3a〜3e | 16.86 | 16.79 | 17.20 |

生成の速さに直すと、熱の状態 1 の 3a〜3e で ja 57〜58 tok/s、p4k 53〜57 tok/s。

結論（熱の状態 0 と 1 で同じ）：

- **3a（concurrent encoder）は効く**：熱の状態 1 で −0.5〜0.8 ms、熱の状態 0 で ja −0.7 ms、code −2.1 ms。
- **3b〜3e は差がない**：ディスパッチを 1163 → 732（−37%）、区切りを 891 → 580 に減らしたが、GPU 時間の差は ±0.3 ms の揺れの中。
- 段階 0 の見積もり（依存つきディスパッチ 1 回 1.27 µs × 減らした回数、13〜14 ms）は外れた。concurrent encoder の後は、ディスパッチの数や区切りの数は GPU 時間を決めていない。
- 合格ライン 12.8 ms まで、まだ約 3.4 ms（ja、熱の状態 0 で 16.2 ms）。
- 次は、1 トークンの GPU 時間が何に使われているかを abyss-metal 自身で測る（`ABYSS_PROFILE=1`）。その内訳を見て、GEMV を詰めるか、MTP を先にするかを決める。

## 1 トークンの GPU 時間の内訳（ABYSS_PROFILE と ABYSS_SKIP、2026-12-10）

### 測り方

- `ABYSS_PROFILE=1`：生成中のコマンドバッファだけ、ディスパッチ 1 つごとに serial のコンピュートエンコーダを作る。順番はフェンスで守る（バッファは untracked のため）。各エンコーダの始めと終わりの時刻を `MTLCounterSampleBuffer` に取る（M3 Max は stage boundary でしか取れない）。デコードの 2〜17 トークン目を平均し、カーネル名＋GEMV の形ごとに、回数・ms／トークン・µs／回・MB／トークン・実効帯域を出す。時刻の単位は ns で、区間の長さはコマンドバッファの GPU 時間と一致した。md5 は普段と同じ。
- `ABYSS_SKIP=<種類>`：普段どおり concurrent encoder で流しながら、指定した種類のディスパッチを、何も読み書きしないカーネル `nop`（1 スレッドグループ）に差し替える。バリアの位置は変えない。出力は壊れるので md5 は見ない。「普段 − SKIP」が、その種類を限りなく速くしたときに縮む上限になる。種類：`@gemv`（GEMV 全部と hc_up）、`@hcgemv`（hc_up_q8_0 と gemv_q8_0 8192×*）、`@down5`（専門家の down の Q5_K）、`@attn`（attn_*・qsa_*）、`@gdn`（gdn_*）。前方一致でカーネル名も指定できる（`hc_pre`、`moe_topk`）。
- ベンチ：普段・PROFILE・SKIP 5 種の 7 構成を同じ巡の中で交互に流した。ja / code / p4k を 256 トークン × 3 巡（`~/abyss-bench/stage1/bench4.sh`）。熱の状態は 0 と 1 が混じる。Chrome は起動したまま（7 構成で条件は同じ）。表は中央値。

### 順に流した時間と、並べて流したときに効いている時間

GPU ms／トークン。「普段 − SKIP」は、普段の流し方でその種類が実際に効いている時間。

| 構成 | ja | code | p4k |
|---|---|---|---|
| 普段 | 15.89 | 15.94 | 16.34 |
| PROFILE（1 本ずつ順に流した場合） | 25.69 | 24.96 | 26.43 |
| 　うちカーネルの合計 | 21.56 | 19.51 | 20.71 |
| 　うちエンコーダ間の隙間（732 回） | 3.86 | 3.88 | 4.17 |
| SKIP @gemv | 4.50（−11.40） | 4.37（−11.57） | 4.78（−11.56） |
| SKIP @hcgemv | 13.65（−2.25） | 13.72（−2.22） | 14.14（−2.20） |
| SKIP @down5 | 15.39（−0.51） | 15.32（−0.62） | 15.79（−0.55） |
| SKIP @attn | 15.72（−0.18） | 15.64（−0.31） | 15.62（−0.72） |
| SKIP @gdn | 13.81（−2.08） | 13.73（−2.21） | 14.19（−2.15） |

追加で測った 2 つ（`ABYSS_SKIP=hc_pre`・`moe_topk`。ja / code × 3 巡、熱の状態 1）：

| 構成 | ja | code |
|---|---|---|
| 普段 | 15.72 | 15.63 |
| SKIP hc_pre | 14.38（−1.34） | 14.39（−1.24） |
| SKIP moe_topk | 14.52（−1.20） | 14.45（−1.17） |
| SKIP hc_pre,moe_topk | 13.25（−2.47） | 13.26（−2.36） |

- PROFILE の合計は普段より 9〜10 ms 長い。エンコーダの切り替えとフェンスの待ちが約 4 ms（1 回約 5.3 µs）、残りは並べて流せば重なっていた分（GEMV で約 3 ms）。
- 「普段 − SKIP」はたし算にならない（1 つを空にすると、ほかが重なり方を変える）。

### 種類ごとの下限と超過（p4k、超過の大きい順）

下限は、読み書きするバイト数を 395 GB/s で割った時間。

| 種類 | MB／トークン | 下限 ms | PROFILE（順） ms | 普段 − SKIP ms | 超過 ms | 1 回の時間 |
|---|---|---|---|---|---|---|
| GEMV 全部 | 3115 | 7.89 | 14.68 | 11.56 | **3.67** | — |
| GDN（gdn_conv_step） | 約 126（状態 2 MB の読み書き × 30） | 0.32 | 2.34 | 2.15 | **1.83** | 78 µs |
| hc の GEMV（hc_up＋8192→260/256） | 370 | 0.94 | 2.96 | 2.20 | **1.26** | 17〜19 µs |
| hc_pre | 約 8（推定） | 0.02 | 1.69 | 約 1.3（ja/code） | **約 1.3** | 21 µs |
| moe_topk | ほぼ 0 | 0 | 1.04 | 約 1.2（ja/code） | **約 1.2** | 26 µs |
| attention（p4k、4k 文脈） | 数えていない | — | 0.88 | 0.72 | — | — |
| 専門家の down Q5_K | 94 | 0.24 | 0.94 | 0.55 | **0.31** | 59 µs |
| GEMV 全部 − hc − down Q5_K（差し引き） | 2652 | 6.71 | 10.78 | 約 8.8 | 約 2.1 | — |

### 説明できていなかった約 5 ms

段階 0 の見積もりは、帯域の下限 8.2 ms と GEMV の超過 2.6 ms を引いて、約 5 ms が残っていた。普段の流し方で測ると次のとおり。

- GEMV の超過は 2.6 ms ではなく **3.7 ms**。そのうち hc の GEMV が 1.3 ms、down Q5_K が 0.3 ms。
- GEMV を全部空にしても **4.5〜4.8 ms** 残る。これが「小さい演算」の時間で、中身は GDN 2.1 ms、hc_pre 1.3 ms、moe_topk 1.2 ms、attention 0.2〜0.7 ms（重なりがあるので合計は 4.8 ms を少し超える）。
- 4 つとも、読むバイト数はほとんどない。時間を決めているのは、グリッドが小さいことと、依存でつながっていること。
  - GDN：32 スレッドグループ。
  - hc_pre：4 スレッドグループ。
  - moe_topk：1 スレッドグループ。
  - そのため GPU のコアが埋まらず、1 本の中でも順に回るループのレイテンシ待ちになる。

### GDN

- 形：HV = 32、HK = 16、S = 128。
- `gdn_conv_step` のグリッドは HV = **32 スレッドグループ × 128 スレッド**（全部で 4096 スレッド）。
- 1 スレッドが状態の 1 列（128 要素）を受け持つ。i = 0..127 を順に回るループが 2 本あり、kS と、状態の更新＋出力。
- 1 スレッドグループの仕事量：状態を 64 KB 読み、64 KB 書く。q・k・v の conv（3 チャネル × 窓 4）、q・k の L2 ノルム、出力の RMS ノルムとゲート。
- 3d を外して比べた（`ABYSS_UNFUSE=conv`、3 巡交互、`bench5.sh`）：

| 構成 | ja | code | p4k | gdn の 1 回 |
|---|---|---|---|---|
| 普段（3d あり、gdn_conv_step） | 15.71 | 15.71 | 16.24 | 75〜85 µs |
| UNFUSE=conv（gdn_conv＋gdn_step） | 15.78 | 15.79 | 16.24 | gdn_step 70〜89 µs ＋ gdn_conv 5 µs |

- **原因は 3d ではない**。gdn_step だけで 1 回約 80 µs かかる。段階 0 の ggml の GATED_DELTA_NET は 1 回 14 µs（30 回で 0.42 ms）。
- 違いは並べ方。ggml の `kernel_gated_delta_net` は、グリッドが (S/4) × H = 1024 スレッドグループ（各 32 × 4 スレッド）。
  - 1 simdgroup が状態の 1 行を受け持つ（状態は転置して、行が連続になるように置く）。
  - 32 レーンが 4 要素ずつレジスタに持ち、内積は simd_sum で足す。
- 直す方針：この並べ方を参考に gdn を作り直す。見込みは 2.1 → 約 0.4 ms、**約 1.7 ms 縮む**。
  - ただし、列ごとの和（kS と出力 o）を 32 レーンに分けて足すので、足し算の順番が変わる。**md5 は 1b5fed7 と一致しなくなる**。
  - 代わりに `--score`（参照の top-20・KL）で品質を確かめる必要がある。

### 次の手順と見込み

GEMV を限りなく速くすると 11.5 ms 縮む（1 ms 以上）ので、「MTP を先にする」条件には当たらない。縮む見込みの大きい順に進める：

| 順 | 何を | 縮む上限（普段 − SKIP） | 見込み | md5 |
|---|---|---|---|---|
| 1 | GDN を ggml の並べ方を参考に作り直す | 2.15 | 約 1.7 | 変わる（品質確認が要る） |
| 2 | moe_topk・hc_pre のグリッドを広げる | 2.4 | 約 1.5 | topk は同じにできる。hc_pre はノルムの和の順を保てば同じ |
| 3 | hc の GEMV（256→8192、8192→260） | 2.2 | 約 0.8〜1.0 | 同じにできる |
| 4 | 専門家の down Q5_K | 0.55 | 約 0.3 | 同じにできる |

1〜4 が見込みどおりなら 16.3 → 約 12 ms で、合格ライン 12.8 ms に MTP なしで届く。MTP はその後。

### 後で調べる課題

- `ABYSS_SKIP=@gemv` では、GPU 時間 4.5 ms に対して生成は 32 tok/s しか出ない（CPU 側の 1 トークンが約 31 ms）。
- 仮説：出力が壊れて普段出ないトークンが続き、engram の行を SSD から読んでいる（ページフォールト）。
- 16 GB の Mac の速さに関わるので、MTP の後に確かめる。
