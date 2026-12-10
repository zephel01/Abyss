# Abyss Metal（Apple Silicon）エンジン 計画書

作成 2026-12-10。Mac 側の Claude Code セッションへの引き継ぎ用。

## 目的

Apple Silicon の Mac で、**同じ GGUF を llama.cpp（Metal）より速く**動かすエンジンを作る。速くならないなら作らない（ユーザーの方針：「高速化できないなら意味がない」）。

- 最初の対象：**Qwen4-35B-A3B**（qwen4exp、40 層・専門家 256・活性 3B、engram 20.5B、MTP あり）。ja-clean の GGUF も同じ構造。
- 開発機：M3 / M4 Pro・Max、32 GB 以上。
- 目標：生成（decode）で llama.cpp の **1.3 倍以上**、正しさは 同じトークン列を与えて `~/abyss-bench/ref/*.top20`（CUDA 版 Abyss）と比べ、1 位の一致率が llama.cpp（Metal、1 トークンずつ流す経路）との差 −1.0 ポイント以内、上位 20 個の外を 1 つにまとめた KL が llama.cpp との差 ±0.003 以内または ±10% 以内。決定論モードの md5 は Metal 版どうしで一致（CUDA 版との一致は求めない）。

## 方針：エンジンだけ別バイナリ、サーバーは共用

- `serve/server.py` とエンジンの境界は標準入出力。エンジンは `GEN <max_new> <ids>` の行を読み、`T <id>` の行を返す（`serve/server.py` の `StrataEngine`、682 行目あたり）。
- Metal 版は **新しいバイナリ `abyss-metal`** として作り、この約束事だけ守る。サーバー側（OpenAI / Anthropic API、ja-auto の禁止トークン、PDF 部首の正規化、思考の扱い）はそのまま使える。
- 既存の CUDA コード（`src/` の .cu 113 ファイル、約 9.8 万行）は移植しない。HIP のような名前の置き換え（`hip_compat`）は Metal では使えない。Qwen4 の経路だけを Metal（MSL）で書き直す。
- 参考にする CUDA 側：`src/core/qwen35_fast_path.cu`（トークン経路）、`src/kernels/cuda/qwen35_fast.cu`（GDN・attention のカーネル）、`src/core/glm_prefill.cu`（プロンプト）、`src/core/q4x_drafter.cu` と `src/core/mtp.cpp`（MTP）。

## Mac で効きそうな高速化（CUDA 版の実績から）

| 項目 | CUDA 版での効果 | Mac での見込み |
|---|---|---|
| MTP の投機（K=4、確認窓をまとめて計算） | 生成 ×1.2 前後（5090、UD-Q4_K_XL） | そのまま効くはず。llama.cpp が Qwen4 の MTP を使えるか要確認 |
| 1 トークンの計算を少ない起動にまとめる（融合カーネル、CUDA Graph 相当） | llama.cpp 比 約 3 倍の一因 | Metal はコマンドの組み立てが重いので、効果は大きい可能性。Indirect Command Buffer か、層ごとに 1 エンコーダにまとめる |
| 専門家の量子化形式ごとの専用 GEMV（IQ2_XXS / Q4_K / Q6_K / Q8_0） | 主要な時間 | simdgroup で書く。帯域の上限にどこまで近づけるかが勝負 |
| GDN（delta-net）の漸化式の専用カーネル | 30 層ぶん | 状態を threadgroup メモリに置く形に書き直す |
| engram（n-gram 表、11.5 GB） | VRAM の外に置く | **ユニファイドメモリなので mmap をそのまま GPU バッファにできる**（`newBufferWithBytesNoCopy`）。コピー不要 |
| 専門家を VRAM / RAM / SSD に分ける仕組み | 16 GB の GPU で大きく効く | Mac ではメモリが 1 つなので、ほぼ不要。16 GB の Mac で engram を SSD から読む場合だけ考える |

## 段階

### 段階 0：基準を測る（ここで続けるか決める）

1. llama.cpp（最新、Metal）で Qwen4-35B-A3B UD-Q4_K_XL / UD-IQ2_XXS の生成とプロンプトの速さを測る。
   - 条件は CUDA 版の計測と揃える：greedy 512 トークン、短い日本語、コード、4K プロンプト（Abyss-tools の `bench/q4r97/ids/` と同じプロンプト。Mac 側にはファイルを渡す）。
   - `--ple` で engram を別ファイル、`-ot per_layer_token_embd=CPU` あり / なし。
2. MLX（mlx-lm）が Qwen4 を読めるなら、それも測る。Mac で一番速い既存の実装が基準になる。
3. 理論値を出す：1 トークンあたりに読むバイト数（活性の専門家＋密な部分＋engram の行）÷ メモリ帯域（M4 Max 546 GB/s、M4 Pro 273 GB/s など）。
4. Xcode の Instruments（Metal System Trace）で llama.cpp の 1 トークンを見て、帯域を使い切れていない時間（起動の隙間、小さいカーネル）がどれだけあるかを数える。

**判断の基準**：llama.cpp が理論値の 60% 未満なら、作る価値が大きい。80% 以上なら、MTP 以外での上積みは小さいので、規模を絞る。

### 段階 1：骨組みと正しさ

- `abyss-metal`：C++ と Objective-C++（metal-cpp は使わない）。GGUF（または Abyss の pack）を mmap して、コピーせずに MTLBuffer にする。設計は [STAGE1.ja.md](STAGE1.ja.md)。
- 1 トークン＝コマンドバッファ 1 本、先行投入。間接コマンドバッファは使わない（encode が GPU より遅いと分かってから考える）。
- 正しさの基準は `~/abyss-bench/ref/`（CUDA 版 Abyss の各位置の上位 20 個の log 確率、README.ja.md）。同じトークン列を与えて `~/abyss-bench/ref/*.top20`（CUDA 版 Abyss）と比べ、1 位の一致率が llama.cpp（Metal、1 トークンずつ流す経路）との差 −1.0 ポイント以内、上位 20 個の外を 1 つにまとめた KL が llama.cpp との差 ±0.003 以内または ±10% 以内。決定論モードの md5 は Metal 版どうしで一致（CUDA 版との一致は求めない）。greedy の出力が CUDA 版・llama.cpp と一致することは求めない（エンジンが違うと 1 位と 2 位が近い位置で入れ替わり、そこから先は別の文章になる。llama.cpp と CUDA 版でも 12〜85 トークン目で分かれる）。
- 標準入出力の約束事、トークナイザーはサーバー側にあるので不要。
- まず遅くてよいので全層を通し、スコアのモード（正解のトークンを与えて 1 トークンずつ）で ref と比べる。kl の 4 文書 × 511 行と、生成 3 本（ja／code／p4k）の 512 行。

### 段階 2：生成の速さ

- 専門家 GEMV（形式ごと）、ルーター・top-k、GDN、full attention（10 層）、hyper-connection、engram の参照を、層ごとにまとめる。
- 1 トークン＝コマンドバッファ 1 本、起動回数を数えて減らす。

- 手順 3（小さい演算をまとめる）の設計は [STAGE1.ja.md](STAGE1.ja.md)。比べる相手として測った Strata の数字と、参考にする考え方は [STRATA_SURVEY.ja.md](STRATA_SURVEY.ja.md)（Strata には依存しない。コードは写さない）。

### 段階 3：MTP の投機

- CUDA 版 Abyss の MTP（`src/core/q4x_drafter.cu`、ja の採択率 57%）を移す。MTP の層は GGUF の blk.40。確認窓（最大 K+1 行）をまとめて計算するカーネル。各行は 1 行の窓とビット単位で同じ順番で足す（Strata では p4k で一致しなかった、STRATA_SURVEY.ja.md 1d）。決定論モードで、投機あり / なしの md5 一致を確かめる（CUDA 版の約束と同じ）。

### 段階 4：プロンプトをまとめて処理する経路（段階 1・2 では作らない）

- いまのプロンプトは生成と同じ 1 トークンずつの経路で、約 60 tok/s（llama.cpp は 481〜854 tok/s、STAGE0）。
- 複数のトークンを 1 度に流す経路を足す：GEMV を simdgroup_matrix の GEMM にし、専門家はトークンを専門家ごとに並べ替えてまとめる。GDN は区間ごとの並列（chunked）形、attention はプロンプト内の因果マスク付き。
- 正しさは段階 1 と同じ比べ方（スコアのモードもこの経路で流せるようにする）。生成の 1 トークンずつの経路と md5 が一致することは求めない（足し順が変わる）。
- 長い文脈（32K 以上）は後回し。

### 段階 5：setup とサーバー

- `setup.py` に macOS の経路（ビルド、モデルのダウンロード、engram のリンク）。サーバーに `--engine metal` を足す。

### 段階 6：16 GB の Mac（UD-IQ2_XXS）

- 専門家の **IQ2_XXS の GEMV**（格子のコードブックを threadgroup メモリか定数に置く形）。今は作らない。段階 2 の Q4_K／Q5_K／Q6_K の専門家 GEMV と同じ作りで足す。
- engram（11.5 GB）は 16 GB の Mac では常駐できない。行を CPU で引いて小さいバッファに渡すか、SSD から読む形を、そのとき決める。
- 計測は段階 0 と同じ条件（UD-IQ2_XXS は段階 0 で未計測）。

## 計測と確認の約束（CUDA 版と同じ）

- 速度は 3 周を交互に回した中央値。条件（量子化、文脈、プロンプト、ドラフター）を必ず書く。
- 速くなった主張には、同じ Mac・同じ GGUF での llama.cpp の値を並べる。
- 出力の正しさは ref に対する 1 位の一致率と KL（llama.cpp Metal の 1 トークンずつの値との差で見る。基準値は `~/abyss-bench/stage1/llama_metal_one/`）、Metal 版どうしの md5。速さのために KL が悪くなる変更は、既定にしない。

## 関連

- ja-clean の Q1〜Q4 GGUF（Mac 16 / 24 / 32 GB 向け）：`zephel01/Qwen4-35B-A3B-ja-clean-GGUF`（準備中）。段階 0 の測定にも使える。
- CUDA 版の Qwen4 の計測：`bench/q4all/out/qwen4-measure-2026-12-09.md`（Abyss-tools）。
