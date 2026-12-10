# Strata の Metal エンジン：比べる相手としての数字と、参考にする考え方

作成 2026-12-10。M3 Max（40 コア GPU、128 GB）、macOS 27、モデルは Qwen4-35B-A3B UD-Q4_K_XL と engram IQ4_NL。

**方針（2026-12-10 決定）**：Strata（https://github.com/Niko1221/Strata 、MIT）には依存しない。abyss-metal は自分たちで書く。Strata は比べる相手と、考え方の参考にだけ使う。コードは写さない。考え方を参考にした箇所には、コメントに「Strata の〇〇を参考」と書く。

調べた版：Strata `7db50583b`（2026-12-09）。abyss-metal は `1b5fed7`（手順 2.5）。

## 1. Strata の数字

### 1a. 生成とプロンプト（tok/s、3 巡の中央値、生成 256 トークン）

| | ja | code | p4k |
|---|---|---|---|
| Strata 生成（MTP なし、先読みなし `--spec 2 --suffix-draft 0`） | 53.8 | 54.8 | 54.6 |
| Strata 生成（MTP なし、既定の先読み（prompt lookup）あり） | 55.4 | 60.8 | 58.1 |
| Strata 生成（MTP あり `--spec 3 --spec-min-p 0.5 --suffix-draft 0`） | **71.4** | **82.0** | **77.7** |
| 　MTP の採択率 / 1 巡あたりのトークン | 0.557 / 1.71 | 0.698 / 2.10 | 0.686 / 2.05 |
| Strata 生成（`STRATA_METAL_F16=1`、半精度 GEMV、先読みあり） | 55.8 | 65.9 | 62.2 |
| Strata プロンプト | 54〜260 | 40〜295 | **715〜900** |
| abyss-metal 生成（手順 2.5、いちばん静かな回） | 59.9 | 60.3 | 58.4 |
| abyss-metal プロンプト（1 トークンずつ） | 63.6 | 63.6 | 65.0 |
| llama.cpp Metal（段階 0） | 58〜60 | 58〜60 | 58〜60 |

- 熱：3 巡目の途中で `thermalState` が 1 になった（記録は計測用スクラッチの `runs*/therm.txt`）。この機械では Chrome などが同時に動いていて、回ごとのばらつきが大きい（abyss p4k は 38.5〜58.4）。中央値は静かな 2 回のうち低い方に近い。
- Strata は `--spec 2` 未満では動かない（IQ パックは `--spec T (T >= 2)` が必須）。「MTP なし」も 2 行の窓（下書き枠つき）で回っている。
- 短いプロンプトの Strata の値は、初回のパイプライン作成が支配していて、プロンプト処理の速さを表していない。
- p4k のプロンプトは、M3 では「64 行ずつの区切り、古い専門家・attention カーネル（M5 向けの並べ方なし）」の経路。それでも llama.cpp（481〜854）並みかそれ以上。

### 1b. 1 トークンの実時間と GPU 時間（ms、窓ごと、最初の 3 窓を除いた中央値）

| | 実時間 | GPU 時間 | 差（トークンの境目） |
|---|---|---|---|
| Strata（2 巡目・3 巡目、ja / code / p4k） | 17.7〜18.5 | 16.5〜17.4 | **1.02〜1.17**（10 パーセンタイル 0.87〜1.06） |
| abyss-metal（静かな回、ja / code / p4k） | 16.4〜17.1 | 16.1〜16.8 | **0.29〜0.31** |
| llama.cpp Metal（段階 0） | 16.4 | — | 1.19 |

- Strata は窓ごとに CPU が `cb.status` を回し待ちし、次の窓の積み込みを前もってしない。abyss-metal は次のトークンの command buffer を先に積んでおく（段階 1 の「先行投入」）ので、境目が 0.8 ms 短い。
- GPU 時間はほぼ同じ（Strata 2 行窓 16.5、abyss 1 行 16.2〜16.4）。合格ライン 12.8 ms までの 3.6 ms は、どちらの作り方でも自分たちで縮める必要がある。

### 1c. 正しさ（ref/*.top20 に対する 1 位の一致率 / 上位 20 外をまとめた KL の平均）

Strata は `q4_tf_probe`（teacher-forced：プロンプトはプロンプト経路、評価行は 8 行までの生成の窓）。abyss-metal と llama.cpp は STAGE1.ja.md の値。

| 組 | Strata | abyss-metal | llama.cpp Metal 1 トークンずつ |
|---|---|---|---|
| kl_code | 92.95% / 0.0313 | 91.98 / 0.0310 | 92.37 / 0.0310 |
| kl_en | 95.11 / 0.0210 | 95.89 / 0.0167 | 96.48 / 0.0173 |
| kl_ja | 87.67 / 0.0540 | 88.06 / 0.0539 | 88.06 / 0.0540 |
| kl_md | 93.15 / 0.0191 | 91.98 / 0.0183 | 91.59 / 0.0180 |
| gen_ja | 93.55 / 0.0407 | 94.34 / 0.0399 | 94.14 / 0.0413 |
| gen_code | 95.51 / 0.0131 | 94.73 / 0.0143 | 94.73 / 0.0157 |
| gen_p4k | 96.88 / 0.0131 | 96.09 / 0.0146 | 96.48 / 0.0146 |

- 3 者とも同じ水準。Strata は kl_en の KL がやや大きい（0.021 対 0.017）。
- 採点：`q4_tf_probe` の上位 256 と ref の上位 20 を、metal/tools/topk_score.h と同じ式で比べた。ref の id がエンジンの上位 256 に無いとき（kl_ja で 7 件）は、256 位の値を下限に使った。

### 1d. 決定論と、MTP の出力

| | 結果 |
|---|---|
| 同じ設定の 3 回 | すべて同じ md5（MTP なし・あり とも） |
| ja・code：MTP あり 対 なし | 同じ |
| p4k：MTP あり 対 なし | **135 トークン目（位置 4162）で分かれる**。そこは 1 位と 2 位の差が 0.046 |

Strata の文書（QWEN4_35B.md:392/402/420、MAC.md:195）は「MTP の出力は MTP なしとバイト単位で一致」とするが、M3 Max の p4k では一致しなかった。検証の窓（2〜4 行）と 1 行の窓とで、足し算の順番がわずかに違い、僅差のところで入れ替わる。abyss-metal では、検証の窓の各行が 1 行の窓と同じ順番で足すように作る（2 章）。

## 2. 考え方として参考にするもの（コードは移さない）

### 2a. 1 トークンの組み立て：954 ディスパッチの内訳と、abyss-metal の 1133 との差

Strata は `STRATA_METAL_KPROF=2` と `STRATA_METAL_STEPPROF=2`、abyss-metal は `ABYSS_COUNT=1` で数えた。

| 部分 | Strata（ディスパッチ） | abyss-metal | 差 | Strata のやり方 |
|---|---|---|---|---|
| hyper-connection（読み 81 回、出力層の前を含む） | 82 ＋ 81 ＋ 81 = 244 | 5 × 81 = 405 | **−161** | `gr_norm2` が前の書き込み（R' = R + y·2σ(inj/hc)）を遅らせて適用し、そのまま RMSnorm。`gr_down`、`gr_up` が silu と結合まで行い、次の GEMV が読む形で x を書く（window.cpp:1239-1288） |
| 残差の加算（attention の後） | 0 | 40（resid_add） | **−40** | 上の `gr_norm2` に入っている |
| GDN 層（30 層） | 7 × 30 = 210 | 5 × 30 = 150 | +60 | 入力の GEMV 4 本を並べて同時に走らせる。conv と gdn_step は 1 本（gdn.metal:1-13）。状態の畳み込みは次の窓へ遅らせる（LAZY_FOLD、+30） |
| QSA 層（10 層） | 9 × 10 = 90 | 9 × 10 = 90 | 0 | |
| ルーター・共有専門家の gate／up | 6 × 40 = 240 | 5 × 40 = 200 | +40 | ルーター 2 本と共有専門家 gate／up を同時に走らせる（共有専門家の SwiGLU は別の 1 本）。`moe_route` が top-k と専門家ごとの並べ方を 1 本で |
| 専門家 gate＋up＋SwiGLU | 1 × 40 | 3 × 40 = 120 | **−80** | `moe_gu`：同じ専門家の gate 行と up 行を同じ threadgroup で読み、SwiGLU まで済ませる（moe.metal） |
| 専門家 down・共有 down・結合 | 3 × 40 = 120 | 3 × 40 = 120 | 0 | `moe_combine_sh2`：k の順に足し、σ(sg)·shared を足す |
| engram・埋め込み・出力層・argmax | 10 | 8 | +2 | |
| 合計 | **954**（バリアの区切り 593） | **1133**（区切り 1133） | −179 | |

Strata の GPU 時間の内訳（T2 窓、STEPPROF、合計 16.7 ms）：

| 部分 | ms | 割合 | 読む重み | 速さ |
|---|---|---|---|---|
| GDN の密な GEMV | 3.91 | 23.5% | 1024 MiB | 275 GB/s |
| hyper-connection | 3.31 | 19.9% | 349 MiB | 111 GB/s |
| 専門家 gate＋up | 3.02 | 18.2% | 545 MiB | 189 GB/s |
| 専門家 down | 2.19 | 13.2% | 315 MiB | 151 GB/s |
| QSA の密な GEMV | 1.25 | 7.6% | 301 MiB | 252 GB/s |
| 出力層 | 1.10 | 6.6% | 398 MiB | 380 GB/s |
| ルーター | 0.79 | 4.8% | 165 MiB | 219 GB/s |
| GDN・QSA のその他、engram など | 1.1 | 6.6% | | |

abyss-metal の小さい演算にかかる時間（ja、生成 128、GPU ms/tok、2 回）：

| 変えたもの | GPU ms/tok | 基準との差 |
|---|---|---|
| 基準 | 16.17 / 16.30 | — |
| 小さい演算 8 種（rms_rows, hc_lo, hc_combine, resid_add, swiglu, moe_combine, moe_topk, gdn_conv；433 本）を 2 回ずつ | 17.91 / 18.13 | +1.8 |
| 同じ 8 種を抜く（出力は壊れる、時間の目安） | 13.59 / 13.67 | **−2.6** |
| hyper-connection の GEMV（161 本）を 2 回ずつ | 17.48 / 17.65 | +1.3 |
| ルーターの GEMV（80 本）を 2 回ずつ | 16.51 / 16.68 | +0.35 |

小さい演算 433 本で 1.8〜2.6 ms（1 本 4〜6 µs）。手順 3 で縮める 3.6 ms の大半はここにある。Strata の hyper-connection が 111 GB/s しか出ていないので、hyper-connection を Strata 並みにまとめるだけでは足りない。GEMV 自体も重ねて走らせる必要がある。

参考にする点（手順 3 の設計に取り込む）：

1. hyper-connection の読みを 3 本にする：前の書き込みの適用＋RMSnorm、down、up＋silu＋結合（Strata の gr_norm2 / gr_up を参考）。
2. 残差の加算と MoE の結合を、次の hyper-connection の読みに遅らせて入れる（Strata の gr_norm2 の遅延適用を参考）。
3. 専門家の gate＋up＋SwiGLU を 1 本に（Strata の moe_gu を参考）。共有専門家も gate＋up を 1 本に（Strata の gemv_pair を参考）。
4. conv を gdn_step に入れる（Strata の gdn_step を参考）。
5. 依存のない GEMV を同時に走らせる：concurrent encoder ＋ 必要なところだけバリア（Strata の nb_ とバリアの区切りを参考）。
6. 窓の組み立て（ディスパッチの並び）を形ごとに一度だけ作って使い回す（Strata の wcache_ を参考）。abyss-metal は今も毎トークン同じ並びを積むので、CPU 側の積み込み時間を測ってから決める。

取り込まないもの：LAZY_FOLD（GDN 状態の畳み込みを次の窓へ）は、MTP の検証で棄却したときに状態を戻さずに済ませる仕組みで、1 行の窓では本数が増える。MTP のときに改めて考える。

### 2b. MTP の出力を MTP なしと一致させる作り

Strata の作り（window.cpp:~2454、QWEN4_35B.md:392-420）：

- 下書きは別のキュー（MTP の層は 1 層）。検証は「今のトークン＋下書き k 個」の窓（T = 1+k）。
- 検証の窓では GDN を「状態を書かない」モード（mode 0）で走らせ、受け入れた数 j が分かってから、j 行目までの状態を確定する（commit-k fold）。棄却で状態を巻き戻す必要がない。
- 出力の各行は argmax（同点は小さい id）。

abyss-metal で同じにするための条件（p4k で一致しなかったことからの教訓）：

- 検証の窓の行 i の計算は、1 行の窓とビット単位で同じ足し算の順番にする。GEMV は行ごとに独立した内積（行をまたいで部分和を混ぜない）、split-K attention の分け方は文脈の長さだけで決める（窓の行数で変えない）、MoE の結合は k の順、RMSnorm の足し算の順番も同じ。
- 単体テストで「T 行の窓の各行 ＝ 1 行の窓」を完全一致で確かめる。そのうえで MTP あり・なしの md5 を ja / code / p4k で比べる。
- MTP の層は GGUF の blk.40（Unsloth の shard 1 にある）を使う。CUDA 版の該当コードは `src/core/q4x_drafter.cu`（`q4x_mtp_load_gguf` 594 行、`q4x_mtp_forward_gguf` 921 行）、検証は `src/core/dsv4_verify.cu`、呼び出しは `src/core/qwen35_fast_path.cu:476` と `src/core/glm_fast_path.cu:9801`。

### 2c. プロンプト処理の区切り方

| 項目 | Strata のやり方 | 場所 |
|---|---|---|
| 区切りの大きさ | 自動で 256 行、長いプロンプトは 2048 行。M3 は 64 行ずつの古い経路 | prompt_chain.inc:802-832 |
| 密な行列 | 量子化を f16 に戻して 64×64 タイルの GEMM。macOS 26 以降は MetalPerformancePrimitives の matmul2d（M1〜M4 でも） | dense_mm.metal:23-77、prompt_chain.inc:348-354 |
| MoE | 区切りの中の行を専門家ごとに並べ直す（数える→累積→置く→集める）。M1〜M4 向けのタイル | moe_mm.metal:33-117, 308-433 |
| GDN | WY 形式の 32 行ずつのまとめ（Q4M_GDN_WY で選ぶ）、既定は行ごとの scan をチップごとに選ぶ（M3 は gdn_scanr_4） | gdn_prompt.metal、window.cpp:77-94 |
| 正しさ | 速い経路と窓の経路の差：KL 0.0004、1 位の一致 99.4〜99.6% | MAC.md:284 |

段階 4 の設計のときに、M3 Max で p4k（4028 トークン）が 715〜900 tok/s 出ることを目安にする。

## 3. Strata で Qwen4 を動かすのに要った準備（比べ直す人のため）

.strata 形式への変換は要らない。手元の UD-Q4_K_XL から次を作る。置き場所は `~/models/qwen4/strata/`（S とする）。Python は numpy・zstandard・tqdm 入りの venv。

| 手順 | コマンド | 時間 | 大きさ |
|---|---|---|---|
| ビルド | `cd ~/src/Strata/engine && cmake -S metal -B build-metal-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=$PWD/third_party/metal-cpp -DSTRATA_GEOMETRY=q4_lite && ninja -C build-metal-q4 strata q4_tf_probe` | 24 秒 | |
| 本体 40 層の GGUF | `python terminal/tools/qwen4_split_gguf.py --gguf <UD-Q4_K_XL の shard 1> --out $S/qwen4-35b-a3b-trunk40.gguf` | 18.6 秒 | 24.1 GB |
| 密な重みのパック | `python terminal/tools/iq_pack.py --gguf $S/qwen4-35b-a3b-trunk40.gguf --out $S/pack --compat-bf16` | 3.9 秒 | 793 MB |
| MTP の層 | HF `strata-engine/Qwen4-35B-A3B-Strata` の `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` を `$S/mtp/Qwen4-35B-A3B-MTP.strata` に | 下ろす時間 | 375 MB |
| MTP を GGUF に | `python terminal/tools/qwen4_mtp_strata_to_gguf.py --strata $S/mtp/Qwen4-35B-A3B-MTP.strata --out $S/mtp/mtp-q2_0.gguf`、`cp terminal/data/draft_vocab.bin $S/mtp/rt/` | 0.2 秒 | 102 MB |
| 専門家の配置表 | `python -I terminal/tools/qwen4_neutral_profile.py $S/expert-profile-40x256.bin`（`--spec` に必須） | 一瞬 | 82 KB |

実行：

```sh
export STRATA_METAL_STREAM=0 STRATA_HC_Q8=0 STRATA_PREFILL_CPU_SHARE=0
B=~/src/Strata/engine/build-metal-q4/strata
base="--pack $S/pack --native $S/qwen4-35b-a3b-trunk40.gguf --native-dense-gguf $S/qwen4-35b-a3b-trunk40.gguf \
  --ple-gguf <engram IQ4_NL> --expert-profile $S/expert-profile-40x256.bin \
  --max-context 8192 --expert-cache 64 --mmap-experts --prefill auto"
$B $base --tokens-file prompt.txt --max-new 256 --spec 2 --suffix-draft 0          # MTP なし
$B $base --tokens-file prompt.txt --max-new 256 --mtp $S/mtp/rt --spec 3 --spec-min-p 0.5 --suffix-draft 0   # MTP あり
# 採点（行 j は位置 OFF+j、ids[OFF+j+1] を当てる）
~/src/Strata/engine/build-metal-q4/q4_tf_probe $S/qwen4-35b-a3b-trunk40.gguf --ple <engram> --cells 8192 --out tf \
  --job kl_code:16:511:ref/kl_code.ids ... --job gen_p4k:4027:512:ref/gen_p4k.ids    # 7 本で 37 秒
```

- `prompt.txt` は id をコンマ区切り（gen_ja は先頭 64、gen_code 77、gen_p4k 4028）。
- `STRATA_METAL_TRACE=1` で窓ごとの実時間・GPU 時間・ディスパッチ数、`STRATA_METAL_KPROF=2`・`STRATA_METAL_STEPPROF=2` で 2 章の内訳（この 2 つは窓を何度も走らせ状態を書き換えるので、そのときの出力は使わない）。

MTP.strata の出どころ：

| 項目 | 内容 |
|---|---|
| 作った人 | Strata プロジェクト（Niko1221）。HF の組織 `strata-engine` |
| HF のリポジトリ | `strata-engine/Qwen4-35B-A3B-Strata`（公開、ゲートなし、2026-12-10 更新） |
| ファイル | `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`、375,226,368 バイト |
| 元にしたもの | Qwen の新しい下書き層（revision e45bb952）を学習なしで量子化（PTQ）したもの（qwen4_family.py:931）。それ以前の版は 12/4 の共同学習版 |
| ライセンス | モデルカードは apache-2.0、base_model Qwen/Qwen4-35B-A3B（quantized）。README：Qwen4-35B-A3B は Alibaba の Qwen チームの Apache 2.0、Strata エンジンは MIT |

abyss-metal はこのファイルを使わない。MTP は GGUF の blk.40 を使う（2b）。
