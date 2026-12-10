# Abyss Metal 段階 0：llama.cpp（Metal）の基準と理論上の上限

計測 2026-12-10。計画書は [PLAN.ja.md](PLAN.ja.md)。生ログと集計・スクリプトは Mac 側の `~/abyss-bench/stage0/` にある（スクリプト内のパスは計測時の作業フォルダのまま）。

## まとめ

- llama.cpp（Metal）の生成は UD-Q4_K_XL で **58〜60 tok/s**。実測帯域から出した上限（約 120 tok/s）の **約 49%**。
- 計画書の基準「60% 未満なら作る価値が大きい」に当たる。**判断：続ける。**
- 1 トークンで読む量（約 3.2 GB）の約 65% は密な部分（GDN の重みだけで 1.08 GB）。専門家の GEMV より、密な GEMV と起動回数の削減が中心になる。
- llama.cpp の MTP は code ×1.46 / p4k ×1.31 だが、ja では採択率 18〜24% で **投機なしより遅い**（×0.77）。また、投機なしと出力が一致しない。

## 目標

| 項目 | 値 |
|---|---|
| **合格ライン** | llama.cpp の 1.3 倍。ドラフターなしで **約 78 tok/s**（UD-Q4_K_XL、M3 Max） |
| 余裕があれば | 上限の 80%（**約 97 tok/s**） |
| MTP | 別に評価する。greedy では **投機なしと出力が一致すること**（llama.cpp の MTP は一致しないので、そこを上回る） |
| 正しさ | KL が CUDA 版 Abyss と同程度、決定論モードで md5 一致（計画書のとおり） |

## この Mac

| 項目 | 値 |
|---|---|
| 機種 | MacBook Pro（Mac15,8） |
| チップ | Apple M3 Max（CPU 16 コア＝性能 12＋効率 4、GPU 40 コア） |
| メモリ | 64 GB（`recommendedMaxWorkingSetSize` 55.7 GB） |
| 帯域の公称値 | 400 GB/s |
| 帯域の実測（自作 Metal カーネル、2 GiB、`stage0/bw/bw.swift`） | 読み出し **395 GB/s**、コピー 343 GB/s（読み＋書き） |
| OS | macOS 27.0 |
| llama.cpp | Homebrew 1.1.1（build 12977、commit 1579b0254、ggml 1.2.0）、Metal、`-ngl 99` |

## 条件

- モデル：`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` ＋ `--ple Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`
- 生成：ctx 32K、greedy（`--temp 0 --top-k 1`）、`-n 512`、EOS で止める。3 周を交互に回した中央値。
- プロンプト：`abyss-bench/speed/*.ids` を GGUF の語彙で文字列に戻したもの。llama.cpp の `--verbose-prompt` で同じ ID 列になることを確認（ja 64、code 77、p4k 4028 トークン）。
  - p4k は `-f` だと末尾の改行が削られて最後の 1 トークンが変わる（271 → 198）。`-bf` でファイルをそのまま読んだ。
- ドラフターなし：`llama-completion`。MTP：`llama-speculative-simple --spec-type draft-mtp --spec-draft-n-max 3 / 4`（p4k は `-b 4096`）。
- llama.cpp の実行は Claude Code のサンドボックスの外（サンドボックス内では Metal のコマンドキューが作れない）。

## 速さ（tok/s、3 周の中央値）

| 条件 | ja 生成 | code 生成 | p4k 生成 | ja プロンプト | code プロンプト | p4k プロンプト |
|---|---|---|---|---|---|---|
| 既定（engram は CPU 側、lazy read） | **60.3** | **58.2** | **58.4** | 481 | 516 | 854 |
| `-ot per_layer_token_embd=CPU` | 59.2 | 58.6 | 58.1 | 482 | 521 | 853 |
| engram を GPU 側に常駐（`-lzm off -ot per_layer_token_embd=MTL0`） | 57.9 | 58.1 | 57.8 | 485 | 525 | 842 |
| MTP 3 本（採択率） | 46.5（24%） | 85.0（70%） | 76.3（66%） | — | — | — |
| MTP 4 本（採択率） | 41.1（18%） | 85.1（63%） | 78.9（59%） | — | — | — |
| 参考：CUDA 版 Abyss（RTX 5090）、ドラフターなし / MTP | 254 / 271 | 264 / 353 | 233 / 290 | — | — | — |

- engram の置き場所では速さも出力（md5）も変わらない。この llama.cpp は指定しなくても engram（11 GB）を CPU 側に置き、必要な行だけ読む（lazy read）ので、`-ot ...=CPU` は既定と同じ。
- MTP の行は別の道具（`llama-speculative-simple`）での値。プロンプトの欄は比べられないので空けた。
- llama.cpp の MTP は、投機なしと出力が分かれる（code で 775 文字目あたりから）。3 周の中では一致する。
- ja の MTP の採択率は CUDA 版（57%）よりずっと低い。llama.cpp の Qwen4 用 MTP の作りに差がある可能性（未調査）。

## 1 トークンあたりに読むバイト数

GGUF のテンソル表（`stage0/tensors.txt`）から計算。専門家は 8 / 256 を数え、MTP の層（blk.40）と埋め込み表（1 行だけ読む）は除く。

| 内訳 | 1 トークンあたり |
|---|---|
| GDN（`attn_qkv_gate`、`ssm_out` など、30 層、主に Q8_0） | 1.08 GB |
| 活性の専門家（8 / 256、40 層、Q4_K / Q5_K） | 0.67 GB |
| 出力層（Q6_K、2048 × 248320） | 0.42 GB |
| hyper-connection（`hc_*`） | 0.36 GB |
| full attention 10 層＋indexer | 0.32 GB |
| 共有専門家、ルーター（F32）、PLE の射影 | 0.26 GB |
| GDN の状態の読み書き（f32、30 層 × 2 MiB × 2） | 0.13 GB |
| KV キャッシュ（f16、10 層） | 約 0.002 GB（短い）〜 0.09 GB（p4k） |
| engram の行（16 行 × 72 B） | 約 1 KB（無視できる） |
| **合計** | **約 3.23 GB（短い）／ 3.33 GB（p4k）** |

## 理論上の上限と llama.cpp の割合

| | ja | code | p4k |
|---|---|---|---|
| 上限（実測 395 GB/s ÷ バイト数、tok/s） | 122 | 122 | 119 |
| 帯域の下限（1 トークン） | 8.2 ms | 8.2 ms | 8.4 ms |
| llama.cpp（ドラフターなし、tok/s） | 60.3 | 58.2 | 58.4 |
| llama.cpp の 1 トークン | 16.6 ms | 17.2 ms | 17.1 ms |
| **上限に対する割合** | **49%** | **48%** | **49%** |

## 判断

1. **続ける。** llama.cpp は上限の約 49% で、計画書の「60% 未満」に当たる。合格ライン（約 78 tok/s）は上限の 64%。
2. **重いのは密な部分。** 1 トークンで読む量の約 65% が密な部分。GDN・hyper-connection の密な GEMV と、層ごとにカーネルをまとめることが中心になる。
3. **CUDA 版の作りをそのまま移しても上限に近づくとは限らない。** CUDA 版 Abyss（5090、254 tok/s）を同じバイト数で換算すると約 820 GB/s で、5090 の帯域（1792 GB/s）の約 46%。M3 Max と 5090 の速さの比（約 4.2 倍）は帯域の比（約 4.5 倍）とほぼ同じ。80% を狙うには Mac 向けの工夫が要る。
4. **MTP は伸びしろ。** CUDA 版と同じ採択率（ja 57%）で、投機なしと出力が一致する MTP を作れれば、llama.cpp が遅くなる ja でも差がつく。

## 段階 0 でやっていないこと

- UD-IQ2_XXS の計測（Mac にない）。
- MLX（mlx-lm）の計測（飛ばした。Qwen4 の独自構造に対応しているかも未確認）。
- Instruments（Metal System Trace）での llama.cpp の 1 トークンの内訳 → 次の作業（このファイルに追記する）。
