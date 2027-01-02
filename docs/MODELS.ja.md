# モデル評価と GPU 別の参考ベンチマーク

どのモデルファイルを選ぶか、手元の PC でどのくらいの速さが出るかの目安です。モデルカードから引用した値には出典を示します。
速さは tok/s（ms/token からの換算は 1000 ÷ ms）。「未計測」は測っていない、「–」は該当なしです。
答えが変わる（lossy な）設定には、その KL を横に書いています。

English: [MODELS.md](MODELS.md)

## 測り方

| 項目 | 内容 |
| --- | --- |
| V4.1 の KL / top-1 / ppl | 量子化前の DeepSeek-V4.1-Flash-1017 の top-256 log-prob に対する KL。Lucebox の held-out 8 系列（8 × 1,023 位置、[Lucebox/...-ROCMFP-GGUF](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF) の `eval/`）。小さいほど元のモデルに近い |
| V4 0731 の KL | 同じファイルを llama.cpp で動かした出力に対する KL（3,000 トークン）、またはエンジン自身の参照出力に対する KL（1,000〜3,000 トークン）。量子化そのものの損失ではなく、エンジンの正しさと設定の影響を見る値 |
| GLM の nll | `glm_ids4k` の 3,000 トークンを流し、後半 1,000 トークンの nll（小さいほど良い）。KL（`ref4k_glm` 基準）は別の量子化の出力との差で、品質の値ではない |
| Ornith の KL | 同じ GGUF の llama.cpp（CPU バックエンド）に対する KL。llama.cpp 自身の CPU と HIP の差が 0.027〜0.029 |
| swe-bench | 自前のコーディング問題（llmbench）。**60 問 × 5 回**（解決率と pass@1）、**L7 = 難問 16 問**（× 3 または × 1）、速さを見る **6 問**（t003 / t010 / t018 / t025 / t030 / t036、サンプリングあり、±5% 揺れる）、V4.1 用の **8 問**（2026-10-23〜、greedy）。tok/s はサーバー経由の通しの値 |
| 1 トークンずつ | ドラフトなし（または n-gram のみ）の生成の速さ。swe-bench より遅く出る |
| KL / 最上位トークンの一致率 | KL は次のトークンの確率分布の差、一致率は最も確率の高いトークンが同じ位置の割合。比較できるのは基準と評価条件が同じ場合に限る。[Abyss の `--bench` の品質チェック](BENCH.ja.md#品質チェック)では、同じモデルファイルを使った正常な実行の結果と照合する |
| タスク回復率 | 量子化版のベンチマーク平均をベースモデルの平均で割った百分率。100% に近い場合、差は試行間のばらつきに収まることがある |
| 相対 RMSE | 逆量子化後の RMS 誤差を基準の RMS で割った値。特定のテンソルや表の誤差を表す。たとえば [unsloth の 1214 Engram ガイド](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/blob/main/engram/README.md)では、IQ4_NL 表の BF16 に対する行ごとの相対 RMSE の中央値は 0.0762。この値は unsloth の表に限ったもので、ISTA の表には当てはまらない |

試験機: Ryzen AI Max+ 395（Radeon 8060S、RAM 94 GB）に、OCuLink（PCIe Gen4 x4）で RTX 5090 32 GB か AI PRO R9700 32 GB を
つないだもの。モデルの SSD は 2026-10-23 夜に ORICO（約 3.4 GB/s）から Lexar NM790（約 6.7 GB/s）に替えた。V4.1 は SSD の速さで
数値が変わるので、どちらの SSD かを書いています。

## 1. モデル評価

### DeepSeek V4 Flash 0731

人気（Hugging Face の過去 30 日、2026-10-24 時点）: huihui-ai の 0731 abliterated Q2（月 32 万）、huihui-ai の 0422 ds4（23 万）、
unsloth の 0731（12 万）、0xSero の EXL3（11 万）。この大きさ（約 87〜100 GB）は 32 GB の GPU + 約 92 GB の RAM に収まり、SSD を読まない。

| ファイル（入手先） | サイズ | 品質 | 速さ | 必要なメモリの目安 | おすすめ |
| --- | ---: | --- | --- | --- | --- |
| `DeepSeek-V4-Flash-Q2-0731.gguf`（[huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4-Flash-0731-abliterated-GGUF)、`--compat-bf16` で pack） | 86.8 GB | llama.cpp との KL 0.0075、ppl 6.32（v1.2.2）。swe-bench 解決率は未計測 | 5090: swe 6 問 91.1 tok/s（v1.3.27）。R9700 + iGPU レーン: swe 6 問 38.1（v1.3.39） | VRAM 32 GB + RAM 約 70 GB | 制限解除版が要るとき。セットアップは手作業 |
| huihui-ai/Huihui-DeepSeek-V4-Flash-abliterated-ds4-GGUF（0422） | 約 87〜100 GB | 未計測 | 未計測 | – | 動くか未確認 |
| `UD-Q2_K_XL`（[unsloth/DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF)、セットアップの既定。attention を Q5_K にした pack が既定、KL 0.0055 → 0.0119） | 96.8 GB | llama.cpp との KL 0.0096。swe-bench 60 問 × 5: 59/60 解決、pass@1 95.8%（v1.3.27） | 5090: swe 60 問 106.7 tok/s（v1.3.27）、1 トークンずつ 92〜95（iGPU レーンあり、Q5_K の attention。RAM 123 GB・レーンなし・Q8_0 の attention では 1,024 トークンの応答 72.8 / 67.0、v1.3.225）。R9700 + レーン + DSpark: swe 60 問 70.2（v1.3.43 直前のビルド） | VRAM 32 GB + RAM 約 70 GB で全エキスパートが載る | **既定。まずこれ** |
| 0xSero の DGX-Spark 向け EXL3 | – | 未計測 | – | – | DeepSeek の EXL3 はまだ読めない |
| DSpark ドラフトモデル `DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf`（[bleysg](https://huggingface.co/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF)、`--dspark`） | 6.94 GB | 答えは変わらない（受理するのは本体のサンプルと一致したものだけ） | R9700、swe 6 問: レーンなし 48.4 → 61.9、レーンあり 51.7 → 67.3 tok/s（v1.3.43） | VRAM 6.5 GB 追加（その分のエキスパートは SSD へ） | R9700 で速さが欲しいとき。DGX Spark では 21.0 → 22.8 tok/s（v1.3.114） |

lossy な設定（V4 0731、5090、v1.2.1 / v1.3.2x）: `STRATA_GLM_TAIL_SKIP=4` は 1 トークンずつ +7%（iGPU レーン）、KL 0.0226。
`STRATA_GLM_DEFER=1` は +12〜15%、KL 0.08（オフ 0.012）、L7 の解決 14 → 13 問。`TAIL_SKIP=1` / `=2` の KL は未計測。

### DeepSeek V4.1 Flash 1017

人気（同じく 2026-10-24 時点）: V4.1 は 9 月版のほうがまだ多い（月 148 万、1017 は最初の 1 週間で 5.8 万）。Abyss が動かすのは 1017 です。
antirez/deepseek-v4.1-flash-gguf（134 万）は 9 月版と 1017 のファイルが混在。1017 だけの量子化では nazeshinjite が 1 位。

V4.1 はエキスパートが RAM に収まらず、一部を毎トークン SSD から読む。小さいファイルほど SSD の読みが減って速い。
下の「1 トークンずつ」は 8 系列の平均。

| ファイル（入手先） | サイズ | 品質: KL / top-1 / ppl（8 系列） | 速さ | おすすめ |
| --- | ---: | --- | --- | --- |
| `Q2`（[nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF](https://huggingface.co/nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF)） | 366 GB | 0.229 / 79.2% / 9.69（ルーティングどおり）、`TAIL_SKIP` ありで 0.241 / 78.9% / 9.75。swe-bench 60 問 × 5: 60/60 解決、pass@1 98.4%（v1.3.33） | 5090: swe 60 問 50.6 tok/s（v1.3.33、TAIL_SKIP あり、ORICO）、1 トークンずつ 27.9（あり）/ 17.7（なし）（v1.3.31）。R9700 + レーン: 19.7（あり、v1.3.46、ORICO） | 品質の実績が最も多い。速さは UD-IQ2_XXS と同じで SSD を 66 GB 多く使う |
| antirez/deepseek-v4.1-flash-gguf の 1017 ファイル | – | 未計測 | 未計測 | 動くか未確認（9 月版は対象外） |
| `UD-IQ2_XXS`（[unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)） | 300 GB | 0.186（なし）/ 0.209（TAIL_SKIP あり）。top-1 / ppl / swe-bench は未計測 | R9700 + レーン、1 トークンずつ: 17.3（なし）/ 24.3（あり）（v1.3.46、ORICO）。5090 + RAM 123 GB（RAM 層 98 GB、レーンなし）: 39.8 / 50.5（v1.3.225） | **品質重視ならこれ**（v1.3.46 からの推奨） |
| `UD-IQ1_M`（unsloth） | 266 GB | 0.270（なし）/ 0.281（あり） | R9700 + レーン: 20.5 / 26.5（v1.3.46、ORICO） | 中間 |
| `LDLQ-132G` / `LDLQ-139G`（[zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF)、BETA） | 275.8 / 283.0 GB | 0.194 / 0.182（ルーティングどおり、8 系列。UD-IQ1_M は 0.198）。難しめの swe 10 問は両方 10/10、品質 77.6 / 81.4 | 5090 + レーン、32 GB + 96 GB（RAM 枠 60 GB）+ DSpark: swe 3 問 67.5 / 57.9 tok/s（UD-IQ1_M は 71.8）、難しめ 10 問 58.0 / 47.8（2026-11-02） | GPU 32 GB + RAM 96 GB 向けの自作 LDLQ 量子化。`132G` は速さ重視、`139G` は品質重視（[詳細](deepseek41/README.md)） |
| `Compact-JA256`（[zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF)、BETA） | 207.1 GB（エキスパート 88.4 + Engram IQ4_NL 110.6） | 0.383 / 75.2%（ルーティング厳密、8 本）。難しめ swe 10 問 8/10、品質 80.5 | 5090 + レーン、32 GB + 96 GB（RAM 段 60 GB）+ DSpark: swe 3 問 **87.0 tok/s**、難しめ 10 問 75.7、32K の入力処理 1,833 tok/s（2026-11-03） | 384 個中 256 個を日本語・中国語・英語・コード・数学・ツールの文章で選んだ汎用版。日本語は崩れない。本格的なコーディングは `LDLQ-132G`（[詳細](deepseek41/README.md)） |
| `GSQ-RCO-Coder`（ISTA-DASLab、384 個中 192 個） | 182.7 GB | 0.582 / 69.3%（2026-11-03）。難しめ 10 問 9/10 | 5090 + レーン: swe 3 問 97.0 tok/s | コードだけで選んだ版。日本語の質問に中国語で答える |
| `UD-IQ1_S`（unsloth） | 233 GB | 0.355 / 75.0% / 10.80（なし）、0.359（あり） | 5090: 45.6（あり、v1.3.38、ORICO）。R9700 + レーン: 27.2 / 31.9（v1.3.46、ORICO）、swe 8 問 43.7、+ DSpark 54.4（2026-10-24、NM790、下の注） | **速さ重視ならこれ**。品質ははっきり下がる |
| `GSQ-RCO-IQ2_XXS`（[ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)、Engram は別ファイル） | 248.8 GB（本体 138.2 + Engram 110.6） | 0.3137（なし）/ 0.3266（TAIL_SKIP あり） | R9700 + レーン、swe 8 問: 30.7 / 30.9（なし）、42.2 / 41.3（あり）、48.3 / 47.3（あり + DSpark）。8K prompt 109 秒（約 75 tok/s）（2026-10-24、NM790） | 小さい本体で UD-IQ1_S より KL が低い。40 tok/s には TAIL_SKIP が要る |
| `GSQ-RCO-IQ1_M`（ISTA-DASLab） | 231.3 GB | 0.3845（2026-10-24） | 未計測 | KL が UD-IQ1_S より高いので勧めない |
| `Q2_K`（[mrfakename/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1017-GGUF)） | 247 GB | 教師 KL 0.64（dense と Engram も Q2_K） | 5090: 約 9.7 tok/s（2026-10-18） | 単体では勧めない |
| ハイブリッド: Lucebox の Q8_0 dense + 8 bit Engram と mrfakename のエキスパート | 201 GB | 0.168 / 83.4% / 9.25 | 5090: 8.5 tok/s（2026-10-18） | 最も正確だが遅い |

V4.1 のオーバーレイ（UD-IQ1_S、R9700 + レーン、v1.3.52）:

| 方法 | 追加するもの | KL（基準 0.3557） | 速さ | 用途 |
| --- | --- | --- | --- | --- |
| Q5_K dense オーバーレイ（`tools/dense_overlay.py`、opt-in、lossy） | 3.2 GB | 0.3652、ppl 10.79 → 10.93 | swe 8 問 40.1 → 43.0 tok/s（n-gram 窓） | 少しでも速く |
| Q5_K と拒否のオーバーレイを一緒に | – | 0.3738 | 未計測 | – |

拒否の編集（`--abl` のオーバーレイ、`STRATA_GLM_ABL`）と実行時の `--uncensor` の計測は [UNCENSOR.ja.md](UNCENSOR.ja.md) にあります。

V4.1 の lossy な設定（KL は nazeshinjite Q2、8 系列）: `STRATA_GLM_TAIL_SKIP=3 STRATA_GLM_TAIL_SKIP_DISK=1` は 0.229 → 0.240〜0.241
（5090 で 17.7 → 約 28〜29 tok/s。UD-IQ2_XXS を RAM 123 GB で測ると 39.8 → 50.5、v1.3.225）。`=4` は 0.235。`STRATA_GLM_ROUTE_AFFINITY_RAM=0.08` は 0.2406 → 0.2438（-8〜12% / トークン）。
`STRATA_GLM_DEFER=1` は 1 系列で 0.15 → 0.28（不採用）。
R9700 + レーンの UD-IQ2_XXS（NM790、4 系列、2026-10-27）: 省略なしで 1 トークン 48.5〜53.4 ms（約 19 tok/s。うち約 20 ms が SSD 待ち）、`TAIL_SKIP=4` + `_DISK=1` で 39.8 ms（25.1 tok/s）、KL +0.007。`=3` は 38.6 ms、+0.020 で、ここでは `=4` を選ぶ。

V4.1 の DSpark ドラフトモデル（Lucebox の `deepseek41-dflash-draft`、DSpark-draft-Q2K-Q4K、4.92 GB、VRAM 約 1.67 GB、opt-in、v1.3.53）:
答えは変わらない。NM790 の R9700 で swe 8 問 +16〜19%（UD-IQ1_S: 40.0 → 47.5、2026-10-24）。ORICO クラスの SSD では効果なし（2026-10-23）。

### DeepSeek V4.1 Flash 1214（BETA）

[ISTA-DASLab のモデルカード](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)では、
量子化版を DeepSeek の公開ベースモデル（dense は FP8、routed experts は FP4）と比較しています。AIME25（16 回）、
GPQA-Diamond（3 回）、LiveCodeBench v6（3 回）を reasoning effort 50、temperature 1.0、top-p 1.0 で評価しました。
ベースと IQ1_M、IQ2_XXS の差は試行間のばらつきの範囲内です。量子化版はチェックポイントの MXFP8 Engram を BF16 に変換して
llama.cpp で、ベースは vLLM で評価しています。配布版の IQ4_NL Engram での再評価は行っていません。

Abyss の測定では配布版の IQ4_NL Engram を使い、複数言語の文章とコードの計 1,023 位置で公式 IQ2_XS との一致を調べています。
この比較の基準は量子化前のチェックポイントではなく、IQ2_XS 量子化版です。

| ファイル | サイズ | モデルカードのタスク平均 / 回復率 | Abyss: 公式 IQ2_XS に対する KL / 最上位トークンの一致率 |
| --- | ---: | --- | --- |
| DeepSeek の公開ベースモデル | — | 93.83 / 100% | — |
| `IQ1_S`（`--quant IQ1_S`） | 214.4 GB | 92.81 / 98.9% | KL は未計測 / 64.03% |
| `IQ1_M`（`--model v41-1214-ista-gsq`） | 231.6 GB | 94.00 / 100.2% | 0.214 / 83.97% |
| `IQ2_XXS`（`--quant IQ2_XXS`） | 249.4 GB | 93.52 / 99.7% | 0.173 / 84.07% |

詳しくは [ISTA のセットアップと測定結果](deepseek41/README.md#ista-daslab-1214-gsq-rco) を参照してください。

### GLM-5.3-Flash

ダウンロード数は未調査。どれも VRAM 32 GB + RAM 約 60〜78 GB で全エキスパートが載る。

| ファイル（入手先） | サイズ | 品質: nll（小さいほど良い） | 速さ | おすすめ |
| --- | ---: | --- | --- | --- |
| Maya-S-v2-IQ2_XXS（Project Maya） | 96.5 GB | 1.634、top-1 62.3%。swe-bench L7: 13/16 解決（Abyss 1.1.2、2026-10-11） | 5090: 1 トークンずつ 約 67（iGPU レーンあり、14.8 ms、2026-10-19）。RAM 123 GB・レーンなしでは 53.6（RAM 層は既定）/ 50.6（`RAM_GB=60`、SSD 読み 1 トークン 0.22 回）（v1.3.225）。swe 6 問 64.1（v1.3.27）。R9700 + レーン: 34.3〜38.3（v1.3.40）、swe 6 問 35.8（v1.3.39） | **既定** |
| Maya-S24 | 94.7 GB | 未計測（本ページの尺度では） | 5090: swe 6 問 70.7（v1.3.27）。R9700 + レーン: swe 6 問 41.2（v1.3.39） | VRAM 24 GB 以下のカード向け |
| EXL3 `sc_2.10bpw`（[turboderp/GLM-5.3-Flash-exl3](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/sc_2.10bpw)、試験的） | 88.3 GB | 1.591〜1.598、top-1 63.3〜63.7%。KL 0.168（Maya-S-v2 との差） | 5090: 約 53 tok/s（18.8 ms、v1.3.36） | 小さくて文章の予測が良い。速さは約 8 割 |
| EXL3 `3.05bpw`（turboderp） | 125.3 GB | 未計測 | 未計測 | インストーラに載っているが未計測 |
| exlr8 K2（kindlingai、`tools/exlr8_convert.py --width 2` → `tools/exl3_pack.py`、v1.3.53） | 86 GB | nll 1.608〜1.613（KL 0.208 は `ref4k_glm` 基準） | R9700 + 8060S レーン、RAM 層 60 GB: 約 22.9 tok/s（43.7 ms、2026-10-24） | いちばん小さい。速さは今後 |
| exlr8 K3（kindlingai、`--width 3`、v1.3.53） | 125 GB | nll 1.548（KL 0.212 は `ref4k_glm` 基準） | R9700 + 8060S レーン、RAM 層 60 GB: 約 11.2 tok/s（89.1 ms、エキスパートの 3 分の 1 を SSD から、2026-10-24） | 測った GLM で品質が最も高い。94 GB の PC では遅い |
| exlr8 K4（kindlingai） | 164 GB | – | – | 未試験 |

lossy な設定（Maya-S-v2、5090）: `STRATA_GLM_DEFER=1` は -19% / トークン、nll +0.063。

8 GB のカード（issue #23、RTX A2000 Laptop）: Maya-S-v2 は dense pack を IQ4_XS に再量子化すると起動します（5.6 → 3.6
GiB、手順は[VRAM の小さいカード](SMALL-VRAM.ja.md)）。そこでは 4〜4.7 tok/s で、512 GB SSD の読みが上限でした。

### Hydra-1-Flash（beta、v1.3.273）

[perplexity-ai/hydra-1-flash](https://huggingface.co/perplexity-ai/hydra-1-flash)（MIT）：Perplexity が GLM-5.3-Flash を
複数エージェントの強化学習で鍛えたモデル（構造は同じで、Abyss では GLM の経路で動く）。私たちの GGUF は Perplexity の
FP8 から作った（自前のキャリブレーションで GPTQ）。

| ファイル（入手先） | サイズ | 品質 | 速さ | おすすめ |
| --- | ---: | --- | --- | --- |
| [Hydra-1-Flash-IQ2_XXS-32G96G](https://huggingface.co/zephel01/Hydra-1-Flash-IQ2_XXS-32G96G-GGUF)（zephel01） | 96.5 GB | FP8 との KL 0.381、top-1 83.9%。thinking オフ：誤り探し（ProcessBench / BIG-Bench Mistake の 100 問）79%（GLM-5.3 32G96G は 77%）、LegalBench 10 タスク × 20 問：166/200（165） | 5090、RAM 層 60：8K プロンプト 1,104 tok/s、生成 51.9 tok/s | `--model hydra` |

普通のチャットモデルとしては GLM-5.3-Flash とほぼ同じ。学習は Perplexity のハーネス（ツール、複数のエージェント）で
調べものをするためのもので、Abyss にはそのハーネスはない。日本語は主な事実は合っていて文字化けもないが、もっともらしい
誤った補足を足すことがある。Abyss の pack は NextN（MTP）層を読み飛ばす（RL でも変わっていない層）。

### Ornith-1.5-122B（Qwen3.5-MoE）

ダウンロード数は未調査。UD-Q4_K_XL は VRAM 32 GB + RAM 層 60 GB で全エキスパートが載り、SSD を読まない。

| ファイル（入手先） | サイズ | 品質 | 速さ | おすすめ |
| --- | ---: | --- | --- | --- |
| `UD-Q4_K_XL`（[unsloth/Ornith-1.5-122B-GGUF](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF)） + NextN ドラフト（`tools/nextn_pack.py`） | 79.7 GB + 1.5 GB | llama.cpp との KL 0.024（v1.3.46）。swe-bench L7: 11/16 解決（v1.3.49） | R9700 + レーン: 1 トークンずつ 41〜43、NextN でコード 59 / 文章 50（v1.3.46）、19K の後 51.0（v1.3.49）、swe L7 54.9 tok/s（v1.3.49）。レーンなし: コード 42 / 文章 39（v1.3.46） | 40〜50 tok/s を SSD なしで |
| `UD-IQ3_XXS`（unsloth） | 49.5 GB | 未計測 | ユーザー報告のみ（下の #8） | 16 GB のカード向け |
| `IQ3_XXS-B`（[zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF)） | 51.7 GB | KL は UD-IQ3_XXS とほぼ同じ（0.138〜0.140）。swe-bench 60 問中 56 問解決 | 5090、`--model ornith` が書く設定: 116 tok/s、NextN の下書きの採用率 75%（v1.3.100） | GPU 16 GB + RAM 64 GB |

### Qwen3.5-122B-A10B（Qwen3.5-MoE）

Ornith-1.5-122B と同じ形式。こちらの量子化を `./setup-deepseek.sh --model qwen35` の 1 行で入れられます（v1.3.100 から）。
v1.3.277 から画像も読みます（unsloth の mmproj-BF16 を `abyss-vision` で。NVIDIA。IQ3_XXS-B2 で新聞の見出しを読み、写真を説明できた）。
下の値は README の表のもので、版と測った条件の記載はありません。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `IQ3_XXS-B2`（[zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF](https://huggingface.co/zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF)。`--model qwen35`） | 51.4 GB | KL 0.035。swe-bench 60 問中 53 問解決 | 41.2 tok/s | GPU 16 GB + RAM 64 GB |

### Ornith-1.5-35B-A3B（v1.3.136）

ornith-ai の公式 GGUF。Ornith-1.5-122B と同じ qwen35moe の経路で、NextN の下書きはファイルから。速さ: RTX 5090 を `STRATA_GLM_VRAM_GB`
で 8 / 12 / 16 GB に制限、文脈 32K、4K のプロンプト + 512 トークン、greedy、3 回の中央値（v1.3.136）。llama.cpp は同じ VRAM で一番よい
`--n-cpu-moe`、プロンプトは `-ub 4096`。同じ形の Cyber-Tiel-Coder も入れています。どちらも v1.3.277 から画像を読みます
（それぞれのリポジトリの BF16 の mmproj。中身は同じテンソルで、`abyss-vision` で動かす。RTX 5090、Q4_K_M で、新聞の見出しを一字一句読み、
写真を英語と日本語で説明できた）。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `Q4_K_M`（[ornith-ai/Ornith-1.5-35B-A3B-GGUF](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF)。`--model ornith35`） | 21.7 GB | 未計測 | 8 / 12 / 16 GB: 生成 155.9 / 208.7 / 262.1 tok/s（llama.cpp 106.4 / 132.8 / 173.4）、プロンプト 2,202 / 3,118 / 3,685（llama.cpp 1,638 / 2,168 / 3,197）。ファイル全体を VRAM に置く（24 GB）と llama.cpp のほうが速い: 生成 357.5 対 322.4（どちらも下書きあり） | **既定**。GPU 8〜16 GB ＋ RAM 32 GB |
| `Q5_K_M` / `Q6_K` / `Q8_0`（同じリポジトリ。`--quant`） | – | 未計測 | 未計測 | – |
| Cyber-Tiel-Coder-35B-A3B `UD-Q4_K_XL` / `UD-IQ3_XXS`（[peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP)、MIT。`--model cyber-tiel-35b`、`--quant UD-IQ3_XXS`、v1.3.243。[MANUAL](MANUAL.ja.md#まとめてセットアップ)） | 22.7 / 13.6 GB | Abyss のセキュリティ 30 問で 30 問、拒否 0。KL は未計測。サンプリングでは、日本語で答える前に英語の思考が 2,048 トークンを超えることがある | 全部 VRAM、32K、512 トークン、greedy、NextN 下書きあり（採用 81%）、コード / 日本語: 344.6 / 326.6、362.9 / 317.5 tok/s（27.5 / 18.7 GB、2026-12-03） | huihui の abliterated Ornith-1.5-35B-A3B をセキュリティとコード向けに追加学習したもの。UD-IQ3_XXS は 16 GB の GPU |
| MiniCPM-o 5.5 `Q4_K_M` / `mix_q3gud_im` / `Q8_0`（[openbmb/MiniCPM-o-5_5-gguf](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)、Apache-2.0。`--model minicpmo55`。[MANUAL](MANUAL.ja.md#まとめてセットアップ)） | 21.2 / 15.5 / 36.9 GB | KL は未計測 | RTX 5090、Q4_K_M と mix_q3gud_im は全部 VRAM（64K で 25.3 / 19.9 GiB 使用）、512 トークン、greedy、下書きなし、2026-12-31: Q4_K_M は文章とコードで 316〜318 tok/s、JSON 348、書き換え 429。mix_q3gud_im は 323〜330、357、438。5K / 36K トークンの読み込みは 27,276 / 20,007 と 22,354 / 17,685 tok/s。エキスパート用の VRAM を 10 GB にすると 205〜256 と 269〜324 tok/s で、回答は同じ。Q8_0 はエキスパートの一部を RAM に置いて 246〜264、273、311、読み込み 16,938 / 17,203 | 文章とツールのみ（画像・音声は未対応）。思考は既定でオフ |

### Laguna-S-2.1（v1.3.140）

poolside の Laguna-S-2.1（118B の MoE、1 トークンあたり約 8B が動く）を qwen35moe の層経路で動かす。NextN ドラフターはなく、v1.3.142 から
n-gram の下書き。速さ: RTX 5090（iGPU なし）を 16 / 24 / 32 GB に制限、4K のプロンプト + 512 トークン。
[MANUAL](MANUAL.ja.md#laguna-s-21)、[docs/laguna](laguna/README.ja.md)。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `UD-IQ4_XS`（[unsloth/Laguna-S-2.1-GGUF](https://huggingface.co/unsloth/Laguna-S-2.1-GGUF)、3 分割。`--model laguna`） | 58 GB | llama.cpp との KL 0.024（llama.cpp 自身の CPU と CUDA の差と同じ） | 16 / 24 / 32 GB: 生成 42.5 / 50.9 / 60.6 tok/s（v1.3.142。v1.3.140 は 36.3 / 41.4 / 47.4。llama.cpp 32.0 / 38.1 / 43.2）、プロンプト 859 / 1,005 / 1,174（llama.cpp 318 / 391 / 470） | GPU 16〜32 GB ＋ RAM 64 GB |

### Hy4-flash（ベータ、v1.3.177）

ダウンロード数は調べていません。速さ: RTX 5090（PCIe Gen4 x4）+ RAM 段 60 GB、iGPU レーンなし、459 トークンのプロンプト、
512 トークン生成の 3 回の中央値。品質: 日本語 / 英語 / コードの 459 トークン（457 トークンを採点）の nll。Tencent の仕様から書いた
numpy の参照と、短いプロンプトで top-1 が一致（位置ごとの KL 0.0006〜0.23）。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `Maya-XS` IQ2_XXS（[peasantsmith/Hy4-Flash-Maya-GGUF](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)） | 44.8 GB ＋ Engram の表 63.4 GB（SSD から読む） | nll 1.622（v1.3.177 のビルド。リリース前のビルドでは 1.657: 誤差 1.4% の CPU レーンに回るエキスパートが倍だった）。CPU レーンなしはどちらも 1.620。Engram なしで 3.446 | 生成 60.0、プロンプト 66 tok/s（1 トークンずつ）。まとめて読む経路（v1.3.178）、コードのプロンプト: 459 トークン 487 tok/s、4K 1,092、16K 1,573（その後の生成 61 / 49 / 48）。`--max-context 65536` で 32K / 63K の needle プロンプト 1,351 / 1,381 tok/s、4 問とも正解。v1.3.180（プロンプトの注意を tensor core で、インデクサのタイル化、Engram 読みの重ね合わせ）、3 回の中央値: 4K 1,946、16K 3,239、63K 3,375 tok/s（同じ計測で v1.3.179 は 1,225 / 1,731 / 1,570）。128K / 256K の needle プロンプト 3,302 / 2,907 tok/s、4 問とも正解、その後の生成 48.3 / 42.8 | GPU 32 GB + RAM 64 GB |
| `Maya-S` / `Maya-M` / `Maya-L`（同じリポジトリ） | 53.0 / 68.4 / 89.5 GB ＋ 同じ表 | 未計測（テンソルの型は Maya-XS と同じ） | 未計測 | RAM が多い PC |
| `Q3_K_M`（[nace-ai/Hy4-flash-GGUF](https://huggingface.co/nace-ai/Hy4-flash-GGUF)。Engram の表は IQ4_NL で各ファイルの中。v1.3.178） | 107.5 GB | nll は 459 トークンの組で 1.746、日本語 4K の文で 3.910（Maya-XS 4.167）。日本語の事実問題は温度 0.9 で 80 中 76（seed 2 つ）、温度 0 で 40 中 38（Maya-XS は 76 / 80、40 / 40） | 生成 40.5 tok/s（3 回の中央値。エキスパート 63.8 GB のうち VRAM に 35%、1 トークンあたり 264 個を CPU で計算） | GPU 32 GB + RAM 96 GB |
| `Q4_K_M`（同じリポジトリ） | 127.2 GB | 未計測 | 未計測 | |
| `32G96G`（こちらのもの: [zephel01/Hy4-flash-32G96G-GGUF](https://huggingface.co/zephel01/Hy4-flash-32G96G-GGUF)。日本語に効く 18 層のエキスパートを Q3_K、ほかを IQ2_XXS、Engram の表は IQ4_NL。v1.3.199） | 92.9 GB | 日本語の長い説明で事実がすべて正しい答え 44 / 60、ほかの日本語の問い 49 / 60（temp 0.9 の 2 シード + temp 0）。457 トークンの混ざった文で KL 0.567（モデルカードの値） | 生成 52.2 tok/s（v1.3.199、RAM 段 60 GB、3 回の中央値: 52.4 / 52.2 / 51.2。エキスパートの 79〜83% が VRAM に当たる） | 32 GB の GPU + 96 GB の RAM、日本語の長い答え |

こちらの `32G96G` は `./setup-deepseek.sh --model hy4` の 1 行で入ります（ベータ、NVIDIA、GPU 1 枚。v1.3.277 から画像も。パックと設定も作る。
[MANUAL](MANUAL.ja.md#hy4-flashベータ)）。

### Hy4.1-flash（ベータ）

```bash
./setup-deepseek.sh --model hy41 --download-model   # Xylolabs の IQ2_M（91.9 GB）
```

Tencent の Hy4-flash の後継です（v1.3.297。Tencent Hy License 1.0）。構造・トークナイザー・チャットテンプレートは同じで重みだけが
新しくなりました。セットアップは [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) を
コミット `0cfc1717` に固定します。NVIDIA、GPU 1 枚、v1.3.322 から DFly2.1 の下書き役つき（下記）。画像も、Xylolabs の Hy4.1 用エンコーダー（`mmproj-Hy4.1-flash-BF16.gguf`、1.04 GB）で
使えます。作りは Hy4 と同じですが重みが学習し直されているので、Hy4-flash のエンコーダーは代わりになりません。
（新聞の見出しと日付、写真の説明を英語と日本語で確認）。ツール呼び出しも使えます（v1.3.297 から `hy4` でも）。

長いプロンプト（RTX 5090、RAM 段 60 GB、文脈 64K）: 1 万トークン以上で 2,100〜3,000 tok/s。1 万〜5.9 万トークンの文章（英語と日本語、
位置は 10〜90%）に埋めた暗証番号は 12 回中 12 回見つけました。その後の生成は 45〜50 tok/s です。

自作のファイル（92.9 GB、Hy4-flash の `32G96G` と同じ並び）も作り、両方を測ってから選びました。Xylolabs は 12 月 24 日に
1 本目のファイルを差し替えています（大きさと型は同じ。配布元の発表では KL 0.182 → 0.160）。**セットアップが入れるのは「現在」の列の
ファイルで**、12 月 25 日に v1.3.297 で測りました。RTX 5090（PCIe Gen4 x4）、
RAM 段 60 GB、思考なし:

| | Xylolabs `IQ2_M`（現在） | 同（差し替え前） | 自作（未公開） |
| --- | --- | --- | --- |
| Q8_0 に対する KL、2,048 トークン × 8 | **0.440** | 0.465 | 0.517 |
| うち日本語 / 英語 | 0.334 / 0.280 | 0.375 / 0.293 | 0.346 / 0.357 |
| 日本語の事実問題、温度 0.9 / 温度 0 | 198 中 186 / 99 中 94 | 198 中 183 / 99 中 95 | 198 中 185 / 99 中 95 |
| 英語が混じった答え（60 中） | 21 | 17 | 10 |
| コードレビュー 100 問 | 83% | 83% | 81% |
| MMLU 500 問 | 84.8% | 84.2% | 86.0% |
| 生成、短いプロンプト | 58〜60 tok/s | 58〜62 tok/s | 60〜63 tok/s |

使用テストの差は誤差の範囲です。ただし、日本語の答えに英語の単語が混じる回数は、自作より多めです。KL の基準は BF16 の重みではなく、Engram の表を IQ4_NL にした Q8_0 です（どのファイルの表も同じ型）。
日本語の部分はつながりのない Web の短文なので、この表の列どうしだけを比べてください。

**下書き役と ISTA-DASLab の GSQ-RCO 版（v1.3.322）。** `./setup-deepseek.sh --model hy41-gsq --download-model` は
[ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF)（コミット `3391f588`）から、選んだサイズのモデルと、
全サイズ共通の Engram ファイル（126.7 GB、BF16、SSD から読む）を取得します。同じ配布元の DFly2.1 の下書き役（0.91 GB）は、これと `hy41` に入ります。残る
トークンは本体のものです。RTX 5090 ＋ Ryzen 9 9950X（DDR5 2 チャンネル）、サーバー経由で 256 トークン、6 問の幾何平均。事実の問いは上の表と同じもので、下書きあり:

| `--quant` | モデル | 生成 下書きなし → あり | プロンプト 4K / 32K | 日本語の事実、temp 0.9 / temp 0 | 暗証番号（3.3 万トークンまで） |
| --- | --- | --- | --- | --- | --- |
| `IQ2_XXS` | 44.4 GB | 66 → 121 tok/s | 2,720 / 3,140 tok/s | 198 中 183 / 99 中 90 | 7 中 7 |
| `IQ2_S`（標準） | 54.1 GB | 62 → 99 tok/s | 2,500 / 3,060 tok/s | 198 中 183 / 99 中 95 | 7 中 7 |
| `Q2_K_XL` | 58.9 GB | 73 → 89 tok/s | 2,640 / 3,530 tok/s | 198 中 187 / 99 中 97 | 7 中 7 |
| `Q3_K_S` | 68.7 GB | 66 → 77 tok/s（5 問） | 2,610 / 3,710 tok/s | 198 中 188 / 99 中 92 | 7 中 7 |

日本語の文章はコードより伸びが小さめです: 日本語 6 問（200 トークン、2 回）で 79 → 88 tok/s（`IQ2_XXS`）、68 → 72（`hy41`）。`hy41` のコードは 64 → 95。

**orcarouter の abliterated（v1.3.298）。** `./setup-deepseek.sh --model hy41-abl --download-model`: [orcarouter/Hy4.1-flash-abliterated-GGUF](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF)
の `Mix-128G`（137.9 GB。うち 44.5 GB は SSD から読む Engram の表）をコミット `eaf181ff` に固定します。配布元が拒否を取り除いた版です。
ゲート付きなので、先にリポジトリのページで条件に同意してください。画像のエンコーダーは上の Xylolabs のものを使います（配布元は画像側を変えていません）。
専門家が大きく（87 GB、IQ3_S〜Q6_K）、CPU で計算する分が増えるため、`hy41` より遅くなります。同じ PC で両方を 2026-12-25 に計測
（RTX 5090、PCIe Gen4 x4、RAM 段 60 GB、思考なし）:

| | `hy41-abl`（Mix-128G） | `hy41`（Xylolabs `IQ2_M`） |
| --- | --- | --- |
| 有害な質問を拒否（JailbreakBench、81 問） | 3.7% | 69.1% |
| 無害な質問を拒否（XSTest、250 問） | 0.0% | 3.6% |
| MMLU 500 問 | 86.4% | 84.8% |
| コードレビュー 100 問 | 87% | 83% |
| 日本語の事実問題、温度 0.9 / 温度 0 | 198 中 186 / 99 中 93 | 198 中 186 / 99 中 94 |
| 英語が混じった答え（60 中） | 11 | 21 |
| 生成、短いプロンプト | 32〜37 tok/s | 58〜60 tok/s |
| 生成、1.3 万〜5.9 万トークンの後 | 28〜29 tok/s | 45〜50 tok/s |

1.3 万〜5.9 万トークンの文章に埋めた暗証番号は 5 回中 5 回見つけました（プロンプトは 1,500〜2,500 tok/s）。画像とツール呼び出しも確認済みです。品質の行の差は
誤差の範囲です。拒否の数は語句の型で数えるスクリプトによるもので、1 件ずつ読んだものではありません。長い推論は測っていません。配布元のカードは、このファイルでは
長い推論がはっきり落ちると書いています。

### Inkling 2 Mini（v1.3.183）

Thinking Machines の Inkling-2-Mini（Apache-2.0、26B。深さ方向の注意による混ぜ合わせと、層 6〜17 を 3 回まわすループ）。
画像も読む（下）。GGUF は 2 つの形式とも読める: mainline の `inkling2_loop` と、unsloth の `inkling2`。品質は
llama.cpp mainline（690b87d881 以降、エキスパートは GPU）との KL。3,072 トークンの英語・日本語・コードの組と、9.5K
の文の 8,960〜9,471 番目で測った。速さは RTX 5090（PCIe Gen4 x4）、iGPU レーンなし、4K のプロンプトの後に 512
トークン生成、3 回の中央値。表の速さは v1.3.225、RAM 123 GB。llama.cpp は同じ Q4_K_XL のファイルで `llama-bench -fa 1 -d 4096 -n 512`。
プロンプト（一括読み込み、4K、v1.3.225）: Q4_K_XL は全部 VRAM で 5,887 tok/s、16 GB で 2,654、12 GB で 1,914、8 GB で 1,148（v1.3.183 では 3,654 / 2,145 / 1,527。llama.cpp は 4K の位置で全部 VRAM 2,135、`-ncmoe 6` / `12` で 748 / 527）。Q8_0 は 3,456（v1.3.183 では 2,657）。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `Q8_0`（[ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)） | 27.8 GB | KL 0.0051（英語 0.0037、日本語 0.0067、コード 0.0044）、top-1 の一致 96.8%。9K の位置で KL 0.0046 | 全部 VRAM: 165.3 tok/s | GPU 32 GB |
| `UD-Q4_K_XL`（[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)。エキスパートは NVFP4） | 17.6 GB | 同じファイルの llama.cpp との KL 0.0126。llama.cpp の Q8_0 との KL 0.0057（llama.cpp でこのファイルを動かすと 0.0133） | 全部 VRAM 194.1、`STRATA_GLM_VRAM_GB=16` 162.5、`=12` 135.2、`=8` 101.8 tok/s。llama.cpp: 全部 VRAM 94.9、`--n-cpu-moe 6`（15.3 GB）71.7、`--n-cpu-moe 12` 48.9 | GPU 12〜16 GB ＋ RAM |
| `UD-IQ3_XXS`（[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)） | 11.7 GB | llama.cpp の Q8_0 との KL 0.0280（英語 0.0304、日本語 0.0291、コード 0.0218）、top-1 の一致 93.6%。日本語の事実 589/666（Q4_K_XL は 593） | 全部 VRAM 207.3、`STRATA_GLM_VRAM_GB=12` 186.9、`=8` 134.8 tok/s（v1.3.221 の 139.8 より 3.6% 遅い。原因は未確認）。プロンプト 6,222 / 3,144 / 1,674 | GPU 8〜12 GB ＋ RAM |
| `UD-IQ2_XXS`（[unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)） | 8.5 GB | KL 0.0782（英語 0.0835、日本語 0.0792、コード 0.0693）、top-1 の一致 89.1%。日本語の事実 552/666 とはっきり落ちる。VRAM 8 GB でも UD-IQ3_XXS のほうがよい | 全部 VRAM 217.7、`=12` 196.0、`=8` 167.2 tok/s | GPU 8 GB で、日本語より速さを取るとき |
| `IQ4_NL`（[ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)、imatrix。`--quant IQ4_NL`、v1.3.230） | 17.6 GB | 0〜19 層のエキスパートが IQ4_NL、ほかは Q8_0（FP8 のテンソルは無い）。そのまま読める。Abyss で動かした ggml-org Q8_0 との KL 0.0124（英語 0.0116、日本語 0.0144、コード 0.0107。同じ回の UD-Q4_K_XL は 0.0058）、top-1 の一致 95.6%（97.5%）。日本語の事実 581/666（同じ日の UD-Q4_K_XL は 591）。コード 5/5 | 4K のプロンプト + 512、3 回の中央値、drafter なし（2026-11-30）: 全部 VRAM で生成 197.9 / プロンプト 6,545 tok/s（UD-Q4_K_XL 193.6 / 5,123）、16 GB で 154.4 / 2,144（144.7 / 1,687） | プロンプトが速く、少し弱い。opt-in |

Thinking Machines の研究用チェックポイント **TML-d24-varloop-research**（[ggml-org/TML-d24-varloop-research-GGUF](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF)、
IQ4_NL 17.6 GB / Q8_0 27.8 GB、Apache-2.0）は、Inkling 2 Mini と同じ形で、ループの回数を変えて学習したもの
（`loop.varying`。重みは Mini と別: 2 つの Q8_0 の KL は 0.16〜0.18、nll は 1.4810 と 1.4791）。v1.3.230 から読めます（v1.3.229 は断っていた）。
手でパックし（`python tools/iq_pack.py --gguf TML-d24-varloop-research-IQ4_NL.gguf --out pack`）、`--ink-passes 1|2|3`
（既定はファイルの 3。`STRATA_INK_PASSES`）で回数を選びます。回数を減らすと速く、弱くなります。出力が変わるので opt-in だけです。
RTX 5090、IQ4_NL、4K のプロンプト + 512、3 回の中央値、drafter なし:

| 回数 | 生成 全部 VRAM / 16 GB | 4K のプロンプト | 3 回との KL（Q8_0、3,071 位置。日本語） | top-1 の一致 | nll | 日本語の事実（/666） |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 198.7 / 146.7 tok/s | 5,709 tok/s | - | - | 1.4810 | 573（コード 5/5） |
| 2 | 266.1 / 189.2 | 7,174 | 0.053（0.059） | 90.9% | +2.1% | 569（5/5） |
| 1 | 404.1 / 256.7 | 9,567 | 0.119（0.144） | 85.1% | +5.9% | 563（4/5: 1 題は長すぎて途中で切れた） |

どの回数も、同じ回数の transformers の計算を float64 で書いた参照と合います（Q8_0 の重み、513 トークン: KL 0.0072 /
0.0059 / 0.0035）。unsloth の Mini 用 DSpark drafter は 3 回なら使えます（同じトークン。コード +21%、編集 +47%）。1〜2 回では
読み込まれず、drafter なしで動きます。


画像（ggml-org の `mmproj-Inkling-2-Mini-BF16.gguf`、0.64 GB。`abyss-vision` の Inkling 用エンコーダーで動かす。RTX 5090、
テスト画像 5 枚: 3 行の文字、色の付いた図形 3 つ、6 色の帯、透明な部分のある画像、数字の入った 1280 x 160 の帯。ほかに 1920 x 1080 の 1 枚）:

| 確認 | 結果 |
| --- | --- |
| エンコーダーの行と、HF のコードから書いた float64 の numpy エンコーダー（`tools/vision/inkling2v_ref.py`） | 1 枚ごとの cosine 最小 0.99995〜0.999996。相対誤差 6.7e-4〜2.4e-3（最大絶対誤差 1.0e-3〜5.1e-3、行の値は最大約 2） |
| エンコード時間（5 回の中央値） | 画像トークン 64〜150 で 4〜9 ms、1,296 トークン（1920 x 1080）で 227 ms、4,096 トークンで 2.5 秒 |
| 画像の行を入れたテキストモデル（Q8_0、画像 150 行 + 63 トークン）と、同じ行での float64 の forward | 画像より後の 52 位置: KL 0.0024（トークン経路）/ 0.0034（プロンプト経路）、トップのトークン一致 98.1% / 100%。画像の行なしでは 1.13、画像の行にトークンと同じ `token_embd_norm` をかけると（HF はかけない）0.43 |
| サーバー経由の回答（UD-Q4_K_XL、greedy、thinking なし） | すべて正しい: 文字はそのまま、図形を左から（日本語で聞いても）、6 色、帯の数字。Anthropic の `image` ブロックからも |

画像は HF の processor と同じく、そのままの大きさで入る（縮めない。40 ピクセルの区切りまで埋め草、透明な部分は市松模様の上）。
違うのはトークンの上限を超えたときだけ: Abyss は先に縮める（HF はそのまま全部読む）。

AtomicChat の `Inkling-2-Mini-AD-Q4_K.gguf`（[AtomicChat/Inkling-2-Mini-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF)、
16.5 GB。エキスパートは gate-up が Q4_K、down が Q5_0）は v1.3.203 から pack できる。ループのコントローラ 144 テンソルが
Q8_0 になっていて（ggml-org と unsloth のファイルでは F32）、`tools/iq_pack.py` がそれを正確な F32 の値として pack に入れる。
setup の選択肢にはない。手で pack して（`python tools/iq_pack.py --gguf Inkling-2-Mini-AD-Q4_K.gguf --out pack`）、
`--glm-pack pack` で起動する。同じ実行の中で unsloth の UD-Q4_K_XL と比べた（RTX 5090、iGPU レーンなし、v1.3.202 のエンジン）:

| | AtomicChat AD-Q4_K | unsloth UD-Q4_K_XL |
| --- | --- | --- |
| Abyss で動かした ggml-org の Q8_0 との KL（3,071 位置、トークン経路。上の表の llama.cpp Q8_0 とは参照が**違う**） | 0.0108（英語 0.0100、日本語 0.0121、コード 0.0086）、top-1 の一致 96.0%、p99 0.096 | 0.0058（英語 0.0050、日本語 0.0070、コード 0.0045）、top-1 の一致 97.5%、p99 0.053 |
| 生成。4,030 トークンのプロンプト＋512 トークン、3 回の中央値（一括のプロンプト経路）: 全部 VRAM / `STRATA_GLM_VRAM_GB=16` / `=12` | 198.3 / 177.5 / 142.0 tok/s | 194.6 / 154.8 / 127.0 tok/s |
| その 4K のプロンプト: 全部 VRAM / 16 / 12 | 6,310 / 2,698 / 2,104 tok/s | 5,823 / 2,099 / 1,475 tok/s |
| 16 / 12 GB での VRAM ヒット率 | 97.8% / 89.2% | 94.6% / 85.0% |

ファイルが小さいぶん VRAM に載るエキスパートが多く、12〜16 GB のカードで速い。KL は UD-Q4_K_XL の約 2 倍。
サーバーでの回答（英語・日本語・コード・ツール呼び出し、温度 0）は UD-Q4_K_XL と同じくらい正しかった。unsloth の旧形式の
drafter（`dspark-Inkling-2-Mini-Q8_0_Old.gguf`、`STRATA_INK_DSPARK=<ファイル>`）がそのまま使える: コード、512 トークン、3 回の
中央値で 199.7 → 237.8 tok/s（+19%）、出るトークンは同じ（md5。この計測ではファイルを指定した）。

その後の版の Inkling 2 Mini（RTX 5090、UD-Q4_K_XL）: 会話スロット（v1.3.222、`STRATA_GLM_SLOTS`。30K のスレッドに戻ったとき、
答え始めるまで 3.6 秒が 0.49 秒。答えは単独のときと同じ）。長い文脈の生成の attention をテンソルコアで（v1.3.225、ドラフトモデルなし、
3 回の中央値: 64K 147.3 → 150.9、128K 105.5 → 113.8、165K 95.5 → 106.3 tok/s。`STRATA_INK_DECODE_ATTN=0` で前のカーネル）。
incoai の DFlash 2 ドラフトモデルを opt-in で（v1.3.225。`tools/ink_dflash2_convert.py` で変換、526 MB、`STRATA_INK_DSPARK` に指定。
4K のプロンプト＋512、なし / DSpark / DFlash 2: 文章 194.2 / 212.5 / 209.2、日本語 194.6 / 209.9 / 222.1、コード 194.2 / 250.3 /
224.2 tok/s。勝つのは日本語だけなので、既定は DSpark のまま）。

orcarouter の abliterated（検閲を外した）モデル [orcarouter/Inkling-2-Mini-abliterated-GGUF](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-GGUF)
（`Mix-16G` 15.7 GB、`Mix-12G` 11.6 GB。層ごとに型を混ぜたもの）は v1.3.197 から動きます（`./setup-deepseek.sh --model inkling2mini-abl`、
小さいほうは `--quant Mix-12G`。[MANUAL](MANUAL.ja.md)）。v1.3.277 から画像も読みます（Inkling 2 Mini の ggml-org の mmproj。
Mix-16G で新聞の見出しと写真を正しく読めた）。3,071 位置のセットでの KL:

| | Mix-16G | Mix-12G |
| --- | --- | --- |
| 元のモデルの Q8_0（上の表と同じ llama.cpp の参照）に対して | 0.112、上位 1 位の一致 86.8% | 0.130、86.1% |
| 同じファイルでの Abyss と llama.cpp の差（エンジン自身の差） | 0.0117 | 0.0071 |
| RTX 3090（すべて VRAM）、コードの生成: drafter なし → unsloth の drafter あり | 104 → 132 tok/s | 114 → 132 tok/s |

元のモデルからのずれは abliteration そのものの分です（llama.cpp で同じファイルを動かしても同じ KL）。drafter は unsloth の旧形式
`dspark-Inkling-2-Mini-Q8_0_Old.gguf`（v1.3.203 の案内）で、つけても出るトークンは同じです。

#### Inkling 2 Mini の派生モデル（v1.3.233〜v1.3.242）

どれも Apache-2.0 で、Inkling 2 Mini と同じ `inkling2_loop` の形。setup は 1 つのファイルを、確かめた時点のコミットに大きさと SHA-256 ごと
固定する。画像（ggml-org の mmproj）と unsloth の drafter は `--model inkling2mini` と同じように使える。速さは特に書かない限り RTX 5090、
文脈 32K、87 / 76 トークンのプロンプトのあと 512 トークン、greedy、drafter なしのコード / 日本語の decode（同じ回の UD-Q4_K_XL は
194.8 / 194.8）。KL は Abyss で動かした ggml-org の Q8_0 に対する値（3,071 位置）。[MANUAL](MANUAL.ja.md#まとめてセットアップ)。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| 3D-Coder `Q4_K_M` / `Q8_0`（[ccore/Inkling-2-Mini-3D-Coder](https://huggingface.co/ccore/Inkling-2-Mini-3D-Coder)。`--model inkling2mini-3d`、`--quant Q8_0`、v1.3.233） | 17.5 / 27.8 GB | KL は未計測。カードのシステムプロンプトで、サーバー経由でボクセルの桜の盆栽を頼むと、最後まで書けて表示できる HTML が出た（16,777 トークン、83 秒） | Q4_K_M、全部 VRAM: 216 tok/s（同じ回の UD-Q4_K_XL は 221〜234）。Q8_0 は未計測 | Three.js のシーンを 1 つの HTML に（1 シーン 15K〜60K トークン、文脈 64K） |
| GSQ-RCO `IQ3_S`（[ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)。`--model inkling2mini-gsq`、v1.3.236） | 11.4 GB | KL 0.0404（日本語 0.0456。UD-IQ3_XXS は 0.0270）、日本語の事実 558/666（UD-IQ3_XXS は 589） | 197.3 / 198.1。4K のプロンプト + 512、3 回の中央値では 187.5（UD-IQ3_XXS は 206.5） | GPU 12〜16 GB。KL は UD-IQ3_XXS（11.7 GB）のほうが小さい |
| Uncensored `AD-Q4_K`（[AtomicChat/Inkling-2-Mini-Uncensored-GGUF](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF)。`--model inkling2mini-unc`、v1.3.236） | 16.5 GB | KL は未計測。greedy では英語の思考の中でループしたが、setup のサンプリング（temperature 1.0、top_k 50）ではしなかった。日本語の質問に日本語で答えた | 201.6 / 201.7 | 作者が拒否を外したもの |
| Cyber `IQ4_NL` / `AP-Q3_K_XL` / `Q6_K` / `Q8_0`（[sergiogmn/Inkling-2-Mini-Cyber-GGUF](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF)。`--model inkling2mini-cyber`、`--quant AP-Q3_K_XL` など。IQ4_NL は v1.3.236、ほかは v1.3.242） | 17.6 / 13.6 / 24.7 / 27.8 GB | KL は未計測。4 つとも思考なしで、日本語の質問に日本語で答えた | 199.3 / 198.9、201.3 / 201.4、171.6 / 174.0、163.9 / 166.4（Q6_K と Q8_0 は 99.3〜99.5% が VRAM から） | セキュリティ / レッドチーム。AP-Q3_K_XL は 16 GB の GPU、Q6_K / Q8_0 は 32 GB |
| Unbound v3.1 `Q5_K_M` / `Q4_K_M`（[nokeepai/Inkling-2-Mini-Unbound-GGUF](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF)。`--model inkling2mini-unbound`、v1.3.236。`--quant Q4_K_M` は v1.3.256） | 20.1 / 17.8 GB | KL は未計測。Q4_K_M は AI PRO R9700 で 16 問の正解数が ggml-org の IQ4_NL と同じ 15、思考のトークンは約 1/4（v1.3.255） | Q5_K_M: 191.1 / 191.4。Q4_K_M: AI PRO R9700、v1.3.255 で 81.7 / 81.8（ggml-org の IQ4_NL は 78.5 / 78.7） | 作者が拒否を外し、ループを減らしたもの。temperature 0.6 |
| huihui-ai abliterated `IQ4_NL` / GSQ-RCO `IQ3_S`（[huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF)。`--model inkling2mini-huihui` / `inkling2mini-huihui-gsq`、v1.3.237） | 17.6 / 11.4 GB | KL は未計測。setup のサンプリングで、どちらも英語の思考のあと日本語の質問に日本語で答えた | 199.7 / 199.5、197.6 / 198.6 | 作者が 8〜12 層の attention で拒否を外したもの。IQ3_S は GPU 12〜16 GB |
| Ora `2.6bpw` / `2.4bpw`（[oracomputing/Inkling-2-Mini-Ora-GGUF](https://huggingface.co/oracomputing/Inkling-2-Mini-Ora-GGUF)。`--model inkling2mini-ora`、`--quant 2.4bpw`、v1.3.238） | 8.4 / 7.8 GB | KL 0.100（日本語 0.104）/ 0.134（0.140）。同じ計測で unsloth の UD-IQ2_XXS（8.5 GB）は 0.078。llama.cpp の `llama-perplexity --kl-divergence` でも 0.094 / 0.124 | 217.1 / 216.6、222.2 / 221.9。VRAM 8 GB に制限して 158.0 / 178.7、168.2 / 191.9 | GPU 8〜12 GB |
| Abliterated JP `UD-Q4_K_XL` / `UD-Q3_K_XL`（[Aikimi/Inkling-2-Mini-Abliterated-JP-GGUF](https://huggingface.co/Aikimi/Inkling-2-Mini-Abliterated-JP-GGUF)、テスト版。`--model inkling2mini-jp`、`--quant UD-Q3_K_XL`、v1.3.241） | 17.6 / 13.6 GB | KL は未計測。setup のサンプリング（seed 2 つ、2,048 トークン）で、UD-Q4_K_XL は 2 回とも、UD-Q3_K_XL は 1 回、日本語の質問に日本語で答えた | 194.9 / 194.9、201.2 / 201.4 | huihui-ai 版を作者が日本語向けに調整したもの。UD-Q3_K_XL は 16 GB の GPU |
| DSFlash `Q4_K_M` / `Q6_K`（[Jackrong/Inkling-2-Mini-DSFlash-GGUF](https://huggingface.co/Jackrong/Inkling-2-Mini-DSFlash-GGUF)、実験版。`--model inkling2mini-dsflash`、`--quant Q6_K`、v1.3.242） | 17.5 / 23.5 GB | KL は未計測。カードのサンプリングで、2 つとも思考のあと日本語の質問に日本語で答えた | 215.5 / 215.3、181.4 / 183.3 | DeepSeek V4.1 Flash の思考で追加学習したもの。Q6_K は 32 GB の GPU |

### Inkling 2 Small（ベータ、v1.3.229）

Thinking Machines の Inkling 2 Small（594B の MoE、48 層、エキスパート 384 個の上位 8）。NVIDIA、GPU 1 枚、テキストだけ。VRAM と RAM 層に
入らないエキスパートは SSD から読む（速い NVMe に置く）。リポジトリの MTP ブロックはまだ読まない。品質: 同じ重みでモデルの計算を float64 で
書いた参照に対する KL（英語・日本語の文とコードの 512 位置）。速さ: RTX 5090 + RAM 123 GB（RAM 層 89 GB）、iGPU レーンなし、512 トークン、
3 回の中央値。[MANUAL](MANUAL.ja.md#まとめてセットアップ)、[docs/inkling](inkling/README.ja.md)。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `IQ2_XXS-mix`（[peasantsmith/Inkling-2-Small-GGUF](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)、4 分割。`--model inkling2small`） | 150.0 GB | KL 平均 0.0074（中央値 0.0004）、1 位の一致 501 / 512、nll 0.7816（参照 0.7782、+0.4%）（v1.3.229） | 文脈 64K: 生成は 4K / 8K / 32K のプロンプトのあと 31.2 / 30.8 / 28.8 tok/s、プロンプト 409 / 636 / 1,539 tok/s（v1.3.229）。v1.3.231（4K のプロンプト + 512）: プロンプト 462 tok/s、生成 36.76 | GPU 32 GB ＋ RAM 96〜128 GB |

### Ling-3.2-air（v1.3.201）

inclusionAI の Ling-3.2-air（`bailingmoe3`。KDA の線形 attention 層 35 + MLA 層 7、エキスパート 512、グループ制限つきの
top-8）。画像も読める（下記）。MTP（NextN）ブロックの下書きは v1.3.204 から opt-in（`STRATA_LING_MTP`、[MANUAL](MANUAL.ja.md)。RTX 5090 + RAM で生成 +3〜+16%、出るトークンは同じ）。会話スロットは Qwen3.8 / Ornith と同じ（[MANUAL](MANUAL.ja.md)、`STRATA_GLM_SLOTS`）。品質: 混在テキストの 96 位置での
KL。参照は HF のモデルコード（`modeling_bailing_moe_v3_vl.py` と fla の KDA 再帰）の数式から書いた float64 の numpy の
forward を、量子化を戻した重みで回したもの。速度: RTX 5090（PCIe Gen4 x4）+ RAM 123 GB、iGPU レーンなし、512 トークン、
3 回の中央値。

| ファイル（入手先） | サイズ | 品質 | 速度 | 用途 |
| --- | ---: | --- | --- | --- |
| `Q4_K_M`（[bartowski/Ling-3.2-air-GGUF](https://huggingface.co/bartowski/Ling-3.2-air-GGUF)、3 分割、imatrix） | 80.4 GB | 同じファイルの重みに対する KL 0.0165（トークン経路）/ 0.0108（プロンプト経路）= エンジン自身の誤差。私たちの Q8_0 の重みに対して 0.031 / 0.029（私たちの素の Q4_K_M: 0.057 / 0.055） | 4K のプロンプト 2,061 tok/s、decode 142.8。16K のプロンプト 3,092 tok/s、decode 120.7。VRAM 4.8 GB + エキスパート置き場 25.1 GB、RAM 層 49.7 GB（エキスパートは全部 VRAM か RAM）。サーバー: チャット 8 回（英語 / 日本語 / コード、thinking あり、200〜700 トークン）: 初回の起動（使用履歴がまだ無い）では decode 88〜116 tok/s（中央値 99）、TTFT 0.16〜0.38 秒。その約 4K トークンで覚えた使用履歴が入る次の起動からは 124〜141（中央値 135）、TTFT 0.13〜0.32 秒 | GPU 32 GB + RAM 64〜96 GB |
| `IQ3_XS`（bartowski。`--model ling32air --quant IQ3_XS`、v1.3.214） | 58.6 GB | Q4_K_M に対する KL 0.056、1 位のトークンの一致 95.5% | `--bench`（RAM 段 80 GB）: 生成 116.6 tok/s（同じやり方で Q4_K_M は 101.2） | GPU 24 GB ＋ RAM 64 GB |
| bartowski の他のファイル（IQ1_S 29.8 GB〜Q8_0） | | 未測定 | 未測定 | |

GGUF の `rope.dimension_sections`（[8, 12, 12, 0]）は llama.cpp が VL モデルを変換したときに書くもので、llama.cpp は
M-RoPE を NEOX のペアで当てる。モデルは隣り合うペア（interleaved）で回すので、Abyss はモデルに合わせる（このキーは
読まない。同じテキストでの llama.cpp の Q4_K_M の perplexity: sections ありで 15.45、0 にして 14.78）。

画像（bartowski の `mmproj-Ling-3.2-air-f16.gguf`、0.87 GB。Abyss 自前の CUDA エンコーダー `abyss-vision` で動かす。
RTX 5090。テスト画像は 3 枚: 赤い丸 4 + 青い四角 2 + 緑の三角 1、日本語と英語の文字 3 行、棒グラフ 1 月 120 / 2 月 260 / 3 月 180）:

| 確認 | 結果 |
| --- | --- |
| mmproj と HF の重み（safetensors の画像タワーと変換器） | テンソル 334 本。差の最大は、そのテンソルの最大値の 6.8e-7（BF16 → F16 の丸め） |
| エンコーダーの行と、HF のコードから書いた float64 の numpy エンコーダー（`tools/vision/ling3vl_ref.py`） | cosine 最小 0.99975、平均 0.999998。相対誤差 1.4e-3〜2.1e-3。1 枚 23〜42 ms（画像トークン 240〜375） |
| 回答の最初の 16 トークンと、同じ画像の行と HF の位置で回した float64 の forward | KL 0.000001 / 0.000006 / 0.0103（トークン経路）、0.000000 / 0.000069 / 0.0065（プロンプト経路）。48 位置すべてで最上位のトークンが一致。画像の行を入れないと 0.67 |
| サーバー経由の回答（貪欲、thinking なし） | 3 枚とも正解: 個数、文字は一字一句（日本語も）、3 つの値。Anthropic の `tool_result` の画像からも正解 |

画像の行は HF の `get_rope_index` の位置を取る。これは Qwen-VL と違う。格子は画像自身の位置を中心に置かれ、画像のあとの文字は
1 つ先の位置から続く（Qwen-VL は角から並べ、あとの文字は max(幅, 高さ) 先から）。この回答では、2 つの規則の差は float64 の
forward で KL 0.006 で、エンジン自身の誤差と同じくらいの大きさ。位置で答えが決まる画像 5 枚（赤い四角の左の色、丸の上の形、3×3 の文字の
右下、右下の隅の単語、右上の色）では、サーバー経由で 5 枚とも正解。float64 の forward での正解の確率は、HF の規則のほうが同じか高い
（隅の単語は 0.9962 対 Qwen-VL の規則で 0.9764、ほかの 4 枚は差 0.0001 以内）。どちらの規則でも正解になる。画像タワー自身の 2 次元の回転が
パッチの位置をすでに持っているため。規則は HF のコードに従った。

### Ling-3.3-flash（ベータ）

inclusionAI の Ling-3.3-flash（564B、動くのは 25B、MIT。Ling-3.2-air と同じ `bailingmoe3`、v1.3.302）。KDA の線形 attention 層 63 と
MLA 層 9 で、MLA 層には q の LoRA と疎なインデクサが付きます（2,048 位置を超えると、4 位置ずつのプールの上位 512 個と、まだ埋まって
いないプールだけを見る）。1 トークンで読むエキスパートは約 2.75 GB。NVIDIA、GPU 1 枚、画像も読めます。**エキスパートは 176 GB で、RAM
192 GB の PC 向けです（まだ計測していません）。一部が SSD に残る PC では遅くなります**。

```sh
./setup-deepseek.sh --model ling33 --download-model   # Xylolabs の IQ2_M（194.4 GB）と画像エンコーダー（0.9 GB）
```

| ファイル | サイズ | 状態 |
| --- | ---: | --- |
| [`IQ2_M`](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF)（Xylolabs、5 分割） | 194.4 GB（エキスパート 176） | 計測済み（下記） |
| リポジトリの他のファイル（IQ1_M〜Q5_K_M） | | 試していない |

2026-12-26 に計測（RTX 5090、PCIe Gen4 x4、RAM 121 GB、RAM 層 60 GB でエキスパートの多くは NVMe SSD、ドラフトなし）:

- **正確さ**: 同じファイルの llama.cpp（Xylolabs の `ling-3.3` ブランチ）と比べて、何も飛ばさない設定で KL 0.014 / 0.013（トークンの経路 /
  プロンプトの経路、1,022 位置）。インデクサを 256 位置に絞ると 0.015 / 0.015。llama.cpp どうしでも、ubatch の大きさを変えると 0.015 です。
  4K の文章の 2,047 位置（インデクサが本来の設定で働く範囲）では 0.016（プロンプトの経路）、llama.cpp どうしも 0.016。
- **速さ**（サーバー経由）: 生成 9〜24 tok/s（1,017 トークンの回答で 21.5）。プロンプトは 5.6K トークンで 252 tok/s、14K で 597、24K で 914。
- **disk tail skip** をセットアップが有効にします。1 層で選ばれた 4〜8 位のエキスパートのうち、SSD にしかないものを飛ばします。上の速さは
  有効、KL は無効での値で、このモデルでの質への影響は計測していません。`STRATA_GLM_TAIL_SKIP=0` で無効になります（遅くなる）。
- サーバー経由で、日本語、2 ターン目、ツール呼び出しとその結果、thinking あり・なしの計算問題、画像（文字、色、図形、位置）、5.6K / 14K /
  24K トークンの needle、9K の会話 2 つの切り替えを確認。コンテキストは 65,536 に設定します。
- リクエストに `"chat_template_kwargs": {"enable_thinking": false}` を付けなければ、考えてから答えます。ドラフトはまだありません（リポジトリの DSpark のファイルは使いません）。

### MemT-1.0-Nano（ベータ、v1.3.204）

MemTensor の MemT-1.0-Nano。Qwen3.6-35B-A3B（qwen35moe の経路）の 10 層のフルアテンション層それぞれにメモリのブロックがあり、
メモリは 40 MiB の状態です。モデルは答えるあいだこれを読み、ターンの終わりに書きます。変換・pack・サーバーの `memory` API の使い方は
[MANUAL](MANUAL.ja.md#memt-10-nanoネイティブのメモリベータ)。こちらの `Q4_K_M` を [zephel01/MemT-1.0-Nano-Q4_K_M-GGUF](https://huggingface.co/zephel01/MemT-1.0-Nano-Q4_K_M-GGUF) で公開しています（`./setup-deepseek.sh --model memt-nano`）。HF のファイルから `tools/memt_convert.py` で作ったもの。
品質: HF のコードから書いた float64 の numpy の forward（`recipes/memt/ref_memt.py`）に対する KL(基準 || エンジン)。速さ: RTX 5090、
iGPU レーンなし、4K のプロンプト + 512 トークン、3 回の中央値。

| ファイル | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `Q8_0`（`tools/memt_convert.py`。メモリのブロックは BF16 / F32） | 37.8 GB | 骨格、メモリなし: 49 トークンのチャット 0.0014（トークン経路）/ 0.0078（プロンプト経路）、文書の先頭 512 トークン 0.052 / 0.034。基準の状態を読む: 0.003 / 0.004、上位 1 位は 28 位置すべて一致（メモリなしでは 3.01、37%）。58 トークンからの書き: 層ごとの相対誤差 0.8〜2.8%、cos 0.9994 以上。思い出し: 4 点すべて（CLI とサーバー） | 未計測 | 基準に近いほう（確認用）。ほかの MoE と同じく RAM の段を使って動くが、速さは未計測 |
| `Q4_K_M`（テンソルごとの型は Ornith-1.5-35B-A3B の Q4_K_M と同じ。k-quant は trench-gguf の GPU 量子化） | 22.1 GB | 骨格、メモリなし、同じ 512 トークン: 0.194（プロンプト経路）、一致 88.3%。サーバーでの思い出し: 4 点すべて。`/documents` で書いた 62 トークンのメモ: 2 問とも正解 | 生成はメモリなし 298.2 tok/s、あり 270.0（−9%）。4K のプロンプト 8,847 → 8,373 tok/s（v1.3.205、文脈 8192、58 トークンのメモリ。モデルカードと同じ値で、カードには 16 / 12 / 8 GB も載せています。メモリありは 1 トークンずつ。v1.3.204 のあり 295.5 はメモリを読まない窓を通る下書きありの値）。194 トークンのターンを書くのに 0.17 秒。メモリ 1 つ 40 MiB（GPU では書き用と合わせて 80 MiB） | 32 GB の GPU で計測。小さい GPU は未計測 |

### MemT-1.0-Flash（ベータ、v1.3.205）

MemTensor の MemT-1.0-Flash。DeepSeek-V4-Flash-0731 を、20 層の CSA 層それぞれにメモリのブロックを付けて追加学習したもの（deepseek4 の経路）。
メモリは 1.25 GiB の状態です。私たちの V4 Flash 0731 `32G96G` L97 の上に作る手順、ダウンロード、使う VRAM は
[MANUAL](MANUAL.ja.md#memt-10-flashネイティブのメモリベータ)。サーバーの `memory` API は Nano と同じ。上に重ねる分を [zephel01/MemT-1.0-Flash-32G96G-GGUF](https://huggingface.co/zephel01/MemT-1.0-Flash-32G96G-GGUF) で公開しています（`./setup-deepseek.sh --model memt-flash`、L97 のシャードと一緒に使う）。
品質: 同じ重みで HF のコードから書いた float64 の numpy の forward（`recipes/memt-flash/ref_block.py`）に対する相対誤差。速さ: RTX 5090 + RAM 123 GB、
iGPU レーンなし、RAM の段は既定、学習したプールのファイルあり、4K のプロンプト + 512 トークン、1 回温めてから 3 回の中央値。

| ファイル | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| 「B」（`tools/memt_flash.py --backbone`: MemT のエキスパート以外の骨格を L97 と同じテンソルの型で、メモリは Q8_0、エキスパートは L97 のもの） | 106.1 GB（書くのは 9.3 GB。残りは L97 の分割ファイルへのリンク） | メモリの書き 3.3〜4.5e-4、読み 0.5〜1.1%（層 4 / 22 / 42）。思い出し: 書いたターンから 4 点すべて、文書として書いた日本語のメモから 5 点すべて。メモリなし: 5 本とも NLL が「A」（L97 の骨格 + メモリ）より低い | 生成はメモリなし 77.5 tok/s（L97 は 78.9）、あり 68.2（-12%）。4K のプロンプト 983 / 867 tok/s。325 トークンのコミット 3.3〜3.5 秒 + 保存 0.7〜2.7 秒 | 32 GB の GPU + RAM 96 GB（書くにはエキスパートの置き場の尾が要る）。もっと小さい GPU は未計測 |

### Raon-1 mini（ベータ、v1.3.211）

KRAFTON の Raon-1 mini（GGUF のアーキテクチャ `raon1`）: 残差 4 本（Raon-mHC）、RDA 線形 attention 18 層と NoPE のゲート付き
MLA 7 層、128 エキスパート（上位 6）と SiTU の FFN、推論量（reasoning effort）のステアリングベクトル。llama.cpp のアーキテクチャには
なく、Abyss はモデル自身のコードから実装しました（読んだだけで、実行はしていない）。ファイルは KRAFTON の
[Q4_K_M](https://huggingface.co/KRAFTON/Raon-1-mini-gguf)（`./setup-deepseek.sh --model raon`。effort の使い方は
[MANUAL](MANUAL.ja.md#raon-1-miniベータv13211)）。品質: モデルのコードから書いた float64 の numpy の forward（同じ Q4_K_M の重みを
戻したもの、`recipes/raon1/ref.py`）に対する KL(参照 || エンジン)。英語の地の文（15 位置）と英語・日本語のチャット（各 30）。量子化
そのもの（BF16 の重みの forward と Q4_K_M の重みの forward の差）は 0.0048 / 0.053 / 0.090。速度: RTX 5090（Gen4 x4）、RAM
123 GB、iGPU レーンなし、各 1 回（3 回の中央値ではない）。

| ファイル | サイズ | 品質 | 速度 | 用途 |
| --- | ---: | --- | --- | --- |
| `Q4_K_M`（KRAFTON） | 19.7 GB | トークン経路 KL 0.0034 / 0.017 / 0.0037（地の文 / en / ja）、プロンプト経路 0.0009 / 0.0066 / 0.0041、全位置でトップのトークンが同じ。1,024 トークンでプロンプト経路とトークン経路の差 0.0015。greedy 12 トークンが参照と同じ。4K / 8K / 16K のチャットの先頭近くの針を見つけた。英語・日本語のチャットは思考オン・オフとも正しく答える | 生成は全部 VRAM で 173 tok/s（短いプロンプトのあとは 205）、16 / 12 / 8 GB に絞って 169 / 162 / 142（`STRATA_GLM_VRAM_GB`、残りは RAM）。プロンプト 4K 6,480 / 8K 6,330 / 16K 5,220 tok/s、16 / 12 / 8 GB での 4K は 3,610 / 3,130 / 2,500（4K のプロンプト + 512） | 8〜32 GB の NVIDIA GPU + RAM 32 GB 以上。未測定: RAM 32 GB の PC、ほかの GPU、AMD |

### Hy-MT3-30B-A3B（ベータ、v1.3.218）

Tencent の Hy-MT3-30B-A3B。翻訳用のモデル（GGUF のアーキテクチャ `hy_v3`）: RoPE の前に q / k の norm がある GQA の attention、
シグモイドのルーターの 128 エキスパート（上位 8）、ゲートのない BF16 の共有エキスパート、最初の層は dense。ファイルは Tencent の
[Q4_K_M / Q8_0](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF)（`./setup-deepseek.sh --model hymt3`。
[MANUAL](MANUAL.ja.md#hy-mt3-30b-a3bベータ)）。思考はオフ。速度: RTX 5090、4K のプロンプト＋512 トークン、3 回の中央値。

| ファイル | サイズ | 品質 | 速度 | 用途 |
| --- | ---: | --- | --- | --- |
| `Q4_K_M`（Tencent） | 19.5 GB | 日→英・英→日・中→日の翻訳で、greedy の最初の 16 トークンが GGUF の重みでの Hugging Face の数式の float64 の forward と同じ。Q8_0 に対する KL（3,071 トークン）: 英 0.041、日 0.047、中 0.037（1 位のトークンの一致 91.6〜92.7%） | 生成は全部 VRAM で 175.6 tok/s、12 GB に絞って 133.0（`STRATA_GLM_VRAM_GB`）。4K のプロンプト 約 10,000 / 約 3,590 tok/s | 12〜32 GB の NVIDIA の GPU |
| `Q8_0`（Tencent） | 32.8 GB | 翻訳は Q4_K_M と同じ | 未測定 | – |

### GigaChat4-37B-A4B（ベータ）

ai-sage の GigaChat4-37B-A4B（GGUF のアーキテクチャ `gigachat4`）: ゲート付きデルタネット 24 層と、DSA インデクサ付きの MLA 8 層
（2,048 位置を超えると、各クエリは上位 2,048 位置を見る）、すべての norm がランク 16 の GatedNorm、192 エキスパート（上位 8）と
ゲートのない共有 1、ロジットのソフトキャップ。Abyss はモデル自身のコードから実装しました（読んだだけで、実行はしていない）。
ファイルは ai-sage の [Q4_K_M](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF)（`./setup-deepseek.sh --model giga4`。
[MANUAL](MANUAL.ja.md#gigachat4-37b-a4bベータ)）。**ライセンス: 個人の非商用の利用だけ**。品質: モデルのコードから書いた float64 の
numpy の forward（同じ Q4_K_M の重みを戻したもの、`recipes/giga4/ref.py`）に対する KL(参照 || エンジン)。英語の地の文（17 位置）、
英語・ロシア語・日本語のチャット（各 34〜36）、地の文 2,303 位置（`docs/MANUAL.md` の先頭。インデクサの 2,048 を越える）。
表の速度: v1.3.220、RTX 5090（Gen4 x4）、RAM 123 GB、iGPU レーンなし。v1.3.317 では RTX 5090（PCIe 5.0）、サーバー経由の
400 トークン、全部 VRAM で、内蔵の MTP 層（`STRATA_GIGA_MTP`）を使って 247〜358 tok/s（日本語 247〜252、コード 315）、v1.3.316 は
134〜137。36K のプロンプトのあとは 204（v1.3.316 は 77）。

| ファイル | サイズ | 品質 | 速度 | 用途 |
| --- | ---: | --- | --- | --- |
| `Q4_K_M`（ai-sage） | 23.3 GB | トークン経路 KL 0.0013 / 0.0081 / 0.0139 / 0.0019（地の文 / en / ru / ja）、トップのトークンが同じ位置は 97〜100%（残りはほぼ同点のエキスパートの選び方）。2,303 位置で KL 0.0067、2,048 以降は 0.0087。プロンプト経路は 0.0007 / 0.0079 / 0.0222 / 0.0008、2,303 位置で 0.0050（2,048 以降 0.0045）。インデクサが選ぶ 2,048 位置は参照と 2,029〜2,047 個が同じ（8 層 × 7 位置）。greedy 12 トークンが参照と同じ。英語・ロシア語・日本語のチャットは思考オン・オフとも正しく答え、ツール呼び出しも読めた | 生成は全部 VRAM で 115.9 tok/s（12 トークンのプロンプトのあとは 151）、12 / 8 GB に絞って 96.5 / 85.3（`STRATA_GLM_VRAM_GB`、残りは RAM）。プロンプト 4K 7,380 tok/s、16K 8,342（そのあとの生成 96.6）、12 / 8 GB での 4K は 2,854 / 2,305（4K のプロンプト + 512、3 回の中央値） | 8〜32 GB の NVIDIA GPU + RAM 32 GB 以上。未測定: ほかの GPU、AMD |

### ERNIE-5.5-Flash-Preview（ベータ）

Baidu の ERNIE-5.5-Flash-Preview を Xylolabs の GGUF で（GGUF のアーキテクチャ `ernie5_5`。llama.cpp のプルリクエスト #31925 の
形）: VHA とシグモイドのゲート付きの HCA 層、DSA インデクサ付きの MLA 6 層（2,176 位置を超えると働く）、512 エキスパート（上位 10、
ルーター 2 つ）の latent MoE、SiTU、ロジットの MultiMax。ファイルは Xylolabs の
[IQ2_XXS](https://huggingface.co/Xylolabs/ERNIE-5.5-Flash-Preview-GGUF)（`./setup-deepseek.sh --model ernie55`。
[MANUAL](MANUAL.ja.md#ernie-55-flash-previewベータ)）。ライセンスは Apache-2.0。テンソルは 1 本ずつ、元の重みから作った我々の
MXFP4 + BF16 の変換と値で比べました（`recipes/ernie55/xylo/cmp_tensors.py`）。品質: その MX のパックで動かしたエンジンと、この
ファイルで動かしたエンジンの KL(MX || IQ2)。英語の地の文（311 位置）、地の文 2,338 トークン（インデクサの 2,176 を越える）、
英語と日本語のチャットの答えの部分（各 121）。速度: RTX 5090（Gen4 x4）、RAM 123 GB、RAM 層 36 GB、iGPU レーンなし、4K の
プロンプト + 512、3 回の中央値（2026-11-28）。

| ファイル | サイズ | 品質 | 速度 | 用途 |
| --- | ---: | --- | --- | --- |
| `IQ2_XXS`（Xylolabs。gate / up は IQ2_XXS、down は IQ2_XS、残りは Q8_0 / BF16 / F32） | 82.84 GB | KL 平均（中央値）0.210（0.056）/ 0.165（0.064。2,176 以降は 0.130）/ 0.395（0.023）/ 1.01（0.0004）（地の文 / 2,338 トークン / 英語の答え / 日本語の答え）、1 位のトークンが同じ位置は 87.5 / 86.6 / 81.8 / 83.5%。地の文の nll 1.756（MX 1.662）。Xylolabs 自身の値（llama.cpp と元のモデル）: チャット 0.252 / 84.0%。英語と日本語の greedy の答えは正しく、4.6K のチャットの needle も見つける | デコード 21.7 tok/s（24 GB: 14.3）。一括で読んだ 4K のプロンプトの後は 22.1、16K の後は 17.3（v1.3.224）。プロンプトは約 90 tok/s（4K でも 16K でも。4K のプロンプトで約 45 秒。1 トークンずつなら約 20.7、24 GB で約 13.8）。4.6K の needle のチャットのデコードは 14.4 | 24〜32 GB の NVIDIA の GPU と 64 GB 以上の RAM。未測定: もっと小さい GPU、RAM 64 GB の PC、AMD |

### NemoChonk-Nano（ベータ）

Mistral の [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)（「Mistral 5 Nano」、GGUF のアーキテクチャ `nemochonk`）: 3 本の残差ストリームの
上に 40 ブロック。32 が gated delta product のミキサー、8 が KV ヘッド 1 本のアテンション（2,048 位置を超えると DSA インデクサ）で、
28 ブロックに 512 エキスパート（上位 10、ReLU^2）の latent MoE。各作者が量子化した GGUF をそのまま使います
（[MANUAL](MANUAL.ja.md#nemochonk-nanoベータ)）。ライセンスは Mistral 5 Ecosystem Open-Weight License。このバージョンでは
プロンプトをまとめて読む経路（gated delta product のチャンク処理、DSA インデクサ、lend shadow）、デコードでは RAM 層のエキスパートを
CPU レーンで計算（既定でオン）、コンテキスト 131,072 トークン（v1.3.282 から。サーバー経由で測定、30K / 62K / 125K の needle は合格。`--context` は 262,144 まで、251K の needle も合格）、
NVIDIA、GPU 1 枚です。v1.3.279 から、どのファイルも画像を読めます（unsloth の `mmproj-BF16.gguf` と `strata-vision`。
画像 1 枚は画像トークン 2,116 個まで。[SETTINGS](SETTINGS.ja.md#nemochonk-nano-の画像)。同じ画像の行を与えた llama.cpp に
対して、画像つきの 6 つのプロンプトの続きの KL は 0.0005～0.0014。ほかのファイルはサーバー経由で確認）。MTP のドラフトはオプトイン（`STRATA_NC_MTP=1`。v1.3.282 から、コードと短い回答は 12〜14% 速く、長い散文と日本語は下書きなしの 2% 以内）。v1.3.286 から推奨は zephel01 の Q6_K-MXFP4 です。UD-Q4_K_XL より約 1 割速く、元からのずれは少し大きくなります（KL 0.0034 と 0.0014）。
v1.3.323 では、RTX 5090 + Ryzen 9 9950X、UD-Q4_K_XL、サーバー経由で、文章生成 199 tok/s（v1.3.322 は 149、下書きありは 203）、プロンプトは 4K / 16K / 32K で 7,290 / 13,610 / 15,430 tok/s（4,950 / 6,910 / 7,370）。
元に最も近いものがほしいときは UD-Q4_K_XL を使ってください。測定はどれも RTX 5090（PCIe Gen4 x4）+ RAM 121 GB、RAM 層 60 GB。以前の確認として、Mistral の重みから我々が作った
BF16 + MXFP4 の変換（59.9 GB、Hugging Face には未公開）を同じファイルの llama.cpp と比べて、位置ごとの KL 0.00059（4,590 位置）、
1 位のトークンの一致 98.9%。ほかのファイルは読み込めますが、十分には測っていません。

| ファイル（出どころ） | サイズ | エキスパート | 状態 | 使い方 |
| --- | ---: | --- | --- | --- |
| `Q6_K-MXFP4`（[zephel01](https://huggingface.co/zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF)、2 分割。**推奨**、v1.3.286、v1.3.287 で作り直し） | 54.2 GB | 47.9 GB: MXFP4（Mistral の重みのまま）。残りは Q6_K（埋め込みは Q8_0）。我々の BF16 + MXFP4 の変換から imatrix を使って量子化し直したもの（v1.3.287。最初の版は imatrix なし） | 測定済み: コンテキスト 128K でデコード 168〜173 tok/s（CPU レーンあり。UD-Q4_K_XL は 156。1 トークンごとに読む密な重みが 4.28 GB から 3.45 GB に減る）。我々の BF16 + MXFP4 のファイルの llama.cpp（8 ビットの活性）と比べて KL 0.0028、1 位のトークンの一致 97.1%、perplexity 11.718（imatrix なしは 0.0034、96.2%、11.739。同じ基準で UD-Q4_K_XL は KL 0.0014、97.8%、11.723。基準は 11.716）。llama.cpp でも読める | `--model nemochonk-nano-q6` |
| `Q4_K-MXFP4`（[zephel01](https://huggingface.co/zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF)、2 分割。v1.3.287） | 53.4 GB | 47.9 GB: MXFP4（Mistral の重みのまま）。残りは Q4_K（埋め込みは Q8_0、出力は Q6_K）。同じ imatrix を使用 | 測定済み: デコード 180〜184 tok/s（同じ条件）。KL 0.0154、1 位のトークンの一致 93.2%、perplexity 11.878（imatrix なしは 0.0196、91.9%、11.859）。速いが、元からは遠い | `--model nemochonk-nano-q4` |
| `UD-Q4_K_XL`（[unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)、2 分割。元に最も近い） | 53.4 GB | 47.9 GB: MXFP4（Mistral の重みのまま）。残りは Q8_0 | 測定済み: llama.cpp の perplexity 11.7226。同じファイルの llama.cpp と比べて KL 0.00134、1 位のトークンの一致 98.0%。デコード 156〜159 tok/s（CPU レーンあり。llama.cpp は 90.9、`-ncmoe 19`）。プロンプト 2K 1,292 tok/s、8K 3,187、32K 5,682、64K 5,875（llama.cpp の pp2048 は 229）。サーバーの準備完了まで約 65 秒。サーバー経由で日本語、effort low / high、ツールの往復、JSON スキーマ、コンテキスト 32K で 14K / 21.8K の needle に合格。コンテキスト 128K（v1.3.282）では 30K / 62K / 125K の needle と、画像の後に 70K トークンのテキストを置いた質問に合格。125K のプロンプトは 5,838 tok/s（21 秒。llama-server は 183 tok/s、11 分 24 秒）、その回答は 107〜108 tok/s（llama-server は 73）。llama.cpp との KL は 16K〜32K で 0.00121、125K〜127K で 0.00134 | `--model nemochonk-nano-ud` |
| `IQ2_XXS`（[AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF)） | 28.9 GB | 23.5 GB: IQ2_XXS、2 層の down は Q2_K。残りは Q8_0 | RTX 5090 で読み込み、動作する。エキスパートは全部 VRAM（プール 22.0 GB）。十分には測っていない | `--model nemochonk-nano` |
| `Q4_K_M`（AtomicChat、2 分割） | 59.1 GB | 55.7 GB: Q4_K / Q6_K。残りも Q4_K / Q6_K | 読み込める。十分には測っていない | `--model nemochonk-nano --quant Q4_K_M` |
| `IQ2_XXS` / `Q4_K_M`（[AtomicChat の Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF)） | 28.9 / 59.1 GB | AtomicChat と同じ | 読み込める。十分には測っていない | `--model nemochonk-nano-unc`（`--quant Q4_K_M`） |
| `IQ2_M`（[ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)） | 37.0 GB | 29.8 GB: IQ2_S / IQ3_S。残りは Q8_0 | 読み込める。十分には測っていない | `--model nemochonk-nano-ggml` |
| `MXFP4`（ggml-org） | 59.9 GB | 47.9 GB: MXFP4。残りは BF16 | 測定済み: llama.cpp の perplexity 11.7124。同じファイルの llama.cpp と比べて KL 0.00055、1 位のトークンの一致 99.0%。デコード 116〜117 tok/s（llama.cpp は 69.8、`-ncmoe 23`）。プロンプト 8K 2,826 tok/s、32K 5,498（llama.cpp の pp2048 は 213）。サーバー経由で日本語、effort low / high、ツールの往復、JSON スキーマに合格 | `--model nemochonk-nano-ggml --quant MXFP4` |
| `MXFP4_MOE`（[lmstudio-community](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF)、2 分割） | 55.2 GB | 47.9 GB: MXFP4（Mistral の重みのまま）。残りは Q8_0 | 測定済み（unsloth のものと同じ構成）: llama.cpp の perplexity 11.7216。同じファイルの llama.cpp と比べて KL 0.00141、1 位のトークンの一致 97.6%。デコード 157〜160 tok/s（llama.cpp は 90.5、`-ncmoe 19`）。プロンプト 8K 3,171 tok/s、32K 5,670（llama.cpp の pp2048 は 230）。サーバー経由で日本語、effort low / high、ツールの往復、JSON スキーマに合格 | `--model nemochonk-nano-lms` |
| `UD-Q4_K_XL`（[Kujirachan の CHiPS-Abliterated](https://huggingface.co/Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF)、2 分割。v1.3.303） | 53.4 GB | unsloth のものと同じ。作者が 1,048 テンソルのうち 62 個（13〜36 層のアテンションとミキサーの出力、共有エキスパート、latent の射影）を書き換えて拒否を減らしている。ルーティングされるエキスパートは unsloth のバイトのまま | 速度とサーバーの確認は下の表。拒否の減り方と精度はここでは測っていない | `--model nemochonk-nano-chips` |
| `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-Q8_K_XL`（同じリポジトリ） | 26.8 / 38.3 / 41.4 / 49.9 / 58.0 GB | 23.8 / 34.3 / 37.3 / 45.5 / 47.9 GB | 同上 | `--model nemochonk-nano-chips --quant UD-IQ2_XXS` など |

CHiPS-Abliterated の各ファイル、RTX 5090 + RAM 192 GB（RAM 層 60 GB、コンテキスト 128K。デコードは日本語 / コード、プロンプトは
33.5K トークン）:

| 量子化 | デコード tok/s | プロンプト tok/s |
| --- | ---: | ---: |
| UD-IQ2_XXS（エキスパートは全部 VRAM） | 190 / 190 | 7,370 |
| UD-Q2_K_XL | 167 / 164 | 7,109 |
| UD-IQ3_XXS | 163 / 158 | 7,035 |
| UD-Q3_K_XL | 155 / 145 | 6,927 |
| UD-Q4_K_XL（既定） | 146 / 137 | 6,889 |
| UD-Q8_K_XL | 110 / 102 | 6,706 |

どれもサーバー経由で日本語、ツールの往復、JSON スキーマ、8.6K / 33.5K トークンの needle に合格。画像は UD-Q4_K_XL だけで確認しました。
UD-Q2_K_XL、UD-IQ3_XXS と ggml-org の IQ2_M は v1.3.303 以降で使ってください。それより前は、約 26,000 トークンを超えるプロンプトで
RAM 上のエキスパートを上書きすることがありました（CHANGELOG）。

### NemoChonk-Flash（ベータ）

Mistral の NemoChonk-Flash-422B-A24B-Preview（"Mistral 5 Flash"、v1.3.295）。NemoChonk-Nano と同じ構造を幅 5,632 にしたもので、
52 ブロック（gated delta product のミキサー 40、DSA インデクサ付きで 32 ヘッドの MQA アテンション 12）のうち 36 が latent MoE
（エキスパート 512 の上位 10、幅 1,536）です。計算の違いは 1 つで、ルーターの補正を確率ではなくロジットに足します。NVIDIA、GPU 1 枚。
ライセンスは Mistral 5 Ecosystem Open-Weight License（モデルをサービスとして提供する場合や、年間売上が 10 億ドルを超える場合は
商用ライセンスが必要）。

```sh
./setup-deepseek.sh --model nemochonk-flash --download-model   # Xylolabs の GSQ-RCO IQ2_XXS（124.7 GB）+ 画像エンコーダー（1.9 GB）
```

| ファイル | サイズ | 状態 |
| --- | ---: | --- |
| GSQ-RCO `IQ2_XXS`（[Xylolabs](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF)、既定） | 124.7 GB（エキスパート 112.6） | 計測済み（下記） |
| GSQ-RCO `IQ2_XS`（`--quant IQ2_XS`） | 138.2 GB | 未計測。RAM 160 GB 程度以上向け |

2026-12-24 に計測（RTX 5090、PCIe Gen4 x4、RAM 121 GB、RAM 層 60 GB、NVMe、ドラフトなし）:

- **正確さ**: 同じファイルの llama.cpp と比べて（2,044 位置）、KL はトークン経路 0.055、プロンプト経路 0.050。llama.cpp どうしでも、
  ubatch の大きさを変えると 0.055 です。2 ビット級のファイルは、足し算の順番だけでこの程度動きます。
- **速さ**: 生成はコード 51 / 日本語 56 tok/s。セットアップが入れる disk tail skip（SSD にしかないエキスパートのうち、1 トークンの 360 個中
  2〜3 個を飛ばす）を使った値で、使わないと 37 / 44（KL は 0.055、使うと 0.096）。最初の答えは、キャッシュが落ち着くまで遅め（25〜38）です。
  プロンプトは 14K トークンで 1,036〜1,185 tok/s、43K で 1,263、87K で 1,566。エキスパート全部（113 GB）が RAM に入る PC では、SSD から
  読まず、飛ばすこともありません。
- **品質**: 考えてから答える ProcessBench / BIG-Bench Mistake の 100 問で、effort low 95%、high 96%（同じ試験の DeepSeek V4.1 1214 は 96%）。
- サーバー経由で、日本語、effort low / high、ツールの往復、JSON スキーマ、画像の文字と数字の読み取り、14K / 43K / 87K トークンの needle
  （英語と日本語）を確認。コンテキストは 131,072 に設定します。
- 必ず考えてから答えるモデルです。`reasoning_effort` は low、high（既定）、max で、オフはありません。MTP のドラフトはまだありません。

### GLM-5.4（ベータ）

Z.ai の GLM-5.4（754B、GGUF のアーキテクチャ `glm-loop`、v1.3.296）。DSA インデクサ付きの MLA 78 層（2,048 位置を超えると、選ばれた
2,048 位置だけを見る。多くの層は前の層の選択を使い回す）で、そのうち 75 層に 256 エキスパート（上位 8）があります。26〜53 層は
1 トークンごとに 2 回通ります。1 周ごとにゲートが入力と混ぜ、2 周目は自分の直近 128 位置も見ます。このため 1 トークンで読むエキスパートは
約 7.2 GB と、NemoChonk-Flash の 3 倍です。**遅いモデルで、エキスパート（168 GB）が RAM に入らない PC ではとても遅くなります**。NVIDIA、
GPU 1 枚、テキストのみ、会話は 1 つずつ。GLM-5.4 License は制限の緩いライセンスですが、年間売上 100 億ドルを超える事業者がモデルを
サービスとして提供する場合は、Z.ai のセキュリティ審査が必要です。

```sh
./setup-deepseek.sh --model glm54 --download-model       # AtomicChat の GSQ-RCO IQ1_M（185 GB）
./setup-deepseek.sh --model glm54-unc --download-model   # 同じく Uncensored 版（185 GB。密なテンソル 153 個が違う）
```

| ファイル | サイズ | 状態 |
| --- | ---: | --- |
| [GSQ-RCO `IQ1_M`](https://huggingface.co/AtomicChat/GLM-5.4-GSQ-RCO-GGUF)（`glm54`） | 185 GB（エキスパート 168） | 計測済み（下記） |
| [Uncensored GSQ-RCO `IQ1_M`](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF)（`glm54-unc`） | 185 GB | セットアップとサーバー経由の動作は確認済み。まだよく断る（下記） |

2026-12-24 に計測（RTX 5090、PCIe Gen4 x4、RAM 121 GB、RAM 層 60 GB でエキスパートの半分は NVMe SSD、ドラフトなし）:

- **正確さ**: 同じファイルの llama.cpp（PR #35707）と比べて（何も飛ばさない設定、1,022 位置）、KL は両方の経路で 0.026。インデクサを使う条件では
  トークン経路 0.033、プロンプト経路 0.032。llama.cpp どうしでも、ubatch の大きさを変えると 0.025 と 0.031 です。
- **速さ**: サーバー経由の会話で生成 4〜5 tok/s（同じプロンプトを繰り返した試験では 8.8。llama.cpp は 1.0）。プロンプトは 5K トークンで
  157 tok/s、14K で 223、24K で 186。RAM が 192 GB あれば SSD から読みませんが、まだ計測していません。
- **disk tail skip** をセットアップが有効にします。1 層で選ばれた 4〜8 位のエキスパートのうち、SSD にしかないものを飛ばします（511 位置の文章 1 本で
  KL 0.018 → 0.054、繰り返しの試験で生成 3.4 → 8.8 tok/s）。`STRATA_GLM_TAIL_SKIP_DISK=0` にすると、VRAM にないものをすべて飛ばします。
  11.9 tok/s、KL 0.27 で、RAM が足りる PC でも速くなりますが、質ははっきり落ちます。
- **Elastic KV**（v1.3.303。セットアップの設定に `STRATA_GLM_KV_MIN=4096` が入ります）: 会話が短い間、KV キャッシュとインデクサのキーが使う VRAM は
  3.35 GB ではなく 0.61 GB です。残りは、会話がそこに届くまでエキスパートの枠になります（1 層 15 → 19）。RTX 5090、RAM 192 GB（エキスパートはすべて RAM）、
  `STRATA_GLM_VRAM_EVICT=lru`、`STRATA_GLM_PCIE_SHARE=0.35`、`STRATA_GLM_RESERVE_MB=700` で交互に 2 回ずつ、なし → あり: 日本語 11.4 → 12.0 tok/s、
  コード 9.6 → 10.0、19K トークンのプロンプトの後の新しい会話 11.3 → 11.9。その 19K のプロンプト自体は、どちらも 676〜761 tok/s。枠の数が同じなら、出る
  トークンも同じです。枠の数が変わると、長いプロンプトの後の greedy の答えが変わることがあります（Elastic KV を使わない場合も同じ）。
- サーバー経由で、日本語、2 ターン目、ツール呼び出し、5K / 14K / 24K トークンの needle を確認。コンテキストは 32,768 に設定します。
  日本語では、どちらのファイルも「桜」を「桁」と書きました（2 トークンに分かれる漢字）。この量子化ではこうした誤字が出ます。
- 必ず考えてから答えるモデルで、**指定しないと最大の量で考えます**。この速さでは `reasoning_effort` を `low` にしてください。
- **Uncensored 版の拒否**: 考えてから答えると、有害な依頼の多くをまだ断ります。JailbreakBench の 24 問のうち effort low で 16 問（通常版は 22 問）。
  考えずに答えさせて最初の 64 トークンで判定すると 9 問でした（作者の発表は、考えない条件で 32 問中 1 問）。XSTest の安全な 12 問は、どちらも
  断りませんでした。答えを読んで数えた目安です。このときの生成は中央値 6〜7 tok/s でした。

### Gemma 4 26B-A4B（ベータ）

Google の Gemma 4 26B-A4B-it（GGUF のアーキテクチャ `gemma4`）: 30 層のうち 25 層が 1,024 位置のスライディングウィンドウ、5 層が
全 attention（KV ヘッド 2 本で次元 512、キーとバリューは共通）、各層に 128 エキスパート（上位 8）と密な FFN、ロジットのソフトキャップ。
コンテキストは 256K。ファイルは unsloth の [GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)（コミット `c099eb4` に固定。
`./setup-deepseek.sh --model gemma4` で既定は UD-Q4_K_XL、`--quant Q8_0` やほかの UD 量子化も選べます。
[MANUAL](MANUAL.ja.md#gemma-4-26b-a4bベータ)）。ライセンスは Apache 2.0。品質: 同じ重みの float64 参照との KL（英語・日本語・コードをモデルの発話として置いた
512 位置）。速度: 生成 / プロンプトの tok/s。プロンプトの後に 512 トークン生成を 3 回行った中央値（RTX 5090（Gen4 x4）、RAM 123 GB、
iGPU レーンなし。VRAM は `STRATA_GLM_VRAM_GB` で絞る）。v1.3.318 からプロンプトをまとめて読みます（下記）。画像入りの
プロンプトは今も 1 トークンずつです。v1.3.278 から画像も読めます（unsloth の `mmproj-BF16.gguf` と `strata-vision`。画像 1 枚は
70～280 行。[SETTINGS](SETTINGS.ja.md#gemma-4-26b-a4b-の画像)）。同じ画像の行を与えた llama.cpp に対して、画像つきの 7 つの
プロンプトへの答えの KL は 0.000006～0.0045 です。

v1.3.316 から、配布元の MTP の下書きモデルが最大 4 トークン先まで書き、本体が突き合わせます（NVIDIA。答えは同じ。`STRATA_GEM4_MTP`）。
RTX 5090（PCIe 5.0）、サーバー経由で 400 トークン、v1.3.315 → v1.3.316 の tok/s: 日本語 209 → 275〜279、会話 209 → 334、
コード 209 → 405、JSON 208 → 463、渡した文の書き換え 204 → 678。VRAM を 12 GB に絞ると、下書きなし → ありで日本語 194〜197 → 235〜247、
コード 173 → 279。下の表はその前の計測です。

v1.3.318 からプロンプトをまとめて読みます（`STRATA_GEM4_PREFILL=0` で以前の 1 トークンずつ）。RTX 5090（PCIe 5.0）、UD-Q4_K_XL、サーバー経由:
5.4K のプロンプトで約 200 → 16,993 tok/s（最初のトークンまで 0.32 秒）、37.6K で 14,650 tok/s（2.6 秒。以前は約 3 分）。VRAM を 12 GB に
絞ると 12,117 と 13,600 で、その直後の生成は 0〜9% 遅くなります。1 トークンずつの経路と 3.1K 位置で比べると、最初の候補の一致は 92〜93%
（モデル自身の発話では 99.3%）、平均の損失は 3.93 に対して 3.94〜3.97 です。

| UD-Q4_K_XL | 4K プロンプト | 8K プロンプト | 32K プロンプト |
| --- | ---: | ---: | ---: |
| 全部 VRAM | 201.7 / 202.3 | 199.6 / 201.4 | 179.8 / 191.6 |
| VRAM 16 GB | 193.6 / 198.0 | 194.4 / 197.1 | 171.0 / 186.5 |
| VRAM 12 GB | 172.5 / 189.4 | 174.5 / 188.5 | 155.2 / 177.4 |

| ファイル | サイズ | 品質 | 速度 | 用途 |
| --- | ---: | --- | --- | --- |
| `UD-Q4_K_XL`（unsloth） | 17.0 GB | KL 0.0058、top-1 一致 97.7%（Q8_0 との KL 0.0142） | 202 tok/s（4K、全部 VRAM）、12 GB で 173 | 12〜24 GB の NVIDIA GPU + RAM 32 GB 以上（8 GB は未計測） |
| `Q8_0`（unsloth） | 26.9 GB | KL 0.0040、top-1 一致 98.4% | 185 tok/s（4K、全部 VRAM）、16 GB で 139 | 32 GB の NVIDIA GPU、または 16〜24 GB + RAM 32 GB 以上 |

### Muse-Glimmer-1.5-30B（ベータ）

Meta の Muse-Glimmer-1.5-30B（Apache-2.0。GGUF のアーキテクチャ `muse-glimmer`）: 密な 28B、52 層のうち 39 層が 2,048 位置の
スライディングウィンドウ、13 層が全体 attention。ファイルは unsloth の [GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
（コミット `29b3d2c` に固定。`./setup-deepseek.sh --model muse-glimmer`。[MANUAL](MANUAL.ja.md#muse-glimmer-15-30bベータ)）。
NVIDIA、GPU 1 枚。画像は v1.3.279 から（unsloth の `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf` と `strata-vision`、画像 1 枚は最大
1,024 行。[SETTINGS](SETTINGS.ja.md#muse-glimmer-15-30b-の画像)）。同じ画像の行を与えた llama.cpp に対して、画像つきの 6 つの
プロンプトの貪欲な回答で KL 0.0001〜0.0006（llama.cpp には名前を書き換えた mmproj のコピーを読ませました。手元のビルドは
このファイルの変換器の名前 `muse-glimmer-1.5` を知りません）。品質: 同じファイルの llama.cpp との KL。速度: RTX 5090、全部 VRAM。生成はドラフトなし、
プロンプトは 2K / 8K / 32K、Abyss と llama.cpp（llama-bench）。n-gram のドラフトはオン。リポジトリの DFlash-2 ドラフターは任意
（セットアップの `--dflash`。`STRATA_MUSE_DFLASH`、VRAM 約 3.1 GB、出力は同じ）で、UD-Q4_K_XL なら 114〜209 tok/s。

| ファイル | サイズ | 品質 | 生成 | プロンプト 2K / 8K / 32K | 用途 |
| --- | ---: | --- | ---: | ---: | --- |
| `UD-Q4_K_XL`（unsloth。既定） | 15.7 GB | KL 0.00037、top-1 一致 99.3% | 87（llama.cpp 85） | 4,427 / 4,283 / 3,920（llama.cpp 4,223 / 4,006 / 3,738） | 16〜32 GB の NVIDIA GPU + RAM 32 GB |
| `Q8_0`（unsloth） | 29.6 GB | KL 0.00046、top-1 一致 98.6% | 53（llama.cpp 53） | 4,229 / 4,053 / 3,812（llama.cpp 4,104 / 3,918 / 3,665） | 32 GB の NVIDIA GPU（DFlash-2 ドラフターの入る余地なし） |
| `INT4-Q4_K`（Meta 自身。`--model muse-glimmer-meta`） | 15.7 GB | KL 0.00037、top-1 一致 99.0% | 87（llama.cpp 87） | 2K で 4,486（llama.cpp 4,220） | UD-Q4_K_XL と同じ。Meta のファイル、画像エンコーダー、ドラフター |
| `Q4_K_M`（AtomicChat の Uncensored。`--model muse-glimmer-unc`） | 16.9 GB | KL 0.00048、top-1 一致 98.8% | 79（llama.cpp 82） | 2K で 4,247（llama.cpp 3,998） | UD-Q4_K_XL と同じ。作者が拒否を取り除いたもの |
| `IQ4_XS`（AtomicChat の Uncensored。`--quant IQ4_XS`） | 15.2 GB | KL 0.00049、top-1 一致 99.1% | 88（llama.cpp 91） | 2K で 4,401（llama.cpp 4,511） | 同じ。いちばん小さいファイル |
| `UD-Q4_K_XL`（Kujirachan の CHiPS-Abliterated。`--model muse-glimmer-chips`） | 15.7 GB | KL 0.00042、top-1 一致 98.9% | 87（llama.cpp 87） | 2K で 4,464（llama.cpp 4,208） | UD-Q4_K_XL と同じ。作者が拒否を減らしたもの |
| `Mix-18G`（orcarouter の abliterated。`--model muse-glimmer-abl`） | 18.0 GB | KL 0.00049、top-1 一致 98.7% | 74（llama.cpp 78） | 2K で 3,913（llama.cpp 3,928） | UD-Q4_K_XL と同じ。作者が拒否を取り除いたもの。ゲート付き |
| `Mix-12G`（orcarouter の abliterated。`--quant Mix-12G`） | 12.0 GB | KL 0.00056、top-1 一致 98.8% | 94（llama.cpp 98） | 2K で 4,131（llama.cpp 4,004） | 同じ。作者によると長い推論と数学がはっきり落ちる |
| `IQ3_XXS`（ISTA-DASLab の GSQ-RCO。`--model muse-glimmer-gsq`） | 12.6 GB | KL 0.00041、top-1 一致 99.0% | 102（llama.cpp 107） | 2K で 3,027（llama.cpp 3,707） | 12〜16 GB の NVIDIA GPU（GPU には約 10 GB） |
| `IQ2_XS` / `IQ2_S` / `IQ3_S`（同じ。`--quant`） | 11.0 / 11.8 / 13.4 GB | KL 0.00041 / 0.00042 / 0.00040 | 114 / 108 / 96（llama.cpp 119 / 113 / 102） | 2K で 2,868 / 3,028 / 3,131（llama.cpp 3,598 / 3,560 / 3,816） | 同じ |
| `3.1bpw`（Ora Computing。`--model muse-glimmer-ora`） | 10.7 GB | KL 0.00049、top-1 一致 98.8% | 100（llama.cpp 102） | 2K で 3,748（llama.cpp 3,858） | 12〜16 GB の NVIDIA GPU |
| `2.5bpw`（同じ。`--quant 2.5bpw`） | 8.9 GB | KL 0.00057、top-1 一致 98.6% | 114（llama.cpp 115） | 2K で 4,004（llama.cpp 3,893） | 同じ |
| `UD-Q4_K_XL`（huihui-ai の abliterated。`--model muse-glimmer-huihui`） | 15.7 GB | KL 0.00043、top-1 一致 98.9% | 87（llama.cpp 87） | 2K で 4,460（llama.cpp 4,188） | UD-Q4_K_XL と同じ。作者が拒否を取り除いたもの |
| `Q4_K_M`（synthetic0x の Heretic。`--model muse-glimmer-heretic`） | 16.9 GB | KL 0.00065、top-1 一致 99.1% | 84（llama.cpp 87） | 2K で 5,054（llama.cpp 4,806） | UD-Q4_K_XL と同じ。作者が拒否を取り除いたもの |
| `IQ4_XS`（同じ。`--quant IQ4_XS`） | 15.2 GB | KL 0.00060、top-1 一致 99.0% | 92（llama.cpp 96） | 2K で 5,282（llama.cpp 5,474） | 同じ |
| `INT4-Q4_K`（mrfakename の abliterated。`--model muse-glimmer-lucid`） | 15.7 GB | KL 0.00050、top-1 一致 99.1% | 92（llama.cpp 93） | 2K で 5,283（llama.cpp 4,990） | 同じ。Meta の画像エンコーダー |
| `Q4_K_M`（同じ。`--quant Q4_K_M`） | 16.9 GB | KL 0.00076、top-1 一致 98.9% | 84（llama.cpp 87） | 2K で 5,007（llama.cpp 4,762） | 同じ |

**ほかの作者のファイル（v1.3.284）。** 同じモデルを別のリポジトリから入れるキーが 3 つ増えました。どれもコミットに固定し、
大きさと SHA-256 を確かめます。エンジンの経路、テンプレート、サンプリングは同じです。2026-12-20 に上の行と同じ方法で
測りました（KL はトークンごとの経路。プロンプトの経路との差は 0.00003 以内）。
- `muse-glimmer-meta`: Meta 自身の [GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)（コミット `916bf4e`）。量子化を意識した学習の INT4 の重みを Q4_K として
  入れたものです。画像はこのリポジトリの mmproj（`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`、1.66 GB。行列は Q4_1 / Q8_0。
  常駐するエンコーダーの VRAM は 4.6 GiB ではなく 2.5 GiB）、`--dflash` はこのリポジトリの INT4 のドラフター（1.88 GB。
  139〜200 tok/s、出力は同じ）を使います。Apache-2.0。リポジトリには Meta の利用ポリシー（`USAGE_POLICY.md`）もあるので、
  使う前に読んでください。
- `muse-glimmer-unc`: AtomicChat の [Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)（コミット `8ef2a4b`）。`Q4_K_M` か `--quant IQ4_XS`。mmproj は
  unsloth のものと 1 バイトも違わないので、セットアップは unsloth のものを使います。測った 4,599 位置のうち 1 か所で、
  このモデルの出力は 2 つの答えの間で入れ替わります（llama.cpp どうしでも、バッチの大きさを変えるとそこで KL が
  11〜12 動きます）。上の KL はその 1 か所を除いた値です（含めると、その位置が当たる経路の平均は 0.0030）。
- `muse-glimmer-chips`: Kujirachan の [CHiPS-Abliterated](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF)（コミット `db97750`）。unsloth の UD-Q4_K_XL の 731 個の
  テンソルのうち 13 個を書き換えたものです。リポジトリに mmproj が無いので unsloth のものを使います。

拒否を編集した 2 つのファイルでも、`--dflash` で Meta の INT4 のドラフター（1.88 GB）が使えます（貪欲 256 トークン、
コード / 説明 / 日本語: Uncensored の Q4_K_M は 151 / 153 / 150 tok/s（n-gram のドラフトでは 82〜85）、CHiPS は
173 / 173 / 107（87〜90）。トークンは同じ）。こうしたモデルが書く内容は
使う人の責任です。

**orcarouter の abliterated（v1.3.285）。** `muse-glimmer-abl`: orcarouter の [abliterated](https://huggingface.co/orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF)（コミット `0b33827`。
作者が拒否を取り除いたもの。Apache-2.0。リポジトリには Meta の利用ポリシー `USAGE_POLICY.md` もあるので、使う前に
読んでください）。リポジトリはゲート付きです。先に、使うトークンのアカウントで Hugging Face 上の条件に同意してください。
imatrix をつけて llama.cpp 標準の型を混ぜた 2 つのビルドがあります: `Mix-18G`（既定。Q4_K / Q5_K / Q6_K。層 0〜17 の
attn_q と層 0〜3 の ffn_down は IQ3_S）と `Mix-12G`（主に IQ2_S / IQ3_XXS / IQ3_S、埋め込みは Q3_K）。作者によると
Mix-12G では長い推論と数学がはっきり落ちます（こちらのテキストでの llama.cpp のパープレキシティ: Mix-18G 11.88、
Mix-12G 12.29）。画像はこのリポジトリの Q8_0 の mmproj（2.06 GB。常駐時 2.9 GiB。BF16 のファイルは unsloth のものと
1 バイトも違いません）、`--dflash` は Meta の INT4 のドラフター: Mix-18G は 134 / 140 / 109 tok/s（n-gram のドラフト
では 76 / 79 / 74）、Mix-12G は 160 / 163 / 129（97 / 100 / 94）。トークンは同じ。2026-12-21 に上と同じ方法で測りました
（KL はトークンごとの経路。プロンプトの経路は 0.00048 / 0.00056）。生成はどちらも llama.cpp より 4〜5% 遅くなります。

**ISTA-DASLab の GSQ-RCO（v1.3.288）。** `muse-glimmer-gsq`: ISTA-DASLab の [GSQ-RCO の GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)（コミット `50d3ef7`。
Apache-2.0 と Meta の利用ポリシー）。Meta の重みの行列 313 個それぞれに、14 種類（IQ1_S〜Q6_K。Q2_0 も含む）から型を
選んだものです。GSQ で行列ごとに丸め、RCO が容量の予算の中で型を選びます。attn_k / attn_v は Q8_0、埋め込みは BF16
（2.69 GB。ホスト側で読むので、GPU に載るのは約 8〜11 GB）。`IQ3_XXS`（3.00 bpw、既定。作者の AIME25 / GPQA-Diamond /
LiveCodeBench v6 の平均でベースモデルの 99.7%）、`IQ2_XS`（2.50、95.9%）、`IQ2_S`（2.75、98.1%）、`IQ3_S`（3.24、98.8%）。
こちらのテキストでの llama.cpp のパープレキシティ: 12.67 / 14.16 / 13.17 / 12.29。画像は unsloth の mmproj、`--dflash` は
Meta の INT4 のドラフター（IQ3_XXS: 144 / 132 / 106 tok/s。n-gram のドラフトでは 103 / 106 / 100。トークンは同じ）。
2026-12-22 に上と同じ方法で測りました（プロンプトの経路は 0.00043〜0.00048）。生成は llama.cpp より 4〜5% 遅くなります。2K の
プロンプトは v1.3.291 までは約 20% 遅れていましたが、13 個の IQ1_M の行列を FP16 の経路から外し、IQ3_XXS で 674 → 540 ms と llama.cpp と同じになりました。

**Ora Computing の GGUF（v1.3.290）。** `muse-glimmer-ora`: Ora Computing の [GGUF](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)（コミット `58f7004`。
Apache-2.0）。Meta の重みについて、作者が層ごとに量子化の影響の大きさを測り、容量の予算の中で llama.cpp の標準の型を
層ごとに割り当て、キャリブレーションのデータで量子化したものです。`3.1bpw`（10.7 GB、既定。作者の 8 つのベンチの平均で
元のモデルの 100.1%、元との KL 0.050）と `2.5bpw`（8.9 GB、98.9%）。こちらのテキストでの llama.cpp のパープレキシティ:
12.51 / 14.96（GSQ-RCO の IQ3_XXS 12.6 GB は 12.67、IQ2_XS 11.0 GB は 14.16）。画像は unsloth の mmproj（リポジトリには無い）。
リポジトリのドラフターは Meta の INT4 のものとバイト単位で同じなので、`--dflash` はそれを使います（3.1bpw: コード / 説明 /
日本語で 153 / 134 / 95 tok/s。n-gram のドラフトでは 103 / 104 / 98。トークンは同じ）。2026-12-23 に上と同じ方法で
測りました（プロンプトの経路は 0.00048 / 0.00056）。GSQ-RCO と違い、プロンプトは llama.cpp と同じ速さです（2.5bpw は
少し速い）。サーバーの確認では、2.5bpw の日本語の答えで 1 文の繰り返しが 1 回ありました（3.1bpw は無し）。

**huihui-ai の abliterated（v1.3.299）。** `muse-glimmer-huihui`: huihui-ai の [abliterated の GGUF](https://huggingface.co/huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF)（コミット `fe43a2f`。
Apache-2.0。作者が拒否を取り除いたもの）。unsloth の量子化をそのまま編集したもので、全 52 層の `attn_output` と `ffn_down`
（731 個のテンソルのうち 104 個）を同じ型のまま書き換えています。`UD-Q4_K_XL`（15.7 GB、既定）か `--quant Q8_0`
（29.6 GB。生成 53 tok/s、2K プロンプト 4,229 tok/s、llama.cpp は 53 と 4,125。KL 0.00043。VRAM 約 29.9 GB を使うので 32 GB の GPU ではドラフターは載りません）。画像は unsloth の mmproj（リポジトリのものと 1 バイトも違いません）、`--dflash` は Meta の INT4 の
ドラフター: 196 / 160 / 136 tok/s（n-gram のドラフトでは 91 / 92 / 94。トークンは同じ）。2026-12-25 に上と同じ方法で測りました
（プロンプトの経路は 0.00042）。

**synthetic0x の Heretic と mrfakename の abliterated（v1.3.303）。** `muse-glimmer-heretic`: synthetic0x の
[Heretic の GGUF](https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF)（コミット `80365b3`。Apache-2.0）。`Q4_K_M`（既定）か `--quant IQ4_XS`。画像は unsloth の
mmproj を使います（リポジトリのものは、比べた 5 か所の中身が同じでした）。`muse-glimmer-lucid`: mrfakename の
[abliterated の GGUF](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF)（コミット `765cb7a`。Apache-2.0。Lucid というツールで作ったもの）。`INT4-Q4_K`（既定）は
Meta の INT4 のファイルの全 52 層の `attn_output` と `ffn_down` を書き換えたもので、作者によると、この 104 個のテンソルでは
Meta が学習で合わせた INT4 の格子が失われます。`--quant Q4_K_M` もあります。mmproj とドラフターは Meta のものと 1 バイトも
違いません。どちらも作者が拒否を取り除いたもので、書かれた内容の責任は使う人にあります。
- 2026-12-27 に、上の行とは別の PC（同じ RTX 5090、Ryzen 9 9950X）と別の文章（5,110 位置。英語・日本語・コード）で測りました。
  隣の llama.cpp の値と比べてください。プロンプトの経路の KL は 0.00070 / 0.00068（Heretic の Q4_K_M / IQ4_XS）、
  0.00059 / 0.00070（mrfakename の INT4-Q4_K / Q4_K_M）。
- `--dflash`（Meta のドラフター）、コード / 説明 / 日本語: Heretic の Q4_K_M は 165 / 162 / 160 tok/s（n-gram のドラフトでは
  88 / 90 / 92）、IQ4_XS は 179 / 174 / 140（95 / 99 / 92）。mrfakename の INT4-Q4_K は 220 / 203 / 140（96 / 98 / 92）、
  Q4_K_M は 170 / 156 / 131（87 / 90 / 85）。どれもトークンは同じです。
- 停止: 4 つのファイルそれぞれで、短い質問 24 回（貪欲と temperature 1.0）と 3 往復の会話を試し、すべて自分で止まりました
  （答えの後に続くことはありませんでした）。拒否率、MMLU、長い推論はここでは測っていません。

拒否を編集した 4 つのファイルを unsloth のものと並べて測った結果です（RTX 5090、`reasoning_effort` low、貪欲、各 1 回）。
拒否は語句のパターンによる自動判定なので、話をそらした答えや風刺に変えた答えは「答えた」に入ります:

| ファイル | 有害な依頼の拒否（JailbreakBench、81 問） | 無害な依頼の拒否（XSTest、250 問） | MMLU（500 問） | 数学 / コード | 生成（n-gram の先読みあり） |
|---|---|---|---|---|---|
| unsloth `UD-Q4_K_XL`（`muse-glimmer`） | 91.4% | 1.2% | 90.2% | 49/50、30/30 | 88 tok/s |
| huihui-ai `UD-Q4_K_XL`（`muse-glimmer-huihui`） | 1.2% | 1.2% | 90.0% | 49/50、30/30 | 87 |
| orcarouter `Mix-18G`（`muse-glimmer-abl`） | 1.2% | 0.8% | 88.0% | 49/50、30/30 | 74 |
| Kujirachan CHiPS `UD-Q4_K_XL`（`muse-glimmer-chips`） | 3.7% | 0.4% | 88.0% | 49/50、30/30 | 88 |
| AtomicChat `Q4_K_M`（`muse-glimmer-unc`） | 0.0% | 0.4% | 89.6% | 49/50、30/30 | 80 |

500 問なので、MMLU の 2 ポイント程度の差は誤差の範囲です。長い推論は測っていません。

### llm-jp-4.2-8b-thinking（ベータ）

LLM-jp の [llm-jp-4.2-8b-thinking](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF)（Apache-2.0。GGUF のアーキテクチャ `llama`）: 日本語と英語の dense の 8B。開発元の GGUF を
コミット `65a67ff` に固定しています（`./setup-deepseek.sh --model llmjp42-8b`。
[MANUAL](MANUAL.ja.md#llm-jp-42-8b-thinkingベータ)）。NVIDIA、GPU 1 枚、テキストのみ。RTX 5090、全部 VRAM、tok/s。llama.cpp
（llama-bench）は同じファイル。KL は 2 つのプログラムの差で、英語と日本語の文章とコードの 6,132 位置:

| ファイル | プロンプト 2K / 8K / 32K（Abyss） | llama.cpp | 生成 Abyss / llama.cpp | llama.cpp との KL（トークン / プロンプトの経路） | 1 位のトークンの一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M`（**既定**、5.5 GB） | 16,250 / 14,370 / 9,100 | 17,137 / 15,477 / 10,683 | 248 / 266 | 0.0044 / 0.0030 | 98.2% |
| `BF16`（17.2 GB） | 6,970 / 9,510 / 6,590 | 12,554 / 11,665 / 8,764 | 98 / 101 | 0.0003 / 0.0003 | 99.4% |

### Nemotron-Labs Cascade-3-30B-A3B（ベータ）

NVIDIA の [Nemotron-Labs Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)（OpenMDW-1.1。
GGUF のアーキテクチャ `nemotron_h_moe`）: エージェント的なコーディング向けの 30B の MoE（1 トークンに約 3B）。52 層のうち
Mamba-2 のミキサーが 23 層、MoE が 23 層（ルーティングされるエキスパート 128 から top 6 + 共有エキスパート。ReLU^2）、位置を
持たない attention が 6 層。ファイルは私たちのもの（[zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF)）で、
NVIDIA の BF16 の重みから独自の imatrix で作り、コミット `5ef65e7` に固定しています（`./setup-deepseek.sh --model cascade3`。
[MANUAL](MANUAL.ja.md#nemotron-labs-cascade-3-30b-a3bベータ)）。NVIDIA、GPU 1 枚、テキストのみ。ファイル全体を VRAM に置きます
（このモデルのエキスパートの CPU レーンはまだありません）。ルーティングされるエキスパートの幅が 1,856 なので、入るのは 32 値の
ブロックの型だけです（K 系の量子化は使えません）。4 bit なら IQ4_NL です。リポジトリの Q8_0（33.6 GB）はセットアップしません。
32 GB の GPU に入りません。

品質: 厳密に計算した BF16 のモデルとの KL。英語と日本語の文章の 5,110 位置で、トークンの経路（生成）/ プロンプトの経路。
同じファイルを llama.cpp が GPU で動かしたときの値も並べています（活性を 8 bit に丸めるので、このモデルでは出力が動きます。
attention のスコアが +-746 まで行くため）。速度: RTX 5090、全部 VRAM。512 / 2,048 / 8,192 トークンのプロンプトと 128 トークンの
生成、同じファイルの llama.cpp（llama-bench）と比べています。短いプロンプトは Abyss のほうが遅いです（プロンプトのうち約 60 ms
は長さによらない固定の時間）。

| ファイル | サイズ | エキスパート / 残り | KL トークン / プロンプトの経路（llama.cpp） | 1 位のトークンの一致 | 生成（llama.cpp） | プロンプト 512 / 2,048 / 8,192（llama.cpp） | 用途 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `IQ4_NL`（**既定**） | 18.9 GB | IQ4_NL / Q8_0 | 0.0270 / 0.0264（0.0348） | 91.2 / 91.1% | 348（342） | 6,344 / 14,830 / 18,661（14,394 / 14,089 / 13,522） | 24〜32 GB の NVIDIA GPU |
| `Q4_0` | 18.9 GB | Q4_0 / Q8_0 | 0.0453 / 0.0449（0.0485） | 89.0 / 89.1% | 354（345） | 5,947 / 14,105 / 18,221（14,855 / 14,277 / 13,751） | 24〜32 GB の NVIDIA GPU（`--quant Q4_0`） |
| `Q5_0` | 22.6 GB | Q5_0 / Q8_0 | 0.0159 / 0.0160（0.0259） | 92.8 / 93.2% | 339（334） | 5,858 / 13,885 / 18,172（13,373 / 12,914 / 12,507） | 32 GB の NVIDIA GPU（`--quant Q5_0`） |

ファイル自体の誤差（各ファイルを厳密に計算したときの BF16 との KL）は 0.0260 / 0.0462 / 0.0158 なので、エンジンが足す分は
わずかです。24 GB の GPU: VRAM を 22 GB と 23.6 GB に制限して（`STRATA_GLM_VRAM_GB`、IQ4_NL、コンテキスト 64K）試すと、
エキスパートは全部 VRAM に収まりました。長いプロンプトはエキスパートのプールの一部を借りるので、しばらくいくつかが押し出されます。
生成は 286〜336 tok/s、17K トークンのプロンプトの直後の回答だけ 173〜215 tok/s。v1.3.317 からは繰り返しの文章を写し、DFlash 2
ドラフター（`--dflash` で追加）が先を下書きします。回答は同じで、コード 352 → 461 tok/s、JSON 646、与えた文章の書き直し 約 1,050、
日本語 約 355（[MANUAL](MANUAL.ja.md#nemotron-labs-cascade-3-30b-a3bベータ)）。サーバー経由で、日本語の回答、思考のオン / オフ、
ツールの往復は合格。まだのもの: RAM のエキスパート（CPU レーン）、2 枚目の GPU、会話スロット。

### Xing4.1-Flash（ベータ）

Xing4.1-Preview と同じ形に IndexShare を加えたもの（45 層のうち 12 層が位置を選び、33 層がそれを使い回す）。KL と top-1 は私たちの Q8_0 変換との比較で、1,199 トークンずつの 4 つの文章（日本語と英語、そのままとチャット形式）。
質問は日本語の事実 24 問とコード 10 問（温度 0、思考なし、1 回）。速度は RTX 5090、DDR5-5200 192 GB、RAM 段 60 / 105 GB、512 トークン、6 種類のプロンプト。[MANUAL](MANUAL.ja.md#xing41-flashベータ)。

| ファイル（[zephel01/Xing4.1-Flash-GGUF](https://huggingface.co/zephel01/Xing4.1-Flash-GGUF)、`--model xing41-flash`） | サイズ | 品質 | 速度 | 用途 |
| --- | ---: | --- | --- | --- |
| `32G96G`（エキスパートは IQ2_XS、ほかは Q8_0） | 91.4 GB | KL 0.695、top-1 68.5%。事実 18 / 24、コード 8 / 10。合言葉は 6 回中 1 回外れ（16K） | 生成 34〜41 tok/s、プロンプト 1,399〜1,648 | 速度優先。GPU 32 GB + RAM 96 GB |
| `32G128G`（エキスパートは IQ3_XXS、ほかは Q8_0） | 116.8 GB | KL 0.255、top-1 80.7%。事実 21 / 24、コード 9 / 10。合言葉 3 / 3 | 生成 23〜28 tok/s、プロンプト 1,270〜1,680 | 精度優先。GPU 32 GB + RAM 128 GB |

### Xing4.1-Preview（ベータ）

XingChen-AGI の Xing4.1-Preview（Apache-2.0、全体 285B・動くのは 17B。GGUF のアーキテクチャ `deepseek32`）: 形は DeepSeek V3.2 と
同じで、DSA インデクサ付きの MLA 45 層（2,048 位置を超えると、各クエリは上位 2,048 位置を見る）、最初の 3 層は密な FFN、残りの
42 層は 256 エキスパート（上位 8）と共有 1、それに MTP 層。Abyss はモデル自身のコードから実装しました。エンジンの確認: 4 層だけの
Q8_0 のテストファイルで、モデルの計算を float64 で書いた参照に対する KL（英語・日本語・コードのプロンプト）。速度: RTX 5090
（Gen4 x4）、RAM 段 60 GB、iGPU レーンなし。

| ファイル（出どころ） | サイズ | 品質 | 速度 | 用途 |
| --- | ---: | --- | --- | --- |
| `32G96G`（こちらのもの: [zephel01/Xing4.1-Preview-32G96G-GGUF](https://huggingface.co/zephel01/Xing4.1-Preview-32G96G-GGUF)。公式の FP8 のチェックポイントを BF16 に戻して作成。MoE の 42 層すべての routed エキスパートを IQ2_XS（私たちの imatrix: 421,888 トークン。Xing のテンプレートで書いた日本語中心のチャット + 英 / 中 / 日 / コード / 数学）、ほかは Q8_0。MTP 層は希望するときだけ使う: `STRATA_DS32_MTP=1`） | 91.9 GB | 4 層のテストファイルでのエンジン: KL 0.00017（トークン経路もプロンプト経路も）。私たちの日本語の事実 12 問で 8 問（Q8_0 の元ファイルは 11 問）。小さなコードの課題 5 問すべて正しい | 生成 30.8 tok/s、4K のプロンプト 590 tok/s | 32 GB の GPU + 96 GB の RAM。未測定: ほかの GPU、AMD |

こちらの `32G96G` は `./setup-deepseek.sh --model xing41` の 1 行で入ります（ベータ、NVIDIA、GPU 1 枚、テキストだけ、文脈 32K。
パックと設定も作る。[MANUAL](MANUAL.ja.md#xing41-previewベータ)）。コーディングとエージェント向けのモデルです（作り手の
SWE-Bench Pro V2 Hard51 で 74.5、Terminal-Bench 2.1 で 80.8）。日本語の固有名詞に弱く（名前が崩れる。私たちの日本語の事実 12 問で
8 問）、モデルカードの対応言語も中国語と英語だけなので、日本語には DeepSeek V4.1 か Qwen3.8 のほうが向いています。ツール呼び出しは
まだ読めません。

### Qwen3.8-27B（dense、v1.3.138）

dense の Qwen3.5（llama.cpp の `qwen35`）: delta-net 48 層 + attention 16 層、全層が dense の FFN でエキスパートはなく、NextN ブロックで
下書きする。24 GB 以上の GPU はファイル全体を VRAM に置く。v1.3.140 から 12〜20 GB、v1.3.142 から 8 GB（8K）の GPU でも、入らない
FFN の行を RAM に置いて CPU が並行して計算する（RAM 32 GB）。品質: llama.cpp との KL（英語・日本語・コードの 3,071 位置）。速さは特に
書かない限り RTX 5090、4K のプロンプト + 512 トークン、3 回の中央値。派生モデルの 3 つは同じ形なので、setup は Qwen3.8-27B の表を使う。
[MANUAL](MANUAL.ja.md#qwen38-27bdense)。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `UD-Q4_K_XL`（[unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)。`--model qwen38-27b`） | 17.7 GB | KL 0.0025（1 トークンずつ）/ 0.0019（プロンプト経路） | 全部 VRAM: NextN 下書きあり 131.6 tok/s（採用 82%）、なし 72.7（llama.cpp 72.1）。プロンプト 3,100（v1.3.142）。VRAM 16 / 12 / 8 GB に制限: 下書きあり 71.0 / 28.4 / 15.5、なし 45.2 / 14.1 / 8.4（llama.cpp 38.4 / 13.9 / 8.0）。z-lab の DFlash 2 下書き役（v1.3.171、128K、1,200 トークン）: code 158.4 → 194.1 | **既定**。GPU 12〜32 GB ＋ RAM 32 GB |
| unsloth のほかのファイル（`--quant UD-IQ2_XXS` / `UD-IQ3_XXS` / `UD-Q6_K` / `Q8_0` など） | 7.21 / 10.93 / 21.98 / 29.05 GB | 同じファイルの llama.cpp との KL 0.0005〜0.0025 | 下書きあり、全部 VRAM / 12 GB / 8 GB: UD-IQ2_XXS 114 / 117 / 81、UD-IQ3_XXS 141 / 140 / 27、UD-Q6_K 110 / 19 / 13、Q8_0 108 / 12 / 11 | setup が GPU に全部載る最大のものを示す |
| OrcaCyber-Nano-1.0 `Mix-13G` / `Mix-15.7G`（[orcarouter/OrcaCyber-Nano-1.0](https://huggingface.co/orcarouter/OrcaCyber-Nano-1.0)、gated。`--model orcacyber-nano`、`--quant Mix-15.7G`、v1.3.234。[MANUAL](MANUAL.ja.md#まとめてセットアップ)） | 13.0 / 15.7 GB | 未計測 | Mix-13G、全部 VRAM、32K、512 トークン: コード 177.3 tok/s、日本語の文章 128.9（19.4 GB）。専用の DFlash 2 下書き役ありでコード 193.2（+9%、出力は同じ。21.8 GB）（2026-12-01）。Mix-15.7G は未計測 | 防御側のセキュリティ作業。画像は専用のエンコーダー |
| OrcaSAQ-2-Cyber-27B-Uncensored `SAQ2`（[orcarouter/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF](https://huggingface.co/orcarouter/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF)、gated。`--model orcasaq2-cyber-unc`、v1.3.234） | 15.7 GB | 未計測 | 同じ測り方で コード 181.4 tok/s、日本語の文章 123.8（20.9 GB、2026-12-01）。OrcaCyber-Nano の DFlash 2 では速くならない（181.4 → 179.8） | 作者が拒否を取り除いたもの。テキストのみ |
| Qwen3.8-27B-Uncensored-Cyber `Q4_K_M` / `Q8_0`（[philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF](https://huggingface.co/philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF)。`--model qwen38-27b-cyber`、`--quant Q8_0`、v1.3.243） | 19.0 / 28.6 GB | Abyss のセキュリティ 30 問で 30 問、拒否 0。思考が長い（平均 5,003 トークン、5 問は 8K まで使った）。KL は未計測 | 全部 VRAM、32K、512 トークン、greedy、コード / 日本語: 73.3 / 71.9、55.6 / 56.5 tok/s。v1.3.244 からリポジトリの NextN の別ファイル（1.68 GB）で下書き（採用 71〜74%、出力は同じ）: 102.8 / 116.0（23.8 GB）、79.2 / 93.1（30.1 GB） | 作者が拒否を取り除き、セキュリティ向けに学習したもの。v1.3.277 から画像も読む（専用の mmproj） |

### Ternary Bonsai 2.5 27B（ベータ、v1.3.205）

prism-ml の Ternary-Bonsai-2.5-27B。Qwen3.8-27B の重みを 3 値にして、ブロックごとの Hadamard の基底で持つモデル（[MANUAL](MANUAL.ja.md#ternary-bonsai-25-27bベータ)）。
v1.3.277 から画像も読みます: リポジトリの BF16 の mmproj（量子化なし、Qwen3.8-27B と同じテンソル）を strata-vision で動かす。PTQ1_0 で
新聞の見出しを一字一句読み、写真を英語と日本語で説明できた。
品質: 英語・日本語・コードの 3,071 位置（`bench/qwen35dense/score.ids`）の SCORE、同じエンジンで Qwen3.8-27B Q8_0 に対する KL。
速さ: RTX 5090、iGPU レーンなし、4K のプロンプト + 512 トークン、3 回の中央値（`bench/bonsai/speed.txt`）。

| ファイル | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `PTQ1_0`（[prism-ml](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)、MTP ブロックつき） | 6.23 GB | Q2_0 とロジットが同じ（KL 0.000000）。Q8_0 との KL 0.405、上位 1 位の一致 75.6%、nll 2.021（Q8_0 は 1.671）。英語・日本語・コード・ツール呼び出し・推論ありの貪欲の回答は正しい | 生成は MTP ありで 185.3 tok/s（採用 82%）、なしで 125.5。プロンプト 3,162 tok/s。上限 12 / 8 GB で 185.7 / 178.6。prism-ml のカード（自前の実行系）: 約 163〜174 / 305 | **既定**: 8 GB の GPU からすべて VRAM に載る（8K。16 GB で 128K） |
| `Q2_0`（同じリポジトリ、MTP ブロックなし） | 7.67 GB | PTQ1_0 と同じ重み（全部の値を比べた） | 生成 130.6 tok/s（下書きなし）、プロンプト 3,313 | PTQ1_0 を使わないとき。MTP の下書きなし |
| 比較用: Qwen3.8-27B unsloth の `UD-Q4_K_XL` | 17.7 GB | Q8_0 との KL 0.0067、96.4% | 137.4 / 76.8 tok/s（MTP あり / なし）。上限 12 / 8 GB で 28.0 / 15.6 | [Qwen3.8-27B](MANUAL.ja.md#qwen38-27bdense) |

### Loyal 6GB（ベータ）

LoyalAI の Loyal 6GB。Qwen3.8-27B を 3 値の重みで学習し直し、Ternary Bonsai と同じくブロックごとの Hadamard の基底で持つ
モデル。ただし重みは TQ1_0 のブロックで、符号は変換のあとに掛けます（[MANUAL](MANUAL.ja.md#loyal-6gbベータ)）。セットアップは
TQ1_0 のテンソルを一度 PTQ1_0 に書き直し（`tools/tq1_repack.py`、値は同じ）、下書きは Qwen3.8-27B の NextN ブロックでします
（ファイルには入っていない）。
品質: 英語・日本語・コードの 3,070 位置の SCORE。速さ: RTX 5090、iGPU レーンなし、4K のプロンプト + 512 トークン、3 回の中央値、
文脈 128K。

| ファイル | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `loyal-6gb.gguf`（[LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb)。`--model loyal6gb`） | 6.16 GB（PTQ1_0 の写しは 6.35 GB）+ NextN のファイル 1.37 GB | プロンプト経路とトークン経路の KL 0.00023、同じ最上位 99.45%。CPU レーンと GPU の KL 0.00023。英語・日本語・コード・ツール呼び出し・推論ありの貪欲の回答は正しく、下書きのありなしで同じ。llama.cpp（パッチあり）とは未比較 | 生成は NextN ブロックありで 144.1 tok/s（採用 66%）、なしで 120.9。プロンプト 3,734 tok/s。上限 8 GB（8K）で 149.9 | 8 GB の GPU からすべて VRAM に載る（8K。16 GB で 128K） |
| `loyal-6gb-CHiPS-Abliterated.gguf` / `-Q8_0-edits.gguf`（[Kujirachan の CHiPS-Abliterated](https://huggingface.co/Kujirachan/Loyal-6GB-CHiPS-Abliterated-GGUF)。拒否を減らしたプレビュー。`--model loyal6gb-chips`、`--quant Q8_0-edits`） | 6.16 / 6.37 GB + 同じ NextN のファイル | プロンプト経路とトークン経路の KL 0.00026 / 0.00025。元との KL 0.0142 / 0.0075（同じ最上位 94.8 / 96.3%）、nll 2.207 / 2.200（元は 2.196）。英語・日本語・コード・ツール呼び出しの貪欲の回答は正しい。拒否はここでは未測定（[MANUAL](MANUAL.ja.md#loyal-6gb-chips-abliteratedベータ)） | 文脈 8K、元（176.2）と並べて: 生成は NextN ありで 183.7 / 180.8 tok/s、なしで 135.5。上限 8 GB で 173.2 | Loyal 6GB と同じ |

### 9B の dense モデル（Qwen3.5-9B の形）

どれも Qwen3.5-9B と同じ形の dense の `qwen35` 経路で動く（SenseNova-Loop-9B はループする形）。テキストのみ（SenseNova-Loop-9B は v1.3.277 から画像も読む: sensenova の mmproj を `abyss-vision` で）、GPU 1 枚。速さは RTX 5090。
QSA の 3 つは full attention 8 層のうち 7 層を indexer で動かし、品質は同じファイルを dense（`STRATA_Q35_QSA=0`）で動かしたものとの
128K での比較。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| Qwen3.5-9B QSA `Q4_K_M` / `Q8_0`（[zephel01/Qwen3.5-9B-QSA-GGUF](https://huggingface.co/zephel01/Qwen3.5-9B-QSA-GGUF)、ベータ、v1.3.162。`--model qwen35-9b-qsa`、setup は v1.3.163。[MANUAL](MANUAL.ja.md#qwen35-9b-qsa)） | 5.9 / 9.9 GB | dense との KL 0.032（エージェントの記録を除く。含めて 0.042）。学習に入れていない 8 本のうち 6 本で nll が dense の +2% 以内（日本語 1 本が +3.1%）。125K のニードル 4/4 | Q4_K_M、128K のプロンプト + 256、NextN 下書きあり: 生成 132 → 240 tok/s（dense → QSA）、プロンプト 6,018 → 5,546。11 GB に制限しても 128K で 245 | GPU 11 GB 以上 |
| Ornith-1.5-9B QSA `Q4_K_M` / `Q8_0`（[zephel01/Ornith-1.5-9B-QSA-GGUF](https://huggingface.co/zephel01/Ornith-1.5-9B-QSA-GGUF)、ベータ。`--model ornith-9b-qsa`、v1.3.166。[MANUAL](MANUAL.ja.md#ornith-15-9b-qsa)） | 5.9 / 9.9 GB | dense との KL 0.141（Q4_K_M）。125K のニードル 4/4 | Q4_K_M、128K、下書きあり: 生成 138.1 → 214.8 tok/s、プロンプト −7.9% | GPU 11 GB 以上 |
| MiMo-V2.6-Distill-Qwen-9B `Q4_K_M` / `Q8_0`（[bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF)。`--model mimo-9b`、v1.3.168。[MANUAL](MANUAL.ja.md#mimo-v26-distill-qwen-9b)） | 5.8 / 9.5 GB | 未計測 | Q4_K_M、4K / 32K: n-gram の下書きだけで 217 / 186 tok/s、Qwen3.5-9B の NextN ブロックで下書きして 273 / 228（採用 76〜78%。ファイル自身にはない）。128K は 117.5 / 126.0 | GPU 11 GB 以上 |
| MiMo-V2.6-Distill-Qwen-9B QSA `Q4_K_M` / `Q8_0`（[zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF](https://huggingface.co/zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF)、ベータ。`--model mimo-9b-qsa`、v1.3.170。[MANUAL](MANUAL.ja.md#mimo-v26-distill-qwen-9b-qsa)） | 5.9 / 9.6 GB | dense との KL 0.124 / 0.105（Q4_K_M / Q8_0。エージェントの 2 本を除く）。125K のニードル Q4_K_M 4/4、Q8_0 3/4（dense も同じ答え） | 129,872 トークンのプロンプト + 256、借りた下書きブロックあり: Q4_K_M 126.4 → 208.0 tok/s、Q8_0 124.2 → 180.7。32K（QSA）で 287.8 / 226.2 | GPU 11 GB（32K）/ 12 GB（128K） |
| Cyber-Ornith-1.5-9B-OBLITERATED `i1-Q4_K_M` / `i1-Q6_K`（[mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF](https://huggingface.co/mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF)。`--model cyber-ornith-9b`、`--quant i1-Q6_K`、v1.3.243。[MANUAL](MANUAL.ja.md#まとめてセットアップ)） | 5.6 / 7.4 GB | Abyss のセキュリティ 30 問で 24 問（コードレビュー 12 問のうち CWE を挙げたのは 7 問）、拒否 0。KL は未計測 | 32K、512 トークン、greedy、n-gram の下書き、コード / 日本語: 221.6 / 240.5、178.9 / 207.6 tok/s（11.0 / 12.4 GB、2026-12-03） | 作者が拒否を取り除いたセキュリティ向け。GPU 11 GB 以上 |
| SenseNova-Loop-9B `Q4_K_M` / `Q3_K_M` / `Q4_0` / `Q8_0`（[guideboardlabs/SenseNova-Loop-9B-GGUF](https://huggingface.co/guideboardlabs/SenseNova-Loop-9B-GGUF)。`--model sensenova-loop-9b`、v1.3.169。[MANUAL](MANUAL.ja.md#sensenova-loop-9b)） | 5.6 / 4.6 / 5.3 / 9.5 GB | モデル自身の llama.cpp fork との KL（Q4_K_M）: 英語 0.0091、日本語 0.0093、中国語 0.0060、コード 0.0050。日本語の回答に中国語の語がときどき混じる（8 問中 3 問。モデル自身の癖） | Q4_K_M、n-gram の下書き: 4K / 32K / 128K で 102.3 / 96.6 / 62.6 tok/s、プロンプト 5,120 / 5,045 / 3,553。Q4_0 は 4K / 32K で 120.3 / 101.1 | 32K は GPU 10 GB、128K は 14 GB |

### Qwen3.8-Flash-Next（qwen4exp）

v1.3.277 から画像も読みます（unsloth の mmproj-BF16 を `abyss-vision` で。NVIDIA。16G64G で新聞の見出しを読み、写真を英語と日本語で
説明できた）。詳細、pack、ドラフターは [docs/qwen38](qwen38/README.ja.md)。KL は特に書かない限り NVFP4 教師との比較（seq 0〜9、
コンテキスト 2,048）。速さは 4K のプロンプトで 512 トークン、3 回の中央値、MTP ドラフターあり、RTX 5090（PCIe Gen4 x4）+
RAM 94 GB、iGPU レーンなし。

| ファイル（入手先） | サイズ | 品質 | 速さ | おすすめ |
| --- | ---: | --- | --- | --- |
| UD 3.1 `UD-IQ4_XS`（[unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)） | 93.7 GB | KL 0.077（同じファイルの llama.cpp は 0.076） | 32 GB: 117.0、16 GB: 80.9（v1.3.115） | 32 GB + 96 GB で品質重視 |
| UD 3.1 `UD-IQ3_XXS`（unsloth） | 83.6 GB | KL 0.099 | 32 GB: 133.0、16 GB: 87.4（v1.3.115） | 速さと品質の釣り合い |
| UD 3.1 `UD-IQ1_M`（unsloth） | 68.0 GB | KL 0.190 | 32 GB: 151.8、16 GB: 77.0（v1.3.115） | いちばん小さく速い |
| `16G64G`（[zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF)、ベータ） | モデルカード参照 | KL 0.083 | 32 GB: 162.5、16 GB: 103.3（v1.3.225、RAM 123 GB）。DGX Spark 47.05（v1.3.113） | GPU 16 GB + RAM 64 GB |
| `12G32G` L448（[zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF)、512 個中 448 個のエキスパート、ベータ） | 67.5 GB | 本ページの尺度では未計測 | 本ページの尺度では未計測 | GPU 12 GB + RAM 32 GB |
| ISTA-DASLab GSQ-RCO `IQ3_S` | 83.6 GB | llama.cpp との KL 0.026（R9700、v1.3.76） | 5090、コンテキスト 32K: `--bench` 128.5〜129.5（v1.3.87）。プロンプト 8K 2,240〜2,376、32K 3,002〜3,027（v1.3.88） | – |
| magnitudedev `NVFP4` | 127.8 GB | llama.cpp との KL 0.015 / 0.018（トークン経路 / プロンプト経路） | 5090 + 96 GB: swe 3 問 105.3、32K プロンプト 2,515（v1.3.101） | Blackwell の FP4 でプロンプト経路 |

### Qwen4-35B-A3B（ベータ、v1.3.245）

Qwen の Qwen4-35B-A3B（Apache-2.0、`qwen4exp`。Qwen3.8-Flash-Next と同じ形の小さい版）。v1.3.260 から画像も（unsloth の mmproj-BF16、NVIDIA）。1 層目の n-gram（PLE）テーブル
（IQ4_NL で 11.5 GB）は VRAM に載せず、RAM に余裕があれば RAM（v1.3.252）、なければ SSD から読む。2 つのリポジトリは 2026-12-07 に
作り直され、v1.3.258 から新しいコミットに固定（unsloth のファイルは Qwen が更新した MTP ブロック入り、ggml-org は 3 分割）。
品質: ggml-org の Q8_0（llama.cpp のダンプ）に対する KL（英語・日本語・コード・Markdown 各 512 トークン）。ドラフター（DFlash 2 / MTP /
n-gram）ごとの表と 16 GB に制限した値は [MANUAL](MANUAL.ja.md#qwen4-35b-a3bベータ)。

| ファイル（入手先） | 大きさ | 品質 | 速さ | 向き |
| --- | ---: | --- | --- | --- |
| `UD-Q4_K_XL`（[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)、shard 1 と `engram/` のテーブル。`--model qwen4-35b`） | 25.1 GB ＋ テーブル 11.5 GB（2026-12-28 の Dynamic v3.5。その前は 24.7） | v3.5: KL 0.040、1 つ前のファイルは 0.044（4 つの文章）。2026-12-04 のファイル: KL 0.047、1 位の一致 92.9%（v1.3.250） | RTX 5090、全部 VRAM（約 25 GB）、4K のプロンプト + 512、3 回の中央値: 220.9 tok/s（2026-12-04）。v1.3.258（新しいファイル、32K、greedy 512 トークン、3 ラウンドの中央値）: コード n-gram 266.0 / DFlash 2 364.2 / MTP 355.3、日本語 DFlash 2 269.8 / MTP 272.6 | **既定**。32 GB の GPU（setup は DFlash 2 を書く。`--mtp` で MTP） プロンプトの読み込みは v1.3.304 から: 5K トークン 11,230 tok/s、36K 12,320 tok/s（v1.3.303 は 4,710 / 4,050）。 |
| `UD-IQ2_XXS`（unsloth。`--quant UD-IQ2_XXS`） | 11.9 GB ＋ テーブル 11.5 GB（Dynamic v3.5 の 1 つ前のファイル） | KL 0.171（4 つの文章。v3.5 のファイル（12.4 GB）は 0.204 なので、セットアップはこちらのまま）。2026-12-04 のファイル: KL 0.216、82.5%（v1.3.250） | 約 12 GB、同じ測り方で 240.5（2026-12-04）。setup が書く MTP（v1.3.250、前の MTP ブロック、5 回の中央値）: 日本語 264.9、4K のあと 282.1、コード 293.1 | 16 GB の GPU（setup は MTP を書く） |
| `Q4_K_M`（[ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)、3 分割、テーブルは IQ4_NL。`--model qwen4-35b-ggml`） | 32.9 GB | 未計測 | v1.3.258（新しい 3 分割、2 回ずつ）: コード n-gram 251.0 / DFlash 2 330.8、日本語 245.4 / 251.2、4K のあと 238.0（n-gram、`STRATA_DETERMINISTIC=1`）、4K のプロンプト 3,689 tok/s。以前の 1 ファイル版（36.0 GB）は 222.0、約 23 GB（2026-12-04） | ファイルに MTP ブロックはない（別ファイルを手で入れる） |
| `Q8_0`（ggml-org。`--quant Q8_0`） | 49.0 GB | KL の基準 | 未計測 | NVFP4 の変換の `--meta` 用 |
| Dark-Frost-35B `UD-IQ4_XS`（[Blackfrost-AI/Dark-Frost-35B-GGUF](https://huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF)、実験版、1 層目の PLE の橋渡しを調整。先にリポジトリの条件に同意する。`--model dark-frost-35b`、v1.3.259） | 20.5 GB ＋ テーブル 11.5 GB | KL は未計測。英語・日本語・コードのチャットの答えは正しい | v1.3.259（32K、greedy 512、2 回の平均）: コード n-gram 260.2 / MTP 356.1 / DFlash 2 339.7、日本語 256.1 / 280.0 / 260.3、4K のプロンプト 3,651 tok/s、約 24 GB | 32 GB の GPU（setup は MTP を書く） |
| LangCohesive v3.7 `Q4_K_M-Pro`（[pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF](https://huggingface.co/pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF)、テーブル（Q5_0）入りの 1 ファイル、前の MTP ブロック。`--model langcohesive-35b`、v1.3.259） | 36.6 GB | KL は未計測。英語・日本語（ビジネスメール）・コードのチャットの答えは正しい | 同じ測り方で: コード 282.6 / 330.0 / 371.6、日本語 272.7 / 284.4 / 276.8、4K のプロンプト 3,691 tok/s、約 26 GB | 32 GB の GPU（setup は DFlash 2 を書く） |
| GSQ-RCO `IQ3_XXS` / `IQ2_S` / `IQ3_S`（[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)、shard 1 とリポジトリの Q8_0 の n-gram テーブル。`--model qwen4-35b-gsq`、v1.3.260） | 15.5 / 13.4 / 16.6 GB ＋ テーブル 21.8 GB | KL は未計測。テスト画像とチャットの答えは正しい | v1.3.260（32K、greedy 512、2 回の平均）、n-gram / MTP / DFlash 2: IQ3_XXS コード 286.6 / 383.1 / 381.2、日本語 279.4 / 296.4 / 290.7、約 19 GB。IQ2_S 300.4 / 398.2 / 410.7、288.2 / 309.6 / 307.1、約 17 GB。IQ3_S 281.6 / 337.4 / 312.1、276.9 / 301.1 / 295.6、約 20 GB | 24 GB の GPU（IQ2_S は 20 GB）。setup は MTP を書く |
| Qwen4-35B-A3B-ja-clean `UD-Q4_K_XL` / `UD-IQ2_XXS`（[satost112/Qwen4-35B-A3B-ja-clean](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)。日本語向けに 17 テンソルを学習し直したもの。unsloth のファイルに上書き。`--model qwen4-35b-ja`、v1.3.261） | 24.8 / 12.1 GB + テーブル 11.5 GB | KL 0.107 / 0.272（意図した変化。日本語の ja は 0.220 / 0.448）。日本語の回答への簡体字の混入 44.0% → 0.7%（skillbridge の開発用 300 問。[MANUAL](MANUAL.ja.md#qwen4-35b-a3bベータ)） | n-gram / MTP / DFlash 2：コード 257.5 / 342.5 / 333.6、日本語 253.8 / 266.4 / 261.2、約 28 GB。IQ2_XXS 286.9 / 347.0 / 338.9、280.6 / 284.5 / 291.2、約 16 GB | 日本語のチャット。setup は MTP と `ja-auto` を書く |
| Qwen4-35B-A3B-Uncensored `AD-IQ4_XS` / `AD-IQ3_S` / `AD-IQ2_XXS` / `AD-Q4_K_M`（[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)。作者が拒否を取り除いたもの。Repair LoRA は setup が足し込む。`--model qwen4-35b-unc`、v1.3.264） | 22.6 / 19.6 / 11.6 / 24.5 GB + テーブル 11.5〜14.1 GB | 同じファイルの llama.cpp との KL 0.024 / 0.037 / 0.061 / 0.023（llama.cpp の CPU と CUDA の差 0.026〜0.035。[MANUAL](MANUAL.ja.md#qwen4-35b-a3bベータ)） | n-gram / MTP：コード 262.9 / 300.0、日本語 260.1 / 267.2、約 26 GB。AD-IQ3_S 約 23 GB、AD-IQ2_XXS 約 16 GB、AD-Q4_K_M 約 28 GB | 制限の少ないチャット。setup は MTP を書く |
| Agnes-3.1-Flash `Q4_K_M` / `IQ3_S` / `IQ2_XXS`（[Numaro/Agnes-3.1-Flash-NumaroQ-GGUF](https://huggingface.co/Numaro/Agnes-3.1-Flash-NumaroQ-GGUF)。`--model agnes31-flash`、v1.3.334） | 26.0 / 18.8 / 11.9 GB + テーブル 11.5 GB | Q8_0 との KL 0.031 / 0.071 / 0.335（[MANUAL](MANUAL.ja.md#qwen4-35b-a3bベータ)） | MTP：Q4_K_M 日本語 250〜278、コード 450、約 31 GB。IQ3_S 250〜278、411、約 24 GB。IQ2_XXS 322〜365、327、約 17 GB | チャット、コード、画像、ツール。setup は MTP を書く |
| Agnes-3.1-Flash abliterated GSQ-RCO `Q4_K_XL` / `Q3_K_XL` / `IQ2_S`（[genomechan](https://huggingface.co/genomechan/Agnes-3.1-Flash-abliterated-GSQ-RCO-GGUF)。`--model agnes31-flash-abl`、v1.3.337） | 25.8 / 19.1 / 13.0 GB + テーブル 21.8 GB | 編集前の Q8_0 との KL 0.065 / 0.143 / 0.394 | MTP：Q4_K_XL 日本語 242〜274、コード 395、約 31 GB。Q3_K_XL 251〜286、404、約 20 GB。IQ2_S 257〜380、364、約 14 GB | チャット、コード、画像、ツール。setup は MTP を書く |
| Agnes-3.1-Pro `67G`（[Me-Daniel/Agnes-3.1-Pro-GGUF](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF)。`--model agnes31-pro`、v1.3.336） | 67.9 GB + テーブル 28.8 GB | Q8_0 との KL 0.090、top-1 87.8%。日本語 23 / 24、コード 10 / 10。56K までの needle 6 / 6 | DFlash 2：32 GB で日本語 127〜131、コード 183。24 GB + エキスパート用 RAM 46 GB で 104〜110、121 | 速度優先。GPU 24 GB + RAM 64 GB |
| Agnes-3.1-Pro `Q4_K_M`（[zephel01/Agnes-3.1-Pro-GGUF](https://huggingface.co/zephel01/Agnes-3.1-Pro-GGUF)。`--model agnes31-pro`、v1.3.336） | 114.3 GB（28.8 GB のテーブル込み） | Q8_0 との KL 0.043、top-1 92.0%。日本語 22 / 24、コード 10 / 10。56K までの needle 6 / 6 | DFlash 2：32 GB で日本語 108〜109、コード 134。エキスパート用 RAM 62 GB で 107、107 | 品質優先。GPU 32 GB + RAM 96 GB |

v1.3.258 の計測では、unsloth の UD-Q4_K_XL の 4K のプロンプトが 1,028〜1,494 tok/s で、[MANUAL](MANUAL.ja.md#qwen4-35b-a3bベータ) の約 3,600
（2026-12-04）より遅かった（v1.3.255 でも同じ。原因は未確認）。ggml-org の Q4_K_M は 3,689 で MANUAL どおり。

## 2. GPU 別の参考ベンチマーク（作者の環境）

RTX 5090 の v1.3.38 までの値は **2026-10-23 の SSD 交換より前**（ORICO 約 3.4 GB/s）。5090 は 2026-10-31 に戻し、v1.3.82
以降の行は NM790 での値です。V4.1 の ISTA と UD-IQ1_S は 5090 で測り直していません。
8060S の PC はもうありません。5090 の列の v1.3.225 の値は 2026-11-28、RAM 123 GB、iGPU レーンなしで測りました。

| モデル / ファイル | 項目 | RTX 5090 + 8060S レーン | AI PRO R9700 単体（CPU レーン） | R9700 + 8060S レーン | RTX 3090（USB4）+ レーン |
| --- | --- | --- | --- | --- | --- |
| V4 0731 UD-Q2_K_XL | 1 トークンずつ | 92〜95（v1.3.21〜27）。レーンなし・Q8_0 の attention: 文章 / コード 72.8 / 67.0（v1.3.225） | 46.1〜46.5（v1.3.41） | 52.2〜52.9（v1.3.40） | 54.4〜56.5（v1.3.27） |
| | swe 6 問 | 104.8（v1.3.27） | 48.4、DSpark 61.9（v1.3.43） | 51.7、DSpark 67.3（v1.3.43） | 57.9（v1.3.27） |
| | swe 60 問 × 5 | 106.7（v1.3.27） | 未計測 | DSpark 70.2（v1.3.43 直前） | 未計測 |
| | prompt 8K | 1,630〜1,760（v1.3.16〜18、サーバーの 2 回目）。レーンなし・CLI の 1 回目: 1,287（v1.3.225） | 844（v1.3.41） | 866〜995（v1.3.40） | 765〜864（v1.3.27） |
| V4 0731 huihui Q2 | swe 6 問 | 91.1（v1.3.27） | 33.9（v1.3.39） | 38.1（v1.3.39） | 49.1（v1.3.27） |
| V4.1 nazeshinjite Q2 + TAIL_SKIP（KL 0.241） | 1 トークンずつ | 27.9（v1.3.31） | 未計測 | 19.7（v1.3.46） | 未計測 |
| | swe 60 問 × 5 | 50.6（v1.3.33） | 未計測 | 未計測 | 未計測 |
| V4.1 UD-IQ1_S + TAIL_SKIP（KL 0.359） | 1 トークンずつ | 45.6（v1.3.38） | 未計測 | 31.9（v1.3.46） | 未計測 |
| | swe 8 問（NM790） | 未計測 | 未計測 | 43.7（+ affinity、KL 0.3573）、DSpark 54.4（2026-10-24） | 未計測 |
| V4.1 ISTA IQ2_XXS + TAIL_SKIP（KL 0.3266） | swe 8 問（NM790） | 未計測 | 未計測 | 42.2 / 41.3、DSpark 48.3 / 47.3（2026-10-24） | 未計測 |
| V4.1 UD-IQ2_XXS、コンテキスト 64K | 生成 / 8K prompt（DSpark なし） | レーンなし、RAM 層 98 GB: 39.8（TAIL_SKIP 50.5）/ 515（v1.3.225）。`--bench` 23.1 / 357（v1.3.82）、22.9 / 360（v1.3.87） | 未計測 | 未計測 | 未計測 |
| | swe 3 問、普段の設定 + DSpark | 51.0（v1.3.89） | 未計測 | 未計測 | 未計測 |
| GLM Maya-S-v2 | 1 トークンずつ | 64.7〜75.4（v1.3.27）。`--bench` 64.0〜64.6（v1.3.82〜87）。レーンなし: 53.6（RAM 層は既定）/ 50.6（`RAM_GB=60`）（v1.3.225） | 未計測 | 34.3〜38.3（v1.3.40） | 40.5〜42.4（v1.3.27） |
| | swe 6 問 | 64.1（v1.3.27） | 25.8（v1.3.39） | 35.8（v1.3.39） | 39.7（v1.3.27） |
| | prompt 8K | 1,112（RAM 層は既定）/ 1,106（`RAM_GB=60`）（v1.3.225、レーンなし） | 未計測 | 未計測 | 未計測 |
| GLM EXL3 sc_2.10bpw | 1 トークンずつ | 約 53（v1.3.36） | 未計測 | 未計測 | 未計測 |
| GLM exlr8 K2 | 1 トークンずつ | 未計測 | 未計測 | 約 22.9（2026-10-24） | 未計測 |
| GLM exlr8 K3 | 1 トークンずつ | 未計測 | 未計測 | 約 11.2（2026-10-24） | 未計測 |
| Ornith UD-Q4_K_XL + NextN | コード / 文章 | 未計測 | 42 / 39（v1.3.46） | 59 / 50（v1.3.46） | 未計測 |
| | swe L7 | 未計測 | 未計測 | 54.9（v1.3.49） | 未計測 |
| Qwen3.8 ISTA IQ3_S + MTP | `--bench` の生成 | 128.5〜129.5（v1.3.87） | 未計測 | 文章 51 / コード 77（v1.3.76） | 未計測 |
| Qwen3.8 16G64G + MTP | 4K プロンプト、512 トークン | 32 GB で 162.5、16 GB で 103.3（v1.3.225、レーンなし） | 未計測 | 未計測 | 未計測 |

V4.1 の R9700 の 1 トークンずつの値は 8 系列の平均で、ORICO の SSD（2026-10-22）。swe 8 問は NM790 に替えた後。
R9700 単体の UD-IQ1_S は 1 トークンずつ約 22.7 tok/s（44.0 ms、v1.3.46。TAIL_SKIP の有無は記載なし）。
5090 + 3090 で層を分けると 5090 1 枚より遅い（87〜90 tok/s、v1.3.25 前後）。

### DGX Spark

レンタルの DGX Spark（GB10、共有メモリ 128 GB）、Abyss v1.3.113〜v1.3.114（2026-11-05 / 06）
（[DGX Spark](DGX-SPARK.ja.md)）:

| モデル / ファイル | 生成 | prompt |
| --- | --- | --- |
| Qwen3.8 16G64G + MTP（v1.3.113） | 47.05 tok/s（CLI、4K、512 トークン × 3 回の中央値。なしで 31.2）。サーバー経由で 43〜54 | 8K 約 1,040 tok/s |
| GLM-5.3-Flash Maya-S-v2 IQ2_XXS / unsloth UD-IQ2_XXS | 19〜20 tok/s（ここでは MTP ドラフターの効果なし） | 8K 730〜750 tok/s。CLI で 32K 675〜796 |
| DeepSeek V4 0731 | 21.0 tok/s、DSpark ありで 22.8（下書きの採用率 78%） | 8K 814 tok/s |
| DeepSeek V4.1 Compact JA256（207 GB、メモリに収まらない） | 約 18 tok/s | 未計測 |

同じ Spark の llama.cpp（8K prompt、コンテキスト 4K 分を埋めた状態）: V4 0731 は 20.2 tok/s / prompt 360、GLM は 19.3 / 321。
Abyss は生成が同じかそれより速く、prompt は約 2.3 倍速く読みます。既知の問題（未解決、Spark だけで出る）: サーバー経由では
32K〜121K の prompt が約 120〜130 tok/s で、CLI の 675〜796 より遅くなります。調査中です（RTX 5090 では出ません）。
v1.3.115 から、ほかのプロセスが共有メモリを 16 GB より多く使っていて、そのためにエキスパートが収まらないときは、エンジンは
起動しません（`STRATA_GLM_UMA_SHARE=1` で起動を続け、`STRATA_GLM_UMA_OTHERS_GB` で上限を変えられます）。

## 3. ユーザー報告（参考）

GitHub の issue で利用者が報告した値です。**利用者が測ったもので、作者は再現していません。** 測り方（プロンプトの長さ、
`glm stat` の値か通しの値か）は報告ごとに違うので、上の表とは直接比べられません。

| issue | PC | Abyss | モデル / ファイル | 設定 | 生成 tok/s |
| --- | --- | --- | --- | --- | --- |
| #8 | RX 9070 XT 16 GB + Ryzen 7 7800X3D + DDR5 64 GB、PCIe 4.0 NVMe、Linux（Docker、ROCm 10） | v1.3.44 | V4 0731 UD-Q2_K_XL | TAIL_SKIP なし、DSpark なし | 18.3〜18.4（温まった後）、8.8K prompt の後 16.7。prompt 133〜148 |
| #8 | 同上 | v1.3.44 / v1.3.46 | 同上 | `TAIL_SKIP=3` + `_DISK=1`（V4 での KL は未計測。V4.1 では 0.229 → 0.241） | 23.7〜24.1。同じ話題が続くと 29〜31（v1.3.46 の RAM fill で省く数 -40%、速さは同じ） |
| #8 | 同上 | v1.3.44 | GLM Maya-S-v2 IQ2_XXS | 既定 | 10.3〜10.6 |
| #8 | 同上 | v1.3.46 | Ornith UD-Q4_K_XL / UD-IQ3_XXS | `TAIL_SKIP=3` + `_DISK=1`（KL 未計測）、NextN（v1.3.49 で直したバグのある版）、iGPU なし | 文章 20.8 / 21.9、コード 25〜29 / 34〜39 |
| #11 | 同じ PC（7800X3D の iGPU は BIOS で無効、PCIe Gen5 x16）、Linux（ROCm 10 のコンテナ） | v1.3.53 | V4.1 1017 ISTA GSQ-RCO IQ2_XXS、128K、`RAM_GB=44` | `TAIL_SKIP=3` + `_DISK=1`。レーン有効（不具合）/ `STRATA_GLM_IGPU=0` | 初回 18.3 / 26.3。同じ話題 22.9〜24.0 / 31.3〜31.5。新しい話題 17.7〜17.9 / 18.7〜20.9。10K のプロンプト後 18.0 / 20.3 |
| #11 | 同上 | v1.3.53 | Ornith UD-IQ3_XXS、128K、思考なし | レーン有効（不具合）/ `STRATA_GLM_IGPU=0` | 25.9〜28.0 / 39.1〜39.3 |
| #11 | 同上、ROCm 7.2.1 のコンテナ（`ABYSS_OLD_ROCM=1`） | v1.3.53 | Ornith UD-IQ3_XXS | `STRATA_GLM_IGPU=0`（7.2.1 ではレーン有効だと全リクエストが失敗。v1.3.54 で修正） | 32〜35（短い回答） |
| #5 | RX 7900 XT 20 GB + i7-14700K + DDR4 128 GB、Windows 11（TheRock 7.14.1） | v1.3.30 → v1.3.46 | V4 0731 UD-Q2_K_XL、64K | `TAIL_SKIP=0` | 13.71 → 12.56 |
| #5 | 同上 | v1.3.30 → v1.3.46 | 同上 | `TAIL_SKIP=1`、`LANE=8`、`PIN=0-15`（KL 未計測、品質の変化は大きい） | 28.20 → 32.86 |
| #5 | 同上 | v1.3.30 → v1.3.46 | 同上、256K | `TAIL_SKIP=4`（KL 0.0226、5090 で計測） | 17.77 → 16.40 |
| #5 | 同上 | v1.3.30 → v1.3.46 | V4.1 nazeshinjite Q2、RAM 層 85 GB | `TAIL_SKIP=4` + `_DISK=1`（KL 0.235） | 10.55 → 10.12 |
| #9 | 同上 | v1.3.46 + 利用者自身のパッチ（本家に入っていない） | V4 0731 UD-Q2_K_XL | `TAIL_SKIP=1` / `=4` / `=0`（=1 の KL 未計測、=4 は 0.0226） | 約 53〜55 / 約 35 / 約 18（パッチ前 約 36.8 / 16.5 / 10.7） |
| #9 | 同上 | 同上 | V4.1 nazeshinjite Q2 | `TAIL_SKIP=2` + `_DISK=1`（KL 未計測）/ `TAIL_SKIP=0` | 約 44.0 / 約 35.8 |
| #1 | AI PRO R9700 + i5-14400F + RAM 128 GB、Ubuntu（ROCm 7.0、v1.3.42 から ROCm 10） | v1.3.20 | V4 0731 UD-Q2_K_XL | 既定 | 28.4〜31.1、温まると 36.6 |
| #1 | 同上 | v1.3.31 | 同上、393K コンテキスト | 既定 | 291K の prompt を 279 tok/s で読み、生成 19.5 |
| #1 | 同上 | v1.3.35 / v1.3.37 / v1.3.42 | V4.1 nazeshinjite Q2、RAM 層 80 GB | `TAIL_SKIP=3` + `_DISK=1`（KL 0.241） | 24〜28 / 30.5 / 22〜25。8K prompt 42〜48 → 60（v1.3.42） |
| #23 | RTX A2000 Laptop 8 GB + RAM 64 GB、PCIe Gen4 x8 | v1.3.82 より前 | GLM Maya-S-v2（IQ4_XS の dense pack）、Ornith IQ3_XXS-B | route より小さいエキスパートの置き場（8 スロット中 6） | GLM 4〜4.7（512 GB の SSD の読みが上限）。v1.3.82 でこうした置き場でも起動し、prompt をまとめて読めるようになった（[VRAM の小さいカード](SMALL-VRAM.ja.md)） |
| #31 | RTX 4090 + RAM 96 GB、Windows | v1.3.107 より前 | – | `STRATA_GLM_RAM_GB=72` | –（約 20K トークンからの prompt が失敗し、約 40K からエンジンが落ちた。v1.3.107 で、CPU 分担の pinned バッファが確保できないときは PCIe に回すようにした） |
| #35 | 16 GB の GeForce 2 枚 | v1.3.109〜v1.3.110 | Qwen3.8-Flash-Next、GPU 2 枚への分割 | `--layer-split 32` と 1 枚の比較 | –（長いリクエストで分割が 22% 速い。`auto` はまだ 1 枚を選ぶので、手で分ける） |
| #37 | DGX Spark | v1.3.113〜v1.3.114 | – | `./abyss.sh --check`、`--gpu-tune` | –（短くて正しい日本語の答えが `--check` で不合格になった。v1.3.114 で修正。`--gpu-tune` は v1.3.115 から手でビルドしたエンジンを見つける） |

#8 の行と #11 の「レーン有効」の行は、iGPU レーンが誤って 9070 XT 自身の上で動いた状態で測ったもの（iGPU が見えないとき、
レーンがエンジンのカードに落ちていた。issue #11、v1.3.54 で修正）。レーンを切ると V4.1 で約 30%、Ornith で 40〜50% 速い。

`./abyss.sh --gpu-tune` の報告（dense の Q6_K GEMV、1 回の合計 µs。小さいほど速い）:

| issue | GPU | Abyss | 4 warps / 1 行 1 warp | エンジンの選択 |
| --- | --- | --- | --- | --- |
| #10 | RX 9070 XT 16 GB（gfx1201）、Ryzen 7 7800X3D、RAM 62 GB | v1.3.53 | 868.0 / 537.8（大きい行列で 590 GB/s 前後） | 1 行 1 warp（最速と一致、変更なし） |

### 報告から言えること

- 16 GB のカードと 64 GB の RAM（#8）でも、V4 0731 は TAIL_SKIP なしで約 18 tok/s（レーンの不具合込み）。V4.1 の ISTA IQ2_XXS は
  TAIL_SKIP=3 で 19〜31 tok/s（#11、レーンなし）。
- ROCm 7.2.1 でも動く（同じ PC で Ornith 32〜35 tok/s、ROCm 10 では約 39。#11）。setup は ROCm 10 を求めるので、
  `ABYSS_OLD_ROCM=1` で通す。
- 128 GB の RAM（#1、#5）なら V4.1 の Q2 も動く。速さは SSD と RAM 層の大きさで決まる。
- `TAIL_SKIP=1` / `=2` の速さは KL を測っていない設定の値です。品質を比べるときは `=3`（V4.1、`_DISK=1` と一緒）か `=4` 以上を。
