<div align="center">

# Abyss

**50〜280 GB の MoE モデル — DeepSeek V4 / V4.1 Flash、GLM-5.3-Flash、Qwen3.8-Flash-Next、Qwen4、Ornith-1.5 — を、
家庭用の GPU 1 枚で動かす。エキスパートは VRAM・RAM・SSD に分けて置く。**

**v1.3.250: Qwen4-35B-A3B がモデル自身の MTP ブロックで下書きできるようになった（出力は同じ。UD-IQ2_XXS では setup の既定）。RTX 5090 で日本語と長い文書は DFlash 2 より速く、UD-Q4_K_XL のコードは DFlash 2 が速いまま（[どのドラフターを使うか](docs/MANUAL.ja.md#qwen4-35b-a3bベータ)）。**

**v1.3.245 で Qwen4-35B-A3B（ベータ）に対応。unsloth と ggml-org の GGUF が動き、n-gram テーブルは SSD から読む。v1.3.246 で RadixArk の DFlash 2 の下書きに対応し（出力は同じ）、RTX 5090 のコードで最大 374 tok/s。v1.3.248 から日本語も下書きなしより遅くならない。v1.3.249 で RadixArk の NVFP4 チェックポイントを GGUF に変換できるようになり（16 GB の GPU 向け。32 GB では UD-Q4_K_XL のほうが速い）、`--uncensor` が層ごとの方向に対応、日本語の作成用依頼文をリポジトリに同梱（[詳細](docs/MANUAL.ja.md#qwen4-35b-a3bベータ)）。**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20(x86__64%2C%20ARM64)%20%C2%B7%20Windows-lightgrey)
![CUDA](https://img.shields.io/badge/CUDA-13.x-76B900?logo=nvidia&logoColor=white)
![ROCm](https://img.shields.io/badge/ROCm-7%20(experimental)-ED1C24?logo=amd&logoColor=white)
![GPU](https://img.shields.io/badge/tested-RTX%205090%20%C2%B7%20RTX%203090%20%C2%B7%20AI%20PRO%20R9700%20%C2%B7%20Radeon%208060S%20%C2%B7%20DGX%20Spark%20(GB10)-76B900)
![Model](https://img.shields.io/badge/models-DeepSeek%20V4%20%2F%20V4.1%20%C2%B7%20GLM--5.3%20%C2%B7%20Qwen3.8%20%C2%B7%20Qwen4%20%C2%B7%20Ornith-4D6BFE)
[![Release](https://img.shields.io/github/v/release/zephel01/Abyss?label=release)](https://github.com/zephel01/Abyss/releases)

[English](README.md) · **日本語**

[PC に合うモデル](#pick-a-model) · [クイックスタート](#-クイックスタート) · [ディスク容量](#ディスク容量) ·
[性能](#-性能) · [マニュアル](docs/MANUAL.ja.md) · [更新履歴](CHANGELOG.md) · [クレジット](#-クレジット)

</div>

---

Abyss は、大きな MoE（Mixture of Experts）モデルを PC 1 台で動かす推論エンジン。よく使うエキスパートを VRAM に、
次に使うものを pinned RAM に、残りを NVMe SSD に置き、会話に合わせて入れ替える。GPU より大きいモデルでも、実用になる
速さで動く。ブラウザのチャットと、OpenAI / Anthropic 互換の API（思考とツール呼び出しに対応）が、すべて手元のマシンだけで動く。

> [!NOTE]
> Abyss は [Project Maya](https://github.com/mw00/project-maya) をコピーして作ったフォークで、Maya は
> [Strata](https://github.com/Niko1221/Strata) から生まれたプロジェクト。Maya のエンジンに DeepSeek V4 / V4.1、
> Qwen3.8-Flash-Next、Qwen4、Ornith への対応を足した。[クレジット](#-クレジット)を参照。

<a id="pick-a-model"></a>

## 🖥️ PC に合うモデルを選ぶ

Abyss で動作を確認した GGUF を、GPU の VRAM と PC 全体の RAM の容量別にまとめています。

| GPU（VRAM） | RAM | Hugging Face のモデル | ダウンロード | `./setup-deepseek.sh` のオプション | モデルカードの評価結果 |
| --- | --- | --- | ---: | --- | --- |
| 12 GB | 32 GB | [Qwen3.8-Flash-Next-E448-IQ2_M-12G32G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF) | 67.5 GB | `--model qwen38 --quant 12G32G` | KL 0.339（NVFP4 比） |
| 16 GB | 64 GB | [Qwen3.8-Flash-Next-IQ3_M-16G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF) | 86.9 GB | `--model qwen38` | KL 0.083（NVFP4 比） |
| 16 GB | 64 GB | [Ornith-1.5-122B-IQ3_XXS-16G64G](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF) | 51.7 GB | `--model ornith` | KL 0.138（BF16 比） |
| 16 GB | 64 GB | [Ornith-1.5-397B-IQ2_XXS-16G64G](https://huggingface.co/zephel01/Ornith-1.5-397B-IQ2_XXS-16G64G-GGUF) | 110.6 GB | `--model ornith --quant 16G64G`（約 9 tok/s。上の 122B のほうが約 5 倍速い） | KL 0.1823（Q8_0 比） |
| 16 GB | 64 GB | [Qwen3.5-122B-A10B-IQ3_XXS-16G64G](https://huggingface.co/zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF) | 51.4 GB | `--model qwen35` | KL 0.0349（BF16 比） |
| 16 GB | 64 GB | [DeepSeek-V4-Flash-0731-IQ1_S-16G64G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ1_S-16G64G-GGUF) | 61.7 GB | `--quant 16G64G` | KL 0.407（unsloth UD-Q8_K_XL 比） |
| 16 GB | 96 GB | [ISTA-DASLab DeepSeek-V4.1-Flash-1214-GSQ-RCO IQ1_M](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | 231.6 GB | `--model v41-1214-ista-gsq` | ベンチマーク平均 94.00（ベースは 93.83）。差は試行間のばらつきの範囲内。評価には配布版の IQ4_NL ではなく BF16 の Engram を使用 |
| 24 GB | 64 GB | [Qwen3.8-Flash-Next-IQ3_M-24G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-24G64G-GGUF) | 93.7 GB | `--model qwen38 --quant 24G64G` | KL 0.068（NVFP4 比） |
| 24〜32 GB | 64 GB | [Ornith-1.5-122B-IQ4_XS-24G64G](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ4_XS-24G64G-GGUF) | 68.9 GB | `--model ornith --quant 24G64G` | KL 0.061（BF16 比） |
| 32 GB | 64 GB | [DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G-GGUF) | 72.0 GB | `--quant 32G64G` | KL 0.314（unsloth UD-Q8_K_XL 比） |
| 32 GB | 96 GB | [DeepSeek-V4-Flash-0731-IQ2_M-32G96G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF) | 96.8 GB | `--quant 32G96G` | KL 0.150（unsloth UD-Q8_K_XL 比） |
| 32 GB | 96 GB | [GLM-5.3-Flash-IQ2_XS-32G96G](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ2_XS-32G96G-GGUF) | 94.1 GB | `--model glm` | KL 0.2534（unsloth UD-Q4_K_XL 比） |
| 32 GB | 96 GB | [Hydra-1-Flash-IQ2_XXS-32G96G](https://huggingface.co/zephel01/Hydra-1-Flash-IQ2_XXS-32G96G-GGUF) （beta） | 96.5 GB | `--model hydra` | KL 0.381（Perplexity FP8 比） |
| 32 GB | 96 GB | [DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF) | 275.8 GB | `--model v41` | KL 0.194（132G）/ 0.182（139G）、1017 のチェックポイント比（上位 256 トークン） |
| 32 GB | 96 GB | [DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF) | 207.1 GB | 手動: [docs/deepseek41](docs/deepseek41/README.md) | KL 0.383（1017 のチェックポイント比、上位 256 トークン） |
| 32 GB | 128 GB | [GLM-5.3-Flash-IQ3_XXS-32G128G](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ3_XXS-32G128G-GGUF) | 127.9 GB | `--model glm --quant 32G128G` | KL 0.1367（unsloth UD-Q4_K_XL 比） |
| 32 GB | 128 GB | [Ornith-1.5-397B-IQ2_XXS-32G128G](https://huggingface.co/zephel01/Ornith-1.5-397B-IQ2_XXS-32G128G-GGUF) | 114.2 GB | `--model ornith --quant 32G128G` | KL 0.1655（Q8_0 比） |
| DGX Spark | 共有メモリ 128 GB | [Qwen3.8](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-DGX-Spark-GGUF) · [GLM-5.3-Flash](https://huggingface.co/zephel01/GLM-5.3-Flash-DGX-Spark-GGUF) · [V4 0731](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-DGX-Spark-GGUF)（DGX-Spark） | 86.9〜96.8 GB | [docs/DGX-SPARK](docs/DGX-SPARK.ja.md) | Qwen3.8: KL 0.083（NVFP4 比）、GLM: 0.2534（unsloth UD-Q4_K_XL 比）、V4: 0.150（unsloth UD-Q8_K_XL 比） |

KL が小さいほど、次のトークンの確率分布が比較の基準に近いことを示します。比較するのは、基準と評価条件が同じ場合に限ります。
評価条件は各モデルカードに、指標の意味は [測り方](docs/MODELS.ja.md#測り方) にあります。

**VRAM 16 GB・RAM 96 GB で動かす ISTA IQ1_M。** RX 9070 XT、システム RAM 93 GiB の PC で、RAM 層を 64 GB に固定して
Abyss で計測しました。コンテキスト上限を 256K に設定し、生成は 29.9 tok/s、5.9K トークンのプロンプト処理は 1,226 tok/s でした。
メモリに収まらないエキスパートは SSD から読み込みます。詳しくは [ISTA のセットアップと測定結果](docs/deepseek41/README.md#ista-daslab-1214-gsq-rco) を参照してください。

小さい GPU で Abyss がよく効く公式のファイル：**Ornith-1.5-35B-A3B**（[ornith-ai の Q4_K_M](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF)、21.7 GB、`--model ornith35`）。GPU 8〜16 GB + RAM 32 GB 向けです。
RTX 5090 を 8 / 12 / 16 GB に制限し、4K のプロンプト + 512 トークンで、生成 156 / 209 / 262 tok/s（llama.cpp は同じ VRAM で `--n-cpu-moe` を一番よくして 106 / 133 / 173）、
プロンプト 2,202 / 3,118 / 3,685 tok/s（llama.cpp は `-ub 4096` で 1,638 / 2,168 / 3,197）。ファイル全体が入る GPU（24 GB 以上）では llama.cpp のほうが速いです。

dense モデル：**Qwen3.8-27B**（[unsloth の UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)、17.7 GB、`--model qwen38-27b`）。GPU 12〜32 GB + RAM 32 GB 向けです
（v1.3.138 はファイルごと VRAM に載せる版。v1.3.140 から、約 24 GB 未満の GPU では入らない FFN の行を CPU が並行して計算します）。RTX 5090、4K のプロンプト + 512 トークンで、
全部 VRAM に載せた場合の生成は NextN 下書きありで 131.6 tok/s（llama.cpp 72.1、下書きなしの Abyss 72.7）、プロンプト 2,538 tok/s（llama.cpp 3,463）。
16 GB に制限すると下書きありで 65〜68 tok/s、なしで 42.2（llama.cpp 38.4）、12 GB では 26.9 / 13.6（llama.cpp 13.9）。8 GB には入りません。
v1.3.171 から、モデルと一緒に VRAM に収まるとき（24 GB 以上）はセットアップが z-lab の DFlash 2 下書き役（1.14 GB）も取ってきます。RTX 5090、128K コンテキストで
code 185.6 → 231.3 tok/s、推論 135.1 → 162.5（L-Q4_0）、日本語の文章は変わらず、出力は同じです（[MANUAL](docs/MANUAL.ja.md#qwen38-27bdense)）。

QSA indexer 付きの小さい dense モデル：**Qwen3.5-9B QSA**（[zephel01 の Q4_K_M](https://huggingface.co/zephel01/Qwen3.5-9B-QSA-GGUF)、5.9 GB、`--model qwen35-9b-qsa`、BETA）。GPU 11 GB 以上向けです。
エンジンは 8 つの attention 層のうち 7 層を QSA で動かします（v1.3.162）。RTX 5090、128K のプロンプト + 256 トークンで、生成は 240 tok/s（同じファイルを dense で動かすと 132）。
11 GB に制限しても 128K の文脈が同じ速さで動きます。文字だけです（画像は読めません）。詳しくは [MANUAL](docs/MANUAL.ja.md#qwen35-9b-qsa)。
Ornith でも同じです：**Ornith-1.5-9B QSA**（[zephel01 の Q4_K_M](https://huggingface.co/zephel01/Ornith-1.5-9B-QSA-GGUF)、5.9 GB、`--model ornith-9b-qsa`、BETA、v1.3.166）。128K の生成は 215 tok/s（dense は 138）。詳しくは [MANUAL](docs/MANUAL.ja.md#ornith-15-9b-qsa)。
**MiMo-V2.6-Distill-Qwen-9B**（Xiaomi による Qwen3.5-9B の SFT、[bartowski の Q4_K_M](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF)、5.8 GB、`--model mimo-9b`、v1.3.168）：4K の生成は 217 tok/s、
Qwen3.5-9B の NextN ブロックを下書きに使うと 273（ファイル自身には NextN ブロックがありません）。詳しくは [MANUAL](docs/MANUAL.ja.md#mimo-v26-distill-qwen-9b)。
QSA indexer 付き：**MiMo-V2.6-Distill-Qwen-9B QSA**（[zephel01 の Q4_K_M](https://huggingface.co/zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF)、5.9 GB、`--model mimo-9b-qsa`、BETA、v1.3.170）。Qwen3.5-9B QSA の indexer を学習し直さずに移植したもの：
128K の生成は 208 tok/s（dense は 126）、dense との KL 0.124、125K のニードル 4/4。128K は 12 GB の GPU で動きます。詳しくは [MANUAL](docs/MANUAL.ja.md#mimo-v26-distill-qwen-9b-qsa)。
**SenseNova-Loop-9B**（ループする Qwen3.5-9B: 32 ブロックを 56 層として回し、ループの前後を 2 本の流れの mHC でつなぐ。[guideboardlabs の Q4_K_M](https://huggingface.co/guideboardlabs/SenseNova-Loop-9B-GGUF)、5.6 GB、`--model sensenova-loop-9b`、v1.3.169）：
モデル自身の llama.cpp fork との KL は 0.005〜0.009、RTX 5090 で生成は 4K / 32K / 128K で 102 / 97 / 63 tok/s、32K なら 10 GB の GPU で動きます。v1.3.277 から画像も読みます。日本語の回答に中国語の語がときどき混じります（モデル自身の癖です）。詳しくは [MANUAL](docs/MANUAL.ja.md#sensenova-loop-9b)。

**Ling-3.2-air**（inclusionAI、KDA + MLA、エキスパート 512。画像も読める。[bartowski の Q4_K_M](https://huggingface.co/bartowski/Ling-3.2-air-GGUF)、80.4 GB、`--model ling32air`）は GPU 24〜32 GB + RAM 64〜96 GB 向け:
RTX 5090 + RAM 123 GB、512 トークン: 4K のプロンプト 2,061 tok/s、decode 142.8 tok/s。16K では 3,092 / 120.7。GPU 24 GB + RAM 64 GB なら bartowski の IQ3_XS（58.6 GB、`--quant IQ3_XS`、v1.3.214）。詳しくは [docs/MODELS](docs/MODELS.ja.md#ling-32-airv13201)。

**ERNIE-5.5-Flash-Preview**（Baidu、DSA インデクサ付き、エキスパート 512 の latent MoE。ベータ、NVIDIA、テキストのみ。[Xylolabs の IQ2_XXS](https://huggingface.co/Xylolabs/ERNIE-5.5-Flash-Preview-GGUF)、82.84 GB、`--model ernie55`、v1.3.223）は GPU 24〜32 GB + RAM 64〜128 GB 向け:
RTX 5090 + RAM 123 GB、4K のプロンプト + 512 トークン: decode 21.7 tok/s、プロンプトはまとめて読む経路で約 90 tok/s（v1.3.224）。詳しくは [docs/MODELS](docs/MODELS.ja.md#ernie-55-flash-previewベータ)。

**Laguna-S-2.1**（poolside の 118B MoE、[docs/laguna](docs/laguna/README.ja.md)、unsloth の UD-IQ4_XS、58 GB、`--model laguna`、v1.3.140）：RTX 5090 を 16 / 24 / 32 GB に制限、
4K のプロンプト + 512 トークンで、生成は 42.5 / 50.9 / 60.6 tok/s（v1.3.142。v1.3.140 では 36.3 / 41.4 / 47.4。llama.cpp 32.0 / 38.1 / 43.2）、プロンプトは 859 / 1,005 / 1,174 tok/s（llama.cpp 318 / 391 / 470）。

- 大きさは目安で、速さの保証ではありません。大きい PC なら小さいファイルがもっと速く動きます。小さい PC でも大きい
  ファイルは動きます（入りきらないエキスパートを SSD から読むので遅くなります）。
- 迷ったら：VRAM 16 GB・RAM 64 GB なら Qwen3.8-Flash-Next（この構成で一番速い）、VRAM 16 GB・RAM 96 GB なら
  DeepSeek V4.1 Flash 1214（ISTA IQ1_M）から。VRAM 32 GB・RAM 96 GB なら GLM-5.3-Flash か DeepSeek V4 0731。
- `--model` を付けないと、DeepSeek V4 Flash 0731 の unsloth `UD-Q2_K_XL`（96.8 GB、下の性能表を測ったファイル）が入ります。
  自作以外も含めて読み込めるファイルの一覧は[対応モデル](#-対応モデル)。

## 🚀 クイックスタート

```sh
git clone https://github.com/zephel01/Abyss.git ~/llm/apps/Abyss
cd ~/llm/apps/Abyss
./setup-deepseek.sh --model qwen38 --download-model   # エンジン、モデル、pack、設定、../Abyss-tools（この PC に合う大きさ。表から --quant でも選べる）
../Abyss-tools/abyss.sh start                         # → http://127.0.0.1:8082/
```

Windows 11 では `setup-deepseek.bat` をダブルクリック（同じオプションも使えます。例: `setup-deepseek.bat --model qwen38
--download-model`）。そのあと `START-ABYSS.bat --config abyss-<名前>.json`（セットアップが表示した名前）で起動します。
NVIDIA と AMD の詳しい手順と、つまずきやすい点: [docs/WINDOWS.ja.md](docs/WINDOWS.ja.md)。

API で試す:

```sh
curl http://127.0.0.1:8082/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"日本の首都はどこですか？"}],"max_tokens":4000}'
```

そのあと一度 `../Abyss-tools/abyss.sh --calibrate` で、CPU のレーンと PCIe の分け方をこの PC に合わせる（約 10〜15 分。
RTX 4090 で +12%、[#39](https://github.com/zephel01/Abyss/issues/39)）。正しく動くかは `--check`、速さは `--bench --deep` で確かめられる（[docs/BENCH.ja.md](docs/BENCH.ja.md)）。

<details>
<summary><b>セットアップがやること</b></summary>

1. PC の確認（GPU、RAM）。選んだファイルがこの PC に合うかも表示する
2. Python パッケージを `.venv` に入れ、固定コミットの llama.cpp のソースを取る
3. GPU に合わせてエンジンをビルド（RTX 50 は `120a`）
4. モデルを `../Abyss-data` にダウンロード（`--download-model` がなければ先に確認）し、全ファイルの SHA-256 を照合
5. シャードと同じフォルダに pack を作る
6. `abyss-<名前>.json` と `run-abyss-<名前>.sh` を書く（RAM の枠はモデルカードを測ったときの値）
7. DeepSeek V4 を unsloth のファイルで入れるとき: DSpark ドラフトモデル。設定が新しいときに確認する（`--dspark` なら確認なし）
8. `../Abyss-tools` を作る — `abyss.sh start | stop | restart | status | update | build | log | models`

済んだ手順は飛ばすので、何度実行してもよい。オプション（`--quant`、`--context`、`--port`、`--gpus 0,1`（層の分割）、
`--backend hip`（AMD）、`--nvcc`（V100 用の CUDA 12）、`--dspark` / `--no-dspark`、`--tools-only` など）は
[マニュアル](docs/MANUAL.ja.md#まとめてセットアップ)。`--quant` を付けないと、この PC の VRAM + RAM に合う大きさの
ファイルを提案する（`this PC: 16 GB GPU + 62 GB RAM -> --quant 16G64G (the others: 12G32G, 24G64G)`。`--yes` ならそれを使い、
前に入れた大きさはそのまま。DeepSeek V4 は `UD-Q2_K_XL` のままで、合うファイルを知らせるだけ）。

</details>

### 必要なもの

| | |
| --- | --- |
| OS | Linux（Ubuntu で確認）。Windows 11 は利用者が動かして確認（`setup-deepseek.bat`。DeepSeek V4 Flash 0731 を RTX 4090 で [#31](https://github.com/zephel01/Abyss/issues/31)、RX 7900 XT で [#5](https://github.com/zephel01/Abyss/issues/5) / [#9](https://github.com/zephel01/Abyss/issues/9)、DeepSeek V4.1 は [#6](https://github.com/zephel01/Abyss/issues/6)。こちらの確認は Linux）。DGX Spark では ARM64（DGX OS） |
| GPU | NVIDIA: RTX 5090 32 GB と RTX 3090 で測定、DGX Spark（GB10）も動く。V100（sm_70）は、CUDA 12.9 でソースからビルドして動いたと報告あり（#57。V100 SXM2 16 GB 1 枚で GLM-5.3-Flash IQ2_XS-32G96G、ctx 65536、25K のプロンプト 652.9 tok/s、decode 16.3 / 14.3 tok/s（25K）。同じカードで V4 Q2_K_XL は 504 / 12.5。#57 の報告による）。16 GB では、軽い dense overlay（`tools/dense_overlay.py`）で 1M のコンテキストが入る。AMD Radeon は HIP で試験的に対応: Radeon 8060S と AI PRO R9700（8060S をレーンに）で動作。[docs/amd](docs/amd/README.ja.md) |
| メモリ | VRAM + RAM がファイルの大きさくらいあれば、全エキスパートがメモリに載る（少なくても SSD から読んで動く） |
| ディスク | 下の容量が空いた NVMe SSD（モデルがメモリに入りきらないときは、速いほどよい） |
| ツール | CUDA 13.x（`nvcc`。V100 は 12.9）、g++、Python 3.10 以上。AMD APU の iGPU レーンと AMD ビルドには、Linux は ROCm 10、Windows は AMD の ROCm SDK 7.14（`hipcc`。HIP 7.14 以降。ROCm 7.0〜7.2 はいまのドライバと組み合わせると失敗する。Visual Studio 2026（MSVC 14.51）では `'isgreater' cannot overload` 対策として、セットアップが SDK のヘッダを 1 行直す: [docs/amd](docs/amd/README.ja.md#windows)） |
| コンパイラ無し（試行中） | `nvcc` か C++ コンパイラが無ければ、セットアップはビルド済みエンジンをダウンロードする（Windows x64 / Linux x64、RTX 30 / 40 / 50）。NVIDIA ドライバは 580 以上が必須、610 以上を推奨（[MANUAL](docs/MANUAL.ja.md#コンパイラ無しで-ビルド済みエンジン試行中)） |
| ARM / DGX Spark | aarch64 + sm_121（GB10）、CUDA 12.9 以降（DGX OS には CUDA 13 が入っている）。x86 のカーネルは無いので、Q2_0 のエキスパートの pack（DeepSeek V4 の標準の pack）は AVX が要って動かない。ネイティブの pack（`--native`、`iq_pack.py --fast`）は動く（[DGX Spark](docs/DGX-SPARK.ja.md)） |

### ディスク容量

セットアップがディスクに置くもの（pack は GGUF の隣に作る索引で、エキスパートはコピーしない）:

| モデル | GGUF | pack | ドラフトモデル（任意） |
| --- | ---: | ---: | ---: |
| Qwen3.8-Flash-Next（12G32G / 16G64G / 24G64G） | 67.5 / 86.9 / 93.7 GB | 約 0.3 GB | GGUF に含まれる（MTP） |
| Ornith-1.5-122B（16G64G / 24G64G）、Qwen3.5-122B | 51.4〜68.9 GB | 約 0.2 GB | GGUF に含まれる（NextN、Ornith） |
| DeepSeek V4 Flash 0731（自作 16G64G / 32G64G / 32G96G、unsloth UD-Q2_K_XL） | 61.7 / 72.0 / 96.8、96.8 GB | 約 0.2 GB | DSpark 6.9 GB（unsloth のファイルのときだけ） |
| GLM-5.3-Flash（32G96G / 32G128G） | 94.1 / 127.9 GB | 約 0.9 GB | - |
| DeepSeek V4.1 Flash 1017（IQ2_XXS 132G / 139G、E256） | 275.8 / 283.0、207.1 GB（Engram の表を含む） | 約 0.4 GB | DSpark（手動、docs を参照） |

ほかに、エンジンのビルド・llama.cpp のソース・Python パッケージで約 3 GB。モデルは NVMe SSD に置く。VRAM + RAM に
入りきらないときは、SSD の速さが生成の速さを決める。

## 🖼️ ダッシュボード

![ダッシュボードの Monitor: 生成 136.8 tok/s、ボトルネック、1 トークンの時間の内訳](docs/img/dashboard-monitor.png)

ブラウザのダッシュボード（`http://127.0.0.1:8082/` の Monitor タブ）で、3,000 トークンのコーディングの答えを書き終えた直後です（v1.3.150）。
Qwen3.8-Flash-Next UD-IQ3_XXS を、RTX 5090（32 GB）+ RAM 123 GB で動かしています。
生成 136.8 tok/s、1 トークンで使うエキスパートの 94.5% が VRAM にあり、残りは pinned RAM、SSD から読んだものは 0 で、GPU そのものがボトルネックです。Chat タブがチャットで、
同じサーバーが OpenAI / Anthropic の API にも答えます。

## 📊 性能

unsloth の [DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF) `UD-Q2_K_XL`
（96.8 GB）、RTX 5090（32 GB、PCIe Gen4 x4、400 W）+ RAM 123 GB、iGPU レーンなし、Linux、Abyss v1.3.225（3 回の中央値。
応答はサーバー経由、prompt と 125K の行は CLI の 1 回目）。llama.cpp（`bed0a8566`）は前の PC（Ryzen AI Max+ 395、RAM 94 GB）で、
同じファイル・いちばん速い設定（`-ngl 99 -ncmoe 32`）で測った:

| | Abyss | llama.cpp |
| --- | :---: | :---: |
| 生成（1,024 トークンの応答、文章 / コード） | **72.8 / 67.0 tok/s** | 28〜30 tok/s |
| 生成（swe-bench のコーディング問題 16 問 × 3、通し。前の PC） | **約 100 tok/s** | – |
| 生成（swe-bench のコーディング問題 60 問 × 5、通し。前の PC） | **約 107 tok/s**（1 問 100.5〜114.5、60 問中 59 問解決） | – |
| 生成（コンテキスト 125K トークン） | **69.9 tok/s** | – |
| prompt（8K トークン） | **1,287 tok/s** | 78（ubatch 512）〜 660（ubatch 8192） |
| prompt（32K トークン） | **3,051 tok/s** | – |
| prompt（125K トークン） | **2,856 tok/s** | – |
| 起動（重み + エキスパートの読み込み） | 約 1 分 | 約 50 秒 |

エキスパート 11,008 個がすべて VRAM（22 GB）+ pinned RAM（70 GB）に収まる。読み込み後は SSD を読まない。pack の attention は
GGUF のままの Q8_0（Q5_K にした pack は +8% だが、この PC にはもうない）。前の PC（v1.3.16〜1.3.27、iGPU レーンあり、Q5_K の
attention pack、prompt はサーバーの 2 回目）では、応答が約 92〜95 tok/s、125K で約 65、prompt 8K / 32K / 125K が
約 1,630〜1,760 / 約 3,100〜3,270 / 約 2,800 tok/s だった。llama.cpp の列と swe-bench の行はその PC の数字。
応答が遅くなったのは、iGPU レーンがないことと attention が Q8_0 のため。8K の prompt は、今回は CLI の 1 回目、前はサーバーの 2 回目。
前の数値は測り方とともに[更新履歴](CHANGELOG.md)にある。

<details>
<summary><b>ほかに測った構成</b></summary>

| 構成 | 生成 | prompt 8K / 32K |
| --- | :---: | :---: |
| RTX 3090（USB4 ケース、約 3.8 GB/s）+ iGPU レーン | 約 49 tok/s | 約 690 / 約 1,010 tok/s |
| RTX 5090 + RTX 3090（層を 33 / 10 に分割、`STRATA_GLM_SPLIT_KEEP=1`）+ iGPU レーン | 約 87〜90 tok/s | 約 1,420〜1,510 / 約 2,270〜2,350 tok/s |
| Radeon 8060S 単体（HIP ビルド。エキスパートの一部は SSD から） | – | 7K の prompt 約 150 tok/s |

遅い 2 枚目を足しても、RTX 5090 1 枚 + iGPU レーンには届かない。生成は 2 枚を順番に通るので、3090 の層（5090 の 1.64 倍
遅い）の時間が、増えた VRAM で減る RAM 層の待ちを上回る。v1.3.25 からは `--layer-split auto` がこれを測り、
`STRATA_GLM_SPLIT_KEEP=1` がなければ 5090 だけで動く（94〜95 tok/s）。投機デコードと prestage は v1.3.26 / v1.3.27 から
分割時も使える。

</details>

<details>
<summary><b>AMD AI PRO R9700 と DSpark ドラフトモデル（v1.3.43）</b></summary>

AI PRO R9700（32 GB、OCuLink PCIe Gen4 x4）を同じ Ryzen AI Max+ 395 の PC（RAM 94 GB）につないだ構成。UD-Q2_K_XL と Q5_K の
attention pack、サーバー経由:

| | ドラフトモデルなし | DSpark |
| --- | :---: | :---: |
| swe-bench のコーディング 6 問（サンプリングあり、通し）、内蔵 GPU なし | 48.4 tok/s（v1.3.42） | **61.9 tok/s** |
| 同じく内蔵 GPU レーンあり | 51.7 tok/s（v1.3.41） | **67.3 tok/s** |
| 1,024 トークンの回答、コード / 散文（貪欲、内蔵 GPU なし） | 46.6〜48.6 / 47.2〜47.5 tok/s | **63.4〜66.4 / 50.5〜51.4 tok/s** |
| prompt 8K / 16K | 850 / 978〜1,028 tok/s | 799 / 977〜1,000 tok/s |

下書きモデルは 1 トークンごとに次の最大 5 トークンを提案する。これらの問題では 68〜82% が受理され、1 回の確認で
2.7〜3.7 トークン進む（コードを写す問題では 4.7）。下書きモデルが使う VRAM 6.5 GB の分だけ、いちばん使われない約 6.5 GB の
エキスパートが SSD に回る（読み込みは 1 トークンあたり 0.01 回）。検証の窓は 1 列増えるごとに、CPU レーンが 1 トークン分の
RAM 層エキスパートを計算する時間とほぼ同じだけ延びる。そのため、速い GPU より速い CPU / RAM や内蔵 GPU レーンのほうが効く。
ドラフトモデルなしの回答と prompt は同じ v1.3.43 のビルド。NVIDIA ではレンタルの DGX Spark（v1.3.114）で、DSpark ありの生成が
21.0 → 22.8 tok/s、下書きの採用率 78%。詳しくは
[マニュアル](docs/MANUAL.ja.md#dspark-のドラフトモデルdeepseek-v4-flash)。

</details>

<details>
<summary><b>DeepSeek V4.1 Flash（1017）</b></summary>

前の PC（RAM 94 GB、iGPU レーンあり）、nazeshinjite の [Q2 GGUF](https://huggingface.co/nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF)（366 GB）、
RAM 層 60 GB、モデルは NVMe（3.4 GB/s）、Abyss v1.3.31:

| | 生成 | 品質（量子化前の 1017 に対する KL、top-1 一致） |
| --- | :---: | :---: |
| SSD だけの 4〜6 位を省く（`STRATA_GLM_TAIL_SKIP=3` + `_DISK=1`） | 約 28 tok/s（1 トークン 35.9 ms、held-out の 8 本） | 0.241、78.9% |
| ルーティングどおり | 17.7 tok/s | 0.229、79.2% |
| swe-bench、部分実行（v1.3.31: 60 問 × 5 のうち最初の 35 問、省く設定。全 60 問は未了） | 通しで 51.6 tok/s、35 問中 34 問解決 | （DeepSeek V4 Flash: 107.2 tok/s、35 問） |

このファイルはもう手元にない。unsloth の UD-IQ2_XXS（300 GB）を RTX 5090 + RAM 123 GB で測った（RAM 層 98 GB、iGPU レーンなし、
Abyss v1.3.225、8K の prompt + 512 トークン、3 回の中央値。ページキャッシュは落としていない）。ルーティングどおり 39.8 tok/s、
SSD だけの 4〜6 位を省くと 50.5 tok/s、8K の prompt 515 tok/s。

速さは 1 トークンに SSD から読むエキスパートの数で決まる。ほとんど読まない回答は 65〜75 tok/s。60 問の実行は、v1.3.32 で
直した 16K のバグで 35 問目に止まった。詳しくは
[docs/deepseek41/README.md](docs/deepseek41/README.md)。

</details>

<details>
<summary><b>Inkling 2 Mini</b></summary>

unsloth の [Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) `UD-Q4_K_XL`（17.6 GB）、RTX 5090、
すべて VRAM、iGPU レーンなし、RAM 123 GB、Abyss v1.3.225。Inkling のドラフトモデルは答えを変えない。`STRATA_DETERMINISTIC=1` では、ありとなしでビットまで同じ（Inkling で 165K まで確認。DeepSeek V4.1 はまだそうなっていない。[docs/MANUAL](docs/MANUAL.ja.md#dspark-のドラフトモデルdeepseek-v4-flash) を参照）。普段の使い方では、長い文脈（約 64K より先）で、ドラフトモデルの有無にかかわらず回ごとに少し変わることがある。

| 生成（512 トークン、3 回の中央値） | ドラフトモデルなし | DSpark ドラフトモデル（`STRATA_INK_DSPARK`） |
| --- | :---: | :---: |
| コード・編集 | 195.3 / 192.5 tok/s | **222.4 / 259.0 tok/s** |
| 8K の文脈、コード・編集 | 189.8 / 190.0 tok/s | **247.3 / 246.4 tok/s** |
| 日本語の本文（1,024 トークン） | 193.3 tok/s | **257.6 tok/s** |
| 英語の思考・文章（512 トークン） | 195.6 tok/s | 193.4 tok/s |
| 165K のプロンプトのあと（1,024 トークン） | 112.1 tok/s | **129.9 tok/s** |

| プロンプト | 4K | 8K | 32K | 165K | 255K |
| --- | :---: | :---: | :---: | :---: | :---: |
| tok/s | 5,912 | 7,087〜7,107 | 8,345 | 5,598 | 4,896（v1.3.191〜1.3.194） |

| 品質 | Inkling 2 Mini UD-Q4_K_XL | 比較 |
| --- | :---: | :---: |
| 採点付きコーディング 8 問（llmbench） | 8 問中 8 問 ×3 回、品質 84.1〜84.9、172〜174 tok/s | V4.1 UD-IQ2_XXS 8 問中 8 問、85.7、22.9 tok/s |
| 難しいコーディング 10 問 | 10 問中 8〜9 問、品質 76.6〜80.2 | V4.1 UD-IQ2_XXS 10 問中 10 問、78.8。Qwen3.8 NVFP4 10 問中 8 問、76.1 |
| 7 ターンのツールのセッション | 呼び出し 21〜28 回、名前・JSON・キーの誤り 0 | V4.1 21〜27 回 |
| 日本語の事実（40 問 ×3） | 666 個中 593 個（Q8_0 も 593） | UD-IQ3_XXS 589、UD-IQ2_XXS 552 |
| llama.cpp の Q8_0 に対する KL | 0.0058（日本語 0.0066） | UD-IQ3_XXS 0.028、UD-IQ2_XXS 0.078 |

ドラフトモデルは、同じ文字列が繰り返される場面（コード、編集、長い文脈）で速く、日本語の本文でも速く、遅いのは英語の思考と文章だけ（約 1%）。drafter のファイルがあれば
setup がオンにする（`--no-dspark` でオフ）。8〜12 GB の GPU なら、UD-IQ3_XXS（11.7 GB）で日本語の品質はほぼ同じ。UD-IQ2_XXS ははっきり落ちる。
v1.3.225 から、長い文脈の生成の attention がテンソルコアで動く（ドラフトモデルなし、3 回の中央値: 128K 105.5 → 113.8 tok/s、
165K 95.5 → 106.3。DSpark ありで 165K 107.8 → 120.8）。incoai の DFlash 2 ドラフトモデルも opt-in で使える（DSpark より速いのは日本語だけ）。
会話スロット（v1.3.222）でスレッドを分けて持つ。30K のスレッドに戻ったとき、答え始めるまで 3.6 秒が 0.49 秒になる。

</details>

## ✨ 特長

- **50〜280 GB の MoE を GPU 1 枚で** — DeepSeek V4（284B）と V4.1、GLM-5.3-Flash、Qwen3.8-Flash-Next、Ornith-1.5 / Qwen3.5-122B。エキスパートを VRAM・pinned RAM・SSD に分けて置き、どれを先に載せるかは使い方から学ぶ
- **DeepSeek V4.1 Flash にも対応** — 層ごとに 384 個のエキスパート、共有の圧縮 KV スロット、Engram の n-gram 表。表は GGUF から 1 トークン 48 行だけ読む。載りきらないエキスパートは SSD から読みながら VRAM に流し込む
- **生成は llama.cpp の約 3 倍、prompt の読み込みは約 5 倍**（同じ GGUF・同じマシン。llama.cpp は `-ncmoe` で調整した状態。エキスパートを CPU に置いた llama.cpp と比べると 10 倍以上。前の RAM 94 GB・iGPU レーンありの PC で測った）。prompt は約 1,300〜3,050 tok/s、生成は約 67〜73 tok/s（v1.3.225、iGPU レーンなし）
- **長いコンテキストでも落ちない** — lightning indexer と prompt の attention を tensor core で計算する。125K トークンの prompt を約 2,850 tok/s で読み、125K でも生成は約 70 tok/s（v1.3.225）
- **AMD APU の内蔵 GPU を 2 本目のレーンに** — Ryzen AI Max では Radeon の内蔵 GPU が RAM 層のエキスパートをその場で計算する。生成でも prompt でも使う（ROCm。起動時に CPU より速ければ使う）
- **RAID なしで SSD を 2 枚（オプトイン）** — モデルのシャードを 2 枚目の NVMe にコピーして `STRATA_GLM_MIRROR=<フォルダ>`
  を指定すると、エキスパートを読むたびに早く終わりそうな方の SSD から読む。SSD 待ち −20%、GPU 32 GB + メモリ 64 GB の
  DeepSeek V4.1 UD-IQ2_XXS は、2 枚目が半分の速さの USB4 でも 21% 速くなった（[SSD2](docs/SSD2.ja.md)）
- **ドラフトモデルなしの投機デコード** — prompt や応答に出てきた並び（n-gram）を候補にして、次のトークンと一緒に 1 回で確かめる。出力は同じで、コードで +10〜13%。既定でオン
- **DeepSeek の DSpark ドラフトモデル（任意）** — DeepSeek V4 の 3 層が本体の 40〜42 層の出力を読んで次の 5 トークンを下書きし、最大 6 トークンの検証の窓でまとめて確かめる。AI PRO R9700 の swe-bench で +28%（内蔵 GPU なしで 48.4 → 61.9 tok/s）。VRAM を約 6.5 GB 使う
- **実行時の無検閲化（任意）** — `--uncensor <file>` で、動かしながら残差への書き込みすべてから拒否の方向を取り除く。
  リクエストごとに入り切りでき、16〜82 KB のファイルは `--abl-build` で公開の質問セットから作れる。V4.1 / V4 /
  GLM-5.3-Flash: 有害な質問の拒否 85〜88% → 3〜8%、文章の KL 0.013〜0.053。Qwen4-35B-A3B は層ごとの方向（v1.3.249）で
  91.4% → 7.4%、文章の KL 0.032〜0.075（[UNCENSOR](docs/UNCENSOR.ja.md#層ごとの方向)）。
- **llama.cpp と照合済み** — 3,000 トークンで次トークンの的中率が同じ（KL 0.009）
- **DeepSeek V4 / V4.1 のアテンションを全部実装** — スライディングウィンドウ、CSA/HCA 圧縮 KV（V4.1 は 4 つの共有スロットと 16K 超の候補ブロック）、インデクサの top-512、sinks
- **思考とツール呼び出し** — 思考レベル `none` / `low` / `high` / `max`、DeepSeek の DSML 形式のツール呼び出し（同時呼び出しも可）
- **OpenAI / Anthropic 互換 API** と、エキスパートの配置をリアルタイムで見られるブラウザのダッシュボード
- **Abyss Terminal** — `./abyss.sh --terminal`: decode / prompt の tok/s、1 トークンの時間の行き先と `--bench` と同じ
  判定、GPU、メモリ、リクエストをターミナルで。この PC でも別の PC のサーバーでも見られ、モデルの起動・停止・切替もでき、
  閉じてもサーバーは動き続ける（[MANUAL](docs/MANUAL.ja.md#abyss-terminalabysssh---terminal)）。
- **複数 GPU、AMD、V100** — NVIDIA の複数カードに層を分けて載せる（Qwen3.8-Flash-Next も v1.3.109 から対応）。Radeon 向けの HIP ビルド（試験的）、CUDA 12 での sm_70 ビルド
- **NVIDIA DGX Spark（v1.3.113）** — GB10 の ARM CPU と共有メモリ: aarch64 + sm_121 のビルド、エキスパートの置き場と RAM 層をひとつのメモリ予算で管理。Qwen3.8-Flash-Next は MTP ドラフターありで 47 tok/s（[DGX Spark](docs/DGX-SPARK.ja.md)）
- **コマンド 1 つでセットアップ** — エンジン、モデル、pack、設定、運用スクリプトの `Abyss-tools` まで
- **EXL3 量子化（GLM-5.3-Flash、試験的）** — exllamav3 のトレリス量子化をそのまま読む。turboderp の sc_2.10bpw は
  Maya-S-v2 より 8 GB 小さく、文章の予測が良い（nll 1.59 対 1.63）。APU の lane では生成が約 8 割の速さ（v1.3.36）。
  どちらが合うかはインストーラが PC を見て示す（[EXL3](docs/exl3/README.md)）

## 📦 対応モデル

| モデル | GGUF / 量子化 | サイズ | 状態 |
| --- | --- | ---: | --- |
| DeepSeek V4 Flash 0731 | unsloth [UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF)（セットアップの既定） | 96.8 GB | 計測済み、swe-bench 60問中59問解決 |
| | 自作の [IQ2_M-32G96G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF) / [IQ2_XXS-32G64G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G-GGUF) / [IQ1_S-16G64G](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ1_S-16G64G-GGUF)（LDLQ、BETA、2026-11-08） | 96.8 / 72.0 / 61.7 GB | RTX 5090 で計測: 32G96G は KL 0.150（UD-Q2_K_XL は 0.186）、DSpark なしで 4K 69.1 tok/s |
| | huihui-ai の abliterated Q2、antirez の deepseek-v4-gguf（`--compat-bf16`） | 約 83 GB | 動作確認済み（llama.cpp との KL 0.0075） |
| | unsloth のほかの量子化で、expert の型が IQ1_S〜IQ4_XS、Q2_K〜Q6_K、MXFP4 のもの | | 動くはず、未確認 |
| | DeepSeek の DSpark ドラフトモデル（bleysg の [GGUF](https://huggingface.co/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF)、`--dspark`、v1.3.43） | 6.9 GB | AI PRO R9700 で計測済み（swe-bench +28%）。DGX Spark では生成 21.0 → 22.8 tok/s、下書きの採用率 78%（v1.3.114） |
| DeepSeek V4.1 Flash 1017 | unsloth の [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)、2026-10-28 の再アップロード版（品質重視のおすすめ） | 300 GB | AI PRO R9700 で計測済み: KL 0.141（旧版 0.188）、swe-bench 8 問で GPU 32 GB + メモリ 96 GB 33.9 tok/s、32 GB + 64 GB 29.5 tok/s（[どれを選ぶか](docs/deepseek41/README.md#ggufs-that-load)） |
| | unsloth の [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)、2026-10-28 の再アップロード版（速さ重視のおすすめ） | 250 GB | 同じ測り方で: KL 0.199（旧版 0.270）、32 GB + 96 GB で **40.6 tok/s**、32 GB + 64 GB で 30.5 tok/s |
| | 自作の [DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF)（132G / 139G、GPU 32 GB + RAM 96 GB 向け、BETA、2026-11-02。報告歓迎） | 275.8 / 283.0 GB | RTX 5090 + RAM 96 GB で計測: KL 0.194 / 0.182、swe 3 問 67.5 / 57.9 tok/s（UD-IQ1_M は 71.8）、難しめ 10 問は両方 10/10、`--uncensor` も問題なし（[詳細](docs/deepseek41/README.md#ggufs-that-load)） |
| | 自作の [DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF)：エキスパート 384 個中 256 個、コード専用ではない汎用版（BETA、2026-11-03。報告歓迎） | 207.1 GB | RTX 5090 + RAM 96 GB で計測: KL 0.383、swe 3 問 **87.0 tok/s**、難しめ 10 問 8/10、32K の入力処理 1,833 tok/s、日本語・ツール・長文検索 OK、llama.cpp でも動作（[詳細](docs/deepseek41/README.md#ggufs-that-load)） |
| | nazeshinjite の [Q2](https://huggingface.co/nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF) | 366 GB | 計測済み、swe-bench 35 問中 34（v1.3.31 の部分実行: 60 問のうち最初の 35 問。全問の再実行は未了） |
| | unsloth の [UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)（2026-10-28 の再アップロード版） | 233 GB | 計測済み: 動くがおすすめしない（KL 0.257、旧版 0.36） |
| | mrfakename の Q2_K、Lucebox の dense + Engram と mrfakename の expert の組み合わせ（ハイブリッド） | 247 / 201 GB | 動作確認済み: 単体では低品質 / 最も正確だが遅い |
| | unsloth のほかの量子化、Project Maya の Maya-S | 178〜508 GB | UD-IQ1_S と同じ形式、未確認 |
| | ISTA-DASLab の [GSQ-RCO](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) IQ2_XXS（`--model v41-gsq`、v1.3.291。`--quant IQ1_M / IQ2_XS`。Engram の表は別の GGUF） | 249 GB（138 GB + Engram の表） | RTX 5090 + RAM 60 GB で計測済み: 生成 61 tok/s（自作 132G は 54）、3.6K のプロンプト 379 tok/s（342）。レビュー 84%（132G は 87%）、MMLU 84.4%（86.0%）。速さ重視ならこれ。AI PRO R9700 で KL 0.31（[docs](docs/deepseek41/README.md)） |
| | ISTA-DASLab の [GSQ-RCO Coder](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF) IQ2_XXS（`--model v41-coder`、v1.3.291。384 のエキスパートからコードとエージェント向けに 192 を残したもの） | 183 GB（72 GB + 同じ Engram の表。あればリンク） | 計測済み: 生成 72 tok/s、3.6K のプロンプト 1,047 tok/s。コード 30/30、数学 49/50。ただし MMLU 77.4%、日本語の質問 3/10。英語でのコードとエージェント専用 |
| | Lucebox の DSpark ドラフトモデル DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf（`STRATA_DS4_DSPARK=<ファイル>`、v1.3.53） | 4.9 GB | AI PRO R9700 で計測済み: swe-bench +16%。約 3.4 GB/s の SSD では効果なし |
| | orcarouter の abliterated [Mix-256G](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF)（制限解除版。Engram の shard は unsloth の UD-IQ1_S の shard 5 とバイト単位で同じ） | 236 GB + Engram | AI PRO R9700 で計測済み: KL 0.083（V4.1 で測った中で最良）、swe-bench 8 問で tail skip あり 22.4 tok/s（RAM 94 GB では SSD 待ちで頭打ち） |
| DeepSeek V4.1 Flash 1214（ベータ、v1.3.266） | zephel01 の自作 [LDLQ 132G / 139G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1214-IQ2_XXS-32G96G-GGUF)。DeepSeek の元の重みから作ったもの（`--model v41-1214`、v1.3.268。`--quant 139G`） | 276 / 283 GB（141 / 148 GB + Engram の表） | 動作確認済み（同じ確認）。生成 41〜60 / 35〜58 tok/s、KL 0.196 / 0.182 で測った中で最良（[docs](docs/deepseek41/README.md)） |
| | AtomicChat の [GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)（`--model v41-1214-gsq`、`--quant IQ2_XXS / IQ2_XS / Q2_K-Fast`） | 231 GB（121 GB + SSD に置く Engram の表） | 動作確認済み: RTX 5090 + 121 GB、ドラフトあり。日本語、コード、並列のツール呼び出し、8K の needle。生成 52〜60 tok/s。KL 0.340（unsloth UD-IQ1_M は 0.197、[docs](docs/deepseek41/README.md)） |
| | ISTA-DASLab の [GSQ-RCO IQ1_S / IQ1_M / IQ2_XXS](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)（`--model v41-1214-ista-gsq`、`--quant IQ1_S / IQ1_M / IQ2_XXS`、202.8 GB のチェックポイント表には `--engram mxfp8`） | IQ4_NL で 214 / 232 / 249 GB（MXFP8 は +92 GB） | RX 9070 XT 16 GB + RAM 64 GB: IQ1_S はテキストのみ・ミラーなしで 256K において生成 33.0 tok/s、5.9K プロンプト 1,397 tok/s。MXFP8 に一貫した速度優位はない。IQ1_M は 29.9、IQ2_XXS は 28.0（ミラー・調整・ビジョン構成）。512K / 1M も動作（[docs](docs/deepseek41/README.md#ista-daslab-1214-gsq-rco)） |
| | Lucebox の 1214 用 DSpark ドラフトモデル DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf（`--dspark`） | 4.9 GB | 動作確認済み（下書きの採用率 73〜83%） |
| | unsloth の [UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)（`--model v41-1214-ud`、v1.3.267。`--quant UD-IQ1_S / UD-IQ2_XXS`） | 250 GB（140 GB + Engram の表） | 動作確認済み（同じ確認）。生成 51.6 tok/s、KL 0.197（[docs](docs/deepseek41/README.md)） |
| | orcarouter の [abliterated Mix-128G](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1214-abliterated-GGUF)（`--model v41-1214-abl`、v1.3.267。gated、拒否を外したモデル） | 225 GB（114 GB + Engram の表） | 動作確認済み（同じ確認）。生成 48〜70 tok/s。作者の測定で KL 0.437 と崩れが大きく、お試し用 |
| | huihui-ai の [abliterated UD-IQ1_M](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF)（`--model v41-1214-huihui`、v1.3.289。`--quant UD-IQ1_S`。unsloth 版の層 8〜28 から拒否を外したもの） | 250 GB（140 GB + Engram の表。うち 151 GB は unsloth 版と同じファイルで、あればリンク） | 動作確認済み。JailbreakBench の拒否 1.2%、MMLU 86.4%（unsloth 85.6%）、KL 0.200（unsloth 0.197）、生成 47 tok/s（[docs](docs/deepseek41/README.md)） |
| | AtomicChat の [Uncensored GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF)（`--model v41-1214-gsq-unc`、v1.3.294。`--quant IQ2_XXS / IQ2_XS / Q2_K-Fast`。`v41-1214-gsq` に、作者が拒否を減らす編集を合成したもの） | 231 GB（121 GB + Engram の表。うち 111 GB は `v41-1214-gsq` と同じファイルで、あればリンク） | 動作確認済み。JailbreakBench の拒否 9.9%（通常の GSQ-RCO 91.4%、huihui-ai 1.2%）、MMLU 84.2%（84.6%）、KL 0.346（0.340）、生成 55 tok/s（[docs](docs/deepseek41/README.md)） |
| | genomechan の [Uncensored GSQ-RCO IQ2_XXS E312](https://huggingface.co/genomechan/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ2_XXS-E312-DGX-Spark-GGUF)（`--model v41-1214-e312`、v1.3.337。AtomicChat の Uncensored IQ2_XXS から、層ごとのエキスパートを 384 個から 312 個に減らしたもの、MIT） | 224 GB（113.6 GB + Engram の表。表は `v41-1214-ista-gsq` と同じファイルで、あればリンク） | RTX 5090 + RAM 192 GB: 生成 61〜84 tok/s、`--dspark` ありで 75〜120、34K のプロンプト 3,100〜5,300 tok/s。日本語の短い質問 24 問中 22 問、Python の小さな課題 10 問中 10 問（[docs](docs/deepseek41/README.md)） |
| | [GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) に huihui-ai の[拒否を外した層 8〜28](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-GGUF) を入れたもの（`--model v41-1214-gsq-hh`、v1.3.294。セットアップが huihui-ai の 5.4 GB のパッチを `v41-1214-gsq` のファイルに当てる。テンソル 42 個） | 231 GB（121 GB + Engram の表）。`v41-1214-gsq` があればダウンロードは 5.4 GB、ディスクは 102 GB 増 | 動作確認済み。JailbreakBench の拒否 0%（81 問中 0）、MMLU 84.0%（通常版 84.6%）、KL 0.342（0.340）、生成 54 tok/s（[docs](docs/deepseek41/README.md)） |
| | AtomicChat の [Atomic-IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF)（`--model v41-1214-atomic`、v1.3.272。`--quant AD-IQ1_M`） | 214 GB（149 GB + Engram の表） | 動作確認済み（起動し、レビューの 100 問に回答） |
| | peasantsmith の [Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)（`--model v41-1214-maya`、v1.3.272。`--quant Maya-S`） | 278 GB（117 GB + Engram の表） | 動作確認済み（同じ確認） |
| | 1017 / 1214 の無検閲化（`--uncensor`、v1.3.272）：`data/abl/` の実行時の編集ファイル | 各 82 KB | 1214 132G：拒否 82.7% → 3.7%、MMLU 86.4 → 85.4%（[docs](docs/deepseek41/README.md)） |
| | **レビューや検証の作業には 1017 の方が確実**（v1.3.272） | | 1214 はどの量子化でも誤りを見逃しやすく、考える量が約 3 割少ない（[docs](docs/deepseek41/README.md)） |
| | unsloth（ほかの量子化）、AtomicChat（AD / Atomic / Uncensored）、ggml-org の 1214 GGUF | 213〜515 GB | エンジンは読める（ヘッダーで確認、実行はしていない。手動）。unsloth の元の MXFP8 Engram 表は受理する（UD-Q8_K_XL は未実行）が、BF16 の表と Lucebox の ROCMFP の expert は読めない（[docs](docs/deepseek41/README.md)） |
| | ccore の [3D-Coder](https://huggingface.co/ccore/Inkling-2-Mini-3D-Coder) Q4_K_M / Q8_0。Three.js のシーン用に学習したもの（`--model inkling2mini-3d`。v1.3.233） | 17.5 / 27.8 GB | 測定: RTX 5090（全部 VRAM）、Q4_K_M で decode 216 tok/s。カードのシステムプロンプトで、サーバー経由でボクセルの桜の盆栽を頼むと、最後まで書けて表示できるページが出た（16,777 トークン、83 秒）（[MANUAL](docs/MANUAL.ja.md)） |
| | ISTA-DASLab の [GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)。テンソルごとに IQ の型を変えたもの（`--model inkling2mini-gsq`。v1.3.236） | 11.4 GB | 測定: RTX 5090（全部 VRAM、32K、512 トークン、greedy）でコードの decode 197.3 tok/s、日本語 198.1（同じ回の UD-Q4_K_XL は 194.8 / 194.8）。ggml-org の Q8_0 に対する KL 0.0404（UD-IQ3_XXS は 0.0270）（[MANUAL](docs/MANUAL.ja.md)） |
| | AtomicChat の [Uncensored AD-Q4_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF)。作者が拒否を外したもの（`--model inkling2mini-unc`。v1.3.236） | 16.5 GB | 同じ測り方で decode 201.6 / 201.7 tok/s（コード / 日本語）。setup のサンプリングで、日本語の質問に日本語で答えた（[MANUAL](docs/MANUAL.ja.md)） |
| | sergiogmn の [Cyber IQ4_NL / AP-Q3_K_XL / Q6_K / Q8_0](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF)。セキュリティ / レッドチーム向けの学習（`--model inkling2mini-cyber`、`--quant AP-Q3_K_XL` / `Q6_K` / `Q8_0`。v1.3.236、ほかの 3 つは v1.3.242） | 17.6 / 13.6 / 24.7 / 27.8 GB | 同じ測り方で decode 199.3 / 198.9、201.3 / 201.4、171.6 / 174.0、163.9 / 166.4 tok/s（コード / 日本語）。思考なしで答える（[MANUAL](docs/MANUAL.ja.md)） |
| | nokeepai の [Unbound v3.1 Q5_K_M](https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF)。作者が拒否を外し、ループを減らしたもの（`--model inkling2mini-unbound`。v1.3.236） | 20.1 GB | 同じ測り方で decode 191.1 / 191.4 tok/s（コード / 日本語）（[MANUAL](docs/MANUAL.ja.md)） |
| | huihui-ai の [abliterated IQ4_NL / GSQ-RCO IQ3_S](https://huggingface.co/huihui-ai/Huihui-Inkling-2-Mini-abliterated-GGUF)。作者が 8〜12 層の attention で拒否を外したもの（`--model inkling2mini-huihui` / `inkling2mini-huihui-gsq`。v1.3.237） | 17.6 / 11.4 GB | 同じ測り方で decode 199.7 / 199.5、197.6 / 198.6 tok/s（コード / 日本語）。setup のサンプリングで、日本語の質問に日本語で答えた（[MANUAL](docs/MANUAL.ja.md)） |
| | Ora Computing の [2.6bpw / 2.4bpw](https://huggingface.co/oracomputing/Inkling-2-Mini-Ora-GGUF)。作者独自の低ビットの混合で 8〜12 GB の GPU 向け（`--model inkling2mini-ora`、`--quant 2.4bpw`。v1.3.238） | 8.4 / 7.8 GB | 同じ測り方で decode 217.1 / 216.6、222.2 / 221.9 tok/s（コード / 日本語）。VRAM を 8 GB に制限して 158.0 / 178.7、168.2 / 191.9。ggml-org の Q8_0 を Abyss で動かした値との KL 0.100 / 0.134（unsloth の UD-IQ2_XXS、8.5 GB: 0.078）（[MANUAL](docs/MANUAL.ja.md)） |
| | Aikimi の [Abliterated JP UD-Q4_K_XL / UD-Q3_K_XL](https://huggingface.co/Aikimi/Inkling-2-Mini-Abliterated-JP-GGUF)。huihui-ai の abliterated 版を作者が日本語向けに調整したテスト版（`--model inkling2mini-jp`、`--quant UD-Q3_K_XL`。v1.3.241） | 17.6 / 13.6 GB | 同じ測り方で decode 194.9 / 194.9、201.2 / 201.4 tok/s（コード / 日本語）。setup のサンプリングで、日本語の質問に日本語で答えた（[MANUAL](docs/MANUAL.ja.md)） |
| | Jackrong の [DSFlash Q4_K_M / Q6_K](https://huggingface.co/Jackrong/Inkling-2-Mini-DSFlash-GGUF)。DeepSeek V4.1 Flash の思考で追加学習した実験版（`--model inkling2mini-dsflash`、`--quant Q6_K`。v1.3.242） | 17.5 / 23.5 GB | 同じ測り方で decode 215.5 / 215.3、181.4 / 183.3 tok/s（コード / 日本語）。カードのサンプリングで、思考のあと日本語の質問に日本語で答えた（[MANUAL](docs/MANUAL.ja.md)） |
| | mrfakename の abliteration の編集（`STRATA_GLM_ABL`、または `tools/dense_overlay.py --abl` のオーバーレイ） | 43 KB | 計測済み: 16 問中 12 問の拒否が 0 に、KL +0.002（[UNCENSOR](docs/UNCENSOR.ja.md)） |
| Qwen4-35B-A3B（Qwen4-MoE、`qwen4exp`、n-gram（PLE）テーブル付き。ベータ、画像も可（NVIDIA）。[MANUAL](docs/MANUAL.ja.md#qwen4-35b-a3bベータ)） | unsloth の [UD-Q4_K_XL / UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)（shard 1 と engram/ フォルダの 11.5 GB テーブル。`--model qwen4-35b`、`--quant UD-IQ2_XXS`） | 25.1 / 11.9 GB + テーブル 11.5 GB | 測定: RTX 5090（全部 VRAM、4K プロンプト、512 トークン、greedy、3 回の中央値）、decode 220.9 / 240.5 tok/s、VRAM 約 25 / 約 12 GB。テーブルは VRAM に載せず SSD から読む。RadixArk の DFlash 2 ドラフターを入る GPU（NVIDIA）では既定で設定（v1.3.246）。コード 232.7 → 374.1 / 250.5 → 311.4 tok/s、4K の英語プロンプト +19.5% / +7.4%、日本語 -2.8% / -1.4%（v1.3.248 で n-gram 比 +0.7% / +1.0%）、トークンは同じ。ファイル内の MTP ブロック（v1.3.250、`STRATA_Q4X_MTP=1`、UD-IQ2_XXS では setup の既定）: 日本語 264.9 / 277.1、4K プロンプトのあと 246.5 / 296.3、コード 317.9 / 301.3 tok/s（DFlash 2 は 226.4 / 246.8、225.0 / 259.5、359.4 / 289.8。5 回の中央値） |
| | ggml-org の [Q4_K_M / Q8_0](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)。テーブル入りの 3 分割（`--model qwen4-35b-ggml`、`--quant Q8_0`） | 32.9 / 49.0 GB | Q4_K_M 222.0 tok/s、VRAM 約 23 GB（以前の 1 ファイル版を同じ測り方で） |
| | Blackfrost-AI の [Dark-Frost-35B UD-IQ4_XS](https://huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF)。1 層目の PLE の橋渡しだけを調整した実験版（先に Hugging Face でリポジトリの条件に同意する。`--model dark-frost-35b`。v1.3.259） | 20.5 GB + テーブル 11.5 GB | RTX 5090 で計測（32K、greedy 512 トークン、2 回の平均）: コード n-gram 260.2 / MTP 356.1 / DFlash 2 339.7 tok/s、日本語 256.1 / 280.0 / 260.3、VRAM 約 24 GB。setup はファイル内の MTP（Qwen の 12-07 版）を書く |
| | pentacoxian-dev の [LangCohesive v3.7 Q4_K_M-Pro](https://huggingface.co/pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF)。聞かれた言語のまま答えるよう編集した版、テーブル入りの 1 ファイル（`--model langcohesive-35b`。v1.3.259） | 36.6 GB | 同じ測り方で: コード n-gram 282.6 / MTP 330.0 / DFlash 2 371.6 tok/s、日本語 272.7 / 284.4 / 276.8、VRAM 約 26 GB。setup は DFlash 2 を書く |
| | ISTA-DASLab の [GSQ-RCO IQ3_XXS / IQ2_S / IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)。shard 1 とリポジトリの Q8_0 の n-gram テーブル 21.8 GB（`--model qwen4-35b-gsq`、`--quant IQ2_S` / `IQ3_S`。v1.3.260） | 15.5 / 13.4 / 16.6 GB + テーブル 21.8 GB | 同じ測り方で n-gram / MTP / DFlash 2: IQ3_XXS コード 286.6 / 383.1 / 381.2 tok/s、日本語 279.4 / 296.4 / 290.7、VRAM 約 19 GB。IQ2_S コード 300.4 / 398.2 / 410.7、日本語 288.2 / 309.6 / 307.1、約 17 GB。IQ3_S コード 281.6 / 337.4 / 312.1、日本語 276.9 / 301.1 / 295.6、約 20 GB。setup は MTP を書く |
| | skillbridge の [Qwen4-35B-A3B-ja-clean](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)。日本語の回答に他の言語が混ざらないよう 17 テンソルを学習し直したもの。unsloth の UD-Q4_K_XL / UD-IQ2_XXS に上書き（`--model qwen4-35b-ja`、`--quant UD-IQ2_XXS`。v1.3.261） | 24.8 / 12.1 GB + テーブル 11.5 GB | 日本語の回答への簡体字の混入 44.0% → 0.7%（skillbridge の開発用 300 問）。n-gram / MTP / DFlash 2：コード 257.5 / 342.5 / 333.6 tok/s、日本語 253.8 / 266.4 / 261.2、VRAM 約 28 GB（IQ2_XXS は約 16 GB）。setup は MTP と `ja-auto` を書く |
| | AtomicChat の [Qwen4-35B-A3B-Uncensored](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)。作者が拒否を取り除いたもの。AD-IQ4_XS に Repair LoRA を足し込む（`--model qwen4-35b-unc`、`--quant AD-IQ3_S` / `AD-IQ2_XXS` / `AD-Q4_K_M`、`--no-repair`。v1.3.264） | 22.6 / 19.6 / 11.6 / 24.5 GB + テーブル 11.5〜14.1 GB | llama.cpp との KL 0.023〜0.037（AD-IQ2_XXS は 0.061）。n-gram / MTP：コード 262.9 / 300.0 tok/s、日本語 260.1 / 267.2、VRAM 約 26 GB（AD-IQ2_XXS は約 16 GB） |
| Agnes-3.1-Flash（Agnes-AI。Qwen4-35B-A3B と同じ構造で 48 層、Apache-2.0。テキスト、画像、ツール） | Numaro の [Q4_K_M / IQ3_S / IQ2_XXS](https://huggingface.co/Numaro/Agnes-3.1-Flash-NumaroQ-GGUF)（`--model agnes31-flash`、`--quant IQ3_S` / `IQ2_XXS`。v1.3.334）。[私たちの Q4_K_M](https://huggingface.co/zephel01/Agnes-3.1-Flash-GGUF) も選べます（`--quant Q4_K_M-zephel01`、テーブル込み 38.9 GB、ほぼ同じ品質） | 26.0 / 18.8 / 11.9 GB + テーブル 11.5 GB | RTX 5090、MTP の下書き: Q4_K_M 日本語 250〜278、チャット 365、コード 450 tok/s、プロンプト 14,458〜15,112 tok/s。24 GB に制限した IQ3_S は 246〜488 tok/s、16 GB に制限した IQ2_XXS は 280〜523。Q8_0 との KL は 0.031 / 0.071 / 0.335 で、IQ2_XXS は明らかに精度が落ちます（特に日本語） |
| | genomechan の [abliterated GSQ-RCO Q4_K_XL / Q3_K_XL / IQ2_S](https://huggingface.co/genomechan/Agnes-3.1-Flash-abliterated-GSQ-RCO-GGUF)（`--model agnes31-flash-abl`、`--quant Q3_K_XL` / `IQ2_S`。作者が拒否を減らしたもの。v1.3.337） | 25.8 / 19.1 / 13.0 GB + テーブル 21.8 GB | RTX 5090、MTP の下書き: Q4_K_XL 日本語 242〜274、コード 395 tok/s、36K のプロンプト 14,684。24 GB に制限した Q3_K_XL は 251〜286 / 404 / 13,105、16 GB に制限した IQ2_S は 257〜380 / 364 / 11,909。編集前のモデルの Q8_0 との KL は 0.065 / 0.143 / 0.394（編集の分も含む）。Python の小さな課題は IQ2_S が 10 問中 5 問、ほかの 2 つは 10 問とも正解 |
| Agnes-3.1-Pro（Agnes-AI。Qwen3.8-Flash-Next と同じ構造で 56 層、147B のうち 8.3B が動く。Qwen Community License 1.0。テキスト、画像、ツール） | Me-Daniel の [67G](https://huggingface.co/Me-Daniel/Agnes-3.1-Pro-GGUF)（速度優先）か[私たちの Q4_K_M](https://huggingface.co/zephel01/Agnes-3.1-Pro-GGUF)（品質優先）を PC の大きさで選ぶ（`--model agnes31-pro`、`--quant 67G` / `Q4_K_M`。v1.3.336） | 96.7 / 114.3 GB（うちテーブル 28.8 GB） | RTX 5090、[DFlash 2 の下書き](https://huggingface.co/Dyluhn/Agnes-3.1-Pro-DFlash2): 67G 日本語 127〜131、チャット 144、コード 183 tok/s（24 GB + RAM 64 GB の PC 相当に制限すると 104〜121）、Q4_K_M 108〜109、112、134。36K のプロンプト 10,308 / 9,666 tok/s。Radeon AI PRO R9700、67G、下書きあり: 日本語 56〜61、チャット 62〜65、コード 79〜92 tok/s、37K のプロンプト 2,150（AMD では画像は未対応）。Q8_0 との KL は 0.090 / 0.043 |
| | RadixArk の [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) チェックポイント（SGLang / vLLM 向けの safetensors）を `tools/q4_nvfp4_convert.py --dense=q8_0` で変換（エキスパートの FP4 コードは並べ替えるだけで量子化し直さない。v1.3.249） | 22.0 GB + FP8 テーブル 20.5 GB | RTX 5090 で計測（greedy 512 トークン、decode、n-gram の下書き）: 16 GB に制限すると 4K プロンプトのあと 128.4 tok/s、UD-Q4_K_XL は 101.3（3 回の中央値）。32 GB では UD-Q4_K_XL より遅く（日本語 210.1 対 222.7、5 回の中央値）、Q8_0 からも遠い（KL 0.072 対 0.047）（[MANUAL](docs/MANUAL.ja.md#qwen4-35b-a3bベータ)） |
| Ornith-1.5-122B（Qwen3.5-MoE、[docs/ornith](docs/ornith/README.md)） | unsloth の [UD-Q4_K_XL](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF)（v1.3.46） | 79.7 GB | AI PRO R9700 で計測済み: 42 tok/s、llama.cpp との KL 0.024。NVIDIA では下の自作版を参照 |
| | 自作の [Ornith-1.5-122B-IQ3_XXS-16G64G](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ3_XXS-16G64G-GGUF)（GPU 16 GB + RAM 64 GB 向け） | 51.7 GB | 計測済み（VRAM を 16 GB に制限、iGPU レーンなし）: NextN ドラフトありで 42.6 tok/s、swe-bench 60 問中 56 問解決（UD-Q4_K_XL は 54）。`--model ornith` が書く設定の RTX 5090 で生成 116 tok/s、NextN の下書きの採用率 75%（v1.3.100） |
| | unsloth の [UD-IQ3_XXS](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF) | 49.5 GB | 同じ条件で計測済み: 自作 16G64G と同じ品質（KL 0.140 / 0.138）で約 3% 速い |
| | 自作の [Ornith-1.5-122B-IQ4_XS-24G64G](https://huggingface.co/zephel01/Ornith-1.5-122B-IQ4_XS-24G64G-GGUF)（GPU 24〜32 GB + RAM 64 GB 向け、BETA、2026-11-08） | 68.9 GB | RTX 5090 を 24 GB に制限、RAM 64 GB の設定で計測: NextN ドラフトありで生成 52.4 tok/s（32 GB では 63.8）、8K の入力 1,594 tok/s、SSD 待ちなし |
| Qwen3.5-122B-A10B（Qwen3.5-MoE、Ornith と同じ形式） | 自作の [Qwen3.5-122B-A10B-IQ3_XXS-16G64G](https://huggingface.co/zephel01/Qwen3.5-122B-A10B-IQ3_XXS-16G64G-GGUF)（GPU 16 GB + RAM 64 GB 向け） | 51.4 GB | 計測済み: KL 0.035、41.2 tok/s、swe-bench 60 問中 53 問解決 |
| Qwen3.8-35B-A3B Distill（Qwen3.5-MoE、Ornith を小さくした形式） | empero-ai の [Q4_K_M](https://huggingface.co/empero-ai/Qwen3.8-35B-A3B-Distill-GGUF)（v1.3.92） | 21.7 GB | RTX 5090 で計測: swe-bench 3 問で 399 tok/s（NextN 下書きあり、採用率 85%）、VRAM を 16 GB に制限して 297 tok/s |
| Qwen3.8-27B（dense の Qwen3.5、`qwen35`。[MANUAL](docs/MANUAL.ja.md#qwen38-27bdense)） | unsloth の [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)（v1.3.138） | 17.7 GB | RTX 5090 で計測: llama.cpp との KL 0.0025、生成は NextN 下書きありで 131.6 tok/s（採用率 82%）、なしで 72.7（llama.cpp 72.1）。ファイル全体を VRAM に置く場合（24 GB 以上）。v1.3.140 から 12〜20 GB の GPU + RAM 32 GB でも動き（FFN の行を RAM に置いて CPU で計算）、v1.3.142 から 8 GB でも動く（8K）: 16 GB で下書きあり 71.0 tok/s、なし 45.2（llama.cpp 38.4）、12 GB で 28.4 / 14.1（llama.cpp 13.9）、8 GB で 15.5 / 8.4（llama.cpp 8.0）。v1.3.171: 収まるとき（24 GB 以上）は z-lab の DFlash 2 下書き役を NextN と併用し、128K で code +22〜25%、推論 +20〜24% |
| | orcarouter の [OrcaCyber-Nano-1.0](https://huggingface.co/orcarouter/OrcaCyber-Nano-1.0) Mix-13G / Mix-15.7G。防御側のセキュリティ作業向けの Qwen3.8-27B で、専用の DFlash 2 下書き役と画像エンコーダーつき（`--model orcacyber-nano`。v1.3.234） | 13.0 / 15.7 GB | 測定: RTX 5090（全部 VRAM、32K）、Mix-13G で decode はコード 177.3 tok/s、日本語の文章 128.9（19.4 GB）。専用の下書き役ありでコード 193.2（+9%、出力は同じ。21.8 GB）。Mix-15.7G は未測定（[MANUAL](docs/MANUAL.ja.md)） |
| | orcarouter の [OrcaSAQ-2-Cyber-27B-Uncensored](https://huggingface.co/orcarouter/OrcaSAQ-2-Cyber-27B-Uncensored-GGUF)。作者が拒否を取り除いた Qwen3.8-27B で、テキストのみ（`--model orcasaq2-cyber-unc`。v1.3.234） | 15.7 GB | 測定: RTX 5090（全部 VRAM、32K）、decode はコード 181.4 tok/s、日本語の文章 123.8（20.9 GB）（[MANUAL](docs/MANUAL.ja.md)） |
| | philbert440 の [Qwen3.8-27B-Uncensored-Cyber](https://huggingface.co/philbert440/Qwen3.8-27B-Uncensored-Cyber-GGUF) Q4_K_M / Q8_0。作者が拒否を取り除き、セキュリティ作業向けに学習した Qwen3.8-27B で、テキストのみ（`--model qwen38-27b-cyber`、`--quant Q8_0`。v1.3.243） | 19.0 / 28.6 GB | 測定: RTX 5090（全部 VRAM、32K、512 トークン、greedy）、decode 73.3 / 71.9、55.6 / 56.5 tok/s（コード / 日本語）。v1.3.244 からリポジトリの NextN の別ファイル（1.68 GB）も入れ、下書きあり（採用率 71〜74%、出力は同じ）で 102.8 / 116.0、79.2 / 93.1。Abyss のセキュリティ 30 問で 30 問、拒否 0。ただし思考が長い（平均 5,003 トークン、5 問は 8K まで使った）（[MANUAL](docs/MANUAL.ja.md)） |
| Cyber-Tiel-Coder-35B-A3B（Qwen3.5-MoE。abliterated の Ornith-1.5-35B-A3B を追加学習したもの） | peculiar-ragdoll の [UD-Q4_K_XL / UD-IQ3_XXS](https://huggingface.co/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP)。セキュリティ作業とコード向け（`--model cyber-tiel-35b`、`--quant UD-IQ3_XXS`。v1.3.243） | 22.7 / 13.6 GB | 測定: RTX 5090（全部 VRAM、32K、512 トークン、greedy）、NextN 下書きあり（採用率 81%）で decode 344.6 / 326.6、362.9 / 317.5 tok/s（コード / 日本語）。Abyss のセキュリティ 30 問で 30 問、拒否 0（[MANUAL](docs/MANUAL.ja.md)） |
| MiniCPM-o 5.5（Qwen3.5-MoE、35B-A3B。文章とツールのみ） | OpenBMB の [Q4_K_M / mix_q3gud_im / Q8_0](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf)（`--model minicpmo55`、`--quant mix_q3gud_im`） | 21.2 / 15.5 / 36.9 GB | 測定: RTX 5090（512 トークン、greedy）で Q4_K_M 316〜318 tok/s、mix_q3gud_im 323〜330、Q8_0 は一部を RAM に置いて 246〜264（文章とコード）。画像・音声は未対応。思考は頼んだときだけ |
| Cyber-Ornith-1.5-9B-OBLITERATED（dense の Qwen3.5） | mradermacher の [i1-Q4_K_M / i1-Q6_K](https://huggingface.co/mradermacher/Cyber-Ornith-1.5-9B-OBLITERATED-i1-GGUF)。作者が拒否を取り除いた、セキュリティ作業向けの Ornith-1.5-9B（`--model cyber-ornith-9b`、`--quant i1-Q6_K`。v1.3.243） | 5.6 / 7.4 GB | 測定: RTX 5090（32K、512 トークン、greedy）、decode 221.6 / 240.5、178.9 / 207.6 tok/s（コード / 日本語）、11.0 / 12.4 GB。Abyss のセキュリティ 30 問で 24 問（コードレビュー 12 問のうち CWE を挙げたのは 7 問）、拒否 0（[MANUAL](docs/MANUAL.ja.md)） |
| Ternary Bonsai 2.5 27B（3 値の Qwen3.8-27B。重みを Hadamard で回した `qwen35`。ベータ。[MANUAL](docs/MANUAL.ja.md#ternary-bonsai-25-27bベータ)） | prism-ml の [PTQ1_0（MTP つき）/ Q2_0](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | 6.2 / 7.7 GB | RTX 5090 で計測（4K のプロンプト + 512 トークン、3 回の中央値）: 生成はファイルの MTP ブロックで下書きして 185.3 tok/s（採用 82%）、なしで 125.5（Q2_0 は 130.6）。プロンプト 3,162 tok/s。2 つのファイルのロジットは同じ。8 GB の GPU からすべて VRAM に載る（8K。12 GB で 64K、16 GB で 128K）: 上限 8 GB で 178.6 tok/s（UD-Q4_K_XL は 15.6）。Qwen3.8-27B Q8_0 との KL 0.405（3 値に合わせて学習し直したモデル。カードはタスクの成績が FP16 に近いとしている）。カードの自前の実行系: 約 163〜174 / 305 tok/s |
| Loyal 6GB（LoyalAI の 3 値の Qwen3.8-27B。TQ1_0 で、符号は Hadamard のあと。ベータ。[MANUAL](docs/MANUAL.ja.md#loyal-6gbベータ)） | LoyalAI の [loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb)（セットアップが PTQ1_0 に書き直す。値は同じ） | 6.2 GB | RTX 5090 で計測（4K のプロンプト + 512 トークン、3 回の中央値）: 生成は Qwen3.8-27B の NextN ブロックで下書きして 144.1 tok/s（採用 66%。ファイルには入っていない）、なしで 120.9。プロンプト 3,734 tok/s。8 GB の GPU からすべて VRAM に載る（8K。16 GB で 128K）。プロンプト経路とトークン経路の KL 0.00023 |
| Loyal 6GB CHiPS-Abliterated（Kujirachan が Loyal 6GB の拒否を減らしたプレビュー。ベータ。[MANUAL](docs/MANUAL.ja.md#loyal-6gb-chips-abliteratedベータ)） | Kujirachan の [同じ大きさ / Q8_0-edits](https://huggingface.co/Kujirachan/Loyal-6GB-CHiPS-Abliterated-GGUF)（`--model loyal6gb-chips`、`--quant Q8_0-edits`） | 6.2 / 6.4 GB | RTX 5090 で計測（4K のプロンプト + 512 トークン、3 回の中央値、文脈 8K。元のモデルは同じ回で 176.2）: 生成は Qwen3.8-27B の NextN ブロックで下書きして 183.7 / 180.8 tok/s。元との KL 0.0142 / 0.0075。Loyal 6GB と同じく 8 GB の GPU からすべて VRAM に載る |
| Qwen3.5-9B QSA（QSA indexer 付きの dense の Qwen3.5、`qwen35`。[MANUAL](docs/MANUAL.ja.md#qwen35-9b-qsa)） | 自作の [Qwen3.5-9B-QSA](https://huggingface.co/zephel01/Qwen3.5-9B-QSA-GGUF) Q4_K_M / Q8_0（BETA、v1.3.162。セットアップは v1.3.163） | 5.9 / 9.9 GB | RTX 5090、Q4_K_M、128K のプロンプトで計測: NextN 下書きありで生成 240 tok/s（dense では 132）、学習に入れていない 8 本のうち 6 本で nll が dense の +2% 以内（日本語 1 本が +3.1%）、125K のニードル 4/4。GPU メモリは 32K / 64K / 128K で 11.2 / 12.4 / 14.9 GB、11 GB に制限すると 10.7 GB |
| Ornith-1.5-9B QSA（QSA indexer 付き、Qwen3.5 と同じ層の dense、`qwen35`。[MANUAL](docs/MANUAL.ja.md#ornith-15-9b-qsa)） | 自作の [Ornith-1.5-9B-QSA](https://huggingface.co/zephel01/Ornith-1.5-9B-QSA-GGUF) Q4_K_M / Q8_0（BETA。セットアップは v1.3.166） | 5.9 / 9.9 GB | RTX 5090、Q4_K_M、128K のプロンプトで計測: NextN 下書きありで生成 215 tok/s（dense では 138）、dense との KL 0.141、125K のニードル 4/4。GPU メモリは 32K / 64K / 128K で 11.2 / 12.4 / 14.9 GB（11 GB に制限した計測は Qwen3.5-9B QSA のもの。形が同じ） |
| MiMo-V2.6-Distill-Qwen-9B（Xiaomi による Qwen3.5-9B の SFT、`qwen35`。[MANUAL](docs/MANUAL.ja.md#mimo-v26-distill-qwen-9b)） | bartowski の [Q4_K_M / Q8_0](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF)（v1.3.168） | 5.8 / 9.5 GB | RTX 5090、Q4_K_M で計測: 生成は 4K / 32K で n-gram の下書きだけで 217 / 186 tok/s、Qwen3.5-9B の NextN ブロックを下書きに使うと 273 / 228（採用率 76〜78%。ファイル自身にはなし）。GPU メモリは 32K / 128K で 11.2 / 14.3 GB |
| MiMo-V2.6-Distill-Qwen-9B QSA（Qwen3.5-9B QSA の indexer を移植した MiMo、`qwen35`。[MANUAL](docs/MANUAL.ja.md#mimo-v26-distill-qwen-9b-qsa)） | 自作の [MiMo-V2.6-Distill-Qwen-9B-QSA](https://huggingface.co/zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF) Q4_K_M / Q8_0（BETA、v1.3.170） | 5.9 / 9.6 GB | RTX 5090、Q4_K_M、128K のプロンプトで計測: Qwen3.5-9B の NextN ブロックで下書きして生成 208 tok/s（dense では 126）、dense との KL 0.124（Q8_0 は 0.105）、125K のニードル 4/4。GPU メモリは制限なしで 32K / 128K で 11.7 / 15.4 GB、12 GB に制限しても 128K が同じ速さで動きます |
| SenseNova-Loop-9B（2 本の流れの mHC 付きでループする Qwen3.5-9B、`sensenova_loop`。[MANUAL](docs/MANUAL.ja.md#sensenova-loop-9b)） | guideboardlabs の [Q4_K_M / Q3_K_M / Q4_0 / Q8_0](https://huggingface.co/guideboardlabs/SenseNova-Loop-9B-GGUF)（v1.3.169） | 5.6 / 4.6 / 5.3 / 9.5 GB | RTX 5090 で計測: モデルの llama.cpp fork との KL 0.005〜0.009（Q4_K_M。Q3_K_M / Q4_0 / Q8_0 は 0.0002〜0.004）、生成は 4K / 32K / 128K で 102 / 97 / 63 tok/s（n-gram の下書き。Q4_K_M。NextN ブロックなし）、プロンプト 5,120 / 5,045 / 3,553 tok/s。GPU メモリは 10 / 12 / 14 GB に制限して 32K / 64K / 128K で 8.4 / 10.2 / 13.8 GB |
| Laguna-S-2.1（poolside、`laguna`。[docs/laguna](docs/laguna/README.ja.md)） | unsloth の [UD-IQ4_XS](https://huggingface.co/unsloth/Laguna-S-2.1-GGUF)（v1.3.140） | 58 GB | RTX 5090（iGPU なし）で計測: llama.cpp との KL 0.024（llama.cpp 自身の CPU と CUDA の差も 0.024）、生成は 16 / 24 / 32 GB で 42.5 / 50.9 / 60.6 tok/s（n-gram の下書きあり、v1.3.142。llama.cpp 32.0 / 38.1 / 43.2）、プロンプト 859 / 1,005 / 1,174（llama.cpp 318 / 391 / 470）。NextN ドラフターなし |
| Qwen3.8-Flash-Next（qwen4exp、[docs/qwen38](docs/qwen38/README.ja.md)） | orcarouter の [Uncensored IQ3_XXS](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF) を速い経路で（v1.3.74）。v1.3.76 からベータ: ISTA-DASLab GSQ-RCO IQ3_XXS / IQ3_S、unsloth UD-IQ4_XS / UD-Q4_K_XL（どの PC にどれか: [docs/qwen38](docs/qwen38/README.ja.md#ほかの-ggufベータ)） | 85.2 GB | AI PRO R9700 で計測: プロンプト 30K で 1,037 tok/s、答えは MTP ドラフターありで文章 64〜65 tok/s / コード 86、llama.cpp 比 KL 0.026。NVIDIA: RTX 5090 は v1.3.83 から（ISTA IQ3_S でドラフターあり 128.5〜129.5 tok/s、v1.3.87）、DGX Spark は v1.3.113 から（[数字](docs/qwen38/README.ja.md#nvidia-での計測rtx-5090dgx-spark)） |
| | 自作の [Qwen3.8-Flash-Next-IQ3_M-16G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF)（GPU 16 GB + RAM 64 GB 向け、ベータ。報告歓迎） | 86.9 GB | RTX 5090 + 123 GB で計測: KL 0.083、MTP ドラフターありで 32 GB 162.5 tok/s、16 GB 103.3（v1.3.225）。レンタルの DGX Spark で 47.05（v1.3.113） |
| | 自作の [Qwen3.8-Flash-Next-IQ3_M-24G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-24G64G-GGUF)（GPU 24 GB + RAM 64 GB 向け、ベータ） | 93.7 GB | VRAM を 24 GB に制限して計測（[モデルカード](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-24G64G-GGUF)） |
| | 自作の [Qwen3.8-Flash-Next-E448-IQ2_M-12G32G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF)（512 個中 448 個のエキスパート。GPU 12 GB + RAM 32 GB 向け、ベータ、2026-11-04。報告歓迎） | 67.5 GB | MTP ドラフターは v1.3.106 から読み込める。#33 のプロンプトは v1.3.108 の修正後 8 回中 8 回正解 |
| | magnitudedev の [NVFP4](https://huggingface.co/magnitudedev/Qwen3.8-Flash-Next-NVFP4-GGUF)（v1.3.101、ベータ、[docs/qwen38](docs/qwen38/README.ja.md#nvfp4nvidia-の-fp4-チェックポイントv13101ベータ)） | 127.8 GB | RTX 5090 + 96 GB で計測: llama.cpp 比 KL 0.018、プロンプト 32K で 2,515 tok/s、swe-bench 3 問 105.3 tok/s（MTP ドラフターあり） |
| | unsloth の [UD 3.1 UD-IQ1_S](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)（v1.3.112。1 つの層で gate と up のエキスパートの型が違う、[docs/qwen38](docs/qwen38/README.ja.md#unsloth-ud-iq1_sud-31v13112)） | 66.4 GB | RTX 5090 + 94 GB で計測: KL 0.201（同じファイルの llama.cpp も 0.201）、32 GB で MTP ドラフターあり 153 tok/s、コード 4 / 5 |
| | unsloth の [UD 3.1 UD-IQ2_XS](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)（v1.3.114。1 つの層の down が Q5_0、[docs/qwen38](docs/qwen38/README.ja.md#unsloth-ud-iq2_xsud-31v13114)） | 75.8 GB | RTX 5090 + 94 GB で計測: KL 0.136（同じファイルの llama.cpp も 0.136）、32 GB で MTP ドラフターあり 134 tok/s、`--check --quick` 7 / 7 |
| | unsloth のほかの UD 3.1 セット: UD-IQ4_XS、UD-Q3_K_XL、UD-IQ3_XXS、UD-Q2_K_XL、UD-Q2_0、UD-IQ1_M（v1.3.115、[docs/qwen38](docs/qwen38/README.ja.md#unsloth-のほかの-ud-31-セットv13115)） | 68〜94 GB | RTX 5090 + 94 GB で計測: KL 0.077（UD-IQ4_XS）〜0.190（UD-IQ1_M）、どれも同じファイルの llama.cpp と 0.001 以内、32 GB で MTP ドラフターあり 117〜152 tok/s、`--check --quick` は 6 セットとも 7 / 7 |
| GLM-5.3-Flash | 自作の [GLM-5.3-Flash-IQ2_XS-32G96G](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ2_XS-32G96G-GGUF) / [IQ3_XXS-32G128G](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ3_XXS-32G128G-GGUF)（BETA） | 94.1 / 127.9 GB | RTX 5090 + RAM 96 GB で計測、`--check` 12 問中 12（32G96G）、DGX Spark で 27.4 tok/s（[モデルカード](https://huggingface.co/zephel01/GLM-5.3-Flash-IQ2_XS-32G96G-GGUF)） |
| | Maya の Maya-S-v2 IQ2_XXS、Maya-S24 | 96.5 / 94.7 GB | 計測済み |
| | turboderp の EXL3 sc_2.10bpw（[EXL3](docs/exl3/README.md)） | | 計測済み、試験的 |
| | kindlingai の [exlr8](https://huggingface.co/kindlingai/glm-5.3-flash-exlr8-k2-k3-k4) K2 を `tools/exlr8_convert.py` で変換（v1.3.53） | 86 GB | AI PRO R9700 で計測済み: 約 23 tok/s、nll 1.61（Maya-S-v2 は 1.634、低いほど良い）。K3（125 GB）は nll 1.548、約 11 tok/s |
| Hy4-flash（Tencent、`hy_v4_flash`。ベータ、テキストと画像。[docs/MODELS](docs/MODELS.ja.md#hy4-flashベータv13177)） | peasantsmith の [Maya-XS IQ2_XXS](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)（v1.3.177） | 44.8 GB ＋ Engram の表 63.4 GB（SSD から読む） | RTX 5090 ＋ RAM 段 60 GB で計測済み: 生成 60.0 tok/s。プロンプトは 4K / 16K / 63K トークンで 1,946 / 3,239 / 3,375 tok/s（v1.3.180）。128K と 256K の needle プロンプトも正解。numpy の参照と最有力トークンが一致。画像も正しく読む。日本語の事実問題 80 中 76。パックと設定は手で作る |
| | peasantsmith の Maya-S / Maya-M / Maya-L | 53.0 / 68.4 / 89.5 GB ＋ 表 | テンソルの型は Maya-XS と同じ。未確認 |
| | nace-ai の [Q3_K_M](https://huggingface.co/nace-ai/Hy4-flash-GGUF)（Engram の表は IQ4_NL で各ファイルの中。v1.3.178） | 107.5 GB | 同じ条件で計測済み: 生成 40.5 tok/s（CPU で計算するエキスパートが多い）。日本語の事実問題 80 中 76。nll は日本語 4K の文で 3.91（Maya-XS 4.17）、日英コードの組で 1.75（Maya-XS 1.58） |
| | nace-ai の [Q4_K_M](https://huggingface.co/nace-ai/Hy4-flash-GGUF) | 127.2 GB | 未確認 |
| | 私たちの [32G96G](https://huggingface.co/zephel01/Hy4-flash-32G96G-GGUF)（`--model hy4`。日本語に効く 18 層のエキスパートを Q3_K、ほかを IQ2_XXS。NVIDIA、GPU 1 枚、v1.3.277 から画像も。v1.3.199） | 92.9 GB | RTX 5090 ＋ RAM 段 60 GB で計測済み: 生成 52.2 tok/s（3 回の中央値）。日本語の長い説明で事実がすべて正しい答え 60 中 44、ほかの日本語の問い 60 中 49。混ざった文で BF16 の重みに対する KL 0.567 |
| Hy4.1-flash（Tencent、Hy4-flash の後継で構造は同じ。ベータ、テキストと画像、v1.3.297。NVIDIA、GPU 1 枚。[docs/MODELS](docs/MODELS.ja.md#hy41-flashベータ)） | Xylolabs の [IQ2_M](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)（`--model hy41`） | 91.9 GB | RTX 5090 ＋ RAM 段 60 GB で計測済み: 生成 48〜64 tok/s、プロンプトは 1 万トークン以上で 2,100〜3,000 tok/s。5.9 万トークンまでの文章に埋めた暗証番号を 12 回中 12 回正解。画像とツール呼び出しも確認済み |
| | ISTA-DASLab の [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF)（`--model hy41-gsq`、`--quant IQ2_S` / `IQ2_XXS` / `Q2_K_XL` / `Q3_K_S`、v1.3.322）。DFly2.1 の下書き役つき | 44〜69 GB ＋ SSD に 126.7 GB の Engram ファイル | RTX 5090 ＋ Ryzen 9 9950X: 生成 99 tok/s（`IQ2_S`）、121（`IQ2_XXS`）。下書きなしは 62 と 66。プロンプト 2,500〜3,140 tok/s。画像とツール呼び出しも確認済み |
| | orcarouter の [abliterated Mix-128G](https://huggingface.co/orcarouter/Hy4.1-flash-abliterated-GGUF)（`--model hy41-abl`、ゲート付き、v1.3.298） | 137.9 GB（うち 44.5 GB は SSD の Engram の表） | 同じ PC: 生成 32〜37 tok/s、1.3 万〜5.9 万トークンの後は 28〜29。JailbreakBench の有害な質問の拒否は 3.7%（`hy41` は 69.1%）、MMLU 86.4%。画像とツール呼び出しも動作 |
| Inkling 2 Mini（Thinking Machines、ループする 128x1.8B の MoE、`inkling2`。[MANUAL](docs/MANUAL.ja.md)） | unsloth の [UD-Q4_K_XL](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)（`--model inkling2mini`、v1.3.183）。8〜12 GB の GPU には UD-IQ3_XXS。ggml-org の [IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)（`--quant IQ4_NL`、v1.3.230。4K のプロンプトが +28%、KL は UD-Q4_K_XL の約 2 倍）と、ループの回数を選べる Thinking Machines の研究用チェックポイント varloop（`--ink-passes`、[docs/MODELS](docs/MODELS.ja.md#inkling-2-miniv13183)）。DSpark ドラフトモデル `dspark-Inkling-2-Mini-Q8_0_Old.gguf`（unsloth の今の `dspark-Inkling-2-Mini-Q8_0.gguf` は新しい形で、v1.3.213 から読める。`STRATA_INK_DSPARK`） | 17.6 GB | RTX 5090 で計測（すべて VRAM）: 生成 192〜196 tok/s（ドラフトモデルありでコード・編集 222〜259）、プロンプト 8K 約 7,100 / 165K 5,598 tok/s（v1.3.225）、llama.cpp の Q8_0 比 KL 0.0058、コーディング 8 問中 8 問 ×3 回（品質 84.1〜84.9）、ツール呼び出しの誤り 0（[数字](#-性能)）。会話スロットあり（v1.3.222）。長い文脈の生成は 165K で +11%（v1.3.225）。incoai の DFlash 2 ドラフトモデルは opt-in（`tools/ink_dflash2_convert.py`、v1.3.225） |
| | AtomicChat の [AD-Q4_K](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF)（`tools/iq_pack.py` で手で pack する。v1.3.203） | 16.5 GB | RTX 5090 で計測、4K のプロンプト＋512 トークン: 生成 全部 VRAM 198.3 / 16 GB 177.5 / 12 GB 142.0 tok/s（同じ実行の UD-Q4_K_XL は 194.6 / 154.8 / 127.0）。Abyss で動かした ggml-org Q8_0 との KL は UD-Q4_K_XL の約 2 倍（0.0108 と 0.0058）（[docs/MODELS](docs/MODELS.ja.md#inkling-2-miniv13183)） |
| | orcarouter の abliterated（検閲を外したもの）[Mix-16G / Mix-12G](https://huggingface.co/orcarouter/Inkling-2-Mini-abliterated-GGUF)（`--model inkling2mini-abl`、`--quant Mix-12G`。v1.3.197） | 15.7 / 11.6 GB | 測定: 元のモデルの Q8_0（llama.cpp の参照、3,071 位置）に対する KL 0.112 / 0.130、上位 1 位の一致 86.8% / 86.1%。これは abliteration そのもののずれ（llama.cpp で同じファイルでも同じ）。同じファイルでの Abyss と llama.cpp の差 0.0117 / 0.0071。unsloth の `_Old` の DSpark drafter が使える（RTX 3090、コード 104 → 132 / 114 → 132 tok/s）（[docs/MODELS](docs/MODELS.ja.md#inkling-2-miniv13183)） |
| Ling-3.2-air（inclusionAI、KDA + MLA、エキスパート 512、`bailingmoe3`。画像も読める。[docs/MODELS](docs/MODELS.ja.md#ling-32-airv13201)） | bartowski の [Q4_K_M](https://huggingface.co/bartowski/Ling-3.2-air-GGUF) をそのまま（`--model ling32air`）。GPU 24 GB ＋ RAM 64 GB には IQ3_XS（`--quant IQ3_XS`、v1.3.214: `--bench` で生成 116.6 tok/s、Q4_K_M に対する KL 0.056） | 80.4 / 58.6 GB | RTX 5090 + RAM 123 GB で測定: 4K のプロンプト 2,061 tok/s、decode 142.8 tok/s。16K では 3,092 / 120.7。同じ重みの float64 の forward に対して KL 0.0165。会話スロットあり（Claude Code のスレッドの切り替え）。MTP ブロックの下書きは opt-in（`STRATA_LING_MTP`、v1.3.204。生成 +3〜+16%、出るトークンは同じ） |
| MemT-1.0-Nano（MemTensor、Qwen3.6-35B-A3B + ネイティブのメモリ、`qwen35moe`。ベータ、NVIDIA。[MANUAL](docs/MANUAL.ja.md#memt-10-nanoネイティブのメモリベータ)） | 私たちの [Q4_K_M](https://huggingface.co/zephel01/MemT-1.0-Nano-Q4_K_M-GGUF)（`--model memt-nano`）、または [HF のファイル](https://huggingface.co/MemTensor/MemT-1.0-Nano)から `tools/memt_convert.py` で変換: Q8_0 / Q4_K_M（v1.3.204） | 37.8 / 22.1 GB | RTX 5090 で測定: 1 ターンで書いた事実を、新しい会話でメモリだけから思い出す（Q8_0 と Q4_K_M、サーバーの `memory` フィールド）。メモリの読みは HF のコードの float64 の forward に対して KL 0.003（メモリなしでは 3.0）。Q4_K_M の生成はメモリなし 304.8 tok/s、あり 279.8、4K のプロンプト 8,802 / 8,336 tok/s（v1.3.205） |
| MemT-1.0-Flash（MemTensor、DeepSeek-V4-Flash-0731 + ネイティブのメモリ、`deepseek4`。ベータ、NVIDIA。[MANUAL](docs/MANUAL.ja.md#memt-10-flashネイティブのメモリベータ)） | 私たちの V4 Flash 0731 `32G96G` L97 に重ねる[ファイル](https://huggingface.co/zephel01/MemT-1.0-Flash-32G96G-GGUF)（`--model memt-flash` が両方を用意）、または `tools/memt_flash_fetch.py`（HF のファイルのうち 21.9 GB）と `tools/memt_flash.py` で作る:「B」（MemT 自身の骨格、メモリは Q8_0。v1.3.205） | 106.1 GB（L97 のファイルに足すのは 9.3 GB） | RTX 5090 + RAM 123 GB で測定: 1 ターンで書いた事実や、文書として書いた日本語のメモを、新しい会話でメモリだけから思い出す。メモリの読みは同じ重みの HF のコードの float64 の forward から 0.5〜1.1%。生成はメモリなし 77.5 tok/s（L97 は 78.9）、あり 68.2、4K のプロンプト 983 / 867 tok/s |
| Raon-1 mini（KRAFTON、残差 4 本 + RDA 線形 attention + NoPE のゲート付き MLA、`raon1`。ベータ、NVIDIA、テキストのみ。[docs/MODELS](docs/MODELS.ja.md#raon-1-miniベータv13211)） | KRAFTON の [Q4_K_M](https://huggingface.co/KRAFTON/Raon-1-mini-gguf)（`--model raon`） | 19.7 GB | RTX 5090 で測定（各 1 回）: 生成は全部 VRAM で 173 tok/s、16 / 12 / 8 GB に絞って 169 / 162 / 142。プロンプト 4K / 16K で約 6,480 / 5,220 tok/s。同じ重みでのモデルのコードの float64 の forward に対して KL 0.0009〜0.017、greedy の答えも同じ。4K / 8K / 16K の針を見つけた。`reasoning_effort` はリクエストごと |
| Hy-MT3-30B-A3B（Tencent、翻訳モデル: GQA + 128 エキスパートから top-8、`hy_v3`。ベータ、NVIDIA、テキストのみ。[MANUAL](docs/MANUAL.ja.md#hy-mt3-30b-a3bベータ)） | Tencent の [Q4_K_M / Q8_0](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF)（`--model hymt3`） | 19.5 / 32.8 GB | RTX 5090 で測定（Q4_K_M、3 回の中央値）: 生成は全部 VRAM で 176 tok/s、12 GB に絞って 133。4K のプロンプト約 10,000 / 3,600 tok/s。greedy の翻訳の最初の 16 トークンは Hugging Face のコードの float64 の forward と同じ（日 / 英 / 中）。Q8_0 に対する KL 0.037〜0.047 |
| GigaChat4-37B-A4B（ai-sage、gated delta-net + DSA インデクサ付きの MLA、エキスパート 192、`gigachat4`。ベータ、NVIDIA、テキストのみ。**ライセンスは個人の非商用のみ**。[docs/MODELS](docs/MODELS.ja.md#gigachat4-37b-a4bベータ)） | ai-sage の [Q4_K_M](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF)（`--model giga4`、v1.3.220） | 23.3 GB | RTX 5090 で測定（4K のプロンプト＋512、3 回の中央値）: 生成は全部 VRAM で 115.9 tok/s、12 / 8 GB に絞って 96.5 / 85.3。4K のプロンプト 7,380 tok/s。同じ重みでのモデルのコードの float64 の forward に対して KL 0.0007〜0.0222（英 / 露 / 日）。ツール呼び出しあり |
| ERNIE-5.5-Flash-Preview（Baidu、DSA インデクサ付き、エキスパート 512 の latent MoE、`ernie5_5`。ベータ、NVIDIA、テキストのみ。[docs/MODELS](docs/MODELS.ja.md#ernie-55-flash-previewベータ)） | Xylolabs の [IQ2_XXS](https://huggingface.co/Xylolabs/ERNIE-5.5-Flash-Preview-GGUF)（`--model ernie55`、v1.3.223） | 82.84 GB | RTX 5090 + RAM 123 GB で測定（RAM 段 36 GB、4K のプロンプト＋512、3 回の中央値）: 生成 21.7 tok/s。プロンプトは一括の経路で 4K・16K とも約 90 tok/s（v1.3.224。それまでは 1 トークンずつで約 20）。元の重みを私たちが MXFP4 + BF16 に変換したものに対して、2.3K トークンの文で KL 0.165 |
| NemoChonk-Nano-95B-A7B-Preview（Mistral 5 Nano: 3 本の残差ストリームの上の gated delta product のミキサーと DSA インデクサ付きのアテンション、エキスパート 512 の latent MoE、`nemochonk`。ベータ、NVIDIA、GPU 1 枚、画像も（v1.3.279。どのファイルも unsloth の画像エンコーダー）、コンテキスト 131,072 トークン（v1.3.282 から）。**Mistral 5 Ecosystem Open-Weight License**。[docs/MODELS](docs/MODELS.ja.md#nemochonk-nanoベータ)） | 自作の [Q6_K-MXFP4](https://huggingface.co/zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF)（`--model nemochonk-nano-q6`、v1.3.286、v1.3.287 で imatrix を使って作り直し。エキスパートは MXFP4、残りは Q6_K。推奨: コンテキスト 128K で 168〜173 tok/s、BF16 の llama.cpp との KL 0.0028）と Q4_K-MXFP4（`--model nemochonk-nano-q4`、v1.3.287。残りは Q4_K: 180〜184 tok/s、KL 0.0154）、unsloth の [UD-Q4_K_XL](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)（`--model nemochonk-nano-ud`。エキスパートは MXFP4、残りは Q8_0。測定済みで元に最も近い。KL 0.0014）。読み込めるが十分には測っていないもの: AtomicChat の [IQ2_XXS / Q4_K_M](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF)（`--model nemochonk-nano`）と [Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF)（`--model nemochonk-nano-unc`）、ggml-org の [IQ2_M / MXFP4](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF)（`--model nemochonk-nano-ggml`）、lmstudio-community の [MXFP4_MOE](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF)（`--model nemochonk-nano-lms`）。拒否を減らしたもの: Kujirachan の [CHiPS-Abliterated](https://huggingface.co/Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF)（`--model nemochonk-nano-chips`、v1.3.303。UD-Q4_K_XL のほか 26.8〜58.0 GB の 5 種類） | 54.2 GB（Q6_K-MXFP4）、53.4 GB（Q4_K-MXFP4、UD-Q4_K_XL）。28.9 / 59.1 / 37.0 / 59.9 / 55.2 GB | UD-Q4_K_XL、RTX 5090（PCIe Gen4 x4）+ RAM 121 GB、RAM 層 60 GB: デコード 156〜159 tok/s（CPU レーンあり。同じファイルの llama.cpp は 90.9、`-ncmoe 19`）。プロンプト 2K 1,292 tok/s、8K 3,187、32K 5,682、64K 5,875（llama.cpp の pp2048 は 229）。同じファイルの llama.cpp と比べて KL 0.00134、1 位のトークンの一致 98.0%（llama.cpp の perplexity 11.7226）。サーバーの準備完了まで約 65 秒。日本語、effort low / high、ツールの往復、JSON スキーマ、コンテキスト 32K で 14K / 21.8K の needle はサーバー経由で合格。MTP のドラフトはオプトインのみ（`STRATA_NC_MTP=1`。CPU レーンがオンだと遅くなるので、オフのまま） |
| NemoChonk-Flash-422B-A24B-Preview（Mistral 5 Flash: Nano と同じ層を幅 5,632、52 ブロックにしたもの。エキスパート 512 の latent MoE が 36 ブロック。ベータ、v1.3.295。NVIDIA、GPU 1 枚、画像も。**Mistral 5 Ecosystem Open-Weight License**。[docs/MODELS](docs/MODELS.ja.md#nemochonk-flashベータ)） | Xylolabs の [GSQ-RCO IQ2_XXS](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF)（`--model nemochonk-flash`。`--quant IQ2_XS` は 138 GB、未計測） | 124.7 GB | RTX 5090 + RAM 層 60 GB で計測済み: 生成 51〜56 tok/s、87K トークンのプロンプト 1,566 tok/s。考えてから答えるレビュー問題 95%（effort low）/ 96%（high）で DeepSeek V4.1 1214 と並ぶ。llama.cpp との差は llama.cpp 自身の揺れと同じ |
| Ling-3.3-flash（inclusionAI、564B、動くのは 25B。KDA + 疎なインデクサ付きの MLA、エキスパート 512、`bailingmoe3`。ベータ、v1.3.302。NVIDIA、GPU 1 枚。画像も読める。MIT。[docs/MODELS](docs/MODELS.ja.md#ling-33-flashベータ)） | Xylolabs の [IQ2_M](https://huggingface.co/Xylolabs/Ling-3.3-flash-GGUF)（`--model ling33`） | 194.4 GB | RTX 5090 + RAM 層 60 GB（エキスパートの多くは SSD）で 9〜24 tok/s、24K トークンのプロンプトは 914 tok/s。RAM 192 GB の PC 向け（まだ計測していない）。llama.cpp のロジットと、llama.cpp 自身のばらつきの範囲で一致 |
| GLM-5.4（Z.ai、754B: 78 層のうち 28 層を 2 回通す、256 エキスパート。ベータ、v1.3.296。NVIDIA、GPU 1 枚、テキスト。[docs/MODELS](docs/MODELS.ja.md#glm-54ベータ)） | AtomicChat の [GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/GLM-5.4-GSQ-RCO-GGUF)（`--model glm54`）と [Uncensored 版](https://huggingface.co/AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF)（`--model glm54-unc`） | 185 GB | 遅い: RTX 5090 + RAM 層 60 GB（エキスパートの半分は SSD）で 4〜5 tok/s。RAM 192 GB 向け（未計測）。llama.cpp との差は llama.cpp 自身の揺れと同じ |
| Gemma 4 26B-A4B（Google、スライディングウィンドウ 25 層 + 全 attention 5 層、128 エキスパートから top-8 + 密な FFN、`gemma4`。ベータ、NVIDIA、画像も。[docs/MODELS](docs/MODELS.ja.md#gemma-4-26b-a4bベータ)） | unsloth の [UD-Q4_K_XL / Q8_0](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) とリポジトリのほかの UD 量子化（`--model gemma4`、v1.3.230） | 17.0 / 26.9 GB | RTX 5090 で UD-Q4_K_XL、4K プロンプトのとき生成 202 tok/s（全部 VRAM）、16 GB に絞って 194、12 GB で 173（プロンプトは v1.3.318 から約 15,000〜17,000 tok/s）。float64 参照との KL 0.0058、top-1 一致 97.7%。ツール呼び出しあり。思考はリクエストで指定したときだけ |
| Muse-Glimmer-1.5-30B（Meta、密な 28B: スライディングウィンドウ（2,048）の層 39 + 全体 attention の層 13、`muse-glimmer`。ベータ、NVIDIA、GPU 1 枚、画像も読める。Apache-2.0。[MANUAL](docs/MANUAL.ja.md#muse-glimmer-15-30bベータ)） | unsloth の [UD-Q4_K_XL / Q8_0](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)（`--model muse-glimmer`、v1.3.276） | 15.7 / 29.6 GB | RTX 5090 で全部 VRAM: 生成 87 / 53 tok/s（llama.cpp 85 / 53）、2K プロンプト 4,427 / 4,229 tok/s（llama.cpp 4,223 / 4,104）。同じファイルの llama.cpp との KL 0.00037（UD-Q4_K_XL）。n-gram のドラフトはオン、リポジトリの DFlash-2 ドラフターは任意（`--dflash`: 114〜209 tok/s、出力は同じ）。ツール呼び出しと画像あり。会話スロットはまだ |
| | Meta 自身の [INT4-Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)（`--model muse-glimmer-meta`、v1.3.284）: 量子化を意識した学習の INT4 の重みを Q4_K として入れたもの。専用の画像エンコーダー（1.66 GB）と DFlash-2 ドラフター（1.88 GB）つき。Apache-2.0 と Meta の利用ポリシー（リポジトリの `USAGE_POLICY.md`） | 15.7 GB | 生成 87 tok/s（llama.cpp 87）、2K プロンプト 4,486 tok/s（llama.cpp 4,220）。llama.cpp との KL 0.00037。`--dflash`: 139〜200 tok/s、出力は同じ。ツール呼び出しと画像あり |
| | AtomicChat の [Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) Q4_K_M / IQ4_XS（`--model muse-glimmer-unc`、v1.3.284。作者が拒否を取り除いたもの） | 16.9 / 15.2 GB | 生成 79 / 88 tok/s（llama.cpp 82 / 91）、2K プロンプト 4,247 / 4,401 tok/s（llama.cpp 3,998 / 4,511）。llama.cpp との KL 0.0005。`--dflash`（Meta のドラフター）: Q4_K_M で 150〜153 tok/s。ツール呼び出しと画像あり |
| | Kujirachan の [CHiPS-Abliterated](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) UD-Q4_K_XL（`--model muse-glimmer-chips`、v1.3.284。作者が拒否を減らしたもの: unsloth のファイルのテンソル 13 個を書き換え） | 15.7 GB | 生成 87 tok/s（llama.cpp 87）、2K プロンプト 4,464 tok/s（llama.cpp 4,208）。llama.cpp との KL 0.00042。`--dflash`（Meta のドラフター）: 107〜173 tok/s。ツール呼び出しと画像あり |
| | orcarouter の [abliterated](https://huggingface.co/orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF) Mix-18G / Mix-12G（`--model muse-glimmer-abl`、v1.3.285。作者が拒否を取り除いたもの。ゲート付き: 先にリポジトリのページで条件に同意。imatrix つきの llama.cpp 標準の型の混在。Mix-12G は作者によると長い推論と数学がはっきり落ちる。専用の Q8_0 の画像エンコーダー。Apache-2.0 と Meta の利用ポリシー） | 18.0 / 12.0 GB | 生成 74 / 94 tok/s（llama.cpp 78 / 98）、2K プロンプト 3,913 / 4,131 tok/s（llama.cpp 3,928 / 4,004）。llama.cpp との KL 0.00049 / 0.00056。`--dflash`（Meta のドラフター）: 109〜140 / 129〜163 tok/s。ツール呼び出しと画像あり |
| | ISTA-DASLab の [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) IQ3_XXS / IQ2_XS / IQ2_S / IQ3_S（`--model muse-glimmer-gsq`、v1.3.288。Meta の重みを、行列ごとに容量の予算の中で型を選んで量子化したもの。作者の評価では IQ3_XXS でベースモデルのタスク平均の 99.7%。GPU には約 10 GB: 12〜16 GB の GPU。画像エンコーダーは unsloth のもの） | 12.6 / 11.0 / 11.8 / 13.4 GB | 生成 102 / 114 / 108 / 96 tok/s（llama.cpp 107 / 119 / 113 / 102）、2K プロンプト 3,027 / 2,868 / 3,028 / 3,131 tok/s（llama.cpp 3,707 / 3,598 / 3,560 / 3,816）。llama.cpp との KL 0.0004。`--dflash`（Meta のドラフター）: IQ3_XXS で 106〜144 tok/s。ツール呼び出しと画像あり |
| | Ora Computing の [3.1bpw / 2.5bpw](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)（`--model muse-glimmer-ora`、v1.3.290。Meta の重みを、層ごとの影響の大きさを測って llama.cpp の標準の型を割り当てたもの。作者の 8 つのベンチの平均で元のモデルの 100.1% / 98.9%。12〜16 GB の GPU。画像エンコーダーは unsloth のもの） | 10.7 / 8.9 GB | 生成 100 / 114 tok/s（llama.cpp 102 / 115）、2K プロンプト 3,748 / 4,004 tok/s（llama.cpp 3,858 / 3,893）。llama.cpp との KL 0.0005 / 0.0006。`--dflash`: 3.1bpw で 95〜158 tok/s。ツール呼び出しと画像あり |
| | huihui-ai の [abliterated](https://huggingface.co/huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF) UD-Q4_K_XL / Q8_0（`--model muse-glimmer-huihui`、v1.3.299。作者が拒否を取り除いたもの: unsloth のファイルのテンソル 104 個を書き換え） | 15.7 / 29.6 GB | 生成 87 / 53 tok/s（llama.cpp 87 / 53）、2K プロンプト 4,460 / 4,229 tok/s（llama.cpp 4,188 / 4,125）。llama.cpp との KL 0.0004 / 0.0004。`--dflash`（Meta のドラフター）: UD-Q4_K_XL で 136〜196 tok/s。有害な依頼の拒否 1.2%（unsloth のファイルは 91.4%）、MMLU 90.0%（90.2%）。ツール呼び出しと画像あり |
| | synthetic0x の [Heretic](https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF) Q4_K_M / IQ4_XS（`--model muse-glimmer-heretic`、v1.3.303。作者が拒否を取り除いたもの） | 16.9 / 15.2 GB | 生成 84 / 92 tok/s（llama.cpp 87 / 96）、2K プロンプト 5,050 / 5,280 tok/s（llama.cpp 4,810 / 5,470）。llama.cpp との KL 0.0006。`--dflash`（Meta のドラフター）: 160〜165 / 140〜179 tok/s。ツール呼び出しと画像あり |
| | mrfakename の [abliterated](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF) INT4-Q4_K / Q4_K_M（`--model muse-glimmer-lucid`、v1.3.303。作者が Lucid で拒否を取り除いたもの。INT4-Q4_K は Meta の INT4 のファイルのテンソル 104 個を書き換え。Meta の画像エンコーダー） | 15.7 / 16.9 GB | 生成 92 / 84 tok/s（llama.cpp 93 / 87）、2K プロンプト 5,280 / 5,010 tok/s（llama.cpp 4,990 / 4,760）。llama.cpp との KL 0.0005 / 0.0008。`--dflash`（Meta のドラフター）: 140〜220 / 131〜170 tok/s。ツール呼び出しと画像あり |
| llm-jp-4.2-8b-thinking（LLM-jp、日本語と英語の dense の 8B。ベータ、NVIDIA、GPU 1 枚、テキストのみ。Apache-2.0。[docs/MODELS](docs/MODELS.ja.md#llm-jp-42-8b-thinkingベータ)） | 開発元の [Q4_K_M / BF16](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF)（`--model llmjp42-8b`。既定は Q4_K_M、`--quant BF16`。v1.3.309） | 5.5 / 17.2 GB | RTX 5090 で全部 VRAM、Q4_K_M: 2K / 8K / 32K トークンのプロンプト 16,250 / 14,370 / 9,100 tok/s（llama.cpp 17,137 / 15,477 / 10,683）、生成 248 tok/s（llama.cpp 266）、ファイルを 1 か所直して書き直すとき 679。同じファイルの llama.cpp との KL 0.003〜0.004。reasoning_effort は low / medium / high、ツール呼び出しはサーバー経由で可 |
| Nemotron-Labs Cascade-3-30B-A3B（NVIDIA、エージェント的なコーディング向け: Mamba-2 の層 23 + attention の層 6 + エキスパート 128 から top-6 の MoE の層 23、`nemotron_h_moe`。ベータ、NVIDIA、GPU 1 枚、テキストのみ。**OpenMDW-1.1**。[docs/MODELS](docs/MODELS.ja.md#nemotron-labs-cascade-3-30b-a3bベータ)） | 私たちの [IQ4_NL / Q4_0 / Q5_0](https://huggingface.co/zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF)（`--model cascade3`。既定は IQ4_NL、`--quant Q4_0` / `Q5_0`。v1.3.283。エキスパートはその型で独自の imatrix つき、残りは Q8_0。ファイル全体を VRAM に置く: 24〜32 GB の GPU、Q5_0 は 32 GB） | 18.9 / 18.9 / 22.6 GB | RTX 5090 で全部 VRAM、IQ4_NL: 512 / 2,048 / 8,192 トークンのプロンプト 6,344 / 14,830 / 18,661 tok/s（llama-bench は 14,394 / 14,089 / 13,522。短いプロンプトはこちらが遅い: 約 60 ms の固定の時間）、生成 348 tok/s（llama.cpp 342）。厳密に計算した BF16 との KL はトークン / プロンプトの経路で 0.0270 / 0.0264（llama.cpp の GPU は 0.0348）、Q5_0 は 0.0159 / 0.0160（0.0259）。思考は既定でオン、ツール呼び出しはサーバー経由で可。`response_format` のスキーマはプロンプトに書かれない。会話スロットはまだ |
| Xing4.1-Flash（XingChen-AGI、Xing4.1-Preview の後継で IndexShare 付き。ベータ、NVIDIA、GPU 1 枚、テキストのみ。[MANUAL](docs/MANUAL.ja.md#xing41-flashベータ)） | 私たちの [32G96G と 32G128G](https://huggingface.co/zephel01/Xing4.1-Flash-GGUF)（`--model xing41-flash`。公式のチェックポイントから作成。エキスパートは IQ2_XS / IQ3_XXS、ほかは Q8_0） | 91.4 / 116.8 GB | RTX 5090 ＋ RAM 192 GB: 生成 34〜41 / 23〜28 tok/s、プロンプト 1,270〜1,680 tok/s。Q8_0 とのずれは 32G128G が 32G96G の約 3 分の 1（KL 0.255 / 0.695）。文脈 32K。ツール呼び出しはまだ |
| Xing4.1-Preview（XingChen-AGI、DSA インデクサ付きの MLA 45 層、256 エキスパートから top-8、`deepseek32`。ベータ、NVIDIA、GPU 1 枚、テキストのみ。[MANUAL](docs/MANUAL.ja.md#xing41-previewベータ)） | 私たちの [32G96G](https://huggingface.co/zephel01/Xing4.1-Preview-32G96G-GGUF)（`--model xing41`。公式の FP8 のチェックポイントから作成。エキスパートは日本語中心の私たちの imatrix で IQ2_XS、ほかは Q8_0） | 91.9 GB | RTX 5090 ＋ RAM 段 60 GB で計測済み: 生成 30.8 tok/s、4K のプロンプト 590 tok/s。エンジンはモデルの計算を float64 で書いた参照と一致（4 層のテストファイルで KL 0.00017）。文脈 32K。ツール呼び出しはまだ。コーディングとエージェント向け（作り手の SWE-Bench Pro V2 Hard51 で 74.5）。日本語の固有名詞に弱い（私たちの日本語の事実 12 問で 8 問。Q8_0 の元ファイルは 11 問）ので、日本語には V4.1 か Qwen3.8 を |

自作ファイルの以前の名前（ファイルの中身は同じ）: LDLQ 132G / 139G = DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G、Compact JA256 =
DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G、IQ3_XXS-B = Ornith-1.5-122B-IQ3_XXS-16G64G、IQ3_XXS-B2 = Qwen3.5-122B-A10B-IQ3_XXS-16G64G、
12G32G L448 = Qwen3.8-Flash-Next-E448-IQ2_M-12G32G、16G64G = Qwen3.8-Flash-Next-IQ3_M-16G64G。

V4.1 でどのファイルを選ぶかと、それぞれの測り方: [docs/deepseek41/README.md](docs/deepseek41/README.md#ggufs-that-load)。
測ったファイルすべての品質と速さ、GPU ごとの参考値（こちらの実測と、利用者の報告）: [docs/MODELS.ja.md](docs/MODELS.ja.md)。
自作の量子化（`zephel01/...` の行）を、こちらで測っていない GPU で動かしたら、`--bench --deep` の結果を[issue フォーム](https://github.com/zephel01/Abyss/issues/new?template=bench.md&title=Bench:+DeepSeek-V4.1+LDLQ-132G+on+YOUR_GPU)で送ってください。名前を添えてモデルカードに載せます。
自分の PC を同じ方法で測り、どこで時間がかかっているかを見るには `./abyss.sh --bench --deep` を実行してください（[docs/BENCH.ja.md](docs/BENCH.ja.md)）。
入れたモデルがこの PC で正しく動くか（落ちないか、答えが合っているか、長いプロンプト、長い会話）を確かめるには `./abyss.sh --check` を実行してください（v1.3.112、[docs/BENCH.ja.md](docs/BENCH.ja.md)）。結果は[バグ報告](https://github.com/zephel01/Abyss/issues/new?template=bug.md)に添えられます。

## 🧠 しくみ

```mermaid
flowchart LR
    T[トークン] --> A["アテンション<br/>ウィンドウ + 圧縮 KV<br/>インデクサ top-512"]
    A --> R{"ルーター<br/>sqrt(softplus)"}
    R --> V["VRAM 層<br/>よく使うエキスパート"]
    R --> P["pinned RAM 層<br/>iGPU / CPU で計算、または PCIe で転送"]
    R --> D[("NVMe SSD<br/>あまり使わないエキスパート")]
    V --> O[次の層]
    P --> O
    D --> O
```

各層のアテンションは GPU で計算し、ルーターが 256 個から 6 個のエキスパートを選ぶ。VRAM にあるものはそのまま計算する。
RAM 層のものはその場で計算する（APU の内蔵 GPU があればそれが、なければ CPU のスレッドが）か、PCIe で GPU に送る
（配分は起動時に測って決める）。残りは SSD から読み、使われるほど上の層に上がる。長い prompt はエキスパートの行列積
（MMQ）と tensor core の attention を使うまとめ処理で読む。応答が文中の並びを繰り返すときは、n-gram の候補を次の
トークンと一緒に確かめる。DeepSeek の DSpark ドラフトモデル（任意）を使うと、DeepSeek V4 の 3 層が本体の 40〜42 層の
出力を読んで次の 5 トークンを下書きし、同じように確かめる。
詳しくは [docs/deepseek4/PORT.md](docs/deepseek4/PORT.md)、計算の仕様は [docs/deepseek4/SPEC.md](docs/deepseek4/SPEC.md)。

### DeepSeek V4.1 で変わるところ

V4.1 Flash も同じ経路で動く。新しい部分と違う部分は次のとおり（[V4.1 の仕様](docs/deepseek41/SPEC.md)）:

| | V4 Flash | V4.1 Flash（1017） |
| --- | --- | --- |
| 形 | 43 層、隠れ 4096、エキスパート 256 | 40 層、隠れ 5120、エキスパート 384（6 個を選ぶ） |
| 圧縮 KV | 圧縮する層がそれぞれ自分で圧縮（比率 4 か 128） | 層 2 / 8 / 14 / 20 が 4 つの共有スロットに書き（比率 2 か 1）、ほかの層はそれを読む |
| インデクサ | 比率 4 の層すべて、64 ヘッド | 8 つのインデックス層、32 ヘッド。間の層はその top-512 を使い回す。16K 超は候補ブロックで絞る |
| hyper-connection | 同じ副層の `pre`、ゲートつきの head | 1 つ前の副層の `pre`、head のテンソルなし |
| ルーター | 層 0〜2 はトークン ID で決める | すべての層でバイアスつき top-6 |
| Engram | - | 2〜4-gram をハッシュした行（表 2 本、各約 101 GB）を層 1 と 14 の前に足す |

```mermaid
flowchart LR
    T[トークン] --> E["Engram のハッシュ<br/>1 トークン 48 行"]
    E -->|pread| G[("GGUF の表<br/>SSD 上に約 200 GB")]
    G --> L1["層 1 / 14<br/>+ ゲートつきの n-gram 行"]
    T --> L1
    L1 --> S["KV ソース層 2 / 8 / 14 / 20<br/>4 つの共有スロットに書く"]
    S --> RD["読む側の層<br/>スロットと top-512 を使い回す"]
    RD --> M{"ルーター<br/>384 個から 6 個"}
    M --> TI["VRAM / RAM / SSD の層<br/>SSD の読みは VRAM へ流し込む"]
```

## ✅ 正しさの確認

同じ GGUF で、llama.cpp の logits と比べた（`tools/dsv4_logits_dump.cpp`）:

| テスト | 結果 |
| --- | --- |
| 3,000 トークンの文書 | KL 0.009 · top-1 一致 94.5% · 次トークン的中率 60.35%（llama.cpp も 60.35%）· 位置が進んでもずれは増えない |
| まとめ処理で 2,499 トークン → 500 トークン | KL 0.006 · top-1 一致 95.2% |
| トークナイザー（`joyai-llm`） | `llama-tokenize` と同じ ID |
| DeepSeek V4.1 Flash（1017）、llama.cpp の V4.1 PR と同じ GGUF、1,023 位置 | 量子化前の 1017 に対する KL 0.639（llama.cpp: 0.636）· nll 2.653（2.661） |

速度の変更はすべて同じ方法で確かめ直している（リリースごとの KL は[更新履歴](CHANGELOG.md)）。tensor core のカーネルは
FP32 のものと 2e-6 程度で一致し、投機デコードは 1 トークンずつの処理と同じ logits を返す。

## 📚 ドキュメント

| | |
| --- | --- |
| [マニュアル](docs/MANUAL.ja.md) · [Manual](docs/MANUAL.md) | セットアップ、設定、API、複数 GPU、AMD、設定項目、トラブル対応 |
| [設定ファイル](docs/SETTINGS.ja.md) · [Config files](docs/SETTINGS.md) | 設定ファイルと起動スクリプトの場所、変えたいこと別の書き換え場所、全項目、書き換えたあとの反映 |
| [VRAM の小さいカード](docs/SMALL-VRAM.ja.md) · [Small VRAM](docs/SMALL-VRAM.md) | 8〜12 GB のカード: route より小さい置き場、prompt をまとめて読む、CPU レーンの分担、GLM-5.3-Flash の IQ4_XS dense pack（`tools/requant_dense.py`） |
| [長いコンテキスト](docs/CONTEXT.ja.md) · [Long context](docs/CONTEXT.md) | モデルごとのコンテキストの上限（256K〜1M）、64K / 128K / 256K の実測、モデルごとの KV のメモリ、カードに合わせた `--max-context` / `--kv` の値 |
| [SSD を 2 枚](docs/SSD2.ja.md) · [Two SSDs](docs/SSD2.md) | `STRATA_GLM_MIRROR`: 2 枚目の NVMe に置いたモデルの写しを 1 枚目と一緒に読む、実測、必要な容量 |
| [無検閲化](docs/UNCENSOR.ja.md) · [Uncensoring](docs/UNCENSOR.md) | `--uncensor` の有効化、自分のモデル用のファイル作り、実測、以前からある方法 |
| [AMD Radeon](docs/amd/README.ja.md) · [English](docs/amd/README.md) | AMD: ドライバ、ROCm（アーキテクチャ別のパッケージ）、単体の Radeon と APU の iGPU、トラブル対応 |
| [DGX Spark](docs/DGX-SPARK.ja.md) · [English](docs/DGX-SPARK.md) | NVIDIA DGX Spark（GB10、ARM、共有メモリ）: ビルド、測った数字、まだ試していないこと |
| [更新履歴](CHANGELOG.md) | 各リリースの内容と測定結果 |
| [移植の記録](docs/deepseek4/PORT.md) | Abyss が足したものと、その確認方法 |
| [仕様](docs/deepseek4/SPEC.md) | 実装した DeepSeek V4 の計算 |
| [DeepSeek V4.1](docs/deepseek41/README.md) | V4.1 Flash（1017）: 読める GGUF、pack、動かし方、品質と速さ、設定（英語） |
| [Qwen3.8-Flash-Next](docs/qwen38/README.ja.md) · [English](docs/qwen38/README.md) | 速い経路、動く GGUF、MTP ドラフター、どのファイルを選ぶか、計測 |
| [Ornith-1.5-122B](docs/ornith/README.md) | Ornith（Qwen3.5-MoE）: ファイル、NextN ドラフト、セットアップ、計測（英語） |
| [モデル評価](docs/MODELS.ja.md) · [Models](docs/MODELS.md) | 測ったファイルすべての品質と速さ、GPU ごとの参考値、利用者の報告 |
| [ベンチマーク](docs/BENCH.ja.md) · [Benchmark](docs/BENCH.md) | `./abyss.sh --bench` と `--check`: 何を測るか、判定、PC の速さを止めているもの、報告のしかた |
| [デコード用エキスパートヘルパー](docs/EXPERT_HELPER.md) | 2 枚目の GPU にエキスパートを置くオプション（CUDA。HIP は Radeon 2 枚での実走がまだ）（`STRATA_GLM_EXPERT_HELPER`）、CPU への戻し方、メモリ量別の比較（英語） |
| [V4.1 の仕様](docs/deepseek41/SPEC.md) | V4 の計算から V4.1 で変わる点と、Abyss での実装箇所（英語） |
| [EXL3](docs/exl3/README.md) | GLM-5.3-Flash の exllamav3 量子化: 向いている PC、選べる量子化、pack、測定結果、設定（英語） |
| [Maya のドキュメント](docs/maya/README.md) | Maya の文書をそのまま残したもの: GLM-5.3-Flash、インストーラ（`./abyss.sh`）、チューニング、AMD、複数 GPU |

## 🗺️ ロードマップ

- [x] DeepSeek V4 Flash: 1 トークンずつの処理、まとめ処理、会話の再利用
- [x] DeepSeek V4.1 Flash（1017）: 1 トークンずつの処理、まとめ処理、会話の再利用、SSD から読む Engram
- [x] DeepSeek V4.1 の 16K 超（候補ブロック、v1.3.32）、SSD の読みを VRAM へ流し込む転送（v1.3.31）
- [x] 思考レベル、DSML のツール呼び出し、OpenAI / Anthropic 互換 API
- [x] コマンド 1 つのセットアップと `Abyss-tools`
- [x] iGPU レーン（Ryzen AI Max）。生成と prompt の両方
- [x] 文章自体から候補を作る投機デコード（n-gram）。既定でオン
- [x] 長いコンテキスト: indexer と prompt の attention を tensor core で（125K まで確認）
- [x] NVIDIA の複数 GPU（層の分割。投機デコードと prestage も。RTX 5090 + RTX 3090 で測定）
- [x] AMD（HIP、試験的）: Radeon 8060S で WMMA カーネルを使って動作
- [x] V100（sm_70）を CUDA 12 でビルド
- [x] GLM-5.3-Flash の EXL3 量子化（exllamav3）: GPU、iGPU lane、CPU lane で計算。インストーラが PC ごとにおすすめを表示
- [ ] DeepSeek V4 / V4.1 の EXL3 量子化、RDNA 向けに調整した iGPU のトレリス計算
- [x] DeepSeek V4 Flash 0731 用の DSpark ドラフトモデル（v1.3.43、任意。AI PRO R9700 と DGX Spark で計測）
- [ ] 会話のディスク保存
- [x] Windows 11（`setup-deepseek.bat`）: 利用者が RTX 4090 と RX 7900 XT で動作を確認（[#31](https://github.com/zephel01/Abyss/issues/31)、[#5](https://github.com/zephel01/Abyss/issues/5)、[AMD HIP](docs/maya/AMD_HIP.md)）。こちらの確認は Linux
- [x] DeepSeek V4.1: 投機デコード（DSpark のドラフト、v1.3.53、任意）と prompt の attention のまとめ処理（v1.3.60）
- [x] DeepSeek V4.1 を自作の GGUF でコマンド 1 つのセットアップ（`./setup-deepseek.sh --model v41`、v1.3.100）
- [x] Qwen3.8-Flash-Next を GPU 2 枚で（層の分割、MTP ドラフターも。v1.3.109〜v1.3.110）
- [x] NVIDIA DGX Spark（GB10、ARM、共有メモリ。v1.3.113）
- [ ] DeepSeek V4.1: モデル自身の MTP 層でのドラフト（GGUF に入っていない）、層の分割、SSD の読みを減らす（追い出し方の見直し、SSD から届いたエキスパートを lane で計算）
- [ ] 複数カードでの速度: 分割時の prompt（ここでは RTX 5090 1 枚より 30% 遅い）、V100 の実機、単体の Radeon
- [ ] 短い prompt のまとめ処理の調整（8K では RAM 層のエキスパートを GPU に送る時間が大半）

## 📰 お知らせ

- **2026-11-09: [Ornith-1.5-397B-IQ2_XXS-32G128G](https://huggingface.co/zephel01/Ornith-1.5-397B-IQ2_XXS-32G128G-GGUF)**（114 GB、BETA）を GPU 32 GB + RAM 128 GB 向けに公開しました。エキスパート 512 個をすべて残し、RTX 5090 で 42.0 tok/s です。あわせて、架空の口座で日本の金融の規則どおりに答えるかを見る `./abyss.sh --check --finance` を足しました。
- **2026-11-08: 自作の DeepSeek V4 Flash 0731 GGUF** — GPU 16 GB + RAM 64 GB、32 GB + 64 GB、32 GB + 96 GB 向け（IQ1_S /
  IQ2_XXS / IQ2_M、LDLQ、BETA）。Ornith-1.5-122B の IQ4_XS（24 GB + 64 GB 向け）も。32G96G は unsloth の UD-Q2_K_XL と同じ大きさで、
  元のモデルに近く（KL 0.150 / 0.186）、少し速い。GPU 32 GB では DSpark ドラフトモデルなしで使う。
  `./setup-deepseek.sh --quant 32G96G`（または 16G64G / 32G64G）。
- **2026-11-05〜11-07: GLM-5.3-Flash の GGUF**（32 GB + 96 GB、32 GB + 128 GB 向け）と、DGX Spark 対応。Spark 向けの
  Qwen3.8、GLM-5.3-Flash、V4 0731 の GGUF もある（[DGX Spark](docs/DGX-SPARK.ja.md)）。
- **2026-11-04: Qwen3.8-Flash-Next の GGUF** — 12 GB + 32 GB（E448: 512 個中 448 個のエキスパート）、16 GB + 64 GB、24 GB + 64 GB 向け。
- **2026-11-03: [DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF)**
  （207 GB、BETA）— 各層 384 個中 256 個のエキスパートを、会話・数学・ツール・コード・多言語の文章で実際に選ばれる回数から
  選んだ版。コード専用ではない（コードだけで選ぶと、日本語の質問に中国語で答えた）。RTX 5090 + RAM 96 GB でコーディング課題
  87 tok/s、KL 0.383、難しめ 10 問 8/10。llama.cpp でも動く。本格的なコーディングには削っていない下の版がおすすめ。
- **2026-11-02: [DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF)**
  （BETA）— エキスパートをすべて元の FP4 から LDLQ で作り直した（[trench-gguf](https://github.com/zephel01/trench-gguf)）。
  1 つも削っていない。`132G`（速さ重視）KL 0.194、コーディング課題 67.5 tok/s。`139G`（品質重視）KL 0.182。
  `./setup-deepseek.sh --model v41` でセットアップできる（v1.3.100）。V4.1 は v1.3.29 から動く:
  [docs/deepseek41](docs/deepseek41/README.md)、[V4.1 の仕様](docs/deepseek41/SPEC.md)。
- **v1.3.43: [DeepSeek の DSpark ドラフトモデル](docs/MANUAL.ja.md#dspark-のドラフトモデルdeepseek-v4-flash)**（V4 Flash 0731 用、
  任意: `./setup-deepseek.sh --dspark`）— 6.9 GB。1 回に最大 5 トークンを提案し、本体がまとめて確かめる。AI PRO R9700 で
  swe-bench 48.4 → 61.9 tok/s。

すべての版の変更は [CHANGELOG.md](CHANGELOG.md)。**自作の GGUF がお使いの PC でどう動いたか、教えてください。**
`./abyss.sh --bench --deep` の結果を[issue フォーム](https://github.com/zephel01/Abyss/issues/new?template=bench.md)へ
（R9700、V100、24 GB のカード、RAM 64 / 128 GB など）。名前を添えてモデルカードの GPU の表に載せます。

## 🙏 クレジット

Abyss は **[Project Maya](https://github.com/mw00/project-maya)**（MIT、mw00 とコントリビューター）をコピーして作った
フォークで、Maya は **[Strata](https://github.com/Niko1221/Strata)**（MIT、Niko1221 と Strata のコントリビューター）から
生まれた。Maya の GLM-5.3-Flash の実行部、エキスパートの配置、まとめ処理、サーバー、ダッシュボードはそのまま使い、そこに
DeepSeek V4（llama.cpp の `deepseek4` アーキテクチャ）と V4.1（`deepseek41`）を GLM-5.3-Flash と並べて足した。Maya の README と文書は
[docs/maya/](docs/maya/README.md) に残している。DeepSeek V4 の計算は [llama.cpp](https://github.com/ggml-org/llama.cpp) の
実装に、量子化モデルは [unsloth](https://huggingface.co/unsloth) のものに拠っている。V4.1 の移植は antirez の DwarfStar（ds4。MIT、[third_party/ds4](third_party/ds4/README.md)）と
llama.cpp の V4.1 プルリクエストに拠り、GGUF は nazeshinjite と mrfakename のもの、品質の基準は Lucebox の held-out セット。
DSpark のドラフトモデルは DeepSeek のもの（V4 Flash の公式ドラフトモデル）で、[Entrpi/ds4](https://github.com/Entrpi/ds4) の
`gguf-tools` で取り出したものを bleysg が GGUF で公開している（MIT）。計算は antirez の ds4 と llama.cpp の dflash に拠る。
EXL3 対応は Maya（@needmorevram）のもので、[exllamav3](https://github.com/turboderp-org/exllamav3) の形式・コードブック・
カーネルに拠る（MIT、Copyright (c) 2025 Turboderp。[third_party/exllamav3/LICENSE](third_party/exllamav3/LICENSE)）。EXL3 の
量子化モデルは turboderp のもの。Qwen3.8-Flash-Next と Qwen4 のプロンプト用カーネルのうち 3 つは、Basalt（MIT、Copyright (c) 2026
Jesús Gulfo。[third_party/basalt](third_party/basalt/README.md)）、[ninfer](https://github.com/Neroued/ninfer)（Apache-2.0、
Neroued と ninfer のコントリビューター。[third_party/ninfer](third_party/ninfer/README.md)）、[Infernix](https://github.com/Wallawalla47/Infernix)（Apache-2.0、
Ian Ranson と Infernix のコントリビューター。[third_party/infernix](third_party/infernix/README.md)）を元にしている。すべてに感謝する。

## 📄 ライセンス

Maya・Strata と同じく MIT — [LICENSE](LICENSE)。モデルの重みはそれぞれのライセンスに従う（DeepSeek V4: MIT。ほかは各モデルカードを確認）。
