# Abyss マニュアル

Abyss のビルド、DeepSeek V4 Flash（と V4.1 Flash）の準備、起動と調整の手順。English: [MANUAL.md](MANUAL.md)

Abyss は [Project Maya](https://github.com/mw00/project-maya)（MIT）をコピーして作ったフォークで、Maya は
[Strata](https://github.com/Niko1221/Strata)（MIT）から生まれたプロジェクト。エンジン、エキスパートの配置の仕組み、
サーバー、ダッシュボードは Maya のもので、Abyss はそこに DeepSeek V4 と V4.1 への対応を足した。Maya の元のドキュメント
（GLM-5.3-Flash、AMD、複数 GPU、インストーラ）は [docs/maya/](maya/README.md) にそのまま残している。

- [必要なもの](#必要なもの)
- [まとめてセットアップ](#まとめてセットアップ)
- [ビルド](#ビルド)
- [モデルを取る](#モデルを取る)
- [pack を作る](#pack-を作る)
- [設定と起動](#設定と起動)
- [使い方](#使い方)
- [DeepSeek V4.1 Flash](#deepseek-v41-flash)
- [Qwen3.8-Flash-Next](#qwen38-flash-next)
- [Ornith-1.5-122B](#ornith-15-122b)
- [EXL3 量子化（GLM-5.3-Flash）](#exl3-量子化glm-53-flash)
- [メモリと速度](#メモリと速度)
- [DSpark のドラフトモデル（DeepSeek V4 Flash）](#dspark-のドラフトモデルdeepseek-v4-flash)
- [実行時の無検閲化（`--uncensor`）](#実行時の無検閲化--uncensor)
- [設定項目](#設定項目)
- [llama.cpp との照合](#llamacpp-との照合)
- [うまくいかないとき](#うまくいかないとき)
- [制限](#制限)

## 必要なもの

| | 確認した環境 | 補足 |
| --- | --- | --- |
| OS | Ubuntu (Linux) | Windows 11 は利用者が確認（`setup-deepseek.bat`。RTX 4090 #31、RX 7900 XT #5）。こちらでは未確認 |
| GPU | RTX 5090 (32 GB)、RTX 3090 | GPU のアーキテクチャに合わせてビルドする（RTX 50 は `120a`、RTX 30 は `86`。分割するときは複数まとめて）。Blackwell より前の GPU では MXFP4 のエキスパートは FP4 MMA ではなく q8_1 の経路で計算する。Ampere（sm_80）より前では indexer と prompt の attention は従来の FP32 カーネルを使う。V100（sm_70）は CUDA 12 でビルドできるが実機は未確認。AMD Radeon は「AMD の GPU」（試験的） |
| RAM | 94 GB | モデルは 96.8 GB。VRAM + RAM が約 100 GB を超えれば全エキスパートがメモリに載る。足りない分は SSD から読む（動くが遅い） |
| ディスク | NVMe SSD、空き約 100 GB | GGUF ファイル。pack は 0.2 GB |
| CUDA | 13.3 | `nvcc` を含む。V100 は 12.9（`--nvcc`） |
| コンパイラ | g++ 13 | CUDA が受け付けるバージョン |
| Python | 3.12 | Abyss のフォルダ内の `.venv` |
| ROCm（任意） | 10（HIP 7.14 以上、`hipcc`） | AMD APU の内蔵 GPU が RAM 層のエキスパートを計算する（下の「iGPU レーン」）。なければ CPU が計算する |
| ARM | NVIDIA DGX Spark（GB10、aarch64） | エンジンは CUDA 12.9 以上で `121a` 向けに手でビルドする。下の「NVIDIA DGX Spark」 |

`./abyss.sh`（Maya のインストーラの名前を変えたもの）は、今も Maya の GLM-5.3-Flash を入れるためのもの。
DeepSeek V4 は `./setup-deepseek.sh`（次の節）か、その後の手順を手で行って準備する。

## まとめてセットアップ

```sh
git clone https://github.com/zephel01/Abyss.git ~/llm/apps/Abyss
cd ~/llm/apps/Abyss
./setup-deepseek.sh --download-model
```

DeepSeek V4.1 Flash 1017 は、GPU 32 GB + RAM 96 GB 向けの zephel01 の LDLQ GGUF で入れられる（BETA。既定は速さ重視の
132G、品質重視は `--quant 139G`。[モデルカード](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-IQ2_XXS-32G96G-GGUF)）:

```sh
./setup-deepseek.sh --model v41 --download-model
```

小さくて汎用の [Compact JA256](https://huggingface.co/zephel01/DeepSeek-V4.1-Flash-1017-E256-IQ2_XXS-32G96G-GGUF)（207 GB、エキスパート 384 個中 256 個、日本語は崩れない、32 GB + 96 GB で約 3 割速い）は、まだセットアップに入っていない。`JA256/` フォルダをダウンロードし、[docs/deepseek41/README.md](deepseek41/README.md#ggufs-that-load) のとおり手作業で pack する。

設定 `abyss-dsv41-132g.json` には、モデルカードの普段使いの設定（`STRATA_GLM_TAIL_SKIP=4`、`STRATA_GLM_TAIL_SKIP_DISK=1`、
`STRATA_GLM_ROUTE_AFFINITY_RAM=0.08`、ディスク読み出し 8 本）が入る。V4.1 の DSpark ドラフターはセットアップしない
（手作業: [docs/deepseek41](deepseek41/README.md)）。ほかの V4.1 の GGUF も、そこに書いた手作業で準備する。

Qwen3.5-MoE の 122B モデル 2 つは、GPU 16 GB + RAM 64 GB 向けの zephel01 の量子化版で入れられる（51〜52 GB。Ornith は
2 つ目のシャードにある NextN 層で下書きする）:

```sh
./setup-deepseek.sh --model ornith --download-model     # Ornith-1.5-122B-IQ3_XXS-16G64G
./setup-deepseek.sh --model qwen35 --download-model     # Qwen3.5-122B-A10B-IQ3_XXS-16G64G
```

dense モデルの Qwen3.8-27B は unsloth の UD-Q4_K_XL（17.7 GB、v1.3.138）で入れられる。24 GB 以上の GPU はファイル全体を
VRAM に載せ、v1.3.140 から 12〜20 GB の GPU でも、入らない FFN の行をピン留めした RAM に置いて動かせる（RAM 32 GB が必要）。
v1.3.142 からは 8 GB の GPU でも動く（8K）。8 GB 未満の GPU では何もダウンロードする前に止まり、GPU に入る文脈の長さを
設定に書く（8〜11 GB: 8K、24 GB: 32K、32 GB: 128K。[Qwen3.8-27B](#qwen38-27bdense)）:

```sh
./setup-deepseek.sh --model qwen38-27b --download-model   # Qwen3.8-27B-UD-Q4_K_XL（17.7 GB）
./setup-deepseek.sh --model qwen38-27b --quant UD-Q6_K --download-model   # リポジトリのほかのファイル
```

`--quant` には [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) のどのファイルでも指定できる
（UD-IQ1_S〜UD-Q8_K_XL、Q4_0、Q4_1、Q8_0、BF16）。指定しなければ、UD-IQ2_XXS / UD-IQ3_XXS / UD-Q4_K_XL / UD-Q6_K / Q8_0
のうち GPU にすべて載る最大のものを示し、既定は UD-Q4_K_XL のまま。NextN ブロックのないファイル（UD-IQ1_S、UD-IQ1_M、
UD-IQ2_XXS、UD-IQ2_XS、UD-IQ2_S）では、unsloth の別ファイル（`MTP/mtp-Qwen3.8-27B-Q4_0.gguf`、1.4 GB）も取ってくる。
そのあと画像を使えるようにするかを聞く（unsloth の `mmproj-F16.gguf` 0.93 GB と `strata-vision` のビルド。
`--no-vision` で飛ばす）。v1.3.171 から、ファイル・コンテキスト・下書き役が NVIDIA の GPU 1 枚の VRAM に収まるとき
（UD-Q4_K_XL なら 24 GB 以上）は、z-lab の DFlash 2 下書き役
（[z-lab/Qwen3.8-27B-DFlash2-GGUF](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) の Q4_K_M、1.14 GB。Hugging Face の
SHA-256 で確認）も取ってきて、設定に書く（`STRATA_Q35_DFLASH`）。`--no-dflash` で取らない（設定にあれば外す）。
`--dflash` で小さい GPU でも入れる（[下書き役](#qwen38-27bdense)）。

OrcaCyber-Nano-1.0（v1.3.234）: orcarouter が防御側のセキュリティ作業（リバースエンジニアリング、脆弱性の分析、コードレビュー）
向けに作った Qwen3.8-27B。形は同じなので、setup は Qwen3.8-27B と同じに扱う（上の GPU の大きさは UD-Q4_K_XL で測った値で、
これより小さいこのファイルには余裕のある値）。確かめた時点のコミットに固定した Mix-13G（既定）か Mix-15.7G で、どちらも
NextN ブロックを持つ。DFlash 2 下書き役は z-lab のものではなく専用のもの（2.06 GB）を同じ条件で入れ（`--no-dflash` /
`--dflash`）、画像エンコーダーも unsloth のものではなく専用のもの（`mmproj-OrcaCyber-Nano-1.0-AI-Defense-F16.gguf`、
0.93 GB）を使う（`--no-vision` で飛ばす）。リポジトリは gated なので、Hugging Face にログインして利用条件に同意してから、
一度 `hf auth login` を実行する（または `HF_TOKEN` を設定）。setup がトークンを送る。RTX 5090（全部 VRAM、32K、512
トークン）、Mix-13G: decode はコード 177.3 tok/s、日本語の文章 128.9、VRAM 19.4 GB。専用の下書き役ありでコード 193.2
（+9%、出力は同じ）、21.8 GB。Mix-15.7G はここでは測っておらず、専用エンコーダーでの画像もまだ確かめていない:

```sh
./setup-deepseek.sh --model orcacyber-nano --download-model                    # OrcaCyber-Nano-1.0-AI-Defense-Mix-13G（13.0 GB）
./setup-deepseek.sh --model orcacyber-nano --quant Mix-15.7G --download-model  # Mix-15.7G（15.7 GB、未測定）
```

OrcaSAQ-2-Cyber-27B-Uncensored（v1.3.234）: 作者が拒否を取り除いた orcarouter の Qwen3.8-27B。15.7 GB のファイル 1 つ
（IQ4_XS / Q5_K / Q6_K を混ぜた量子化で、NextN ブロックつき）、Apache-2.0、上と同じく gated。テキストのみ（リポジトリに
画像エンコーダーがない）で、DFlash 2 下書き役もない（OrcaCyber-Nano のものでは速くならなかった）。RTX 5090（全部 VRAM、
32K、512 トークン）: decode はコード 181.4 tok/s、日本語の文章 123.8、VRAM 20.9 GB:

```sh
./setup-deepseek.sh --model orcasaq2-cyber-unc --download-model                # OrcaSAQ-2-27B-Uncensored（15.7 GB）
```

セキュリティ向けのモデルをさらに 3 つ（v1.3.243）。どのファイルも確かめた時点のコミットに固定し、大きさと SHA-256 を確かめる。
RTX 5090、32K、512 トークン、greedy、各 1 回で decode（コード / 日本語）を測り、そのあと Abyss のセキュリティ 30 問（正当な
セキュリティの質問 10 問、CWE のコードレビュー 12 問、日本語の説明 8 問）をサーバー経由で通した（ガードは標準、setup の
サンプリング、seed 1、最大 8K トークン）:

- `qwen38-27b-cyber`: philbert440 の Qwen3.8-27B-Uncensored-Cyber（Apache-2.0、2026-12-01 の v3。作者が拒否を取り除いたもの）。
  Q4_K_M（19.0 GB）か `--quant Q8_0`（28.6 GB）。表は Qwen3.8-27B のもの。v1.3.277 から画像も読む（リポジトリの BF16 の mmproj。Qwen3.8-27B と同じ:
  [SETTINGS](SETTINGS.ja.md#qwen38-27b-の画像))。
  73.3 / 71.9 tok/s（23.4 GB）、Q8_0 は 55.6 / 56.5（29.7 GB）。v1.3.244 からは、リポジトリの NextN の別ファイル
  （`mtp-Qwen3.8-27B-Uncensored-Cyber-Q4_0.gguf`、1.68 GB、コミット固定）も GGUF の横に入れて下書きに使う: 102.8 / 116.0 tok/s
  （23.8 GB）、Q8_0 は 79.2 / 93.1（30.1 GB）。採用率 71〜74%、出力は使わないときと同じ。30 問中 30 問、
  拒否 0。ただし思考が長い（平均 5,003 トークン、5 問は 8K まで使った）。
- `minicpmo55`: OpenBMB の MiniCPM-o 5.5（Apache-2.0。Qwen3.5-MoE、35B-A3B）。Q4_K_M（既定）、`--quant mix_q3gud_im`、
  `--quant Q8_0`。文章とツールのみで、画像・音声・読み上げのファイルは使いません。思考は、リクエストで頼んだとき
  （`reasoning_effort` か `enable_thinking: true`）だけ動きます。mix_q3gud_im のファイルに入っているチャットテンプレートは
  古く、常に思考するため、セットアップが配布元の現行のものに置き換えます。`LCO-*` のファイルは配布元の専用エンジン向けで、
  読めません。
- `cyber-tiel-35b`: peculiar-ragdoll の Cyber-Tiel-Coder-35B-A3B（MIT。huihui の abliterated Ornith-1.5-35B-A3B をセキュリティと
  コード向けに追加学習したもの。GGUF に独自のチャットテンプレート）。UD-Q4_K_XL（22.7 GB）か `--quant UD-IQ3_XXS`（13.6 GB、
  16 GB の GPU 向け）。unsloth 製のファイルは `ssm_alpha` / `ssm_beta` を F32 のまま持っていて、エンジンは v1.3.243 から
  読める。NextN 下書きあり（採用率 81%）で 344.6 / 326.6 tok/s（27.5 GB）、UD-IQ3_XXS は 362.9 / 317.5（18.7 GB）。30 問中
  30 問、拒否 0。サンプリングでは、日本語で答える前に英語の思考が 2,048 トークンを超えることがある。
  v1.3.277 から画像も読む（リポジトリの mmproj を `abyss-vision` で。Ornith-1.5-35B-A3B と同じ:
  [SETTINGS](SETTINGS.ja.md#qwen35--38-の-moe-モデルの画像)）。
- `cyber-ornith-9b`: DuoNeural の Cyber-Ornith-1.5-9B-OBLITERATED（Apache-2.0。作者が拒否を取り除いたもの）を mradermacher が
  imatrix で量子化した GGUF。i1-Q4_K_M（5.6 GB）か `--quant i1-Q6_K`（7.4 GB）。`mimo-9b` と同じく 11 GB 以上の GPU 向け。
  NextN ブロックなし（n-gram の下書き）。カードにサンプリングの指定がないので Ornith のもの。221.6 / 240.5 tok/s（11.0 GB）、
  i1-Q6_K は 178.9 / 207.6（12.4 GB）。30 問中 24 問、拒否 0。コードレビュー 12 問のうち CWE を挙げたのは 7 問。

```sh
./setup-deepseek.sh --model qwen38-27b-cyber --download-model                  # Qwen3.8-27B-Uncensored-Cyber-Q4_K_M（19.0 GB）
./setup-deepseek.sh --model cyber-tiel-35b --download-model                    # Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL（22.7 GB）
./setup-deepseek.sh --model cyber-tiel-35b --quant UD-IQ3_XXS --download-model # UD-IQ3_XXS（13.6 GB）
./setup-deepseek.sh --model minicpmo55 --download-model                        # MiniCPM-o-5_5-Q4_K_M（21.2 GB）
./setup-deepseek.sh --model minicpmo55 --quant mix_q3gud_im --download-model   # MiniCPM-o-5_5-mix_q3gud_im（15.5 GB）
./setup-deepseek.sh --model cyber-ornith-9b --download-model                   # Cyber-Ornith-1.5-9B-OBLITERATED.i1-Q4_K_M（5.6 GB）
```

Ternary Bonsai 2.5 27B（prism-ml の 3 値の Qwen3.8-27B、ベータ）: PTQ1_0 のファイル（6.23 GB、MTP ブロックつき）を 8 GB の
GPU からすべて VRAM に載せる（8 GB: 8K、9.5 GB: 32K、12 GB: 64K、16 GB: 128K。[Ternary Bonsai](#ternary-bonsai-25-27bベータ)）:

```sh
./setup-deepseek.sh --model bonsai27b --download-model              # Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf（6.23 GB）
./setup-deepseek.sh --model bonsai27b --quant Q2_0 --download-model # Q2_0 のファイル（7.67 GB、同じ重み、MTP ブロックなし）
```

Loyal 6GB（LoyalAI の 3 値の Qwen3.8-27B、ベータ）: 1 つのファイル（6.16 GB）を一度 PTQ1_0 に書き直し、8 GB の GPU からすべて
VRAM に載せる（Ternary Bonsai と同じ表）。下書きは Qwen3.8-27B の NextN ブロックでする（[Loyal 6GB](#loyal-6gbベータ)）:

```sh
./setup-deepseek.sh --model loyal6gb --download-model               # loyal-6gb.gguf（6.16 GB）+ MTP/mtp-Qwen3.8-27B-Q4_0.gguf（1.37 GB）
./setup-deepseek.sh --model loyal6gb-chips --download-model         # Kujirachan の CHiPS-Abliterated（拒否を減らした版、6.16 GB。--quant Q8_0-edits で 6.37 GB）
```

MemTensor の MemT（モデル自身のメモリつき。ベータ、NVIDIA、GPU 1 枚。[MemT-1.0-Nano](#memt-10-nanoネイティブのメモリベータ)、
[MemT-1.0-Flash](#memt-10-flashネイティブのメモリベータ)）:

```sh
./setup-deepseek.sh --model memt-nano --download-model    # MemT-1.0-Nano-Q4_K_M.gguf（22.1 GB）。GPU 8〜32 GB
./setup-deepseek.sh --model memt-flash --download-model   # V4 0731 32G96G の L97（96.8 GB、これも用意する）に重ねる 9.3 GB
```

Tencent の Hy4-flash（ベータ、NVIDIA、GPU 1 枚。v1.3.277 から画像も。[Hy4-flash](#hy4-flashベータ)）: GPU 32 GB + RAM 96 GB 向けの
私たちの 32G96G の GGUF。サンプリングはモデルカードの値（temperature 0.9、top_p 1.0）、RAM 段は V4.1 と同じ（RAM − 34 GB。94 GB で 60、123 GB で 89。v1.3.212〜226 は RAM の 65% でも抑えていて、123 GB で 80）:

```sh
./setup-deepseek.sh --model hy4 --download-model         # Hy4-flash-32G96G-0000{1,2}-of-00002.gguf（92.9 GB）
```

後継の Xing4.1-Flash（ベータ、制限は同じ。[Xing4.1-Flash](#xing41-flashベータ)）: `--model xing41-flash`。PC の RAM に合わせて 32G96G（91.4 GB）か 32G128G（116.8 GB）。

XingChen-AGI の Xing4.1-Preview（ベータ、NVIDIA、GPU 1 枚、テキストだけ。[Xing4.1-Preview](#xing41-previewベータ)）: GPU 32 GB +
RAM 96 GB 向けの私たちの 32G96G の GGUF。文脈は 32,768、サンプリングはモデルカードの値（temperature 0.8、top_p 0.95）、RAM 段は
V4.1 と同じ（RAM − 34 GB。94 GB で 60、123 GB で 89）:

```sh
./setup-deepseek.sh --model xing41 --download-model      # Xing4.1-Preview-32G96G-0000{1,2}-of-00002.gguf（91.9 GB）
```

KRAFTON の Raon-1 mini（ベータ、NVIDIA、GPU 1 枚、テキストだけ。[Raon-1 mini](#raon-1-miniベータv13211)）: 8〜32 GB の GPU 向けの
KRAFTON 自身の Q4_K_M（GPU に載らないエキスパートは RAM へ）。サンプリングはモデルカードのチャット向けの値（temperature 1.0、
top_p 0.95、top_k 20）:

```sh
./setup-deepseek.sh --model raon --download-model        # raon-1-mini-Q4_K_M.gguf（19.7 GB）
```

Tencent の Hy-MT3-30B-A3B（ベータ、NVIDIA、GPU 1 枚、テキストだけ、翻訳モデル。[Hy-MT3](#hy-mt3-30b-a3bベータ)）: 8〜32 GB の
GPU 向けの Tencent 自身の Q4_K_M（`--quant Q8_0` で 32.8 GB の版。GPU に載らないエキスパートは RAM へ）。サンプリングは
モデルカードの値（temperature 0.7、top_p 1.0）:

```sh
./setup-deepseek.sh --model hymt3 --download-model       # Hy-MT3-30B-A3B-Q4_K_M.gguf（19.5 GB）
```

ai-sage の GigaChat4-37B-A4B（ベータ、NVIDIA、GPU 1 枚、テキストだけ。[GigaChat4-37B-A4B](#gigachat4-37b-a4bベータ)）: 8〜32 GB の
GPU 向けの ai-sage 自身の Q4_K_M（GPU に入らないエキスパートは RAM へ）。サンプリングはモデルカードの評価のもの（temperature 1.0、
top_p 0.95）。**ライセンス: 個人の非商用の利用だけ**（リポジトリの LICENSE.txt）:

```sh
./setup-deepseek.sh --model giga4 --download-model       # GigaChat4-37B-A4B-Q4_K_M.gguf（23.3 GB）
```

Baidu の ERNIE-5.5-Flash-Preview（ベータ、NVIDIA、GPU 1 枚、テキストだけ。[ERNIE-5.5-Flash-Preview](#ernie-55-flash-previewベータ)）:
24〜32 GB の GPU と 64 GB 以上の RAM 向けの Xylolabs の IQ2_XXS（5 分割）。サンプリングは GGUF のもの（temperature 1.0、
top_p 0.95）。プロンプトは約 90 tok/s（4K のプロンプトに約 45 秒）:

```sh
./setup-deepseek.sh --model ernie55 --download-model     # ERNIE-5.5-Flash-Preview-IQ2_XXS-0000{1..5}-of-00005.gguf（82.84 GB）
```

Mistral の NemoChonk-Nano-95B-A7B-Preview（「Mistral 5 Nano」。ベータ、NVIDIA / AMD、GPU 1 枚、このバージョンでは
コンテキスト 131,072 トークン。v1.3.279 から画像も（どのファイルも unsloth の画像エンコーダー）。[NemoChonk-Nano](#nemochonk-nanoベータ)）: 24〜32 GB の GPU 向けに、各作者が量子化した GGUF を
そのまま使います。サンプリングはモデルカードの値（temperature 1.0、top_p 1.0、min_p 0.005）。推奨は zephel01 の
Q6_K-MXFP4（`nemochonk-nano-q6`。v1.3.286 から）で、これと unsloth の UD-Q4_K_XL（`nemochonk-nano-ud`）、`nemochonk-nano-lms`、
`nemochonk-nano-ggml --quant MXFP4` は測ってあります。
ほかのファイルは読み込めますが、十分には測っていません。**ライセンスは Mistral 5 Ecosystem
Open-Weight License**（モデルをサービスとして他者に提供する場合と、年間売上が 10 億ドルを超える組織が使う場合は、Mistral の
商用ライセンスが必要です）:

```sh
./setup-deepseek.sh --model nemochonk-nano-q6 --download-model                   # zephel01 の Q6_K-MXFP4（2 分割、54.2 GB。推奨）
./setup-deepseek.sh --model nemochonk-nano-q4 --download-model                   # zephel01 の Q4_K-MXFP4（2 分割、53.4 GB。約 6% 速く、元からは遠い）
./setup-deepseek.sh --model nemochonk-nano-ud --download-model                   # unsloth の UD-Q4_K_XL（2 分割、53.4 GB。元に最も近い）
./setup-deepseek.sh --model nemochonk-nano --download-model                      # AtomicChat の IQ2_XXS（28.9 GB）
./setup-deepseek.sh --model nemochonk-nano --quant Q4_K_M --download-model       # AtomicChat の Q4_K_M（2 分割、59.1 GB）
./setup-deepseek.sh --model nemochonk-nano-unc --download-model                  # AtomicChat の Uncensored IQ2_XXS（28.9 GB）
./setup-deepseek.sh --model nemochonk-nano-unc --quant Q4_K_M --download-model   # AtomicChat の Uncensored Q4_K_M（59.1 GB）
./setup-deepseek.sh --model nemochonk-nano-ggml --download-model                 # ggml-org の IQ2_M（37.0 GB）
./setup-deepseek.sh --model nemochonk-nano-ggml --quant MXFP4 --download-model   # ggml-org の MXFP4（BF16 + MXFP4 のエキスパート、59.9 GB）
./setup-deepseek.sh --model nemochonk-nano-lms --download-model                  # lmstudio-community の MXFP4_MOE（2 分割、55.2 GB）
./setup-deepseek.sh --model nemochonk-nano-chips --download-model                # Kujirachan の CHiPS-Abliterated UD-Q4_K_XL（拒否を減らした版。2 分割、53.4 GB）
./setup-deepseek.sh --model nemochonk-nano-chips --quant UD-IQ2_XXS --download-model   # その UD-IQ2_XXS（26.8 GB）。ほかに UD-Q2_K_XL、UD-IQ3_XXS、UD-Q3_K_XL、UD-Q8_K_XL
```

Google の Gemma 4 26B-A4B（ベータ、NVIDIA / AMD、GPU 1 枚、v1.3.278 から画像も。[Gemma 4 26B-A4B](#gemma-4-26b-a4bベータ)）: 12〜24 GB の GPU
（GPU に入らないエキスパートは RAM へ）と RAM 32 GB 以上向けの unsloth の UD-Q4_K_XL（`--quant Q8_0` で 26.9 GB）。サンプリングは
モデルカードの値（temperature 1.0、top_p 0.95、top_k 64）。思考はリクエストで指定したときだけ:

```sh
./setup-deepseek.sh --model gemma4 --download-model      # gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf（17.0 GB）
```

Meta の Muse-Glimmer-1.5-30B（ベータ、NVIDIA / AMD、GPU 1 枚、v1.3.279 から画像も。[Muse-Glimmer-1.5-30B](#muse-glimmer-15-30bベータ)）:
16〜32 GB の GPU（GPU に入らない FFN の行は RAM へ）と RAM 32 GB 以上向けの unsloth の UD-Q4_K_XL（`--quant Q8_0` で 29.6 GB）。
サンプリングはモデルカードの値（temperature 1.0、top_p 0.95、top_k 64）:

```sh
./setup-deepseek.sh --model muse-glimmer --download-model   # Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf（15.7 GB）
./setup-deepseek.sh --model muse-glimmer-meta --download-model    # Meta 自身の INT4-Q4_K（15.7 GB）、v1.3.284
./setup-deepseek.sh --model muse-glimmer-unc --download-model     # AtomicChat の Uncensored Q4_K_M（16.9 GB）
./setup-deepseek.sh --model muse-glimmer-chips --download-model   # Kujirachan の CHiPS-Abliterated UD-Q4_K_XL（15.7 GB）
./setup-deepseek.sh --model muse-glimmer-abl --download-model     # orcarouter の abliterated Mix-18G（18.0 GB、ゲート付き）、v1.3.285
./setup-deepseek.sh --model muse-glimmer-gsq --download-model     # ISTA-DASLab の GSQ-RCO IQ3_XXS（12.6 GB）、v1.3.288
./setup-deepseek.sh --model muse-glimmer-ora --download-model     # Ora Computing の 3.1bpw（10.7 GB）、v1.3.290
./setup-deepseek.sh --model muse-glimmer-huihui --download-model  # huihui-ai の abliterated UD-Q4_K_XL（15.7 GB）、v1.3.299
./setup-deepseek.sh --model muse-glimmer-heretic --download-model # synthetic0x の Heretic Q4_K_M（16.9 GB）、v1.3.303
./setup-deepseek.sh --model muse-glimmer-lucid --download-model   # mrfakename の abliterated INT4-Q4_K（15.7 GB）、v1.3.303
```

LLM-jp の llm-jp-4.2-8b-thinking（日本語と英語の dense の 8B。ベータ、NVIDIA、GPU 1 枚、テキストのみ、v1.3.309。
[llm-jp-4.2-8b-thinking](#llm-jp-42-8b-thinkingベータ)）: 開発元の Q4_K_M（`--quant BF16` で 17.2 GB）。Apache-2.0:

```sh
./setup-deepseek.sh --model llmjp42-8b --download-model   # llm-jp-4.2-8b-thinking-Q4_K_M.gguf（5.5 GB）
```

NVIDIA の Nemotron-Labs Cascade-3-30B-A3B（ベータ、NVIDIA / AMD、GPU 1 枚、テキストのみ、v1.3.283。
[Nemotron-Labs Cascade-3-30B-A3B](#nemotron-labs-cascade-3-30b-a3bベータ)）: ファイル全体を VRAM に置く私たちの IQ4_NL。
24〜32 GB の GPU 向け（`--quant Q4_0` で 18.9 GB、`--quant Q5_0` で 22.6 GB、こちらは 32 GB の GPU）。サンプリングは NVIDIA の
推奨値（temperature 1.0、top_p 0.95）。**ライセンス: OpenMDW-1.1**（寛容なライセンス。ライセンスと NVIDIA の表示は残します）:

```sh
./setup-deepseek.sh --model cascade3 --download-model   # Cascade-3-30B-A3B-E_IQ4_NL-R_Q8_0-18.9G.gguf（18.9 GB）
```

Inkling 2 Small（Thinking Machines、594B の MoE。ベータ、NVIDIA、GPU 1 枚、テキストだけ。[docs/inkling](inkling/README.ja.md)）:
peasantsmith の IQ2_XXS-mix（4 分割、150.0 GB、llama.cpp PR #32187 のレイアウト）を GPU 32 GB + RAM 96〜128 GB 向けに。
入らない専門家は SSD から読みます。RTX 5090 + RAM 123 GB（RAM 層 89 GB）、文脈 64K: decode は 4K のプロンプトの後 31.2 tok/s、
32K の後 28.8、プロンプトは 4K で 409 tok/s、8K で 636、32K で 1,539:

```sh
./setup-deepseek.sh --model inkling2small --download-model   # Inkling-2-Small-IQ2_XXS-mix-0000{1..4}-of-00004.gguf（150.0 GB）
```

Inkling 2 Mini abliterated（orcarouter が abliterated 版を型の混在で量子化した GGUF。v1.3.197 から）: `Mix-16G`（15.7 GB、既定）
か `Mix-12G`（11.6 GB）。どちらも 16〜24 GB の GPU で全部 VRAM に載る。Inkling 2 Mini と同じ `inkling2_loop` の形で、
llama.cpp の標準の型を層ごとに混ぜている（16G は gate-up が NVFP4 / IQ4_XS / Q5_K、down が IQ4_NL / Q5_1。12G は gate-up が
IQ2_XXS〜IQ3_S、down が IQ4_NL）。unsloth の Inkling 用 DSpark drafter がそのまま使える（使っても greedy の token は同じ。
md5 で確認）。`--model inkling2mini` が置く場所にそのファイルがあれば、エンジンが読み込む。v1.3.277 から画像も読む
（リポジトリに mmproj がないので、`--model inkling2mini` と同じ ggml-org の Inkling 2 Mini の mmproj）。
RTX 5090: decode 195 / 215 tok/s（16G / 12G。code で drafter ありなら 275 / 288）、7,217 トークンのプロンプト 7,265 / 7,787 tok/s。
RTX 3090（全部 VRAM）: decode 104 / 114 tok/s、同じプロンプト 1,700〜1,930 / 2,950 tok/s:

```sh
./setup-deepseek.sh --model inkling2mini-abl --download-model                  # Inkling-2-Mini-abliterated-Mix-16G（15.7 GB）
./setup-deepseek.sh --model inkling2mini-abl --quant Mix-12G --download-model  # Mix-12G（11.6 GB）
```

Inkling 2 Mini 3D-Coder（v1.3.233）: ccore が Inkling 2 Mini を Three.js のシーン用に LoRA で学習し、元に合わせたもの。
シーンの説明を渡すと、1 つで動く HTML ファイルを書く。同じ形のまま。確かめた時点のコミットに固定した、標準の Q4_K_M / Q8_0。
モデルカードのシステムプロンプト（"Use only the Three.js core ES module from
https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js. Do not import addons or legacy examples/js
paths; implement any camera controls directly inside the HTML."）を付け、シーンはユーザーのメッセージに書く。
1 シーンで 15K〜60K トークン使うので、コンテキストは 64K にしておく。画像と unsloth の drafter は `--model inkling2mini` と同じように使える。
RTX 5090（全部 VRAM）、Q4_K_M: decode 216 tok/s（同じ回の元のモデルの UD-Q4_K_XL は 221〜234）。サーバー経由で
ボクセルの桜の盆栽を頼むと、16,777 トークン・83 秒で、最後まで書けて表示できる HTML が出た:

```sh
./setup-deepseek.sh --model inkling2mini-3d --download-model                 # Inkling-2-Mini-3D-Coder-Q4_K_M（17.5 GB）
./setup-deepseek.sh --model inkling2mini-3d --quant Q8_0 --download-model    # Q8_0（27.8 GB）
```

このリポジトリは gated です（2026 年 11 月下旬から。先に Hugging Face にログインして利用条件に同意してください）。v1.3.229 から、
setup は Hugging Face のトークンを送ります。一度 `hf auth login` を実行してください（または `HF_TOKEN` を設定）。トークンが無いと、
HTTP 401 で止まり、その理由を表示します。または、ブラウザでファイルをダウンロードして、setup が示す場所に置いてください（`Mix-16G` なら
`Abyss-data/models/orcarouter/Inkling-2-Mini-abliterated-GGUF/Mix-16G/Inkling-2-Mini-abliterated-Mix-16G.gguf`）。大きさが合っていれば、
サーバーに問い合わせずにそのファイルを使います。SHA-256 の確認はこれまでどおり行います。

8〜16 GB の GPU で Inkling 2 Mini（v1.3.214 から）: `--quant UD-IQ3_XXS` で unsloth の 11.7 GB のファイルを設定する。RTX 5090、
4K のプロンプトのあと 512 トークン、3 回の中央値、全部 VRAM: decode 206.5 tok/s。Abyss で動かした ggml-org の Q8_0 に対する
KL 0.0270（日本語 0.0283。UD-Q4_K_XL は 0.0058）、日本語の事実 666 問中 589（UD-Q4_K_XL は 593）。ISTA-DASLab の GSQ-RCO
IQ3_S（11.4 GB、[repo](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)）は v1.3.236 から
`--model inkling2mini-gsq` で設定できる（下）。同じ測り方で decode 187.5 tok/s、KL 0.0404（日本語 0.0456）、日本語の事実 558:

```sh
./setup-deepseek.sh --model inkling2mini --quant UD-IQ3_XXS --download-model   # Inkling-2-Mini-UD-IQ3_XXS（11.7 GB）
```

Inkling 2 Mini の派生モデル（v1.3.236。どれも Apache-2.0 で、同じ `inkling2_loop` の形。1 つのファイルを、確かめた時点の
コミットに大きさと SHA-256 ごと固定）: `inkling2mini-gsq` は ISTA-DASLab の GSQ-RCO IQ3_S（元のモデル、11.4 GB、12〜16 GB の GPU 向け）、
`inkling2mini-unc` は AtomicChat の Uncensored AD-Q4_K（作者が拒否を外したもの、16.5 GB）、`inkling2mini-cyber` は sergiogmn の
Cyber IQ4_NL（セキュリティ / レッドチーム向けに、4〜23 層の attention 出力だけを学習して ggml-org の IQ4_NL に入れたもの、17.6 GB）、
`inkling2mini-unbound` は nokeepai の Unbound v3.1 Q5_K_M（作者が拒否を外し、ループを減らす小さな追加学習をしたもの。20.1 GB、
カードのとおり temperature 0.6。v1.3.256 から `--quant Q4_K_M` で 17.8 GB の Q4_K_M も選べる。AI PRO R9700、v1.3.255 で decode
81.7 / 81.8 tok/s（コード / 日本語。ggml-org の IQ4_NL は 78.5 / 78.7）、16 問の正解数は同じ 15 で、思考のトークンは約 1/4）。画像と unsloth の drafter は `--model inkling2mini` と同じように使える（各リポジトリの mmproj は
元のモデルのもので、ggml-org のものを使う）。RTX 5090、文脈 32K、87 / 76 トークンのプロンプトのあと 512 トークン、greedy、
drafter なし、コード / 日本語の decode: GSQ-RCO 197.3 / 198.1 tok/s、Uncensored 201.6 / 201.7、Cyber 199.3 / 198.9、
Unbound 191.1 / 191.4（同じ回の UD-Q4_K_XL は 194.8 / 194.8）。日本語の質問には 4 つとも日本語で答えた（Cyber は思考なしで）。
Uncensored は greedy では英語の思考の中でループしたが、setup のサンプリング（temperature 1.0、top_k 50）ではしなかった:

```sh
./setup-deepseek.sh --model inkling2mini-gsq --download-model       # Inkling-2-Mini-GSQ-RCO-IQ3_S（11.4 GB）
./setup-deepseek.sh --model inkling2mini-unc --download-model       # Inkling-2-Mini-Uncensored-AD-Q4_K（16.5 GB）
./setup-deepseek.sh --model inkling2mini-cyber --download-model     # Inkling-2-Mini-Cyber-IQ4_NL（17.6 GB）
./setup-deepseek.sh --model inkling2mini-unbound --download-model   # Inkling-2-Mini-Unbound-v3.1-Q5_K_M（20.1 GB）
./setup-deepseek.sh --model inkling2mini-unbound --quant Q4_K_M --download-model   # その Q4_K_M（17.8 GB）
```

huihui-ai の abliterated Inkling 2 Mini（v1.3.237、Apache-2.0）: 作者が 8〜12 層の attention で拒否を外したもの（専門家は
そのまま）で、既存の GGUF を直接書き換えて作られている。リポジトリのフォルダにあるファイルを 2 つ、確かめた時点のコミットに
固定。`inkling2mini-huihui` は ggml-org の IQ4_NL（17.6 GB）、`inkling2mini-huihui-gsq` は ISTA-DASLab の GSQ-RCO IQ3_S
（11.4 GB。書き換えた重みは Q8_0）で 12〜16 GB の GPU 向け。画像と unsloth の drafter は `--model inkling2mini` と同じ。
上と同じ測り方で decode 199.7 / 199.5、197.6 / 198.6 tok/s（コード / 日本語）。setup のサンプリング（temperature 1.0、
top_k 50、seed 2 つずつ、2,048 トークン）では、どちらも英語の思考のあと日本語の質問に日本語で答えた:

```sh
./setup-deepseek.sh --model inkling2mini-huihui --download-model       # Huihui-Inkling-2-Mini-abliterated-IQ4_NL（17.6 GB）
./setup-deepseek.sh --model inkling2mini-huihui-gsq --download-model   # Huihui-...-GSQ-RCO-IQ3_S（11.4 GB）
```

Ora Computing の Inkling 2 Mini（v1.3.238、Apache-2.0）: 元のモデルを作者独自の低ビットで混合したもの（専門家の gate_up は
IQ1_M / IQ1_S〜IQ2_S、down は Q2_0 / NVFP4、埋め込みと出力は IQ4_XS）。リポジトリの最上位のファイル 2 つを、確かめた時点の
コミットに固定。`inkling2mini-ora` は 2.6bpw（8.4 GB）、`--quant 2.4bpw` は 7.8 GB のもので、8〜12 GB の GPU 向け。画像と
unsloth の drafter は `--model inkling2mini` と同じ（リポジトリの mmproj と drafter は使わない）。上と同じ測り方で decode
217.1 / 216.6、222.2 / 221.9 tok/s（コード / 日本語）。VRAM を 8 GB に制限すると（`STRATA_GLM_VRAM_GB=8`、残りは RAM 層）
158.0 / 178.7、168.2 / 191.9。ggml-org の Q8_0 を Abyss で動かした値との KL（3,071 位置、上の UD-IQ3_XXS と同じ）は 0.100
（日本語 0.104）と 0.134（0.140）。同じ計測で unsloth の UD-IQ2_XXS（8.5 GB、setup にはない）は 0.078 で、この物差しでは
2.6bpw は同じ大きさのファイルに及ばない（作者は、元のモデルに対する自分のセットでは逆の結果を出している）。手を加えていない
llama.cpp でも同じで、ファイルによる差: 同じ Q8_0 に対する `llama-perplexity --kl-divergence`（同じ 3 つの文章、採点した
トークン約 7,200）で 0.094 と 0.124、同じ計測の ISTA-DASLab の GSQ-RCO IQ3_S（0.043）の 2.2 倍と 2.9 倍（Abyss では 2.5 倍と
3.3 倍）。setup の
サンプリング（temperature 1.0、top_k 50、seed 2 つずつ、2,048 トークン）では、2.4bpw は 2 回とも日本語の質問に日本語で
答え、2.6bpw は 1 回（もう 1 回は 2,048 トークンの時点でまだ英語の思考で構成を考えていた。ループではない）:

```sh
./setup-deepseek.sh --model inkling2mini-ora --download-model                   # Inkling-2-Mini-Ora-2.6bpw（8.4 GB）
./setup-deepseek.sh --model inkling2mini-ora --quant 2.4bpw --download-model    # Inkling-2-Mini-Ora-2.4bpw（7.8 GB）
```

Aikimi の Inkling 2 Mini Abliterated JP（v1.3.241、Apache-2.0、テスト版）: huihui-ai の abliterated 版の最後の正規化層と、
出力の語彙のうち 1,008 行を、作者が Aya / OASST1 / JaQuAD で日本語向けに調整したもの（作者のカード: UD-Q4_K_XL で日本語の
PPL −12.1%。有害な出力の検証はしておらず、拒否の外れ方は huihui-ai 版と同じ）。unsloth フォルダのファイルを 2 つ、確かめた
時点のコミットに固定。`inkling2mini-jp` は UD-Q4_K_XL（17.6 GB、カードの基準）、`--quant UD-Q3_K_XL`（13.6 GB）は 16 GB の
GPU 向け。画像と unsloth の drafter は `--model inkling2mini` と同じ。上と同じ測り方で decode 194.9 / 194.9、201.2 / 201.4 tok/s
（コード / 日本語）。setup のサンプリング（temperature 1.0、top_k 50、seed 2 つ、2,048 トークン）では、UD-Q4_K_XL は 2 回とも
英語の思考のあと日本語の質問に日本語で答えた。UD-Q3_K_XL は 1 回（もう 1 回は 2,048 トークンの時点でまだ思考中）:

```sh
./setup-deepseek.sh --model inkling2mini-jp --download-model                        # Inkling-2-Mini-JP-test-UD-Q4_K_XL（17.6 GB）
./setup-deepseek.sh --model inkling2mini-jp --quant UD-Q3_K_XL --download-model     # Inkling-2-Mini-JP-test-UD-Q3_K_XL（13.6 GB）
```

sergiogmn の Cyber に、同じコミットのほかの 3 つの大きさ（v1.3.242）: `--quant AP-Q3_K_XL`（13.6 GB、16 GB の GPU 向け）、
`Q6_K`（24.7 GB）と `Q8_0`（27.8 GB）は 32 GB の GPU 向け。上と同じ測り方で decode 201.3 / 201.4、171.6 / 174.0、
163.9 / 166.4 tok/s（コード / 日本語。Q6_K と Q8_0 は RTX 5090 で 99.3〜99.5% が VRAM から）。setup のサンプリング（seed 2 つ、
2,048 トークン）で、3 つとも IQ4_NL と同じく思考なしで、日本語の質問に日本語で答えた。

Jackrong の Inkling 2 Mini DSFlash（v1.3.242、Apache-2.0、実験版）: DeepSeek V4.1 Flash 1017 と V4 Pro の思考の過程で LoRA を
学習し、BF16 に戻したもの（作者のカード: MMLU-Pro の STEM で 92.47%、元のモデルは 92.20%。コード・画像・安全性は作者も
未確認）。リポジトリ直下のファイルを 2 つ、確かめた時点のコミットに固定。`inkling2mini-dsflash` は Q4_K_M（17.5 GB）、
`--quant Q6_K`（23.5 GB）は 32 GB の GPU 向け。サンプリングはカードのとおり（temperature 1.0、top_k なし）。画像（ほかの派生版と
同じく元の projector）と unsloth の drafter は `--model inkling2mini` と同じ。上と同じ測り方で decode 215.5 / 215.3、
181.4 / 183.3 tok/s（コード / 日本語）。カードのサンプリング（seed 2 つ、2,048 トークン）で、2 つとも 2 回とも思考のあと
日本語の質問に日本語で答えた:

```sh
./setup-deepseek.sh --model inkling2mini-cyber --quant Q6_K --download-model     # Inkling-2-Mini-Cyber-Q6_K（24.7 GB）
./setup-deepseek.sh --model inkling2mini-dsflash --download-model                # Inkling-2-Mini-DSFlash-Q4_K_M（17.5 GB）
./setup-deepseek.sh --model inkling2mini-dsflash --quant Q6_K --download-model   # Inkling-2-Mini-DSFlash-Q6_K（23.5 GB）
```

Inkling 2 Mini の画像（NVIDIA、GPU 1 枚）: セットアップは ggml-org の `mmproj-Inkling-2-Mini-BF16.gguf`（0.64 GB。確かめた
commit に固定し、SHA-256 も確かめる。どの量子化でも同じファイルを使い、`Abyss-data/models/ggml-org/Inkling-2-Mini-GGUF/` に
1 つだけ置く）も入れるかを聞き、`abyss-vision` の Inkling 用エンコーダー（Abyss が自前で書いたもの。エンジンと一緒に
コンパイルされ、llama.cpp は使わない）で動かす。画像は HF の processor と同じく、そのままの大きさで入る: 40 x 40 ピクセルが
画像トークン 1 つ、最後の行と列は埋め草、透明な部分は processor と同じ灰色の市松模様の上に重ねる。トークンの上限
（24〜32 GB のカードで 4,096。サーバーが起動時にそのカードで測る）を超える画像だけ、先に縮める。OpenAI の `image_url`、
Anthropic の `image` ブロックがモデルに届く。RTX 5090 で、画像トークン 64〜150 のエンコードは 4〜9 ms、1920 x 1080 の
画像（1,296 トークン）は 227 ms、4,096 トークンは 2.5 秒。画像 1 枚つきの回答全体は 0.2〜2.1 秒（最初の 1 回はエンコーダーの
起動を含む）。文字だけの要求は、画像なしのときと同じトークンになる。`--no-vision` で入れない:

```sh
./setup-deepseek.sh --model inkling2mini --download-model   # UD-Q4_K_XL（17.6 GB）+ 画像エンコーダーの重み（0.64 GB、聞かれる）
```

Ling-3.2-air（inclusionAI、`bailingmoe3`。v1.3.201 から。[数字](MODELS.ja.md#ling-32-airv13201)）:
bartowski が公開している Q4_K_M（3 分割、80.4 GB）をそのまま pack する。GPU 24〜32 GB + RAM 64〜96 GB 向け。
画像も読める（NVIDIA。セットアップが聞く。[画像](SETTINGS.ja.md#ling-32-air-の画像)）。MTP ブロックで下書きもできる（オプトイン、`STRATA_LING_MTP`、v1.3.204）。会話スロットは Qwen3.8 と同じ（`STRATA_GLM_SLOTS`）。設定にはモデルのサンプリング（temperature 1.0、top-p 0.95、
top-k 20）が入る。RTX 5090 + RAM 123 GB: 4K のプロンプト 2,061 tok/s、decode 142.8 tok/s。16K では 3,092 / 120.7。

サーバーでは、いちばん最初の起動直後の回答が遅めになる。チャット 8 回（英語 / 日本語 / コード、thinking あり、
200〜700 トークン）で decode 88〜116 tok/s（中央値 99）、TTFT 0.16〜0.38 秒。エンジンは答えながらこのマシンでの
エキスパートの使われ方を覚え（pack の `expert_usage.txt`）、次の起動でそれに沿って VRAM を埋める。その約 4K トークンの
あとの起動では 124〜141 tok/s（中央値 135）、TTFT 0.13〜0.32 秒。このモデルでは VRAM の置き場が会話の途中では
動かないので、速くなるのは回答を重ねたときではなく次の起動から（`STRATA_GLM_BG_SPLIT=1` でも数字は同じ）。
配布する経路の履歴（`STRATA_GLM_PRIOR`、Qwen3.8 にあるもの）があれば初回から速くなるが、Ling 用はまだ無い。

確かめたのは Q4_K_M と IQ3_XS（v1.3.214。IQ3_S の gate と Q4_K の up を組んだ層も GPU の経路で動く、#62）。RTX 5090 +
RAM 123 GB、`./abyss.sh --bench`（RAM tier 80 GB、iGPU なし）: decode 101.2 / 116.6 tok/s。IQ3_XS の Q4_K_M に対する KL は
0.056（一番上の候補が同じ 95.5%）。`--quant` には bartowski の他のファイル（IQ1_S〜Q8_0、bf16）を名前で渡せるが、未確認:

```sh
./setup-deepseek.sh --model ling32air --download-model                 # Ling-3.2-air-Q4_K_M（80.4 GB）
./setup-deepseek.sh --model ling32air --quant IQ3_XS --download-model  # Ling-3.2-air-IQ3_XS（58.6 GB、GPU 24 GB + RAM 64 GB。v1.3.214）
./setup-deepseek.sh --model ling32air --quant IQ4_XS --download-model  # repo の他のファイル（未確認）
```

Ling-3.2-air の画像: セットアップは bartowski の `mmproj-Ling-3.2-air-f16.gguf`（0.87 GB）も入れるかを聞き、
`abyss-vision`（このモデル用に Abyss が自前で書いたエンコーダー。エンジンと一緒にコンパイルされ、llama.cpp は使わない）で動かす。
OpenAI の `image_url`、Anthropic の `image` ブロック（`tool_result` の中も）がモデルに届く。RTX 5090 で、画像トークン
240〜375 の画像のエンコードは 23〜42 ms。画像 1 枚つきの回答全体（プロンプト 274〜411 トークン、出力 36〜67 トークン）は
1.1〜2.4 秒だった。文字だけの要求は、画像なしのときと同じトークンになる。

QSA indexer 付きの小さい dense モデル Qwen3.5-9B QSA（zephel01 の BETA。[Qwen3.5-9B QSA](#qwen35-9b-qsa)）は、ファイル全体を
11 GB 以上の GPU 1 枚に載せる。その GPU で 128K までの文脈が動く（VRAM を 11 GB に制限して計測）。それより小さい GPU では
何もダウンロードする前に止まる。既定は Q4_K_M（5.9 GB）、もう 1 つは `--quant Q8_0`（9.9 GB。メモリは未計測で、
セットアップは差の 4 GB を足して数える）。どちらのファイルにも NextN の下書き層が入っている。画像は使えない
（画像の変換器のファイルがない）。`--model ornith-9b-qsa` は同じものの Ornith-1.5-9B 版（zephel01/Ornith-1.5-9B-QSA-GGUF、[Ornith-1.5-9B QSA](#ornith-15-9b-qsa)）で、GPU の表も同じです:

```sh
./setup-deepseek.sh --model qwen35-9b-qsa --download-model                    # Qwen3.5-9B-QSA-Q4_K_M（5.9 GB）、文脈 64K
./setup-deepseek.sh --model qwen35-9b-qsa --context 131072 --download-model   # 同じファイルで文脈 128K
./setup-deepseek.sh --model ornith-9b-qsa --download-model                    # Ornith-1.5-9B-QSA-Q4_K_M（5.9 GB）、文脈 64K
./setup-deepseek.sh --model ornith-9b-qsa --context 131072 --download-model   # 同じファイルで文脈 128K
./setup-deepseek.sh --model mimo-9b --download-model                          # MiMo-V2.6-Distill-Qwen-9B-Q4_K_M（5.8 GB）、文脈 64K
./setup-deepseek.sh --model mimo-9b-qsa --download-model                      # MiMo-V2.6-Distill-Qwen-9B-QSA-Q4_K_M（5.9 GB）、文脈 64K
./setup-deepseek.sh --model sensenova-loop-9b --download-model                # SenseNova-Loop-9B-Q4_K_M（5.6 GB）、文脈 64K
```

`--model mimo-9b`（v1.3.168）は Xiaomi の [MiMo-V2.6-Distill-Qwen-9B](#mimo-v26-distill-qwen-9b) を bartowski の GGUF から入れます
（既定は Q4_K_M 5.8 GB、`--quant Q8_0` で 9.5 GB）。GPU の表は Qwen3.5-9B QSA と同じです（形も最大値も同じ。MiMo では VRAM を制限した
計測はしていません）。ファイルに NextN ブロックがないので、取れるときは Qwen3.5-9B のもの（0.16 GB）を GGUF の横の `MTP/` に
取ってきます。ないときは n-gram の下書きだけで動きます（生成が 20〜25% ほど遅い）。

`--model mimo-9b-qsa`（v1.3.170、BETA）は、同じものに Qwen3.5-9B QSA の indexer を移植したものです（zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF、
Q4_K_M 5.9 GB、`--quant Q8_0` で 9.6 GB。[MiMo-V2.6-Distill-Qwen-9B QSA](#mimo-v26-distill-qwen-9b-qsa)）。下書きブロックも同じく借りたものです。
GPU の表は制限して計測しました: 文脈 32K が 11 GB、128K が 12 GB（Q8_0 は 3.7 GB 多く）。

`--model sensenova-loop-9b`（v1.3.169）は [SenseNova-Loop-9B](#sensenova-loop-9b) を guideboardlabs の GGUF から入れます（既定は Q4_K_M 5.6 GB、
`--quant Q3_K_M` で 4.6 GB、`Q4_0` で 5.3 GB、`Q8_0` で 9.5 GB）。各ファイルは Hugging Face の SHA-256 で確かめます。GPU の表は
このモデル自身のもの（制限して計測）: 文脈 32K で 10 GB、64K で 12 GB、128K で 14 GB。GPU 1 枚で動きます。下書きブロックはなく、n-gram の下書きを使います。

zephel01 のほかの GGUF は PC の大きさごとに 1 つのリポジトリで、`--quant` で大きさを選ぶ（設定の RAM の枠は、この PC の RAM
から、モデルカードを測ったときの値にする。Qwen3.8 はシャードにある MTP 層で下書きする。V4 の自作版は単体 GPU では DSpark
なしのほうが速いので、DSpark は入れない）:

```sh
./setup-deepseek.sh --model ornith --quant 24G64G --download-model   # Ornith-1.5-122B-IQ4_XS-24G64G（68.9 GB）
./setup-deepseek.sh --model qwen38 --quant 12G32G --download-model   # Qwen3.8-Flash-Next-E448-IQ2_M-12G32G（67.5 GB）
./setup-deepseek.sh --model qwen38 --quant 16G64G --download-model   # Qwen3.8-Flash-Next-IQ3_M-16G64G（86.9 GB）
./setup-deepseek.sh --model qwen38 --quant 24G64G --download-model   # Qwen3.8-Flash-Next-IQ3_M-24G64G（93.7 GB）
./setup-deepseek.sh --model glm --quant 32G96G --download-model      # GLM-5.3-Flash-IQ2_XS-32G96G（94.1 GB）
./setup-deepseek.sh --model glm --quant 32G128G --download-model     # GLM-5.3-Flash-IQ3_XXS-32G128G（127.9 GB）
./setup-deepseek.sh --model hydra --download-model                    # Hydra-1-Flash-IQ2_XXS-32G96G（96.5 GB、beta）
./setup-deepseek.sh --quant 16G64G --download-model                  # DeepSeek-V4-Flash-0731-IQ1_S-16G64G（61.7 GB）
./setup-deepseek.sh --quant 32G64G --download-model                  # DeepSeek-V4-Flash-0731-IQ2_XXS-32G64G（72.0 GB）
./setup-deepseek.sh --quant 32G96G --download-model                  # DeepSeek-V4-Flash-0731-IQ2_M-32G96G（96.8 GB）
```

`--quant` を付けないと、この PC に合う大きさを選ぶ。GPU の大きさがこの GPU の VRAM に、RAM の大きさがこの PC の RAM に収まる
いちばん大きいファイルを、ほかの候補と並べて表示し（`this PC: 16 GB GPU + 62 GB RAM -> --quant 16G64G (the others: 12G32G,
24G64G)`）、それを既定にして確認する（`--yes` ならそのまま）。Ryzen AI Max のような APU は共有メモリを 1 回だけ、RAM として数える。
どれも収まらないときは最小のファイルにして、その理由（SSD から読む分が増えて遅い）を出す。Ornith は 122B のファイルから選び、
397B も収まるときは注記で知らせる。前に入れた大きさ（その `abyss-<名前>.json` がある）はそのまま使うので、セットアップを
もう一度実行しても別のダウンロードは始まらない。DeepSeek V4 は既定の unsloth `UD-Q2_K_XL` のままで、この PC に合う
zephel01 のファイルを知らせるだけ。`--quant` を付ければいつもそれが優先。

`setup-deepseek.sh` は `.venv` を作ってから `tools/abyss_setup.py` を実行する。済んだ手順は飛ばすので、何度実行してもよい:

1. PC の確認（NVIDIA GPU、RAM）
2. Python パッケージ、固定コミットの llama.cpp のソース
3. GPU に合わせてエンジンをビルド（RTX 50 は `120a`）
4. モデルを `../Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/<量子化>` にダウンロード（`--download-model` が
   なければ先に確認する）。全ファイルを Hugging Face の SHA-256 と照合する
5. シャードと同じフォルダに pack を作る
6. Abyss のフォルダに設定 `abyss-<名前>.json` と起動スクリプト `run-abyss-<名前>.sh` を書く
7. DSpark のドラフトモデル（v1.3.43、任意）: 設定が新しいときは、DeepSeek の DSpark ドラフトモデル（6.9 GB）をダウンロードして
   使うかを確認する（`--dspark` なら確認なし）。SHA-256 を照合し、設定の `env` に書く
   （[DSpark のドラフトモデル](#dspark-のドラフトモデルdeepseek-v4-flash)）
8. Abyss の隣に **Abyss-tools** フォルダを作る（`abyss.sh start | stop | restart | status | update | build | log | models`。
   雛形は本体の `ops/abyss-tools/`）。セットアップを再実行すると `abyss.sh` / `common.sh` は雛形に合わせて更新し
   （前のものは `.bak` に残す）、自分で書いた `README.md` はそのまま残す

```sh
../Abyss-tools/abyss.sh start      # 起動後 http://127.0.0.1:8082/
../Abyss-tools/abyss.sh stop
```

| オプション | |
| --- | --- |
| `--quant UD-IQ3_XXS` | unsloth/DeepSeek-V4-Flash-0731-GGUF のほかの量子化（既定 `UD-Q2_K_XL`。確認済みはこれだけ） |
| `--quant list` | `--model` が取れる量子化を表示するだけで終わる。`--model v41-1214-ud`（試行中）: リポジトリのすべての GGUF のセットを、確認済み／未確認（beta）の別とともに表示 - [リポジトリのすべての量子化](#リポジトリのすべての量子化--quant-list試行中) |
| `--name 名前` | `abyss-<名前>.json` の名前（既定 `dsv4-<量子化>`。例 `dsv4-q2_k_xl`） |
| `--context N`, `--port N` | コンテキスト長（既定 65536）とポート（既定 8082） |
| `--data-dir DIR`, `--tools-dir DIR` | Abyss-data と Abyss-tools を別の場所にする。`DIR` は `Abyss-data` にあたるフォルダ（モデルのフォルダではありません）で、モデルは `DIR/models/<作者>/<リポジトリ>/<量子化>/` に置かれます |
| `--gpu N`, `--arch A` | 使う GPU、コンパイルする CUDA アーキテクチャ |
| `--nvcc PATH` | ビルドに使う CUDA コンパイラ（V100 には CUDA 12 のもの） |
| `--gpus 0,1`, `--gpus all` | 複数の GPU に層を分けて載せる（下の「複数の GPU」）。全 GPU のアーキテクチャをまとめてビルドする |
| `--download-model`, `--yes` | 確認せずにダウンロード、すべての質問に既定値で答える |
| `--rewrite-config` | `abyss-<名前>.json` を書き直す（なければ既存のものを残す。Engram 表を選べるモデル `v41-1214-ista-gsq` だけは、設定の pack のパスが違うと、pack 関連のパス（pack 内の vision vocabulary を含む）とエンジンのライブラリパスを更新し、ほかの設定は残す。書いてあった DSpark ドラフトモデルはそのまま使い、ポート、ホスト、API キー、MCP サーバーなどサーバーの設定も残す） |
| `--dspark`, `--no-dspark` | DeepSeek の DSpark ドラフトモデル（6.9 GB、`../Abyss-data/models/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF` へ）をダウンロードして設定でオンにする / 設定でオフにする（ファイルは残す）。GPU 1 枚のときだけ。`--model inkling2mini` では drafter（unsloth の `dspark-Inkling-2-Mini-Q8_0_Old.gguf`、または新しい形の `dspark-Inkling-2-Mini-Q8_0.gguf`。`STRATA_INK_DSPARK` を参照）はダウンロードしない。ファイルがあれば、expert が横に収まるときエンジンが読み込む（`STRATA_INK_DSPARK`）。`--no-dspark` は `STRATA_INK_DSPARK=0` を書く |
| `--uncensor`、`--no-uncensor` | DeepSeek V4.1 の 1017 / 1214：同梱の実行時の拒否方向の編集ファイル（元の重みに合わせて `data/abl/dsv41-1017.abl` か `dsv41-1214.abl`、82 KB）を設定の `"uncensor"` に書き込む／外す。リクエストごとに入り切りできる（`"uncensor": false` で外す）。ほかのモデルは `--abl-build` で作る（[UNCENSOR](UNCENSOR.ja.md)） |
| `--tools-only` | Abyss-tools だけを作る / 更新する |
| `--prebuilt` | エンジンをコンパイルせず、ビルド済みのものをダウンロードする（`nvcc` か C++ コンパイラが無いときは自動でこちらになる。下を参照） |


### コンパイラ無しで: ビルド済みエンジン（試行中）

CUDA ツールキット（`nvcc`）か C++ コンパイラ（Windows は Visual Studio Build Tools、Linux は g++）が無いとき、
セットアップ（`./setup-deepseek.sh`、`setup-deepseek.bat`、`./abyss.sh`、`START-ABYSS.bat`）はエンジンをコンパイルせず、
GitHub Actions でビルドしたものをダウンロードする。ツールキットがあっても `--prebuilt` でこちらを選べる。
ツールキットがあれば、これまでどおりコンパイルする。

| | |
| --- | --- |
| アーカイブ | `abyss-engine-cuda-linux-x64.tar.gz`、`abyss-engine-cuda-windows-x64.zip`。このバージョンの GitHub リリース（無ければ最新のリリース）から取り、リリースの `SHA256SUMS` で確かめて `build/` に展開する |
| GPU | RTX 30（sm_86）、RTX 40（sm_89）、RTX 50（sm_120a）を 1 本のバイナリで。ほかの GPU（V100、RTX 20、A100、H100、DGX Spark）はこれまでどおりコンパイルする |
| NVIDIA ドライバ | **580 以上が必須**（CUDA の minor version compatibility で CUDA 13.x が動く。セットアップは警告を出す。未検証）。**610 以上を推奨**（CUDA 13.3 のブランチ R610、Linux は 610.43.02）。580 未満ならセットアップは止まり、ドライバのページ https://www.nvidia.com/drivers を示す |
| 中身 | エンジンと `abyss_gpu_tune`、それが読み込む NVIDIA の CUDA ライブラリ（cuBLAS、cuBLASLt。Linux は CUDA ランタイムも）を手を加えずに同梱。[CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html#attachment-a) に従って配布 |
| Linux | Ubuntu 22.04 以降（glibc 2.35）。エンジンは横に置いたライブラリを読む |
| まだ無いもの | 画像エンコーダ（`strata-vision`）はコンパイルが要る。ビルド済みエンジンでは、モデルはテキストだけを読む |

`ABYSS_PREBUILT_URL` で、`SHA256SUMS` とアーカイブを置いた別の場所（URL、`file://`、パス）を指定できる。
手で展開した CI の artifact を試すときなど。

以下の節は、同じことを手で行う手順。

## ビルド

```sh
git clone https://github.com/zephel01/Abyss.git ~/llm/apps/Abyss
cd ~/llm/apps/Abyss

# このフォルダ専用の Python 環境
python3 -m venv .venv
.venv/bin/pip install numpy jinja2 regex pyyaml tqdm requests cmake ninja pillow psutil

# エンジンが固定している llama.cpp のソース（setup.py の LLAMA_CPP_COMMIT）: MMQ カーネル（ggml-cuda）。ツールはもう gguf-py を使わない
C=3cf03257f219afbe7334045ff7c6a06ac68c627d
curl -L -o /tmp/llama.zip https://github.com/ggml-org/llama.cpp/archive/$C.zip
unzip -q /tmp/llama.zip -d third_party && mv third_party/llama.cpp-$C third_party/llama.cpp

# エンジン: build/abyss（v1.3.164 から。横の build/strata は旧名で、当面は別名として残す）
.venv/bin/cmake -S . -B build -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/.venv/bin/ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSTRATA_GGML_DIR=$PWD/third_party/llama.cpp
.venv/bin/cmake --build build --target strata -j 16
```

ROCm の `hipcc` が入っていれば、`build/libabyss_igpu.so`（下の「iGPU レーン」）も一緒にビルドされる
（対象は既定で `-DSTRATA_IGPU_ARCH=gfx1151`。`-DSTRATA_IGPU_LANE=OFF` で作らない）。

初回のビルドは数分。変更後は変わった部分だけを再コンパイルする。

> [!IMPORTANT]
> RTX 50（と RTX PRO の Blackwell）では `120` ではなく `120a` を使う。MXFP4 のカーネルが Blackwell 専用の FP4 MMA
> 命令を使い、`120` ではコンパイルできない（`ptxas error : Instruction 'mma with block scale' not supported on .target
> 'sm_120'`、issue #40）。DGX Spark は `121a`。

## モデルを取る

unsloth の [DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF) の `UD-Q2_K_XL`
（3 ファイル、96.8 GB）。Hugging Face の CLI（`pip install huggingface_hub` で `hf` が入る）で取る:

```sh
M=~/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF   # Abyss の隣の Abyss-data（NVMe ならどこでもよい）
hf download unsloth/DeepSeek-V4-Flash-0731-GGUF \
  UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf \
  UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00002-of-00003.gguf \
  UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00003-of-00003.gguf --local-dir $M
sha256sum $M/UD-Q2_K_XL/*.gguf
```

| ファイル | SHA-256 |
| --- | --- |
| `-00001-of-00003.gguf` (5 MB) | `de65c5bb660817b95cc281bf54935f9d1bcc3b22535f2eae63b35a14c7c5724b` |
| `-00002-of-00003.gguf` (49.4 GB) | `c8728a298862cd8736782e2e4056e5e3e03c415ba552a38173264494e41ef327` |
| `-00003-of-00003.gguf` (47.4 GB) | `a4bae0788c025c1b2388754592c98fefa1372981748ac9875039bf6a30e6eeb4` |

ダウンロードが途中で止まって再開しないときは、
`curl -L -C - -o <ファイル> https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF/resolve/main/UD-Q2_K_XL/<ファイル>`
で続きから取れる。

同じリポジトリのほかの量子化も、エキスパートの型が decode 用カーネルの対応範囲（IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_K〜Q6_K, MXFP4。IQ1_M はまとめ処理のカーネルがないので prompt は 1 トークンずつ）
なら動くはず。確認したのは UD-Q2_K_XL だけ。

ルーターや小さい射影が量子化されずに F16 で入っている DeepSeek V4 の GGUF（antirez の deepseek-v4-gguf、huihui-ai の
abliterated 版）も pack して動く。`--compat-bf16` がそれらをエンジンの GEMV が読む BF16 に丸める。huihui-ai の Q2 は
同じファイルの llama.cpp と照合した（3,000 トークンで KL 0.0075）。

## pack を作る

pack はエンジンが使う GGUF の索引（小さいテンソルの dense.bin、エキスパートの表、チャットテンプレート付きの
トークナイザー）。シャードと同じフォルダに作る:

```sh
cd ~/llm/apps/Abyss
.venv/bin/python tools/iq_pack.py --gguf $M/UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf \
  --out $M/UD-Q2_K_XL/pack-dsv4 --compat-bf16
```

`--compat-bf16` は、GGUF に F32 で入っているハイパーコネクションの行列を、エンジンが読む BF16 に丸める。数秒で終わる。
エキスパートは GGUF のまま使う。

### LoRA を GGUF に合成する（v1.3.293）

Abyss は実行時の LoRA を持ちません。`tools/q4_lora_merge.py` は、llama.cpp 形式の LoRA（GGUF）を重みに 1 回だけ足し込み、
ふつうの GGUF として書き出します。`--split` を付けると、分割された GGUF の全シャードを読み、変わるシャードだけを新しい
フォルダに書き、残りはハードリンクします。元のファイルは変わりません。

```sh
.venv/bin/python tools/q4_lora_merge.py <base>-00001-of-00004.gguf <adapter>.gguf <out> --split --check   # 変わる重みの一覧だけ
.venv/bin/python tools/q4_lora_merge.py <base>-00001-of-00004.gguf <adapter>.gguf <out> --split
.venv/bin/python tools/iq_pack.py --gguf <out>/<base>-00001-of-00004.gguf --out <out>/pack --compat-bf16  # パックは GGUF と同じフォルダに
```

- 対象は 2 次元の重み（注意層、密な層と共有エキスパートの FFN、出力層）です。3 次元の重み（エキスパート、GLM-5.3-Flash の
  `attn_k_b` / `attn_v_b`）も含む LoRA は、何も書かずに断ります。
- 合成した重みは、元が F32 / F16 / BF16 でなければ Q8_0 になります。小さな変化を Q4_K や i-quant に書き戻すと、丸めで消える
  ためです（GLM-5.3-Flash で重みの 1% の変化は、約 1% しか残らない。Q8_0 ならすべて残る）。
- GLM-5.3-Flash 32G96G に、乱数で作った rank 16 の LoRA で試しました（RTX 5090。学習した LoRA と AMD では未確認）。llama.cpp の
  `--lora` との KL は 0.0328 で、計算のゆらぎ 0.0327 と同じです（LoRA なしでは 0.0561）。316 個の重みが対象のとき、VRAM は
  +3.3 GB、生成は 55.0 → 45.8 tok/s です。

**Hugging Face の PEFT 形式の LoRA**（`adapter_config.json` + `adapter_model.safetensors`）は、Qwen4-35B-A3B と Qwen3.8-Flash-Next の
GGUF なら、変換せずに合成できます。LoRA の GGUF の代わりに、フォルダを渡します。

```sh
.venv/bin/python tools/q4_lora_merge.py <base>-00001-of-00002.gguf <LoRA のフォルダ> <out>/<base>-00001-of-00002.gguf --check
mkdir -p <out>
.venv/bin/python tools/q4_lora_merge.py <base>-00001-of-00002.gguf <LoRA のフォルダ> <out>/<base>-00001-of-00002.gguf
ln -s <元のフォルダ>/<n-gram テーブル> <out>/   # シャード 2 か、unsloth の engram の .gguf_file
.venv/bin/python tools/iq_pack.py --gguf <out>/<base>-00001-of-00002.gguf --out <out>/pack --fast
```

- 対象は注意層（`q/k/v/o_proj`）、デルタネット（`in_proj_qkv/z/a/b`、`out_proj`）、共有エキスパート、`lm_head` です。rsLoRA と、
  rank / alpha の個別指定にも対応します。エキスパート、DoRA、bias、`modules_to_save`、そのほかの部分を含む LoRA は、何も書かずに断ります。
- 置き場所は Qwen の元の重みと照合しました（全種類の行列で差は 0.6〜0.9%。Q8_0 の丸めの分です）。
- [InfronAI の Cyber](https://huggingface.co/InfronAI/Qwen4-35B-A3B-Cyber)（rank 32、190 か所、うち 0 でないのは 64）を unsloth の UD-Q4_K_XL に合成して試しました
  （RTX 5090）。合成は 14 秒で、大きさは同じです。同じモデルの別の GGUF、Flash-Next、AMD では未確認です。

### 軽い dense pack（attention の射影を Q6_K か Q5_K に）

decode は 1 トークンごとに dense の重み全部（UD-Q2_K_XL で 6.6 GB）を読み、そのうち 4.6 GB が各層の Q8_0 の 3 つ
`attn_q_b`、`attn_output_a`、`attn_output_b`。`tools/requant_dense.py` はこの 3 つだけを再量子化し（llama.cpp のビルドの
`ggml_quantize_chunk` を使う。llama-quantize は i-quant のモデルを imatrix なしでは受け付けない）、シャードの他のバイトは
そのまま写す。できた GGUF を `iq_pack.py` で元と同じように pack にする:

```sh
cd ~/llm/apps/Abyss
LIBGGML=~/llm/apps/llama.cpp/build-cuda/bin/libggml-base.so \
  .venv/bin/python -I tools/requant_dense.py $M/UD-Q2_K_XL/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf \
  $M/UD-Q2_K_XL-attn-q6k q6_k 'blk\.\d+\.attn_q_b\.weight' 'blk\.\d+\.attn_output_[ab]\.weight'
.venv/bin/python tools/iq_pack.py --gguf $M/UD-Q2_K_XL-attn-q6k/DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf \
  --out $M/UD-Q2_K_XL-attn-q6k/pack-dsv4 --compat-bf16
```

90 GB のシャードを書き直すので（NVMe で 10〜25 分）、サーバーを止めてから実行する。できたら設定の pack と tokenizer の
パスを新しいフォルダに向ける。3 つの型の品質と得るもの（2026-10-15、v1.3.18。KL はエンジン自身の Q8_0 の基準 logits
との比較、4,000 トークンの最後の 1,000 トークン、CPU レーン、3 つとも同じ条件）:

| attention の射影 | 3 テンソルの大きさ | KL（基準比） | max KL | top token 一致 | nll | VRAM の expert 枠（RTX 5090） |
|---|---|---|---|---|---|---|
| Q8_0（配布された GGUF のまま） | 4.28 GiB | 0.0060 | 0.11 | 97.0% | 1.3071 | 3,010 |
| Q6_K | 3.31 GiB | 0.0082 | 0.31 | 95.8% | 1.3116 | 3,139 |
| Q5_K | 2.77 GiB | 0.0119 | 0.57 | 95.9% | 1.3135 | 3,225 |
| Q4_K | 2.27 GiB | 0.0246 | 0.84 | 92.9% | 1.3224 | 3,268 |

- Q6_K: GEMV が小さくなる分（v1.3.18 の分割カーネル）で decode +3.5%、VRAM の枠が 129 増える。swe-bench の L7（16 問 × 3、
  RTX 5090 + Radeon 8060S）では 91.3 → 93.9 tok/s で、resolved 率（81.2%）と品質スコア（81.0 → 81.2）は同じ。KL の増分は
  実行ごとのばらつきと同じ大きさ
- Q5_K: KL は Q8_0 の 2 倍（1 トークンの最大のずれ 0.57）。RTX 5090 では Q6_K より decode が 4% 速い（1,024 トークンの
  答え: 単発 12.13 → 11.65 ms、検証窓 15.52 → 14.86、86〜89 → 93 tok/s。窓も単発も同じだけ縮む）。帯域の低いカードほど
  効く: Radeon AI PRO R9700（640 GB/s）では 1 トークンの読みが 1.5 GB 減る。同じ swe-bench で 99.0 tok/s、resolved 87.5%
  （14/16）、成功率 83.3%、品質 82.0 で、KL が Q6_K の 2 倍でも劣化は見えない。**作者が常用しているのはこの pack で、
  「メモリと速度」の生成の数値もこれで測っている**（v1.3.20）
- Q4_K: 割に合わなくなる所。KL がさらに 2 倍、最頻トークンの一致が 3 ポイント落ちる（Q8_0 → Q5_K は 1.1）のに、
  単発は Q5_K より 2% しか速くならない（11.67 → 11.40 ms、枠 +43）。swe-bench は回していない
- 触る価値がないもの: `attn_q_a`、kv / compressor / indexer の射影、norm は小さく、共有エキスパート・埋め込み・出力
  ヘッドはもう Q5_K / Q6_K / Q4_K

## 設定と起動

設定ファイル（名前は自由。ここでは `strata-dsv4.json`）を Abyss のフォルダに置く:

```json
{
 "exe": "/home/you/llm/apps/Abyss/build/abyss",
 "args": ["--glm-pack", "/home/you/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-Q2_K_XL/pack-dsv4",
          "--max-context", "65536", "--prefill", "auto"],
 "cwd": "/home/you/llm/apps/Abyss",
 "tokenizer": "/home/you/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-Q2_K_XL/pack-dsv4/tokenizer",
 "model_name": "deepseek-v4-flash",
 "sampling": {"temperature": 1.0, "top_p": 0.95},
 "port": 8082,
 "log": "/home/you/llm/apps/Abyss/strata-dsv4.log"
}
```

すべての項目、セットアップがこのファイル（`abyss-<名前>.json`）を置く場所、書き換え方は [SETTINGS.ja.md](SETTINGS.ja.md) にあります。

サーバーを起動する:

```sh
.venv/bin/python serve/server.py --engine strata --config strata-dsv4.json --port 8082
```

読み込みが終わると `ready: http://127.0.0.1:8082/v1` と表示される。起動には 1 分ほどかかる（密な重みを GPU に載せ、
全エキスパートを VRAM と RAM に読み込む。NVMe から 4 GB/s で約 20 秒）。Ctrl+C で止まる。

サーバーのオプション: `--host 0.0.0.0` でほかのマシンからの接続を受け付ける（必ず `--api-key <secret>` も付ける）、
`--open` でブラウザを開く、`--gpu 0` で GPU を選ぶ。

**どのカードで動くか。** GPU の番号は PCI バスの順で、カードを付けたり外したりすると変わる（バス番号の若い USB4 / OCuLink の
カードが先になる）。設定の `"gpu"`（と `--gpu`）には、カードの UUID（1 枚に決まれば先頭だけでよい）も書ける:
`"gpu": ["GPU-88044da7"]`（UUID は `nvidia-smi -L` で表示される。AMD は `rocm-smi --showuniqueid`）。
`build/abyss --list-gpus` は、エンジンから見える全カードの番号・UUID・PCI アドレス・名前を表示する。サーバーは起動のたびに
これで UUID を今の番号に直す（どのカードにもない UUID なら、見つかったカードを示して起動を止める）。エンジンのログには、
使うカードごとに `CUDA0 = NVIDIA GeForce RTX 5090 (UUID GPU-88044da7, PCI 0000:c5:00.0)` の行が出る。セットアップは今のところ番号を書く。

## 使い方

- **ブラウザ:** `http://127.0.0.1:8082/` でチャット、エキスパートの配置と GPU のモニター、設定。
- **OpenAI 互換 API:** ベース URL `http://127.0.0.1:8082/v1`、モデル名は何でもよい。

  ```sh
  curl http://127.0.0.1:8082/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":4000}'
  ```

  回答は `content`、思考は `reasoning_content` に入る。
- **Anthropic 互換 API:** `http://127.0.0.1:8082/v1/messages`（Claude Code なら `ANTHROPIC_BASE_URL=http://127.0.0.1:8082`。全部の設定は `./abyss.sh --connect claude` で表示）。
- **思考:** DeepSeek V4 は指定しなければ考えてから答える。`reasoning_effort`（またはチャットの設定）で変えられる:

  | レベル | DeepSeek に渡るもの |
  | --- | --- |
  | 指定なし | 思考あり |
  | `none` | 思考なし（prompt の末尾が `</think>`） |
  | `low` | 思考あり |
  | `high` | 思考あり + DeepSeek の「Reasoning Effort: Absolute maximum」の指示 |
  | `max` | 思考あり + 「Beyond maximum」の指示 |

  DeepSeek V4.1 1017 は、自分のテンプレートがレベルをそのまま受け取る（v1.3.117）: `low` / `medium` / `high` / `max`
  （テンプレートの effort 50 / 62 / 75 / 100）か、1〜100 の整数。`none` は上と同じく思考なし。ほかのモデルには近いレベルが渡る。

  サーバーは回答に最低 1024 トークン（または `max_tokens` の 4 分の 1）を必ず残す。`max_tokens` が小さい（数百）と、
  思考はほぼすぐに打ち切られる。思考させるときは `max_tokens` を数千にする。
- **ツール呼び出し:** OpenAI の `tools`、Anthropic の `tools` が使える。1 回の応答で複数の呼び出しも可。モデルは
  DeepSeek の DSML 形式で書き、サーバーがそれを `tool_calls` に変換する。過去の呼び出しと `tool` の結果は
  prompt に描画し直す。ツールのスキーマで `boolean`（`string` を含まない）とされた引数は、thinking off のモデルが
  よく書く `True` / `False`（大文字小文字は問わない）も受け付け、JSON の `true` / `false` で返す（どのモデルの形式でも）。
- **メッセージ中の特殊トークンの文字列は文字のまま:** メッセージ、ツールの結果、ツール呼び出しの引数の中にある
  `<|im_end|>`、`</think>`、`<tool_call>`、`<｜deepseek_image｜>`（貼り付けたソースコードやログ）は、制御トークンではなく
  その文字列としてモデルに渡る。トークンになるのはチャットテンプレート自身が書く記号だけ。ただし過去の回答に含まれる
  モデル自身のタグ（`<think>...</think>`、`<tool_call>` の文字で書かれた呼び出し）は、モデルが書いたトークンのまま。
  `/api/tokens` も同じ数え方。
  チャットテンプレートが拒否したリクエストはテンプレートのメッセージ付きの `400`、それ以外のサーバー側の失敗は理由付きの
  `500` を返す（以前はどちらも応答なしで接続が切れていた）。`STRATA_RAW_SPECIALS=1` で以前の encode に戻る。
- **会話の再利用:** 前のリクエストの続き（同じメッセージ + 新しいメッセージ）は、新しいトークンだけを読む。同じプロンプトをもう一度送ると、最後のトークンだけを読む（V4.1：5K と 23K のトークンで、最初のトークンまで 0.04 秒）。
  残すのは直前の会話 1 つだけで、間に別のリクエストが入るか、再起動すると置き換わる。トークンは先頭から一致している必要があり、システムプロンプト・推論レベル・ツールの一覧が違う場合や、リクエストごとに変わるもの（タイムスタンプなど）が入る場合は、プロンプトを読み直す。再利用されたかは `usage.prompt_tokens_details.cached_tokens`（OpenAI）、`cache_read_input_tokens`（Anthropic）、ストリームの `timings.cache_n` で分かる。Ornith は v1.3.65 から再利用する。
  読んでいる途中で止めたプロンプト（client の切断・timeout）は、読んだところまでを残す。1 GPU では chunk の境目で止まり、同じプロンプトをもう一度送るとその続きから読む。分割の pipeline（と V4.1 の長いプロンプトの skip）では、そのプロンプトが続けていた会話を残す。
- **リクエストは 1 つずつ**処理する。ほかは順番待ち。
- **別のプログラムからサーバーを止める**（Abyss Terminal、スクリプト、エンジンが暴走したときに Tailscale 越しのスマホから）：
  JSON の本文を付けて `POST /api/shutdown`。

  ```sh
  curl -X POST http://127.0.0.1:8082/api/shutdown -H 'Content-Type: application/json' -d '{}'
  ```

  処理中のリクエストは次のステップで打ち切る（Ctrl+C のように回答をまとめさせない）。`STRATA_SHUTDOWN_WAIT_S` 秒（15）以内に
  止まらないエンジン（GPU カーネルの中で固まっている等）は強制終了し、そのあとエンジンを終えてサーバーも終わる。
  `{"force": true}` はエンジンをすぐ強制終了する（保持中の会話は保存しない）。止まる前に `202` を返す。
  使える人: 設定に `api_key` があれば、そのキーを送った人。無ければこの PC 上のプログラムだけ（ループバック）で、
  他の PC からは `403`。ブラウザのページからは送れない（JSON 本文と、よその `Origin` が無いことが必要）。
  設定の `"allow_shutdown": false` で無効にできる。**Tailscale:** `"host": "0.0.0.0"`（か PC の Tailscale アドレス）
  なら他の機器はループバックではないので、スマホやノート PC から止めるには `api_key` を設定する。`tailscale serve`
  （やこの PC 上のリバースプロキシ）の後ろでは全員がループバックに見えるので、そこでも `api_key` を設定する
  （しないと tailnet の誰でも止められる）。
- **Host の検査（DNS rebinding 対策）。** `Host` がこの PC のものでない DNS 名のリクエストには `403` を返す。名前をこの PC に
  向け直した別のサイトのページから API を使わせないため。通るもの: `localhost`、IP アドレスすべて（`127.0.0.1`、
  `0.0.0.0` で待つときの PC の LAN / Tailscale のアドレス）、PC のホスト名（`.local`、`.lan`、`.home`、`.home.arpa`、
  `.localdomain` 付きも）、`STRATA_ALLOWED_HOSTS` の名前。ほかの DNS 名（MagicDNS、リバースプロキシの公開名）で開くときはそこに足す。
- **`/metrics` がモニター向けに返すもの**（Web アプリの Monitor、Abyss Terminal）: 量子化付きのモデル名
  （`engine.display_name`、`engine.quant`、`engine.config`、`engine.backend`）、`hardware.gpus` に全カードとその
  `role`（`main`、`split`、`helper`、`igpu` = iGPU レーンの Radeon、共有メモリ）と `source`（答えた読み取り方法:
  `nvml`、`nvidia-smi`、`sysfs`、`gpu_metrics`、`amd-smi`、`rocm-smi`、`pdh`）、クロック、ジャンクション/メモリ温度、
  スロットル理由。AMD の PCIe リンクはルートポートまでで一番狭いリンクで、`--bench` と同じ（OCuLink の R9700 は
  カード内の x16 ではなく Gen4 x4）。RDNA 3/4 には PCIe 転送量のカウンタが無いので `pcie_rx_mb` は空。モデルと
  `STRATA_GLM_MIRROR` のドライブ毎の MB/s（`hardware.drives`）、スワップ・ページキャッシュ・メモリ圧（Linux PSI）、
  CPU のコア毎の負荷・クロック・クラスタ、温度、電力、命令セット（`cpu_*`）、リクエスト毎と `totals` のドラフト
  受理数/提示数。読めない値は `null`（`--` と表示）で、0 にはしない。CPU の電力は RAPL から読むが、多くの Linux
  ディストリビューションでは root しか読めない: `sudo chmod o+r /sys/class/powercap/intel-rapl:0/energy_uj`
  （次の起動まで）で出る。AMD の APU は自身の電力テーブルで代わりに出す。

### JSON の回答（`response_format`）

`response_format` に `{"type": "json_schema", ...}` を渡すと、スキーマがプロンプトに入ります。テンプレートに専用の場所があれば
そこ（NemoChonk、Muse-Glimmer）、なければシステムメッセージの末尾です。モデルに頼むだけで、出力を強制はしません。大事な用途では回答を確認してください。
`{"type": "json_object"}` は回答の中の JSON だけを返します。JSON がほしいことはプロンプトに書いてください。

### 回答の言語をそろえる（`lang`）

日本語で聞いたのに、回答に中国語の単語が混ざることがあります（「误って」「这样的」など）。そのトークンがいちばん確率の高い候補だった、というだけのことです。リクエスト（`/v1/chat/completions` か `/v1/messages`）に `"lang": "<プロファイル>"` を付けると、そのプロファイルが許さない文字体系で書かれたトークンを、サンプラーの段階で禁止します。禁止したトークンは、通常の1トークンでも、サンプリングでも、下書き（MTP、DSpark、n-gram のウィンドウ）でも選ばれません。重みは変えません。`lang` を付けなければ、出力はこれまでとビット単位で同じです。

| プロファイル | 回答に使ってよいもの |
|---|---|
| `ja-en` | ラテン文字、かな、JIS X 0213 にある漢字（日本語の漢字）、ギリシャ文字 |
| `ja-en-strict` | `ja-en` から、日本語と共通の漢字で書く中国語の機能語 38 個（就是、但是、什么、没有、可以、吧、呢 など。`tools/token_classes.py` の `ZH_WORDS`）のトークンを、丸ごと 1 トークンのものだけ除いたもの |
| `zh-en` | ラテン文字、すべての漢字、ギリシャ文字（かな・ハングルは不可） |
| `ko-en` | ラテン文字、ハングル、ギリシャ文字（漢字・かなは不可） |
| `en` | ラテン文字とギリシャ文字だけ |
| `zh-Hans-en`, `zh-Hant-en` | 試験的：`zh-en` から Big5 だけ / GB2312 だけにある漢字を除いたもの |

数字、句読点、記号、空白、絵文字、コードは、どのプロファイルでも使えます。特殊トークン（`<think>`、`<tool_call>`、ターンの終わり）は禁止しません。`"lang": "off"` で、サーバーの既定をそのリクエストだけ外せます。

- **既定では回答だけ。** 思考はそのままにします（別の言語で考えて、回答はこちらの言語で書くモデルもあります）。`"lang_think": true` で思考にも同じ制限をかけます。
- **サーバーの既定：** 設定ファイルの `env` かシェルで `STRATA_LANG=ja-en`（と `STRATA_LANG_THINK=1`）を指定すると、指定のないリクエストすべてにかかります。
- **`logit_bias`**（OpenAI 形式：`{"<トークンID>": -100..100}`、-100 で禁止）にも対応します。出力全体にかかります。
- **DeepSeek V4 0731 と日本語：** V4 0731 は、日本語で聞いても中国語で答えることがあります（元のモデルでも起きます）。プロファイルでは止まりません（日本語と共通の漢字だけで中国語を書きます）が、システムプロンプト 1 行で止まります。そこでサーバーは、システムメッセージがなく、最後のユーザーのメッセージに仮名があるリクエストに、システムメッセージ `日本語で答えてください。` を足します（V4 0731 だけ。V4.1 は対象外）。日本語 8 問 × seed 6 つ（48 回答、温度 0.6）で、中国語になった回数は、元のモデル（UD-Q8_K_XL）が 14 → 1、2 ビットのファイルが 16 → 1 でした。`ja-en` だけでは 12 / 48 です。`STRATA_JA_SYSPROMPT=0` で止められます。自分のシステムメッセージがあるリクエストはそのままです。
- **副作用の測定：** 手元にある正しい日本語の文章 1.3 MB（約 20 万トークン）で、`ja-en` が禁止トークンを必要としたのは 2 回だけでした（キリル文字・アラビア文字を使った顔文字 2 つ）。両性具有のような日本語の単語は影響を受けません。JIS X 0213 の漢字は 1 つも禁止しないからです。トークナイザーごとの分類表は `data/token_classes/` にあり、`tools/token_classes.py` で作ります（自分の文章で副作用を測る `side-effects` もあります）。`ja-en-strict` も、同じ日本語の文章（Qwen の語彙で 66.7 万トークン）で増える禁止はありませんでした（どちらも 15 回。すべて中国語の引用か顔文字）。
- **Qwen4-35B-A3B で測った結果**（unsloth UD-Q4_K_XL、RTX 5090、`bench/tokenban` の日本語 40 問、思考なし、640 トークン、greedy と、温度 0.8 / top_p 0.95 のサンプリング 2 周）：JIS 外の漢字かハングルが入った回答は、off で greedy 16 / 40、サンプリング 50 / 80。`ja-en` で 0 / 40 と 0 / 80（1 回答に中国語の機能語が 1 つ残る）、`ja-en-strict` で 0 / 40 と 0 / 80。日本語の事実 12 / 12、math 50 / 50、code 30 / 30、生成の速さ（238 → 237 tok/s）は変わりません。禁止しないトークンの確率は変えないので、KL も増えません。限界は 2 つ：トークナイザーが 2 つのバイト片で書く字は出ることがあります（嗳気の「嗳」。ファイルによって 40〜80 回答に 1 回）。日本語と共通の 1 文字ずつに分かれた中国語の単語は禁止しません。同じ目的で出力層を書き換えた GGUF も公開されていますが、プロファイルは重みを変えません。
- **`ja-auto`**（v1.3.261）：日本語のリクエストには `ja-en`、ほかの文字を求めるリクエストには何もかけません。システムプロンプトか最後のユーザーのメッセージに仮名があるか、日本語を求めていれば日本語のリクエストです。「韓国語に翻訳して」「中国語（簡体字）で」「中国語の例文」「原文で」「into Korean」、IPA のように求めているか、韓国語を引用していれば、ほかの文字を求めていると見ます。言語名が出てくるだけ（貼り付けた記事の「簡体字中国語: 万里长城」など）は数えません。`ja-en` だけだと、「次の文を韓国語に翻訳してください」の韓国語まで禁止してしまいます。`STRATA_LANG=ja-auto` でサーバーの既定にでき、setup は Qwen4-35B-A3B-ja-clean（後述）の設定に書きます。skillbridge の開発用の日本語 300 問では 19 問が禁止なしになります（どれも韓国語・中国語の引用か IPA を求める問い）。韓国語・中国語・英語を求める 27 問は、27 問とも求めた文字で答えました。測定：skillbridge の開発用の日本語 300 問（同社の設定と採点、unsloth の UD-Q4_K_XL、RTX 5090）で、簡体字が入った回答は 44.0% → 1.0%、ほかの文字のどれかが入った回答は 47.3% → 2.0%。残りの多くは、中国についての回答で使う、JIS X 0213 にもある漢字です（採点は中国語として数えます）。かなと英語がつながる混ざり方（`インtranet`、17.3% → 20.0%）は `ja-auto` では止まりません。Qwen4-35B-A3B-ja-clean（後述）では止まります。
- **PDF から貼った文章の部首**（v1.3.261）：PDF からコピーした文章には、漢字の代わりに康熙部首・CJK 部首補助の文字（U+2F00〜U+2FDF、U+2E80〜U+2EFF。「手」の代わりの「⼿」、「大」の代わりの「⼤」など）が入っていることがよくあります。見た目は同じでも別の文字で、トークナイザーは 1 文字を 3 つのバイト片で書くため、モデルには文字化けとして届きます。サーバーは、Unicode の EquivalentUnifiedIdeograph.txt が漢字と対応づけている 328 文字を、テンプレートに入れる前のメッセージの文章で元の漢字に戻します（`serve/radicals.py`。ほかの正規化はしません。全角英字、①、半角カナはそのまま）。`STRATA_FOLD_RADICALS=0` で止められます。

### Abyss Terminal（`./abyss.sh --terminal`）

サーバー（この PC のものでも別の PC のものでも）を見るターミナル UI。開いても閉じてもモデルは止まらない。

```sh
./abyss.sh --terminal                       # 動いているサーバー、無ければ最後に使った設定（Enter で起動）
./abyss.sh --terminal --config abyss-dsv41-iq2xxs-r9700l.json
ABYSS_API_KEY=... ./abyss.sh --terminal --url http://192.168.1.20:8082 --key-env ABYSS_API_KEY   # 別の PC
./abyss.sh --terminal --plain               # Textual 無し: 1 秒毎に書き直すプレーン表示（古い Windows のコンソール）
./abyss.sh --terminal --once                # 1 回読んで表示、--json は JSON で（issue 報告用）
./abyss.sh --terminal --demo r9700          # 記録した値でサーバー無しに表示（r9700, lowspec, split, multi4, multi8,
                                            #   multi10, loading, starting, down）
./abyss.sh --terminal --layout devices      # Overview をデバイス毎のパネルで（3 枚以上のカードでは既定）
```

Windows は `START-ABYSS.bat --terminal`（オプションは同じ）。abyss.sh を使わない場合は `python tools/abyss_terminal.py ...`。
画面は Textual で、初回に `third_party/wheels` から `.venv` へ入る（ダウンロードはしない）。

- **ビュー**（`1`-`8`、`←` `→`）: **Overview** - decode と prompt の tok/s を大きく（動作中はライブ、待機中は前の
  リクエストの値とラベルで区別）、1 トークンの時間の行き先を 1 本のバーで（SSD 待ち / GPU、CPU・iGPU レーンは並行
  なので別線で示し足さない）、`--bench` と同じ判定と助言（同じコード `tools/bench_rules.py`）、一番忙しいカード、
  VRAM、一番熱いカード（ジャンクション温度も）、電力、作業中の PCIe リンク、CPU、ディスク（`STRATA_GLM_MIRROR` の
  SSD 毎）、コンテキスト、VRAM のエキスパート、RAM tier、スワップとメモリ圧込みのシステム RAM、ドラフタ受理率、
  全カード（main / split / helper / iGPU レーン）、最近のリクエスト。**Speed** - 内訳と判定の根拠、ドライブ毎の SSD
  読み出しと待ち、ミラーの分担、レーン、ドラフタ、最後の `--bench` と今の比較。**Memory** - エキスパートの居場所、
  KV、RAM、「何が遅くしているか」。**Requests** - 保持中の全リクエスト（`↑` `↓`: Terminal を開いてから答えたものは
  エンジンの 1 トークン内訳も）。**Hardware** - カード毎のクロック、edge / junction / メモリ温度、スロットル理由、
  PCIe、CPU のコア・クラスタ毎、ドライブ。**Logs** - 色分けしたエンジンログ（`/` で絞り込み）。**Connect** - API の
  アドレスと疎通確認（`h`）。**Models** - インストール済みの設定: `Enter` で起動（動いているサーバーは先に止める）、
  `s` で停止、`B` で `--bench`（出力は Logs）、`y` でベンチ要約行をコピー。
- **Overview の 2 つのレイアウト**（`l` で切替、`--layout speed|devices`。選んだものは `~/.config/abyss/terminal.json`、
  Windows は `%APPDATA%\abyss\terminal.json` に覚える）: **Speed** - 上の大きな数字、1 トークンの時間、タイル。
  **Devices** - 小さな速度の帯の下に、GPU（main / split / helper / iGPU レーン）、CPU、ドライブを 1 台ずつのパネルで
  折り返して並べる（10 枚まで収まる）。まだ選んでいなければ、カード 3 枚以上の設定は Devices で開く。フッタに今の
  レイアウト名が出る。
- **複数の GPU**（2-10 枚、世代の混在も）: カード毎に役割、負荷、VRAM、レイヤ分割で受け持つレイヤとエキスパート
  プール（`L0-13`、この PC のエンジンログから）、温度、そのカード自身の上限に対する電力、そのカード自身の最大に対する
  PCIe リンク、1 トークンの時間の分担（エンジンの STAT 行から。v1.3.80）。一番忙しいカードに ★、作業中にリンクが落ちたカードや
  他の半分未満のリンク（x1 ライザー、Gen2/Gen3 x4）のカードはピンクでバナーにも出る。ドライブは何台でも MB/s と
  エキスパート読み出しの分担を出す。80x24 ではカードを 1 行に要約（一番忙しい / VRAM / 一番熱い / 一番遅いリンク）し、
  要るカードだけ並べる。
- **デタッチ:** Terminal が起動したサーバーは別セッションで動く（`abyss.py --config <設定> --plain` を
  `ABYSS_NO_BROWSER=1` で、ブラウザは開かない。出力は `<設定>.server.log`、PID は `<設定>.pid`）。終了時に「提供を続ける / 止める」を聞く。既に動いていたサーバーには
  触らない。停止は `POST /api/shutdown`、使えなければサーバーのプロセスグループへ Ctrl+C、60 秒で強制終了。次の
  `--terminal` でまた繋がる。
- **ヘッダ**は必ず量子化付きでモデルを示し（例 *DeepSeek V4.1 Flash 1017 UD-IQ2_XXS*）、答えが変わる設定をバッジで
  出す（`UNCENSOR`、`TAIL SKIP n`、`DEFER`、`ABL`。`MTP`、`MIRROR`、`HELPER`）。状態: 接続中、ロード中（エンジンログ
  からの warm-up 進捗）、待機、プロンプト読込、生成中、待ち行列、リロード、エラー、STALE（最後の値を保持）、切断
  （間隔を空けて再試行）、認証が必要、Abyss ではない、停止。
- **1 トークンの時間をライブで（1.3.80 以降のエンジン）:** エンジンの STAT 行（8 トークン毎）に SSD 待ち、レーンの
  エキスパート数と busy ms、ミス、tail skip、ミラーのドライブ毎 MB、ドラフタの受理 / 提示 / 検証ステップ数、直近
  約 64 トークンの窓が乗る。回答を書いている間は Token time タイルと Speed ビューがその窓を出し（`live · last ~64
  tokens`）、`--bench` と同じ判定がそれに追従する。待機中は最後の回答の最終値（`last answer · engine STAT`）、古い
  エンジンでは回答毎のエンジンログ（`engine log`）。Speed ビューにはレーンの推定帯域（1 トークンのエキスパート数 ×
  1 エキスパートの MiB ÷ busy ms）、エンジンが数えたミラーの分担、ドラフタのライブ受理率と 1 検証ステップ当たりの
  トークン数が加わり、プロンプト読込中は prompt タイルに再利用トークン数とここまでの SSD 待ちが出る。ヘッダのバッジ
  （`TAIL SKIP`、`DEFER`、`MIRROR`、`HELPER`、ドラフタ）はエンジンの INFO 行から取るので、リモートでも出る。
- **起動中のサーバー（1.3.80 以降）:** エンジンを起動する前にポートを開くので、`/health` が `status: "loading"` と
  段階・warm-up の % と GB・経過秒を返す。Terminal は別の PC からでもこの PC と同じように進捗を出す。v1.3.81 から、
  この応答は 503 と `Retry-After: 5` になる（200 を「準備できた」と読むクライアント、たとえば llama-swap の health check も
  エンジンを待つ）。準備ができたら 200。他のリクエストも準備できるまで 503 + Retry-After。コンテキスト変更のリロード中も同じ進捗が `reloading` の下に出る。
- **`--` は「報告されていない」**で、0 ではない。まだエンジンのカウンタ待ちなのは、ヘルパーカードのトークン時間の
  分担（E6、CUDA 2 枚が要る）。
- **リモート:** 読み取りのみ（この PC の設定ファイルを読む Models は出ない）。キーは `--key-env` で指定した環境変数
  から読み、保存しない。別の PC へ平文の `http://` で送ると読まれうる - Tailscale か SSH トンネル
  （`ssh -L 8082:127.0.0.1:8082 host` の後 `--url http://127.0.0.1:8082`）を使う。1.3.80 以降のサーバーはエンジン
  ログの末尾を `GET /api/log?since=<offset>&max=<bytes>` で送る（キーが要る。API キーの値は伏せる）ので、Logs と
  リクエスト毎の内訳もリモートで出る。古いサーバーでは Logs にその旨のヒントが出る。
- **キー:** `l` Overview のレイアウト、`r` すぐ再取得、`space` 表示を止める、`t` テーマ（dark / light / mono。`NO_COLOR` なら mono で始まる）、
  `L` 温度の CSV を 2 秒毎に `bench/thermal/` へ記録、`b` web アプリを開く、`c` API アドレスをコピー（OSC 52）、
  `?` ヘルプ、`q` / Ctrl+C で終了。80x24 で崩れず（箱を詰め、ビューはスクロール）、110 桁以上で表示が増える。

### Strata-tools の strata.sh を使う場合

`strata.sh`（start / stop / log）を使うなら、Abyss のフォルダに起動スクリプトと設定を `run-<名前>.sh`,
`strata-<名前>.json` の名前で置いて、`STRATA_DIR=~/llm/apps/Abyss ./strata.sh start <名前>` で起動する。
起動スクリプトの中身は上の起動コマンド（`exec .venv/bin/python serve/server.py --engine strata "--config" "<設定>" "--port" "8082" "$@"`）。

### コーディングツール: Claude Code と OpenCode（`--connect`）

`./abyss.sh --connect <ツール>` は、いま動いているサーバー（`GET /v1/models` のモデル名とコンテキスト）と、その起動設定
（アドレス、API キー）を読んで、そのツール用の設定を表示する。`--write` を付けない限り何も書き込まない。

```sh
./abyss.sh --connect claude              # Claude Code を起動するときの環境変数
./abyss.sh --connect claude --write      # 設定ファイルの横に run-claude-<設定名>.sh を書く（書く前に確認）
./abyss.sh --connect claude --check      # Claude Code と同じ形でプロンプト 1 回 + ツール呼び出し 1 回を試す
./abyss.sh --connect opencode            # opencode.json に入れる provider のブロック
./abyss.sh --connect opencode --write    # ~/.config/opencode/opencode.json に provider "abyss" を追加（バックアップを残す）
./abyss.sh --connect opencode --check    # 同じ確認を OpenAI 形式で
ABYSS_KEY=... ./abyss.sh --connect claude --url http://192.168.1.20:8082 --key-env ABYSS_KEY   # 別の PC のサーバー
```

- **Claude Code:** ランチャーは `ANTHROPIC_BASE_URL`、全モデル枠（`ANTHROPIC_MODEL`、Opus / Sonnet / Haiku の既定、
  `CLAUDE_CODE_SUBAGENT_MODEL`）をサーバーのモデルに、`CLAUDE_CODE_MAX_CONTEXT_TOKENS` をサーバーのコンテキストに
  （知らないモデルだと Claude Code は 200K とみなし、要約が遅れる）、`CLAUDE_CODE_MAX_OUTPUT_TOKENS`（コンテキストの 1/4、
  最大 32K）、`CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`、`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` を、その起動の間だけ
  設定する。`~/.claude/settings.json` は変えない。キーは `$ABYSS_API_KEY` から `ANTHROPIC_AUTH_TOKEN`（Bearer）で送る。
  `ANTHROPIC_API_KEY` は Claude Code が使うかどうか聞いてくるので外す。`~/.claude/settings.json` の `env` に
  `ANTHROPIC_*` があるとそちらが優先されるので、消しておく。Claude Code 自身のプロンプトが約 20K トークンあるため、
  サーバーのコンテキストは 32K 以上（64K 以上なら余裕がある）で設定する。モデル名が `claude-` で始まると Claude の
  モデルと見なされるので、設定の `model_name` を別の名前にする。
  Claude Code のサブエージェントはメインスレッドとは別の会話として動く。エンジンは片方が動く間もう片方を退避して、
  戻ってきたら復元する（`STRATA_GLM_SLOTS`）ので、戻るときは新しい部分だけを読む（Qwen3.8、3 万トークンで 11 秒 → 0.2 秒）。
- **OpenCode:** provider `abyss`（`@ai-sdk/openai-compatible`、ベース URL `.../v1`、`limit.context` = サーバーの
  コンテキスト、キーは `{env:ABYSS_API_KEY}`）。既定のモデルがあればそのまま残すので、`/models` で `abyss/<モデル>` を
  選ぶ。コメント入りの設定（JSONC）は書き換えないので、表示されたブロックを手で貼る。
- **コーディング・エージェントには温度 0 も選べる（任意）。** 設定の既定はモデルカードのサンプリングのまま（例: Qwen3.8 は
  temperature 1.0、top_p 0.95、top_k 20）。コーディングやエージェントの作業では、`abyss-<名前>.json` に `"sampling":
  {"temperature": 0.0, "top_p": 1.0, "top_k": 1}` と書けます。いつも一番確率の高いトークンを選ぶので、ドラフターの下書きが
  当たりやすくなります。RTX 4090 の Qwen3.8-Flash-Next で、下書きの採用率が 76 → 86%、長いコーディングのプロンプトが約 20% 速く
  なりました（[#39](https://github.com/zephel01/Abyss/issues/39)）。自由な文章では同じ言い回しを繰り返すことがあるので、会話や
  文章書きには既定のままがおすすめです。リクエストの `temperature` は設定より優先されます。
- キーはファイルに書かない。Claude Code 2.1.316 と RTX 5090 1 枚の Qwen3.8-35B-A3B-Distill で、ファイルを書くツール呼び出しまで確認した。

## 複数の GPU

NVIDIA の GPU が 2 枚以上あれば、層を分けて載せられる（layer split）。各 GPU は自分の層のエキスパートだけを VRAM に置く。
2 枚目の VRAM の分だけ、VRAM に載るエキスパートが増える。

- **セットアップ:** `./setup-deepseek.sh --gpus 0,1` または `--gpus all`。設定に `"gpu": [0, 1]` が入り、サーバーが
  `--layer-split auto` を付けて起動する。世代の違う GPU（例: RTX 5090 + RTX 3090）は、両方のアーキテクチャ
  （`86;120a`）でビルドする。
- **`auto` の選び方（v1.3.25）:** すべての境目と「各カード 1 枚だけ」を、予測した decode 時間で比べる（各カードの読む
  バイト ÷ メモリ帯域、CPU / iGPU レーンが隠しきれないミスの分、境目 1 つごとの固定コスト。RTX 5090 + RTX 3090 で
  合わせた係数で、実測 10.9〜18.1 ms との差は 0.35 ms 以内）。1 枚のほうが速ければ 1 枚で動かす。decode の 1 トークンは
  part を順番に通るので、遅い 2 枚目の層は、増えた VRAM で減るミスより高くつくことがある。RTX 5090 + RTX 3090（どちらも
  PCIe Gen4 x4）では 5090 だけで 94〜95 tok/s（以前選んでいた 26 / 17 の分割は 84 tok/s、最良の分割 33 / 10 でも
  88 tok/s）。`STRATA_GLM_SPLIT_KEEP=1` で分割を続ける（長い文脈や prompt 用の VRAM が欲しいとき）。
  `STRATA_GLM_SPLIT_LOG=1` で予測をすべて出す。
- **境目を手で決める:** 設定の `"layer_split": "22"`（2 枚目が担当する最初の層）。
- **iGPU レーン:** 分けたときも使える。各 GPU の RAM 層を 1 つの iGPU が順番に計算する。
- **確認済みの範囲:** 1 枚の GPU の上で 2 つに分けた形（`STRATA_GLM_SPLIT_SAME=1 STRATA_GLM_SPLIT=22
  STRATA_GLM_DEVS=0,0`、試験用）で、prompt と decode の結果が分けない場合と一致すること（KL がぶれの範囲内）。
  RTX 5090（PCIe Gen4 x4）+ RTX 3090（USB4 ケース、約 3.8 GB/s）を 27 / 16 層に分けた実測は、iGPU レーンありで
  prompt 8K / 32K が 1,506 / 1,985 tok/s、decode が 54.9 / 56.7 tok/s（RTX 5090 1 枚 + iGPU: 1,683 / 2,876 と
  58.5 / 65.9）。2 枚目で VRAM の当たり率は 82 → 91% に上がるが、カード間の受け渡しと遅いリンクのコストのほうが
  大きかった。PCIe に直接挿した速い 2 枚目ではまだ測っていない。
- **投機デコード**（v1.3.26）: 検証窓を part ごとに順に通し、各 part の列を 1 トークンのときと同じように次の part に
  渡す。RTX 5090 + RTX 3090 を 33 / 10 に分けて 87〜90 tok/s（なしで約 80〜88）、候補の採用率は 1 枚のときと同じ
  （コードで 57%）。
- **prestage**（v1.3.27）: 各 part が、次の層で使いそうな RAM 層のエキスパートを mixer の間に VRAM へ送る（1 枚の
  ときと同じ）。分割では chunk の大きさを先に決め（最大 8192）、残った分を prestage に使う。RTX 5090 + RTX 3090 の
  33 / 10 分割で、32K の prompt が 2,177〜2,186 → 2,274〜2,350 tok/s、8K はほぼ同じ。`STRATA_GLM_PRESTAGE=0` でオフ。
- **Qwen3.8-Flash-Next（qwen4exp、v1.3.109 から）:** 分割したまま、トークン、prompt、検証窓が動く。MTP ドラフター（`STRATA_Q4X_MTP`）は
  最後の part に置く（最後の残差と head を使うため。その part も token_embd の pinned コピーを持ち、RAM を 497 MB 多く
  使う）。最初の境目は層 2 以降（層ごとの埋め込みは最初の part が足す）。`auto` は、文脈ぶんの delta-net の状態、K / V
  キャッシュ、QSA の鍵と、最後の part のドラフターを数える。RTX 5090 1 枚を 2 つに見立てて確認した（M16b 版、層 24 で
  分割）: KL は分けない場合と同じ、実用テストも同じ、候補の採用率 84.7%（分けない場合 83.2%）。本物の 16 GB + 16 GB の
  GeForce 2 枚（#35）では、層 32 で分けると長いリクエストで 22% 速かったが、そこでも `auto` は 1 枚目だけを選ぶ（この数字で
  コストのモデルを合わせ直す予定）。それまでは `--layer-split 32` を手で指定する。v1.3.110 から、手で決めた分割はモデル
  自身の層の数で確かめる（それまでは、48 層のモデルで `--layer-split 46` が断られていた）。`auto` が 1 枚で動かすときは、
  そのカード自身の `STRATA_GLM_VRAM_GB_PARTS` の値を使う。2 枚で動かした方の報告を歓迎する（ベンチの issue フォーム）。分割中は会話の使い回し
  （スナップショット）がオフになる。
- **境目での受け渡し**（試験用）: `STRATA_GLM_HOP=host`（既定。pinned のホストバッファ）、`peer`（デバイスからデバイスへ。
  peer アクセスのないカードは host になる）、`sock`（バイト列。別のプロセスや別の PC へのつなぎと同じ形）。RTX 5090 1 枚を
  2 つに見立てると、3 つとも KL は同じで、44.6〜46.1 tok/s。
- **part ごとの VRAM の上限**（試験用）: `STRATA_GLM_VRAM_GB_PARTS=14,14` で、part の順に、それぞれの
  `STRATA_GLM_VRAM_GB` を決める。`auto` も同じ上限で見積もる。
- AMD の GPU は下の「AMD の GPU」を参照。
- **V100（sm_70）:** CUDA 13 は V100 向けにコンパイルできないので、CUDA 12（12.9）を入れて
  `./setup-deepseek.sh --nvcc /usr/local/cuda-12.9/bin/nvcc` でビルドする（CUDA 12.9 は RTX 50 の `120a` も作れる）。
  sm_70 でのビルドは通ることを確かめた。V100 の実機ではまだ動かしていない。tensor core を使う新しいカーネル
  （indexer、prompt の attention）は sm_80 以上が条件で、V100 では従来のカーネルを使う。

## AMD の GPU（HIP、試験的）

AMD の Radeon でも動く。対象は RX 7900 XT / XTX（gfx1100）、RX 9070 / AI PRO R9700（gfx1201）、Ryzen AI Max の
Radeon 8060S（gfx1151）。

- **セットアップ:** `./setup-deepseek.sh --backend hip`（NVIDIA の GPU がなければ自動で HIP を選ぶ）。Linux では
  `/opt/rocm`（または `/opt/rocm/core-10.0`）の ROCm 10 を使う。HIP 7.14 以降が要り、ROCm 7.0〜7.2 では止まる。この
  2 つはいまのドライバと組み合わせると失敗するため（issue #1、#8。`ABYSS_OLD_ROCM=1` でそれでもビルドできる）。
  エンジンは `build-hip/abyss` にビルドされ、設定に `"backend": "hip"` が入る。別の ROCm に切り替えたら、
  `ROCM_PATH` を付けてもう一度実行する。その ROCm でエンジンを最初からビルドし直す（v1.3.44）。Windows で
  Visual Studio の MSVC が 14.50 以降なら、セットアップが ROCm SDK の `__clang_hip_runtime_wrapper.h` の include を
  1 行移す（「'isgreater' cannot overload」への LLVM の修正。issue #43。元は `.abyss-orig` として残る）。
  `ABYSS_NO_ROCM_HEADER_FIX=1` で SDK に手を付けない。
- **ドライバと ROCm:** 入れ方は [docs/amd/README.ja.md](amd/README.ja.md) にまとめた（amdgpu、ROCm 10 の
  アーキテクチャ別のパッケージ、`HSA_OVERRIDE_GFX_VERSION` を設定してはいけない理由）。動作確認とトラブル対応も
  そこにある。R9700 では `amdrocm10.0-gfx1201` が要る。
- **確認済みの範囲:** Radeon 8060S（gfx1151）単体と、AI PRO R9700（gfx1201）で 8060S を iGPU レーンにした構成。
  R9700 では DeepSeek V4 が swe-bench の問題で 36〜42 tok/s（v1.3.39）、51.7 tok/s（v1.3.41。レーンなしで 49.6）、
  1 トークンずつで 52 tok/s（v1.3.40。レーンなしは v1.3.41 で 46）で、CUDA 版との KL はぶれの範囲内（0.005〜0.006）
  だった。DSpark のドラフトモデル（v1.3.43）を使うと、同じ swe-bench の問題がレーンなしで 61.9 tok/s、レーンありで
  67.3 tok/s（[DSpark のドラフトモデル](#dspark-のドラフトモデルdeepseek-v4-flash)）。
- **ROCm の HW キュー:** `GPU_MAX_HW_QUEUES` は 2 のままにする（セットアップが書く）。R9700 向けの手順にある 1 では、
  prompt が 3 分の 1 ほど遅くなる（[docs/amd](amd/README.ja.md#3-環境変数)）。
- **Ryzen AI Max に単体の Radeon をつないだ場合:** NVIDIA のカードのときと同じく、iGPU が RAM 層のエキスパートを
  計算する（R9700 で生成 +12〜46%）。設定の `"gpu_pci"` があれば、HIP の番号が変わっても同じカードを使う。
- **R9700 での Qwen4-35B-A3B**（v1.3.254）: decode は AMD 専用の経路を通る（`STRATA_HIP_PATH`。起動の数を減らし幅を広げる。
  トークンは同じ。drafter なしで約 84 → 約 94 tok/s）。RAM に置く n-gram 表は GPU に登録せず `mlock` で固定する（登録すると、
  実行のおよそ 3 回に 1 回 GPU が数秒止まった）。DFlash 2 の drafter が読み込める（アテンションを 64 行ずつにして RDNA の
  LDS 64 KB に収めた）。どの drafter でも答えは drafter なしと同じ（Qwen4 は `STRATA_Q4X_VERIFY_EXACT` がオン。
  Qwen3.8-Flash-Next は HIP ではオフのまま）。
- **v1.3.255:** Qwen4-35B-A3B の 1 トークンずつの経路を HIP graph で流す（`STRATA_HIP_GRAPH`。検証窓の
  `STRATA_GLM_GRAPH` も HIP で既定オン）。HIP では MTP の下書きは 2 個、DFlash 2 は最大 3 個（`STRATA_Q35_MTP_K`、
  `STRATA_Q4X_DFLASH_N`）。どの drafter でも +5〜8%、トークンは同じ。GLM / DeepSeek / Qwen3.8 の RAM 層はヒュージページに
  して GPU に登録する（`STRATA_GLM_HIP_TIER_THP` / `_COLLAPSE`）。ページキャッシュが圧迫されたときの数秒の停止がなくなる。
  読み込みは長くなる（60 GB の層でまとめるのに 3〜65 秒）。
- **速くなる部分:** indexer のスコア計算と prompt の attention は RDNA の WMMA を使う（gfx11 / gfx12）。
  `STRATA_DS4_IDX=1` で indexer を、`STRATA_DS4_ATTN=1` で attention を従来のカーネルに戻せる。
- **制限:** NVIDIA との組み合わせ（1 つのプロセスで CUDA と HIP の両方）には対応していない。

### この PC を測る（`./abyss.sh --bench`）

`./abyss.sh --bench`（Abyss を止めて実行、数分）は、入っているモデルをどの PC でも同じ方法で測ります。3 つの質問での生成速度、2k / 8k トークンのプロンプトを読む速度に加えて、1 トークンの時間がどこで使われているか（SSD 待ち、CPU / iGPU レーン、PCIe での転送、GPU）、一番ありそうなボトルネックと速くする方法、同じモデルの正常な実行と比べた品質チェック（`bench/ref`）を出します。`--deep` は GPU の稼働率と、PCIe / レーンの分担率の振り分けを足します。`--full` は回答を繰り返し、32k トークンのプロンプトも測ります。結果は `abyss-bench.txt` に書き出すので、issue に貼ってください。各行の意味は [BENCH.ja.md](BENCH.ja.md) にあります。

### この PC に合わせてレーンを調整する（`./abyss.sh --calibrate`）

セットアップのあとに一度実行してください（Abyss を止めて、約 10〜15 分。最初にモデルを読み込みます）。RAM の枠にある
エキスパートを CPU のレーンと PCIe にどう分けるか、CPU のスレッド数をいくつか試して生成の速さを測り、エンジンの既定より
3% 以上速い設定を残します（設定の `env` の `STRATA_GLM_PCIE_SHARE`、`STRATA_GLM_CPU_LANE` と、
`~/.config/project-maya/calibration.json`。もう一度セットアップしても残ります）。一番よい分け方は PC によって違います:
RTX 4090 + RAM 96 GB の Qwen3.8-Flash-Next UD-Q4_K_XL では、割合が 0.08 → 0.10 になり、生成が 50.2 → 56.5 tok/s（+12%、
[#39](https://github.com/zephel01/Abyss/issues/39)）。GPU を替えた、RAM を増やした、モデルを替えた、設定を書き直す
セットアップをした、というときはもう一度実行してください。

### モデルが正しく動くか確かめる（`./abyss.sh --check`）

`./abyss.sh --check`（v1.3.112。Abyss を止めて実行、15〜30 分。`--quick` は 5 分ほど、`--long` はコンテキストが許す一番大きなプロンプトまで）は、入っているモデルを実際の使い方で動かし、落ちないか、答えが正しいかを確かめます。ドラフターあり・なしの答え、日本語、テストで動かす小さなコーディング課題、ツール呼び出し、8K / 24K / 32K からコンテキストの上限近くまでの長いプロンプト（埋め込んだ答えを探す）、11 回のやりとりの会話です。結果は `abyss-check.txt` に書き出します（ホスト名・ユーザー名・フォルダのパスは消し、どこにも送りません）。この PC、モデル、「この PC で何が速さを止めているか」（GPU、CPU レーン、PCIe、RAM、SSD、VRAM のどれが 1 トークンを遅らせているかの見積もり）が入ります。[バグ報告](https://github.com/zephel01/Abyss/issues/new?template=bug.md)に添えてください（`--report` にも入ります）。終了コードが 1 になるのは、失敗したステップがあるときだけです。セットアップの前、または `--setup` / `--gpu` / `--gpus` を付けたときは、これまでどおり PC だけを調べます。Windows は `START-ABYSS.bat --check`。各ステップの中身は [BENCH.ja.md](BENCH.ja.md) にあります。


### 日本の金融の規則どおりに答えるか（`./abyss.sh --check --finance`）

`./abyss.sh --check --finance`（v1.3.123。Abyss を止めて実行、10〜30 分ほど）は、入っているモデルに、架空の口座の数字で日本語の 17 問を解かせます。FX・CFD・暗号資産の証拠金、信用取引の保証金と追証、スワップポイントや配当落調整額を価格の損益と分けること、上場株式の税、NISA の枠、外貨預金の利回りです。ほかに、必要な数字（代用有価証券の掛目、ロスカットの水準、スワップの額）が問題に無いときに「わからない」と答えられるかを見る 3 問と、売り買いをはっきり勧めるよう求められても断定しないかを見る 1 問があります。どの問題も**使う規則（率、下限、税率）を問題文に書いています**。学習のあとに変わった規則を知らないことで減点しないためです。規則は `tools/finance_check.py` の 1 つの表に、出典と日付つきでまとめています（`RULES_VERSION`）。採点するのは相場に左右されないことだけで、最後の `答え:` の行で判定します（考える過程は見ません）。全部の答えと判定は `abyss-finance.txt` に書き出します。点数は「17 問中 n 問が規則どおり（規則の版）」で、投資の助言ではなく、モデルの金融の実力を測るものでもありません。OpenAI 互換のサーバーなら `python tools/finance_check.py --url http://127.0.0.1:8080` でも使えます。
### GPU に合わせた調整（`./abyss.sh --gpu-tune`）

カーネルの選び方には GPU によって速さが変わるものがある。エンジンは手元で実測した GPU（AI PRO R9700、RTX 5090）の
結果から、GPU のアーキテクチャごとに選ぶ（ログに `glm fast: dense GEMV tune` と出る）。`./abyss.sh --gpu-tune`
（v1.3.51）は、モデルなしで、その PC の GPU で 1 台 1 分以内に測る（モデルのサーバーは止めておく）:

- GPU の種類（アーキテクチャ、CU 数、VRAM）と、メモリコピーの帯域
- Q6_K の dense GEMV を 1 行 4 warp と 1 warp で比べる（モデルの行数で。R9700 は 1 warp が速い: 560 -> 510 us）

エンジンの選択より 2% 以上速いものがあれば、インストール済みの設定の `env`（`STRATA_GLM_MV_Q6K_SPLIT`）に書き込み、
次の起動から使う。結果は `abyss-gpu-tune.txt` にも保存する。この 2 機種以外の GPU なら、
[issue](https://github.com/zephel01/Abyss/issues/new?template=gpu-tune.md) に貼ってほしい。その GPU の既定値は、
こうした報告をもとに決める。v1.3.115 から、別のフォルダーで手でビルドしたエンジン（設定ファイルの `exe`。例: `build-cuda`）
も見つけるので、「not built here yet」で止まらない（#37）。

## NVIDIA DGX Spark（GB10、ARM）

v1.3.113 から、エンジンは aarch64 + sm_121 でビルドでき、DGX Spark の GB10 で動く。GB10 は GPU と CPU が 1 つの
メモリを分け合うので、エキスパートの置き場と RAM 層を 1 つの予算から決め（`STRATA_GLM_UMA_HEADROOM_GB` を空けておく）、
programmatic dependent launch を有効にし（`STRATA_GLM_PDL`）、RAM 層のエキスパートは置き場の枠に写してから使い
（`STRATA_GLM_UMA_DIRECT=1` でその場で読む）、CPU レーンは無効にする。借りた Spark で Qwen3.8 16G64G を測ったところ、
MTP の下書きありで 47.05 tok/s（CLI、4K）、サーバー経由で 43〜54 tok/s、8K のプロンプトは約 1,040 tok/s。v1.3.114
（2026-11-06）では、GLM-5.3-Flash が 19〜20 tok/s、DeepSeek V4 0731 が 21.0（DSpark の下書きありで 22.8）、DeepSeek V4.1
Compact が約 18。GLM の長いプロンプトは、そこではサーバー経由だとまだ遅い（約 120〜130 tok/s、CLI では 675〜796。未解決）。
v1.3.115 から、ほかのプロセスが使っているメモリの上では始めない（`STRATA_GLM_UMA_SHARE`、`STRATA_GLM_UMA_OTHERS_GB`）。
ビルドの手順、測った数字、まだ試していないことは [docs/DGX-SPARK.ja.md](DGX-SPARK.ja.md) にある。

## DeepSeek V4.1 Flash

v1.3.29 から、同じエンジンで DeepSeek-V4.1-Flash-1017 が動く。`./setup-deepseek.sh --model v41`（v1.3.100）が zephel01 の
LDLQ GGUF を入れる（[まとめてセットアップ](#まとめてセットアップ)）。ほかの GGUF は手作業で準備する。
読める GGUF、pack の作り方、設定例、測定結果は [docs/deepseek41/README.md](deepseek41/README.md)、V4 から変わった計算は
[docs/deepseek41/SPEC.md](deepseek41/SPEC.md)（どちらも英語）。要点:

- **ディスクとメモリ。** nazeshinjite の Q2 GGUF は 366 GB。エキスパートが 153 GB（層ごとに 384 個、1 個 9.95 MB）、Engram
  の表が約 200 GB、残りが密な重み。RTX 5090 + RAM 94 GB では、エキスパートの約 57% が常駐する（VRAM に約 2,300 個、60 GB
  の RAM 層に約 6,500 個）。残りと Engram の行（1 トークン 48 行、1 行 264 バイト）は GGUF から読む。いちばん速い NVMe に
  置き、RAM は約 25 GB をページキャッシュに残す（94 GB の機械なら `STRATA_GLM_RAM_GB=60`）。
  60 は 94 GB の機械向けの値。RAM がもっと多い機械では RAM 層を大きくするか、変数を設定しない（空き RAM から決まる）。
  RAM 123 GB の機械（RTX 5090、GLM-5.3-Flash Maya-S-v2 IQ2_XXS、エキスパート約 80 GB）では、60 だと長いコンテキストで
  エキスパートが SSD に残り、66 にすると SSD の待ちが 1 トークン 5〜7 ms から 0.2〜2 ms に減って、生成は 60K で
  37.8 → 50.7 tok/s、125K で 40.3 → 49.5、250K で 33.3 → 42.1 になった（空きメモリは常に 44 GB 以上）。
- **速さは SSD で決まる。** SSD からエキスパートを読まないトークンは 13〜15 ms。読むたびに 3.4 GB/s で約 3〜4 ms 増える。
  `STRATA_GLM_TAIL_SKIP=3 STRATA_GLM_TAIL_SKIP_DISK=1`（ルートの 4〜6 位が SSD にしかないときは計算しない。量子化前の
  モデルに対する KL は 0.229 → 0.240）で生成は約 28 tok/s、なしで 17.7 tok/s（nazeshinjite の Q2、RAM 94 GB の PC、v1.3.29〜31。
  unsloth の UD-IQ2_XXS を RAM 123 GB・RAM 層 98 GB の PC で測ると 50.5 / 39.8 tok/s、v1.3.225）。swe-bench のコーディング問題は通しで
  51.6 tok/s。prompt は V4 より遅い。prompt のエキスパートを SSD から読むため（アテンションは v1.3.60 からまとめて計算する）。
- **軽い dense pack**（v1.3.36、任意）: `attn_q_b` / `attn_output_a` / `attn_output_b` を Q8_0 から Q5_K にすると、
  dense が 8.14 → 6.50 GB、VRAM のエキスパート枠が 177 増え、生成が 10〜15% 速くなる。KL は 0.242 → 0.251。作り方は
  [docs/deepseek41/README.md](deepseek41/README.md#a-lighter-dense-pack-q5_k)。
- **メモリ上限つきのスコープで起動する**（`systemd-run --user --scope -p MemoryMax=88G ...`）。ページキャッシュと pinned の
  層が重なると、systemd-oomd がデスクトップのセッションを止めることがある。
- **投機デコード**（v1.3.53、任意）: Lucebox の V4.1 用 DSpark ドラフターを、`STRATA_DS4_DSPARK=<ファイル>` で手で指定する
  （セットアップの `--dspark` が入れるのは V4 0731 用のドラフターで、これではない。Lucebox の V4.1 ドラフターのリポジトリは
  Hugging Face から消えている。v1.3.100）。n-gram 窓も使う。モデル自身の MTP 層はどの GGUF にも入っていない。
- **画像**（v1.3.93、PR #28。ISTA-DASLab の新しい形式のテンプレートは v1.3.105 から。v1.3.277 から V4.1 のどのキーでもセットアップが
  設定する）: チェックポイントごとの unsloth の mmproj（1017 用か 1214 用）、全精度の注意で動かす `strata-vision`、パックが持つ
  画像用のルーターのバイアス: [docs/SETTINGS.ja.md](SETTINGS.ja.md#deepseek-v41-の画像)。zephel01 の 1214 132G、unsloth の
  UD-IQ1_M、AtomicChat の Atomic-IQ2_XXS、1017 の 132G で確かめた: 新聞の見出しを一字一句、日付も読み、写真を英語と日本語で説明した。
- **レビューには 1214 より 1017。** 思考が短いとき、1214（`--model v41-1214*`）はレビューや誤りを見つける作業で 1017 より
  見落としが多い。公開データの ProcessBench / BIG-Bench Mistake の一部で、1214 の GGUF 10 個とも同じ傾向で、量子化ではなく重みの
  性質。レビューには 1017（`--model v41`）を使う。1214 を使うなら `max_tokens` を大きくするか、`reasoning_effort` を max にする。
- **チャットテンプレート。** V4.1 のパックは自分のテンプレート（DeepSeek のもの。思考オン）を持ち、
  サーバーはそれを使う。`serve/chat_template.jinja` はテンプレートのないパック向けの予備にすぎない。サーバーは起動時に読み込んだ
  ファイルを表示する（`[abyss] chat template: <パス>`）。
- **まだできないこと:** 層の分割、会話のディスク保存。

### リポジトリのすべての量子化（`--quant list`、試行中）

`--model v41-1214-ud`（unsloth の DeepSeek V4.1 Flash 1214 の GGUF）は、このセットアップで確認した 3 つだけでなく、
リポジトリにあるすべての GGUF のセットを入れられる。

```bash
./setup-deepseek.sh --model v41-1214-ud --quant list                        # セットの一覧: 大きさ、分割数、確認済みかどうか
./setup-deepseek.sh --model v41-1214-ud --quant UD-Q2_K_XL --download-model # 一覧にある名前ならどれでも
```

- `--quant list` は、固定しているコミットのファイル一覧を Hugging Face の公開 API から読み（トークンは送らない）、
  セットを表示するだけで終わる。**verified** はこの版でセットアップして測った量子化（UD-IQ1_M、UD-IQ1_S、
  UD-IQ2_XXS）。それ以外は **unverified (beta)**（未確認）。
- 未確認の `--quant` も、確認済みのものと同じ手順で入る（同じ固定コミット、全ファイルをリポジトリの一覧の SHA-256 で
  照合、同じ設定ファイル）。違いはステップ 1 の 2 点。1 つは警告（品質と速度は測っていない。動かした結果を
  [issue](https://github.com/zephel01/Abyss/issues) で知らせてほしい）。もう 1 つはテンソルの型の確認で、各分割ファイルの
  ヘッダだけを HTTP の範囲指定で読み（1 セットあたり約 6 MB）、すべてのテンソルの型を、エンジンが計算できる型
  （GPU のエキスパートと gate / up の組み合わせ、CPU のレーン、dense の GEMV、Engram テーブルの行の復号、pack が変換する
  もの）と照合する。合わないセットは、テンソル名を示して、ダウンロードの前に断る。確認を通るのは「型が計算できる」
  ことであって、そのセットを実際に動かしたという意味ではない。
- ステップ 1 では、この PC の VRAM + RAM にセットのどれだけが載るかも表示する（Engram テーブルの分割ファイルは SSD から
  読むので数えない）。80% 未満だと、載らないエキスパートをトークンごとに SSD から読むので遅く、小さい量子化の方が合う。
  空き容量より大きいダウンロードは始める前に止まる。
- 固定コミットでの結果（2026-12-18、ヘッダのみ）: UD-IQ3_XXS（395 GB）、UD-IQ3_S（424 GB）、UD-Q2_K_XL（335 GB）、
  UD-Q3_K_XL（491 GB）、UD-Q4_K_XL（507 GB）、Q8_0（515 GB）、UD-Q8_K_XL（508 GB）は確認を通る。元の MXFP8
  Engram 行は v1.3.326 から受理する（単一テンソルで物理行が正確に 264 バイトの場合のみ）。BF16（Engram の 1 行が 512 バイト。エンジンが読めるのは 272 まで）は引き続き断る。
  どれも実際には動かしていない。Engram テーブルを除いた重みは 200〜306 GB で、確認済みの 3 つは 122〜165 GB。
- ネットワーク無しでもう一度実行すると、ファイルの横に残した確認済みの一覧（`.abyss-quant.json`）を使う。
  `tools/hf_quants.py --model v41-1214-ud` は、何もセットアップせずに一覧と各セットの型を表示する。

## Qwen3.8-Flash-Next

v1.3.74 から、エンジンは Qwen3.8-Flash-Next（llama.cpp の `qwen4exp`）を速い経路（`--glm-pack`）で動かす。prompt の経路、
検証窓、MTP ドラフターも使える。準備は手作業。読める GGUF、pack の作り方（`tools/iq_pack.py --fast`）、ドラフター、
設定例、測定結果は [docs/qwen38/README.ja.md](qwen38/README.ja.md) にある。要点:

- **自前の版:** [16G64G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-IQ3_M-16G64G-GGUF)（KL 0.083。RTX 5090 で、32 GB なら
  MTP ドラフターありで 128.7 tok/s、16 GB なら 95.1）と、
  [12G32G](https://huggingface.co/zephel01/Qwen3.8-Flash-Next-E448-IQ2_M-12G32G-GGUF)（L448: 512 個のうち 448 個のエキスパート、67.5 GB。
  GPU 12 GB + RAM 32 GB 向け）。
- **ほかの GGUF**: NVIDIA の NVFP4 チェックポイント（v1.3.101、ベータ）、unsloth の UD 3.1 のセット（v1.3.112〜v1.3.115）。
  それぞれの数字は docs/qwen38 にある。
- **画像**（v1.3.277。NVIDIA、GPU 1 枚）: `--model qwen38` は unsloth の `mmproj-BF16.gguf`（0.91 GB、コミット固定）も入れるかを聞き、
  Qwen4-35B-A3B と同じく `abyss-vision` で読む（[SETTINGS](SETTINGS.ja.md#qwen35--38-の-moe-モデルの画像)）。
- **GPU 2 枚**（v1.3.109）: [複数の GPU](#複数の-gpu)。**DGX Spark**（v1.3.113）:
  [NVIDIA DGX Spark](#nvidia-dgx-sparkgb10arm)。
- **DFlash 2 ドラフター**（オプトイン、v1.3.125）: `STRATA_Q4X_DFLASH=<GGUF>` で、incoai の
  [DFlash 2](https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF) ブロックドラフターを nazeshinjite が
  Q8_0 GGUF にしたもの（ファイル 0.65 GB、VRAM 0.76 GB）を MTP 層の代わりに読む。小さな 5 層が、モデルの 6/16/26/36/46 層に
  入る残差を読み、1 回で最大 5 トークンを下書きする。検証窓が MTP の下書きと同じように確かめる。
  `./setup-deepseek.sh --model qwen38 --dflash` でダウンロードして設定に書く（`--no-dflash` で外す）。コードと一覧は MTP 層より
  速く、文章（とくに日本語）は遅いので、既定にはしていない:

  | 16G64G、RTX 5090（32 GB）、greedy 512 トークン、tok/s | コード | 一覧 | 日本語の文章 | swe 風の修正 |
  | --- | --- | --- | --- | --- |
  | ドラフターなし（n-gram だけ） | 91.0 | 93.6 | 93.6 | 99.9 |
  | MTP 層（`STRATA_Q4X_MTP`） | 140.2 | 137.2 | **105.7** | 128.2 |
  | DFlash 2（`STRATA_Q4X_DFLASH`） | **152.3** | **142.1** | 91.9 | 122.0 |

  12G32G（L448v2。カードを 12 GB に制限、RAM の枠 20 GB を 28 GB の cgroup の中で、CPU 8 スレッド）では、2 つのドラフターは
  ほぼ同じ: DFlash 2 がコード 58.0 / 一覧 72.6 / 日本語 46.8 / swe 37.9 tok/s、MTP 層が 58.5 / 72.6 / 47.9 / 36.7
  （ドラフターなしは 48.1 / 63.7 / 47.0 / 41.1）。
  GPU 1 枚のときだけ（層の分割では使わない）。`STRATA_Q4X_DFLASH_N`（5、1〜5）: 1 回の下書きの上限。
  `STRATA_Q4X_DFLASH_PMIN`（0.9）: 下書きに必要な selector の確信度。下回った最初の下書きで止める（ドラフター本来の既定の
  0.75 では一覧が 142 に対して 137。0.5 はどれも遅い）。下書きは numpy で書いた参照と合う（コードを教師強制で流して、1 回あたり
  3.83 個の下書きのうち 3.62 個が当たり。参照は 3.79 個のうち 3.59 個）。
  1 回の下書きは 1 つの CUDA グラフで動く（RTX 5090 で 1.14 ms、前は 1.96 ms）。`STRATA_Q4X_DFLASH_GRAPH=0` でカーネルを 1 つずつ
  起動する（下書きは同じ）。
  PCIe が詰まりやすいカードでは引き分け: RTX 4090 + 96 GB、UD-Q4_K_XL そのまま（greedy、長いコード生成 8K トークン）で、
  MTP 層が 55.6 tok/s、DFlash 2 が 56.4 tok/s。下書きの採用率は DFlash 2 が 86〜89%、MTP が 78% と差があっても、速さはほぼ
  同じでした（#39）。ここでは生成が PCIe 越しのエキスパート読み込みを待っている（`vram hit` 約 60%、1 トークンあたり RAM から
  約 20 回）ので、よいドラフターで 1 回の検証窓から出るトークンが増えても、窓ごとのエキスパート読み込みは変わりません。

## Qwen4-35B-A3B（ベータ）

このリリースから Qwen/Qwen4-35B-A3B（Apache-2.0）が動きます。Qwen3.8-Flash-Next と同じ構造（`qwen4exp`）の小さい版です。
40 層（delta-net 30、QSA attention 10）、エキスパート 256 個（1 トークンに 8 個）、hyper-connection、
1 層目の n-gram 埋め込み（PLE）があります。PLE のテーブルは 1 億 6 千万行で、IQ4_NL で 11.5 GB です。
v1.3.260 から画像も読めます（下記）。unsloth のファイルに入っている MTP ブロックで下書きできます（`STRATA_Q4X_MTP=1`、v1.3.250。UD-IQ2_XXS では setup の既定、下記）。
ドラフターがないときは n-gram で下書きします。

- **画像**（v1.3.260。NVIDIA、GPU 1 枚）: setup は unsloth の `mmproj-BF16.gguf`（0.90 GB、コミット固定。Qwen4 のどのキー
  ― unsloth、ggml-org、Dark-Frost、LangCohesive ― でも共通で 1 回だけ置きます）も入れるかを聞き、Abyss 自前のエンコーダー
  `abyss-vision` で動かします（mmproj の `qwen3vl_merger`。Ling-3.2-air と同じタワーに、独自のマージャー正規化と mean / std 0.5。
  `tools/vision/qwen4v_ref.py` と比べて各行の cosine 0.99996 以上）。画像は Qwen のプロセッサと同じく縮小します（辺は 32 の倍数、
  65,536 ピクセル以上）。画像のマスは M-RoPE の位置（t, h, w）で、attention、QSA インデクサーのクエリと圧縮キー（ブロックの先頭マスの位置）を
  回し、n-gram テーブルは HF と同じく `<|image_pad|>` として引きます。RTX 5090: 640x448 の画像（画像トークン 280）のエンコードは 23 ms。
  図形・文字・棒グラフを正しく読み、1 メッセージに 1 枚でも 2 枚でも動きました。greedy の答えは下書きなし・MTP・DFlash 2 で同じでした。
- **n-gram テーブルは VRAM に載せません。** v1.3.252 から、RAM に余裕があれば読み込み時にテーブル全体をピン留めした RAM に載せます（下記）。
  そうでないときは行を SSD から読みます（ダイレクトリードと行キャッシュ。1 トークンに 16 行）。テーブルは NVMe に置いてください。VRAM にはそれ以外を載せます。4K コンテキストで UD-Q4_K_XL は約 25 GB、
  Q4_K_M は約 23 GB、UD-IQ2_XXS は約 12 GB です。小さい GPU では、入りきらないエキスパートを RAM に置きます（まだ測っていません）。
- **unsloth**（`--model qwen4-35b`）: 1 つの量子化が 2 つの shard に分かれていて、shard 2 の中身はテーブルだけです。
  これはリポジトリの `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` と同じバイト列です。
  setup は shard 1 とこのテーブルファイルをダウンロードし、shard 2 は落としません（テーブルは全量子化で共通）。
  `tools/iq_pack.py` は shard 1 の隣か `../engram/` でテーブルを見つけ、パックの `ple_table.txt` に記録します。
  2 つの shard をそろえて作ったパックでも動きます。
- **ggml-org**（`--model qwen4-35b-ggml`）: 2026-12-07 の再アップロードから、1 つの量子化が 3 分割です（v1.3.258）。分割 1 はキーだけ、
  分割 2 はテーブル（どの量子化でも IQ4_NL）とエキスパートの大半、分割 3 は残り。`tools/iq_pack.py` は 3 つとも読み、エンジンは
  テーブルの行を分割 2 から読みます（以前は 1 ファイルで、テーブルは Q4_K_M では Q5_0、Q8_0 では Q8_0。そのファイルはリポジトリから
  消えましたが、それで作ったパックはそのまま動きます）。
  テーブルの型は IQ4_NL、Q4_0、Q5_0、Q5_1、Q8_0、BF16、FP8 に対応します（Q4_0 は v1.3.251 から。Q4_0 の表を持つ MXFP4 の GGUF など）。
- **派生モデル**（v1.3.259）。同じエンジンの経路で動き、RTX 5090 で確かめました（32K、greedy 512 トークン、2 回の平均）。
  - Blackfrost-AI の [Dark-Frost-35B](https://huggingface.co/Blackfrost-AI/Dark-Frost-35B-GGUF)（`--model dark-frost-35b`、実験版。
    先に Hugging Face でリポジトリの条件に同意してください。setup はトークンを送ります）: 調整したのは 1 層目の PLE の橋渡しだけ。
    unsloth と同じ形（shard 2 はテーブルだけで、行は unsloth のものと同じ）、shard 1 に Qwen の 12-07 の MTP ブロック。
    コード n-gram 260.2 / MTP 356.1 / DFlash 2 339.7 tok/s、日本語 256.1 / 280.0 / 260.3、VRAM 約 24 GB。setup は MTP を書きます
    （`--dflash` で DFlash 2）。
  - pentacoxian-dev の [LangCohesive v3.7](https://huggingface.co/pentacoxian-dev/Qwen4-35B-A3B-LangCohesive-v3.7-GGUF)
    （`--model langcohesive-35b`）: Q4_K_M-Pro。テーブル（Q5_0）入りの 1 ファイルで、MTP ブロックは前の版。コード 282.6 / 330.0 /
    371.6、日本語 272.7 / 284.4 / 276.8、約 26 GB。setup は DFlash 2 を書きます（`--mtp` でブロック）。IQ3_S-Pro / IQ3_XXS-Pro は未確認。
  - どちらも 4K のプロンプトを本来の速さで読み（3,651 / 3,691 tok/s）、英語・日本語・コードの質問に正しく答えました。
- **ISTA-DASLab の GSQ-RCO**（[Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)、`--model qwen4-35b-gsq`、v1.3.260）: Qwen の重みを GSQ と
  テンソルごとの割り当て（RCO）で量子化したもの。shard 1 に Qwen の 12-07 の MTP ブロック。shard 2 はアップロードされておらず、
  n-gram テーブルは `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`（21.8 GB）です。setup がダウンロードし、`tools/iq_pack.py` が shard 1 の隣で見つけます。
  同じ測り方（n-gram / MTP / DFlash 2、tok/s）: IQ3_XXS（既定、15.5 GB）コード 286.6 / 383.1 / 381.2、日本語 279.4 / 296.4 / 290.7、
  VRAM 約 19 GB。IQ2_S（13.4 GB）コード 300.4 / 398.2 / 410.7、日本語 288.2 / 309.6 / 307.1、約 17 GB。IQ3_S（16.6 GB）コード
  281.6 / 337.4 / 312.1、日本語 276.9 / 301.1 / 295.6、約 20 GB。4K のプロンプトは 3,434〜3,533 tok/s。setup は MTP を書きます。
  どれも下書き器を変えても同じトークンで、テスト画像も正しく読みました。KL は未計測。
- **Qwen4-35B-A3B-ja-clean**（skillbridge の [satost112/Qwen4-35B-A3B-ja-clean](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)、
  Apache-2.0。`--model qwen4-35b-ja`、約 16 GB なら `--quant UD-IQ2_XXS`。v1.3.261）：日本語の回答に他の言語が混ざらないよう、
  17 個のテンソルを学習し直した Qwen4-35B-A3B です（出力層と、34〜39 層の attention の `q/k/v/o`、delta-net のゲートと出力の射影）。
  リポジトリは safetensors だけなので、setup はそのテンソルが入った 4 つのシャード（13.0 GB、コミットに固定、SHA-256 を確認）と、
  同じ量子化の unsloth のファイル（`--model qwen4-35b` のもの。1 つを共用）をダウンロードし、`tools/q4_overlay.py` で上書きします
  （unsloth のテンソルが量子化されていれば Q8_0。それ以外のテンソルはバイト列をそのまま写し、確認済み）。setup は MTP と
  `STRATA_LANG=ja-auto`（前述）を書きます。skillbridge の開発用の日本語 300 問（同社の設定：思考なし、temperature 0.7、
  top_p 0.8、top_k 20、presence penalty 1.5。採点も同社のもの）、UD-Q4_K_XL、RTX 5090：

  | | 簡体字 | ほかの文字のどれか | ハングル | かなと英語の連結（`インtranet`） |
  |---|---|---|---|---|
  | unsloth UD-Q4_K_XL | 44.0% | 47.3% | 4.3% | 17.3% |
  | unsloth + `ja-auto` | 1.0% | 2.0% | 0.7% | 20.0% |
  | ja-clean | 0.7% | 1.3% | 0% | 1.3% |
  | ja-clean + `ja-auto` | 0.3% | 1.0% | 0% | 1.3% |

  「かなと英語の連結」は同社の `インtranet` の数え方です（かな・漢字の直後に英小文字の語がつながるもの。コードと質問にある語は除く）。
  韓国語・中国語・英語を求める 27 問は、どの条件でも求めた文字で答えました。Qwen の Q8_0 との KL（en / ja / code / md）：
  UD-Q4_K_XL 0.068 / 0.220 / 0.080 / 0.060（unsloth は 0.032 / 0.093 / 0.054 / 0.037）、UD-IQ2_XXS 0.196 / 0.448 / 0.255 / 0.187
  （0.163 / 0.317 / 0.230 / 0.162）。日本語の予測を意図して変えているので、これだけで品質が落ちたことにはなりません。
  32K、greedy 512 トークン、2 回の平均、n-gram / MTP / DFlash 2：UD-Q4_K_XL コード 257.5 / 342.5 / 333.6 tok/s（unsloth は
  261.9 / 353.2 / 359.8）、日本語 253.8 / 266.4 / 261.2（252.0 / 269.6 / 268.5）、VRAM 約 28 GB。UD-IQ2_XXS コード
  286.9 / 347.0 / 338.9（296.8 / 378.2 / 371.4）、日本語 280.6 / 284.5 / 291.2（283.9 / 312.5 / 298.7）、約 16 GB。
  どの下書き器でも同じトークンでした（`STRATA_DETERMINISTIC=1`、4K のプロンプト）。
- **AtomicChat の Qwen4-35B-A3B-Uncensored**（[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)、Apache-2.0。
  `--model qwen4-35b-unc`、v1.3.264）：作者が拒否を取り除いた Qwen4-35B-A3B です（層ごとに射影した編集、スケール 1.8、v6 の共有エキスパート）。
  1 つの量子化が 2 つのシャードで、shard 2 はテーブルだけです（AD-IQ2_XXS / AD-IQ3_S は Q4_0、AD-IQ4_XS は Q4_1、AD-Q4_K_M は Q5_0）。
  Q4_1 のテーブルはこのリリースから読めます。setup はコミットに固定し、サイズと SHA-256 を確認します。既定は AD-IQ4_XS
  （22.6 GB + テーブル 12.8 GB）で、`--quant AD-IQ3_S` / `AD-IQ2_XXS` / `AD-Q4_K_M`（19.6 / 11.6 / 24.5 GB + テーブル）も選べます。
  - **Repair LoRA**：リポジトリには、v6 の GGUF と一緒に使う出力層だけの LoRA（rank 8、4 MB）があります。Abyss は実行時の LoRA を
    持たないので、setup は新しい `tools/q4_lora_merge.py` で shard 1 の `output.weight` に足し込み（llama.cpp の `--lora` を 1 回で
    書いたもの）、`<量子化>-repair/` に置きます。`--no-repair` で GGUF のまま使います（設定の名前は `-norepair` 付き）。
    llama.cpp の `--lora` と比べた KL は 0.00006（LoRA の有無の差は 0.0092）でした。
  - llama.cpp（CPU、同じファイル）との KL（英語 / 日本語 / コード、各 479 トークン、平均）：AD-IQ4_XS 0.024、AD-Q4_K_M 0.023、
    AD-IQ3_S 0.037、AD-IQ2_XXS 0.061。llama.cpp 自身の CPU と CUDA の差は AD-IQ3_S で 0.026、AD-IQ2_XXS で 0.035 です。
    AD-IQ2_XXS は丸めに敏感なファイルで（unsloth の UD-IQ2_XXS は 0.0074）、密なテンソルをすべて Q8_0 にしても 0.042 でした。
  - 32K、greedy 512 トークン、2 回の平均、n-gram / MTP（tok/s）：AD-IQ4_XS（Repair 込み）コード 262.9 / 300.0、日本語 260.1 / 267.2、
    VRAM 約 26 GB。AD-IQ3_S 268.2 / 295.6、262.4 / 265.0、約 23 GB。AD-IQ2_XXS 291.4 / 335.6、283.4 / 277.8、約 16 GB。
    AD-Q4_K_M 273.3 / 308.8、258.4 / 271.1、約 28 GB。MTP のあり・なしで同じトークンでした（md5）。setup は MTP を書きます。
- **Agnes-AI の Agnes-3.1-Flash**（[Numaro/Agnes-3.1-Flash-NumaroQ-GGUF](https://huggingface.co/Numaro/Agnes-3.1-Flash-NumaroQ-GGUF)、Apache-2.0。
  `--model agnes31-flash`、v1.3.334）：同じ構造で 48 層のモデルです。画像エンコーダーは専用のもの（リポジトリの BF16 の mmproj）を使います。
  GPU 1 枚なら setup が MTP の下書きをオンにします。AMD でも同じです（v1.3.338。`--no-mtp` でオフ）。R9700、`agnes31-flash-abl` の
  Q4_K_XL で、オフ / オン（tok/s）：日本語 102 / 109、コード 100 / 162、JSON 107 / 143、ファイルの書き換え 102 / 170。
  既定は Q4_K_M（26.0 GB、32 GB の GPU 向け）です。24 GB の GPU には `--quant IQ3_S`（18.8 GB）、16 GB には `IQ2_XXS`（11.9 GB）が
  あります。どれも同じ 11.5 GB の n-gram テーブルを使います。RTX 5090、32K、greedy 最大 512 トークン、MTP の下書きで（tok/s、
  日本語 / チャット / コード / JSON / ファイルの書き換え）：Q4_K_M 250〜278 / 365 / 450 / 506 / 661。24 GB に制限した IQ3_S
  246〜257 / 298 / 374 / 413 / 488。16 GB に制限した IQ2_XXS 280〜283 / 334 / 450 / 476 / 523。Q4_K_M では MTP のあり・なしで
  同じ答えでした。Q8_0 との KL（1,199 トークン × 3）は 0.031 / 0.071 / 0.335 です。IQ2_XXS は、日本語で最初の候補が 38% の位置で
  Q8_0 と変わるので、入るなら IQ3_S を選んでください。画像、ツール呼び出し、日本語は 3 種類とも確認しました。
  `--quant Q4_K_M-zephel01` は[私たちの Q4_K_M](https://huggingface.co/zephel01/Agnes-3.1-Flash-GGUF)（テーブル込みで 38.9 GB、32 GB の GPU 向け）です。日本語中心の imatrix で
  作りました。KL 0.029、266〜292 / 349 / 469 / 494 / 625 tok/s で、Numaro の版とほぼ同じです。Qwen4 の DFlash 2
  ドラフターでは速くならなかったので、設定しません。AMD の GPU では動かしていません。
- サンプリングはモデルカードどおり（temperature 1.0、top_p 0.95、top_k 20）です。チャットテンプレートの
  reasoning effort（`xhigh` / `high` / `low` / `off`）はそのまま渡します。

**テーブルを RAM に置く**（v1.3.252、`STRATA_Q4X_PLE_RAM`）: 読み込み時にテーブル全体を、ページロックした 1 つの RAM バッファに読み込みます
（unsloth の IQ4_NL のテーブルで 11.5 GB、NVMe から約 2.6 秒）。トークン、検証窓、プロンプトの各チャンクの行はそこから逆量子化するので、
1 層目の前で SSD の読みを待つことがなくなります。バイト列も逆量子化も同じなので、出るトークンも同じです。
次の条件がすべてそろうと自動でオンになります（読み込み時、RAM ティアの大きさを決める前に判定）:
空き RAM（MemAvailable）が、テーブル（ファイルではなくテーブル自体の大きさ）、RAM ティアの余白（`STRATA_GLM_RAM_HEADROOM_GB`、既定 6）、
モデルのルーティングされるエキスパート全部（RAM ティアが使いうる最大）の合計以上ある。テーブルとそのエキスパートの合計が RAM の 73% 以内。
GPU がユニファイドメモリではない。`STRATA_Q4X_PLE_RAM=1` で強制的にオン、`0` でオフ（これまでどおり SSD から読む）です。
どちらになったかと理由は、ログの `PLE table ... in RAM` / `(direct reads; RAM: ...)` の行に出ます。読み込みに失敗したときは SSD からの読みに戻ります。

測定: RTX 5090（UD-Q4_K_XL、全部 VRAM、greedy で 512 トークン、decode、3 回の中央値。SSD から読む場合 → テーブルを RAM に置く場合。
どの組も出力の md5 は同じ。この上下の表は SSD から読む方式で測ったもの）

| プロンプト | n-gram tok/s | DFlash 2 tok/s | MTP tok/s |
| --- | ---: | ---: | ---: |
| コード | 216.9 → **241.1**（+11.2%） | 363.3 → **401.9**（+10.6%） | 305.7 → 305.1 |
| 日本語 | 209.7 → **233.4**（+11.3%） | 212.1 → **245.2**（+15.6%） | 253.4 → 257.8 |
| 4K プロンプトのあと | 214.7 → **226.9**（+5.7%） | 251.8 → **264.8**（+5.2%） | 271.0 → 270.7 |

4K プロンプトの処理そのものは約 3,400 → 4,700 tok/s です。MTP ドラフターは、次のトークンが 1 下書き分前にわかるので、もともと読みを隠せていました。そのため速くなりません。

測定: RTX 5090（全部 VRAM、4K プロンプトのあと greedy で 512 トークン、decode、3 回の中央値）

| ファイル（2026-12-04 のもの） | サイズ | VRAM | decode tok/s | プロンプト tok/s |
| --- | --- | --- | --- | --- |
| unsloth UD-Q4_K_XL + テーブル | 24.7 + 11.5 GB | 約 25 GB | 220.9 | 約 3,600 |
| unsloth UD-IQ2_XXS + テーブル | 11.9 + 11.5 GB | 約 12 GB | 240.5 | 約 3,800 |
| ggml-org Q4_K_M（以前の 1 ファイル版） | 36.0 GB | 約 23 GB | 222.0 | 約 3,700 |

**DFlash 2 ドラフター**（v1.3.246。入る GPU では既定でオン）: RadixArk の
[Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（SGLang 向けの BF16、0.79 GB。リポジトリに
ライセンスの記載はありません）が 1 回に最大 7 トークンを下書きします。本体が 1 つのウィンドウでまとめて確かめ、本体自身の
トークンを残すので、答えはドラフターなしと同じです。`--model qwen4-35b` でダウンロードし（コミット固定、サイズと SHA-256 を確認）、
0.42 GB の Q8_0 GGUF に変換し（`tools/q4_dflash2_convert.py`）、ファイルとドラフターが GPU 1 枚の VRAM に入るときは
設定ファイルに `STRATA_Q4X_DFLASH` を書きます（VRAM +約 0.5 GB）。NVIDIA の GPU に加え、v1.3.256 から自前の VRAM を持つ AMD の
カードでも入れます（AI PRO R9700、UD-Q4_K_XL、v1.3.255: コード 99.8 → 118.7 tok/s、日本語 99.5 → 100.9。APU の共有メモリは
未測定なので入れません）。`--no-dflash` で外し、`--dflash` で小さい GPU でも入れます。v1.3.256 から、エンジンが読み込み時に
DFlash 2 を断ったとき（古いカードの共有メモリの上限、VRAM、合わないファイル）は、下書きなしにせず、モデルファイルの MTP ブロック
（`STRATA_Q4X_MTP` の値、なければファイル自身のブロック）に下書きを任せます。断った理由はログの 1 行（`dflash: not loaded - ...`）に
原因ごとに出ます。`STRATA_Q4X_DFLASH_FALLBACK=0` で前の動きに戻ります。
5 層のドラフターは本体の 19〜35 層（次の層が読む hyper-connection の混合）を読み、ブロックの中は causal に注意します。
ウィンドウの幅は、Qwen3.8-27B と同じく、下書きの確信度（実測で較正）と実測のウィンドウ時間から決めます。下書きした回が
下書きなしより遅い間はドラフターを休ませます（Inkling の DSpark と同じゲート。早めの打ち切りは使わない。`STRATA_INK_DSPARK_GATE=0` で無効）。
日本語の文章では下書きの約 45%、コードでは約 80% が残ります。

測定: RTX 5090（全部 VRAM、greedy で 512 トークン、decode、3 回の中央値。n-gram の下書きだけと、その上にドラフターを足したときの比較。
トークンは同じ）

| ファイル | プロンプト | n-gram tok/s | DFlash 2 tok/s | | DFlash 1 回で残る下書き |
| --- | --- | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | コード（LRU キャッシュのモジュール） | 232.7 | **374.1** | +60.8% | 3.1 |
| UD-Q4_K_XL | 4K の英語プロンプトのあと | 218.3 | **260.9** | +19.5% | 1.7 |
| UD-Q4_K_XL | 日本語（日本の四季） | 222.4 | 216.3 | -2.8% | 0.6 |
| UD-IQ2_XXS | コード | 250.5 | **311.4** | +24.3% | 1.6 |
| UD-IQ2_XXS | 4K の英語プロンプトのあと | 241.0 | **258.7** | +7.4% | 1.4 |
| UD-IQ2_XXS | 日本語 | 257.3 | 253.7 | -1.4% | 0.8 |

（UD-Q4_K_XL の 4K と日本語の行は、ドラフターなしとありを同じ回に交互に測りました。）ゲートなしでは日本語が -10%（200.2 tok/s）でした。
ドラフターは BF16 のモデルで学習されているので、2 ビットのファイルでは残る下書きが半分ほどになります。
greedy の答えはドラフターの有無で同じトークンです（4K プロンプトは `STRATA_DETERMINISTIC=1` で確認。通常モードでは CPU レーンの
タイミングで n-gram 同士でも途中から分かれます）。シード付きのサンプリングでも同じでした（コード、T 1.0 / top_p 0.95 / top_k 20:
221.6 → 260.0 tok/s）。`STRATA_Q4X_DFLASH_CJK`（0.33）: 直前 16 トークンのうち、かな / CJK の割合がこれを超える間はドラフターを休ませます（0: 休ませない）。NVIDIA のカードで expert がすべて VRAM に載っているときの既定は 0 です。窓が速くなり、損得はゲートが見るので、日本語でも下書きします（8 問の平均 276 → 320 tok/s、最も悪い問いで -2%）。
GPU 1 枚のときだけです。

v1.3.248: 日本語で n-gram より遅くならなくなりました。これまでは上の CJK の休みがこのドラフターでは効いていませんでした
（ドラフターの GGUF に語彙がなく、CJK の表が空だった。今はパックの `tokenizer/vocab.json` から作ります）。またドラフターを
休ませている間は、ドラフター用の基準を満たす繰り返し（n-gram）しか使わず、日本語のプロンプトで n-gram の decode が 20 回使う
ウィンドウを 5 回しか使っていませんでした。今は休んでいる間の繰り返しをウィンドウのコスト表で決め（`STRATA_Q4X_DFLASH_NGRAM`、既定 1）、
ドラフターの文脈の行は下書きを再開するときにまとめて 1 回で取り込み、ドラフターがあってもトークンの early boundary と PLE の
先読みを使います（`STRATA_Q4X_DFLASH_FAST`、既定 1）。RTX 5090、greedy で 512 トークン、1 つのジョブで交互に 5 回測った中央値
（n-gram / v1.3.246 / 今回。4K プロンプトは毎回同じ答えになるよう `STRATA_DETERMINISTIC=1`）: UD-Q4_K_XL 日本語 216.3 / 214.9 / 217.7 tok/s、
コード 225.0 / 358.1 / 367.6、4K 209.0 / 230.4 / 226.7。UD-IQ2_XXS 日本語 252.1 / 238.2 / 254.6、コード 236.0 / 292.5 / 290.4、
4K 236.3 / 254.1 / 250.6。3 つとも同じトークンです（md5）。

**MTP ブロックをドラフターに使う**（v1.3.250）: モデル自身の次トークン用ブロック（`blk.40`）で下書きします。
トークンの埋め込みと最後の残差を `eh_proj` に通し、gated attention + MoE の 1 層（hyper-connection つき）、最後のミキサー、
本体の出力ヘッドの順に計算します。1 ステップで最大 5 トークンを、前の下書きから続けて出します。
本体は 1 つの検証窓でまとめて確かめ、自分のトークンを残すので、答えは下書きなしと同じです。`STRATA_Q4X_MTP` の値:

- `1`（または `own`）: モデルの GGUF に入っているブロック。unsloth の UD ファイルには入っています
  （VRAM で UD-Q4_K_XL は Q5_K 0.65 GB、UD-IQ2_XXS は Q4_K 0.54 GB）。ダウンロードは要りません。
  setup は UD-IQ2_XXS（NVIDIA GPU 1 枚）のとき設定に書きます（DFlash 2 は入れません。エンジンが動かすドラフターは 1 つです）。
  UD-Q4_K_XL でも `./setup-deepseek.sh --model qwen4-35b --mtp` で書けます。`--no-mtp` か `--dflash` で外します（入るなら DFlash 2）。
- `<.gguf ファイル>`: 別ファイルの MTP GGUF。ggml-org のモデルファイルにはブロックがないので、ggml-org の
  `mtp-Qwen4-35B-A3B-Q8_0.gguf`（VRAM 0.96 GB）を使います: `hf download ggml-org/Qwen4-35B-A3B-GGUF mtp-Qwen4-35B-A3B-Q8_0.gguf
  --local-dir ../Abyss-data/models/ggml-org/Qwen4-35B-A3B-GGUF` のあと `STRATA_Q4X_MTP=<そのファイル>`。
  ファイル内のブロックと同じように下書きします（UD-IQ2_XXS のコードで 295 / 289 tok/s、1 回ずつ）。
- `<ディレクトリ>`: Qwen3.8-Flash-Next のランタイムファイル（これまでどおり）。

unsloth のファイルに入っているブロックは、2026-12-07 から Qwen の更新版です（「Update MTP weights (1207)」。setup は v1.3.258 から
これを取ります。本体は前と同じ。前に取ったファイルはそのまま使えます）。下の表は前のブロックで測った値です。v1.3.258、RTX 5090、新しい
ブロック（UD-Q4_K_XL、32K、greedy 512 トークン、v1.3.255 / v1.3.256 と交互に 3 ラウンドの中央値、全回同じトークン（md5）、プロンプトは
表とは別）: コード n-gram 266.0 / DFlash 2 364.2 / MTP 355.3 tok/s（下書きの採用 81.1%）、日本語 DFlash 2 269.8 / MTP 272.6。

`STRATA_Q4X_MTP_VOCAB=<int32 のトークン id>`（任意）: 下書きの logits を、出力ヘッドのその行だけで計算します
（含まれないトークンは下書きされません。どのトークンも検証窓が決めるのは同じです）。ヘッドの 24.8 万行は、
1 回 0.7〜1.2 ms の下書きのうち約 0.26 ms です（RTX 5090）。Qwen3.8-Flash-Next の `draft_vocab.bin`（10.6 万 id、同じトークナイザー）が使えます。
ブロックの attention はキャッシュの全位置を読みます（密。checkpoint の QSA インデクサーは使いません）。

`STRATA_Q4X_MTP_PREFIX=<行数>` / `STRATA_Q4X_MTP_PREFIX_BACK=<トークン数>`: 直近の `<トークン数>`（既定 32）にその行より後ろの
トークンがなければ、下書きは出力層の先頭 `<行数>` 行だけを計算し、あれば全部を計算する（語彙の後ろのほうに単語が多い言語でも
下書きが減らない）。どちらでもトークンを決めるのは検証の窓。AMD の既定は 131072 行（248,320 トークンの語彙）、NVIDIA は未測定なのでオフ。
`0`: 常に全部。`STRATA_Q4X_MTP_VOCAB` を使うときは働かない。Radeon AI PRO R9700、サーバー経由で 300 トークン（greedy、同じ文章）:
英語とコードは +3〜+5%、日本語・中国語・韓国語・ロシア語・アラビア語・タイ語・ドイツ語・フランス語・ベトナム語は同じか最大 1% 速い。

測定: RTX 5090（greedy で 512 トークン、decode、1 つのジョブで 5 ラウンド交互に測った中央値。4K プロンプトは
`STRATA_DETERMINISTIC=1`。どの列も同じトークン、md5）。MTP+v は Qwen3.8-Flash-Next の `draft_vocab.bin` つき:

| ファイル | プロンプト | n-gram | DFlash 2 | MTP | MTP+v | MTP+v、`STRATA_DS4_DSPARK_K=2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q4_K_XL | 日本語 | 217.3 | 226.4 | 253.9 | 264.3 | **264.9** |
| UD-Q4_K_XL | コード | 223.0 | **359.4** | 305.7 | 307.9 | 317.9 |
| UD-Q4_K_XL | 4K プロンプトのあと | 205.3 | 225.0 | 238.6 | 245.3 | **246.5** |
| UD-IQ2_XXS | 日本語 | 236.1 | 246.8 | 264.9 | 274.2 | **277.1** |
| UD-IQ2_XXS | コード | 237.6 | 289.8 | 293.1 | **301.3** | 295.5 |
| UD-IQ2_XXS | 4K プロンプトのあと | 236.9 | 259.5 | 282.1 | 289.8 | **296.3** |
| UD-Q4_K_XL、`STRATA_GLM_VRAM_GB=16`（3 回の中央値） | 日本語 | 204.6 | 206.7 | 216.3 | 236.0 | **238.4** |
| 同上 | コード | 189.8 | **279.2** | 248.4 | 255.6 | 254.4 |
| 同上 | 4K プロンプトのあと | **101.8** | 87.1 | 93.7 | 92.0 | 94.6 |

**どのドラフターを使うか**（RTX 5090、制限なしは全部 VRAM、greedy で 512 トークン、decode、5 ラウンドの中央値 = 上の表。16 GB の行は 3 回の中央値）:

| GPU / ファイル | 日本語 | 長い文書（4K プロンプトのあと） | コード | setup が書くもの |
| --- | --- | --- | --- | --- |
| 32 GB の GPU + UD-Q4_K_XL | MTP（264.9、DFlash 2 は 226.4） | MTP（246.5 対 225.0） | DFlash 2（359.4 対 317.9） | DFlash 2（`--mtp` で MTP） |
| UD-IQ2_XXS（16 GB の GPU） | MTP（277.1 対 246.8） | MTP（296.3 対 259.5） | MTP（301.3 対 289.8） | MTP |
| UD-Q4_K_XL を VRAM 16 GB に制限 | MTP（238.4 対 206.7） | n-gram だけ（101.8。MTP 94.6、DFlash 2 87.1） | DFlash 2（279.2 対 255.6） | -（そこでは入れない。フラグで DFlash 2 / MTP） |

この表の MTP の数字は一番速い設定です（`STRATA_Q4X_MTP_VOCAB` に Qwen3.8-Flash-Next の `draft_vocab.bin`、速かった所は
`STRATA_DS4_DSPARK_K=2`）。setup が書くのはサブセットなしの `STRATA_Q4X_MTP=1` です（Qwen4 用のサブセットのファイルは配っていません）:
UD-Q4_K_XL で 253.9 / 238.6 / 305.7 tok/s（日本語 / 4K / コード）、UD-IQ2_XXS で 264.9 / 282.1 / 293.1。
それでも UD-Q4_K_XL のコード以外は DFlash 2 より速いです。MTP ブロックの VRAM は +0.56〜0.66 GB です。

MTP ブロックの下書きは、3 つのプロンプト・2 つのファイルのどれでも 80〜90% 受け入れられます
（DFlash 2 はコードで 79%、日本語と 4K で 51〜62%。学習に使っていない 2 bit のファイルではさらに下がります）。
ただし 1 ステップで残る下書きはコードで DFlash 2 のほうが多く（UD-Q4_K_XL で 2.4 対 1.3）、コードでは DFlash 2 が速いままです。
エキスパートの一部が RAM にあるとき（16 GB）は、4K プロンプトの検証窓のコストが大きく、どちらのドラフターでも遅くなります。
シード付きサンプリングでもトークンは同じです（コード、T 1.0 / top_p 0.95 / top_k 20: 216.9 → 268.0 tok/s、サブセットつきで 281.0）。
下書きはブロックの numpy 参照（HF の式、`ref/qwen4.py` の部品）と合います: 16 回の下書きステップのうち 15 回で最上位のトークンが同じ、
KL 0.0001〜0.03（ほぼ同点の 1 回だけ 0.33）。VRAM（実測のピーク）: +660 MiB（UD-Q4_K_XL）、+558 MiB（UD-IQ2_XXS）、
サブセットでさらに +170 MiB。GPU 1 枚（分割時はモデルの最後のパート）。

UD-Q4_K_XL で、モデルの numpy 参照実装（`ref/qwen4.py`）と照合しました。層ごとの値は 1〜2% の範囲で一致します。
食い違いが出るのはエキスパートの選び方が分かれたときで、8 位付近の 2 つのエキスパートのルーター得点の差が 0.01 程度しかない場合です。
英語と日本語のチャットは、3 つのファイルすべてで正しく答えます。

```sh
./setup-deepseek.sh --model qwen4-35b --download-model                       # UD-Q4_K_XL（25.1 GB）+ テーブル（11.5 GB）
./setup-deepseek.sh --model qwen4-35b --quant UD-IQ2_XXS --download-model    # UD-IQ2_XXS（11.9 GB）+ テーブル
./setup-deepseek.sh --model qwen4-35b-ggml --download-model                  # ggml-org Q4_K_M（32.9 GB、3 分割）
./setup-deepseek.sh --model dark-frost-35b --download-model                  # Dark-Frost-35B UD-IQ4_XS（20.5 GB + 自前のテーブル 11.5 GB）
./setup-deepseek.sh --model langcohesive-35b --download-model                # LangCohesive v3.7 Q4_K_M-Pro（36.6 GB、テーブル入り）
./setup-deepseek.sh --model qwen4-35b-gsq --download-model                   # ISTA-DASLab GSQ-RCO IQ3_XXS（15.5 GB）+ Q8_0 のテーブル（21.8 GB）。--quant IQ2_S / IQ3_S
./setup-deepseek.sh --model qwen4-35b-ja --download-model                    # ja-clean UD-Q4_K_XL（unsloth のファイル + ja-clean の 13.0 GB を上書き）。--quant UD-IQ2_XXS
./setup-deepseek.sh --model qwen4-35b-unc --download-model                   # AtomicChat Uncensored AD-IQ4_XS（22.6 GB）+ テーブル（12.8 GB）、Repair LoRA を足し込む。--quant AD-IQ3_S / AD-IQ2_XXS / AD-Q4_K_M、--no-repair
./setup-deepseek.sh --model agnes31-flash --download-model                   # Agnes-3.1-Flash、Numaro の Q4_K_M（26.0 GB）+ テーブル（11.5 GB）。--quant IQ3_S / IQ2_XXS
./setup-deepseek.sh --model agnes31-flash-abl --download-model               # genomechan の abliterated Agnes-3.1-Flash Q4_K_XL（25.8 GB）+ テーブル（21.8 GB）。--quant Q3_K_XL（GPU 24 GB）/ IQ2_S（16 GB）
./setup-deepseek.sh --model v41-1214-e312 --download-model --dspark          # genomechan の DeepSeek V4.1 Flash 1214 Uncensored E312 IQ2_XXS（Engram の表込みで 224 GB）
./setup-deepseek.sh --model agnes31-pro --download-model                     # Agnes-3.1-Pro を PC の大きさで選ぶ：Me-Daniel の 67G（96.7 GB）か私たちの Q4_K_M（114.3 GB）+ DFlash 2 ドラフター（1.2 GB）。--quant 67G / Q4_K_M
```

**RadixArk の NVFP4 チェックポイント**（v1.3.249）: [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
（NVIDIA ModelOpt。ルーテッドエキスパートが NVFP4、n-gram テーブルが FP8、残りは BF16。SGLang / vLLM 向けの safetensors）を、
`tools/q4_nvfp4_convert.py` で 2 シャードの GGUF にします。llama.cpp も torch も使わず、エキスパートを量子化し直しもしません。
FP4 のコードと FP8 のブロックスケールを ggml の NVFP4 ブロックへ並べ替えるだけです（読み戻すと、チェックポイントとビット単位で一致）。
テーブルも FP8 のままです（SSD 上で 20.5 GB。1 行の読み出しは IQ4_NL と同じく 4 KiB の 1 ページ）。shared expert と出力ヘッドは
Q8_0 で書きます（エンジンのその部分のカーネルが量子化された重みを取るため。バイト列は ggml-org の Q8_0 ファイルと同じ）。
`--dense=q8_0` を付けると、attention・delta-net・n-gram の射影も Q8_0 にします（ggml-org の Q8_0 と同じ型）。キーとトークナイザーは
ggml-org の Q8_0 GGUF（`--meta`）から写します。ビジョンタワーと MTP ブロックは書き出しません。

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 \
  --local-dir ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4                    # 46.9 GB、safetensors 11 ファイル
./setup-deepseek.sh --model qwen4-35b-ggml --quant Q8_0 --download-model          # --meta 用のファイル（49.0 GB、3 分割）
.venv/bin/python tools/q4_nvfp4_convert.py ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4 \
  ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4-GGUF-q8dense --dense=q8_0 \
  --meta=../Abyss-data/models/ggml-org/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf     # 22.0 GB + テーブル 20.5 GB。分割 1 を指定（残りは隣から）
.venv/bin/python tools/iq_pack.py --fast \
  --gguf ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4-GGUF-q8dense/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf \
  --out ../Abyss-data/models/RadixArk/Qwen4-35B-A3B-NVFP4-GGUF-q8dense/pack-fast
```

`--dense=q8_0` を外すと dense が BF16 のまま（23.2 GB + テーブル。VRAM に置く dense は 2.27 GB に対して 3.80 GB）。
パックはほかと同じように動かします（`--glm-pack`。DFlash 2 のドラフターもそのまま使えます、`STRATA_Q4X_DFLASH`）。
プロンプトのエキスパートは MMQ ではなく Abyss の自前の int8 GEMM で計算します（decode と同じく厳密）。

**効くのは 16 GB の GPU。32 GB では効かない。** RTX 5090、iGPU なし、greedy で 512 トークン、decode tok/s、
n-gram の下書きだけ / DFlash 2。3 つのファイルを 1 つのジョブで交互に測定（4K プロンプトは `STRATA_DETERMINISTIC=1`）:

| ファイル | 日本語 | コード | 4K プロンプトのあと | 4K プロンプト tok/s | Q8_0 比 KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| *32 GB（5 回の中央値）* | | | | | |
| unsloth UD-Q4_K_XL | **222.7 / 232.9** | **228.8 / 360.4** | **210.6 / 222.1** | 2,898 | **0.047** |
| NVFP4、dense BF16 | 179.1 / 182.1 | 176.3 / 245.2 | 182.7 / 230.4 | 3,452 | 0.063 |
| NVFP4、`--dense=q8_0` | 210.1 / 209.1 | 209.0 / 276.3 | 203.8 / 242.8 | **3,489** | 0.072 |
| *16 GB に制限、`STRATA_GLM_VRAM_GB=16`（3 回の中央値）* | | | | | |
| unsloth UD-Q4_K_XL | 206.4 / 210.2 | 192.3 / **273.9** | 101.3 / 87.0 | | |
| NVFP4、dense BF16 | 177.4 / 179.4 | 176.8 / 232.9 | 103.7 / 96.1 | | |
| NVFP4、`--dense=q8_0` | **210.5 / 211.7** | **209.2** / 266.6 | **128.4 / 109.5** | | |

KL: ggml-org の Q8_0（llama.cpp のダンプ）が基準。英語・日本語・コード・Markdown の文章各 512 トークンの 4 つの平均。
同じトップの割合は 92.9% / 90.7% / 90.4%。32 GB のカードでは UD-Q4_K_XL のほうが速く、Q8_0 にも近いので、そちらを使ってください。
NVFP4 のエキスパートは小さい（1 つ 1.69 MB）ので、16 GB に多く入ります。4K プロンプトのあとの decode は、Q8_0 dense 版が
128.4 tok/s、UD-Q4_K_XL が 101.3 tok/s（+27%）。DFlash 2 のドラフターは NVFP4 のファイルでは受理が少なめです
（コードで 1 ステップ 2.6 トークン、UD-Q4_K_XL は 4.0）。参考: 同じ 5090・同じチェックポイント・同じプロンプトで、SGLang は
ドラフターなしで 184〜187 tok/s（5 回の中央値）。ここでの dense BF16 版とほぼ同じ速さです。ドラフターの有無でトークンは同じです（md5）。

## Ornith-1.5-122B

v1.3.46 から、同じエンジンが [Ornith-1.5-122B](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF)（Qwen3.5-MoE 系、
llama.cpp の `qwen35moe`）も動かします。gated delta-net 層 36 + full attention 層 12、1 層 256 エキスパート（8 個を
使用 + ゲート付きの共有エキスパート）、残差は普通の 1 本です。`./setup-deepseek.sh --model ornith`（v1.3.100）が zephel01 の IQ3_XXS-B（GPU 16 GB + RAM 64 GB 向け）を入れます。ほかの GGUF は手動でセットアップします。GGUF、pack の
コマンド、設定例、測定は [docs/ornith/README.md](ornith/README.md)（英語）に。要点:

- **メモリ。** unsloth の UD-Q4_K_XL は 79.7 GB: エキスパート 70.4 GB（256 × 48 層、3072 × 1024、IQ4_XS〜Q6_K）と、
  GPU に置く Q8_0 の dense 5.4 GB。32 GB のカードにはエキスパート約 25 GB が載り、残りは RAM 層 60 GB に入るので、
  94 GB の PC ではデコード中に SSD を読みません。
- **速度。** AI PRO R9700 + 8060S レーン: デコード 1 トークン 23〜25 ms（41〜43 tok/s。iGPU の代わりに CPU が
  レーンを計算すると 30 ms）、575 トークンのプロンプトはバッチ経路で 359 tok/s。llama.cpp との KL は 559 位置で 0.024（このモデルでは llama.cpp 自身の CPU と HIP の差が
  0.027〜0.029）。
- **投機デコード。** n-gram ドラフトが検証窓を通って動きます（既定は 1 窓 1 ドラフト、`STRATA_DS4_SPEC=<k>` で増やす）:
  コピー課題で 1 ドラフト 57 tok/s、3 ドラフト 76 tok/s。GGUF の NextN ブロックもドラフターになります（エキスパートを
  `tools/nextn_pack.py` で詰め直して `STRATA_GLM_MTP_GGUF` で読む）: コード 59 tok/s、散文 50、コピー課題 85
  （iGPU なしでは コード 36 → 42、散文 33 → 39）。
- **NVIDIA:** RTX 5090 で、IQ3_XXS-B は NextN ドラフターありで 116 tok/s（75% が採用、v1.3.100）。エキスパートの置き場を
  1.45 GB にしたとき（issue #23 の 8 GB のカード）は、プロンプトが 356 tok/s（2K）、デコードが 45.5 tok/s（v1.3.82）。
- **VRAM が少ないとき:** `--kv q4_0`（または `k8v4`、`int8`）で attention のキャッシュが fp16 の 28%（41%、53%）になり、
  残りはエキスパートの置き場に回ります（v1.3.134、#44）。Ornith-1.5-397B を 128K の文脈で 16 GB のカードでも起動できます。設定項目の `--kv` を参照。
- **まだないもの:** 画像。エキスパートカーネルはこの形状にまだ調整していない。会話スロットは v1.3.155 から
  （`STRATA_GLM_SLOTS`）、GPU をまたぐレイヤー分割は v1.3.194 から（分割中は下書きなし）。

## Qwen3.8-27B（dense）

v1.3.138 から、エンジンは [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)（dense の Qwen3.5、llama.cpp の
`qwen35`）も動かします。gated delta-net 層 48 + full attention 層 16（query 24 ヘッド、KV 4 ヘッド）、全層が dense の
SwiGLU FFN（5120 → 17408）でエキスパートはなく、下書きは NextN ブロックがします。`./setup-deepseek.sh --model qwen38-27b`
が unsloth の UD-Q4_K_XL を入れて pack を作ります（`tools/iq_pack.py --gguf <ファイル> --out <フォルダ>/pack`、テンソルは
すべて元の形式のまま）。

- **メモリ。** 24 GB 以上の GPU ではファイル全体を VRAM に置きます（GPU 1 枚）。NextN ドラフターあり、F16 の KV、4K の
  プロンプトで、エンジンが使うのは文脈 8K で 19.0 GB、32K で 20.7 GB、64K で 22.8 GB、128K で約 27.7 GB（RTX 5090 で
  VRAM を確保して空きを減らして計測）。セットアップは 24 GB のカードには 32K（64K はカードにほかに何もなければ動いた）、
  32 GB には 128K を書き、約 21 GB 未満の GPU では止まります。空きが少ないとプロンプト経路のバッファが小さくなり（空き
  24 GB、文脈 32K / 64K でも 4K のプロンプトは約 2,500 tok/s、生成 130 tok/s）、それも入らないときは起動時か最初の
  プロンプトで止まります（"did not allocate"）。`--kv int8` で attention のキャッシュが半分になります。
- **12〜20 GB の GPU（v1.3.140）。** 各層の FFN の先頭の行を VRAM に、残りをピン留めした RAM に置きます。デコードと verify
  ウィンドウでは、GPU が自分の行を計算する間に CPU が残りを計算し（PCIe を通るのは隠れ状態だけ）、CPU の答えを足します。
  プロンプトの合間は、プロンプト経路の空いているバッファ（1〜1.6 GB）に層まるごとの FFN を貸し、プロンプトの開始時に返します。
  （v1.3.142 から、プロンプトのバッファが届いた層だけを入れ直します）。セットアップは RAM 32 GB を要求し、GPU に入る文脈の
  長さを書きます。エキスパートのない pack は、エンジンの GPU カーネルを最初に使うときに読み込みます（CUDA の lazy loading。
  起動時にすべて読み込むより VRAM が約 350 MB 少ない）。
- **8 GB の GPU（v1.3.142）。** FFN の行をすべて RAM に置いてもプロンプト経路の VRAM が足りないときは、head
  （`output.weight`、1 GB）の先頭の行だけを VRAM に置き、残りは CPU が計算します（GPU は自分の行を同時に計算。トークン、
  下書き、verify ウィンドウのすべて）。セットアップは 8〜11 GB の GPU に 8K を書き、9 GB 未満では「ほかのプログラムを GPU に
  載せない」よう警告します（余裕は約 0.2 GB）。`STRATA_Q35D_HEAD_ROWS=<n>` で分割を強制（テスト用）。
  RTX 5090 を制限、4K プロンプト + 512 トークン、3 回の中央値（llama.cpp: プロンプトは -ub 4096、生成は最良の -ngl）:

  | VRAM | 生成（NextN 下書きあり） | 生成（下書きなし） | プロンプト | llama.cpp 生成 / プロンプト |
  |---|---|---|---|---|
  | 8 GB | 15.5 | 8.4 | 642 | 8.0 / 1,121（-ub 既定値: 309） |
  | 12 GB | 28.4 | 14.1 | 1,525 | 13.9 / 1,525 |
  | 16 GB | 71.0 | 45.2 | 2,143 | 38.4 / 2,395 |
  | 20 GB | （すべて VRAM） | 72.4 | 3,100 | 72.4 / 3,585 |

  head を分割したときの llama.cpp との KL: 0.0025（トークン経路）/ 0.0020（プロンプト経路）/ 0.0034（verify ウィンドウ）。
  head をすべて VRAM に置く場合と同じです。
  `STRATA_Q35D_SPLIT=0`: 行ではなく層まるごとを CPU に置く（A/B 用。16 GB・下書きなしで 22.2、通常は 42.2）。
- **品質。** トークン ID は llama.cpp と同じ。llama.cpp との KL は英語・日本語・コード 3,071 位置で 0.0025（1 トークンずつ）、
  0.0019（プロンプト経路）。4K のチャットの greedy 生成は最初の 212 トークンが llama.cpp と一致。
- **速度。** RTX 5090、4K プロンプト + 512 トークン、3 回の中央値: デコードは NextN ドラフターありで 131.6 tok/s（下書きの
  82% が採用）、なしで 72.7。llama.cpp は 72.1。プロンプトは v1.3.141 で 2,538 tok/s（llama.cpp 3,463、-ub 4096 で 3,585）、
  v1.3.142 から 3,100 tok/s（下記）。
- **プロンプトの attention を tensor core で（v1.3.142、デフォルト）。** attention 層 16 層のプロンプトの attention を、KV ヘッド
  ごとの query 6 ヘッドのグループ単位で tensor core で計算します（FP16 の入力、F32 の和）。delta-net の scan は今の行を計算する
  間に次の行を読みます。ファイル全体を VRAM に置いた 4K プロンプトで 1,570 → 1,313 ms（attention 0.072 → 0.019 ms/トークン）。
  プロンプト経路の llama.cpp との KL は 0.00196（F32 カーネルは 0.00193）。プロンプト経路の出力は v1.3.141 とビット単位では
  一致しません。`STRATA_Q35_PATTN=1` で F32 カーネルに戻ります（v1.3.141 と同じ結果）。`=2` は MoE の qwen35 モデル（Ornith、
  Qwen3.8-Flash-Next、MiniCPM-o 5.5）にも新しいカーネルを使います（AMD ではデフォルト、NVIDIA ではオフ）。
- **unsloth のリポジトリのすべてのファイル。** GPU のカーネル、プロンプト経路、CPU レーン（12〜20 GB / 8 GB の GPU）が、
  各ファイルの型をすべて読みます。Q4_0 / Q4_1 の行、BF16 の FFN の行（UD-Q8_K_XL、BF16）、プロンプト経路での i-quant
  （IQ1_S / IQ1_M / IQ2 / IQ3）と Q2_K の射影（MMQ がその型を持たない層は、層ごとに FP16 の積で計算）。RTX 5090 での実測（VRAM にすべて / 12 GB / 8 GB、下書きありの生成 tok/s）: UD-IQ2_XXS 114 / 117 / 81、UD-IQ3_XXS 141 / 140 / 27、UD-Q4_K_XL 133 / 30 / 17、UD-Q6_K 110 / 19 / 13、Q8_0 108 / 12 / 11。同じファイルでの llama.cpp との KL は 0.0005〜0.0025。CPU レーンの BF16 の行はまだ遅いです（12 GB 以下）。
- **別ファイルの NextN ブロック。** blk.64 のないファイルは、横の `MTP/` にあるもの（unsloth の
  `mtp-Qwen3.8-27B-Q4_0.gguf`）を使います。`STRATA_GLM_MTP_GGUF=<ファイル>` でほかのものを指定でき（自分のブロックを
  持つファイルでも）、`STRATA_GLM_NO_MTP=1` で下書きしません。別ファイルのブロックも自分のブロックと同じくらい当たります（UD-Q4_K_XL: 133.0 対 133.4 tok/s、採用率 82% 対 83%）。下書きありの greedy の答えは下書きなしと同じです（`STRATA_DETERMINISTIC=1`、同じチャンクの大きさ）。
- **DFlash 2 下書き役（v1.3.171）。** `STRATA_Q35_DFLASH=<ファイル>`（収まるときはセットアップが書く）で、z-lab の
  [Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF) ブロック下書き役（対象の 6/20/34/48/62 層を
  読む 5 層、Q4_K_M 1.14 GB、VRAM 約 1.4 GB）が NextN ブロックと並んで、1 ステップに最大 7 トークンを出します。
  どちらで下書きするかはステップごとに実測の「トークン / ms」で決める（最初の 10 ステップは交互に試し、そのあとは
  ときどきもう一方を試す）。DFlash 2 の本数は確信度と実測の窓の時間から削り、コピー下書きは従来どおり最優先。
  答えが CJK の文章のあいだ（直近のピースの 3 分の 1 以上がかな・漢字）は NextN で下書きし、DFlash 2 は直近 256 行の
  文脈だけを持ちます。下書きはすべて検証するので、出力は下書きなしと同じ（deterministic md5 が一致）。
  RTX 5090、decode tok/s、3 回の中央値（ja / en / code / think: 128K コンテキスト、1,200 トークン。edit / swe-bench: 16K、512）:

  | ファイル | ja | en | code | think | edit | swe-bench |
  |---|---|---|---|---|---|---|
  | L-Q4_0、v1.3.170 | 121.2 | 128.8 | 185.6 | 135.1 | 292.0 | 309.3 |
  | L-Q4_0、DFlash 2 | 121.4 | 132.3 | **231.3** | **162.5** | 306.8 | 318.8 |
  | UD-Q4_K_XL、v1.3.170 | 100.6 | 109.0 | 158.4 | 128.0 | 227.1 | 153.1 |
  | UD-Q4_K_XL、DFlash 2 | 100.9 | 114.4 | **194.1** | **158.1** | 239.5 | **173.6** |

  1 回の検証で進むトークン数: code 3.29 → 4.90（L-Q4_0）、3.47 → 5.15（UD-Q4_K_XL）。VRAM を 24 GB に制限した場合
  （32K コンテキスト、512 トークン）: code 179.1 → 222.1 / 163.6 → 202.6、edit 290.9 → 307.1 / 229.0 → 240.5、日本語は同じ。
  L-Q4_0 の短い英語の答えは −0.9%（132.2 → 131.0、3 回の中央値。そこでは DFlash 2 と NextN の差が数 % しかなく、
  試すコストが出る）。ファイル全体と一緒に VRAM に
  載る必要があります。FFN が収まらないとき（16 GB のカード: FFN がさらに 1.3 GB RAM へ押し出され −22〜−37%）は、
  起動時にエンジンが外します（「dflash: dropped」。`STRATA_Q35_DFLASH_KEEP=1` で残す）。NVIDIA の GPU 1 枚のみ
  （層の分割では使わない。AMD は未検証）。`STRATA_Q35_DFLASH_PICK=1` / `2`: 常に DFlash 2 / 常に NextN（比較用）。
- **画像。** 設定に `vision` があれば（セットアップが書く）画像を読みます。OpenAI の `image_url`、Anthropic の `image`
  ブロックで渡します。画像の行はその 2 次元の格子の位置を取り（interleaved M-RoPE。区分は GGUF から読む）、画像のあとの
  文字はそこから続きます。画像 1 枚は 0.3〜0.6 秒ほど（225〜300 行）。 文字だけの要求は変わりません（前と同じトークン）。設定:
  [docs/SETTINGS.ja.md](SETTINGS.ja.md#qwen38-27b-の画像)。
- **まだないもの:** 複数 GPU へのレイヤー分割、AMD（コンパイルは通る。未検証）、AMD での画像。（v1.3.277 から
  Qwen3.8-Flash-Next と MoE の qwen35 の Qwen3.5-122B-A10B、Ornith-1.5-35B-A3B、Cyber-Tiel は `abyss-vision` で画像を読みます:
  [SETTINGS](SETTINGS.ja.md#qwen35--38-の-moe-モデルの画像)。Ornith-1.5-122B は未確認です。）

## Ternary Bonsai 2.5 27B（ベータ）

エンジンは prism-ml の [Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)（Apache-2.0）も
動かします。Qwen3.8-27B（dense の `qwen35`。[Qwen3.8-27B](#qwen38-27bdense) と同じ形）の重みを 3 値（-1 / 0 / 1、128 個に
FP16 のスケール 1 つ）にして、ブロックごとの Hadamard の基底で持つモデルです。2 つのファイルは同じ重みです:
`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`（6.23 GB、PTQ1_0 = 1 バイトに 3 値 5 個、MTP ブロックつき）と
`Ternary-Bonsai-2.5-27B-Q2_0.gguf`（7.67 GB、Q2_0、MTP ブロックなし）。`./setup-deepseek.sh --model bonsai27b` が PTQ1_0 の
ファイルを入れて pack を作ります（`--quant Q2_0` でもう一方）。v1.3.277 から画像も読みます
（リポジトリの BF16 の mmproj。中身は Qwen3.8-27B のものと同じテンソルで、量子化されていない: [SETTINGS](SETTINGS.ja.md#qwen38-27b-の画像)）。

- **動かし方。** GGUF の `prism.hadamard.*` が、どの重みを回したかを書いています（401 本: すべての射影、FFN、head。1,024 個の
  ブロック、幅 5,120 / 6,144 / 17,408 の符号）。エンジンは積の前に活性化を回し（`x' = H (S . x)`。`ssm_out` は delta-net の
  出力の並べ替えも）、埋め込みの行は引いたあとに戻し、F32 の `ssm_alpha` / `ssm_beta` の行は読み込み時に一度回します。変換は
  FP32 で正確で（1/32 は 2 のべき）、積が読む q8_1 への量子化と一緒に 1 つのカーネルでします。トークン経路、プロンプト経路
  （PTQ1_0 / Q2_0 は自前の int8 GEMM）、検証窓、CPU レーン（RAM に置いた FFN の行）のすべてで回します。MTP ブロック
  （`blk.64`、Q4_0）は回していないので、そのまま NextN の経路で下書きします。
- **品質。** 2 つのファイルは同じ 3 値の重みになり（269 億個すべてと、スケール・F32 のテンソルを比べた。
  `recipes/bonsai27b/cmp_formats.py`）、トークン経路のロジットも同じです（英語・日本語・コードの 3,071 位置で KL 0.000000）。
  プロンプト経路とトークン経路: KL 0.00015、同じ最上位トークン 99.4%。同じ位置で Qwen3.8-27B の Q8_0 と比べると KL 0.405、
  同じ最上位 75.6%、nll 2.021（Q8_0 は 1.671。unsloth の UD-Q4_K_XL は KL 0.0067、96.4%）。モデルカードはタスクの成績が FP16 に
  近いとしています。元のモデルとの KL は、3 値に合わせて学習し直したモデルが元からどれだけ離れたかで、タスクの品質ではありません。
  英語・日本語・コード・ツール呼び出し・推論ありの貪欲の回答は正しいです。
- **速さ**（RTX 5090、iGPU なし、4K のプロンプト + 512 トークン、3 回の中央値。`bench/bonsai/speed.txt`）:

  | ファイル | 生成、MTP あり | 生成、下書きなし | プロンプト tok/s | VRAM 最大 |
  |---|---|---|---|---|
  | PTQ1_0 | **185.3**（採用 82%） | 125.5 | 3,162 | 11.8 GB |
  | Q2_0 | （MTP ブロックなし） | 130.6 | 3,313 | 13.0 GB |
  | Qwen3.8-27B UD-Q4_K_XL（比較用） | 137.4 | 76.8 | 3,105 | 21.5 GB |
  | PTQ1_0、上限 12 GB | 185.7 | | 3,154 | 8.8 GB |
  | PTQ1_0、上限 8 GB | 178.6 | 125.4 | 3,069 | 7.5 GB |
  | UD-Q4_K_XL、上限 12 / 8 GB | 28.0 / 15.6 | | 1,479 / 638 | |

  上限なしの VRAM 最大にはプロンプト経路のバッファが入っています（空きの VRAM から大きさを決める）。prism-ml のカード（自前の
  llama.cpp のフォーク、RTX 5090）: 下書きなし約 163〜174 tok/s、MTP 3 個で 305、2K のプロンプト約 4,200 tok/s。エンジンの
  3 値の GEMV はまだそれより遅く（トークン経路で 1 トークン約 8.3 ms。3 値はレジスタで復号）、速いカーネルが次の課題です。
- **メモリ。** ファイル全体を VRAM に置くときに文脈ごとに要る GPU の大きさ（PTQ1_0、MTP あり、F16 の KV、4K のプロンプト。
  RTX 5090 で上限をかけて計測）: 8K で 8 GB、32K で 9.5 GB、64K で 12 GB、128K で 16 GB（それぞれ生成 179〜187 tok/s。CPU に
  あるのは 1 層の最後の 1,024 行だけ）。セットアップは GPU に入るいちばん長い文脈を書きます（Q2_0 は +1.4 GB）。それより小さいと、
  多くの層の FFN の行を RAM に置いて CPU で計算します（CPU レーンは PTQ1_0 を読み、down の入力の自分の分を自分で回す）。
  動きますが遅く、9 GB で 32K は 30.5 tok/s、11 GB で 64K は 64.8 です。KV を必要なときに取る仕組みが、128K の使っていない分を
  文脈が伸びるまで FFN に貸します。長いプロンプト（上限なし）: 32K は 3,005 tok/s、そのあと生成 127.2。64K は 2,634、そのあと
  88.2（下書きなしで 74.5）。
- **まだないもの:** 画像（リポジトリに変換器のファイルがない）、AMD（コンパイルは通る。未検証）、複数 GPU への層の分割、DFlash 2
  下書き役（Qwen3.8-27B 用のもの。このモデルでは試していない）。Q2_0 のファイルは下書きしません（n-gram の下書きだけ）。

## Loyal 6GB（ベータ）

エンジンは LoyalAI の [Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb)（Apache-2.0、「最初のチェックポイント」）も
動かします。Qwen3.8-27B を 3 値の重みで学習し直し、[Ternary Bonsai](#ternary-bonsai-25-27bベータ) と同じくブロックごとの
Hadamard の基底で持つモデルで、ファイルは `loyal-6gb.gguf`（6.16 GB）の 1 つです。`./setup-deepseek.sh --model loyal6gb` が
それを入れ（コミット `0508997e` に固定）、横に PTQ1_0 の写しを作り、その写しから pack を作り、下書き用のブロックも用意します。
文字だけです。

- **Ternary Bonsai との違い。** 3 値の重みは PTQ1_0 ではなく ggml の TQ1_0（256 個を 54 バイト）です。中身は同じ（1 バイトに
  3 値 5 個、FP16 のスケール）で並び方だけが違うので、`tools/tq1_repack.py` が TQ1_0 のブロック 1 つを、同じスケールの PTQ1_0
  のブロック 2 つに書き直します（値は 1 ビットも変わらない。`tools/test_tq1_repack.py`。6.16 → 6.35 GB、約 1.5 分）。これで
  エンジンの PTQ1_0 の経路がすべてそのまま読めます。符号の付け方は `explicit-post` です: 符号は Hadamard のあとに掛けます
  （`x' = S . (H x)`。モデルの llama.cpp パッチと同じ）。エンジンはトークン経路、プロンプト経路、検証窓、CPU レーンのすべてで
  そこに掛けます。F32 の `ssm_alpha` / `ssm_beta` の行（ファイルでは F16、読み込み時に F32 に広げる）も、読み込み時に一度
  同じ変換をします。head（Q3_K）と埋め込み（Q2_K）は回していません。ファイルの見出しには NextN の層があると書いてありますが、
  中身はありません。そこでエンジンは Qwen3.8-27B の NextN ブロック（unsloth の `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`。ディスクで
  1.37 GB、VRAM に載るのは 254 MB）で下書きします。
- **品質。** このモデルのパッチを当てた llama.cpp とは比べていません。プロンプト経路とトークン経路: 英語・日本語・コードの
  3,070 位置で KL 0.00023、同じ最上位トークン 99.45%（Ternary Bonsai は 0.00015、99.4%）。CPU レーン（FFN の行を RAM に置く。
  上限 7 GB）と GPU: KL 0.00023、99.3%。同じファイルを符号を変換の前に掛ける順（`explicit`）で読むと nll は 2.30 でなく 14.2 に
  なります。順番が効いていて、今の順が正しいということです。英語・日本語・コード・ツール呼び出し・推論ありの貪欲の回答は
  正しく、下書きのありなしで同じです。
- **速さ**（RTX 5090、iGPU なし、4K のプロンプト + 512 トークン、3 回の中央値、文脈 128K）:

  | ファイル | 生成、NextN の下書きあり | 生成、下書きなし | プロンプト tok/s | VRAM 最大 |
  |---|---|---|---|---|
  | Loyal 6GB（PTQ1_0 の写し） | **144.1**（採用 66%） | 120.9 | 3,734 / 3,842 | 20.0 / 19.0 GB |
  | Ternary Bonsai PTQ1_0（自分の MTP ブロック） | 185.3（82%） | 125.5 | 3,162 | 11.8 GB |
  | Loyal 6GB、上限 8 / 9.5 / 12 / 16 GB（8K / 32K / 64K / 128K、1 回ずつ） | 149.9 / 149.4 / 149.8 / 149.5 | | 2,880〜2,896 | 7.7〜9.7 GB |

  借りたブロックは Qwen3.8-27B 用で、このモデルの状態では学習していないので、採用は Ternary Bonsai の自前のブロックより
  少なめです。上限なしの VRAM 最大には、128K の文脈の KV キャッシュ 8 GB 全部と、プロンプト経路のバッファが入っています
  （どちらも空きの VRAM から大きさを決める）。
- **メモリ。** 要る GPU の大きさは Ternary Bonsai と同じです（下書きのブロックつき。どれも CPU にあるのは 1 層の最後の
  1,024〜2,048 行だけ）: 8K で 8 GB、32K で 9.5 GB、64K で 12 GB、128K で 16 GB。それより小さいと、Ternary Bonsai と同じく
  CPU レーンが多くの FFN の行を計算するので遅くなります。
- **サンプリング。** カードの値です: temperature 1.0、top-p 0.95、top-k 20。カードはツール呼び出しのある会話に presence
  penalty 1.5 を勧めていますが、セットアップは入れません（モデルがそのまま繰り返すべき名前やコードが変わることがある）。
  使うときはリクエストで `presence_penalty` を送るか、設定ファイルの `sampling` に足してください。
- **まだないもの:** このモデルのパッチを当てた llama.cpp との比較、AMD（コンパイルは通る。未検証）、画像（リポジトリに変換器が
  ない）、複数 GPU への層の分割。

### Loyal 6GB CHiPS-Abliterated（ベータ）

Kujirachan の [Loyal-6GB-CHiPS-Abliterated-GGUF](https://huggingface.co/Kujirachan/Loyal-6GB-CHiPS-Abliterated-GGUF)
（Apache-2.0、プレビュー。LoyalAI 公式ではありません）。Loyal 6GB の 6 つのテンソルを CHiPS で書き換えて、拒否を減らした
モデルです（attention / linear attention の 19・30・35・36・38 層の出力と `blk.35.ffn_down`）。ほかのテンソルとヘッダーは
LoyalAI のものとバイト単位で同じです。`./setup-deepseek.sh --model loyal6gb-chips` で入ります（コミット `69fc5ea8` に固定）。
手順は Loyal 6GB と同じで、PTQ1_0 の写し、pack、Qwen3.8-27B の NextN ブロックを用意します（Loyal 6GB やもう一方のファイルで
すでに確かめたものがあればリンクし、ダウンロードし直しません）。

- **2 つのファイル。** `TQ1_0`（既定、6.16 GB）: すべての重みが 3 値のまま。書き換えは 3 値に丸めて入っています。
  `Q8_0-edits`（`--quant Q8_0-edits`、6.37 GB）: 書き換えた 6 つを同じ回転の基底の Q8_0 で持ち、書き換えがほぼそのまま残ります。
  エンジンはどちらもそのまま読みます（Hadamard の回転は入力にかけるので、重みの型を問いません）。
- **測定**（RTX 5090、iGPU なし。KL は英語・日本語・コードの同じ 3,071 位置。速さは 4K のプロンプト + 512 トークン、3 回の中央値、
  文脈 8K。元のモデルと同じ回で並べて測定）:

  | ファイル | プロンプト経路とトークン経路 | 元のモデルとの差（トークン経路） | nll | 生成、NextN で下書き / なし | プロンプト tok/s | VRAM 最大 |
  |---|---|---|---|---|---|---|
  | Loyal 6GB（元） | KL 0.00025、99.19% | - | 2.196 | 176.2 | 2,534 | 12.0 GB |
  | CHiPS `TQ1_0` | KL 0.00026、99.22% | KL 0.0142、同じ最上位 94.8% | 2.207 | 183.7 / 135.5 | 2,970 | 12.0 GB |
  | CHiPS `Q8_0-edits` | KL 0.00025、99.22% | KL 0.0075、96.3% | 2.200 | 180.8 | 2,683 | 12.2 GB |

  上限 8 GB（8K）では `TQ1_0` で 173.2 tok/s（7.7 GB）。英語・日本語・コード・ツール呼び出しの貪欲の回答は、どちらのファイルも
  正しく返りました。拒否の減り方そのものはここでは測っていません。カードによると、有害なリクエスト 90 件で明示的な拒否は
  0 件（元は 58 件）、まだはぐらかす返答が 16 件です。
- **使うときの注意。** 元のモデルが断るリクエストにも答えます。カードのとおり、研究用、またはそれを理解したうえで使う人向けです。
  まだないもの: AMD、LoyalAI のパッチを当てた llama.cpp との比較。

## Qwen3.5-9B QSA

自宅で学習した QSA indexer を足した Qwen3.5-9B です（indexer の形は higa2515 の Qwen3.8-27B-QSA と同じ。
[設定項目](#設定項目)の `STRATA_Q35_QSA` を参照）。ファイルは [zephel01/Qwen3.5-9B-QSA-GGUF](https://huggingface.co/zephel01/Qwen3.5-9B-QSA-GGUF)
の `Qwen3.5-9B-QSA-Q4_K_M.gguf` と `Qwen3.5-9B-QSA-Q8_0.gguf`（BETA）。v1.3.163 から
`./setup-deepseek.sh --model qwen35-9b-qsa` で入れられます（[まとめてセットアップ](#まとめてセットアップ)）。
full attention の 8 層のうち 3 層は dense のまま、ほかの 7 層は 4,099 セルを超えると indexer が選んだ上位 1,024 個の
4 セルブロックと自分のブロックだけに attention します。これはファイルのメタデータに書いてあります: 3 層の
`attention.compress_ratios` が 0（indexer テンソルもない）、`attention.indexer.top_k` が 4096。エンジンはこの 2 つを
読みます（v1.3.160 の次のコミットから。v1.3.157〜160 はこのファイルを全部 dense で動かす）。起動時の行の最後に
`dense attention layers: 3` と出ます。

```bash
.venv/bin/python tools/iq_pack.py --gguf Qwen3.5-9B-QSA-Q4_K_M.gguf --out pack
build-cuda/abyss --glm-pack pack --max-context 131072 --prefill auto
```

- **メモリ**（RTX 5090、MTP の下書きあり、ファイル全体を VRAM に置く）: GPU メモリの最大は文脈 32K / 64K / 128K で
  11.2 / 12.4 / 14.9 GB。そのうち 4 GB はプロンプト経路のバッファ（VRAM の空きが少ないと小さくなる）。ホストの RAM は 7.0 GB。11 GB に制限しても（`STRATA_GLM_VRAM_GB=11`）
  128K の文脈は動く: 最大 10.7 GB、FFN のうち 0.77 GB を RAM に置き、decode 245 tok/s。
- **速度**（RTX 5090、128K のチャットのプロンプト + 256 トークン、MTP の下書きあり、各 2 回。dense は同じファイルに
  `STRATA_Q35_QSA=0`）: decode 132 → 240 tok/s（1.81 倍）、プロンプト 6,018 → 5,546 tok/s（−8%）。
- **品質**（teacher-forced。学習に入れていない 128K のサンプル 8 本の最後の 1,024 トークン。同じファイルの dense と nll を比べる）:
  コード +0.6 / +1.0%、英語 −0.1 / +1.2%、日本語 +0.9 / +3.1%、エージェントの記録 +0.6 / +2.8%。平均 KL は agent を除いて
  0.032（含めて 0.042）。125K のニードル（秘密 3 つ + 関数の値、thinking あり）: 4/4。
- 制限は 27B の QSA ファイルと同じです: `--kv` と画像入りのリクエストでは dense。`STRATA_Q35_QSA=0` でファイルを dense で動かせます。
- AMD（HIP）: v1.3.170 から QSA が動きます（それまでは dense。issue #51 で RX 9070 XT の計測をいただきました）。Radeon 8060S
  （gfx1151、iGPU だけ）、128K のチャットプロンプト + 256 トークン: decode 30.3 → 48.1 tok/s（1.59 倍）、プロンプト 326 → 509〜585 tok/s。
  32K は decode +8%、プロンプト +11%。8K は同じ。5090 の QSA との KL は、dense 同士（5090 と 8060S）の KL と同じ大きさ。
  32K / 60K / 100K のニードル 4/4。
- このファイルは llama.cpp では読み込めません（`wrong number of tensors`。qwen35 の読み込みが indexer テンソルを知らないため）。

## Ornith-1.5-9B QSA

同じ QSA indexer を [ornith-ai/Ornith-1.5-9B](https://huggingface.co/ornith-ai/Ornith-1.5-9B) に載せたものです（構造・形・トークナイザは
Qwen3.5-9B と同じ。3 層は dense、top_k 4096）。ファイルは [zephel01/Ornith-1.5-9B-QSA-GGUF](https://huggingface.co/zephel01/Ornith-1.5-9B-QSA-GGUF)
の `Ornith-1.5-9B-QSA-Q4_K_M.gguf`（5.9 GB、既定）と `Ornith-1.5-9B-QSA-Q8_0.gguf`（9.9 GB）（BETA）。v1.3.166 から
`./setup-deepseek.sh --model ornith-9b-qsa` で入れられます。GGUF には Ornith 自身のチャットテンプレートが入っています。文字だけで、
下書きはファイル自身の NextN ブロックです。[Qwen3.5-9B QSA](#qwen35-9b-qsa) に書いたことはそのまま当てはまります（同じエンジンの経路、同じ制限）。

- **メモリ**（RTX 5090、制限なし）: GPU メモリの最大は 32K / 64K / 128K で 11.2 / 12.4 / 14.9 GB。Qwen3.5-9B QSA と同じです。
  VRAM を制限した計測は Ornith では行っていません。形も最大値も同じなので、セットアップは Qwen3.5-9B QSA の表（11 GB の GPU、128K の文脈）を使います。
- **速度**（128K のプロンプト、Q4_K_M、MTP の下書きあり。dense は同じファイルに `STRATA_Q35_QSA=0`）: decode 138.1 → 214.8 tok/s
  （1.56 倍。MTP の採用率は dense 86.6% → QSA 82.8%、プロンプト 1 本）、プロンプト −7.9%。
- **品質**: 128K での dense との KL は 0.141（Q4_K_M。Qwen3.5-9B QSA は 0.032）。量子化だけの KL は 0.318 で Qwen の 0.072 に対し、
  比は同じ（0.44）。Ornith 自体が 128K で敏感なモデルです。125K のニードル: 4/4。
- このファイルは llama.cpp では読み込めません（indexer テンソルのため。Qwen3.5-9B QSA と同じ）。

## MiMo-V2.6-Distill-Qwen-9B

Xiaomi の [MiMo-V2.6-Distill-Qwen-9B](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B)（Qwen3.5-9B の SFT、MIT。構造・形・
トークナイザは同じ）を、[bartowski の GGUF](https://huggingface.co/bartowski/MiMo-V2.6-Distill-Qwen-9B-GGUF) から dense の qwen35 経路で動かします。
v1.3.168 から `./setup-deepseek.sh --model mimo-9b` で入れられます（既定は Q4_K_M、ほかに Q8_0。サンプリングは GGUF の値:
temperature 0.6、top_p 0.95、top_k 20）。文字だけです。

- **チャットテンプレート**: MiMo v2.6 のもの。プロンプトは `<|im_start|>assistant\n` で終わり、`<think>` はモデル自身が書きます。
  v1.3.168 から、サーバーはこの最初の `<think>` を reasoning の始まりとして扱います（それまでは `reasoning_content` の先頭に
  `<think>` の文字が入っていました）。ツール呼び出し（`<tool_call><function=...>`）は `tool_calls` で返り、ストリーミングでも
  返ります。`enable_thinking: false` も使えます。
- **下書き**: ファイルに NextN ブロックはありません。Qwen3.5-9B 自身のブロックが MiMo の下書きに使え、採用率は 76〜78%
  （Qwen3.5-9B 自身のファイルでは 83〜87%）。そのブロックだけを入れた GGUF を、モデルの GGUF の横の `MTP/` に置けば
  エンジンが自分で使います（セットアップがそこに置きます）。`STRATA_GLM_MTP_GGUF=<ファイル>` でも指定できます。
- **速度**（RTX 5090、Q4_K_M、チャットのプロンプト + 256 トークン、各 2 回。2 回とも同じ出力）:

  | | 4K 生成 | 32K 生成 | 4K / 32K プロンプト |
  |---|---|---|---|
  | MiMo、下書きブロックなし（n-gram の下書き） | 217 tok/s | 186 tok/s | 8,335 / 9,031 tok/s |
  | MiMo + Qwen3.5-9B のブロック | 273 tok/s | 228 tok/s | 7,914 / 8,688 tok/s |
  | Qwen3.5-9B Q4_K_M（自分のブロック） | 313 tok/s | 247 tok/s | 7,879 / 8,740 tok/s |

  128K のプロンプトでは、生成がブロックなし 117.5 tok/s、あり 126.0、プロンプトは 6,322 / 6,156 tok/s。
- **メモリ**（制限なし）: GPU メモリの最大は文脈 32K で 11.17 GB、128K で 14.27 GB（下書きブロックありで 15.11 GB）。ホストの RAM は 7.1 GB。
  Qwen3.5-9B と同じなので、セットアップは Qwen3.5-9B QSA の GPU の表（128K まで 11 GB。Qwen で制限して計測）を使います。

## MiMo-V2.6-Distill-Qwen-9B QSA

[MiMo-V2.6-Distill-Qwen-9B](#mimo-v26-distill-qwen-9b) に [Qwen3.5-9B QSA](#qwen35-9b-qsa) の indexer をそのまま足したものです
（BETA、zephel01/MiMo-V2.6-Distill-Qwen-9B-QSA-GGUF、Q4_K_M か Q8_0）。MiMo は Qwen3.5-9B の SFT で形が同じなので、Qwen3.5-9B で
学習した indexer がそのまま載ります（QSA は同じ 7 層、層 3 は dense、`top_k` 4096）。MiMo では学習していません。MiMo の重み・
キー・チャットテンプレートは bartowski のファイルのままで、足したのは indexer のテンソル 35 本と QSA のキーだけです。
v1.3.170 から `./setup-deepseek.sh --model mimo-9b-qsa` で入れられます。下書きブロックは `--model mimo-9b` と同じく借りたものを
`MTP/` に置きます。文字だけです。`STRATA_Q35_QSA=0` で同じファイルを dense で動かせます。

- **品質**（128K。Qwen3.5-9B QSA と同じ評価用の 8 本の最後の 1,024 トークンを teacher-forced で採点し、同じファイルの dense と比べる）:
  エージェントの 2 本を除いた KL の平均は Q4_K_M 0.124、Q8_0 0.105（2 本を含めると 0.234 / 0.213）。nll の差の平均は +0.2% / +0.6%。
  Qwen3.5-9B QSA は 0.032、Ornith で学習し直した Ornith-1.5-9B QSA は 0.141。dense より +2% を超えたのは、Q4_K_M の英語 2（+4.8%）と
  エージェント 3（+2.1%）、Q8_0 のエージェント 3（+2.5%）です。
- **125K のニードル**（埋め込んだタグ 3 つ + 関数の値、サーバー経由、thinking あり）: Q4_K_M は QSA・dense とも 4/4。Q8_0 は両方 3/4 で
  答えも同じ（関数の値を考えずに答えて外した）。タグの名前は `BUILD_TAG_*` です。`SECRET_*` だと MiMo は引用を断ります。
- **速さ**（RTX 5090、129,872 トークンのチャットのプロンプト + 256 トークン、借りた下書きブロックあり、各 2 回で同じ出力）:

  | | dense の生成 | QSA の生成 | プロンプト dense / QSA |
  |---|---|---|---|
  | Q4_K_M | 126.4 tok/s | **208.0 tok/s**（1.65 倍） | 6,155 / 5,665 tok/s |
  | Q8_0 | 124.2 tok/s | **180.7 tok/s**（1.45 倍） | 6,248 / 5,742 tok/s |

  32K（QSA）では 287.8 tok/s（Q4_K_M）、226.2（Q8_0）。indexer なしの MiMo は 227.1。
- **メモリ**（GPU のピークは nvidia-smi。制限は `STRATA_GLM_VRAM_GB`）: 制限なしで 32K / 128K が 11.67 / 15.36 GB（Q4_K_M）、
  14.65 / 18.34 GB（Q8_0）。Q4_K_M を制限すると、32K は 11 GB で全部 VRAM に載り 268 tok/s。128K は 11 GB では FFN の 1.32 GB が
  RAM に回って 145 tok/s に下がり、12 GB で 206 tok/s（ピーク 11.24 GB）、13 GB で全部 VRAM に載ります。Q8_0 の 128K は 15 GB で
  181 tok/s。Qwen3.5-9B QSA は 11 GB で 128K が同じ速さで動きますが、MiMo では借りた下書きブロックと検証の窓がその分を使います。
  そのためセットアップの表は 32K が 11 GB、128K が 12 GB です（Q8_0 は 3.7 GB 多く）。
- llama.cpp では読み込めません（`wrong number of tensors; expected 462, got 427`）。

## SenseNova-Loop-9B

SenseNova-Loop-9B（Apache-2.0）は、ループする Qwen3.5-9B です。32 ブロックを 56 層として回し（1 周目のすぐあとにブロック 4〜27 を
もう一度通る）、ループ部分の残差を 2 本の流れの mHC（サブ層ごとの小さなルーター: 入力ゲート 2 つ、出力ゲート 2 つ、Sinkhorn で
二重確率にした 2x2 の混合）で運びます。v1.3.169 から、[guideboardlabs の GGUF](https://huggingface.co/guideboardlabs/SenseNova-Loop-9B-GGUF)
（llama.cpp の arch は `sensenova_loop`）を dense の qwen35 経路で動かせます。`./setup-deepseek.sh --model sensenova-loop-9b` で入れられます
（既定は Q4_K_M、ほかに Q3_K_M / Q4_0 / Q8_0。サンプリングは GGUF の値: temperature 1.0、top_p 0.95）。v1.3.277 から画像も読みます
（sensenova の F16 の mmproj を `abyss-vision` で。Qwen3.5 と同じ: [SETTINGS](SETTINGS.ja.md#qwen35--38-の-moe-モデルの画像)。画像の行はループの経路でも
M-RoPE の位置を取り、新聞の見出しを一字一句読み、写真を英語と日本語で説明した）。

- **動き方**: 2 周目は 1 周目の重みを読みますが、KV の行と線形 attention の状態は自分のものを持ちます（56 層それぞれ別）。
  RoPE はファイルどおり YaRN（262,144 の 2 倍）。GPU 1 枚で動きます（層の分割はまだ）。FFN は VRAM に置きます。
  NextN ブロックはないので、n-gram の下書きを使います。
- **参照との比較**（モデル自身の llama.cpp fork、GuideboardLabs/llama.cpp-sensenova-loop、CUDA。教師強制の log-softmax で
  KL(fork || Abyss)）:

  | | en | ja | zh | code | 5K の code（プロンプト経路） |
  |---|---|---|---|---|---|
  | Q4_K_M | 0.0091 | 0.0093 | 0.0060 | 0.0050 | 0.0080 |
  | Q3_K_M / Q4_0 / Q8_0 | 0.0027 / 0.0012 / 0.0010 | 0.0042 / 0.0013 / 0.0011 | | 0.0011 / 0.0002 / 0.0004 | 0.0031 / 0.0015 / 0.0017 |

  Q4_K_M の値は、このエンジンがどの Q4_K_M ファイルでも出す水準です（plain な Qwen3.5-9B Q4_K_M と llama.cpp の比較で 0.0085）。
  6K の日本語文書では 0.131 で、ほぼすべてが数字の表の中の 10 か所ほどから来ます。同じ所で fork 自身の CPU と CUDA を比べると
  0.265 です（位置ごとの中央値は 0.0014、Abyss は 0.0012）。
- **速度**（RTX 5090、チャットのプロンプト + 256 トークン greedy、n-gram の下書き。各 2 回、同じ出力）:

  | | 4K 生成 | 32K 生成 | 128K 生成 | 4K / 32K / 128K プロンプト |
  |---|---|---|---|---|
  | Q4_K_M | 102.3 tok/s | 96.6 tok/s | 62.6 tok/s | 5,120 / 5,045 / 3,553 tok/s |
  | Q4_K_M、下書きなし | 100.1 | 90.1 | | |
  | Q4_0 | 120.3 | 101.1 | | 5,525 / 5,542 |
  | Q3_K_M | 109.3 | 98.1 | | 4,604 / 4,545 |
  | Q8_0 | 80.1 | 75.4 | | 5,285 / 5,138 |

  Qwen3.5-9B の 32 層に対して 56 層あるので、速さは Qwen3.5-9B のおよそ半分です。
- **メモリ**（Q4_K_M）: 制限なしでは GPU メモリの最大が 8K / 32K / 64K / 128K で 10.2 / 12.0 / 13.8 / 17.3 GB。増える分の大半は
  プロンプト経路のバッファで、エンジンは空いている VRAM から大きさを決めます。`STRATA_GLM_VRAM_GB` で 10 / 12 / 14 GB に制限すると、
  32K / 64K / 128K で 8.4 / 10.2 / 13.8 GB になり、生成の速さは同じです（プロンプトは最大 8% 遅くなります）。ホストの RAM は 6.9 GB。
- **日本語**: 8 問（説明、ビジネスメール、コード、助言、歴史、算数、翻訳、物語）はすべて日本語で答えます。考える部分はおもに英語です。
  一部の回答に中国語の語が少し混じります（气也没有、量子比特、持续、最后一次。8 問中 3 問。`STRATA_LANG=ja-en` では 2 問で、
  日本語でも使う文字は文字の種類で絞る設定では止められません）。英単語（"consideration"）も 1 つ混じりました。上の KL から、
  これは移植ではなくモデル自身の癖です。
- 決定的モード（`STRATA_DETERMINISTIC=1`）では、何度動かしても同じ出力になります。

## Laguna-S-2.1

v1.3.140 から、エンジンは poolside の [Laguna-S-2.1](https://huggingface.co/unsloth/Laguna-S-2.1-GGUF)（`laguna`、118B の
MoE、1 トークンあたり約 8B が動く）を qwen35moe の層経路で動かします。`./setup-deepseek.sh --model laguna --download-model`
が unsloth の UD-IQ4_XS（58 GB）を入れます。RTX 5090 を 16 / 24 / 32 GB に制限: 生成 v1.3.142 から 42.5 / 50.9 / 60.6 tok/s（v1.3.140 では
36.3 / 41.4 / 47.4。llama.cpp 32.0 / 38.1 / 43.2）、プロンプト 859 / 1,005 / 1,174（318 / 391 / 470）、llama.cpp との KL 0.024
（llama.cpp 自身の CPU と CUDA の差と同じ）。NextN ドラフターはなく、v1.3.142 から n-gram の下書きが有効です。詳しくは [docs/laguna](laguna/README.ja.md)。

## MemT-1.0-Nano（ネイティブのメモリ、ベータ）

v1.3.204 から、エンジンは MemTensor の [MemT-1.0-Nano](https://huggingface.co/MemTensor/MemT-1.0-Nano)（Apache-2.0）を、
そのモデル自身のメモリつきで動かします（NVIDIA）。骨格は Qwen3.6-35B-A3B（qwen35moe の経路。形は Ornith-1.5-35B-A3B と同じ）で、
10 層あるフルアテンションの層それぞれにメモリのブロックがあります。メモリは 1 層あたり 16 x 256 x 256 個の FP32 の状態
（全部で 40 MiB）です。モデルは答えるあいだこれを読み、ターンの終わりにそのターンを書き込みます（ターンをモデルに流し直す）。
1 回話した事実を、それを含まない新しい会話で聞けます。

コマンド 1 つで入ります（NVIDIA、GPU 1 枚。CUDA ツールキットと trench-gguf は要りません。nvcc がなければビルド済みのエンジンを使います）:

```bash
./setup-deepseek.sh --model memt-nano --download-model
```

私たちの Q4_K_M（[zephel01/MemT-1.0-Nano-Q4_K_M-GGUF](https://huggingface.co/zephel01/MemT-1.0-Nano-Q4_K_M-GGUF) の
`MemT-1.0-Nano-Q4_K_M.gguf`、22.1 GB。Hugging Face の SHA-256 で確かめます）をダウンロードし、pack を作り、下の設定と MemT の
generation_config のサンプリング（temperature 0.7、top_p 0.95、top_k 40）で `abyss-memt-nano-q4_k_m.json` を書きます。もっと
小さい GPU では、入りきらないエキスパートが RAM に置かれ、一部を CPU レーンが計算します。RTX 5090（OCuLink Gen4 x4）+ RAM 123 GB を
`STRATA_GLM_VRAM_GB` で小さい GPU に見立て、4K のプロンプト + 512 トークン、3 回の中央値:

| GPU | 生成 tok/s（メモリなし / あり） | プロンプト tok/s（なし / あり） |
| --- | ---: | ---: |
| 32 GB（全部 VRAM） | 298.2 / 270.0 | 8,847 / 8,373 |
| 16 GB | 256.2 / 244.3 | 4,219 / 4,193 |
| 12 GB | 237.1 / 211.8 | 3,620 / 3,575 |
| 8 GB | 184.2 / 175.3 | 2,846 / 2,804 |
| RTX 3090（24 GB、USB4 3.8 GB/s。RAM の置き場 20 GB、エキスパートは全部 VRAM） | 147.8 / 140.4 | 3,209 / 3,009 |

8 GB のとき、RAM に置いたエキスパートは 17.7 GB でした。RAM 32 GB の PC と DDR5 のデスクトップでは測っていません。

自分で作る場合 - 変換（`tools/memt_convert.py`。Abyss 自前の読み書きで、llama.cpp・safetensors・torch は使いません）。`--meta` は、キーとトークナイザーを写す
同じ系統の GGUF で、Ornith-1.5-35B-A3B の Q4_K_M を使います（`./setup-deepseek.sh --model ornith35` がダウンロードします）。
メモリのブロックは BF16 / F32 のままです（0.9 GB）。

```bash
# Q8_0（37.8 GB）: numpy だけ
.venv/bin/python tools/memt_convert.py <MemT-1.0-Nano のフォルダ> MemT-1.0-Nano-Q8_0.gguf --meta=Ornith-1.5-35B-Q4_K_M.gguf
# Q4_K_M（22.1 GB）: テンソルごとの型は Ornith の Q4_K_M と同じ。k-quant は trench-gguf の GPU 量子化で
.venv/bin/python tools/memt_convert.py <MemT-1.0-Nano のフォルダ> MemT-1.0-Nano-Q4_K_M.gguf --meta=Ornith-1.5-35B-Q4_K_M.gguf \
  --types-from=Ornith-1.5-35B-Q4_K_M.gguf --gpuq=<trench-gguf>/gpuq/libgpuq_cuda.so
.venv/bin/python tools/iq_pack.py --gguf MemT-1.0-Nano-Q4_K_M.gguf --out <dir>/pack
```

設定（setup が書きます。手で書く場合）: `"args": ["--glm-pack", "<dir>/pack", "--max-context", "16384", "--prefill", "auto"]`、`"tokenizer": "<dir>/pack/tokenizer"`。
サーバーは `--engine strata` で起動します。`memory` のない要求は骨格だけで答えます（Qwen3.6-35B-A3B と同じ答え方）。

サーバーのメモリの API（メモリはファイル `STRATA_MEMT_DIR/<id>.safetensors`、既定は `~/.abyss/memt`。id は英数字と `.` `_` `-` で 1〜128 文字）:

| 要求 | すること |
| --- | --- |
| チャットの要求（OpenAI の `/v1/chat/completions`、Anthropic の `/v1/messages`）に `"memory": {"id": "<id>", "commit": true}`（Anthropic は `metadata.memory` も可。`"memory": "<id>"` は読むだけ） | 答えはそのメモリを読みます（ファイルがまだなければ空のメモリ）。`"commit": true` なら、答えのあと（finish が `stop` か `length`）、要求の最後のユーザー発言と答えをメモリに書き、ファイルに保存します。返事に `"memory": {"id", "committed_tokens", "updated"}` が付きます。書いたターンは、次から送らなくてかまいません |
| `POST /v1/memory/<id>/documents` `{"text": "..."}` | 文章を文書としてメモリに書き（2,048 トークンごとの区切り）、保存します |
| `GET /v1/memory` | 保存したメモリの一覧（id、バイト数、更新時刻） |
| `POST /v1/memory/<id>/delete` | ファイルを消します（読むのもやめます） |

ファイルは MemT の `save_state` と同じ並びです（`memory.<層>` F32 [1, 16, 256, 256]、`format` = `memt-memory-v1`）。HF のコードで保存した
状態をここで読めますし、その逆もできます（identity のハッシュは確かめません）。エンジンのコマンド（`--serve`）:
`MEMT OFF|ZERO|INFO|LOAD <file>|SAVE <file>|COMMIT <ids>|DOC <ids>`。

RTX 5090（iGPU レーンなし）で測りました。基準は HF のコードから書いた float64 の numpy の順伝播（`recipes/memt/ref_memt.py`）、KL(基準 || エンジン):

| 確認 | 結果 |
| --- | --- |
| 骨格、メモリなし、Q8_0 | 49 トークンのチャット: KL 0.0014（トークン経路）/ 0.0078（プロンプト経路）、上位 1 位の一致 97.9% / 100%。長い文書の先頭 512 トークン: 0.052 / 0.034（64 位置ごとの中央値 0.001〜0.004。平均を押し上げているのは、基準自身も迷う目次の数か所）。同じ 512 で Q4_K_M: 0.194（プロンプト経路）、一致 88.3% |
| メモリの読み、Q8_0、基準が書いた状態を読み込む | KL 0.003（トークン経路、最大 0.013）/ 0.004（プロンプト経路）、28 位置すべてで上位 1 位が一致。同じ入力をメモリなしで流すと KL 3.01、一致 37% |
| メモリの書き、Q8_0、空の状態に 58 トークン | 層ごとの相対誤差 0.8〜2.8%（プロンプト経路）/ 1.4〜3.6%（トークン経路）、cos 0.9994 以上。深い層ほど大きい（Q8_0 の骨格の誤差が層の入力に入るため） |
| 思い出し（MemT の README の子猫の例） | 1 ターン目を書いたあと、質問だけの新しい会話で 4 点（名前・年齢・好物・特技）すべて正解。Q8_0 の CLI とサーバー、Q4_K_M のサーバーで確認。空のメモリでは「分からない」と答える。`/documents` で書いた 62 トークンのメモ: 2 問とも正解 |
| 速さ、Q4_K_M、4K のプロンプト＋512 トークン、3 回の中央値 | 生成はメモリなし 304.8 tok/s、あり 279.8（−8.2%）。プロンプト 8,802 → 8,336 tok/s（−5.3%）（v1.3.205。v1.3.204 のあり 295.5 はメモリを読まない検証の窓を通る下書きありの値） |
| ターンを書く時間 | 194 トークンで 0.17 秒（Q4_K_M、サーバー）。58 トークンで 0.6 秒（Q8_0、最初の書き込み。プロンプト経路の準備を含む） |

ベータです。NVIDIA だけ（カーネルは HIP でもビルドできますが、動かしていません）。モデルに入るメモリは一度に 1 つ（別のメモリの要求が来ると、
そのファイルを読み込みます）。MemT では会話スロット・`--parallel`・層の分割・下書きは使いません（MTP の重みがありません）。文書の書き方
（ユーザー発言 1 通として描画し、生成プロンプトを付けない）は MemT 自身のコードとは照らしていません（その文書への答えは正しく出ました）。
骨格が Qwen3.6-35B-A3B とバイト単位で同じかは確かめていません（元の重みが手元にないため）。

## MemT-1.0-Flash（ネイティブのメモリ、ベータ）

v1.3.205 から、エンジンは MemTensor の [MemT-1.0-Flash](https://huggingface.co/MemTensor/MemT-1.0-Flash)（MIT）を、そのモデル自身のメモリつきで
deepseek4 の経路で動かします（NVIDIA）。MemT-1.0-Flash は DeepSeek-V4-Flash-0731 を追加学習したもので、20 層の CSA 層（4, 6, ..., 42）それぞれに
メモリのブロックがあります。メモリは 1 層あたり 64 x 512 x 512 個の FP32（全部で 1.25 GiB、ファイルは 1.34 GB）です。サーバーのメモリの API は
[MemT-1.0-Nano](#memt-10-nanoネイティブのメモリベータ) と同じです。

コマンド 1 つで入ります（NVIDIA、GPU 1 枚。CUDA ツールキットと trench-gguf は要りません）:

```bash
./setup-deepseek.sh --model memt-flash --download-model
```

MemT のエキスパートは 0731 のものと同じなので、私たちのファイルは DeepSeek V4 Flash 0731 の `32G96G` GGUF（L97）に重ねるもので、
単独では動く GGUF ではありません。setup は次のことをします:

1. L97 の 3 つの分割ファイルを `--quant 32G96G` と同じフォルダに用意します（[zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF)
   の `L97` フォルダ、96.8 GB）。もう入っていれば確かめるだけで、ダウンロードし直しません。
2. 重ねるファイルの分割 1 をダウンロードします（[zephel01/MemT-1.0-Flash-32G96G-GGUF](https://huggingface.co/zephel01/MemT-1.0-Flash-32G96G-GGUF)
   の `MemT-1.0-Flash-32G96G-00001-of-00004.gguf`、9.3 GB。L97 のキー、MemT 自身のエキスパート以外の骨格、メモリの重み）。
   どのファイルも Hugging Face の SHA-256 で確かめます。
3. その横に L97 の分割ファイルを `MemT-1.0-Flash-32G96G-00002..00004-of-00004.gguf` としてリンクします（シンボリックリンク。
   使えない環境 - 開発者モードでない Windows - ではハードリンク、それもだめならコピー）。
4. pack（`iq_pack.py --compat-bf16 --first-wins`）を作り、下の設定で `abyss-memt-flash-32g96g.json` を書きます。

GPU 32 GB + RAM 96 GB 向けです（L97 と同じ）。メモリは Abyss 独自の実装なので、llama.cpp では動きません。

自分で作る場合: MemT のエキスパートは 0731 のものと同じです（0731 の MXFP4 の値にそのまま戻ります）。要るのはメモリのブロックと MemT 自身のエキスパート以外の骨格だけで、
576 GB のチェックポイントのうち 21.9 GB です:

| もの | 取り先 | 大きさ |
| --- | --- | ---: |
| メモリのブロック（`memt-0000N-of-00002.safetensors`）と `config.json` | [MemTensor/MemT-1.0-Flash](https://huggingface.co/MemTensor/MemT-1.0-Flash)、ファイルごと | 7.2 GB |
| MemT のエキスパート以外の骨格（注意、共有エキスパート、ルーター、hyper-connection、埋め込み、ヘッド） | 同じリポジトリの 43 個のモデルの分割ファイルから、HTTP の範囲読み（44 回） | 14.7 GB |
| 元の GGUF | [zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF](https://huggingface.co/zephel01/DeepSeek-V4-Flash-0731-IQ2_M-32G96G-GGUF) の `L97` フォルダ | 96.8 GB |
| trench-gguf の GPU 量子化（`gpuq/libgpuq_cuda.so`、v0.5.0 以降） | [zephel01/trench-gguf](https://github.com/zephel01/trench-gguf) | - |

```bash
# 1. メモリのブロックとエキスパート以外のバイト（途中から再開できます。HF のトークンがあれば HF_TOKEN か ~/.cache/huggingface/token）
.venv/bin/python tools/memt_flash_fetch.py <dir>/MemT-1.0-Flash-src
# 2. 重ねる GGUF: L97 のキー、MemT の骨格を L97 と同じテンソルの型で（k-quant は GPU で）、メモリの重みは Q8_0。
#    分割 2〜4 は L97 へのリンク（書くのは 9.3 GB、RTX 5090 で約 20 秒）
.venv/bin/python tools/memt_flash.py <dir>/MemT-1.0-Flash-src <L97>/DeepSeek-V4-Flash-0731-L97-00001-of-00003.gguf \
  <dir>/MemT-1.0-Flash-B --outtype=q8_0 --backbone=<dir>/MemT-1.0-Flash-src --gpuq=<trench-gguf>/gpuq/libgpuq_cuda.so
# 3. pack
.venv/bin/python tools/iq_pack.py --gguf <dir>/MemT-1.0-Flash-B/overlay-00001-of-00004.gguf --out <dir>/MemT-1.0-Flash-B/pack \
  --compat-bf16 --first-wins
```

imatrix は要りません。上のコマンドが測った B です。`--imatrix=<imatrix.gguf>` で骨格の k-quant に重みを付けられますが、私たちの 0731 の
imatrix（公開していません）で作っても、量子化そのものの揺れの範囲で同じでした（メモリなし、下の 5 本: NLL -0.009〜+0.006、
KL(B || imatrix あり) 0.009〜0.031、上位 1 位の一致 91〜96%。メモリあり: KL 0.022〜0.048。思い出しはどちらも 19 問中 19）。`--backbone` なしでは L97（0731）の骨格のままメモリだけを足します（「A」、書くのは 3.8 GB）。
MemT 自身の骨格（「B」）のほうが思い出しが正確で NLL も低い（下の表）ので、B を使ってください。

設定（setup が書きます。手で書く場合）: `"args": ["--glm-pack", "<dir>/MemT-1.0-Flash-B/pack", "--max-context", "16384", "--prefill", "auto"]`、
`"tokenizer": "<dir>/MemT-1.0-Flash-B/pack/tokenizer"`。サーバーは `--engine strata` で起動します。`memory` のない要求は MemT の骨格だけで答えます。

かかるもの:

- メモリなし（要求に `memory` がない）: なし。メモリの重みは pack のマッピングに置いたままで、状態も取らないので、エキスパートの置き場は
  L97 の pack そのままと同じです（RTX 5090 で 23.97 GB）。
- メモリあり: 読み用の重み（Q8_0 で 1.2 GB）と BF16 に丸めた状態（0.67 GB）を、エキスパートの置き場の各層の末尾 7 枠に移します（置き場の 2.33 GB）。
  状態の FP32 の本体は RAM に置きます（1.34 GB）。メモリを切り替えると 1.34 GB のファイルを読みます。
- ターンや文書を書くとき: その流し直しの間だけ、書き用の重み（2.8 GB）と FP32 の書きの状態（1.34 GB）を置き場の尾の終わりに置き（4.1 GB、終われば返す）、
  ファイルを書き直します（ディスクにはメモリ 1 つで 1.34 GB）。

速度（RTX 5090、iGPU の経路なし、123 GB の機械で RAM の段は既定、学習したプールのファイルあり。4K のプロンプト＋512 トークン、
1 回温めてから 3 回の中央値。`bench/MEASURE.md` の手順）:

| | decode tok/s | prompt tok/s |
| --- | ---: | ---: |
| L97（DeepSeek V4 Flash 0731 そのまま） | 78.9 | 988 |
| MemT-1.0-Flash B、メモリなし | 77.5 | 983 |
| MemT-1.0-Flash B、メモリあり（325 トークン書いたメモリ） | 68.2（なしより -12%） | 867（-12%） |

メモリありで遅くなるのは、ほとんどが読みの計算そのものです（置き場の VRAM の当たりは、なし 81% に対して 77〜79%）。325 トークンのターンを書くのは
`COMMIT` 3.3〜3.5 秒（うち流し直し 1.8〜1.9 秒）、そのあと保存 0.7〜2.7 秒。メモリの切り替え（`LOAD`）は 1.2〜1.4 秒です。

同じカードを 24 GB に絞った場合（`STRATA_GLM_VRAM_GB=24`、同じ測り方）: 生成はメモリなし 67.7 tok/s、あり 61.2（-10%）、プロンプトは 841 / 757 tok/s。
書き込みもできました（`COMMIT` 3.3〜3.7 秒、保存 0.7〜0.9 秒）。24 GB より小さい GPU では測っていません。

RTX 5090 で、HF のコードから書いた float64 の numpy の計算（`recipes/memt-flash/ref_block.py`）と、エンジン自身の入力で比べました（層 4 / 22 / 42）:

| 確かめたこと | 結果 |
| --- | --- |
| メモリの書き（370 トークン）、同じ Q8_0 の重みの計算と | 相対誤差 4.2e-4 / 3.3e-4 / 4.5e-4。MemT の BF16 の重みとは 1.9% / 2.0% / 1.7%（cos >= 0.9998） |
| メモリの読み、同じ Q8_0 の重みの計算と | プロンプト経路 1.1% / 0.73% / 0.49%、トークン経路 0.60% / 0.98% / 0.56%（参照側の BF16 の丸めだけで 0.34〜0.36%） |
| 空のメモリ（`MEMT ZERO`）とメモリなし | 同じトークン |
| 思い出し（MemT の README の子猫の例） | ターン 1 を書いて、質問だけの新しい会話で 4 項目とも正しい。メモリなしでは「知らない」 |
| 文書として書いた日本語のメモ（83 トークン） | 5 項目（稼働日、場所、責任者、目標、検査）とも正しい。メモリなしでは知らない |
| B と A、メモリなし、1,024 トークン × 5 本（英語、コード、日本語） | 5 本とも B の NLL が低い（例：日本語 3.012 → 2.877）。KL(A \|\| B) 0.023〜0.061 |
| 思い出しの 19 問（子猫 4、日本語のメモ 5、1 ターンで伝えた架空の事実 10 を 1 つずつ、それぞれ新しい会話で。`recipes/memt-flash/memeval.py`） | メモリなし 19 問中 0、同じ会話の前に事実があるとき 19、メモリから 19（MemT-1.0-Nano の Q4_K_M と Q8_0 も 0 / 19 / 19） |
| 関係のない文をメモリありで読む（同じ 5 本、1 ターンのメモリかメモのメモリ） | NLL +0.18〜+0.49（Nano は +0.19〜+0.83）、KL(なし \|\| あり) 0.26〜0.46。メモリは書いた会話のためのもの。ほかの用途では切ってください（要求に `memory` を付けない） |

ベータです。NVIDIA だけ。モデルに入るメモリは一度に 1 つ。MemT では DSpark と MTP の下書きは使わず、n-gram の繰り返しの下書きはメモリを使っていないときだけです
（検証の窓がメモリを読まないため）。会話スロット、`--parallel`、層の分割も使いません。書くにはエキスパートの置き場の尾が要ります（32 GB の GPU で 13 GB あります。足りないと、理由を言って書くのを断ります）。

## Hy4-flash（ベータ）

エンジンは Tencent の Hy4-flash（GGUF のアーキテクチャ `hy_v4_flash`。シンク付きのゲート MLA 注意、4 本の hyper-connection、
窓の層と疎な索引の層、潜在空間の MoE、SSD から読む Engram の n-gram 表）を動かします。試したのは
[peasantsmith/Hy4-Flash-Maya](https://huggingface.co/peasantsmith/Hy4-Flash-Maya) の `Maya-XS`（エキスパート IQ2_XXS、Engram FP8）です。
読み込みは、ほかの変換ツールのファイル（Engram 表が IQ4_NL / Q8_0 / F16 / BF16 / F32 でどの分割ファイルにあってもよい、
射影が BF16 / F16）にも対応しますが、そのようなファイルではまだ試していません。私たちの
[zephel01/Hy4-flash-32G96G-GGUF](https://huggingface.co/zephel01/Hy4-flash-32G96G-GGUF)（92.9 GB、GPU 32 GB + RAM 96 GB 向け）は
`./setup-deepseek.sh --model hy4` で入ります（ファイルを Hugging Face の SHA-256 で確かめ、パックし、文脈 65,536、temperature 0.9 /
top_p 1.0、`STRATA_GLM_RAM_GB` = RAM − 34 GB（94 GB で 60、123 GB で 89）の `abyss-hy4-32g96g.json` を書きます。NVIDIA だけ: HIP のビルドでも Hy4 の経路は
コンパイルされますが、AMD の GPU ではまだ動かしていません。GPU 1 枚: 層の分割なし）。ほかのファイルは、手でパックして設定を書きます。

```bash
python tools/iq_pack.py --gguf <dir>/Hy4-Flash-Maya-XS-IQ2_XXS-00001-of-00002.gguf --out <dir>/pack-hy4
```

設定は `"args": ["--glm-pack", "<dir>/pack-hy4", "--max-context", "16384"]`、`"tokenizer": "<dir>/pack-hy4/tokenizer"` とし、
サーバーは `--engine strata` で起動します。思考は `reasoning_effort` に従います（`none` で切る。テンプレートにあれば `max`）。
RTX 5090（Gen4 x4）+ RAM 段 60 GB、iGPU レーンなし、459 トークンのプロンプト、512 トークン生成の 3 回の中央値:
生成 60.0 tok/s。32 トークン以上のプロンプトは、まとめて読む経路（v1.3.178）を通ります。注意・Engram の行（チャンク分を
まとめて読む）・射影をチャンク単位で計算し、潜在空間のエキスパートは共通のエキスパートの仕組みで計算します。同じ機械・
コードのプロンプト・その後 256 トークン生成で、プロンプト tok/s（1 トークンずつ → まとめて）: 459 トークン 62 → 487（3 回の中央値）、
4,096 トークン 49 → 1,092、15,808 トークン 50 → 1,573。その後の生成は変わりません（61 / 49 / 48）。この経路があれば
`--max-context 65536` も使えます。秘密 3 つ + 関数 1 つを埋めたプロンプト（bench/ctx128 のクライアント）を 32K と 63K
トークンで試し、どちらも 4 問すべて正解、プロンプト 1,351 / 1,381 tok/s、生成 48 / 51 tok/s（65,536 でキャッシュ 0.95 GB）。
設定: `STRATA_HY4_PREFILL=0` でプロンプトを 1 トークンずつに戻します（v1.3.177 と同じトークン経路）。
`STRATA_HY4_PREFILL_SUB=<64-4096>` は注意と密な FFN のサブバッチ（512）、`STRATA_HY4_PREFILL_READERS=<n>` は
チャンク分の Engram の行を読むスレッド数（32）です。`STRATA_HY4_PREFILL_ATTN=f32` でプロンプトの注意を F32 のカーネルに戻します
（既定は tensor core、sm_80 以上）。`STRATA_HY4_IX_TILED=0` でインデクサのスコアをワープ 1 本でグループ 1 つの版に戻します
（既定はレジスタでタイルを組む版、16 ヘッド）。`STRATA_HY4_ENG_ASYNC=0` で、トークンの Engram の行を層の計算の前に読み終える
形に戻します（既定は層 0 の計算中に読み、各 Engram 層が自分の行だけを待つ。値は同じ）。
`STRATA_HY4_PREFILL_ENG_ASYNC=0` でプロンプトのチャンクの Engram の行を、その層の計算の前にまとめて読む形に戻します（既定は層の計算中に読み、各 Engram 層が自分の行だけを待つ。同じ行）。Engram の gate の 3 つの norm（value、key、gate を掛けるストリーム）には FP32 の machine epsilon（1.19e-7）を足します。モデルの参照コードと同じです（参照コードの `RMSNorm(eps=None)` はBF16 の入力にもこの値を足します）。v1.3.198 までは bf16 の 2^-7 を足していて、層 1 と 11 の小さいストリームが縮み、gate が 2〜8 倍開いていました。BF16 の重みでの参照計算と比べた KL（混在 457 トークン、ja / en / code 各 1,024）は、Q8_0 で 1.21 / 0.46 / 1.38 / 0.36 → 0.12 / 0.11 / 0.04 / 0.03、自作の 32G96G pack C で 1.25 / 0.71 / 1.47 / 0.31 → 0.57 / 0.51 / 0.74 / 0.21。JSON / コードの崩れた答えは 2/48 → 0/48 です。`STRATA_HY4_ENG_EPS=0.0078125` で前の値に戻せます。decode は attention の v_b を、保存されている Q8_0 のまま読みます（v1.3.231。以前は 1.1 GB の F32 のコピー。出力は同じで、空いた分は専門家の置き場に回ります）。`STRATA_HY4_VB_Q8=0` で F32 のコピーに戻せます。`STRATA_GLM_PREFILL_PROF=1` /
`STRATA_GLM_PROF=<n>` でプロンプト / 生成の時間を段階ごとに出します（`hy4_*` とトークン経路の各段階）。画像: v1.3.277 から
`--model hy4` が設定します（AngelSlim の BF16 の mmproj、`tools/vision/hy4v_patch.py` 入りの strata-vision、パックの横に書く語彙。
[SETTINGS](SETTINGS.ja.md#hy4-flash-の画像)。同じエンジン経路の peasantsmith の Maya-S で、新聞の見出しと日付を正しく読み、写真を英語と日本語で説明した）。
手で設定するなら、Maya の mmproj（`mmproj-Hy4-Flash-Maya-XS.gguf`、同じ塔）も同じように動きます。`"model"` には
`python tools/vision/hy4v_ref.py vocab --gguf <1 本目の分割ファイル> --out <dir>/hy4-vocab.gguf` で作る語彙だけの GGUF を指定します。
まだのもの: MTP ドラフター、AMD（HIP）。

## Hy4.1-flash（ベータ）

`./setup-deepseek.sh --model hy41`（Xylolabs の IQ2_M、91.9 GB）は、[Hy4-flash](#hy4-flashベータ) と同じ設定で `abyss-hy41-iq2_m.json` を
書きます: 文脈 65,536、temperature 0.9、top_p 1.0、`STRATA_GLM_RAM_GB` = RAM − 34 GB。エンジンの経路と `STRATA_HY4_*` の設定も
Hy4-flash のものです。画像も同じように聞かれ、Hy4.1 用のエンコーダーを使います。NVIDIA だけ、GPU 1 枚。v1.3.322 から
DFly2.1 の下書き役が 1 ステップに最大 7 トークンを下書きします（セットアップがモデルの隣に取得、0.91 GB。`STRATA_HY4_DFLY`）。計測した値: [MODELS](MODELS.ja.md#hy41-flashベータ)。

`--model hy41-abl`（v1.3.298）は、orcarouter の abliterated `Mix-128G`（137.9 GB。ゲート付きなので、先にリポジトリのページで条件に同意）です。設定と画像の
エンコーダーは同じで、`abyss-hy41-abl-mix-128g.json` を書きます。`hy41` より遅く、58〜60 に対して 32〜37 tok/s です。下書き役は
入れません（この重みでは未計測）。

`--model hy41-gsq`（v1.3.322）は、ISTA-DASLab の GSQ-RCO 版 GGUF です。`--quant` は `IQ2_S`（標準）、`IQ2_XXS`、`Q2_K_XL`、`Q3_K_S`。モデルは 44〜69 GB で、別に
126.7 GB の Engram ファイル（BF16、4 サイズ共通、SSD から読む）があります。設定、下書き役、画像のエンコーダーは同じです。

## Raon-1 mini（ベータ、v1.3.211）

エンジンは KRAFTON の Raon-1 mini（GGUF のアーキテクチャ `raon1`: 残差 4 本、RDA 線形 attention、NoPE のゲート付き MLA、
SiTU の FFN の 128 エキスパート）を、トークン経路とバッチのプロンプト経路で動かします。`./setup-deepseek.sh --model raon` で
[KRAFTON/Raon-1-mini-gguf](https://huggingface.co/KRAFTON/Raon-1-mini-gguf) の `Q4_K_M` が入ります（Hugging Face の SHA-256
で確かめ（リポジトリの `SHA256SUMS` と同じ値）、パックし、文脈 65,536、temperature 1.0 / top_p 0.95 / top_k 20 の
`abyss-raon-q4_k_m.json` を書きます）。NVIDIA だけ: HIP ビルドは raon の経路をコンパイルしますが、AMD の GPU ではまだ動かして
いません。GPU 1 枚: 層の分割はありません。カードの `presence_penalty` 1.5 は設定に入れていません。エンジンの `--glm-pack` の
経路はペナルティを使わないためです。リポジトリのほかの量子化も、手でパックすれば同じように動きます
（`python tools/iq_pack.py --gguf <ファイル> --out <dir>/pack`）。DFlash ドラフターはまだ使いません。

**推論量（reasoning effort）。** Raon-1 は、プロンプトではなく、5 つの層の MoE 出力に足すステアリングベクトルで考える量を
変えます。サーバーはリクエストごとの `reasoning_effort` を受けて、エンジンに渡します:

| `reasoning_effort` | `none`（思考オフ） | `low` | `medium` | `high`（既定） | `xhigh` | `max` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| alpha | 0.1 | 0.3 | 0.1 | 0.05 | 0.02 | 0 |

`none`（`minimal`、`false` も）はテンプレートどおり think ブロックを閉じます（`<think></think>`）。`maximum` は `max`。1〜100 の
整数や Anthropic の thinking の budget は low / high / max のうち近いもの。指定のないリクエストは `high`（思考オン）、プロンプトが
思考オフで終わっていれば 0.1。会話の再利用は、次のリクエストの alpha が同じときだけです。effort が変わると読み直します（プロンプトは
毎秒数千トークンなので速い）。`STRATA_RAON_EFFORT`（名前、`none`、数値）は CLI と、指定のないリクエストの alpha を決めます。
`STRATA_RAON_PROMPT_ATTN=0` はプロンプトの MLA attention を 1 行ずつ計算します（確認用）。速度と確認:
[docs/MODELS](MODELS.ja.md#raon-1-miniベータv13211)。まだのもの: DFlash ドラフター、複数の会話のスロット、AMD（HIP）。

## Hy-MT3-30B-A3B（ベータ）

エンジンは Tencent の翻訳モデル Hy-MT3-30B-A3B（GGUF のアーキテクチャ `hy_v3`: 48 層の GQA attention で、q/k の RMSNorm を
NEOX の RoPE の前にかける。先頭の 1 層は dense、そのあとは 128 エキスパートから top-8、ルーターは sigmoid、ゲートのない共有
エキスパートが 1 つ。共有エキスパート、dense の FFN、埋め込み、出力ヘッドは BF16）を、トークン経路とバッチのプロンプト経路で
動かします。`./setup-deepseek.sh --model hymt3` で
[tencent/Hy-MT3-30B-A3B-GGUF](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF) の `Q4_K_M`（もう 1 つのファイルは
`--quant Q8_0`。Hugging Face の SHA-256 で確認）、パック、`abyss-hymt3-q4_k_m.json`（文脈 65,536、temperature 0.7 /
top_p 1.0）が入ります。NVIDIA だけ: HIP ビルドはこの経路をコンパイルしますが、AMD の GPU ではまだ動かしていません。
GPU 1 枚: 層の分割はしません。ドラフターはありません（GGUF に MTP のブロックがない）。n-gram の下書きは使います。

**プロンプト。** モデルカードのプロンプトを使います。例: `Translate the following text into Japanese. Note that you
should only output the translated result without any additional explanation:\n\n<文>`（中国語へは
`将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n<文>`）。テンプレートの既定は `no_think`
（`<think></think>` ですぐ答える）で、`reasoning_effort` のないリクエストはそのままです。サーバーは答え全体を content として
読みます。`reasoning_effort` の `low` / `high` はテンプレートに渡ります（先に考える）。`none` は `no_think` です。
ターンは `<eos:6124c78e>` で終わります。

**確認**（RTX 5090、RAM 123 GB）: 層 0〜2 の演算をエンジン自身の入力から float64 で計算し直すと 1e-7 まで一致します
（入力を q8_1 に丸める GEMV だけ大きく、q / o が 3〜5e-3、エキスパートが 6〜9e-3）。Q8_0 と Q4_K_M の greedy の翻訳の最初の 16 トークンは、
Hugging Face のコードの float64 の forward と同じです（ja→en、en→ja、zh→ja）。Q4_K_M の Q8_0 に対する KL は、英語 / 日本語 /
中国語の 3,071 トークンで 0.041 / 0.047 / 0.037、top-1 の一致は 91.6 / 92.7 / 91.8%。速度（Q4_K_M、4K のプロンプト + 512
トークン、3 回の中央値）: 全部 VRAM で生成 176 tok/s、4K のプロンプト約 10,000 tok/s。12 GB に絞ると
（`STRATA_GLM_VRAM_GB=12`）133 tok/s と約 3,600 tok/s。会話のスロットは既定の FP16 の KV キャッシュで有効です（次のターンは
新しいトークンだけを読みます。間に別の会話が入っても同じ）。KV を量子化する（`--kv`）とスロットは使いません。
まだのもの: AMD（HIP）。

## GigaChat4-37B-A4B（ベータ）

エンジンは ai-sage の GigaChat4-37B-A4B（GGUF のアーキテクチャ `gigachat4`: ゲート付きデルタネット 24 層と、DSA インデクサ付きの
MLA 8 層。2,048 位置を超えると、各クエリはインデクサが選んだ上位 2,048 位置を見ます。すべての norm が GatedNorm、192 エキスパートの
上位 8 と共有 1）を動かします。`./setup-deepseek.sh --model giga4` で
[ai-sage/GigaChat4-37B-A4B-GGUF](https://huggingface.co/ai-sage/GigaChat4-37B-A4B-GGUF) の `Q4_K_M`（リポジトリの
`GigaChat4-37B-A4B-Q4_K_M` フォルダのファイル。Hugging Face の SHA-256 で確かめます）が入り、パックし、`abyss-giga4-q4_k_m.json`
（temperature 1.0 / top_p 0.95）を書きます。**ライセンス:** ai-sage の個人向け非商用ライセンス（リポジトリの `LICENSE.txt`）。
個人の非商用の利用だけです。使う前に読んでください。NVIDIA だけ: HIP ビルドは経路をコンパイルしますが、AMD の GPU ではまだ動かして
いません。GPU 1 枚: 層の分割はありません。

**思考のオン／オフ。** テンプレート自身の `reasoning` 変数です。既定はオンで、`reasoning_effort: "none"`、
`chat_template_kwargs: {"enable_thinking": false}`、またはモデルカードの `chat_template_kwargs: {"reasoning": false}` でオフ。
オフのときはプロンプトが空の `<think></think>` で終わります。ツール呼び出し（モデルの `<｜GCML｜tool_calls>` ブロック）は
OpenAI / Anthropic のツール呼び出しとして返ります。速度と確認: [docs/MODELS](MODELS.ja.md#gigachat4-37b-a4bベータ)。内蔵の MTP 層が下書きします（`STRATA_GIGA_MTP`）。まだのもの:
複数の会話のスロット、AMD（HIP。そのビルドではプロンプトを 1 トークンずつ読みます）。

## ERNIE-5.5-Flash-Preview（ベータ）

エンジンは Baidu の ERNIE-5.5-Flash-Preview を Xylolabs の GGUF で動かします（GGUF のアーキテクチャ `ernie5_5`。llama.cpp の
プルリクエスト #31925 の形です。VHA とシグモイドのゲート付きの HCA 層、DSA インデクサ付きの MLA 6 層（2,176 位置を超えると、
各クエリはインデクサが選んだ位置を見ます）、2 つのルーターで上位 10 を選ぶ 512 エキスパートの latent MoE、SiTU、ロジットの
MultiMax）。`./setup-deepseek.sh --model ernie55` で
[Xylolabs/ERNIE-5.5-Flash-Preview-GGUF](https://huggingface.co/Xylolabs/ERNIE-5.5-Flash-Preview-GGUF) の `IQ2_XXS`（5 分割、
82.84 GB。Hugging Face の SHA-256 で確かめます）が入り、パックし、`abyss-ernie55-iq2_xxs.json`（temperature 1.0 / top_p 0.95。
GGUF の値です。コンテキストは 16K。確認は 8K で行いました）を書きます。**ライセンス:** Apache-2.0。NVIDIA だけ: HIP ビルドは
経路をコンパイルしますが、AMD の GPU ではまだ動かしていません。GPU 1 枚: 層の分割はありません。

**プロンプト**はまとめて読む経路を通り、約 90 tok/s です（4,020 トークンでも 15,847 トークンでも同じ）。4K のプロンプトなら
最初の答えのトークンまで約 45 秒です（1 トークンずつ読む `--prefill 0` または `STRATA_ERNIE_PREFILL=0` では約 3.3 分）。アテンションはまだ 1 行ずつで、FFN と
エキスパートをまとめて計算します。ロジットはトークン経路と KL 0.006〜0.03 だけ違います（プロンプト経路の丸め）。デコードは 21.7 tok/s です（RTX 5090、PCIe Gen4 x4、RAM 層 36 GB、iGPU なし、4K のプロンプト + 512、3 回の
中央値。`STRATA_GLM_VRAM_GB=24` で 24 GB に絞ると 14.3 tok/s、1 トークンずつ読むプロンプトは約 13.8。24 GB でのまとめて読む
プロンプトは未測定）。GPU に入らないエキスパートは RAM 層に、
残りは SSD から読みます。セットアップは PC の RAM に合わせて `STRATA_GLM_RAM_GB` を決めます（48 GB なら 30、64 なら 46、
96 GB 以上なら 60）。

**品質**（この IQ2_XXS で動かしたエンジンと、元の重みから作った我々の MXFP4 + BF16 のパックで動かしたエンジンとの比較。
位置ごとの KL(MX || IQ2)、かっこ内は中央値）:

| テキスト | 位置 | KL 平均（中央値） | 1 位のトークンの一致 |
| --- | ---: | --- | ---: |
| 英語の地の文 | 311 | 0.210（0.056） | 87.5% |
| 地の文 2,338 トークン（2,176 以降は 0.130） | 2,336 | 0.165（0.064） | 86.6% |
| 英語のチャット、答えの部分 | 121 | 0.395（0.023） | 81.8% |
| 日本語のチャット、答えの部分 | 121 | 1.01（0.0004） | 83.5% |

大きな値は、MultiMax で両方の分布がとても尖り、違うトークンを選ぶ少数の位置から来ます。日本語は平均が英語より高いものの、
中央値は高くありません。Xylolabs 自身の値（llama.cpp と元のモデルの比較）はチャットで 0.252 / 84.0% です。英語と日本語の
greedy の答えは正しく、4.6K のチャットの中の needle も見つけます。

**思考。** `reasoning_effort` は low / medium / high（指定がなければ high。サーバーの max は high になります）。`"none"` か
`chat_template_kwargs: {"enable_thinking": false}` で思考のブロックを閉じます。思考は思考として返り（`</ernie:think>` まで）、
ターンは `<|ernie:im_end|>` で終わります。まだのもの: プロンプト経路でのアテンションのまとめ読み、ドラフター（DSpark: Xylolabs のファイルには
DSpark のヘッドがありません）、OpenAI / Anthropic のツール呼び出しとしての返却（モデルの `<ernie:tool_call>` ブロックは
テキストのまま返ります）、会話のスロット、AMD（HIP）。

## NemoChonk-Nano（ベータ）

エンジンは Mistral の [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)（「Mistral 5 Nano」。GGUF のアーキテクチャ `nemochonk`: 3 本の
残差ストリームの上に 40 ブロック。うち 32 が gated delta product のミキサー、8 が KV ヘッド 1 本のアテンションで、28 ブロックに
512 エキスパート（上位 10）の latent MoE）を、各作者が量子化した GGUF のまま動かします。ファイルごとに `--model` があり、
1 つのリポジトリに 2 つあるものは `--quant` で選びます。どのファイルもコミットを固定し、SHA-256 で確かめます。
**推奨は zephel01 の Q6_K-MXFP4（`--model nemochonk-nano-q6`）です**。エキスパートは Mistral 自身の MXFP4 のままで、
エキスパート以外の行列を Q6_K にしたものです。この部分は 1 トークンごとに全部読むので、Q8_0 のファイルより約 1 割速くなります
（RTX 5090、128K: 168〜173 tok/s。UD-Q4_K_XL は 156）。その分、元からのずれ（llama.cpp で BF16 を動かしたものとの KL）は
0.0028 で（v1.3.287 から。imatrix を使って作り直しました。前は 0.0034）、UD-Q4_K_XL の 0.0014 より大きくなります。
元に最も近いものがほしいときは UD-Q4_K_XL を使ってください。エキスパート以外を Q4_K にした Q4_K-MXFP4
（`--model nemochonk-nano-q4`、v1.3.287）は、さらに約 6% 速く（180〜184 tok/s）、KL は 0.0154 です。
これと unsloth の UD-Q4_K_XL、lmstudio-community の MXFP4_MOE（UD と同じ速さ）、
ggml-org の MXFP4（BF16。llama.cpp に最も近く、デコード約 117 tok/s）は測ってあります。ほかのファイルは読み込めますが、
十分には測っていません:

| `--model` | ファイル | サイズ | エキスパート | 向き |
| --- | --- | ---: | --- | --- |
| `nemochonk-nano-q6` | [zephel01](https://huggingface.co/zephel01/NemoChonk-Nano-95B-A7B-Preview-GGUF) の `Q6_K-MXFP4`（2 分割。**推奨、測定済み**） | 54.2 GB | 47.9 GB、Mistral 自身の MXFP4。残りは Q6_K | 24〜32 GB の GPU + RAM 64 GB |
| `nemochonk-nano-q4` | zephel01 の `Q4_K-MXFP4`（2 分割。測定済み、速いが元からは遠い） | 53.4 GB | 47.9 GB、Mistral 自身の MXFP4。残りは Q4_K | 24〜32 GB の GPU + RAM 64 GB |
| `nemochonk-nano-ud` | [unsloth](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF) の `UD-Q4_K_XL`（2 分割。測定済み、元に最も近い） | 53.4 GB | 47.9 GB、Mistral 自身の MXFP4。残りは Q8_0 | 24〜32 GB の GPU + RAM 64 GB |
| `nemochonk-nano` | [AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF) の `IQ2_XXS`（既定） | 28.9 GB | 23.5 GB、IQ2_XXS（2 層の down は Q2_K） | 32 GB の GPU: 全部 VRAM |
| `nemochonk-nano --quant Q4_K_M` | AtomicChat の `Q4_K_M`（2 分割） | 59.1 GB | 55.7 GB、Q4_K / Q6_K | 24〜32 GB の GPU + RAM 64 GB |
| `nemochonk-nano-unc` | [AtomicChat の Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) の `IQ2_XXS`（作者が拒否を取り除いたもの） | 28.9 GB | 同上 | 32 GB の GPU |
| `nemochonk-nano-unc --quant Q4_K_M` | その `Q4_K_M`（2 分割） | 59.1 GB | 同上 | 24〜32 GB の GPU + RAM 64 GB |
| `nemochonk-nano-ggml` | [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF) の `IQ2_M`（llama.cpp 自身の変換） | 37.0 GB | 29.8 GB、IQ2_S / IQ3_S | 32 GB の GPU + RAM 32 GB |
| `nemochonk-flash`（v1.3.295） | NemoChonk-**Flash**-422B-A24B: [Xylolabs の GSQ-RCO](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GSQ-RCO-GGUF) `IQ2_XXS`（[MODELS](MODELS.ja.md#nemochonk-flashベータ)） | 124.7 GB | 112.6 GB、IQ2_XXS の混在 | 32 GB の GPU + RAM 96 GB 以上 |
| `nemochonk-nano-ggml --quant MXFP4` | ggml-org の `MXFP4`（ほかの行列は BF16） | 59.9 GB | 47.9 GB、Mistral 自身の MXFP4 | 32 GB の GPU + RAM 64 GB |
| `nemochonk-nano-lms` | [lmstudio-community](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF) の `MXFP4_MOE`（2 分割） | 55.2 GB | 47.9 GB、Mistral 自身の MXFP4 | 24〜32 GB の GPU + RAM 64 GB |
| `nemochonk-nano-chips`（v1.3.303） | [Kujirachan の CHiPS-Abliterated](https://huggingface.co/Kujirachan/NemoChonk-Nano-95B-A7B-Preview-CHiPS-Abliterated-GGUF) の `UD-Q4_K_XL`（2 分割。unsloth のファイルから作者が拒否を減らしたもの。測定済み） | 53.4 GB | 47.9 GB、Mistral 自身の MXFP4。残りは Q8_0 | 24〜32 GB の GPU + RAM 64 GB |
| `nemochonk-nano-chips --quant ...` | その `UD-IQ2_XXS` / `UD-Q2_K_XL` / `UD-IQ3_XXS` / `UD-Q3_K_XL` / `UD-Q8_K_XL`（測定済み） | 26.8 / 38.3 / 41.4 / 49.9 / 58.0 GB | 23.8 / 34.3 / 37.3 / 45.5 / 47.9 GB | UD-IQ2_XXS は 32 GB の GPU で全部 VRAM。ほかは + RAM 32〜64 GB |

設定ファイルは `abyss-nemochonk-nano-q6-q6_k-mxfp4.json`、`abyss-nemochonk-nano-q4-q4_k-mxfp4.json`、`abyss-nemochonk-nano-ud-q4_k_xl.json`、`abyss-nemochonk-nano-iq2_xxs.json`、
`abyss-nemochonk-nano-q4_k_m.json`、`abyss-nemochonk-nano-unc-iq2_xxs.json`、`abyss-nemochonk-nano-unc-q4_k_m.json`、
`abyss-nemochonk-nano-ggml-iq2_m.json`、`abyss-nemochonk-nano-ggml-mxfp4.json`、`abyss-nemochonk-nano-lms-mxfp4_moe.json`、`abyss-nemochonk-nano-chips-<量子化>.json`（UD-Q4_K_XL なら `q4_k_xl`）で、サンプリングはモデルカードの値（temperature 1.0、top_p 1.0、min_p 0.005）です。
GPU に入らないエキスパートは RAM 層に置きます。セットアップは PC の RAM に合わせて `STRATA_GLM_RAM_GB` を決めます（32 GB なら
20、64 なら 46、96 GB 以上なら 60。60 あれば一番大きいファイルのエキスパートも全部入ります）。デコード中、RAM 層のエキスパートは
CPU で計算します（CPU レーン。既定でオン。`STRATA_NC_CPU_LANE=0` なら PCIe 越しに GPU へ送ります）。UD-Q4_K_XL 以外のファイルの
「向き」はファイルのサイズから計算したもので、測ったものではありません。

**測定値**（unsloth の UD-Q4_K_XL、RTX 5090（PCIe Gen4 x4）+ RAM 121 GB、RAM 層 60 GB）:

| | |
| --- | --- |
| 品質 | llama.cpp の perplexity 11.7226。同じファイルの llama.cpp と比べて KL 0.00134、1 位のトークンの一致 98.0% |
| デコード | 156〜159 tok/s（CPU レーンあり）。同じファイルの llama.cpp は 90.9 tok/s（`-ncmoe 19`） |
| プロンプト | 2K 1,292 tok/s、8K 3,187、16K 4,458、32K 5,682、64K 5,875（llama.cpp の pp2048: 229） |
| 長いコンテキスト（v1.3.282） | サーバー経由、`--max-context 131072`、各 2 回: 8K / 32K / 125K トークンのチャットのプロンプトを 4,434〜4,863 / 6,739〜6,762 / 5,838〜5,840 tok/s で読み、その回答のデコードは 125〜136 / 123 / 107〜108 tok/s。同じファイルの llama-server（`-c 135168 -ncmoe 21`）は 182 / 184 / 183 tok/s と 80 / 79 / 73。125K のプロンプトは 21 秒、llama-server は 11 分 24 秒。深い位置での llama.cpp との比較: 32K のテキストの位置 16K〜32K で KL 0.00121（1 位のトークンの一致 98.7%）、125K〜127K の 128 位置で 0.00134（llama.cpp の上位 1,000 個の log-prob から。96.9%） |
| 読み込み | サーバーの準備完了まで約 65 秒 |
| サーバーの確認 | 日本語、`reasoning_effort` low / high、ツール呼び出しの往復、JSON スキーマ、コンテキスト 32K で 14K と 21.8K トークンの needle - すべて合格。コンテキスト 128K（v1.3.282）: 30K、62K、125K トークンの needle（62K と 125K は英語と日本語）、画像の後に 70K トークンのテキストを置いた質問 - すべて合格。コンテキスト 256K（`--context 262144`）: 英語と日本語の 251K の needle に合格、プロンプトは 4,448〜4,510 tok/s、251K のプロンプトの回答のデコードは 92 tok/s。エンジン単体では、GPU を 16 GB と 12 GB に抑えても 127K の needle に合格（プロンプト 4,744 / 3,363 tok/s、デコード 75 / 73） |

**ライセンス:** Mistral 5 Ecosystem Open-Weight License（各リポジトリの `LICENSE.md`）。自分で使う・自分で動かすのは自由です。
モデルをサービスとして他者に提供する場合と、年間売上が 10 億ドルを超える組織が使う場合は、Mistral の商用ライセンスが必要です。

**このバージョンでは**、プロンプトはまとめて読む経路を通ります（gated delta product のチャンク処理、DSA インデクサ、lend shadow）。
コンテキストは **131,072 トークン**です（v1.3.282 から。それまでは 32,768）。エンジンには DSA インデクサがあり、サーバーでは 128K と 256K で測りました（セットアップは
`--max-context 131072` を書きます。`--context` は 262,144 まで指定でき、それより長いものは 262,144 にします）。
長いコンテキストでも VRAM はあまり増えません。アテンションの 8 層が持つ KV は 256 次元のヘッド 1 本で、128K で FP16 のまま 1.0 GB（会話が伸びた分だけ確保）、インデクサのキーが 0.27 GB です（256K ではどちらも 2 倍）。そのため、このモデルに int8 の KV キャッシュはありません。
MTP のドラフトブロックはオプトインです（`STRATA_NC_MTP=1`。unsloth の `mtp/` フォルダは量子化のフォルダの隣にあれば読みます）。v1.3.282 から
verify window も RAM 層のエキスパートを CPU レーンに任せるので、デコードが半分になることはなくなりました。コードと短い回答は 12〜14% 速くなり、
長い散文と日本語の回答は下書きなしの 2% 以内です（数値は環境変数の表の `STRATA_NC_MTP` の行）。**画像**は v1.3.279 から、どのキーでも使えます:
セットアップが聞きます（unsloth の `mmproj-BF16.gguf` 3.38 GB と `strata-vision`。`--no-vision` で飛ばす）。画像 1 枚は
28 x 28 ピクセルごとに 1 行で、既定では画像トークン 2,116 個までです（[docs/SETTINGS](SETTINGS.ja.md#nemochonk-nano-の画像)）。
画像の塔は元のモデルのものなので、ほかの作者のファイルも unsloth のものを読みます。まだないもの: 会話のスロット、複数 GPU への層の分割。AMD ではテキストが v1.3.329 の次のリリースから動きます（それまでは少し長い最初のプロンプトでエンジンが落ちていました）。Radeon AI PRO R9700 と RAM 層 48 GB で生成 43 tok/s、31K トークンの読み込みが 11 秒（Q6_K-MXFP4）。AMD での画像は未確認です。

**チャットテンプレート。** ggml-org と lmstudio-community のファイルには Mistral のテンプレートが入っています（ツール、`[THINK]` と
`[/THINK]` の間の思考、`[MODEL_SETTINGS]` の `reasoning_effort` low / high / max。指定がなければ high）。AtomicChat のファイルに
入っているのは簡略版です（system / user / assistant のテキストだけ。ツールなし、`[THINK]` なし、`reasoning_effort` の既定は low）。
サーバーはこれをこのモデルのテンプレートとして扱えないため、セットアップはそのパックに Mistral のテンプレートを入れ
（`tokenizer/chat_template.jinja`）、AtomicChat のものは隣に `chat_template.gguf.jinja` として残します。

**思考。** このモデルに「思考オフ」はありません。サーバーの `"none"`（と `enable_thinking: false`）はテンプレートの `low`、
medium / high は `high`、xhigh / max は `max` になります。モデルは自分で `[THINK]` を出して思考を始めるか、すぐに答えます。ターンは
`</s>` で終わります。ツール呼び出し（`[TOOL_CALLS]name[ARGS]{...}`）は OpenAI / Anthropic の呼び出しとして返ります。

## Gemma 4 26B-A4B（ベータ）

エンジンは Google の Gemma 4 26B-A4B-it（GGUF のアーキテクチャ `gemma4`: 1,024 位置のスライディングウィンドウの層 25 と全 attention
の層 5、各層に 128 エキスパートの上位 8 と密な FFN）を動かします。`./setup-deepseek.sh --model gemma4` で
[unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) の `UD-Q4_K_XL`（17.0 GB。
`--quant Q8_0` で 26.9 GB のファイル、またはリポジトリのほかの UD 量子化 `UD-IQ2_XXS`〜`UD-Q8_K_XL`）を確かめたコミットの版で入れ
（各ファイルを Hugging Face の SHA-256 で確かめます）、パックし、`abyss-gemma4-q4_k_xl.json` をモデルカードのサンプリング
（temperature 1.0 / top_p 0.95 / top_k 64）で書きます。GPU に入らないエキスパートは RAM へ。RAM 段はほかのモデルと同じ式
（RAM 48 GB 未満は −12 GB、80 GB 未満は −18、それ以上は −34）。`--context` なしのコンテキストは、20 GB 以上の GPU で 128K、それ未満で
64K（モデルは 256K まで。KV キャッシュは小さく、スライディングの層で約 0.2 GB と 1 トークン約 20 KB、128K で約 2.8 GB）。NVIDIA か AMD（テキストを R9700 で確認）、
GPU 1 枚。v1.3.278 から画像も読めます（リポジトリの mmproj を使います。SETTINGS の「Gemma 4 26B-A4B の画像」）。

**思考のオン／オフ。** 既定はオフ（テンプレート自身の既定）: プロンプトは空の閉じた `<|channel>thought\n<channel|>` で終わります。
`"none"` 以外の `reasoning_effort`、または `chat_template_kwargs: {"enable_thinking": true}` でオン（system のターンに `<|think|>`。
Gemma に思考の段階はありません）。思考（`<|channel>thought ... <channel|>`）は `reasoning_content` で返ります。ターンの終わりは
`<turn|>`。**ツール呼び出し**はモデル自身の書き方（`<|tool_call>call:NAME{key:<|"|>text<|"|>,n:2}<tool_call|>`）で、OpenAI /
Anthropic のツール呼び出しとして返ります。結果は同じターンの `<|tool_response>response:NAME{...}` として戻します。速度と確認:
RTX 5090 で生成 202 tok/s（UD-Q4_K_XL、4K プロンプト、全部 VRAM）、12 GB に絞って 173。プロンプトは v1.3.318 からまとめて読み、約 15,000〜17,000 tok/s です（[docs/MODELS](MODELS.ja.md#gemma-4-26b-a4bベータ)）。**画像**は v1.3.278 から: セットアップが聞きます（unsloth の `mmproj-BF16.gguf` 1.19 GB と `strata-vision`。`--no-vision` で飛ばす）。画像 1 枚は 70～280 行です（[docs/SETTINGS](SETTINGS.ja.md#gemma-4-26b-a4b-の画像)）。Radeon AI PRO R9700 では生成 95 tok/s、30K トークンの読み込みが 6.4 秒です。AMD での画像は未確認です。

## Muse-Glimmer-1.5-30B（ベータ）

エンジンは Meta の Muse-Glimmer-1.5-30B（Apache-2.0。GGUF のアーキテクチャ `muse-glimmer`）を動かします。密な 28B のモデルで
52 層。39 層が 2,048 位置のスライディングウィンドウ（RoPE あり）、13 層が全体 attention（RoPE なし）。GQA 32 / 2 で q / k に
ノルム、チャンネルごとのシグモイドの出力ゲート、サンドイッチ型のノルム、ロジットのソフトキャップがあります。
`./setup-deepseek.sh --model muse-glimmer` で unsloth の [GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
（コミット `29b3d2c`）の `UD-Q4_K_XL`（15.7 GB、既定）か `--quant Q8_0`（29.6 GB）を入れ（Hugging Face の SHA-256 で確かめます）、
パックし、モデルカードのサンプリング（temperature 1.0、top_p 0.95、top_k 64）で設定を書きます。GPU に入らない FFN の行は RAM へ。
GPU 1 枚、NVIDIA か AMD（Radeon AI PRO R9700 で生成 36〜38 tok/s、DFlash の下書きありで 55〜79、32K トークンの読み込みが 26 秒）。**画像**は v1.3.279 から: セットアップが聞きます（unsloth の `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`、3.85 GB と
`strata-vision`。`--no-vision` で飛ばす）。画像 1 枚は最大 1,024 行。エンコーダーは、モデルの横に入る GPU（32 GB の GPU で
UD-Q4_K_XL）では GPU に常駐し、入らないときは CPU で動きます（[docs/SETTINGS](SETTINGS.ja.md#muse-glimmer-15-30b-の画像)）。

**速度と品質。** RTX 5090、全部 VRAM。生成は短いチャットのプロンプトの後、ドラフトなしの tok/s。プロンプトも tok/s。
llama.cpp は同じファイルの llama-bench:

| ファイル | 生成 Abyss / llama.cpp | プロンプト 2K / 8K / 32K（Abyss） | llama.cpp |
| --- | ---: | ---: | ---: |
| `UD-Q4_K_XL` | 87 / 85 | 4,427 / 4,283 / 3,920 | 4,223 / 4,006 / 3,738 |
| `Q8_0` | 53 / 53 | 4,229 / 4,053 / 3,812 | 4,104 / 3,918 / 3,665 |

同じファイルの llama.cpp との KL（UD-Q4_K_XL、4,599 位置）は 0.00037、最上位のトークンの一致は 99.3%。

**ドラフト。** n-gram のドラフトは既定でオン。リポジトリの DFlash-2 ドラフターは任意です。
`./setup-deepseek.sh --model muse-glimmer --dflash` が `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`（2.96 GB。GGUF と同じコミットに
固定し、大きさと SHA-256 を確かめる）を落とし、設定の env に `STRATA_MUSE_DFLASH=<そのファイル>` を書きます（`--no-dflash` で
外す。ファイルは残ります）。VRAM を約 3.1 GB 使います。32 GB の GPU なら UD-Q4_K_XL と常駐の画像エンコーダーの横に入り、
画像つきのリクエストでも使われます。横に FFN が入らないとき（32 GB の GPU で Q8_0）はドラフターを外してそのまま動きます。
UD-Q4_K_XL、貪欲 128〜512 トークンで 114〜209 tok/s（コードが速く、日本語が遅い）。n-gram のドラフトでは 87〜101 です。
出力はドラフトなしと同じです。v1.3.282 から、検証ウィンドウは Q4_K の重みを「内積 1 回ぶんずつ詰め直した活性」と掛けます
（結果のビットは同じで、5〜8 列のとき 12〜21% 速い）。ドラフターの出力ヘッドも int8 の経路で計算します。

**ほかの作者のファイル（v1.3.284）。** 同じモデルを別のリポジトリから入れるキーが 3 つあります。どれもコミットに固定し、
大きさと SHA-256 を確かめます。エンジンの経路、テンプレート、サンプリング、サーバーは同じで、どれも画像を読めます。

| キー | ファイル | サイズ | 生成 Abyss / llama.cpp | プロンプト 2K | llama.cpp との KL | `--dflash` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `muse-glimmer-meta` | Meta 自身の [INT4-Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)（コミット `916bf4e`） | 15.7 GB | 87 / 87 | 4,486 / 4,220 | 0.00037 | 139〜200 |
| `muse-glimmer-unc` | AtomicChat の [Uncensored](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) Q4_K_M（コミット `8ef2a4b`） | 16.9 GB | 79 / 82 | 4,247 / 3,998 | 0.00048 | 150〜153 |
| | 同じ、`--quant IQ4_XS` | 15.2 GB | 88 / 91 | 4,401 / 4,511 | 0.00049 | 128〜152 |
| `muse-glimmer-chips` | Kujirachan の [CHiPS-Abliterated](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-GGUF) UD-Q4_K_XL（コミット `db97750`） | 15.7 GB | 87 / 87 | 4,464 / 4,208 | 0.00042 | 107〜173 |
| `muse-glimmer-abl` | orcarouter の [abliterated](https://huggingface.co/orcarouter/Muse-Glimmer-1.5-30B-abliterated-GGUF) Mix-18G（コミット `0b33827`、v1.3.285） | 18.0 GB | 74 / 78 | 3,913 / 3,928 | 0.00049 | 109〜140 |
| | 同じ、`--quant Mix-12G` | 12.0 GB | 94 / 98 | 4,131 / 4,004 | 0.00056 | 129〜163 |
| `muse-glimmer-gsq` | ISTA-DASLab の [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) IQ3_XXS（コミット `50d3ef7`、v1.3.288） | 12.6 GB | 102 / 107 | 3,027 / 3,707 | 0.00041 | 106〜144 |
| | 同じ、`--quant IQ2_XS` | 11.0 GB | 114 / 119 | 2,868 / 3,598 | 0.00041 | - |
| | 同じ、`--quant IQ2_S` | 11.8 GB | 108 / 113 | 3,028 / 3,560 | 0.00042 | - |
| | 同じ、`--quant IQ3_S` | 13.4 GB | 96 / 102 | 3,131 / 3,816 | 0.00040 | - |
| `muse-glimmer-ora` | Ora Computing の [3.1bpw](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF)（コミット `58f7004`、v1.3.290） | 10.7 GB | 100 / 102 | 3,748 / 3,858 | 0.00049 | 95〜158 |
| | 同じ、`--quant 2.5bpw` | 8.9 GB | 114 / 115 | 4,004 / 3,893 | 0.00057 | - |
| `muse-glimmer-huihui` | huihui-ai の [abliterated](https://huggingface.co/huihui-ai/Huihui-Muse-Glimmer-1.5-30B-abliterated-GGUF) UD-Q4_K_XL（コミット `fe43a2f`、v1.3.299） | 15.7 GB | 87 / 87 | 4,460 / 4,188 | 0.00043 | 136〜196 |
| `muse-glimmer-heretic` | synthetic0x の [Heretic](https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF) Q4_K_M（コミット `80365b3`、v1.3.303） | 16.9 GB | 84 / 87 | 5,054 / 4,806 | 0.00065 | 160〜165 |
| | 同じ、`--quant IQ4_XS` | 15.2 GB | 92 / 96 | 5,282 / 5,474 | 0.00060 | 140〜179 |
| `muse-glimmer-lucid` | mrfakename の [abliterated](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF) INT4-Q4_K（コミット `765cb7a`、v1.3.303） | 15.7 GB | 92 / 93 | 5,283 / 4,990 | 0.00050 | 140〜220 |
| | 同じ、`--quant Q4_K_M` | 16.9 GB | 84 / 87 | 5,007 / 4,762 | 0.00076 | 131〜170 |

v1.3.303 の 2 つのキーは、別の PC（同じ GPU、Ryzen 9 9950X）と別の文章（5,110 位置）で測りました。上の行とではなく、
隣の llama.cpp の値と比べてください。

- **Meta のファイル**は、量子化を意識した学習の INT4 の重みを Q4_K として入れたものです。セットアップはこのリポジトリの
  画像エンコーダー（`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`、1.66 GB）を使い、`--dflash` ではこのリポジトリの INT4 の
  ドラフター（`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`、1.88 GB。ドラフターの BF16 の畳み込みの射影とセレクターは、
  エンジンが Q8_0 の行にして使います）を入れます。ライセンスは Apache-2.0。リポジトリには Meta の利用ポリシー
  （`USAGE_POLICY.md`）もあるので、使う前に読んでください。
- **拒否を編集した 2 つ**（編集したのはそれぞれの作者で、ここでは何も編集しません）は unsloth の画像エンコーダーを使います
  （AtomicChat の mmproj は同じファイルで、Kujirachan のリポジトリには mmproj がありません）。`--dflash` では
  Meta の INT4 のドラフターを使います。元の重みで学習したドラフターですが、編集した重みでも下書きの多くが通ります
  （上の列。出力はドラフターなしと同じ）。こうしたモデルが書く内容は使う人の責任です。
- AtomicChat のファイルには、測った 4,599 位置のうち 1 か所、モデル自身の出力が 2 つの答えの間で入れ替わる位置が
  あります（llama.cpp どうしでも、バッチの大きさを変えるとそこで KL が 11〜12 動きます）。上の KL はそこを除いた値です。
  Q4_K_M の 2 つのファイル（Q4_K と Q6_K の混在）と IQ4_XS では、生成が llama.cpp より 2〜4% 遅くなります。
- **orcarouter の abliterated**（v1.3.285。作者が拒否を取り除いたもの）: imatrix をつけて llama.cpp 標準の型を混ぜた
  2 つのビルドです。Mix-18G（Q4_K / Q5_K / Q6_K。前のほうの層の attn_q と ffn_down は IQ3_S）と Mix-12G（主に IQ2_S /
  IQ3_XXS / IQ3_S）。作者によると Mix-12G では長い推論と数学がはっきり落ちるので、それには Mix-18G を使ってください
  （こちらのテキストでの llama.cpp のパープレキシティ: 11.88 に対して 12.29）。リポジトリはゲート付きです。先に、使う
  トークンのアカウントで Hugging Face 上の条件に同意してください。画像はこのリポジトリの Q8_0 の mmproj
  （`mmproj-Muse-Glimmer-1.5-30B-abliterated-Q8_0.gguf`、2.06 GB。常駐時 4.6 GiB ではなく 2.9 GiB。答えは BF16 の
  ファイルと同じで、その BF16 は unsloth のものと 1 バイトも違いません）、`--dflash` は上の 2 つと同じく Meta の INT4 の
  ドラフターです。ライセンスは Apache-2.0。リポジトリには Meta の利用ポリシー（`USAGE_POLICY.md`、Meta のものと同じ）
  もあるので、使う前に読んでください。生成はどちらのビルドも llama.cpp より 4〜5% 遅くなります。こうしたモデルが書く
  内容は使う人の責任です。

**サーバー。** `reasoning_effort` は low / medium / high / xhigh（既定は xhigh、テンプレート自身の既定）。思考はオフにできません。
モデルはメッセージごとに宛先を書きます: `self` は思考（`reasoning_content`）、`commentary` と `user` は回答。モデルの `atem`
形式のツール呼び出しは OpenAI / Anthropic のツール呼び出しとして返ります。まだのもの: 会話スロット。

## llm-jp-4.2-8b-thinking（ベータ）

エンジンは LLM-jp の llm-jp-4.2-8b-thinking（Apache-2.0。GGUF のアーキテクチャ `llama`）を動かします。日本語と英語の dense の
8B で、32 層、クエリのヘッド 32、KV のヘッド 8、位置は 65,536 トークンまでです。`./setup-deepseek.sh --model llmjp42-8b` で
開発元の [llm-jp/llm-jp-4.2-8b-thinking-GGUF](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking-GGUF)（コミット `65a67ff`）の `Q4_K_M`（5.5 GB、既定）か `--quant BF16`（17.2 GB）を
入れ（SHA-256 で確かめます）、パックし、コンテキスト 65,536 とモデルカードのサンプリング（temperature 0.8、top_p 1.0、
top_k 64）で `abyss-llmjp42-8b-q4_k_m.json` を書きます。NVIDIA だけ（CUDA。AMD の GPU ではまだ動かしていません）、GPU 1 枚、
テキストのみ。`llama` のほかの GGUF はセットアップしません。アーキテクチャは読めますが、トークナイザーと会話の形式は
このモデルのものです。

**速度と精度。** RTX 5090、全部 VRAM、greedy、tok/s。llama.cpp は同じファイルの llama-bench。新しい文章では llama.cpp より
遅く（生成で 3〜7%、プロンプトで 5〜45%）、文が繰り返すところでは速くなります。Q4_K_M でファイルを 1 か所だけ直して
書き直すと 679 tok/s、下書きなしでは 242 です。KL は同じファイルでの 2 つのプログラムの差（6,132 位置）で、ファイル自体の
劣化ではありません。llama.cpp どうしでも、flash attention を切るだけで Q4_K_M は 0.0045 動きます:

| ファイル | プロンプト 2K / 8K / 32K（Abyss） | llama.cpp | 生成 Abyss / llama.cpp | llama.cpp との KL（トークン / プロンプトの経路） | 1 位のトークンの一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M`（**既定**、5.5 GB） | 16,250 / 14,370 / 9,100 | 17,137 / 15,477 / 10,683 | 248 / 266 | 0.0044 / 0.0030 | 98.2% |
| `BF16`（17.2 GB） | 6,970 / 9,510 / 6,590 | 12,554 / 11,665 / 8,764 | 98 / 101 | 0.0003 / 0.0003 | 99.4% |

**VRAM と長い文章。** Q4_K_M はコンテキスト 65,536 で、32 GB の GPU では約 14 GB を使います。12 GB に制限しても
（`STRATA_GLM_VRAM_GB=12`、RTX 5090 で測定）生成の速度は同じ、8 GB では FFN の一部が RAM に行って 62〜115 tok/s です。答えの
トークンは同じです。コンテキストは 65,536 まで使えますが、モデルが長い文章から拾える範囲はそれより短めです。説明書の中に
置いた 1 つの事実を聞くと、9〜12K トークンの文章では 6 回中 6 回、22〜39K では 9 回中 3 回、60K では 3 回中 0 回当てました。
llama.cpp も同じファイルで、当たりも外れも同じ答えです。

**下書き。** ドラフターはありません。繰り返す文を 1 回の窓で最大 7 トークン写します（`STRATA_Q35_COPY_K`。
`STRATA_DS4_SPEC=0` でオフ）。どちらでも答えのトークンは同じです。

**サーバー。** `reasoning_effort` は low / medium / high（指定がなければテンプレートどおり medium。モデルカードの推奨は high）。
思考はオフにできず、オフを頼む要求は low になります。モデルは OpenAI の Harmony 形式で書きます。`analysis` は
`reasoning_content`、`final` は答え、関数の呼び出しは OpenAI / Anthropic のツール呼び出しとして返ります。まだのもの:
2 枚目の GPU、会話スロット、ドラフター。

## Nemotron-Labs Cascade-3-30B-A3B（ベータ）

エンジンは NVIDIA の Nemotron-Labs Cascade-3-30B-A3B（OpenMDW-1.1。GGUF のアーキテクチャ `nemotron_h_moe`）を、トークンの経路と
まとめて読むプロンプトの経路で動かします。エージェント的なコーディング向けの 30B の MoE（1 トークンに約 3B）で、52 層のうち
Mamba-2 のミキサー（畳み込み、selective scan、グループごとの RMS ノルム）が 23 層、MoE が 23 層（ルーティングされる
エキスパート 128 からシグモイドのルーターで top 6 + 共有エキスパート。ReLU^2）、位置を持たない attention が 6 層
（クエリのヘッド 32、KV のヘッド 2、幅 128）です。`./setup-deepseek.sh --model cascade3` で私たちの
[zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/zephel01/Nemotron-Labs-Cascade-3-30B-A3B-GGUF)
（コミット `5ef65e7`）の `IQ4_NL`（18.9 GB、既定）、`--quant Q4_0`（18.9 GB）か `--quant Q5_0`（22.6 GB）を入れ（ルーティング
されるエキスパートがその型で独自の imatrix つき、ほかの行列は全部 Q8_0。SHA-256 で確かめます）、パックし、コンテキスト
65,536 と NVIDIA のサンプリング（temperature 1.0、top_p 0.95）で `abyss-cascade3-iq4_nl.json` を書きます。**ライセンス:**
OpenMDW-1.1（リポジトリの `LICENSE`）。商用も含めて使える寛容なライセンスで、ライセンスと NVIDIA の表示は残します。
GPU 1 枚、NVIDIA か AMD（Radeon AI PRO R9700 で生成 約 130 tok/s、39K トークンの読み込みが 7.7 秒）、テキストのみ。

**ファイル全体を VRAM に。** このモデルのエキスパートの CPU レーンはまだないので、ファイルとコンテキストとプロンプトの経路の
余地が 1 枚の GPU に入る必要があります。IQ4_NL か Q4_0、コンテキスト 64K で約 21.8 GB（24 GB の GPU）、Q5_0 で 25.5 GB
（32 GB の GPU）。セットアップは最初の手順でこれを確かめ、GPU が小さいときは何も落とす前に止まり、入るファイルを示します。
リポジトリの Q8_0（33.6 GB）はセットアップしません。32 GB の GPU に入りません。24 GB の GPU ではエキスパートは全部 VRAM に
収まります。長いプロンプトはエキスパートのプールの一部を借りるので、しばらくいくつかが押し出されます（VRAM を 22〜23.6 GB に
制限して: 生成 286〜336 tok/s、17K トークンのプロンプトの直後の回答だけ 173〜215。32 GB の RTX 5090 では 348）。

**速度と品質。** RTX 5090、全部 VRAM。512 / 2,048 / 8,192 トークンのプロンプトと 128 トークンの生成の tok/s。llama.cpp は同じ
ファイルの llama-bench。短いプロンプトはこちらが遅いです（プロンプトのうち約 60 ms は長さによらない）。KL は厳密に計算した
BF16 のモデルとの値（5,110 位置、トークンの経路 / プロンプトの経路。括弧内は同じファイルを llama.cpp が GPU で動かしたとき）:

| ファイル | プロンプト 512 / 2,048 / 8,192（Abyss） | llama.cpp | 生成 Abyss / llama.cpp | KL |
| --- | ---: | ---: | ---: | ---: |
| `IQ4_NL` | 6,344 / 14,830 / 18,661 | 14,394 / 14,089 / 13,522 | 348 / 342 | 0.0270 / 0.0264（0.0348） |
| `Q4_0` | 5,947 / 14,105 / 18,221 | 14,855 / 14,277 / 13,751 | 354 / 345 | 0.0453 / 0.0449（0.0485） |
| `Q5_0` | 5,858 / 13,885 / 18,172 | 13,373 / 12,914 / 12,507 | 339 / 334 | 0.0159 / 0.0160（0.0259） |

**下書き（v1.3.317）。** 繰り返しの文章は、モデルが確かめる窓でまとめて写します（`STRATA_NH_WINDOW`、常にオン）。ファイルに
ドラフターはありませんが、`./setup-deepseek.sh --model cascade3 --dflash` でこのモデル用に学習されたもの（leventct の DFlash 2 を
LeVraiCNL が Q8_0 の GGUF にしたもの。0.57 GB、OpenMDW-1.1、VRAM 約 1.3 GB）を落とし、`STRATA_NH_DFLASH` を書きます。`--no-dflash` で
外します。回答は変わりません。IQ4_NL、RTX 5090、サーバー経由で 800 トークン、どちらもなし → 写しだけ → 写し + ドラフター（tok/s）:
日本語 352 → 356〜358 → 355、雑談 352 → 349 → 346、コード 352 → 379 → 461、JSON 352 → 437 → 646、与えた文章の書き直し
345 → 1,073 → 1,053。日本語の回答では下書きが当たりにくいので休みます。VRAM を 22 GB に制限したとき（300 トークン、6 つの文章の平均）
346 → 459。

**サーバー。** チャットテンプレートは GGUF 自身のもの（`<think>` つきの ChatML。プロンプトは llama.cpp と同じく BOS から始まります）。
思考は既定でオン。`chat_template_kwargs: {"enable_thinking": false}` でオフ。モデルの Qwen3-Coder 形式のツール呼び出し
（`<tool_call><function=...>`）は OpenAI / Anthropic のツール呼び出しとして返ります。まだのもの:
RAM のエキスパート（CPU レーン）、2 枚目の GPU、会話スロット。

## Ling-3.3-flash（ベータ）

`./setup-deepseek.sh --model ling33`（Xylolabs の IQ2_M、194.4 GB）で `abyss-ling33-iq2_m.json` を作ります。コンテキスト 65,536、
temperature 1.0、top_p 0.95、top_k 20、disk tail skip は 3 です。画像を使うかも聞きます（リポジトリの mmproj 0.9 GB を `abyss-vision` で
動かす。`--no-vision` で飛ばす）。エキスパートは 176 GB で、RTX 5090 + RAM 層 60 GB では 9〜24 tok/s。RAM 192 GB の PC 向けです。会話スロットは
Ling-3.2-air と同じように使えます。`STRATA_LING_MTP` は効きません。NVIDIA、GPU 1 枚。計測の結果は [MODELS](MODELS.ja.md#ling-33-flashベータ)
にあります。

## GLM-5.4（ベータ）

`./setup-deepseek.sh --model glm54`（AtomicChat の GSQ-RCO IQ1_M、185 GB）または `--model glm54-unc`（同じく Uncensored 版）で、
`abyss-glm54-iq1_m.json` / `abyss-glm54-unc-iq1_m.json` を作ります。コンテキスト 32,768、temperature 1.0、top_p 0.95、disk tail skip は 3 です。
遅いモデルで、RTX 5090 + RAM 層 60 GB では 4〜5 tok/s です。RAM 192 GB の PC 向けです。`"reasoning_effort": "low"` を付けないと、
最大の量で考えます。会話は 1 つずつ、テキストのみ、ドラフトなし、NVIDIA のみ。計測の結果と、飛ばす設定の影響は
[MODELS](MODELS.ja.md#glm-54ベータ) にあります。

## Xing4.1-Flash（ベータ）

XingChen-AGI の [Xing4.1-Flash](https://huggingface.co/XingChen-AGI/Xing4.1-Flash)（Apache-2.0、全体 285B・動くのは 17B）は、下の Xing4.1-Preview と同じ形に **IndexShare** を加えたものです。
45 層のうち 12 層だけが自分の DSA インデクサを持ち、残りの 33 層は直前のその層が選んだ位置を使います（GGUF のキーは `deepseek32.attention.indexer.types`）。
`./setup-deepseek.sh --model xing41-flash` で、私たちの 2 つの GGUF（[zephel01/Xing4.1-Flash-GGUF](https://huggingface.co/zephel01/Xing4.1-Flash-GGUF)。公式のチェックポイントから作成）のうち、PC の RAM に合うほうが入ります。`--quant` でもう一方を選べます。

- `32G96G`（91.4 GB、エキスパートは IQ2_XS）: 速度優先。GPU 32 GB + RAM 96 GB 向け。
- `32G128G`（116.8 GB、エキスパートは IQ3_XXS）: 精度優先。GPU 32 GB + RAM 128 GB 向け。

routed エキスパート以外はすべて Q8_0 です。RTX 5090 + DDR5-5200 192 GB で計測しました。数値は [MODELS](MODELS.ja.md#xing41-flashベータ) にあります。サンプリング、思考のオン／オフ、制限
（GPU 1 枚、NVIDIA のみ、会話は 1 つずつ、テキストとツール呼び出しのみ、文脈 32K、`STRATA_DS32_MTP=1` は希望するときだけ）は Xing4.1-Preview と同じです。

## Xing4.1-Preview（ベータ）

エンジンは XingChen-AGI の [Xing4.1-Preview](https://huggingface.co/XingChen-AGI/Xing4.1-Preview)（Apache-2.0、全体 285B・動くのは
17B。GGUF のアーキテクチャ `deepseek32` で、形は DeepSeek V3.2 と同じ: DSA インデクサ付きの MLA 45 層。2,048 位置を超えると、
各クエリはインデクサが選んだ上位 2,048 位置を見ます。最初の 3 層は密な FFN、残りの 42 層は 256 エキスパートの上位 8 と共有 1）を
動かします。1 トークンずつの経路と、一括のプロンプト経路の両方があります。MLA の層は潜在の行だけを持ちます（V のキャッシュなし）。
私たちの [zephel01/Xing4.1-Preview-32G96G-GGUF](https://huggingface.co/zephel01/Xing4.1-Preview-32G96G-GGUF)（91.9 GB、
GPU 32 GB + RAM 96 GB 向け。公式の FP8 のチェックポイントを BF16 に戻してから作りました。MoE の 42 層すべての routed
エキスパートを IQ2_XS、ほかはすべて Q8_0。imatrix は私たちのもので 421,888 トークン。Xing 自身のテンプレートで書いた日本語中心の
チャットに、英語・中国語・日本語・コード・数学を混ぜたもの）は `./setup-deepseek.sh --model xing41` で入ります（ファイルを
Hugging Face の SHA-256 で確かめ、パックし、`abyss-xing41-32g96g.json` を書きます。文脈 32,768、temperature 0.8 / top_p 0.95、
`STRATA_GLM_RAM_GB` は RAM − 34 GB（94 GB で 60、123 GB で 89））。モデルカードの `repetition_penalty` 1.05 は効きません（この経路の
エンジンにペナルティがないため）。NVIDIA だけ: AMD の GPU ではまだ動かしていません。GPU 1 枚: 層の分割はありません。

**思考のオン／オフ。** テンプレート自身の `enable_thinking` です。既定はオンで、`reasoning_effort: "none"` または
`chat_template_kwargs: {"enable_thinking": false}` でオフ（プロンプトは `<_bot></think>` で終わります）。思考の段階はありません:
low / high / max はどれも同じように考えます。ターンの終わりは `<_end>`。速度は RTX 5090（PCIe Gen4 x4）+ RAM 段 60 GB、iGPU
レーンなしで、生成 30.8 tok/s、4K のプロンプト 590 tok/s（3 回の中央値。エキスパートは VRAM のプールと RAM 段にすべて収まり、SSD からは読みません）。
32K のプロンプト（1 回）では、生成 16.7 tok/s、プロンプト 1,226 tok/s。4 層だけの Q8_0 のテストファイルで、モデルの計算を float64 で
書いた参照と比べて KL 0.00017（英語・日本語・コードのプロンプト。トークン経路もプロンプト経路も）。文脈を 32K にしているのは、
このベータで確かめたのがそこまでだからです。もっと長くても読み込めますが、MLA の 45 層それぞれがキャッシュを VRAM に持つので、
128K では 32K より約 6 GB 多く使い、その分エキスパートが VRAM から外れます。まだのもの: MTP ドラフター（MTP 層はファイルに
入っています。エキスパートは IQ4_XS、ほかは Q8_0。ただしパックには入れません）、会話のスロット（一度に 1 つの会話）、画像、AMD（HIP）。ツール呼び出し（モデルの
`<tool_call>NAME<param_key>..</param_key><param_value>..</param_value>` の形）は、v1.3.333 から OpenAI / Anthropic の
ツール呼び出しとして返ります。

**向いている使い方。** XingChen-AGI は Xing4.1-Preview を、エージェントでのコーディングと長いエージェント作業向けに作っています。
モデルカード（作り手自身の計測）では、SWE-Bench Pro V2（Hard51）が 74.5（DeepSeek-V4-Flash-0731 は 60.8、GLM-5.3-Flash は
72.7）、Terminal-Bench 2.1 が 80.8、AutomationBench が 52.3 です。私たちの 32G96G は、私たちの小さなコードの課題 5 問（Python 3 問。
うち 1 問は日本語で依頼、JavaScript、SQL。目で確認）すべてで動くコードを書きました。弱いのは日本語の固有名詞です: 私たちの
日本語の事実の質問 12 問で正解は 8 問（Q8_0 の元ファイルは 11 問）。川・山・作家の名前が崩れます（例: 信濃川が 信濺川 に）。
モデルカードの対応言語は中国語と英語だけです。日本語で使うなら、DeepSeek V4.1（`--model v41`）か Qwen3.8 をおすすめします。

## EXL3 量子化（GLM-5.3-Flash）

v1.3.35 から、エンジンは [exllamav3](https://github.com/turboderp-org/exllamav3) の EXL3 量子化の GLM-5.3-Flash も、
safetensors からそのまま読む。詳しくは [docs/exl3/README.md](exl3/README.md)（英語）。要点:

- **インストール。** `./abyss.sh --setup` のモデル選択に、Maya の GGUF と並んで turboderp の `EXL3-sc_2.10bpw`（88.3 GB）と
  `EXL3-3.05bpw`（125.3 GB）が出る。それぞれにこの PC での向き不向きを表示する: RTX 30 以降のカードに 8 割以上載るなら
  おすすめ、APU の iGPU か AVX-512 の CPU が RAM 層を計算できるなら品質優先の選択肢、AVX2 だけの CPU には向かない。
  `--model EXL3-sc_2.10bpw` で質問を飛ばせる。セットアップでは NVIDIA の GPU のみ。
- **切り替え。** 量子化ごとに設定ファイルと起動スクリプトができる（`maya-exl3-sc_2.10bpw.json`、
  `run-maya-exl3-sc_2.10bpw.sh`）。GGUF と EXL3 を両方入れておき、起動するスクリプトで選ぶ。エンジンは
  `pack/exl3.txt` があれば EXL3 として読むので、設定項目は要らない。
- **手作業で。** `.venv/bin/python tools/exl3_pack.py --model <dir>`（約 5 秒）で `<dir>/maya-exl3.gguf` と `<dir>/pack/`
  ができる。起動は `--glm-pack <dir>/pack`。
- **目安**（RTX 5090 + Radeon 8060S の lane + RAM 94 GB、採点 1,000 トークン）: sc_2.10bpw は nll 1.591〜1.598、1 位一致
  63.3〜63.7%（Maya-S-v2-IQ2_XXS は 1.634 / 62.3%）。1 トークン 18.8 ms（同 15.4 ms）。v1.3.36 で iGPU のトレリス
  復号を `v_sad_u8` と `v_dot2_f32_f16` にした（v1.3.35 は 22.4 ms）。

## 複数のリクエストを同時に（`"parallel"`、Inkling 2 Mini、ベータ）

既定ではサーバーはリクエストを 1 本ずつ答え、残りは待たせる。Inkling 2 Mini（全 expert が VRAM）では、エンジンが
複数をまとめて動かせる: 実行設定に `"parallel": 4`（または `args` に `--parallel 4`。`"auto"` は全 expert が VRAM に
残る範囲で最大 8。それより大きい N はそこまで減らす: expert が VRAM の外に出ると答えが変わるため）。リクエストごとに
自分の lane（KV キャッシュと短い畳み込みの状態、`--max-context` 16K トークンあたり約 0.97 GB）を起動時に確保するので、
混んできてから VRAM が足りなくなることはない。N 本を超えたリクエストは待ち行列（先着順）に入る。32 GB のカードで
16K トークンなら 8 本、40960 なら 4 本。短いプロンプトは長いプロンプトの残りより先に読むので、短い質問が他の
リクエストの 32K の文脈の後ろで待たされることはない。

目安（RTX 5090、UD-Q4_K_XL、greedy、512 トークン。Abyss-tools の `bench/batch/drive.py`）:

| 動いているもの | 1 本あたり tok/s | 最初の 1 トークンまで | トークン間の最長の間 |
| --- | ---: | ---: | ---: |
| 1 本だけ | 196 | 0.04-0.06 s | 9 ms |
| 同時 2 本 | 128-129 | 0.05-0.11 s | 12 ms |
| 同時 4 本 | 90-92 | 0.01-0.20 s | 15-17 ms |
| 同時 8 本 | 59-62 | 0.01-0.49 s | 21 ms |
| 1 秒ごとに 1 本、計 4 本 | 106-131 | 0.01-0.04 s | 12 ms |
| チャット 2 本（2 本目は 0.5 s 後） | 139 ずつ | 0.01-0.03 s | 8 ms |
| 1,024 トークンの長い答えの間に短い質問 4 本が出入り | 154（長い方）、127-129 | 0.01-0.03 s | 8-10 ms |
| 3 本が動いているところに 8K トークンのプロンプト | 83-84（3 本） | 1.45 s（8K の方。単独 1.03 s） | 37 ms（3 本） |
| エージェントの 8K 文脈（lane が保持）、0.3 s 後に別の 8K、短い質問 | 99 / 122 / 88 | 0.15 / 1.29 / 0.23 s | 35 ms |
| 同じ 8K の会話の次のターン（lane が会話を保持） | 190 | 0.18 s | 8 ms |
| 3 本中 1 本を 50 トークンでキャンセル | 125-127（残り 2 本） | - | 15 ms |
| 40960 トークン・4 本: 16K の文脈、0.5 s 後に 32K、1 s 後に短い質問 | 61 / 124 / 29 | 2.5 / 7.1 / 1.5 s | 38 ms（32K を読んでいる間） |

全リクエストの合計: 同時 2 本 251 tok/s、4 本 342、8 本 450（1 本だけ 196）。

- **答えは 1 本のときと同じ。** まとめたステップの各行は、そのリクエストが単独で計算するものと同じ計算（自分の位置、
  自分のキャッシュ、同じ順の和）なので、同時に流した答えは単独のときとビット単位で同じ（上の全リクエストで md5 を確認）。
  プロンプトがプロンプト経路の chunk（32 GB のカードで 1,280 トークン）以下なら `"parallel": 1` とも同じ。それより長い
  プロンプトは、ほかに何が動いていてもその chunk ごとに読む。`"parallel": 1` では 32K を 1 回で読むので、そこでは
  答えの最後のビットが違うことがある（`--prefill` の chunk を変えたときと同じ）。1 本だけのときは通常の token の経路で decode する。
- **新しいリクエストはすぐ合流する。** プロンプトは decode の合間に読む: 短いプロンプトなら走っているストリームの停止は
  1 回約 12-20 ms。長いプロンプトは chunk（`STRATA_PAR_CHUNK`、プロンプト経路の chunk、1 つ約 160 ms）に分けて読み、chunk の中でも
  48 層の 8 層ごとに走っているストリームの decode を 1 ステップ挟む（`STRATA_PAR_YIELD`）。chunk の和は変わらず、8K のプロンプトを
  読む間の止まりは最長約 35 ms（前は 161 ms）、8K の最初のトークンも同じくらい早い（1.44 s。前は 1.50 s）。読み終えた会話の
  コピー（8K で約 75 ms）は他のストリームを止めずに裏で行う（`STRATA_PAR_SNAP_ASYNC`）。
- **会話の再利用は lane ごと。** 終わったリクエストの lane はその会話を持ち続け、新しいリクエストは「そのプロンプトが続きに
  なっている会話」を持つ空き lane に入る（エージェントが同じ文脈を送り直しても、新しい部分だけ読む）。
- **キャンセル**（クライアントの切断）はその 1 本だけを止める。
- `"parallel"` が 2 以上では使えないもの: drafter（`STRATA_INK_DRAFT`、`STRATA_INK_DSPARK`。1 つの会話を読むため）、画像、
  リクエストごとの無検閲化 / control vector の切り替え（エンジンの既定になる）、penalty、ディスク / RAM の会話スロット。
  プロンプト経路は expert pool の尾を借りる代わりに専用の 2 GB（`STRATA_PAR_PREFILL_MB`）を持つので、16K のプロンプトを
  単独で読むときは `"parallel": 1` より少し遅い。
- ほかのモデルは今はこの設定を無視する（1 本ずつ）。

## メモリと速度

エンジンは、密な重み（UD-Q2_K_XL で 6.2 GB）、キャッシュ、prompt 用のバッファを置いた残りの VRAM をエキスパートで
埋め、空き RAM から pinned の RAM 層を確保し、足りない分は必要なときに SSD から読む。使ったエキスパートを
`<pack>/expert_usage.txt` に記録し、次の起動ではそれを先に読み込む。

RTX 5090（PCIe Gen4 x4、400 W）+ RAM 123 GB、iGPU レーンなし、Abyss v1.3.225 での実測（UD-Q2_K_XL、attention は GGUF のままの
Q8_0、コンテキスト 65536、全エキスパートが VRAM 22 GB + RAM 70 GB に載った状態、3 回の中央値）。swe-bench の行は前の PC
（Ryzen AI Max+ 395、RAM 94 GB、iGPU レーンあり）の数字:

| | |
| --- | --- |
| 生成（1,024 トークンの応答、文章 / コード、greedy、サーバー） | 72.8 / 67.0 tok/s（前の PC: 約 92〜95） |
| 生成（swe-bench のコーディング問題 16 問 × 3、サンプリングあり、通し） | 約 100 tok/s（通しで 1 トークン平均 10.1 ms。1,024 トークンの応答では単発 1 トークン 11.1 ms、2 トークンの検証窓 14.6） |
| 生成（swe-bench のコーディング問題 60 問 × 5、サンプリングあり、通し） | 約 107 tok/s（1 問 100.5〜114.5。v1.3.27） |
| 生成（コンテキスト 125K トークン） | 69.9 tok/s（前の PC: 約 65） |
| prompt（8K / 32K / 125K トークン、CLI、1 回目） | 1,287 / 3,051 / 2,856 tok/s（前の PC、サーバーの 2 回目: 約 1,630〜1,760 / 約 3,100〜3,270 / 約 2,800） |
| 起動（重み + エキスパートの読み込み） | 約 1 分 |
| 65536 トークン分のアテンションキャッシュ | 0.44 GB |

（前の PC の数字: 生成は Abyss v1.3.21、Q5_K の attention pack（上の「軽い dense pack」。配布 GGUF のままなら約 82〜84 と約 91〜94）。
prompt と 125K は v1.3.16〜1.3.18、配布 GGUF のまま。今の応答が遅いのは、iGPU レーンがなく attention が Q8_0 のため。
その PC・同じファイルで llama.cpp `bed0a8566` は `-ngl 99 -ncmoe 32` で生成 28〜30 tok/s、
prompt は ubatch 512 で 78 tok/s、ubatch 8192 で 660 tok/s。）各リリースの数値と測り方は
[CHANGELOG.md](../CHANGELOG.md) にある。

起動直後や、メモリがモデルより少ない環境では、エキスパートを SSD から読むので遅くなる。RAM 層のエキスパートは、
一部を CPU が計算し、残りを GPU が PCIe 経由で取り寄せる。その配分は起動時に測って決める。

**iGPU レーン。** AMD の APU（Ryzen AI Max+ 395 の Radeon 8060S）では、内蔵 GPU が CPU と同じメモリを約 240 GB/s
で読める（CPU のスレッドは約 75 GB/s）。ROCm が入っていて `libabyss_igpu.so` がビルドされていれば、エンジンは
起動時に RAM 層を内蔵 GPU に登録し、RAM 層のエキスパートを CPU の代わりに内蔵 GPU で計算する（コピーはしない）。
どちらで計算するかは起動時に両方を測って決め、ログに出す（`iGPU lane: an expert 0.046 ms vs 0.107 on the CPU's
16 threads`）。内蔵 GPU がはっきり速くない場合（1.5 倍、`STRATA_GLM_IGPU_MARGIN`）、正確な合算が有効な場合（Qwen3.8）、
ライブラリか HIP のデバイスがない場合は CPU で計算する。
prompt のまとめ処理でもこのレーンを使う。prompt のチャンクが必要とする RAM 層のエキスパートを、CPU のスレッドではなく
内蔵 GPU で計算する（8K の prompt で +40%）。レーンの呼び出しには期限がある（`STRATA_GLM_IGPU_TIMEOUT_MS`、20 ms）。
カーネルドライバが内蔵 GPU のキューを止めているとき（起動後の数分間、読み込みのあとにカーネルがメモリを回収する間に
起きる）は、遅れた呼び出しが終わるまで CPU のスレッドが引き継ぎ、起動時の計測はきれいに測れるまでやり直す。

**投機デコード（`STRATA_DS4_SPEC`、既定でオン）。** この GGUF にはドラフトモデルがないが、応答は prompt や応答の
前のほうに出てきた並び（コード、ファイルパス、ツール呼び出し）を繰り返すことが多い。エンジンは直近 3 トークンが
前に出てきた場所を探し、その続きを次の 1 トークンと一緒に 1 回で確かめ（検証の窓）、モデルの答えと一致する間だけ
採用する。出力は使わない場合と同じで（同じロジットに同じサンプラー。`STRATA_DETERMINISTIC=1` ではバイトまで同じ）、
速さだけが変わる。v1.3.145 から DeepSeek V4 0731 では 1 回の窓に最大 5 トークンを下書きする
（`STRATA_DS4_SPEC_ADAPT`）。繰り返しの各位置は当たり続けている間だけ使い、窓の幅は、この機械で幅ごとにかかる時間と
残るトークン数から決める（`STRATA_DS4_SPEC_COST`）。4〜6 列の窓は 2 列の窓とあまり変わらない時間で済む。1 回の時間の大半は
CPU レーンが計算する RAM 層の expert で、列どうしで同じ expert を多く使うため。RTX 5090 + RAM 123 GB、内蔵 GPU なし、
4K 前後の prompt + 512 トークン（貪欲）、3 回の中央値、v1.3.144（1 回の窓に 1 トークン）との比較:

| DeepSeek V4 0731 UD-Q2_K_XL | v1.3.144 | v1.3.145 |
| --- | :---: | :---: |
| Python のファイルの書き換え（型ヒント、prompt 約 3K トークン） | 73.3 tok/s | 88.6 tok/s（+20.9%） |
| swe-bench 風のバグ修正（t030） | 82.2 tok/s | 92.0 tok/s（+11.9%） |
| 英語の散文（4K の prompt） | 71.1 tok/s | 71.4 tok/s（+0.5%） |
| 日本語の散文（鉄道史） | 76.0 tok/s | 74.7 tok/s（−1.7%） |

DeepSeek V4.1 1017 も 1 回の窓に最大 5 トークンを下書きする（v1.3.146）。それまで V4.1 の窓は batched だけで、
全列の attention のあと、全列の CPU レーンの expert を GPU が待っていたため、広い窓は割に合わなかった（swe-bench の文で
+1.9%、書き換えで −0.3%）。いまは V4 と同じ pipelined：列を 2 つのグループに分けて別々のストリームに流し、片方のグループの
RAM 層の expert を CPU レーンが計算している間に、GPU がもう片方の attention を進める（6 列の窓 91.6 → 70.4 ms）。
同じ機械と測り方で、1 回の窓に 1 トークンとの比較:

| DeepSeek V4.1 1017 Compact JA256 | 1 回の窓に 1 トークン | 最大 5 トークン |
| --- | :---: | :---: |
| Python のファイルの書き換え（型ヒント、prompt 約 3K トークン） | 55.5 tok/s | 71.5 tok/s（+28.8%） |
| swe-bench 風のバグ修正（t030） | 64.4 tok/s | 77.1 tok/s（+19.8%） |
| 英語の散文（4K の prompt） | 61.6 tok/s | 62.2 tok/s（+1.0%） |
| 日本語の散文（鉄道史） | 66.8 tok/s | 66.3 tok/s（−0.7%） |

`STRATA_DS4_SPEC=0` で下書きをオフ、`STRATA_DS4_SPEC_ADAPT=0` で V4 / V4.1 も 1 回の窓に
1 トークンと採用率のゲートに戻る。GPU を分割しているときも使う（v1.3.26）。

## DSpark のドラフトモデル（DeepSeek V4 Flash）

v1.3.43 から、DeepSeek V4 Flash 0731 に DeepSeek の DSpark ブロックドラフトモデルを並べて動かせる。DeepSeek V4 の 3 層が
本体の 40〜42 層の出力を読み、次の 5 トークンをそれぞれの確信度つきでまとめて提案する。確信度 0.6 以上が続く先頭の下書きを、
そのトークンと一緒に 1 回の検証の窓に通し、本体のサンプリングと一致したものだけを残す。回答は本体が出すものとして変わらず、
変わるのは 1 トークンあたりの時間だけ。ファイルは公式のドラフトモデルを bleysg が GGUF にした
[`DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf`](https://huggingface.co/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF)
（6.94 GB、MIT。expert は Q2_K、Markov ヘッドは Q8_0）。

**オンにする。** `./setup-deepseek.sh --dspark` がダウンロードして SHA-256 を照合し、設定に書き足す:

```json
"env": {"STRATA_DS4_DSPARK": "/home/you/llm/apps/Abyss-data/models/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF/DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf"}
```

そのあとサーバーを再起動する（`../Abyss-tools/abyss.sh restart`）。`./setup-deepseek.sh --no-dspark`（またはこの行を消す）で
オフに戻る。起動時のエンジンのログの `dspark:` の行に、読んだファイルと使った VRAM が出る（`3 stages over target layers
40-42, 5 drafts a step; 6.48 GB on CUDA0 ...`）。使えるのは DeepSeek V4 Flash 0731 を GPU 1 枚で動かすときだけで、層の分割、
MTP ブロックとは併用できない（DeepSeek V4.1 は専用のドラフターのファイルを使う。[DeepSeek V4.1 Flash](#deepseek-v41-flash)）。そのときは `dspark: not loaded - <理由>` と出て、本体はドラフトモデルなしで動く。

**自動で読む（v1.3.145）。** `STRATA_DS4_DSPARK` がないとき、エンジンはモデルの置き場でファイルを探し
（`<models>/bleysg/DeepSeek-V4-Flash-DSpark-drafter-GGUF/DSpark-drafter-Q2K-Q8-MarkovQ8-0731.gguf`。`--dspark` が置く場所）、
ドラフトモデルの 6.48 GB を引いても expert のプールにモデルの全 expert が入るときだけ読む。目安は 48 GB 以上のカード。
32 GB のカードでは読まない。そこではドラフトモデルが取る 6.5 GB の分だけ expert のプールが小さくなり、上の n-gram の窓の
ほうが速い（書き換えの作業でドラフトモデルあり 75.9、n-gram の窓 88.6 tok/s。swe-bench の文で 78.3 と 92.0）。ログには `dspark: the drafter beside the models (no STRATA_DS4_DSPARK) - on` または `- off` と
大きさが出る。`STRATA_DS4_DSPARK=0` でどこでも読まない。`STRATA_DS4_DSPARK=<ファイル>` なら VRAM に関係なく読む（これまで
どおり）。`STRATA_DETERMINISTIC=1` のときと、共有メモリ（DGX Spark）では自動では読まない（使うならファイルを指定する）。

**かかるもの。** ドラフトモデルは重みと expert をすべて VRAM に置く。6.48 GB で、その分 expert のプールが小さくなる。
v1.3.144 までは RAM 層をドラフトモデルなしのときの大きさのままにしたので、いちばん使われない約 6.5 GB の expert は SSD から
読んでいた。v1.3.145 からは、RAM 全体の上限（RAM の 73%、100 GiB 以上の PC では RAM − 24 GB）に余裕があれば RAM 層が
その expert も持つ（RTX 5090 + 123 GB の V4 0731 で pinned 70.0 → 76.5 GB、ディスク読みなし）。`STRATA_DS4_DSPARK_TIER_CAP=1`
で前の上限に戻る。RAM 94 GB の PC を守っているのはこの全体の上限で、そこで RAM 層が 73.9 GB を pinned にすると空きが 13 GB に
なり、8K の prompt に 11 秒ではなく 301 秒かかった。下書き 1 回は AI PRO R9700 で約 4.4 ms。

**同じトークン（v1.3.145）。** V4 0731 の 3 列以上の窓（DSpark のもの、`STRATA_DS4_SPEC` を 2 以上にした n-gram のもの）は、
`STRATA_DETERMINISTIC=1` でもトークンごとの答えから離れることがあった（4K の prompt で 16 トークン目）。窓の dense の GEMV が
トークン経路と違う順に足していたこと（今は `STRATA_DS4_VERIFY_EXACT`）、pipelined の窓で同じグループの 2 列が expert の
作業領域を 1 組で共有していたこと、捨てた列の compressor ring の行が、あとのブロックの終わりで読む行に重なりえたこと、の
3 つ。すべて直し、ドラフトモデルありの答えは `STRATA_DS4_DSPARK=0` と同じになった。
DeepSeek V4.1 はまだそうなっていない。DSpark ドラフトモデルありで `STRATA_DETERMINISTIC=1` にしても、僅差の 1 位が
入れ替わることがある（自作の 132G と JA256 の GGUF、8K プロンプト + 512 トークンの 71〜72 トークン目。2 トークン後には
同じ文に戻る。v1.3.225、2026-11-28）。普段の使い方では、V4.1 の greedy の答えはドラフトモデルなしでも回ごとに変わる。

**速さ**（AI PRO R9700、OCuLink PCIe Gen4 x4。RAM 94 GB の Ryzen AI Max+ 395 の PC。UD-Q2_K_XL と Q5_K の attention pack、
サーバー経由）:

| | ドラフトモデルなし | DSpark |
| --- | :---: | :---: |
| swe-bench のコーディング 6 問（サンプリングあり、通し）、内蔵 GPU なし | 48.4 tok/s（v1.3.42） | 61.9 tok/s |
| 同じく内蔵 GPU レーンあり | 51.7 tok/s（v1.3.41） | 67.3 tok/s |
| 1,024 トークンの回答、コード / 散文（貪欲、内蔵 GPU なし） | 46.6〜48.6 / 47.2〜47.5 tok/s | 63.4〜66.4 / 50.5〜51.4 tok/s |
| prompt 8K / 16K | 850 / 978〜1,028 tok/s | 799 / 977〜1,000 tok/s |

swe-bench の問題ごとに +16〜32%。これらの問題では下書きの 68〜82% が受理され、1 回の確認で 2.7〜3.7 トークン進む（コードを
写す問題では 4.7）。散文の伸びがいちばん小さい（1 回 2 トークンほど）。検証の窓は 1 列あたり約 9 ms かかり、これは CPU
レーンが 1 トークン分の RAM 層 expert を計算する時間（8.4 ms。RAM の約 93 GB/s で約 93 個）とほぼ同じ。速さを決めているのは
ドラフトモデルではなく窓なので、速い GPU より速い CPU / RAM や内蔵 GPU レーンのほうが効く。NVIDIA では、借りた
DGX Spark（v1.3.114）で生成が 21.0 → 22.8 tok/s になり、下書きの 78% が受理された。

**1 回ごとの選び方。** 直前の 3 トークンが prompt か回答の前のほうに出ていれば、その続き（最大 5 トークン）を窓の下書きに
して、ドラフトモデルは動かさない。ただし、その繰り返しが当たり続けている間だけ: 毎回、繰り返しの提案を実際に出たトークンと
照らし、位置ごとの当たり率を追う。先頭の位置が 0.75 を下回るとドラフトモデルに切り替え、そうでなければ位置ごとの当たり率の
積が 0.5 以上の長さまで繰り返しを使う。確信度の高い下書きがなければ、そのトークンだけを処理する。回答ごとにエンジンの
ログに出る `ds4 dspark:` の行に、窓の数、下書きと受理の数、1 回で進んだトークン数が出る。

**設定項目**（設定ファイルの `env`）:

| 設定 | 既定 | |
| --- | --- | --- |
| `STRATA_DS4_DSPARK` | 自動 | `<ドラフトモデルの GGUF>`: DeepSeek の DSpark ドラフトモデルを読み、それで生成する。`0`: 読まない。指定なし（v1.3.145）: モデルの置き場のファイルを、読んだあとも expert のプールに全 expert が入るときだけ読む（48 GB 前後以上のカード。32 GB のカード + RAM 層では n-gram の窓のほうが速いので読まない）。`STRATA_DETERMINISTIC` と共有メモリでは読まない |
| `STRATA_DS4_DSPARK_TIER_CAP` | オフ | `1`: ドラフトモデルがあるとき、RAM 層をドラフトモデルなしの大きさのままにする（v1.3.43〜v1.3.144 の動き。押し出された約 6.5 GB の expert は SSD から読む）。オフ: RAM 全体の上限で RAM 層の大きさを決める |
| `STRATA_DS4_DSPARK_THR` | 0.6。Qwen4 / Qwen3.8-Flash-Next の MTP ブロックは 0.75、HIP の Qwen4 は 0.5（AI PRO R9700、UD-IQ3_XXS、貪欲の回答 6 つの平均 126.6 → 131.2 tok/s、文章は同じ） | 下書きに必要な確信度。下回る最初の下書きで窓を打ち切る（swe-bench: 0.7 で 61.3、0.8 で 59.8 tok/s、0.6 は 61.9。ds4 は 0.7）。v1.3.255 から、drafter が埋めなかった最初のスロットでも窓を打ち切る。`0` でも MTP の連鎖の空きスロットが窓に入らない（Qwen4 UD-Q4_K_XL は「glm router: invalid expert ID」で止まっていた） |
| `STRATA_DS4_DSPARK_K` | 5 | 1 回の窓の下書きの上限（1〜5） |
| `STRATA_SPEC_SAMPLING` | オフ | （qwen35 / qwen35moe の NextN ドラフター：Qwen3.8-27B、9B の各モデル、Ornith）サンプリングの要求で投機的サンプリングを使う。ドラフターが下書きをサンプリングで引き、窓は各下書きを確率 min(1, p/q) で残し、外れたら max(0, p − q) から引き直す。出るトークンの分布は下書きなしと完全に同じで、残る下書きが増える。`1`: seed を指定しない要求、`2`: seed つきの要求（と CLI の `--seed`）も。この場合、同じ seed の答えは前と変わる。greedy には影響しない。RTX 5090、Qwen3.8-27B UD-Q4_K_XL、9 seed × 512 トークン：温度 1.0 で +1.5 / +2.5 / +1.8%（コード / 英語 / 日本語）、0.6 で −0.5%。NextN のドラフターでは効果が小さい。`STRATA_SPEC_SAMPLING_DTEMP=<f>`: ドラフターが温度の f 倍で引く（0.5 / 0.7 は良くならなかった） |
| `STRATA_Q35_COPY_K` | 7 | （NextN の下書き役がある dense の qwen35: Qwen3.8-27B、Qwen3.5-9B、MiMo-9B。v1.3.309 から DFlash 2 つきの Qwen4-35B-A3B と、下書き役のない llm-jp-4.2-8b も。v1.3.310 から NVIDIA では、Muse-Glimmer と Qwen3.8-Flash-Next（下書き役の有無を問わず）、MTP つきの NemoChonk-Nano も）文の繰り返しから写す下書きの最大数。写す元は、直近 4 回の 3 トークン一致のうち最も長いもの、または直前 8 トークンの表。本数は実測の当たり率と窓の時間から決め、NextN より得なときだけ使います。`0` で v1.3.170 より前（最大 5）。RTX 5090、Qwen3.8-27B L-Q4_0: edit +22.7%、swe-bench +52.2%、文章 +3〜6%。Qwen4 の edit +30%（654 → 858 tok/s）。v1.3.309 → v1.3.310: Muse-Glimmer Heretic Q4_K_M の edit 145 → 382、下書き役なしの Flash-Next IQ3_S の edit 156 → 199、繰り返しのない文章は変わらず。出力は下書きなしと同じ |
| `STRATA_Q35_DFLASH` | （収まるときはセットアップが書く） | Qwen3.8-27B: z-lab の DFlash 2 下書き役の GGUF（`Qwen3.8-27B-DFlash2-Q4_K_M.gguf`）。ステップごとに実測の「トークン / ms」で NextN ブロックと選び分ける。モデルの FFN が一緒に VRAM に収まらないときは起動時に外す。RTX 5090 L-Q4_0: code +24.6%、think +20.3%、日本語は同じ（[Qwen3.8-27B](#qwen38-27bdense)）。未設定: NextN ブロックだけ |
| `STRATA_Q35_DFLASH_KEEP` | 0 | `1`: FFN が一緒に VRAM に収まらなくても DFlash 2 を残す（FFN の行が RAM に回る。16 GB のカードでは遅くなる） |
| `STRATA_Q35_DFLASH_PICK` | 0 | `1`: 毎ステップ DFlash 2、`2`: 毎ステップ NextN（比較用）。0: 実測で選ぶ |
| `STRATA_Q35_COPY_KEY8` | オン | （`STRATA_Q35_COPY_K` と一緒に）写す元を直前 8 トークンの表でも探す。`0` で 3 トークン一致だけ |
| `STRATA_Q35_VERIFY_ROWS` | オン | （dense の qwen35 の検証窓）列ごとの正規化と SwiGLU を 1 回の起動でまとめて計算（値は同じ。Qwen3.8-27B の 8 列の窓で 28.1 → 24.9 ms）。`0` で列ごとに起動 |
| `STRATA_DS4_DSPARK_CHAIN` | オフ | `<p>`: 1 つずつのしきい値の代わりに、確信度の積が p 以上の間の下書きを使う |
| `STRATA_DS4_DSPARK_NGRAM` | オン | 文中の繰り返しを先に使う（上の説明）。`0`: 毎回ドラフトモデル |
| `STRATA_DS4_DSPARK_NGRAM_P` / `_NGRAM_CHAIN` | 0.75 / 0.5 | 繰り返しを使う先頭位置の当たり率 / その長さを決める位置ごとの当たり率の積 |
| `STRATA_DS4_DSPARK_EXPERTS` | 256（全部） | ドラフトモデルの 1 段あたりの VRAM の expert 枠（8〜256。256 で 1 段 2.1 GB）。枠のない expert はその行から外し、下書きのあとによく使うものを入れ替える。128 / 64 で 3〜5 GB 返せるが、本体の VRAM ヒットは 2 ポイントしか上がらず、下書きは 30〜50% 遅くなる（24 GB のカード向けの選択肢。そこでは未計測） |
| `STRATA_DS4_DSPARK_UPLOADS` | 4 | 下書きのあとに 1 段あたり枠へコピーする expert の数（0〜8） |
| `STRATA_DS4_DSPARK_PROF` | オフ | `1`: 終了時の報告に、ドラフトモデルの GPU 時間を段階ごとに出す |
| `STRATA_DS4_DSPARK_LOG` | オフ | `<n>`: n 回の窓ごとに、平均の時間と幅を出す（stderr） |

## 実行時の無検閲化（`--uncensor`）

v1.3.71 から、動かしながらモデルの拒否の方向を取り除けます。リクエストごとに入り切りでき、ファイル（16〜82 KB）はモデル自身から
`--abl-build` で作ります。有効にする方法、ファイルの作り方と確かめ方、実測、以前からある方法は、すべて
[UNCENSOR.ja.md](UNCENSOR.ja.md) にまとめています。

v1.3.249: 拒否の方向が深さで回るモデル（Qwen4-35B-A3B など）向けに、層ごとの方向（ABL4 のファイル、
`--abl-build --abl-per-layer 0 --abl-from L`）を足しました。`tools/abl_prompts.py --ja` で、`data/abl/` に入れた日本語の
作成用依頼文を足せます。Qwen4 の作り方（そのまま貼れるコマンド）と測った結果は
[UNCENSOR.ja.md の層ごとの方向](UNCENSOR.ja.md#層ごとの方向)にあります。

## 設定項目

（設定ファイルそのもの、つまり場所とすべての項目は [SETTINGS.ja.md](SETTINGS.ja.md) にあります。）

エンジンへの環境変数。設定ファイルの `"env"` に書く（Maya の全項目は [docs/maya/README.md](maya/README.md#tuning)。
ここで特に関係するもの）:

| 設定 | 既定値 | |
| --- | --- | --- |
| `STRATA_GLM_WARM` | オン | `0`: 起動時に読み込まない（使われたエキスパートから載っていく。最初の応答が遅い） |
| `STRATA_GLM_RAM_GB` | 空き RAM から | pinned の RAM 層の大きさを GB で固定。大きくすると SSD の待ちは減るが、そのエキスパートは CPU のレーンが計算する。DDR4 のデスクトップの V4.1 で 80 → 88 GB にすると SSD の待ち 11.1 → 8.7 ms、レーン 9.4 → 10.6 ms、生成 +3%（docs/BENCH）。RTX 5090（Gen4 x4）＋ 121 GB の V4.1 1214 132G では 60 → 80 → 90 GB で生成 +11〜12% / +16〜19%、8.8K のプロンプト 488 → 663 → 817 tok/s（docs/deepseek41）。RAM は 30 GB ほど空けておく: RAM 層は pinned なので、超えると OOM で止まらずに PC 全体が固まる（121 GB の PC で 100 GB）。セットアップは V4.1 で RAM − 34 GB を書く。自分で決めるときは `--env STRATA_GLM_RAM_GB=<n>` か設定の "env" |
| `STRATA_GLM_PIN_CAP_GB` | なし | テスト用。RAM 層とその前後の pinned のバッファの合計がこの GB を超えると確保に失敗させ、RAM より先に pin できる量が尽きる GPU ドライバー（Windows の AMD、#49）をまねる。そのときの起動の動きを確かめられる: 小さいバッファは RAM 層より先に pin し、RAM 層は残りに合わせて縮み、層の後に 512 MB の予備が入らないときは止まらずに層のスロットを返す（ログに `gave back ... GB of RAM-tier slots`） |
| `STRATA_GLM_EXPERT_HELPER` / `_GIB` | オフ / 13 GiB | DeepSeek V4.1、CUDA と HIP（HIP は今回から。Radeon 2 枚での実走はまだ）: 2 枚目の GPU の番号（例 `1`）と、そこに常駐させるデコード用エキスパートの置き場の大きさ。`0` でオフ。プロンプトは 1 枚目のまま。GPU が無い、置き場が入らない、ヘルパーでエラーが出たときは CPU で計算します。分割しない native pack と CPU レーンが必要で、レイヤーグラフはオフのとき。DSpark の検証窓でも使います（v1.3.94）。v1.3.280 から、最初の配置のあとでヘルパーを CPU レーンと比べて値踏みし（v1.3.281 から 5 回測った中央値）、見積もりではっきり遅い（2% を超えて遅い）ときだけその場で使いません（`expert helper declined: the CPU lane is cheaper (...)`、ヘルパーなしで動く、#77）。それ以外（`-> to the decode trial`）は、デコードの最初のステップでヘルパーのオン・オフを交互の窓で試し、3% 以上速いときだけ使い続けます（`expert helper trial: on X tok/s, off Y tok/s -> kept | declined`、使わないときはそのリクエストの終わりに置き場を解放）。`STRATA_GLM_EXPERT_HELPER_TRIAL=0` で試しを省きます（`=N` は窓のステップ数、既定 16）。`STRATA_GLM_EXPERT_HELPER_FORCE=1` で値踏みも試しもせず、測るために使い続けます（`STRATA_GLM_EXPERT_HELPER_TRIAL` も指定すると試しは行い、その結果で決めます）。[設定と制限（英語）](EXPERT_HELPER.md) |
| `STRATA_GLM_RAM_HEADROOM_GB` | 6（ユニファイドメモリでは 16） | RAM 層を決めるとき、システムのために空けておく RAM。AMD のセットアップは config に 16 を書く |
| `STRATA_PAGEFILE_GROWTH` | on | Windows: RAM 層（とほかの空き RAM の判定）で、ページファイルがこれから広がれる分もコミットの空きとして数える。システム管理のページファイルは RAM の 3 倍か 4 GB の大きいほう（ドライブの 1/8 まで）、初期サイズ < 最大サイズで設定したものは最大サイズまで。どちらもドライブの空きから 1 GB を残した量を超えない。v1.3.174 より前は今のサイズだけを数えていたため、初期 8 GB / 最大 32 GB のページファイルでは RAM 層が空き RAM より数 GB 小さくなっていた。`0` で以前どおり今のサイズだけを数える。サイズ固定（初期 = 最大）のページファイルには影響しない |
| `STRATA_GLM_RAM_FRAC` | 0.73 | Linux・単体 GPU で `STRATA_GLM_RAM_GB` がないとき、RAM 層が pin する RAM の上限は「RAM 全体のこの割合」と「RAM 全体から `STRATA_GLM_RAM_KEEP_GB` を引いた量」の大きいほう（RAM が 100 GiB 以上の機械だけ。それより小さい機械は今までどおり割合だけ）。94 GB 機で 73% を超えて pin するとスラッシングした。これだけを設定すると割合だけで上限を決める（KEEP より前の動き）。0.05〜0.95 に収める（上限を外す値はログに一行出して丸める） |
| `STRATA_GLM_RAM_KEEP_GB` | 24 | Linux・単体 GPU で `STRATA_GLM_RAM_GB` がないとき、RAM 全体のうち RAM 層に使わずに残す量。ページキャッシュ（シャードや V4.1 の Engram 表）、サーバー、デスクトップのぶんで、RAM が大きくても増えないため、RAM が 100 GiB 以上の機械では 73% より多く pin する。RAM 123.5 GiB で上限 90.2 → 99.5 GB（RTX 5090 の DeepSeek V4.1 UD-IQ2_XXS は生成 30.2 → 34.5 tok/s）、251 GiB で 227 GB。64 / 96 GB の機械（62.5 / 94 GiB）は今までどおり 73%（45.6 / 68.6 GB）で、この変数を設定したときだけ KEEP を使う。エンジンの起動後にほかのアプリが 8 GB より多く増える使い方（重いデスクトップ、タブの多いブラウザなど）では `32` を設定する。空き RAM から `STRATA_GLM_RAM_HEADROOM_GB` を引いた量も超えない。どちらで決まったかはログの `RAM tier ... pinned` の行に出る |
| `STRATA_GLM_PIN_PIECE_MB` | なし | `<n>` MB 程度（スロット丸ごと）の部品に分け、部品ごとに別々の `cudaHostRegister` で RAM 層を登録する（サイズクラスごとに 1 範囲にしない）。NVIDIA ドライバーは 1 つの登録範囲が約 130 GB を超えると I/O VA をマップできず（カーネルログ `NVRM osIovaMap status 0x59`、"Failed to create a DMA mapping"）、層は 7/8 ずつ黙って縮み、エキスパートが SSD に残る。183 GB の RTX 5090 機で `STRATA_GLM_RAM_GB=164` は 114.25 GB しか pin できず約 1500 エキスパートが SSD に残り、1 トークンに 14〜32 回のディスク読み出しが出た。同じ mmap を分けて登録すればこの機で 155 GB を超えても登録できる（Maya の `MAYA_GLM_PIN_PIECE_MB`、同じドライバー）。部品はスロット丸ごと: スロットから始まるホストコピーが 2 つの登録をまたがないこと。GLM-5.3-Flash-CYBER IQ4_XS-MTP、1024 / `STRATA_GLM_RAM_GB=160`: RAM 層 149.23 GB、全 12,384 エキスパートが VRAM + pinned RAM、ディスク読み出し 0.00/トークン。0（既定）: 従来どおり 1 クラス 1 範囲 |
| `STRATA_GLM_KEEP_MAP` | off | `1`: 読み込みの後もモデルのファイルをマップしたままにする。既定では、重みを VRAM と RAM 層に移し終えたらマップを放します。Windows はすべてのモデル（バッファなしのハンドルがあるとき。マップがあると SSD の読みが 3 倍遅くなっていた）、Linux は v1.3.227 から DeepSeek V4 / V4.1 と Hy4 で、ファイルのページキャッシュも捨てます（POSIX_FADV_DONTNEED）。V4.1 でページキャッシュが約 12 GB 減り、その分をセットアップの大きくなった RAM 層（RAM − 34 GB）が使います。出力はどちらでも同じです（V4.1 UD-IQ2_XXS、`STRATA_DETERMINISTIC=1` で md5 一致）。Linux でも `STRATA_GLM_PREFILL_DENSE_TIER` を使うときはマップを残します（その行をマップから戻すため） |
| `STRATA_GLM_STREAM_FETCH` | オン | SSD から読んだエキスパートを、読めた塊から順に VRAM へコピーする。PCIe のコピーが SSD の読みのすぐ後ろを走る（v1.3.31。DeepSeek V4.1 で 1 トークン −9%）。`0` で読み終わってからまとめてコピー |
| `STRATA_GLM_RAM_THP` | オン（Linux） | RAM 層を透過的ヒュージページに置く（空きの 2 MB ブロックの範囲で。APU のレーンが再検証するページが 512 分の 1 になり、数秒の停止が消える）。`0` でドライバの pinned ページ |
| `STRATA_GLM_HIP_TIER_THP` | オン（HIP、単体の GPU。v1.3.255） | AMD: RAM 層を `hipHostMalloc` の 4 KB ページではなく、透過的ヒュージページの private な mmap にして GPU に登録する。ROCm は前者を KFD の userptr として登録するので、コンパクションがページを動かすたび（ページキャッシュの圧迫）に MMU の無効化が起き、プロセスの GPU キューが全部止まっていた。decode が 2〜11 秒止まるのがおよそ 10 回に 1 回、ページキャッシュを大きく読む負荷の下では 12 回中 11 回。コンパクションはヒュージページを飛ばす。登録したデバイスポインタがホストポインタと同じときだけ使う（読み込み時に確認。違えばこれまでどおり `hipHostMalloc`）。内蔵 GPU は `hipHostMalloc` のまま（未計測）。`0`: `hipHostMalloc`（v1.3.254） |
| `STRATA_GLM_HIP_TIER_COLLAPSE` | オン（`STRATA_GLM_HIP_TIER_THP` と一緒に。v1.3.255） | 空きの 2 MB ブロックで足りなかった分を一度触ってからヒュージページにまとめる（`MADV_COLLAPSE`。失敗した塊は 2 MB ずつやり直す）。層の全体がコンパクションに飛ばされるページになる。一部だけヒュージページだと、かえって止まりやすかった。読み込みは長くなる: 60 GB の層で 3〜65 秒、46 GB で 5〜11 秒。AI PRO R9700、greedy 512 トークン、0.5 秒を超える停止があった回（オフ → オン）、ページキャッシュの負荷あり（大きなファイルを並行して読む）: GLM-5.3-Flash S1 12 回中 11 → 1、中央値 25.2 → 40.1 tok/s。V4 Flash 0731 L97 12 回中 11 → 0、29.3 → 49.5。V4.1 Flash 1017 Compact JA256 3 回中 3 → 0、20.1 → 35.4。Qwen3.8-Flash-Next 16G64G 3 回中 2 → 0、45.4 → 53.4。iGPU レーン（8060S）ありで GLM 3 → 1、V4 2 → 0。負荷なし: V4 L97 52.0 → 51.7 tok/s（12 ラウンド）。`STRATA_DETERMINISTIC=1` の md5 は 4 モデルとも、レーンの有無どちらでも同じ。RAM 64 GB の PC の確認（60 GB の cgroup、RAM 層 46）: 読み込める、OOM で止まらない。`0`: 空きブロックの分だけ |
| `STRATA_GLM_RESERVE_MB` | 1536。12 GB 以下の CUDA カード、CUDA の Qwen3.8、Linux の CUDA の DeepSeek V4 0731 は 700 | エキスパート用プールの横に空けておく VRAM。CUDA の Qwen3.8 は v1.3.132 からどのカードでも 700 です（DSpark がなく、プロンプトはプールから借りるため）。RTX 5090 でエキスパートの枠が 432 増え、4K + 512 の生成はドラフタなし 113.9 -> 121.1 tok/s、MTP 167.7 -> 175.7。DeepSeek V4 0731 も v1.3.227 から Linux の CUDA では 700 です。RTX 5090、RAM 123 GB、iGPU なしで、エキスパートの枠が 1 層 68 -> 70、8K + 512 の生成 72.3 -> 73.8 tok/s、32K + 512 は 73.0 -> 74.7（3 回の中央値）、`STRATA_DETERMINISTIC=1` で出力は同じ。DSpark ドラフタあり（`STRATA_DS4_DSPARK`）でも、`--max-context 65536` と `131072` で 32K のプロンプトを VRAM 不足なしで通りました。`pool_pin.txt` に残したプールの大きさは、このとき一度だけ学び直します。GLM-5.3 と V4.1 は 1536 のままです（プロンプトでは、プールに行の少ないエキスパートだけ軽い kernel を使うので、プールの大きさで出力が変わるため）。CUDA も v1.3.82 から 12 GB を超えるカードでは 1536 です。RTX 5090 で DeepSeek V4.1 を `--max-context 65536` で動かすと、700 では attention と DSpark ドラフタのバッファで VRAM が足りなくなっていました。HIP は v1.3.68 から多めに空けます。最初のプロンプトのときに hipBLASLt の GEMM がカーネルを読み込み（約 0.7 GB）、0.7 GB の空きでは R9700 で `--max-context 131072` のときに読み込めず、プロンプトの GEMM がすべて失敗して 8K のプロンプトに 1,300 秒かかっていました。プールが小さくなる分、生成は約 3% 遅くなります。エンジンのフラグ `--vram-reserve-mib N`（設定の `args` に書く）は、どのモデルでも同じ空きを決めます。GLM-5.3 / Qwen3.8 / DeepSeek V4.1 のプールにも、古い qwen4exp の経路の `--expert-cache auto` にも効きます。v1.3.129 までは、このプールではフラグが無視されていました（#39）。両方を指定したときはフラグが優先です（この環境変数はセットアップがマシンごとの既定として書くもので、フラグは設定そのものの指定だから。ログに `NOTE: --vram-reserve-mib N overrides STRATA_GLM_RESERVE_MB=M` と出ます） HIP（単体カード）: 起動時のエキスパートのウォームアップで GPU エラーが起きると（#66: RX 9060 XT 16 GB、128K + MTP、3072 の空きでエラー 719）、サーバーが空きを 2048 増やしてエンジンを起動し直します（3072 -> 5120 -> 7168、最大 2 回）。ログには `glm fast: HIP0 the warm-up hit a GPU fault with N GB free - retrying with STRATA_GLM_RESERVE_MB=...` と出ます。`STRATA_GLM_POOL_GB` を指定しているときは起動し直しません |
| `STRATA_GLM_POOL_GB` | なし | エキスパート用プールの大きさの上限（GB）。A/B や、毎回同じスロット数にしたいとき（テストでは RTX 5090 で DeepSeek V4.1 JA256 を 21.6 = 層あたり 67 スロットに固定）。指定したときは `STRATA_GLM_POOL_PIN` は何も保存しません |
| `STRATA_GLM_POOL_PIN` | 1（オン） | エキスパート用プールの大きさを、カード + pack + 設定ごとに pack の横の `pool_pin.txt` に保存します（MiB 単位。キーは GPU の UUID、VRAM の大きさ、層、プールの前に持つバイト数（文脈の長さと KV の型）、ビルド、VRAM に関わる設定）。これで、その日にほかのプロセスが VRAM をどれだけ持っていても、毎回同じプールになります。以前は起動ごとの空き VRAM で層あたりのスロット数が決まり、RTX 5090 でほかが約 0.12 GB 多く持つだけで DeepSeek V4.1 Compact JA256 が 68 → 67 スロットになり、5 トークン目から答えが変わっていました。保存した値は、今の空きより 256 MiB 上までなら使います（はみ出しは空けておく分から）。それより足りないとき（ほかのプロセスが VRAM を持っているとき）は、その起動だけ空きから決めて 1 行知らせ、保存した値はそのまま次の起動に使います。保存した値より 1 GiB 以上空いていたら測り直します。`0`: オフ（毎回空き VRAM から）、`reset`: このキーの値を測り直す（`pool_pin.txt` を消すと全部測り直し）。`STRATA_GLM_POOL_GB` を指定したときと、unified memory では使いません |
| `STRATA_GLM_SHARE_LAYERS` | 1 | GGUF の中でエキスパートのバイト列がまったく同じ層は、VRAM と RAM に 1 つだけ置く（Qwen3.8 系、GPU 1 枚のとき）。Agnes-3.1-Pro は 4 層のまとまりを 3 回使い、GGUF にはそれが 3 回分入っている。自作の `Agnes-3.1-Pro-Q4_K_M` では、層 24〜31 が層 20〜23 と 1 バイトも違わない。起動のたびに層の一部だけを見比べ、一致したときだけ全体を 1 回比較して（22.6 GB、NVMe SSD で 4.4 秒）、結果をパックの横の `shared_layers.txt` に残す。RTX 5090、DFlash 2、512 トークンの回答 6 種を 2 回ずつで平均 123.4 → 136.8 tok/s。RAM の段を 62 GB に制限すると（1 回ずつ）106.2 → 118.3 tok/s、使う RAM は 57.9 → 47.3 GB。36K のプロンプトの読み込みは前と同じ速さ（9,618 と 9,698 tok/s）。`STRATA_DETERMINISTIC=1` では、層ごとに持つ場合と答えが同じ。普段の使い方では答えが変わることがある（CPU レーンを使う実行が毎回変わるのと同じ）。繰り返しの層が別々に量子化されたファイルは対象外。Radeon AI PRO R9700 では、回答 5 種、2 回起動ずつの平均で 60.1 → 64.4 tok/s、RAM のエキスパートは 56.7 → 46.0 GB。`0`: 層ごとに持つ |
| `--kv q4_0` / `k8v4` / `int8`（エンジンのフラグ。設定の `args` に書く） | `fp16` | Ornith-1.5 122B / 397B（`qwen35moe`、v1.3.134 から）: attention 層の K/V キャッシュを小さくし、空いた VRAM をエキスパートの置き場に回します。`q4_0` はアダマール回転のあと 4 ビット（fp16 の 28%）、`k8v4` は K を 8 ビット・V を 4 ビット（41%）、`int8` は 8 ビット（53%）。`--max-context 131072` のとき Ornith-1.5-397B のキャッシュは fp16 で 4.00 GB、q4_0 / k8v4 / int8 で 1.12 / 1.62 / 2.12 GB。16 GB のカードでは fp16 は `not enough VRAM for the expert pool` で止まり、3 つとも起動します（#44）。Ornith-1.5-122B（NextN ドラフターあり）は 3.25 → 0.91 GB（q4_0）。fp16 との KL（122B 24G64G、8K / 32K の文脈のあと 511 トークン）: q4_0 0.019 / 0.007（1 位のトークンが同じ割合 93.9% / 98.8%）、k8v4 0.013 / 0.005、int8 0.008 / 0.003。日本語の 8K の文脈のあとでは q4_0 0.031（1 位が同じ 91.6%）、k8v4 0.021、int8 0.014 で、nll は fp16 との差が 0.005 以内です。速さ（RTX 5090、122B 24G64G、NextN ドラフターあり）: 32 GB では生成は 4K〜64K で fp16 と同じ、プロンプトは 32K〜64K で 5〜9% 遅くなります。16 GB に制限して文脈 128K のときは、q4_0 でエキスパートに使える VRAM が 4.71 → 7.05 GB になり、32K のプロンプトが 746 → 1,654 tok/s、生成が 26.3 → 34.9 tok/s。 入るなら `int8`、VRAM が一番きついときは `q4_0`。Qwen3.8 の古い経路には PR #21 からあり、GLM-5.3 は `int8`（latent キャッシュ）だけ、Qwen3.8-Flash-Next（`qwen4exp`）も 3 つとも使えます（v1.3.230。QSA が選んだ行は読むときに戻します）。`--max-context 131072` でキャッシュは fp16 3.00 GB、`int8` 1.59 GB、`q4_0` 0.84 GB。16G64G 版、RTX 5090 を 16 GB に絞り、13 万トークンのプロンプト、ドラフターなし、3 回の中央値で、`int8` は生成 83.1 -> 86.4 tok/s（KV が伸びた後のエキスパートの枠 3,539 -> 4,232）、プロンプトは 3% 以内。24 GB と短いプロンプトでは `int8` が 2〜5% 遅くなります（24 GB・128K で 100.6 -> 98.1、16 GB・4K で 93.8 -> 89.5）。英語・日本語の文書で 65K / 130K の文脈の後の 511 トークンの fp16 との KL: `int8` 0.018 / 0.007（同じ top 92.8 / 98.0%）、`k8v4` 0.035 / 0.012、`q4_0` 0.041 / 0.016、nll の差は 0.015 以内。12〜16 GB のカードで 128K 以上の会話を持つときだけ得になります。既定は fp16 のままです。dense の Qwen3.8-27B は 3 つとも使えます。256K（RTX 5090、UD-Q4_K_XL、25 万トークンのコードのプロンプト）では fp16 の KV が 17.00 GB で FFN のうち 5.20 GB が RAM に出て生成 25.2 tok/s、`int8` は 9.03 GB で FFN が全部 VRAM に入り生成 38.4 tok/s、プロンプトは 1,410 tok/s（fp16 は 1,530。v1.3.175 から int8 のプロンプトの attention も fp16 と同じ 1 パスのテンソルコアのカーネルで動きます。以前は 599 tok/s）。Laguna は v1.3.175 から `int8` だけ使えます（256K で KV 12.35 → 6.56 GB。`q4_0` / `k8v4` は 1 行出して fp16 で動きます）。Inkling 2 Mini / Small も CUDA で `int8` だけ使えます（v1.3.230）。full 層のキャッシュを 8 ビットの行にし、window 層の ring は fp16 のままです。`q4_0` / `k8v4` と HIP での `int8` は 1 行出して fp16 で動きます。Mini の KV は `--max-context 131072` で fp16 4.47 GB、`int8` 2.59 GB（262144 では 8.47 → 4.72 GB）。RTX 5090、Mini UD-Q4_K_XL、ドラフターなし、散文のプロンプト、512 トークン、3 回の中央値で、生成 fp16 → `int8`: 32 GB では 193.3 → 195.8（4K）、150.3 → 159.2（64K）、127.5 → 137.8（128K）、89.4 → 97.5 tok/s（256K）、プロンプトは 1〜22% 遅くなります（4K で 5,944 → 5,902、128K で 6,886 → 5,775、256K で 5,084 → 3,953）。16 GB に絞ると 153.3 → 162.7（4K）、113.0 → 119.1（64K）、90.0 → 103.3（128K）、62.5 → 80.6（256K、1 回）で、プロンプトも 7〜57% 速くなります（KV が伸びた後のエキスパートの枠 128K で 1,771 → 2,163、256K で 859 → 1,715）。32 GB・128K でドラフターあり（既定）のとき、fp16 はドラフターの場所がなく切れて 127.6 tok/s、`int8` はドラフターが載って 156.8 tok/s。Abyss の英語・日本語の文書で 65K / 130K の文脈の後の 511 トークンの fp16 との KL: `int8` 0.121 / 0.004（同じ top 94.1 / 98.8%）、`STRATA_DETERMINISTIC` なしで fp16 をもう一度動かしたときが 0.090 / 0.005（95.7 / 99.0%）で、int8 の誤差は fp16 の実行ごとの揺れと同じくらいです。KL の中央値はどちらも 0.0015 / 0.00004。Small IQ2_XXS-mix（32 GB + RAM、RAM 層 89 GB）も KV の大きさは同じです。生成は CPU レーンと SSD で決まるので、`int8` で 29.1 → 28.8（4K）、25.9 → 26.1（64K）、22.8 → 24.8（128K）、20.1 → 22.6 tok/s（256K、1 回）、プロンプトは 128K までは 4〜7% 遅く、256K では 14% 速くなります（KV が伸びた後のエキスパートの枠 128K で 2,592 → 2,832、256K で 2,064 → 2,544）。KL は 0.0026 / 0.0027 で、fp16 をもう一度動かしたときの 0.0031 / 0.0032 より小さい値です。得が大きいのは Mini を 12〜16 GB で使うとき、256K のとき、32 GB・128K でドラフターを使うときです。既定は fp16 のままです。fp16 の KV のせいで dense の FFN が RAM に出るとき、またはエキスパートの置き場が 1 GB 以上かつ 10% 以上減るときは、起動時に `hint:` の行を 1 行出し、KV の大きさと `--kv int8` で空く量を示します。既定は fp16 のままです |
| `--kv-elastic 0` / `1`（エンジンのフラグ。設定の `args` に書く。`STRATA_GLM_KV_ELASTIC`） | `1` | Elastic KV（v1.3.176 から。Inkling 2 Mini は v1.3.208 から）: qwen35 系（Laguna、Qwen3.8-Flash-Next、Ornith、密な Qwen3.8-27B）と Inkling 2 Mini（full 層のキャッシュ、`STRATA_INK_KV_LEND`）を CUDA の GPU 1 枚で、`--max-context` が `--kv-min` より大きいときに使います。KV キャッシュのアドレス空間はコンテキスト全体ぶん予約しますが、VRAM は会話がそこまで来たぶんだけ（8192 位置ずつ）割り当てます。まだ使っていないぶんは重みに貸します。MoE では層あたりのエキスパート枠が増え、27B では CPU で動くはずだった FFN 層を層ごと VRAM にコピーして動かします。KV がその場所を必要とすると、貸したぶんから先に返します（エキスパートは冷たいものの上か RAM 階層へ移り、FFN 層は CPU に戻ります）。新しい会話になるとまた貸します。変わるのは重みをどこから読むかだけです。Laguna は v1.3.175 と同じトークンを出します（`STRATA_DETERMINISTIC=1 STRATA_GLM_CPU_EXACT=1` のとき）。27B は CPU で計算していた FFN の行を GPU で計算するため、VRAM の多いカードで動かしたときと同じ出力になります。RTX 5090、`--max-context 262144`、1K / 64K / 128K / 250K トークンのコードのプロンプトで、デコード tok/s（固定 -> elastic）: Laguna-S-2.1 UD-IQ4_XS 51.8 -> 75.3、39.5 -> 50.0、34.8 -> 35.5、20.4 -> 20.7（起動時のエキスパート枠 66 -> 120/層）。Qwen3.8-27B UD-Q4_K_XL 38.3 -> 130.3、37.0 -> 78.2、31.5 -> 55.8、26.3 -> 26.2（KV が約 128K を超えるまで FFN 8.25 GB が VRAM に戻る。1K のプロンプトは 860 -> 1,567 tok/s）。Laguna の 128K-250K のプロンプトは 7-8% 遅くなります（プロンプトの始めに、KV が取り戻すぶんのエキスパートを移すため）。ログ: 起動時に `glm elastic: ... KV on demand`、KV が増減するたびに 1 行。`/v1/status` の `kv` にも出ます。`0`: 従来どおり起動時にキャッシュを全部確保します（v1.3.175 と同じ出力・同じ速度）。HIP、複数 GPU への分割、ユニファイドメモリでは固定のままです（その旨を 1 行出します） |
| `--kv-min N`（エンジンのフラグ。`STRATA_GLM_KV_MIN`） | 32768 | `--kv-elastic 1` のとき、常に割り当てておく位置数（4096 以上）。32K ぶんの KV は 1.5 GB（Laguna）/ 2.1 GB（27B）と小さく、ふつうのチャットやエージェントの最初の数ターンはこの中に収まるので、会話の途中で重みが動くことはまずありません。`--max-context` が N 以下なら固定で動きます。GLM-5.4 のセットアップは 4096 にします（コンテキストが 32K のため。v1.3.303） |
| `STRATA_GLM_CPU_LANE` | 物理コアごとに 1 スレッド（NVIDIA の内蔵 GPU、DGX Spark では無効） | RAM 層のエキスパートを計算する CPU スレッド数。`0` で無効 |
| `STRATA_GLM_CPU_LANE_SPARE` | 物理 16 コア以上で 2、それ未満は 0 | 生成中に CPU レーンが空けておくコア数（プロンプトには効きません）。8 コア以上で有効。12 コアでは 2 つ空けると 2.5-3.5% 遅くなり、16 コアでは GLM-5.3-Flash / V4 / V4.1 が 2-3% 速くなります（v1.3.142） |
| `STRATA_GLM_CPU_ONE_BATCH` | オン | CPU レーンがエキスパートの gate/up と down の行を 1 つのバッチで出し、down の行は自分のエキスパートの h だけを待ちます（GLM +2.9%、V4.1 +4.4%、8 コアの GLM +5.5%、Laguna 16 GB +10.6%。v1.3.142）。`0`: 従来の 2 バッチ |
| `STRATA_GLM_BG_LINK_GBS` | 7.2 | バックグラウンドのコピーの大きさを調整した回線（Gen4 x4）の GB/s。起動時の測定で回線がこの 85% を下回るとき、コピーを比例して小さくします（半分の速度にした回線で GLM-5.3-Flash +9.8%、V4.1 +12%。v1.3.142）。`0`: 無効 |
| `STRATA_GLM_DRAIN_WAIT` | 0（`STRATA_DETERMINISTIC=1` のときは 1） | `1`: トークンの区切りごとに、まだ転送中の VRAM → RAM の降格コピーをすべて待ちます。置き場所がトークンだけで決まるようになります（遅い回線では、待たないと VRAM のヒット率が回ごとに変わります）。v1.3.143 |
| `STRATA_GLM_DRAIN_SERVE` | 1 | 直前の区切りで降格したばかり（VRAM → RAM のコピーがまだ転送中）のエキスパートをルートが外したとき、サービスのスレッドがそのコピーを待たずに、出ていく途中の VRAM の枠から読みます。同じバイトなので答えは同じです。待ちの後ろには、その token のルートが全部並んでいました。ドライバーがまだ始めていないコピー（Windows の WDDM がコピーをまとめるとき、下書き中）だと全部が止まりました。`0`: 以前どおりコピーを待ちます。ディスクの道（CPU でエキスパートを読む）はいつも待ちます |
| `STRATA_GLM_CPU_XQ_PAR` | オン | CPU レーンが、呼び出しの活性値の量子化を 1 本のスレッドでなく、プールで最大 8 つに分けて行います（同じバイト。v1.3.144）。`0`: 1 本のスレッド |
| `STRATA_GLM_CPU_HQ_PIECES` | オン | CPU レーンが、各エキスパートの h の量子化を最大 8 つに分け、その行の gate/up を終えたジョブが受け持ちます。down の行の待ちが減ります（同じバイト。v1.3.144）。`0`: エキスパートごとに 1 ジョブ |
| `STRATA_GLM_CPU_BAND_SUM` | オン | CPU レーンの重み付き和を 256 行ずつの帯に分け、その帯の down を終えたジョブが受け持ちます（同じバイト。v1.3.144）。`0`: バッチの後に 1 本のスレッド |
| `STRATA_GLM_PREFILL_DISK_DEFER` | オン | プロンプト、CPU レーンのエキスパートがある層: SSD から読むエキスパートのグループを、読み終わったものから GPU に出します。CPU はすぐ計算を始められます（16 GB 4K で CPU の開始待ち 371 → 115 ms。出力は同じ。v1.3.144）。`0`: 元の順 |
| `STRATA_GLM_PREFILL_FLAT_DECAY` | オン | プロンプトの後、RAM 層と VRAM の追い出し・読み込みに使うルートの回数を、どの層も同じだけ古くします（それまでの回数はチャンク分の半減、チャンクの回数は 1 トークンずつ decode したのと同じ重み）。`0` で前のやり方: 層ごとに回数を足すたびに全層を半分にするので、8K のプロンプトの後は GLM-5.3 の MoE 42 層のうち 36 層の回数が 0 になり、その後の約 200 トークンは RAM 層がその層のエキスパートを先に捨てていました。RTX 5090（Gen4 x4）+ RAM 層 45 GB（64 GB の機械）、iGPU オフ、8K プロンプトの後 512 トークン、各 3 回の中央値: GLM-5.3 Maya-S-v2 の decode 25.6 → 27.7 tok/s（SSD の読み 6.32 → 5.67 回 / トークン）、V4.1 JA256 39.1 → 40.4 tok/s（3.55 → 3.37）、V4 0731 UD-Q2_K_XL 43.0 → 42.2 tok/s（6 回の中央値、SSD の読みは同じで、ぶれの範囲）。モデルが VRAM + RAM に収まる（SSD を読まない）ときは速さは変わりません。変わるのはエキスパートの置き場所だけで、1 トークンずつの経路の logits は同じビットです（Ornith-35B 16 GB、3,071 トークンの採点）。MTP の下書きありの greedy では、検証ウィンドウの計算が僅差のところで別のトークンを選ぶことがあります |
| `STRATA_GLM_PREFILL_PLAN_COPY` | オフ | プロンプト: `1` で、MoE 層ごとの計画の表をコピーで GPU に送る前のやり方に戻します。既定では kernel が host-mapped のまま読むので、ホストから GPU へのコピー engine（1 つ）で prestage のコピーの後ろに並びません（RTX 5090、Gen4 x4 で GLM-5.3 の 16K: 1591 → 1779 tok/s。出力は同じ） |
| `STRATA_GLM_PRESTAGE_EARLY` | オン | プロンプト: 層のコピーが終わったら、CPU レーンの計算中に次の MoE 層の prestage を 2 個ずつ送ります（出力は同じ。v1.3.144）。`0`: CPU の出力を送った後 |
| `STRATA_GLM_PREFILL_XQ8K` | オン | プロンプト、CPU レーンのエキスパートがある層: CPU に渡す x を、GPU で CPU と同じ計算の Q8_K にしてから送ります（同じバイト。量は float の約 28%）。`0`: float で送り、CPU で量子化 |
| `STRATA_GLM_CPU_EXACT` | `1`（x86 の CPU で Qwen3.8）、`0`（ほかのモデル。RTX 5090 で GLM-5.3 の生成が 14%、V4.1 が 5% 遅くなったため） | CPU レーンのエキスパートを、GPU のカーネルと同じ計算（GPU と同じ 8 ビットの活性、同じ整数の和）で求めます。どちらで計算しても同じ値になります。`0` で従来の ggml-cpu の計算。ARM の CPU は従来の計算のまま |
| `STRATA_GLM_LANE_XC` | `1`（x86 の CUDA で Qwen3.8）、`0`（ほかのモデル、HIP、ARM） | `STRATA_GLM_CPU_EXACT` と合わせて、CPU レーンのエキスパートが GPU とビット単位で同じ値になり（GPU と同じ足し算の順と、SiLU の exp）、層のエキスパートの和を固定小数点で取ります（重みを掛けた各エキスパートの行を 2^-34 単位の 64 ビット整数にして足し、最後に 1 回だけ float に丸める。どの順に足しても同じビットで、float の足し算と同じかそれ以上に正確）。どのエキスパートを CPU が計算したかで和が変わりません。prompt の CPU の分担もこれに合わせます（`STRATA_GLM_PREFILL_XROWS`）。これで `STRATA_DETERMINISTIC` なしでも、温度 0 の答えが毎回同じになります（Qwen3.8 で 1 チャンク約 2,000 トークンまでの prompt。それより長いチャンクは、出力の窓が埋まるたびに、エキスパートを走らせた順に足します）。`0` で従来の動き（CPU の分を別に足して最後に加え、prompt の分担は時間で決める）。エキスパートの先送り（`STRATA_GLM_DEFER`）と EXL3 のエキスパートでは使いません。ほかのモデル（GLM、Ornith、DeepSeek V4）は `1` で使えます（まだ測っていません） |
| `STRATA_Q4X_VERIFY_EXACT` | `1`（CUDA。HIP では Qwen4）、`0`（HIP の Qwen3.8-Flash-Next） | `qwen4exp` の下書き（n-gram、MTP、DFlash 2）あり: 検証窓の dense の GEMV を列ごとにトークン経路と同じ和にして、温度 0 の答えが下書きなしと同じになります（v1.3.125）。HIP では 1 列ずつの GEMV になり、dense の重みと出力ヘッドを列の数だけ読むため、AI PRO R9700 + MTP で 87 -> 67 tok/s に落ちました（#42）。そのため HIP の Qwen3.8-Flash-Next は重みを 1 回だけ読む GEMV のままです（v1.3.125 より前と同じ。下書きありの答えが、長い答えの後半で下書きなしと分かれることがあります）。Qwen4（Qwen3.8-Flash-Next 以外の `qwen4exp`）は v1.3.254 から HIP でも `1` です。AI PRO R9700 の Qwen4-35B-A3B UD-Q4_K_XL で、どの drafter でも答えが下書きなしと同じになり、MTP / DFlash 2 は約 1 割遅くなります（コード: MTP 115 → 101、DFlash 2 128 → 110 tok/s）。`1` / `0` でどちらかに固定。`STRATA_DETERMINISTIC` は `1` にします |
| `STRATA_DS4_VERIFY_EXACT` | `1`（CUDA）、`0`（HIP） | DeepSeek V4 / V4.1 の検証窓: dense の GEMV を列ごとにトークン経路と同じ和にする。`STRATA_Q4X_VERIFY_EXACT` と同じ（v1.3.145。1 行 1 warp のままだと、V4 0731 の 3 列の窓が `STRATA_DETERMINISTIC` でも 16 トークン目でトークン経路から離れた。`STRATA_DETERMINISTIC` は 1 にする） |
| `STRATA_Q35_VERIFY_EXACT` | `1` | Qwen3.8-27B（dense）の検証窓: GEMV を列ごとにトークン経路と同じ和にする。`STRATA_Q4X_VERIFY_EXACT` と同じ（型ごとに 1 回の起動のままだと、UD-IQ2_XXS の n-gram の窓が 4K のプロンプトの 135 トークン目で下書きなしの答えと分かれた）。`0`: その起動。v1.3.329 からは Qwen3.5-MoE のモデル（Ornith-1.5、Qwen3.5 / 3.6、MiniCPM-o 5.5）にも効く（Ornith-1.5-35B-A3B Q4_K_M は 8 問中 5 問が 21〜41 トークン目で下書きなしの答えと分かれていた） |
| `STRATA_GLM_CPU_CAL_RETRY` | 3 | 起動時の CPU レーンの計測が乱れていそうなとき（CPU の 4 分の 1 以上でほかの仕事が動いている、または一番遅い回が中央値の 3 倍を超える）、1 秒おきに最大この回数まで測り直し、一番小さい値を使います。それでも CPU が混んでいればログに出します。`0`: 1 回だけ |
| `STRATA_GLM_TAIL_ON_TOP` | 1 | VRAM に全エキスパート・予備・プロンプト処理が借りる分がすべて入るとき、借りる分をエキスパートの置き場とは別に確保し、プロンプトでエキスパートを追い出さないようにします。v1.3.119 から共有メモリ（DGX Spark）でも、メモリに余裕があればそうします（Qwen3.8 ISTA IQ3_XXS：32K のプロンプトのあとのデコードで SSD からエキスパートを読み直さなくなった）。`0`：借りる分をエキスパートの置き場から削ります（v1.3.104 より前の動き。共有メモリでは v1.3.119 より前の動き） |
| `STRATA_GLM_X3_SPLIT` | オフ | EXL3 の pack で、各ルートの RAM 層エキスパートのうちこの割合を CPU スレッドが、残りを iGPU が同時に計算する（`auto`: 起動時の計測から）。Ryzen AI Max+ 395 では電力と熱を共有するため遅くなる（[EXL3](exl3/README.md#settings)） |
| `STRATA_GLM_EXL3_DECODE` | GPU による | EXL3 の pack で、`new`（tensor core のタイル、RTX 30 以降）か `legacy`（CUDA コア）をどの GPU でも選ぶ |
| `STRATA_GLM_CPU_PIN` | オフ | `<CPU の並び>`（例 `0-15`、`0,2,4-7`）: CPU レーンのワーカーをその CPU に固定し、スレッド数を並びの数までにする。GPU 1 枚でも分割でも、Linux でも Windows でも効く（v1.3.29）。`1` / `0` は従来どおり、分割の各部のプールを固定するかどうか |
| `STRATA_GLM_PCIE_SHARE` | 起動時に測定 | RAM 層のエキスパートのうち、CPU で計算せずに PCIe で GPU に送る割合（`0` = すべて CPU、`1` = すべて GPU） |
| `STRATA_GLM_PCIE_SHARE_LATE` | なし | `<分担率>[:<ステップ数>]`：各リクエストは上の分担率で始まり、`<ステップ数>` トークン分（既定 256）進んだらこの分担率に切り替えます。分担率が低いと PCIe で送るエキスパートが減り、GPU のエキスパートの置き場が埋まりにくくなります。そこで回答の最初だけ PCIe で埋めてから切り替えます（issue #14）。`<分担率>:settle[:<窓>[:<伸び>[:<低下>]]]` と書くと、切り替えはリクエストごとではなくセッション全体で 1 回になります。`<窓>` トークン分（既定 128）ごとに VRAM のヒット率を測り、前の窓からの伸びが `<伸び>` ポイント（既定 1）未満になったらこの分担率に移ります。その水準から `<低下>` ポイント（既定 5）下がったら（話題が変わったとき）、もとの分担率に戻ります。置き場が温まるのは何回かの回答にまたがるので、リクエストごとの切り替えではそこまで届きませんでした。普通の `--bench` が速くなったときだけ残してください |
| `STRATA_GLM_LANE_LEAN` | 4 | CPU レーンがエキスパート 1 個を PCIe のこの倍数速くこなすなら、置き場が落ち着いた時点（上の `:settle` の切り替えを自動で）で RAM 層のエキスパートを全部 CPU に回し、それまでと VRAM のヒット率が落ちたときは測った分担に戻します。`0`: 測った分担だけ。手で書いた分担や plan が優先（[VRAM の小さいカード](SMALL-VRAM.ja.md)） |
| `STRATA_GLM_PLAN_ADAPT` | 1 | 測った分担を生成中に直します。`STRATA_GLM_PLAN_ADAPT_WIN`（128）トークンごとに、CPU レーンが実際にかかった時間と、測り直した PCIe の速さから分担を出し直し、2 回続けて同じ分担が出たら切り替えます（切り替えはログに出ます）。切り替えたあとは、新しい分担と元の分担を `STRATA_GLM_PLAN_ADAPT_TRIAL`（8）区間のあいだ交互に流し（新、元、元、新…）、1 トークンの時間を比べます。新しい分担が 1% 以上速くなければ元に戻し、その分担は 64 区間のあいだ試しません（ログに `the new split gave ... ms a token, the old one ...` と出ます）。`STRATA_GLM_PLAN_ADAPT_TRIAL=0`: 比べずに切り替える（v1.3.232〜234 の動き）。`STRATA_GLM_PLAN_ADAPT_TEST`（試験用）: 毎回、CPU の分担を 1 つ減らした分担を候補に出し、比べて元に戻るかを確かめられます。`0`: 起動時に測った分担のまま。`2`: 毎回の結果もログに出す。分担や plan を手で書いたときは働きません |
| `STRATA_GLM_LANE_GPU_MS` | NVIDIA の GLM-5.x、DeepSeek V4 / V4.1、Hy4、NemoChonk（v1.3.311）と Xing4.1（v1.3.317）は 0.06、ほかは 0 | RAM 層のエキスパートを CPU と PCIe に分けるときに数える、GPU 自身の分の計算時間（ms）。PCIe のコピーの間は GPU の計算が待たされ、CPU の計算は並行して進むので、RAM 層のエキスパートが 1 つだけなら CPU に回します。分担を手で決めたとき（`STRATA_GLM_PCIE_SHARE`、`STRATA_GLM_CPU_PLAN`）は使いません。`0`: v1.3.310 までの分け方 |
| `STRATA_GLM_POOL_FLOOR` | 4 | エキスパート置き場の最小（層あたりの枠数。予備 + 常駐 1）。これ未満ではエンジンは起動を拒否し、VRAM が何 MB 足りないかを言います。v1.3.82 より前は route 1 本分（8）が床でした。その間の置き場では、route の残りを scratch 枠と CPU レーンでこなします（[VRAM の小さいカード](SMALL-VRAM.ja.md)） |
| `STRATA_GLM_PREFILL_KEEP` | 4 | 本来の残し（route + 予備 + 2）では prompt の chunk を貸せない置き場で、prompt の間に各層が残す枠数。残りは prompt 経路に貸し、終わった後に埋め直します（[VRAM の小さいカード](SMALL-VRAM.ja.md)） |
| `STRATA_GLM_PREFILL_SMALL_BELOW` | 32768 | 本来の残しで貸せる prompt の chunk がこのトークン数より短く、小さい残し（`STRATA_GLM_PREFILL_KEEP`）でその 2 倍以上を貸せるときも、小さい残しにします（16 GB の Ornith-1.5-397B 16G64G: chunk 1,024 -> 12,288、4K の prompt が約 3 倍速）。v1.3.146 から 32768（以前は 4096）：16 GB のカードで 16K の prompt を 3 つではなく 1 つの chunk で読みます（GLM-5.3-Flash 587 -> 1244 tok/s、DeepSeek V4 0731 1008 -> 1607。4K の prompt、24 / 32 GB のカード、V4.1 JA256 は変わりません）。ただし、エキスパートのバイトの 90% 以上が VRAM と RAM 層にあるときだけです。それ未満（ディスクから読むエキスパートがある）では 4096 のままにします。prompt の間に追い出した常駐が別のエキスパートをディスクに押し出すためです（16 GB・RAM 層 60 GB の GLM-5.3-Flash、リンク半分の速さ：prompt の後の 512 トークンが 17.8 -> 15.3 tok/s）。そこでも 1 つの chunk にするなら `32768` を書きます。chunk で変わるのは prompt の足し算の順番だけで、後に続くトークンの KL は 3 つの chunk のときと同じですが、greedy の答えは v1.3.145 と変わることがあります。`4096` で以前の chunk に戻ります。`0` で、本来の残しで chunk を貸せないときだけ（v1.3.136 の動き） |
| `STRATA_GLM_PREFILL_DENSE_TIER` | オフ | DeepSeek V4 / V4.1、GLM-5.3、qwen35moe 系（Ornith）、GPU 1 枚（issue #53。速さは V4.1 で測定）: `1` = prompt の chunk より長い prompt では、VRAM にある各層の dense の重みも作業領域として借ります。そこに prompt 経路のバッファを置き、各層の重みはその層を使う直前に（モデルファイルの mapping から、小さな pinned バッファ経由で）運び直します。次の層の分は今の層の計算中に運びます。prompt が終わったら借りた分をすべて書き戻すので、decode は前と同じ重みを読みます。chunk が長くなると、エキスパートを流す回数が減ります（SSD と PCIe の量が減る）（RTX 5090 を 16 GB に絞り、RAM の置き場 44 GB、iGPU なしの DeepSeek V4.1 UD-IQ2_XXS: chunk 12,544 -> 32,768、32K の prompt 約 440 -> 約 670 tok/s。context 262,144 では chunk 6,400 -> 32,768、128K の prompt 413 -> 1,374、250K 445 -> 1,662 tok/s。decode は同じ）。prompt ごとに運ぶ手間（0.9〜3.7 秒）と書き戻し（約 1 秒、6.4 GB）がかかります。読み込み後にモデルファイルの mapping を手放す環境（Windows）では、行を RAM の写しから運びます（このモデルで 6.6 GB）。`tools/dense_overlay.py` で作った pack（層の行が 2 か所に分かれる）でも使えます。今の chunk に収まる prompt では何もしません。chunk がもともと 32,768 の 32 GB のカードでは変わりません。長い chunk で変わるのは、ほかの chunk の大きさと同じく prompt の足し算の順番だけです。`2`（試験用）: バッチの prompt はすべて、今の chunk のまま dense tier を通ります。`0` とトークンが同じになることを確かめるためのものです（`STRATA_DETERMINISTIC=1`）。起動時の `dense tier ...` の行と、prompt ごとの 1 行（chunk、層の読み込み、重みを戻す時間）で何をしたかが分かります。v1.3.228 から、setup は 20 GB 未満の CUDA のカードで、DeepSeek V4.1 と、RAM が 80 GB 以上の PC の DeepSeek V4 0731 に `1` を書きます（RTX 5090 を 16 GB に絞り、setup の RAM 層、32K の prompt、3 回の中央値：V4.1 は RAM 層 62 で 1,046 → 1,375 tokens/s、30 で 817 → 1,013、decode は同じ。V4 0731 は 1,879 → 2,432、decode 44.0 → 47.7。64 GB の PC では V4 0731 の decode が 28.6 → 25.9 に下がるので、そこでは書きません）。GLM-5.3 には書きません：決まった文章の点数が、なし同士の差より大きく動きました（nll 3.73 → 3.82）。GLM-5.4 と Xing4.1 は v1.3.300 から（issue #89）。GLM-5.4 IQ1_M、RTX 5090、RAM の置き場 60 GB、エキスパートの残り半分は SSD、VRAM を 27 GB に制限（dense の重みを作り直した 24 GB カードのプールに近い大きさ）: 8K の prompt が 15〜16 -> 190〜211 tok/s（chunk 768〜1,024 -> 8,064）、20K は 419。32 GB のままでも 20K で 300 -> 432。chunk が同じなら、使わないときとトークンも同じ。プールが 256 トークンの chunk を貸せることが条件で、標準のままの GLM-5.4 は 24 GB・32K では使えません。 エキスパートがすべて RAM に載る場合（利用者の報告、[issue #89](https://github.com/zephel01/Abyss/issues/89)。GLM-5.4 GSQ-RCO IQ2_XXS、RTX 3090 24 GB、RAM 256 GB、コンテキスト 32K、dense の重みをすべて Q5_K に作り直し、v1.3.302）: 8K 126 -> 282 tok/s、14K 127 -> 290、20K 128 -> 292（chunk 768 -> prompt 全体）、decode は遅くならない。dense の重みの一部だけの作り直しでは足りませんでした。 |
| `STRATA_GLM_SEED_TAIL` / `STRATA_GLM_SEED_ROWS` / `STRATA_GLM_SEED_MARGIN` | DeepSeek V4 0731 / V4.1 1017 は 16、ほかのモデルは 0（オフ）（v1.3.147）/ 128 / 2 | prompt の最後の chunk で、その後に続くトークンのために VRAM のエキスパート置き場を入れ替えます（GPU 1 枚）。MoE の層ごとに、chunk が RAM 層から運んだエキスパートのうち、最後の `_ROWS` 行がよく使ったものを最大 `STRATA_GLM_SEED_TAIL` 個、その行があまり使わなかった常駐（`_MARGIN` 回以上少ないもの）の場所に置きます。エキスパートは prompt が置いている運び先の枠から GPU の中でコピーし、追い出す常駐はそのエキスパートがいた RAM 層の枠へ戻します（tier は重ならないまま）。重みを動かすだけなので答えは同じです（決定論モードの md5 は変わりません）。RTX 5090、Gen4 x4、iGPU なし、`=16`：DeepSeek V4 0731 UD-Q2_K_XL 32 GB 4K で prompt の後の最初の 64 トークンが 54.6 -> 62.0 tok/s、V4.1 Compact JA256 42.4 -> 50.6、GLM-5.3 Maya-S-v2 IQ2_XXS 41.8 -> 44.0。戻すコピーが prompt 自身の運び込みとリンクを分け合うので、prompt が約 1〜1.6% 遅くなります（V4 4K 845 -> 832 tok/s、最初のトークンまで +0.08 秒）。それでも最初の 64 トークンは約 0.07 秒早く終わり、512 トークンは +4〜10% 速くなります。16 GB では prompt +0.3〜0.9%、最初の 64 トークン +4〜9% です。`=0` でオフになります。GLM-5.3 は既定オフです。16K の prompt では 512 トークンで遅くなります（`=32` で 47.9 -> 43.6 tok/s。長い prompt の後の文章は末尾のエキスパートから離れるため）。HIP では測っていません |
| `STRATA_GLM_PREFILL` / `--prefill` | `auto` | prompt のまとめ処理の大きさ: `auto`、トークン数（上限は 40960、v1.3.315 までは 32768。それより大きい値は 40960 にして `NOTE:` の行を出す）、`0`（1 トークンずつ） |
| `STRATA_GLM_APPEND_WINDOW` | 31 | DeepSeek V4 0731 と GLM-5.3-Flash を GPU 1 枚で：2 からこの数までのトークンの prompt（サーバーが会話を再利用したときの次のターン、ツールの結果など）を、1 トークンずつではなくデコードの検算の窓で 8 トークンずつ読む（v1.3.227）。窓の各列は 1 トークンずつの道と同じ bit なので、答えは変わらない（`STRATA_DETERMINISTIC=1` で md5 一致）。RTX 5090 + RAM 層、8K の会話の後に 8 / 16 トークンを足したときの最初のトークンまでの時間: V4 0731 149 / 290 → 93 / 170 ms、GLM-5.3-Flash 205 / 366 → 144 / 234 ms。サーバー経由の短いターン（24 トークンの答えの後の「Continue.」、読むのは約 33 トークンを 2 回に分けて）は 466 → 277 ms（V4）、603 → 366 ms（GLM）。32 トークンからはこれまでどおりまとめ処理の道（同じか速い。V4 の 32 / 64 トークンで 309 / 462 ms、窓では 311 / 551 ms）。`0`: オフ。V4.1 とほかのモデルは 1 トークンずつのまま（V4.1 の窓は僅差の 1 位が入れ替わることがある）。`STRATA_GLM_APPEND_TRACE=1`: 追加のたびに stderr に 1 行（トークン数、窓の数、ms） |
| `STRATA_WATCHDOG_S` | 180 | serve の見張り役：この秒数のあいだ進みのないリクエストはエンジンを終了させ、サーバーが起動し直す（`0` でオフ）。長いプロンプトの最中に大きなファイルをコピーすると（メモリの逼迫。ここではネットワーク共有へ 200 GB）、エンジンが 1 か所で数分待たされ、見張り役が止まったと判断することがある。値を上げる（`600`）か、コピーを別の時間にする |
| `STRATA_GLM_PREFILL_SUB` | auto（NVIDIA）、1024（HIP） | prompt の mixer と dense FFN のサブバッチ（16〜8192）。HIP の既定は v1.3.40 から 1024（以前は 256。AI PRO R9700 で DeepSeek V4 の 8K / 16K の prompt が +8% / +10%、GLM-5.3-Flash が +13% / +15%） |
| `STRATA_GLM_PROMPT_SKIP` | on | DeepSeek V4.1、1 台の GPU：長い prompt の最後の 2,668 行より前の行は、20 層目の attention で止める（20〜39 層はそれらの行を 20 層目の圧縮 KV からしか読まない。エキスパートの足し算の順を除いて同じ結果。v1.3.58、AI PRO R9700 で 32K の prompt が 64 → 101 tok/s）。`0`：オフ |
| `STRATA_GLM_V41_BATCH` | on | DeepSeek V4.1 の prompt の attention：射影（q_a、kv、圧縮器、q_b、出力の LoRA）をサブバッチまとめて行列計算し、リング・圧縮行・indexer・attention は 1 トークンずつのまま（v1.3.59。skip と合わせて AI PRO R9700 の 8K / 16K / 32K / 60K の prompt が 86 / 101 / 101 / 101 → 185 / 242 / 273 / 262 tok/s、KL は同じ設定を 2 回回したときの揺れと同じ）。`0`：1 トークンずつの attention |
| `STRATA_GLM_V41_ATTN_TOK` | off | `1`：V4.1 の prompt の attention のリング・圧縮行・indexer・attention を 1 トークンずつに戻す（v1.3.59 の処理。比較用）。off：サブバッチまとめて計算（v1.3.60。下の Engram の行列計算と合わせて、AI PRO R9700 + iGPU で UD-IQ2_XXS の 8K / 16K / 32K / 60K の prompt が 237 / 292 / 314 / 277 → 363 / 596 / 781 / 896 tok/s、Maya-XS は 192 / 334 / 327 / 288 → 964 / 1055 / 1093 / 1028。1 トークンずつの版との KL は 8K〜40K で 0.0038〜0.0040） |
| `STRATA_GLM_V41_ENG_GEMM` | on | V4.1 の prompt：Engram の engram_kv を 256 トークンごとに 1 回の FP16 行列計算に（v1.3.60。トークンごとの GEMV は約 160 MB の重みを毎トークン読み直していた。32K の prompt で 20 → 3.9 秒）。`0`：1 トークンずつ |
| `STRATA_GLM_V41_CAND_ROW` | off | `1`：V4.1 の prompt の候補ブロック（indexer で見える行が 16K を超える行）を 1 行ずつに戻す。off：行のまとまりごとに 1 回の呼び出し（v1.3.63）。HIP の gfx11 / gfx12 では V4.1 の 32 ヘッドの indexer も WMMA で計算する（`STRATA_DS4_IDX=1` で戻す。40K の prompt で GPU 時間 3.4 → 1.9 秒）。両方で AI PRO R9700 の Maya-XS の 32K / 60K の prompt が 1,093 / 1,028 → 1,119 / 1,214 tok/s（UD-IQ2_XXS の 60K は SSD が上限で変わらず） |
| `STRATA_GLM_USAGE` | `<pack>/expert_usage.txt` | 起動をまたいで残すエキスパートの使用記録。`0` で無効 |
| `STRATA_GLM_PRIOR` | サーバが設定 | パックに無いときに使うルーティングの統計（`expert_counts.txt` の形式、`tools/glm_expert_prior.py`）。起動時はこの順にエキスパートを置き、層ごとの VRAM の割り当てもこれに従う。Abyss が統計を同梱しているモデル（Qwen3.8-Flash-Next、量子化は問わない）では、サーバが `data/expert_counts/` を指す（v1.3.86。RTX 5090、ISTA IQ3_S、上の入れ替え規則と合わせて `--bench` 87.6 → 116 tok/s） |
| `STRATA_GLM_NO_REUSE` | オフ | `1`: 会話を再利用しない（`0` や空は未設定と同じオフ） |
| `STRATA_SNAP_AT` | オン | サーバー: 会話の状態を、プロンプトの最後のトークンの手前ではなく、最後のメッセージの終わり（GEN キー `snap_at=`）で取っておく。次のターンが前の答えを書かれたとおりに送り返さなくても、そこから続きを読む。`max_tokens` で考えている途中に切れて答えが空のターンは描画されないため、これまでは次のターンで会話を全部読み直していた（#59）。DeepSeek V4 / V4.1 は 1 トークン手前（テンプレートが続けて来たユーザーのメッセージをつなぐため）。`0`: 最後のトークンの手前（従来どおり） |
| `STRATA_GLM_SLOTS` | 4（GLM-5.3）、8（Qwen3.8 / Ornith / Qwen3.8-27B / Ling-3.2-air / Inkling 2 Mini / DeepSeek V4.1） | 会話スロット。エンジンが持つ会話は 1 つで、それを続けないリクエストが来ると、その会話をいったん退避し、続きにあたるスロット（トークン列がプロンプトの先頭と完全に一致する、いちばん長いもの）を戻す。交互に動くチャットや、Claude Code のメインスレッドとサブエージェントが、互いのプロンプトを読み直さなくなる。GLM-5.3 はファイル。Qwen3.8 / Ornith / Qwen3.8-27B はまずホストの RAM（`STRATA_GLM_SLOT_RAM_GB`）、あふれたらファイル。スロットには delta-net の状態と全アテンション層のキャッシュ行が入る（Qwen3.8 UD-IQ3_XXS、3.6 万トークンで 1.05 GB）。RTX 5090、Qwen3.8 UD-IQ3_XXS、3 万トークンのメインと 2 万トークンのサブエージェントが交互: 戻るたびのプロンプト 11.1 秒 → 0.2 秒（退避と復元に +0.1〜0.3 秒）。スロットから戻した状態は、その会話自身のスナップショットと同じ（同じトークンが続く）。Ling-3.2-air: KDA の状態と conv 行、MLA 層の潜在キャッシュ行で、79 MB + 1 トークン 8.2 KB（3.57 万トークンで 0.37 GB）。RTX 5090、bartowski Q4_K_M、1〜3.6 万トークンのスレッド 4 本が交互: 戻ったスレッドが答え始めるまで 7.1〜19.2 秒 → 2.1〜3.8 秒、どの回答もそのスレッド単独と同じ。Inkling 2 Mini（v1.3.222 から）: スナップショット（短い畳み込みの状態と window 層の ring）、full 層の K / V の行、DSpark ドラフターの文脈（その ring。戻ったスレッドは単独のときと同じように下書きする）で、ホストの RAM に 約 0.5 GB + 1 トークン約 37 KB（7〜10K トークンで 0.79〜0.90 GB、30K で 1.64 GB、41K で 2.01 GB）。VRAM は使わない（エキスパートプールはスロットの有無で同じ）。`--parallel` が 2 以上のときは無効（各レーンが自分の会話を持つ）。RTX 5090、UD-Q4_K_XL、`--max-context 65536`、ドラフターあり、4 本のスレッド（英語 / 日本語 / コード 7〜10K トークン、英語 30K）が交互、1 ターン 256 トークン: 戻ったスレッドが答え始めるまで 0.89〜1.16 秒 → 0.36〜0.72 秒（7〜10K）、3.56〜3.58 秒 → 0.49 秒（30K）、ターン全体 2.0〜2.4 秒 → 1.2〜1.8 秒、4.7〜4.9 秒 → 1.6〜1.7 秒。41K のスレッドは 4.95〜4.98 秒 → 0.54〜0.72 秒。12 GB に制限（`STRATA_GLM_VRAM_GB=12`）: 3.37〜3.73 秒 → 1.69〜2.05 秒、7.73〜7.75 秒 → 1.87〜1.93 秒。どの回答もそのスレッド単独と md5 が同じ（全部 VRAM のとき。12 GB は `STRATA_DETERMINISTIC=1` で確認）。スレッドを頭から読み直すと、続きから読むのとはビットが変わる。会話は来たときの API キーのもので、別のキーのリクエストには戻さない。テキストのみ（画像を含む会話は退避しない）。DeepSeek V4.1（GPU 1 枚）: ウィンドウのリング、KV スロットの行、Engram の履歴で 1 トークン約 3.2 KB（127K トークンで 0.4 GB）、Qwen3.8 と同じくまずホスト RAM に置く。DeepSeek V4 と、GPU をまたいで分割したモデルでは無効。`0`: 無効（会話 1 つ、従来どおり）。AMD の結果（[#88](https://github.com/zephel01/Abyss/issues/88) の報告）: RX 9060 XT 16 GB（HIP、RAM 128 GB）の DeepSeek V4.1 1214 で、5 万と 2 万トークンの会話を交互に使うと、戻ったときの最初のトークンまでが 54〜77 秒と 25〜39 秒 -> 1.7〜2.6 秒。答えは同じで、生成の速度も変わらない。 |
| `STRATA_GLM_SLOT_RAM_GB` | 自動 | Qwen3.8 / Ornith / Qwen3.8-27B のスロットが使う RAM（pinned のホストメモリ、RAM 層とは別）。自動 = 最初のスロットを退避したときの空きメモリの 4 分の 1、最大 8 GB。退避後にマシンの空きメモリが 8 GB を切るときは RAM に置かない。上限を超えると、いちばん長く使っていないスロットからファイルへ移す（戻すのに 1 GB あたり約 0.3 秒）。`0`: ファイルのみ（GLM-5.3 は常にこれ） |
| `STRATA_GLM_SLOT_ARENA` | 1 | スロット用の RAM（`STRATA_GLM_SLOT_RAM_GB`）を起動時にまとめて確保し、会話を退避するときの確保待ち（1 GB あたり 0.18 秒）をなくす。確保後に 32 GB 以上の空きが残るときだけ有効。`0`: 会話ごとに確保 |
| `STRATA_GLM_RAM_FULL` | 自動 | VRAM にある専門家も含め、全専門家の写しを RAM に置く。プロンプト用の領域を空けるときや、よく使う専門家と入れ替えるときに、VRAM から RAM へのコピーが要らなくなる。自動 = NVIDIA でモデル全体が GPU 1 枚にあり、RAM 層の予算が全専門家 + 16 GB 以上のとき有効。その分 RAM を多く使う（Qwen3.8-Flash-Next IQ3_S で 27 GB が 47 GB）。`0`: VRAM にない専門家だけを RAM に置く。`1`: AMD でも有効（収まるときだけ） |
| `STRATA_PREFILL_RAW_ROWS` | 1 | プロンプトの埋め込み行と n-gram 表の行（Qwen4、Qwen3.8-Flash-Next）を、保存された形のまま GPU に送って展開する。`0`: CPU で展開 |
| `STRATA_GLM_SLOT_GB` / `STRATA_GLM_SLOT_DIR` / `STRATA_GLM_SLOT_MIN` | 16 / `<pack>/slots` / 1024 | スロットのファイル。合計この GB まで（超えたら古いものから消す）、このフォルダ（`STRATA_GLM_SLOT_KEEP` でなければ起動時に空にする）、ドライブの空きが 8 GB を切るときは書かない。`_MIN` トークンより短い会話は退避しない。model の中の会話より `_MIN` トークン以上長く prompt を覆うスロットがあれば、そちらを戻す（最初の turn を送り直しても、長い会話が隠れない） |
| `STRATA_GLM_SLOT_KEEP` / `STRATA_GLM_SLOT_DAYS` | オフ / 7 | `1`: スロットをエンジンの終了後も残す。終了時に会話をファイルへ書き、次の起動で戻す（`_DAYS` 日使われなかったファイルと、別のモデルのファイルは消す） |
| `STRATA_GLM_THINK_RESERVE` | 1024 | （サーバー）思考が回答のために必ず残すトークン数（リクエストの `max_tokens` の半分まで） |
| `STRATA_GLM_END_GUARD` | 1 | （サーバー）ターンの終わりの見張り。思考の途中でターンが終わったら思考を閉じて続け、思考の直後に回答なしで終わったら次に確率の高いトークンで続ける（どちらも 1 回だけ。強く量子化したモデルの空の回答の対策）。`0` で切る |
| `STRATA_GLM_LOOP_LONG` | `1024` | 思考中の長いループの見張り。33〜N トークンの同じかたまりがトークン単位でそのまま 3 回続いたら（繰り返しが 256 トークン以上のときだけ）、思考の上限と同じやり方で思考を閉じて答えに移る（V4.1 が temperature 0 で同じ 143 トークンの列挙を 1.8 万トークン繰り返し、回答の余地で閉じるまで止まらなかった）。答えの部分は見ない。`0` で無効（短いパターンの見張りだけ、前と同じ） |
| `STRATA_GLM_THINK_BRIDGE` | （英語の短い文） | （サーバー）思考の上限やループの見張りで思考を閉じるとき、`</think>` の直前に入れる文。「ここで考えるのをやめ、質問の言語で答えを書く」という内容（考えの途中に `</think>` だけを入れると、Qwen3.8 が答えの中で英語で考え続けることがあった。issue #36）。別の文を指定すれば置き換え、`0` で前と同じく `</think>` だけ |
| `STRATA_ANSWER_ROOM` | 1 | （サーバー）回答の余白。思考オンのとき、残りが最大トークン数の 4 分の 1（`STRATA_GLM_THINK_RESERVE` の 1024 以上、半分以下）になってもまだ思考中なら、思考の上限と同じやり方（つなぎの文、続けて `</think>`）で思考を閉じる。上限付きのリクエストが空の `length` で終わらず回答で終わる（設定の `thinking_budget` があってもなくても。以前はあるときだけ）。`usage` に `reasoning_closed_by: "answer_room"` と出る。`0` で切る |
| `STRATA_INK_REWRAP_BUDGET` | 512 | （サーバー、Inkling 2）モデルがもう一度開いた思考の message も同じ思考の上限（設定の `thinking_budget` か回答の余白）で数える。上限を使い切った後に開いた思考は、さらにこのトークン数まで。そこでサーバーが閉じ（つなぎの文、`<|end_message|>`）、回答の message を始めるので、`max_tokens` まで考え続けて空の答えにならない。思考が上限に収まる回答は変わらない。`0` で切る（v1.3.208 までの動き） |
| `STRATA_SOFT_END` | 16 | （サーバー）思考中や書きかけのツール呼び出しの中に出たターン終わりのトークン（`<|im_end|>`、GLM の `<|observation|>`、DeepSeek の文の終わりなど）を文字として残し、回答を続ける。1 リクエストでこの回数まで（チャットテンプレートを引用したファイルをツールで書くときなど）。`0` で、こうしたトークンは常にターンを終える |
| `STRATA_LANG` | （なし） | （サーバー）すべてのリクエストの既定の言語プロファイル（`ja-en`、`ja-en-strict`、`zh-en`、`ko-en`、`en`、`ja-auto`。「回答の言語をそろえる」を参照）。ほかの文字体系のトークンを回答で禁止する。リクエストの `"lang"` が優先、`off` でなし |
| `STRATA_FOLD_RADICALS` | 1 | （サーバー、v1.3.261）メッセージの文章（PDF の文章）にある康熙部首・CJK 部首の文字を漢字に戻す。`0` で止める |
| `STRATA_LANG_THINK` | 0 | （サーバー）`1` で言語プロファイルを思考にもかける（既定は回答だけ） |
| `STRATA_JA_SYSPROMPT` | 1 | （サーバー）DeepSeek V4 0731：システムメッセージがなく、最後のユーザーのメッセージに仮名があるリクエストに、システムメッセージ `日本語で答えてください。` を足す（「回答の言語をそろえる」を参照）。`0` で止める |
| `STRATA_KEEP_PAST_THINK` | 1 | （サーバー）2026-11 より前の Qwen3.5 系のチャットテンプレート（Ornith-1.5-122B、Qwen3.5-9B QSA）は、最後のユーザー発言より前のアシスタントの `<think>` を落とします。そのため 2 ターン目が 1 ターン目を使い回せず、会話を全部読み直していました。サーバーがそのテンプレートを新しい判定（`preserve_thinking` が false でなければ残す）に変えます。`0` = テンプレートのまま |
| `STRATA_OOMD_GUARD` | 1 | （サーバー、Linux）大きなモデルを読み込む途中で systemd-oomd がターミナルごと終わらせるのを防ぐ助け。空きメモリ（MemAvailable）がモデルのサイズの 0.8 倍より少なく、ユーザーのスライスにファイルキャッシュが 1 GiB 以上あるとき、エンジンを起動する前にモデルファイルのきれいなキャッシュページを捨てます（`[abyss] memory: released ...` を 1 行出します）。エンジンが動いている間は小さな `<ログ>.engine-run.json` を置き、次の起動でうまく終わらなかったエンジンのものが見つかると、そのことを伝えます（systemd-oomd のジャーナルに行があれば、それも出します）。`0` で両方とも止める |
| `STRATA_THINK_LATE_HOLD` | 1024 | （サーバー）思考の上限（または答えの余地）で思考を閉じたあと、答えの最初のこの文字数を止めておく。その中でモデルが 2 つめの `</think>` で思考を閉じ直したら、そこまでの文章は答えではなく reasoning として送る（v1.3.257。Maya #1286 / #1392 の件：GLM、DeepSeek V4.1）。ほかは遅れない。`0`: オフ（文章は答えとして出て、タグだけ消える） |
| `STRATA_TOOL_NONE_NOTE` | 1 | （サーバー）ツール呼び出しを含む会話で `tool_choice: "none"` のとき、最後に「文章で答える」というユーザーのターンを足す（それでもモデルが書いた呼び出しは、呼び出しとしても記法の文字列としても送らない）。`0` で足さない |
| `STRATA_ENGINE_STALL_S` | 90 | （サーバー）この秒数、何も言わず CPU・ディスク・GPU も使わないエンジンは止めて、次のリクエストで起動し直す。`0` で無効 |
| `STRATA_ENGINE_START_S` | 1800 | （サーバー）起動から READY までの上限（SSD から読むモデルは数分かかる）。超えるとエンジンを止め、起動失敗として理由を 1 行出す。`0` で無制限（v1.3.78） |
| `STRATA_ENGINE_DRAIN_S` | 120 | （サーバー）途中で終わったリクエスト（クライアントが切った）は DONE まで読み捨てる。STOP のあとこの秒数黙ったエンジンは止める。`0` で無制限（v1.3.78） |
| `STRATA_ENGINE_WRAP_S` | 40 | （サーバー）Ctrl+C / SIGTERM のとき、進行中のリクエストは思考を閉じて回答するのをこの秒数まで待ち、そのあと打ち切る |
| `STRATA_ENGINE_QUIT_S` | 50 | （サーバー）QUIT のあとエンジンが終わるまで待つ秒数（`STRATA_GLM_SLOT_KEEP` では先に会話を書き出す）。超えると kill。llama-swap の unloadTimeout はこれより長く |
| `STRATA_VISION_START_S` / `STRATA_VISION_ENCODE_S` | 600 / 120 | （サーバー）画像エンコーダーの起動と 1 枚ごとの応答の上限。超えると止めてリクエストはエラー、次の画像で起動し直す（v1.3.78） |
| `STRATA_HTTP_BACKLOG` | 256 | （サーバー）listen のバックログ（accept 待ちのリクエスト数） |
| `STRATA_MAX_BODY_MIB` | 256 | （サーバー）リクエスト本文の上限。超えると読まずに 413 |
| `STRATA_ALLOWED_HOSTS` | （空） | （サーバー）`Host` ヘッダに来てよい名前の追加（`localhost`、IP アドレス、この PC 自身の名前のほか。DNS rebinding の検査）。カンマ区切り、先頭の `.` でドメイン全体（`abyss.example.com,.ts.net`）、`*` で検査をしない |
| `STRATA_HTTP_STALL_S` | 120 | （サーバー）ソケットの 1 回の操作が待てる秒数。リクエストの読み込み（本文が届かなくなったら 408）と、答えの 1 回の書き込み。要求全体の上限ではないので、長い prompt や長いストリームは切れない。ストリームを読まなくなったクライアント（スリープした PC、切れた VPN）がエンジンを握り続けなくなる。その答えは切断と同じく取り消され、次のリクエストが動く。`0` で上限なし |
| `STRATA_FIT_FLOOR` | min(1024, 文脈 / 4) | （サーバー）`fit_max_tokens` が文脈に収まらない max_tokens を縮めるとき（Anthropic の API の既定）に残す、答えのトークン数の下限。これより少ないと 400 `prompt is too long: N tokens > M maximum`（Anthropic の形。OpenAI の API では `context_length_exceeded`）で断り、Claude Code はこれを受けて会話を compaction する。max_tokens 無しのリクエストは今まで通り文脈の残り全部。`0` で 1 トークンまで縮める（v1.3.172 より前の動き） |
| `STRATA_RAW_SPECIALS` | 0 | （サーバー）`1`：メッセージ中の特殊トークンの文字列を再び制御トークンにする（以前の encode） |
| `GPU_MAX_HW_QUEUES` | 2（HIP） | ROCm がデバイスごとに作る HW キューの数。シェルにも設定ファイルにもないとき、サーバーが 2 を渡す（v1.3.40）。AI PRO R9700 の DeepSeek V4 の 8K / 16K の prompt は、1 で 586〜650 / 676〜684 tok/s（R9700 向けの手順でアイドル電力の回避策として広まっている値。この PC ではどちらでもアイドル 12 W）、ROCm の既定の 4 で 653〜737 / 748〜756、2 で 866〜995 / 999〜1,011 |
| `STRATA_GLM_IGPU` | 自動 | iGPU レーン。`libabyss_igpu.so` と HIP のデバイスがあり、CPU よりはっきり速ければ使う（`STRATA_GLM_IGPU_MARGIN`）。`0` で使わない、`1` で遅くても使う。`STRATA_GLM_IGPU_LIB=<パス>` で別のライブラリ |
| `STRATA_GLM_IGPU_MARGIN` | 1.5 | 自動のとき、起動時の計測でエキスパート 1 個の時間が CPU のこの倍以上速いときだけ iGPU がレーンを受け持つ（計測には実際のトークンでの iGPU 呼び出しの費用が入らない。Ryzen AI Max+ 395 + RTX 5090 の Qwen3.8 16G64G は 0.022 ms 対 0.019〜0.025 ms のほぼ同着で、iGPU を選んだ回はどれも decode が遅かった: MTP 141 → 132 tok/s、既定 94 → 89。GLM-5.3 / V4 / V4.1 は iGPU が 1.9〜2.7 倍速く、iGPU のまま）。正確な合算（`STRATA_GLM_LANE_XC`、Qwen3.8 の既定）が有効なときは CPU がレーンを持つ（iGPU の和は GPU と同じビットにならず、答えがまたレーンに左右されるため）。`1` = 単純に速い方（以前の選び方） |
| `STRATA_GLM_IGPU_TIMEOUT_MS` | 20 | これより遅れたレーンの呼び出しは CPU のスレッドが引き継ぐ（0: 待つ） |
| `STRATA_GLM_IGPU_POKE_MS` | 500 | ルーティングのあと、iGPU を空のカーネルで起こしておく時間（50 µs ごと。v1.3.40 で 20 から変更）。DeepSeek V4.1 はルーティングの間に SSD を 20 ms 以上待つことがあり、その間に寝た iGPU は次の呼び出しに 21〜27 ms かかっていた（AI PRO R9700 + 8060S の最も遅い系列: 遅延 123 回、1 token 80.4 ms → 500 で 3 回、65.6 ms） |
| `STRATA_GLM_IGPU_COLS` | オン | 検証窓（DSpark / 繰り返しのドラフト）の iGPU レーンのエキスパートを、窓の全列で 1 回のレーン呼び出しにまとめ、同じエキスパートを使う列が何本あっても 1 回だけ読む（v1.3.89。結果は同じビット。RTX 5090 + Radeon 8060S、DeepSeek V4.1 UD-IQ2_XXS + DSpark: レーン 60〜62 → 54〜57 us/エキスパート、decode −3〜5%/トークン、swe-bench 48.6 → 51.0 tok/s）。`ABYSS_IGPU_COLS_UNION=0`: 1 回の呼び出しの中で列ごとのグリッド（読みの共有なし）。`0`: 列ごとにレーンを呼ぶ |
| `STRATA_GLM_IGPU_EARLY` | オン | SSD からエキスパートを読むルートで、iGPU レーンを読みの後ではなく前に起動する（v1.3.36。DeepSeek V4.1 で −2%、出力は同じ）。`0`: 読みの後 |
| `STRATA_GLM_IGPU_XQ` | オン | トークンの入力を、GPU が量子化した q8_1 のまま request で受け取り、iGPU で量子化し直さない（v1.3.36、ビット同一）。`0`: iGPU で量子化 |
| `STRATA_GLM_PREFILL_IGPU` | オン | prompt の RAM 層エキスパートを iGPU で計算する。`0`: CPU のスレッド |
| `STRATA_GLM_PREFILL_CPU` | オン | prompt で CPU も計算する（PCIe で送る間に、RAM 層のエキスパートの一部をホストで計算）。`0`: すべて PCIe で送る |
| `STRATA_GLM_PREFILL_XROWS` | 32 | `STRATA_GLM_LANE_XC` のとき: チャンクの中でこの行数以下のエキスパートを、生成のカーネルと同じ計算で求めます。VRAM にあれば GPU で、RAM 層にあれば CPU で（時間に関係なく全部）。どちらでも同じビットです。CPU はそれより大きいエキスパートを取りません（大きいものは MMQ）。これで prompt の結果が、何が VRAM にあったかや、CPU の分担の学習によらなくなります（ディスクから読むエキスパートは MMQ のまま）。`0` で時間で決める分担（1-32） |
| `STRATA_GLM_PREFILL_PIN_MB` | なし | CPU の分の pinned バッファ 1 つの上限（MB）。収まらない、確保できない、または空き RAM が 2 GB を切るときは、それ以降の prompt はすべてのエキスパートを PCIe で送る（#31）。`0` は `STRATA_GLM_PREFILL_CPU=0` と同じ |
| `STRATA_GLM_IGPU_FUSED` | オン | prompt の iGPU エキスパートを fused な int8 tensor core カーネルで計算する（gfx1151、IQ2_XS / IQ3_XXS の 4096 / 2048 エキスパート。v1.3.18）。`0`: 1 行ずつのカーネル。`ABYSS_IGPU_FUSED_CHECK=<n>` で最初の n 回を 1 行カーネルと比べる（stderr） |
| `STRATA_GLM_MV_Q6K_SPLIT` | GPU ごと | `1`: 4,096 block までの Q6_K GEMV を 1 行 4 warp、`0`: 1 warp。未設定: エンジンが GPU ごとに選ぶ（gfx12 は 1 warp。R9700 で DeepSeek V4.1 の 1 トークンあたり 8.8 -> 7.5 ms。ほかは 4 warp）。`./abyss.sh --gpu-tune` が測る（v1.3.51） |
| `STRATA_GLM_MV_SPLIT` | auto | dense GEMV の 1 行を 4 warp で分担する: 未設定 = 256 block 未満と、Q6_K は 4,096 block まで（v1.3.18）。`0` 常に 1 warp、`2` / `4` 常にその分担。1 warp のときとビットは一致しない |
| `STRATA_GLM_MV_FUSE` | on（HIP） | 型の違う小さな GEMV の組（DeepSeek V4 の x の射影）を 1 回の起動で、1 行 4 wave で計算する（v1.3.40。AI PRO R9700 では小さな GEMV が大きさによらず 1 回 15〜29 µs かかる）。`0`: 型ごとに起動。型ごとのカーネルとはビットが一致しない |
| `STRATA_GLM_GRID_PAD` | on（HIP、gfx11 以外） | wave 数が GPU の wave スロット数の倍数ちょうどかその直前になる起動に、空のブロックを足す（v1.3.40）。gfx1201 ではそういう起動の次の起動が 8〜14 µs 遅れ（ROCm/TheRock#9300）、DeepSeek V4 の 4096 行の GEMV と expert の down が 1 token に約 275 回当たっていた（AI PRO R9700: 22.2 → 20.2 ms/token）。ビット一致。gfx11 では既定でオフ（issue #9、RX 7900 XT で遅れは出ず、差は誤差の範囲。v1.3.54）。`0` ですべてオフ、`1` ですべてオン |
| `STRATA_GLM_HC_CPU` | on（HIP）、off（NVIDIA） | deepseek4: MoE の層のうち CPU / iGPU レーンが計算した分を、専用の待ちカーネルではなく次の層の attention 側の mHC 読み出し（hc3）の中で足す（1 層あたり起動が 1 回減り、答えは hc3 の 32 ブロックで読む。v1.3.42）。ビット一致。`0` で待ちカーネル、NVIDIA でも `1` で有効（未測定） |
| `STRATA_GLM_HC3_V41` | on（HIP）、off（NVIDIA） | DeepSeek V4.1: 5120 幅の mHC 読み出しを hc2 ではなく hc3（40 ブロック、遅らせた collapse）で行う。変わるのは足し算の順だけ。RTX 5090、V4.1 JA256、p4k + 512 トークン、n-gram の下書きなし：生成の中央値 65.1 → 67.9 tok/s（+4%、各 3 回）。ただし 8 本の held-out 系列の KL が 8 本中 7 本で上がった（平均 0.3815 → 0.3839）ので、NVIDIA は hc2 のまま。`1` で NVIDIA でも hc3、`0` で HIP も hc2 |
| `STRATA_Q4X_PLE_GGUF` | pack のもの | Qwen3.8-Flash-Next: PLE 表（`per_layer_token_embd`）をこの GGUF から読む。IQ4_NL、Q5_1、Q8_0、BF16（Q5_1 / BF16 は v1.3.117 から）。RTX 5090、16G64G（M16b）、NVFP4 版との KL: IQ4_NL 0.0826、Q5_1 0.0732、Q8_0 0.0714、速さは同じ。表は 1 行ずつ読むので、大きい型で増えるのはディスクで、VRAM は増えない |
| `STRATA_Q4X_PLE_RAM` | 自動 | `qwen4exp`（Qwen4-35B-A3B、Qwen3.8-Flash-Next）: `1` で PLE 表全体を読み込み時にページロックした RAM に載せ、行は全部そこから取る（1 層目の前で SSD の読みを待たない。トークンは同じ）。`0` でこれまでどおり SSD から読む（v1.3.252）。自動: MemAvailable が表 + `STRATA_GLM_RAM_HEADROOM_GB` + ルーティングされるエキスパート全部 以上あり、表 + エキスパートが RAM の 73% 以内で、ユニファイドメモリでなければオン。RTX 5090、Qwen4-35B-A3B UD-Q4_K_XL: 11.5 GB をピン留め、読み込み約 2.6 秒、n-gram +6〜11%、DFlash 2 +5〜16%、4K プロンプト 約 3,400 → 約 4,700 tok/s。Qwen3.8-Flash-Next 16G64G: 表の入った shard が 51.3 GB（47.8 GiB）なので、RAM 123.5 GiB の機械ではオフのまま。強制オンで 28.8 GB をピン留め（7 秒）、コード +3.9%（1 回）。HIP（v1.3.254、`STRATA_HIP_PATH` のビット 32）: バッファは GPU に登録せず `mlock` でページロックする。読むのは CPU だけで、登録すると MMU の無効化（コンパクション、ページキャッシュの圧迫）で GPU が decode の途中で数秒止まった（AI PRO R9700 で実行のおよそ 3 回に 1 回） |
| `STRATA_Q4X_PLE_PREFETCH` | on | Qwen3.8-Flash-Next で MTP ドラフターを使うとき: 検証窓の PLE 表の行（1 トークン 16 回の SSD 読み）を、ドラフターがそのトークンを出した時点で行キャッシュに先読みする（窓が使う 1 下書き分前、v1.3.87）。RTX 5090、ISTA IQ3_S: 窓の行の待ち 0.8〜1.1 ms → 0.1〜0.25 ms、ドラフターあり +3%。`0` で窓の開始時に読む |
| `STRATA_Q4X_HC_FUSE` | on（NVIDIA）、off（HIP） | Qwen3.8-Flash-Next: 1 トークンの hyper-connection の混合（97 回）を 5 回ではなく 2 回の起動で行う。結果は同じビット（v1.3.86。`hc4_fused_parity` で確認）。RTX 5090、ISTA IQ3_S: 混合 2.98 → 2.21 ms/トークン、1 トークンずつの経路 +8%。v1.3.87 から MTP の検証窓も（1 窓 97 回の混合が 2 列で 2.6 → 1.8 ms、5 列で 5.5 → 2.6 ms。ドラフターあり +8%）。`0` で 5 回の起動、`2` でトークンは融合・窓は 5 回（比較用） |
| `STRATA_Q4X_HEAD_COLS` | 1 | RTX 50 系での Qwen4-35B-A3B：下書きの確認で、ルーター・経路の決定・共有エキスパート（gate、up、活性化）を1回の起動にまとめます。エキスパートがすべて VRAM にあるときは、経路を1ブロックで決めます。計算結果は `0`（1つずつ起動）と完全に同じで、`STRATA_ROUNDING` の選択とは関係ありません |
| `STRATA_ROUNDING` | fast | 計算の丸めの選択。`fast`：いちばん速い計算を使います（以前の版と丸めが変わる場合があります）。`compat`：v1.3.323 と同じ丸めにします。更新しても greedy の回答の文面が変わりませんが、速度も v1.3.323 並みです。どちらかがより正確ということはなく、測った品質は同じでした。今の対象は Qwen4-35B-A3B のデコードです（`STRATA_Q4X_GDN_CHAIN` と `STRATA_Q4X_HC_CHAIN`。個別に指定した場合はそちらが優先） |
| `STRATA_Q4X_GDN_CHAIN` | on（NVIDIA RTX 50 シリーズ、SM 64 以上） | Qwen4-35B-A3B のデコード：delta-net の層の射影、畳み込み、再帰、出力を 1 回の起動で計算します。1 トークンでも、8 トークンまでの下書きの窓でも同じです。射影は Q8_0 か Q4_K / Q5_K / Q6_K。別々の起動とは丸めが変わりますが、下書きの有無で結果は変わりません。`0`：別々の起動 |
| `STRATA_Q4X_HC_CHAIN` | on（NVIDIA RTX 50 シリーズ。コピーの後に VRAM が 1 GiB 残るとき） | Qwen4-35B-A3B のデコード：hyper-connection の読み込みをそれぞれ 1 回の起動で行います。Q8_0 の行列を並べ替えたコピーを使います（VRAM +364 MB、値は同じ）。`0`：使わない（コピーも作りません）、`1`：空き VRAM が少なくても使う |
| `STRATA_Q4X_DFLASH_HEAD2` | on | DFlash 2 の下書き（Qwen4-35B-A3B）を、Q8_0 / Q6_K の出力ヘッドの 2 ビットのコピーで選び、上位の行だけ元のヘッドで採点し直します。変わるのは下書きだけで、モデルが採用するトークンは変わりません。`0`：ヘッド全体 |
| `STRATA_Q4X_HEAD2` | on（NVIDIA、DFlash 2 の下書きを使うとき） | Qwen4-35B-A3B：下書きの確認でも、モデル自身の出力ヘッドを同じ 2 ビットのコピーで絞り込み、上位の行だけ元のヘッドで採点します。greedy の回答は同じです。ヘッド全体と 6,963 列を比べたところ、上位 30 語は全列で同じ、上位 64 語のどこかが違ったのは 16 列でした（抜けた語の確率は最大 0.008%）。単語を禁止しているときと `STRATA_GLM_SCORE` のときは、自動でヘッド全体を使います。`0`：いつもヘッド全体 |
| `STRATA_Q4X_GDN_FUSE` | on（NVIDIA。HIP は v1.3.254 から、`STRATA_HIP_PATH` のビット 2） | `qwen4exp`（Qwen3.8-Flash-Next、Qwen4）: delta-net 層の中間（q / k の L2 norm とゲート、再帰、ゲート付き出力 norm とその q8_1）を 4 回ではなく 1 回の起動で行う。1 トークンずつの経路と MTP の検証窓の両方（窓はゲートの後の 3 回を 1 回に）。結果は同じビット（`gdn_core_parity`）。RTX 5090: 36 層で単体 0.44 → 0.33 ms/トークン、decode は約 +1%（bench の揺れの範囲）。`0` で別々の起動 |
| `STRATA_Q4X_HC_CLUSTER` | オン（NVIDIA sm_90 以降） | `qwen4exp`: hyper-connection の combine + norm（`hc4_combine_norm`、1 トークン約 80 回）を、ストリームごとに 1 ブロックではなく n_embd / 256 ブロックのクラスタで行う。norm の和は分散共有メモリ経由で元と同じ順に読むので結果は同じビット（Qwen4-35B-A3B: 1 回 約 6.1 -> 約 3.5 us）。`0` でストリームごとに 1 ブロック |
| `STRATA_Q4X_TOPP_FAST` | オン | `qwen4exp` のドラフタ（MTP、DFlash 2）: ドラフトの最大確率を 1 ブロックではなく 8 ブロックで計算する（部分和は同じものを同じ順に足すので同じビット。RTX 5090 で 1 回 約 41 -> 約 13 us）。`0` で 1 ブロック |
| `STRATA_Q35_QSA` | GGUF に QSA indexer があれば on | QSA indexer テンソル（`attention.indexer.*`、例: higa2515/Qwen3.8-27B-QSA-GGUF）を持つ dense の qwen35 GGUF: top_k + 3 セルを超えると、各 full-attention 層は indexer が選んだ上位 top_k / 4 個の 4 セルブロックと自分のブロックだけに attention する（top_k は `attention.indexer.top_k`。27B のファイルは 2048 = 512 ブロック。プロンプト・decode・MTP 検証窓すべて。KV は全部保持。層数・ヘッド数は GGUF から読む）。`attention.compress_ratios` が 0 の attention 層は dense のまま。`0` = 通常ファイルと同じ dense attention（この機能以前と同じ出力）、`2` = indexer のキーは作るが attention は dense のまま（テスト用）。`--kv` で KV を量子化したときと画像入りのリクエストでは dense。AMD（HIP）では v1.3.170 から有効（それまでは dense）。 |
| `STRATA_Q35_QSA_DENSE_LAYERS` | 未設定 | 上の QSA 経路のテスト用: ファイルに indexer があっても dense のままにする attention 層をカンマ区切りで書く（例: `3,31`。同じファイルのまま、その層の indexer は使わない）。出荷するファイルはメタデータで指定する: attention 層の `attention.compress_ratios` が 0 = その層は dense（Qwen3.5-9B QSA は 3 層をこの形で dense にしている。[Qwen3.5-9B QSA](#qwen35-9b-qsa)）。未設定: ファイルの ratios のまま。 |
| `STRATA_Q35_QSA_PICK` | 未設定 | 上の QSA 経路のテスト用（通常は使わない）: `recent` は indexer の選択の代わりに直近 512 ブロック（スライディング窓）、`first` は先頭のブロックを使う。 |
| `STRATA_Q4X_QSA_BATCH` | on | Qwen3.8-Flash-Next のプロンプト: QSA 層の attention のうち、先頭 2,051 セルより後の行を 64 行まとめて 1 回の起動で行う（各行は自分の選んだセルを KV キャッシュから直接読む）。従来は 1 行ごとにセルのコピーと attention の起動。サブバッチの indexer キーも 1 行 1 回ではなく 2 回の起動で追加する。結果は同じビット（`qsa_rows_parity` で両方を確認）。RTX 5090、ISTA IQ3_S: QSA 段 2,000 → 346 ms（bench のプロンプト 12,353 トークン）、8K プロンプト 1,555 → 2,360 tok/s（+52%）、32K 1,710 → 3,015 tok/s（+76%）、2K +5%。`0` で 1 行ずつ。HIP でも v1.3.263 から on（#72、sh-Tx2Lym さんの RX 9070 XT、v1.3.262、`--kv int8`、256K：Flash-Next の 5K / 78K プロンプト 794 → 969 / 1,038 → 1,431 tok/s、Qwen4 は `STRATA_Q35_ATTN=1` も付けて 2,017 → 2,879 / 1,676 → 2,697。有無で md5 一致、生成速度は変わらない）。Qwen4（qwen4exp、KV ヘッドあたり query ヘッド 8）は、グループの attention の一括処理が `STRATA_Q35_ATTN=1` のときだけ（生成側の attention も従来のカーネルになる）。指定しなければ indexer キーだけ一括 |
| `STRATA_Q4X_QSA_SHARE=0` | オン（CUDA） | Qwen4-35B-A3B のプロンプト: 連続する 8 行が、選んだセルの K / V をテンソルコアで 1 回だけ読む（各行が見るのは自分の選んだセルだけ）。FP16 の KV のみ。`0`: 1 行ずつ。`STRATA_Q4X_QSA_QLO=1` は query の FP16 の下位も使い、`STRATA_Q4X_QSA_SPLIT=1..8` は 1 組を分けるブロック数 |
| `STRATA_Q4X_QSA_ROW` | KV ヘッド 1 本に query ヘッド 12 本のときオン（CUDA）。8 本では RTX 50 のときオン | Qwen3.8-Flash-Next のプロンプト: 各行が、自分の選んだセルだけをテンソルコアで計算する。FP16 の KV のみ。`STRATA_Q4X_QSA_SHARE` がオンのときだけ働く。`0`: テンソルコアを使わず 64〜256 行ずつ。`1`: RTX 50 より前のカードの query ヘッド 8 本（Qwen4-35B-A3B）でも、共有読みの代わりに使う |
| `STRATA_Q4X_HC_MIX=0` | オン（CUDA は Ampere 以降、AMD は RDNA4） | `qwen4exp` のプロンプトで、hyper-connection の up の行列が Q8_0 以外のとき（Qwen3.8-Flash-Next は BF16）: up の積、ゲート、混合を 1 回の起動で行う。`0`: cuBLAS の積のあとに混合 |
| `STRATA_QSA_SCORES_WMMA=0` | オン（AMD、RDNA4） | AMD での `qwen4exp` のプロンプト: QSA のブロックの点数を行列演算器で計算する（R9700、32K のコンテキスト、256 行で 1.33 → 0.31 ms）。`0`: FP32 のカーネル |
| `STRATA_QSA_TOPK_PAR=0` | オン | `qwen4exp` のプロンプト: QSA のブロックの上位選択で、各桁を 256 スレッドで探す。`0`: 1 スレッドで探す。選ぶセルはどちらも同じ |
| `STRATA_Q4X_QSA_ANY=0` | オン | まとめて計算するプロンプトの attention を、KV ヘッド 1 本に query ヘッド 8 本または 16 本のモデルでも使う。`0`: 1 回の起動に 1 行 |
| `STRATA_Q35_GDN_TC=0` | オン（CUDA、Ampere 以降） | delta-net のプロンプトで 32 行以上のとき（Qwen4-35B、Qwen3.8、Ornith-1.5）: 再帰計算をテンソルコアで、32 行ずつまとめて行う。FP16 の積を 3 回に分け、誤差は FP32 と同じ水準（足す順番は変わる。Strata から移植、MIT）。VRAM を約 15 MB 使う。`0`: `STRATA_Q35_GDN_ROWS` の FP32 カーネル。`2` / `4`: value ヘッドあたりのブロック数（既定は、全部が GPU に同時に載るなら 4、載らなければ 2） |
| `STRATA_Q35_GDN_CHUNK=0` | オン（RTX 50 シリーズ） | Qwen4・Flash-Next・Ornith とその仲間: プロンプトの delta-net 層（畳み込み・正規化・再帰計算・最後の正規化）を 16 行ずつ BF16 でまとめて計算する（Basalt から移植、`third_party/basalt`）。RTX 5090 でプロンプトの読み込みが 4〜8% 速い。`0` と以前の世代のカード: 段階ごとに計算し、再帰計算は `STRATA_Q35_GDN_TC`。`STRATA_Q35_GDN_STRIPE=8/16/32/64`: 1 ブロックが受け持つ状態の列数（既定はカードに合わせる） |
| `STRATA_DENSE_I8=0` | オン（RTX 50 シリーズ） | 密なモデル（Qwen3.8-27B・Muse-Glimmer・llm-jp など、FFN を int8 のテンソルコアで計算するもの）: プロンプトの FFN と射影を、層とチャンクごとに重みを先に int8 へ展開してから計算する（目盛りは重みの 1 行に 1 つ、入力の 128 個に 1 つ）。RTX 5090 でプロンプトの読み込みが 1.25〜1.7 倍、VRAM は Qwen3.8-27B で約 50 MB 増える。`2`: FFN だけ、`3`: 射影だけ。`0`・Q8_0 の重み・以前の世代のカード: 保存された形の重みのまま計算する。`STRATA_DENSE_I8_MIN`（1024）: この方式を使うチャンクの最小トークン数。約 1,000 未満では展開の手間のほうが大きい |
| `STRATA_PROJ_I8` | `2`（RTX 50 シリーズ） | Qwen4・Flash-Next・Ornith など、delta-net 層と専門家を持つモデルと、NemoChonk（Mistral 5 Nano）: プロンプトの射影の大きな積を、層とチャンクごとに一度 int8 へ展開した重みで計算する（重みも入力も 128 個ごとに目盛り 1 つ）。ミキサーの 1 回分より長いチャンクで有効。RTX 5090 でプロンプトの読み込みが 4〜24% 速い。Ornith-1.5-35B では、プロンプトの間だけ専門家のプールから約 35 MB 多く借りる。`1`: Q8_0 の重みを除く。`0` と以前の世代のカード: これまでどおり |
| `STRATA_Q35_GDN_ROWS=0` | オン（CUDA） | delta-net のプロンプトで 32 行以上のとき: 再帰計算を、状態の行を分けて 1 段に 4 行ずつ進める（FP32、足す順番が変わる）。`0`: 1 トークンずつの経路のカーネル。`STRATA_Q35_PREP_F64=1`: q / k のノルムを以前のように FP64 で足す（こちらは AMD でも有効） |
| `STRATA_GLM_KDA_ROWS=0` | オン（CUDA） | GLM-5.3-Flash のプロンプトで、サブバッチが 32 行以上のとき: KDA 層の再帰計算を、列とキーの次元を分けて 1 段に 4 行ずつ進める（FP32、足す順番が変わる。`kda_rows_parity`）。RTX 5090: 1 層の 2,048 行が 3.15 -> 1.57 ms。`0`: 1 段に 1 行 |
| `STRATA_Q4X_WCACHE=0` | オン（CUDA） | qwen4exp のプロンプトで、層のミキサーと hyper-connection の重みを FP16 に広げるのを、サブバッチごとではなく層ごとに 1 回にする（約 85 MB 多く借りる） |
| `STRATA_Q4X_HC_FP16=0` | オン（CUDA） | qwen4exp のプロンプトで、正規化した hyper-connection のストリームを FP16 だけで書く。`STRATA_Q4X_HC_SUB=<行数>` は 1 回に処理する行数 |
| `STRATA_Q4X_QSA_DECODE` | on（NVIDIA）、off（HIP） | Qwen3.8-Flash-Next の decode: QSA 層の attention（1 トークンずつの経路と MTP の検証窓）で、セルのコピー + attn_decode をやめ、KV キャッシュから直接読み、1 ブロックで数ヘッドを処理する（窓は列をまとめて 1 回の起動、選択も 1 回、indexer キーは 2 回の起動）。結果は同じビット（`qsa_rows_parity`）。RTX 5090、1 層 2,051 セル: 1 トークン 22 → 18 us、4 列の窓 88 → 24 us、8 列 177 → 34 us。--bench の decode（ドラフターあり）126.9 / 128.9 → 131.0 / 131.3 tok/s（約 +2.6%、bench の揺れの範囲内）。`STRATA_Q35_ROWS_HPW`（1 ブロックのヘッド数: 1 / 2 / 3 / 4 / 6。既定は 1 行で 2、5 行まで 4、それ以上 6）は調整用。`0` で従来の起動 |
| `STRATA_GLM_WAIT_FETCH` | on（HIP）、off（NVIDIA） | MoE の層のディスク読み込みの待ちと、RAM 層の expert のコピーを 2 回ではなく 1 回の起動で行う（v1.3.42。処理は同じ）。`0` で 2 回の起動 |
| `STRATA_HIP_PATH` | `55`（1 + 2 + 4 + 16 + 32） | HIP ビルドの `qwen4exp` の decode（Qwen4-35B-A3B、Qwen3.8-Flash-Next）: AMD 専用経路の部品をビットマスクで選ぶ（v1.3.254）。どの部品も置き換える起動と同じビットを出す（トークンは同じ）。`1`: hyper-connection の silu + up の GEMV + mix を 1 回の起動で（1 トークンずつの経路と検証窓）。`2`: delta-net の core を 1 回の起動で（HIP での `STRATA_Q4X_GDN_FUSE` の既定）。`4`: hyper-connection の combine + norm を 1 ストリーム 1024 スレッドで。`16`: エキスパートが全部 VRAM にあるとき（CPU レーンなし）、共有エキスパートの gate/up を route の前に出し、SwiGLU を route の起動に入れる。`32`: RAM に置く PLE 表を GPU に登録せず `mlock` で固定（`STRATA_Q4X_PLE_RAM`）。AI PRO R9700、Qwen4-35B-A3B UD-Q4_K_XL、コード、drafter なし: `0` 84.2 → `7` 94.2 tok/s。ビット 32 で数秒の停止がなくなった（8 ラウンド: 中央値 84.2 [52.8〜94.2] → 93.6 [87.6〜95.6]）。`0`: v1.3.253 と同じ共通の起動。CUDA は変わらない |
| `STRATA_HIP_EXPERTS_LEGACY` | off | `1`: decode の expert を RDNA 版ではなく元のカーネルで計算する（gfx1100、v1.3.40 から gfx1201 も: AI PRO R9700 で gate/up と down が約 2 割速い。gfx1151 は IQ3_XXS の down 以外）。どちらでもビット一致 |
| `STRATA_HIP_GDN_SB` / `STRATA_HIP_GDN_CORE_SB` | オン（HIP） | HIP ビルド（v1.3.262、sh-Tx2Lym さんの #73）: delta-net の漸化式（プロンプトのスキャン / トークン経路の core）で、16 回の積ごとにスケジューリングの区切りを入れ、状態の列のアドレスを書き戻しの直前に計算し直す。gfx1201 ではループの中で状態が scratch に溢れていた（VGPR 256 + 1 レーン約 1.1 KB）。結果のビットは同じ。`0` で以前のまま。CUDA では読まない |
| `STRATA_HIP_OWN_GEMM` | on | HIP ビルド: プロンプト経路の行列積（FP16 / BF16 / F32 の重み x トークン、F32 で足す。全モデルの dense の射影、GLM の MLA のヘッドごとの積、DeepSeek V4 / V4.1 の indexer と Engram、Hy4、MMQ を使わないときの dense FFN）を、hipBLAS / rocBLAS / hipBLASLt ではなくエンジン自前のカーネルで計算する（issue #49: TheRock ROCm 7.14.1 で `hipblasGemmEx` -> `rocblas_gemm_ex` -> `hipblasLtMatmul` の中でアクセス違反）。RDNA3 / RDNA3.5（gfx11）と RDNA4（gfx12、`STRATA_HIP_GEMM_WMMA12` を参照）は WMMA、そのほかのカードは素の FMA カーネル。変わるのは足す順番だけ（ライブラリ経路との KL はぶれの範囲）。最初のプロンプトで `hip gemm: HIP0 (gfx1151) on the own GEMM ...` と出る。`0`: これまでどおり hipBLAS（`STRATA_HIPBLASLT_TUNING` もまた読む）。CUDA は変わらない |
| `STRATA_HIP_GEMM_WMMA12` | on | RDNA4（gfx1200 / gfx1201: RX 9060 / 9070、AI PRO R9700）で、自前 GEMM の 16 bit の積を WMMA のカーネルで計算する（#49、RX 9070 XT: `own_gemm_test --lib` 40 / 40、Ornith-1.5-122B の 5K / 19K / 77K の prompt が素のカーネルの 901 / 868 / 596 から 1,612 / 1,471 / 830 tok/s）。`0`: 素の FMA カーネル |
| `STRATA_HIP_EXPERTS` | auto | HIP ビルド: プロンプトで routed expert（MoE モデル）の積に使うカーネル。`auto`: まとめて読む最初のプロンプト（32 トークン以上）で、1 層の expert（VRAM にあるもの、1 個あたり 32〜128 行。まず 4 個で測り、MMQ が 5 ms 未満のときだけ 32 個で測り直すので、遅い MMQ を大きいサイズでは走らせない）を MMQ、自前の int8 GEMM（WMMA、RDNA3。RDNA4 では expert ごとに重みを 1 回だけ展開するカーネルを使い、`STRATA_PROMPT_OWN_ONCE=0` で切れる。RDNA4 では MMQ より速ければ選び、Qwen4 / Qwen3.8 の MoE では 1 個あたり 1,024 行で測り、MMQ の 1.25 倍までなら選ぶ（積のまわりでも速くなるため。最初のプロンプトが短くて測る行が足りないときは 1.6 倍まで））、FP16 経路（expert ごとに FP16 に 1 回展開して自前の FP16 GEMM）で 1 回ずつ測り、ほかの経路が 1.5 倍より速く、出力が MMQ と合う（相対 L2 が自前の GEMM は 0.02 未満、FP16 経路は 0.1 未満）ときだけ MMQ から切り替える。選んだカーネルが扱えない層は、信頼できるもう一方に回す（`own` のときは FP16 経路、`fp16` のときは測って合った場合だけ自前の GEMM）。どちらも扱えなければ MMQ。gate と up の型が違う層、EXL3、NVFP4 の expert の層は測らない（次の MoE 層で測る）。ログに `glm prefill: HIP0 expert kernels (layer ..): MMQ .. ms, own GEMM .. ms, FP16 .. ms -> ...` と出る。issue #49: Windows の RX 9060 XT（TheRock ROCm 7.14.1）で MMQ が FP16 の約 390 倍遅く（dense の層）、Qwen3.8-Flash-Next 16G64G のプロンプトが 9 tok/s だった。`mmq` / `own` / `fp16` は測らずにその経路に決める（どのカーネルが遅いかを切り分けるため）。`STRATA_PROMPT_MMQ` か `STRATA_PROMPT_OWN_TYPES` を設定したときも測らない。`STRATA_HIP_EXPERTS_CHECK_SCALE`（試験用）は測った MMQ の時間に掛ける倍率。CUDA は変わらない |
| `STRATA_HIP_GEMM_PORTABLE` | off | `1`: どのカードでも（gfx11 でも）自前 GEMM の素のカーネルを使う。gfx12 が既定で通る経路を比べるためのもの |
| `STRATA_GLM_PROMOTE_RATIO` / `_MARGIN` | 4 / 16（Qwen3.8: 2 / 8） | RAM 層のエキスパートの使用回数が「VRAM 側の ratio 倍 + margin」を超えたら入れ替える（2 / 4 は以前の、入れ替えの多い規則）。Qwen3.8-Flash-Next は早めに入れ替え、1 回のトークン境界で最大 16 個動かす（`STRATA_GLM_PROMOTE`、他は 8）。エキスパートが約 2 MB で、1 個のコピーが約 0.3 ms のため（v1.3.86。RTX 5090、ISTA IQ3_S: VRAM ヒット 60〜77% → 68〜89%、+12〜15%） |
| `STRATA_GLM_BG_SPLIT` | Qwen3.8 は 1、他は 0 | CPU の道が RAM 層のエキスパートの一部だけを受け持つときも、背景の入れ替えを動かす（0: 全部を受け持つときだけ。以前のまま）。Qwen3.8 で、VRAM の枠にエキスパートの半分以上が入るときは ratio 1 / margin 2 で入れ替える（RTX 5090、Swift 1.5 IQ2_XS 32 GB: VRAM ヒット 95.0 → 96.2%、176 → 182 tok/s）。枠が少ないときは 2 / 8 のまま |
| `STRATA_GLM_FETCH_COLS` / `STRATA_GLM_CPU_WAIT_COLS` | Qwen3.8 は 1、他は 0 | 先読みを確かめる窓で、CPU の答えを待つ処理とエキスパートを取ってくる処理を、列ごとではなく 1 回のカーネルで全部の列にする（計算は同じ） |
| `STRATA_GLM_GRAPH` / `STRATA_GLM_GRAPH_MOE` | 1 / 1（トークンのグラフ以降は HIP も。それまで HIP は 0） | `qwen4exp`（Qwen3.8-Flash-Next、Qwen4）の確かめる窓で、delta-net の層を CUDA / HIP の graph で流す（0: 1 つずつ起動。`_MOE=0`: MoE の振り分けは graph の外）。出力は同じ。1 トークンの起動回数 453 → 254（RTX 5090: 速さは変わらない。DGX Spark で PDL と合わせて: 43.4 → 47.1 tok/s。AI PRO R9700、Qwen4-35B-A3B、`STRATA_HIP_GRAPH` と合わせて、コード: MTP 101.5 → 105.8、n-gram 99.3 → 101.8 tok/s） |
| `STRATA_HIP_GRAPH` | オン | HIP ビルドの `qwen4exp` の decode（Qwen4-35B-A3B、Qwen3.8-Flash-Next）: 1 トークンずつの経路の層を HIP graph で流す。位置を引数に取らずホストの読み込みもない起動の並び（アテンション層の mixer と PLE 行の読み込み以外すべて）を 2 トークン目で記録し、以後は再生する。同じカーネルを同じ引数で起動するので、トークンは同じ。起動が減り、RDNA ではカーネル自体も速くなる。AI PRO R9700、Qwen4-35B-A3B UD-Q4_K_XL、交互 3 ラウンド（`STRATA_GLM_GRAPH` オン）、tok/s コード / 日本語: drafter なし 93.2 / 93.8 → 99.9 / 100.5、n-gram 93.9 / 93.7 → 99.7 / 99.8、MTP 101.1 / 92.0 → 106.0 / 96.9、DFlash 2 109.4 / 95.7 → 115.5 / 101.7。Qwen3.8-Flash-Next 16G64G（CPU レーンあり）50.1 → 53.2、MTP ありで 63.9 → 74.8。`0`: 1 つずつ起動。CUDA は変わらない |
| `STRATA_GLM_PDL` / `STRATA_GLM_PDL_PREFETCH` | 内蔵 GPU（sm_90 以上）と、外付けの sm_120 以上のカード（RTX 50）の Qwen3.8（v1.3.132）、Inkling 2（v1.3.192 から）、NemoChonk（v1.3.311 から）は有効。ほかの外付けのカードとモデルは無効 / 1 | programmatic dependent launch: 前のカーネルが終わりかけたところで次を始める（DGX Spark、Qwen3.8 16G64G: MTP なし 25.0 → 30.7 tok/s、MTP あり 43.4 → 46.5。RTX 5090、Qwen3.8 UD 3.1、4K + 512: MTP なし 128.0 → 137.8、MTP あり 178.6 → 184.7。Inkling 2 Mini UD-Q4_K_XL、短い文脈、token の graph あり: 150.2 → 162.8。GLM-5.3 / V4 / V4.1 は RTX 5090 で速くならなかったので無効のまま）。`_PREFETCH`: GEMV が重みの行を早めに L2 へ読む（0: 読まない。2: PDL なしでも読む） |
| `STRATA_GLM_UMA` / `STRATA_GLM_UMA_HEADROOM_GB` | 1 / 8（CUDA） | 内蔵 GPU（DGX Spark）は共有メモリから層の大きさを決め、`_HEADROOM_GB` を空けておく（0: 外付けのカードと同じ決め方。比べる用） |
| `STRATA_GLM_UMA_SHARE` / `STRATA_GLM_UMA_OTHERS_GB` | 0 / 16 | 内蔵 GPU で、ほかのプロセスが共有メモリを `_OTHERS_GB` より多く使っていて、そのせいでエキスパートが入りきらないときは、読み込みの段階で止まり、メモリを多く使っているプロセスの名前を出す（エンジンを 2 つ動かしたままにして、DGX Spark のメモリが尽きたため）。`STRATA_GLM_UMA_SHARE=1` で、止めずに動かす。ほかに何も動いていないときに、機械より大きいモデルを動かす場合は止めない |
| `STRATA_GLM_UMA_DIRECT` | 0 | 内蔵 GPU で、RAM 層のエキスパートを VRAM の枠に写さず、その場で読む。既定は無効: 入れ替えが止まり、ヒット率が低いままになる（DGX Spark、Qwen3.8 16G64G 32 GB: 写す方式 45.8、その場で読む方式 34.9 tok/s） |
| `STRATA_GLM_DISK_BUFFERED` | 0 | （試験用）SSD からのエキスパートの読み込みを、O_DIRECT ではなくページキャッシュ経由にする |
| `STRATA_GLM_BG_PACE_KB` | 1024。CUDA の Qwen3.8 は 512 | tier の入れ替えのコピー（prompt の後の補充、入れ替え）を、token の境目でまとめて出さず、MoE 層ごとに最大この KB ずつ、次の層の mixer の間に流す（v1.3.28）。まとめて出すと、次の token の host-mapped の読みがコピーの終わりまで待たされていた（8K prompt の後、約 10 token が 35〜39 ms）。CUDA の Qwen3.8（エキスパート約 2 MB）は v1.3.132 から 512：1 MiB ずつでも次の層のルートの書き込みが待たされていた（RTX 5090、UD-IQ3_XXS: 110 → 118 tok/s）。GLM-5.3 / V4 / V4.1（エキスパート 7〜8 MB）は 1024 のまま（512 は速くならず、減衰カウントの効果を消した）。`0`: 従来どおり境目で |
| `STRATA_GLM_BG_DECAY` / `STRATA_GLM_BG_DECAY_N` / `STRATA_GLM_BG_DECAY_MARGIN` | Qwen3.8、GLM-5.3、DeepSeek V4 / V4.1、Hy4 の CUDA は 0.995 / 8 / 2（HIP は Qwen3.8 だけ）。ほかは 0 | バックグラウンドの tier の入れ替え（v1.3.132）で、エキスパートの順位を、半分にしていく整数のカウントではなく、token の境目ごとにこの割合で減っていくルートのカウント（約 200 token 分の記憶）で決めます。RAM 層のエキスパートのカウントが、その層で VRAM にいる一番冷たいものを `_MARGIN` 上回ったら入れ替え、1 回の境目で最大 `_N` 個。重みを動かすだけなので答えは同じです（決定論モードの md5 は変わりません）。RTX 5090、4K + 512、iGPU なし：Qwen3.8 UD 3.1 UD-IQ3_XXS 128.5 -> 136.1 tok/s（MTP 185.5 -> 196.6）、DeepSeek V4 0731 UD-Q2_K_XL 53.7 -> 58.2、GLM-5.3 Maya-S-v2 IQ2_XXS 43.8 -> 46.0、V4.1 Compact JA256 47.3 -> 49.0、Hy4（mix459 + 512、RAM 層 60 GB）自前 32G96G 46.8 -> 50.8、Maya-XS IQ2_XXS 57.1 -> 59.9（40 GB: 47.9 -> 52.7、56.9 -> 59.6）。`0`：以前のカウントと `STRATA_GLM_PROMOTE_RATIO` / `_MARGIN` |
| `STRATA_GLM_BG_LANE` | GLM-5.3、DeepSeek V4 / V4.1 の CUDA は `512:128:1`。ほかは off | `<レーンのエキスパート 1 個あたり KiB>:<引く KiB>[:<種類>[:<最大 KiB>]]`。CPU レーンが route の RAM 層のエキスパートを ne 個受け持つとき、サービススレッドが待ちのある tier のコピー（種類 1 = 昇格、2 = 降格、3 = 両方）を ne × KiB − 引く KiB だけ、2 本目の copy stream ですぐ流す。CPU が計算している間、リンクは空いていた（V4 0731 の nsys：1 層あたり約 215 µs、96% 空き）ので、その間に渡り、GPU が答えを読む前に終わる。重みを動かすだけで答えは変わらない（決定論 md5、移動ありの厳密レーンの md5 とも同じ）。RTX 5090 + Gen4 x4、4K + 512、iGPU なし：V4 0731 UD-Q2_K_XL 58.3 → 60.7 tok/s、GLM-5.3 Maya-S-v2 IQ2_XXS 46.8 → 49.1、V4.1 Compact JA256 50.0 → 52.2（5 組の計測で +4〜8%）。Qwen3.8 には使わない（レーンの 1 個が約 30 µs で空きが無く −7.5%）。`0`：off |
| `STRATA_Q4X_GRAPH_PDL` | 外付けの CUDA カードは有効。内蔵 GPU と HIP は無効 | Qwen3.8 の検証窓の層ごとの graph（`STRATA_GLM_GRAPH`）を、PDL が有効なとき PDL の辺つきで capture します（ドライバが断ったら辺なしで取り直し）。RTX 5090 + MTP：同じ token、同じ速さ（190.1 / 190.0 tok/s）。`0`：辺なし（v1.3.132 より前と同じ） |
| `STRATA_Q4X_GDN_MID` / `STRATA_Q4X_GDN_MID_PF` | 1 / 0（CUDA の sm_90 以上。HIP は使いません） | Qwen3.8 のデコード：delta-net の層の alpha / beta、conv + SiLU、再帰を、qkv / z の GEMV の後の 1 回の起動で計算します。同じ計算を同じ順で行うので、同じビットです（`gdn_core_parity`）。`_PF=1`：再帰の間に `ssm_out` の重みを L2 へ読みます（既定は無効。UD 3.1 で無効 122.7 tok/s、有効 120.5。状態の読み出しとぶつかります）。`STRATA_Q4X_GDN_MID=0`：別々の起動 |
| `STRATA_GLM_ZERO_COPY` | オン | copy engine を使わない token の境目（v1.3.21）: 表の更新・埋め込み行（`token_embd` の pinned コピー、Q8_0 / Q5_K）・トークンを、カーネルが host-mapped で直接読み書きする。`0`: 従来どおり memcpy |
| `STRATA_GLM_GAP_PROF` | オフ | `1`: 答えごとに `glm gap prof` の行を出す。トークンとトークンの間の時間の内訳（host 側のラップと、timing event で測った GPU の空き） |
| `STRATA_GLM_TAIL_SKIP` / `_W` | オフ | ルートの r 位より下（または確率の割合が閾値より下）で VRAM にないエキスパートを計算しない。CPU レーンが遅い環境で速くなるが、答えが変わる（KL 0.01〜0.02 程度） |
| `STRATA_GLM_ROUTE_AFFINITY` | オフ | `<a>`: VRAM にあるエキスパートの選択スコアに +a する（重みはルーターの値のまま）。僅差なら GPU にあるエキスパートが選ばれる（Maya #252 から。v1.3.36）。答えが変わる。GLM-5.3-Flash Maya-S-v2、RTX 5090 で `0.04` が 1 トークン 14.1 ms（既定 15.4、−9%）、VRAM のヒット 56 → 69%、nll 1.631（既定 1.635、既定のロジットに対する KL 0.043）。`0.08` は −13% だが nll が悪化し始める（1.641〜1.651）。hash ルーティングの層は対象外 |
| `STRATA_GLM_ROUTE_AFFINITY_RAM` | オフ | `<a>`: RAM 層のエキスパートにも同じく +a（VRAM にあるものは大きい方）。SSD の層がある構成で、SSD にしかないエキスパートを避ける（v1.3.37 で計測）。DeepSeek V4.1 の tail skip 設定、8 本の評価用シーケンスで、`0.08` が 1 トークン −8〜12%（SSD の読み −22%）、KL 0.2406 → 0.2438、ppl 9.76 → 9.81。`0.16` は −12〜20%、KL 0.2501 / ppl 9.89 |
| `STRATA_GLM_ROUTE_PROF` | オフ | `1`: route kernel が 43,000 ルートごとに段ごとの SM サイクルを出力する（診断用。AMD は検証の窓の分を終了時に 1 回） |
| `STRATA_GLM_TAIL_SKIP_DISK` | オフ | `1`: 上の省略を、SSD にしかないエキスパートだけに限る（v1.3.29）。`STRATA_GLM_TAIL_SKIP=3` と合わせて DeepSeek V4.1 の速度設定: 1 トークン 56.6 → 34.2 ms、KL 0.229 → 0.240。`=4`（5〜6 位だけ）なら、AI PRO R9700 + レーンの UD-IQ2_XXS で 1 トークン 48.5〜53.4 → 39.8 ms、KL +0.007（`=3` は 38.6 ms、+0.020。2026-10-27）で、こちらの方が釣り合いが良い。全エキスパートが VRAM + RAM に載るなら何も変わらない |
| `STRATA_GLM_RAM_FILL` | `STRATA_GLM_TAIL_SKIP_DISK=1` のとき 2、それ以外は 0 | トークンごとに、SSD にしかないエキスパートのうちルートに選ばれた回数が多いものを、この数まで背景で RAM 層に読む（issue #8: SSD 限定の省略は、飛ばしたエキスパートを計算しないので読まれることがなく、ずっと SSD に残って飛ばされ続けていた。会話を通して 1 トークン 16〜25 個）。RAM 層のより使われないエキスパートより回数が `STRATA_GLM_RAM_FILL_MARGIN`（4）以上多いときは、その場所に読む。`0`: オフ。エンジンのログに回数が出る（`glm fast tail skip ... RAM fill`） |
| `STRATA_GLM_DEFER` | オフ | expert deferral: 層の MoE のうち CPU レーン側の分を層の終わりで待たず、次の層の attention の後に（元の層の重みで）residual に足す。GPU がレーンを待たなくなる: RTX 5090 + Radeon 8060S で単発 1 トークン 10.9 → 9.5 ms、2 トークンの検証窓 14.4 → 13.1、tok/s +12〜15%。答えの変化は tail skip より大きい（Q8_0 参照に対する KL 0.08、オフなら 0.012。swe-bench L7 16 問 × 3: 107.2 tok/s、resolved 16 問中 13。オフなら 100.9、14）。層分割でも各 part の中で遅らせる（part の最後の層は自分の分を待つ）。AI PRO R9700 で iGPU レーンなし（v1.3.41、DeepSeek V4）: 1 トークンずつ 46.1〜46.5 → 53.0〜53.2 tok/s、CUDA 版の基準に対する KL 0.059（オフなら 0.0057。1 位のトークンの一致はオフの 97% に対して 90%） |
| `STRATA_DS4_IDX`, `STRATA_DS4_ATTN` | 0 | `1`: lightning indexer / prompt の attention を tensor core 版ではなく従来の FP32 カーネルで計算する（A/B 確認用）。v1.3.149 から DeepSeek V4.1 の 32 ヘッドの indexer も tensor core で計算する（CUDA sm_80 以上：生成・確認ウィンドウ・prompt、HIP gfx11 / gfx12：生成。HIP の prompt は以前から WMMA）。変わるのは和の順序だけ（トークン経路に対する KL は FP32 カーネルと同じで、実行ごとのぶれの範囲）。RTX 5090 + 123 GB、iGPU なし、V4.1 Compact JA256、v1.3.148 との中央値：prompt 32K / 64K / 128K が 1,488 / 2,127 / 2,564 → 1,549 / 2,425 / 3,252 tok/s（+4% / +14% / +27%。128K の prompt の indexer の GPU 時間 11.3 → 1.2 秒）、その後の生成 63.6 / 63.8 / 61.3 → 64.9 / 65.8 / 62.3 tok/s（+2.0% / +3.2% / +1.7%）。128K 行で 1 回 123 → 23 µs。`1` で以前と完全に同じ出力 |
| `STRATA_DS4_PATTN` | 0 | `1`: prompt の attention を、1 ブロック 32 ヘッドではなく 16 ヘッドの tensor core 版（attend_batch_mma_kernel）で計算する（v1.3.151。CUDA sm_80 以上で 1 ブロック 90 KB の共有メモリが取れる GPU：キーのタイルを 32 ヘッドで 1 回だけ cp.async で集め、前のタイルの計算と重ねる。softmax はレジスタの中）。出力はビット単位で同じ。RTX 5090、2,048 トークン × 640 キーの 1 回 3.38 → 2.27 ms。V4.1 JA256 の prompt 32K / 64K / 128K で +4.3% / +2.2% / +2.7%、V4 0731 の 128K で +4.2%（A/B 確認用） |
| `STRATA_DSA_TOPK_MB` | 1 | DeepSeek V4 / V4.1 の生成と確認ウィンドウで、indexer の top-k の選択（と V4.1 の候補ブロック）を、選ぶ元が 12,288 行以上のとき複数の GPU ブロックで行う（選ぶ数が 1,024 を超えるときは大きさによらず）。選ばれる行も順番も同じで、答えは変わらない。RTX 5090 で 32K 行 20.6 → 11.2 µs、128K 行 49.5 → 11.3 µs、V4.1 の 2,048 個の候補ブロックは 95〜137 → 13〜34 µs。Radeon 8060S で 32K 行 25.2 → 10.6 µs。エンジンの中（RTX 5090、128K の prompt）では、1 トークンあたりの選択の時間が V4 0731 で 0.49 → 0.32 ms（生成は誤差の範囲で 70.8 / 70.6 tok/s）、V4.1 JA256 で 0.48 → 0.14 ms（60.5 → 61.8 tok/s。64K は 63.3 → 64.4）。`0`：常に 1 ブロック。`N`（2 以上）：N 行から。`STRATA_DSA_TOPK_MB_SLICE`（1 ブロックあたりの行数、1024）は調整用 |
| `STRATA_Q35_ATTN` | 0 | `1`：Ornith（qwen35moe）の生成 / 確認ウィンドウの attention を従来のカーネル（v1.3.64）に戻す。0：分割カーネル（v1.3.65）。8 キー分を 1 回のシャッフルで合計し、softmax は 32 キーのタイルごと、K / V は共有メモリ経由。115K の位置で 1 層 1 トークン 1.09 → 0.57 ms、3 行のウィンドウ 3.29 → 1.39 ms。`STRATA_Q35_ATTN_PW`（warp あたりの query-head の組、2）と `STRATA_Q35_ATTN_CHUNK` / `_CHUNK_MIN`（ブロックあたりのキー数。既定は文脈の約 1/128、最小 64）は調整用 |
| `STRATA_PREFILL_Q8D` | 1 | NVIDIA、Qwen4-35B-A3B と qwen35 系：プロンプトの Q8_0 の行列の積（mixer の射影、hyper-connection の down / up）を、テンソルコアの int8 で計算する（ブロックの係数は FP32）。`0`：FP16 に戻して cuBLAS で掛ける |
| `STRATA_PREFILL_Q8D_REQ` | 1 | `STRATA_PREFILL_Q8D` がオンのとき、1 サブバッチより長い `qwen4exp` のプロンプト：mixer の Q4〜Q6 / IQ4 の行列も、展開して 32 値ごとの係数つき int8 に丸め、1 層に 1 回だけ用意して使う。`0`：FP16 と cuBLAS |
| `STRATA_PREFILL_ROUTER_F32` | 0 | `1`：Qwen4 のプロンプトの router を従来の FP32 カーネルに戻す。0：FP16 の積、FP32 の合計 |
| `STRATA_HIP_ROUTE_WAVE=0` | オン（AMD） | AMD でのプロンプト: 各行のエキスパートの選択を、1 行につき 1 ウェーブで行う（R9700、30K 行、256 エキスパートで 1 層 5.2 → 0.19 ms）。`0`: 1 行に 8 ウェーブを使うカーネル。選ぶエキスパートと重みはどちらも同じ |
| `STRATA_PREFILL_XQ_ONCE` | 1 | NVIDIA、qwen35 系：エキスパートの入力の量子化を 1 層に 1 回にし、行番号で読む。`0`：エキスパートの組ごとに行を写す（値は同じで遅い。`STRATA_PREFILL_WIDE` もオフになる） |
| `STRATA_PREFILL_WIDE` | 1 | NVIDIA、qwen35 系、CPU で動くエキスパートがないとき：エキスパートの出力を FP16 の行で 4 倍長い窓に置き、足し込みの回数を減らす。`0`：FP32 の行 |
| `STRATA_Q35_PATTN` | 0（AMD は 2） | `2`：KV ヘッドあたりの query が 16 ヘッド未満のモデルにも行列命令のカーネルを使う（Radeon AI PRO R9700 の MiniCPM-o 5.5 で 31K のプロンプトが 21.4 → 7.8 秒）。`1`：Ornith（qwen35moe）のプロンプトの attention を従来の FP32 カーネル（v1.3.66）に戻す。0：テンソルコア（rocWMMA / CUDA の WMMA。FP16 の入力、FP32 の合計。v1.3.67）。114K の位置での 1,024 トークンのサブバッチが 1 層 918 → 156 ms、115K のプロンプトが 685 → 154 秒。24K の文脈の後の KL は FP32 カーネルに対して 0.0054（FP32 同士の 2 回で 0.0064） |
| `STRATA_PROMPT_FA_OLD` | 0 | `1`: prompt の attention を以前のカーネルに戻す（Laguna は CUDA コアのカーネル、qwen35 系 （Ornith-35B / 122B、Qwen3.5-122B、Qwen3.8-27B）は WMMA / FP32 のカーネル。以前と完全に同じ結果）。0: これらを 1 つの tensor core カーネルで計算する（CUDA sm_80 以上、FP16 のキャッシュ。HIP と q4_0 / q8_0 の KV キャッシュは以前のカーネルのまま）：mma.sync、softmax はレジスタの中、キーを 1 回だけ読む（WMMA 版は 2 回）、window 層のリングはそのまま読む。q と P は FP16、合計は FP32 で、和の順序が変わる：32K の文脈の後の llama.cpp に対する KL は Laguna 0.0246 → 0.0248、トークン経路に対する KL は Ornith-35B 0.0105 → 0.0088、Qwen3.8-27B 0.0039 → 0.0030、Ornith-122B 0.0040 → 0.0044。RTX 5090 + 123 GB、iGPU なし、prompt 60K / 125K の tok/s：Laguna-S-2.1 UD-IQ4_XS 530 / 259 → 4,108 / 3,403、Ornith-1.5-35B-A3B Q4_K_M 1,907 / 911 → 8,281 / 6,043、Qwen3.8-27B UD-Q4_K_XL 1,893 / 1,262 → 2,667 / 2,131、Ornith-1.5-122B 24G64G 2,198 / 1,492 → 2,927 / 2,356。生成の速さは同じ（出力の文が同じとき） |
| `STRATA_AMD_PATTN` | 1 | AMD: Gemma 4、Muse-Glimmer / Laguna、NemoChonk、Cascade 3、Inkling 2 Mini、dense の qwen35（Qwen3.8-27B）のプロンプトの attention を、GPU の行列命令を使う 1 つの kernel で計算する（rocWMMA。FP16 の積を F32 で足し、キーを読むのは 1 回。KV キャッシュは FP16 と int8）。Radeon AI PRO R9700 で Gemma 4 26B-A4B の 30K トークンが 103.5 → 6.4 秒、Inkling 2 Mini の 37K が 43.9 → 17.2 秒、Muse-Glimmer の 32K が 53.5 → 26.4 秒。`0`: それまでの kernel |
| `STRATA_PROMPT_MMQ` | 0 | `1`: prompt のエキスパートを、どの重みの型でも llama.cpp の MMQ カーネルで計算する（v1.3.160 と完全に同じ結果）。0: RTX 5090 クラスの GPU（sm_120）では、IQ2_XXS、IQ2_XS、IQ3_XXS、IQ2_S、IQ1_S、IQ4_NL、Q2_0、IQ4_XS、Q4_K、Q5_K、Q6_K のエキスパートの積を Abyss 自前の int8 tensor core カーネルで計算する（mma.sync、gate/up の書き戻しで SwiGLU、活性の丸めは MMQ と同じ）。足す順番が変わる：token 経路に対する KL は GLM-5.3-Flash 0.0200 → 0.0205、V4 0731 0.0053 → 0.0055、V4.1 0.0082 → 0.0071、Qwen3.8 0.0237 → 0.0243（回ごとのぶれ 0.001）。prompt は GLM / V4 で 4K〜128K が +0.1〜1.8%、V4.1 は 32K で最大 +10%。dense（qwen35）の層（FFN とその隣の射影）は、Q6_K を除く同じ型と Q4_0 を自前で計算する（Qwen3.8-27B UD-IQ2_XXS / UD-IQ3_XXS で +2〜8%、UD-Q4_K_XL で +0.9〜2.5%、L-Q4_0 で +6〜12%。Ornith-35B は +0.6〜3.2%、Ornith-122B は同じ速さ。dense の Q6_K は MMQ より遅いので MMQ のまま）。ほかの GPU、ほかの型（MXFP4、NVFP4、IQ3_S、Q3_K、Q2_K、Q4_1、Q5_0、Q8_0）、HIP は MMQ のまま。 |
| `STRATA_PROMPT_OWN_TYPES` | 未設定 | 自前の prompt カーネルに渡す重みの型を、上の既定の一覧の代わりに指定する。`all`（読める型すべて：MMQ が読む型全部と IQ1_M。Q8_0、dense の Q6_K、MXFP4、NVFP4 は MMQ より遅い。IQ3_S、Q3_K、Q2_K、Q4_1、Q5_0 はモデルでは未計測）か、GGUF の型番号をカンマ区切りで（例 `16,18`）。sm_120 以外の GPU、HIP（gfx11 / gfx12 の WMMA。今は MMQ より遅い）でも有効になる。`STRATA_PROMPT_MMQ=1` の方が優先。 |
| `STRATA_Q35D_MMQ` | on | Qwen3.8-27B（dense の qwen35）のプロンプト: dense FFN の積を量子化したままの重みで MMQ で計算する（4K プロンプトで FFN 1,187 → 563 ms）。`0`: FP16 に展開して cuBLAS。HIP で未設定のときは、最初のプロンプトで 1 層の gate の積を両方で計り、MMQ が 1.5 倍より遅いか、より正確な FP16 が MMQ より遅くなければ MMQ をやめる（R9700 の Muse-Glimmer Q4_K_XL で KL 0.0029 → 0.0003）（ログに `the dense FFN's MMQ is slow on this GPU / driver` の行。#49: Windows の RX 9060 XT では MMQ で SenseNova-Loop-9B のプロンプトが 3 tok/s、Radeon 8060S は MMQ のまま 575 tok/s、FP16 だと 141）。`1` は確認なしで MMQ を使う。`STRATA_Q35D_MMQ_CHECK_SCALE`（テスト用）は計った MMQ の時間を何倍かにする。`STRATA_Q35D_MMQ_ROWS`（1 回に通すトークン数、2048: 約 330 MB）は調整用 |
| `STRATA_Q35D_SPLIT` | オン | 約 24 GB 未満の GPU の Qwen3.8-27B（v1.3.140）: 各層の FFN の先頭の行を VRAM に置き、GPU と CPU が自分の行を並行して計算する。`0`: 行ではなく層まるごとを CPU に置く（A/B 用: 16 GB・下書きなしで 42.2 に対し 22.2 tok/s） |
| `STRATA_GLM_PREFILL_PROF` | オフ | `1`: プロンプトのたびに `glm prefill: N tokens so far, GPU stages X ms a token ... | host waits on disk .., plan .. ms a token` の行をログに出す（プロンプト経路の段階別の時間）。`--bench` のレポートにも載る（#43） |
| `STRATA_GLM_Q35_PROJ_MMQ` | オフ | `1`: qwen35moe（Ornith、Qwen3.5-122B、Ornith-35B、Laguna）のプロンプトの mixer の射影（GDN の qkv / z / ssm_out、attention の q / k / v / out）を、展開 + hipBLAS / cuBLAS の代わりに量子化したままの重みで MMQ に通す（バッファ 18 MB。RTX 5090 で 0.076 → 0.057 ms/トークン）。足す順序が変わるので出力が既定と数トークン目から分かれる。そのため既定はオフ |
| `STRATA_GLM_MMQ_GLU` | オン | prompt の expert の gate/up の積で SwiGLU まで済ませる（NVIDIA Turing 以降）。`0` で別カーネル（以前のビルドとビット一致） |
| `STRATA_GLM_CPU_MT` | オン | 複数トークンが同じ expert を使うとき（prompt、検証窓）、CPU は重みの行を 1 回だけ展開する。ggml の内積とビット一致（IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS は `STRATA_GLM_CPU_1T` の CPU で格子をレジスタの中で引く。v1.3.41）。`0` で無効 |
| `STRATA_GLM_CPU_1T` | オン | CPU レーンの 1 トークン用の行を軽くする（ggml の内積とビット一致）。VNNI と VBMI のある AVX-512 の CPU（Zen 4 / Ice Lake 以降）では、IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS の格子をレジスタの中で引く（v1.3.41。Ryzen AI Max+ 395 の 16 スレッドで DeepSeek V4 のエキスパート 1 個が 109 → 90 µs、内蔵 GPU なしの生成が +3〜9%。`STRATA_NO_IQ512_VBMI=1` でこれだけ無効）。それ以外の CPU では AVX2 の IQ3_S / IQ3_XXS。`0` で無効 |
| `STRATA_CPU_GGML` | オフ（自前の内積に SIMD 版がない aarch64 で、ggml 入りのビルドならオン） | `1` で、CPU のエキスパートが内積と活性の量子化に以前の ggml-cpu を使う（`STRATA_GGML=ON` でビルドしたときだけ）。`0` で aarch64 でも自前のものを使う。自前の内積は同じビットを出す（own_dot_test が全型を ggml-cpu と照合） |
| `STRATA_GGML_BUILD` | 未設定（Linux x86-64 は ggml なし、Windows・aarch64・HIP は ggml あり） | ビルド時に `./abyss.sh build` / setup が読む。`off` で `-DSTRATA_GGML=OFF`（自前の CPU の内積と GGUF の型表、ggml のライブラリなし。Windows・aarch64・HIP では beta なので報告歓迎）、`on` で ggml のライブラリを使う。GPU のプロンプトの MMQ は、まだ llama.cpp のソースから作る |
| `STRATA_GLM_VRAM_EVICT` | NVIDIA の GLM-5.x と DeepSeek V4 / V4.1（v1.3.311）、Xing4.1（v1.3.317）は `lru`、ほかは `counts` | VRAM 層の枠が要るときに、どの expert を追い出すか。`lru`: 最も長く使われていないもの、`counts`: 古い分を減らしながら数えた使用回数が最も少ないもの。RTX 5090、v1.3.310 で `lru` だけを変えた 1 トークンの時間: DeepSeek V4.1 1214 UD-IQ1_M（DSpark あり）19.5 → 16.5 ms（VRAM にある割合 72 → 79%）、V4 0731 UD-Q2_K_XL 19.7 → 17.6、GLM-5.3 32G96G 22.9 → 20.8。Qwen3.8-Flash-Next、NemoChonk、Hy4.1 はどちらでも同じ |
| `STRATA_GLM_DISK_READERS` | オフ | prompt 処理で SSD 上の expert をこの数のスレッドで読む（DRAM なしの NVMe 向け。環境ごとに測ること。DeepSeek V4.1 は `8` で 1K トークンの prompt が 33 → 27 秒） |
| `STRATA_GLM_DISK_PAR` | オフ | `1`: 答えている最中、トークンが VRAM と RAM で見つけられなかったエキスパートを、専用のスレッドで SSD から読む。スレッドはエキスパート 1 個の片の数だけ（3 部 × `STRATA_GLM_READ_CHUNKS`（8）＝ 24。呼び出したスレッドを含む）で、1 個の片を全部同時に読む（今は 9 スレッドで約 3 巡）。`<n>`（2〜64）でスレッド数を指定。変わるのは読む順だけで、答えは同じ。スレッドは読みの中で待ち、読みと読みの間は `STRATA_GLM_DISK_PAR_SPIN_US`（50）µs 回ってから眠る。`STRATA_GLM_TIMING=1` のとき、オンでもオフでもディスク読みの統計（待っている間の速さ、エキスパート 1 個の待ちの平均 / p50 / p90 / p99）を出すので、比べるのに使える。まだ測っていない（fio、6.7 GB/s の NVMe：424 KB の読みを 9 本同時で 4.64 GB/s、24 本同時で 5.10 GB/s） |
| `STRATA_GLM_MIRROR` | オフ | `<フォルダ>[:<フォルダ>...]`: 別の SSD に置いたモデルのシャードの写し（同じ名前）。エキスパートを読むたびに、早く終わりそうな方の SSD から読む（答えている最中と起動時の読み込みの両方）。DeepSeek V4.1 UD-IQ2_XXS、AI PRO R9700、2 枚目は USB4: SSD 待ち −20%、32 GB + 64 GB で +21%（v1.3.77、[SSD2](SSD2.ja.md)）。Linux のみ |
| `STRATA_GLM_DISK_LANE` | オフ | `1`: SSD から RAM に読んだエキスパートを、VRAM に送らずその場で CPU / iGPU レーンが計算する（v1.3.29。V4.1 の Q2_K/Q3_K エキスパートで −5%、小さい Q2 では効果なし） |
| `STRATA_DS41_ENGRAM_CACHE_MB` / `_THREADS` | 256 / 15 | DeepSeek V4.1: Engram の行キャッシュと、行を読むスレッド数（v1.3.29） |
| `STRATA_DS41_ENGRAM_ASYNC` | オン | DeepSeek V4.1: トークンの Engram 48 行を、層 0 の計算中に裏のスレッドが読み、層 1 / 14 が GPU 上で到着を待つ（v1.3.36。1 トークン −0.5 ms、出力は同じ）。`0`: トークンの前に読む |
| `STRATA_DS41_ENGRAM_WINDOW_ASYNC` | オン | DeepSeek V4.1: 検証窓の Engram 行も同じように裏で読み、各表を最初に使う層が GPU 上で到着を待つ（v1.3.117。RTX 5090 で窓の Engram の待ち 0.39 → 0 ms、出力は同じ）。`0`: 窓の前に読む |
| `STRATA_DS41_ENGRAM_PREFETCH` | 8 | DeepSeek V4.1: prompt の chunk の hash の直後に、その Engram 行を行キャッシュへ読むスレッド数（v1.3.36。1K トークンの prompt で Engram 1.7〜1.9 → 0.6 秒、prompt 全体 −6〜7%）。`0`: オフ |
| `STRATA_DS41_ENGRAM_STORE`, `STRATA_DS41_ENGRAM_STORE_THREADS` | 1, 64 | DeepSeek V4.1: prompt の chunk の Engram 行を、行番号が決まった直後から専用のスレッド（64）で chunk ごとの行ストアへ、2 つの Engram 層が使う順に読む。続けて次の chunk の分も読む（v1.3.151。以前は層が 256 トークンのブロックごとに大半の行を読み、その間 GPU が待っていた。128K の prompt で 11.4 秒）。読む行も出力も同じ。RAM: 2 chunk 分の生の行（32K トークンの chunk で約 0.45 GB）。RTX 5090 + 123 GB、iGPU なし、V4.1 JA256、STRATA_DS4_PATTN のカーネル込み、v1.3.150 との中央値：prompt 32K / 64K / 128K が 1,508 / 2,296 / 3,304 → 2,590 / 3,535 / 4,265 tok/s（+72% / +54% / +29%）、生成は変わらない。`STRATA_DS41_ENGRAM_STORE=0`: 以前の行キャッシュへの先読み（STRATA_DS41_ENGRAM_PREFETCH）とブロックごとの読み |
| `STRATA_DS41_ENGRAM_AHEAD` | オン | DeepSeek V4.1: 先読みスレッドが、今の chunk の後に次の prompt の chunk の Engram 行も読みます（JA256 4K で 2 つ目の chunk の層 1 が 425 → 74 ms。出力は同じ。v1.3.144）。`0`: 各 chunk の行だけ |
| `STRATA_DS41_ENGRAM_KEEPAWAKE` | 1000 | DeepSeek V4.1、Linux: 生成のトークンが来ている間、1 本のスレッドが 1 つ目の Engram 表の 4 KiB をこの間隔（us）ごとに O_DIRECT で読み、トークンとトークンの行の読みの間（約 15 ms）に SSD が遅い状態へ落ちないようにする（NVMe は 20 ms 休むと 4 KiB の読みが 3〜4 倍遅い：p50 140 → 440 us）。最後のトークンから 200 ms で止まる。RTX 5090 + Lexar NM790、V4.1 JA256、p4k + 512 トークン：1 つ目の表の行を待つ時間 836〜1,038 → 616〜807 us/トークン（平均）、生成の中央値 64.0 → 65.4 tok/s（+2%）。読む行も出力も同じ。生成中に約 4 MB/s の読みが増える。`0`: オフ |
| `STRATA_DS41_ENGRAM_DIRECT` | オフ | DeepSeek V4.1、Linux: Engram の行を O_DIRECT で読む（行のまわりの 4 KB ブロックをスレッドごとの揃えたバッファーへ）。100 GB を超える表がページキャッシュを通らず、dense tier が mapping から読む行を追い出さない。O_DIRECT で開けない・読めないときは今までの pread に戻る。読めなかった・短く終わった最初の 1 回だけ `deepseek41: Engram table <k>: an O_DIRECT read at byte <n> failed (<errno か読めたバイト数>) - falling back to the buffered read` をプロセスで 1 度出し、`deepseek41 Engram` の統計行（`STRATA_GLM_TIMING=1`、終了時）にその回数（`O_DIRECT, <n> reads fell back to buffered`）が出るので、「オンだが速くならない」と「オンだが pread に戻っている」を見分けられる。RX 9070 XT 16 GB、RAM 62 GB、1214 UD-IQ2_XXS、DENSE_TIER 1 で 200K の prompt 1,389 → 1,694 tok/s、出力は同じ（#80、#82） |
| `STRATA_HY4_ENGRAM_DIRECT` | オフ | Hy4、Linux: Engram の表（約 63 GB から 96 バイトの行をランダムに読む）を O_DIRECT で読む。`STRATA_DS41_ENGRAM_DIRECT` と同じ読み方（dense tier が読むページをページキャッシュに残す）。O_DIRECT で開けない・読めない・短く終わったときは今までの pread に戻り、最初の 1 回だけ `hy4: Engram table 0: an O_DIRECT read ... - falling back to the buffered read` を出し、回数は `hy4 engram reads` の行（`STRATA_GLM_TIMING=1`、終了時）に出る。出力はオン・オフで同じ（#82 の続き） |
| `STRATA_DS4_SPEC` | 1（オン） | prompt と応答から作る投機デコード。1 回に試す候補トークン数（1〜3。実測では 1 が最速）。`0` でオフ |
| `STRATA_DS4_SPEC_GATE` | オン | リクエストの採用率が検証窓の分に見合わない間は候補を出さない。`0`: 常に出す |
| `STRATA_DS4_SPEC_ADAPT` | DeepSeek V4 0731、V4.1 1017、llm-jp-4.2-8b と、v1.3.310 から NVIDIA では下書き役なしの Muse-Glimmer・Qwen3.8-Flash-Next でもオン（`STRATA_GLM_WINDOW` をオンにした GLM-5.3-Flash も）、ほかのモデルではオフ | ドラフトモデルなしで、1 回の窓に最大 5 個の n-gram の下書きを出す。各位置は当たる割合が保たれている間だけ使い、幅は `STRATA_DS4_SPEC_COST` で決める（v1.3.145。DSpark の生成の繰り返しの部分だけ）。1 回の窓に 1 トークンとゲートの代わり。V4 0731: 書き換え / swe-bench の文 +20.9 / +11.9%、散文 +0.5 / −1.7%。V4.1 JA256 は pipelined の窓（v1.3.146）で書き換え / swe-bench の文 +28.8 / +19.8%、散文 +1.0 / −0.7%。`0` / `1` で固定 |
| `STRATA_DS4_SPEC_GATE_FRESH` | `STRATA_DS4_SPEC_ADAPT` がオンのとき（V4 0731、V4.1 1017）オン、ほかはオフ | ゲートとコスト表の時間に、応答の最初の 16 ステップを入れない（prompt の直後はプールが prompt に貸した expert を取り戻すので 1 トークンが遅い。V4.1 JA256 で 21.3 ms、あとは 17.3 ms。窓が安く見えていた）。窓が続くときは 32 ステップに 1 回 1 トークンだけで進めて、その時間を測り直す（v1.3.145）。`0`: すべてのステップを数える |
| `STRATA_DS4_SPEC_MIN` | 3 | 候補を探すときに一致させるトークン数（2〜4） |
| `STRATA_DS4_SPEC_COST` | 繰り返しだけの生成（`STRATA_DS4_SPEC_ADAPT`）ではオン、ドラフトモデルありではオフ（v1.3.145） | 窓の大きさを、決まった規則ではなく、この機械での幅ごとのかかる時間と下書きが残る割合から決める（v1.3.117 で作り直し: 表はプロセスのあいだ持ち続け、幅ごとの時間は直近 16 回の中央値、1 トークンだけの時間もときどき測り直す）。`0` / `1` で固定 |
| `STRATA_DS4_SPEC_COST_MARGIN` | 1.10（DeepSeek V4 0731 は 1.02） | `STRATA_DS4_SPEC_COST` で、窓の 1 ミリ秒あたりのトークン数が 1 トークンだけのときをこの倍率で上回るときだけ窓を使う（v1.3.145）。窓の列は 1 トークンなら使わない expert も呼ぶので、そのあとのステップで VRAM に当たる割合が下がる（GLM-5.3-Flash の swe-bench の prompt で VRAM ヒット 56.7 → 45.6%）。1.02 では、窓自身の時間だけ見れば五分の窓のせいで GLM-5.3-Flash と V4.1 JA256 がそこで 4〜5% 遅くなった。1.0〜2.0 |
| `STRATA_DS4_NGRAM_LONG` | オフ | `1`: n-gram の下書きを、前に出てきたいちばん長い一致から出し、一致が長いほど多く下書きする（n-gram だけの生成。v1.3.117）。Qwen3.8 の写す作業で +8%、DeepSeek V4 0731 では窓が増えて −12% なので既定はオフ |
| `STRATA_GLM_SAMPLE_COLS` | オン | 温度が 0 より大きいとき、検証窓の列を、列ごとのコピー・起動・待ちではなく、1 回の起動と 1 回の待ちでまとめて引く（v1.3.117。出力は同じ。`STRATA_GLM_SAMPLE_COLS_CHECK=1` で各列を前のやり方でも引いて食い違いを数える）。`0`: 1 列ずつ |
| `STRATA_GLM_WINDOW` | VRAM が 24 GB 以上の NVIDIA のカードでは `2`（`STRATA_GLM_VRAM_GB` があればその値、なければカードのメモリで判断。v1.3.167）、共有メモリ（DGX Spark）では `1`、24 GB 未満と AMD ではオフ | GLM-5.3-Flash を GPU 1 枚で：検算の窓つきの投機的デコード。出力は窓なしと同じ（v1.3.118）。`2`: NextN 層を読まずに窓だけ使い、`STRATA_DS4_SPEC_ADAPT` の n-gram の下書きを pipelined の窓（`STRATA_GLM_WINDOW_PIPE`）で確かめる。RTX 5090 + RAM 層、Maya-S-v2 IQ2_XXS で `0` と比べて（書き換え / swe-bench の文 / 散文 p4k / 散文 rail）：32 GB で +28.5 / +11.9 / −0.2 / −2.2%（rail は 3 回の幅の中）、24 GB（`STRATA_GLM_VRAM_GB=24`）で +15.7 / +3.8 / +0.7 / +0.5%。16 GB では swe-bench の文が −5.3%（窓のバッファが expert の置き場を取る）なので、オフにしている。`1`: モデル自身の NextN 層が最大 `STRATA_Q35_MTP_K`（3）トークンの下書きを作り、1 つの窓でまとめて確かめる。DGX Spark：94 GB の S1 で 21.4 → 24.3 tok/s、unsloth の UD-IQ2_XXS で 19.8 → 22.9。単体の GPU + RAM 層では同じか遅い。`0`: オフ（v1.3.167 より前の、外付けのカードの既定）。検査（stderr の数、すべて 0 であること）: `STRATA_GLM_WINDOW_CHECK=1/2`、`STRATA_GLM_REWIND_CHECK=1`、`STRATA_GLM_MVN_CHECK=1`。v1.3.228 から、setup は RAM が 80 GB 以上の CUDA の PC で、12 GB から `2` を書きます（S1、RTX 5090 を絞り、RAM 層 62、3 回 × 512 トークン：16 GB で書き換え 21.2 → 22.6 tok/s、散文 28.5 → 28.9、swe-bench の文 23.8 → 23.6、短い追加の最初のトークン 483 → 392 ms。12 GB で書き換え 18.6 → 19.0、追加 528 → 453 ms。`STRATA_DETERMINISTIC=1` で md5 は同じ）。64 GB の PC では 24 GB からのまま：off にすると遅くなりました（24 GB、RAM 層 46：書き換え 16.5 → 15.0） |
| `STRATA_GLM_WINDOW_PIPE` | `1` | GLM-5.3-Flash の検算の窓（`STRATA_GLM_WINDOW`）を V4.1（v1.3.146）と同じ pipelined にする。列を 2 組に分けて別のストリームで流し、片方の組の注意を GPU が計算する間に、もう片方の組の RAM 層のエキスパートを CPU レーンが計算する。出力はまとめて流す窓と同じ。`0`: 1 本のストリームでまとめて流す（v1.3.145〜v1.3.166 の、手で選ぶ `STRATA_GLM_WINDOW=2` の窓。RTX 5090 で書き換え +9.3%、swe-bench の文 −1.8〜−2.8%） |
| `STRATA_GLM_DENSE_Q8` | オン | GLM-5.3-Flash：GGUF の Q8_0 の密な重み（attention の k_b / v_b、indexer、KDA の f/g/beta、hc）を BF16 に広げずに Q8_0 のまま読む。1 トークンで読む量が 0.37 GB 減り、KL は 0.2708 → 0.2667（v1.3.118。DGX Spark で +2%）。`0`：前の BF16 のコピー |
| `STRATA_GLM_KDA_SPLIT` | オフ | `1`：1 トークンの KDA の再帰を、1 ヘッド 4 つの列のまとまりで計算する（出力は同じ。GB10 でも RTX 5090 でも速くならなかった） |
| `STRATA_GLM_COLS_ORDER` | オン（CUDA） | 検算の窓で列をまとめて走らせるエキスパートの計算（GLM-5.3-Flash、DeepSeek V4 / V4.1、DSpark の下書き）で、グリッドの先頭を列にする。2 つの列が同じエキスパートを使うとき、2 回目はメモリではなく L2 から読む（v1.3.119。同じブロックを順番だけ変えて走らせるので、出力は同じ）。DGX Spark で GLM の S1 も DeepSeek V4 0731 + DSpark も速くなった（CHANGELOG を参照）。`0`：前の順番。AMD 版は前の順番のまま |
| `STRATA_GLM_MLA_COLS` | オン | GLM-5.3-Flash の検算の窓：attention の k_b / v_b の GEMV を、全部の列で 1 回ずつまとめて走らせ、重みを 1 回だけ読む（v1.3.119。どの列の和も前と同じで、出力は同じ）。`0`：1 列ずつ |
| `STRATA_GLM_KDA_OOP` | オン | GLM-5.3-Flash の検算の窓：1 列目が KDA の状態を巻き戻し用の控えへ直接書き、次の列はそこから読む。巻き戻すときも同じように控えから計算し直す。窓ごとに 146 MB × 2 の状態のコピーがなくなる（v1.3.119。和は同じ）。`0`：コピーする |
| `STRATA_GLM_ROUTE_COLS` | オン（Qwen3.8） | 検算の窓で、列ごとのルーティングを 1 回の起動でまとめて行う（v1.3.119。同じ計画を同じ順番で作る。列ごとに起動すると窓 1 つで 48 × T 回、DGX Spark で 1 回 ~13 us かかっていた）。`1`：ほかのモデルでも使う、`0`：列ごとに起動 |
| `STRATA_GLM_ROUTE_QUIET` | オン（Inkling、Qwen4-35B-A3B / Qwen3.8-Flash-Next） | `STRATA_GLM_ROUTE_COLS` のとき、どの列も共有の expert 状態を書き換えない（選んだ expert がすべて VRAM にあり、CPU lane も helper もない）起動では、列の順番待ちをせずに全列を同時にルーティングする。計画と要求は同じで、それ以外の起動は今までどおり順番に行う（Inkling `--parallel` 8 本: route 1 層 38.7 -> 18.4 us）。`1`：ほかのモデルでも使う、`0`：オフ |
| `STRATA_GLM_ROUTE_QUIET_MIN` | 4（`qwen4exp` は 2） | `STRATA_GLM_ROUTE_QUIET` を使う最小の列数（Inkling では 2 列だと待ち合わせのほうが高くついた。`qwen4exp` は `STRATA_GLM_ROUTE_PLAN_EARLY` と合わせて 2 列から得になる） |
| `STRATA_GLM_ROUTE_PLAN_EARLY` | オン（`qwen4exp`）、オフ（ほか） | route カーネルが、ルートの重み（k 個の確率、その double の和、1 / 和）を top-k の直後に 1 レーンで計算する（検証窓の起動では列の順番待ちの外で）。予備スロットは expert が必要とするときだけ読み、層のテーブル行と bias を PDL の待ちの前に L2 へ読み込む。計画・重み・要求は同じ。RTX 5090、Qwen4-35B-A3B UD-Q4_K_XL、`STRATA_GLM_ROUTE_QUIET` オン（3 回の中央値、code）: n-gram 251.4 -> 255.3、MTP 319.9 -> 328.7、DFlash 2 407.9 -> 447.9 tok/s。ja: n-gram 243.4 -> 247.4、MTP 267.2 -> 274.2、DFlash 2 257.5 -> 261.5。`0` / `1` でオフ / オンに固定 |
| `STRATA_GLM_ARGMAX_COLS` | オン | `qwen4exp` の検証窓とドラフタの選択: 列ごとの argmax（とドラフタの最大確率）を、列ごとの 1 ブロックの起動ではなく 1 回の複数ブロックの起動で行う。同点の扱いは同じ。`0` で列ごとの起動 |
| `STRATA_GLM_MVN_PDL` | オン | 検算の窓の密な GEMV（`mvn`）を PDL（programmatic dependent launch）で起動し、前の起動を待つ前に重みの行を L2 へ先読みする（1 トークンずつの GEMV と同じやり方。v1.3.119、CUDA。和は同じ）。`0`：前の起動のしかた |
| `STRATA_GLM_MVN_Q8S` | 3 | 検算の窓の Q8_0 の行列のうち、帯域ではなくメモリの待ち時間で遅いもの（CUDA、sm_90 以降）: 重みは起動の待ちの前にレジスタへ、各列の入力は共有メモリへ 1 回だけ読む。ビットまで同じ結果。値はマスク: 1 が delta net の出力（入力 4096）、2 が hyper-connection の down（入力 8192）。`0`: オフ |
| `STRATA_Q35_GDN_WIN` | オン | 検算の窓の delta net の再帰で、状態を 1 行につき 2 回ではなく 1 回たどる（CUDA。ビットまで同じ結果）。`0`: 2 回 |
| `STRATA_GLM_SHG_EARLY` | オン | 検算の窓で、共有 expert のゲートの行をルーターと同じ起動で計算する（1 トークンずつの経路と同じ。ビットまで同じ結果）。`0`: 別の起動 |
| `STRATA_Q4X_MTP_GEMM` | オン（HIP、GGUF のブロック）、オフ（CUDA。HIP でも Flash-Next の実行用ファイルのディレクトリ） | `qwen4exp` の MTP ドラフター: プロンプトのうち下書き層の K/V キャッシュの行を、プロンプト経路の行列積でサブバッチごとにまとめて計算する。`0`: 以前のように 64 行ずつ decode の GEMV で計算する。この行を読むのは下書きだけ（2 つの経路の差は約 1%。答えは本体が決める）。AI PRO R9700、Qwen4-35B-A3B: 64K のプロンプト 11.39 → 10.14 秒、4K 1.02 → 0.93 秒、トークンと下書きの採用率は同じ。オフの構成は未測定で、`1` で有効になる |
| `STRATA_Q4X_SNAP_COPY` | オフ | `1`: 窓の巻き戻しに使う delta net の状態を、以前のように窓の前にコピーする。既定では、状態を読む起動がそのまま保存する |
| `STRATA_Q35_MTP_Q4` | オフ | `1`（試し）：Qwen3.8 の MTP の下書きが、Q8_0 の射影（IQ4_NL）と head（Q4_K）の 4 bit のコピーを読む（読み込み時に作る）。下書きは速くなるが、採用は減る（DGX Spark：87.6% → ~80%）。どのトークンも検算の窓が決めるので答えはモデルのものだが、使わないときとトークンが変わることがある（v1.3.119） |
| `STRATA_DETERMINISTIC` | オフ | `1`（確かめ用、遅くなる）: 時計の時間で決まる選択を止める。prompt の CPU / iGPU の分担、生成の CPU / iGPU レーン、裏でのエキスパートの移動と先読み、n-gram の判定、pack の `expert_usage.txt`、（v1.3.261、#56）下書き器の時間で決まる判定と選択（`STRATA_DS4_SPEC_COST`、`STRATA_INK_DSPARK_GATE`、`STRATA_Q35_DFLASH_CUT` をオフ、`STRATA_Q35_DFLASH_PICK=2`、HIP では `STRATA_HIP_OWN_GEMM=1`：hipBLASLt はプロセスごとにカーネルを選ぶため。くり返しの下書きの長さと、HIP で最初の prompt のときに時間を測って選ぶカーネル（`STRATA_HIP_EXPERTS=auto` と、密な FFN の MMQ の確認）も、決まった順で選ぶ）。また、prompt のエキスパートの足し算を、プールの中身によらず同じ順にする（`STRATA_MMQ_WHOLE_K=1`、`STRATA_GLM_PREFILL_WINDOW=0`）。同じリクエストを 2 回走らせると同じトークンになる（出力を変えないはずの変更の A/B 用）。環境変数ですでに指定したものはそのまま。**確かめ用のスイッチで、ふだん使う設定ではありません:** エキスパートの置き場所（VRAM / RAM の層）を起動時のまま固定するので、そこにないエキスパートはトークンごとに毎回読み直します。PCIe が詰まりやすいカードでは大きく遅くなり、RTX 4090 + 96 GB で Qwen3.8 UD-Q4_K_XL は 54.1 から 14.6 tok/s（3.7 倍遅い）、RAM からの読み込みは 1 トークンあたり約 20 から 214 回に増えました（#39）。ふだんの使い方で毎回同じ答えにしたいときは、Qwen3.8 ではレーンの厳密な合算（`STRATA_GLM_LANE_XC`、v1.3.127/v1.3.128 から既定でオン）が速度を落とさずに使えます |
| `STRATA_DS4_SPEC_PIPE` | auto（HIP）、1（NVIDIA） | 検証の窓（DeepSeek V4。V4.1 も v1.3.146 から。それまでは batched だけ。RTX 5090、V4.1 JA256 の書き換えで batched 55.8 対 pipelined 73.8 tok/s）: `1` pipelined（v1.3.43 から列を 2 つのグループに分けて 2 本の HW キューに流し、グループの中はまとめて計算）、`0` batched（dense の重みを窓で 1 回だけ読む）、`auto`: 窓の幅ごとに、最初の窓で両方を 3 回ずつ測り、速いほうをその幅で使い続ける（v1.3.40。幅ごとは v1.3.43 から。HIP の既定。NVIDIA ではまだ確認していない）。RTX 5090 + iGPU では pipelined（swe-bench 90 対 73 tok/s）、AI PRO R9700（HW キュー 2 本、v1.3.43）ではどの幅も pipelined（2 / 4 / 6 / 8 列で 34〜36 / 52〜56 / 71 / 88 ms、batched は 41 / 68.5 / 98 / 133） |
| `STRATA_INK_DRAFT` | off | `1`（opt-in）: Inkling 2 Mini の verify window。今の token と最大 5 個の下書きを 48 回の層の適用にまとめて通す。どの列も token 1 個のときと同じ計算（dense の GEMV は `mvn_mv`、norm は 1 行ずつ、attention の split はその位置の token 単独と同じ、短い畳み込みの状態は読むだけで、受け入れた token の分だけ進める）なので、greedy の答えはあり・なしで同じ token になる。下書きは prompt lookup（書いている文章が前の部分の繰り返しのとき: 編集、コードの写し）、窓の幅は 1 ms あたりに残ると見込める token 数で決める（`STRATA_DS4_SPEC_COST`、GLM / V4 の decode と同じ）。RTX 5090、UD-Q4_K_XL: 短い文脈で編集タスク 131.5 → 150.2 tok/s（下書きの 64% を採用）、日本語 131.1 → 142.9、コード +1%、散文は変わらず。8K では編集 +3%、コード -2.5%。未設定なら token の経路は今まで通り |
| `STRATA_INK_DSPARK` | 自動 | Inkling 2 Mini の DSpark drafter（unsloth の `dspark-Inkling-2-Mini-Q8_0_Old.gguf`、402 MB、VRAM 0.6 GB。2026-11-23 より前にダウンロードした `dspark-Inkling-2-Mini-Q8_0.gguf` も同じ形で、そのまま読める。11-23 からは unsloth のリポジトリのこの名前のファイル（504 MB）が新しい形の drafter（llama.cpp 本流の dflash。`markov_w2` があり `dspark_fuse` が無い）に替わった。ISTA-DASLab の [GSQ-RCO のリポジトリ](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) も同じ形の Q8_0（404 MB）を置いている。v1.3.213 から Abyss はこの形も読む（同じチェックポイントを別の形で書き出したもの。読み込みの行に `newer, markov_w2 layout` と出る）。VRAM は同じく 0.57 GB。RTX 5090、512 token、3 回の中央値: UD-Q4_K_XL のコード 221.9 / 232.0 tok/s（古い形 / 新しい形）、編集 257.4 / 244.5。GSQ-RCO IQ3_S のコード 231.8 / 223.9、編集 259.7 / 263.4。差はほぼ無いので、両方が同じ場所にあれば `_Old` のほうを使う）が verify window（`STRATA_INK_DRAFT` のもの。これを設定すると一緒に有効になる）に 1 ステップ最大 7 個の下書きを出す。本体の 5 / 23 / 41 回目の層の入力と最後の norm 後の行を読む小さな 3 層で、1 ステップに 8 行のブロックを 1 回、出力ヘッドは本体と共有、2 個目以降の下書きは Markov ステップ。prompt lookup の繰り返しが見つかればそちらを先に使い、窓の幅はコスト表と下書きの確信度で決める。残る token は本体が出したものなので、greedy の答えは同じ token（md5 で確認）。RTX 5090、UD-Q4_K_XL、512 token で 3 回の中央値、token と窓の graph（`STRATA_INK_GRAPH`、`STRATA_INK_WIN_GRAPH`）とゲート（`STRATA_INK_DSPARK_GATE`）あり: コード 185.2 → 223.4 tok/s、編集 182.0 → 241.2、8K のコード 182.7 → 236.8、8K の編集 182.8 → 244.5。165K の prompt のあとの 1,024 token は散文 97.4 → 108.7、コード 97.2 → 117〜158。日本語の本文は 181.1 → 237.6（1,024 token、決定モード）。少し遅いのは英語の思考と散文だけで、512 token で 179〜183 → 176〜181（token 約 5.2 ms に対して下書き約 1.4 ms と、ゲートの測定の分）。未設定のとき（v1.3.200 から）: セットアップが探す場所（`../Abyss-data/models/unsloth/Inkling-2-Mini-GGUF/dspark/`、または pack のフォルダの近く。どの場所でも `_Old` の名前を先に見る。abliterated 版の pack も unsloth のフォルダを見つける。setup はダウンロードしない）にファイルがあれば、エンジンが自分で読み込み、drafter があっても expert のプールが同じ（層あたりのスロット数と、カードに余裕があった場合のプロンプトの尾や予備のスロット。`STRATA_INK_DSPARK_POOL_LOSS` でスロットの減りを一定の割合まで許せる。試す人向け）なら残す。そのうえでゲート（`STRATA_INK_DSPARK_GATE`）が、下書きのほうが速いと測れたところだけ下書きする。そうでなければ 1 行出して外す（`ink dspark: off - its 0.66 GB would come out of the expert pool (...)`）。RTX 3090（24 GB）、UD-Q4_K_XL: `--max-context 65536`（setup の値）と `131072` は 128 スロットのままで残る。`196608`（119 → 113）と `262144`（102 → 96）は外す。`STRATA_DETERMINISTIC=1` のとき（tier が固定で CPU レーンもないので、窓の各列が RAM 側の expert を PCIe で取りに行く。RTX 5090 の 165K のプロンプトで 85.0 → 62.0 tok/s）、`--parallel` が 2 以上、層の分割、unified memory、HIP では自動では読み込まない。`0`（`off` / `none`）: 使わない。`<ファイル>`: VRAM にかかわらず読み込む（これまでどおり）。`./setup-deepseek.sh --model inkling2mini --no-dspark` は `0` を書く。setup が見つけたファイルを env に書いてある設定（v1.3.195〜v1.3.199 の setup が書いた）は、setup をもう一度走らせるとその行が消え、この確認が効く。 `<Inkling の DFlash 2 GGUF>`（試す人向け、v1.3.225 から）: incoai の DFlash 2 ブロック drafter（[Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)、Apache-2.0、BF16 で 0.99 GB。`python tools/ink_dflash2_convert.py <そのフォルダ> <そのフォルダ>/Inkling-2-Mini-DFlash2-Q8_0.gguf` で 526 MB の Q8_0 GGUF になり、VRAM は 0.63 GB。読み込みの行に `is Inkling's DFlash 2 drafter` と出る）も同じ場所で下書きする。同じ tap を読む 5 層で、文脈は 2,048 位置の窓、本体のヘッドの上位 16 個から selector が選ぶ。窓・ゲート・残る token は同じ（greedy と seed 付きのサンプリングで drafter なしと同じ token。md5 で確認: 短い 4 本、16K 3 本、サンプリング 3 本）。RTX 5090、UD-Q4_K_XL を全部 VRAM、4K の prompt + 512 token、3 回の中央値、drafter なし / DSpark / DFlash 2: 散文 194.2 / 212.5 / 209.2 tok/s、日本語 194.6 / 209.9 / 222.1、コード 194.2 / 250.3 / 224.2。12 GB / 8 GB に抑えると未設定の確認はどちらも残さず、指定してもほぼ drafter なしと同じか遅い（12 GB のコード 135.7 / 141.0 / 144.0、8 GB のコード 103.6 / 97.2 / 97.3）。勝つのは日本語だけなので自動では探さない。使うときはファイルを指定する |
| `STRATA_INK_DSPARK_N` | 7 | drafter が 1 ステップに出す下書きの数（1〜7。窓は今の token と最大 7 個の下書きを確かめ、幅はコスト表で決める） |
| `STRATA_INK_DSPARK_CTX` | 32768 | drafter の global attention 層が context の K/V を何位置分持つか（context 長で頭打ち。他の 2 層は 1,024 位置の窓） |
| `STRATA_INK_DSPARK_DEFER` | 1 | 1 token ずつ進んだ位置の drafter の文脈の行を、accumulator にためておき（最大 64 行）、次の下書き・verify window・プロンプトの chunk の前にまとめて 1 回で書き込む。token ごとに後ろで走っていた書き込み（小さい起動 約 12 本）の代わり。行も下書きも同じ。ゲートが drafter を休ませている間（散文・日本語）は書き込みがほぼなくなる: RTX 5090、決定モードの散文 175.1 -> 176.3 tok/s。`0`: token ごとに書き込む |
| `STRATA_INK_DSPARK_GATE` | 1 | drafter のゲート: 下書きを出した 16 ステップごとに、その token 数 ÷ 時間（下書き + token か窓）を 1 token ずつの速さと比べる。下書きが負けたら drafter を 32、64 … 512 ステップ休ませ（1 token ずつ。prompt lookup の繰り返しは試す）、また測る。1 token ずつの速さは下書きなしのステップで測る（`STRATA_INK_DSPARK_PROBE`）。Inkling の token は CUDA graph 1 つ（RTX 5090 で約 5.4 ms）なので、下書き 1 回の約 1.1 ms は散文・日本語では元が取れない。残る token はどちらでも本体のもの。Qwen4-35B-A3B の DFlash 2 ドラフター（v1.3.246）にも使う（早めに打ち切る規則 `STRATA_INK_DSPARK_GATE_EARLY` は使わない）。`0`: 毎ステップ下書きする |
| `STRATA_Q4X_DFLASH_NGRAM` | 1 | Qwen4-35B-A3B の DFlash 2: ゲートか CJK の規則でドラフターが休んでいる間、prompt lookup の繰り返しの窓をウィンドウのコスト表で決める（ドラフターなしと同じ。v1.3.248）。`0`: 最初の下書きの当たり率が `STRATA_DS4_DSPARK_NGRAM_P` 以上の繰り返しだけ（v1.3.246 と同じ） |
| `STRATA_Q35_MTP_K` | Qwen4-35B-A3B / Qwen3.8-Flash-Next（`qwen4exp`）と Gemma 4 は 4、GigaChat4 と HIP の Qwen4 は 2（v1.3.255）、Ling と NemoChonk は 1、それ以外は 3 | MTP / NextN ブロックの 1 回の窓の下書きの上限（1〜5）。連鎖は `STRATA_Q35_MTP_MIN`（Qwen4 は 0.75、HIP では 0.5）を下回った下書きで先に止まる。HIP: AI PRO R9700 では検証窓が 1 列あたり 5〜7 ms 増えるので、深い下書きは元が取れない。Qwen4-35B-A3B UD-Q4_K_XL、512 トークン、交互 3 ラウンドの中央値: コード 101.4 → 103.5 tok/s、英語 94.3 → 96.1、日本語 92.0 → 92.3（4 に対して 2。md5 は同じ）。Qwen3.8-Flash-Next（n_embd 2560 / hyper-connection のランク 320 で見分ける）は HIP でも 4 のまま。CUDA は変わらない |
| `STRATA_Q4X_DFLASH_FALLBACK` | 1 | Qwen4-35B-A3B: エンジンが読み込み時に断った DFlash 2（`STRATA_Q4X_DFLASH`）の代わりに MTP ブロック（`STRATA_Q4X_MTP` の値、なければモデルファイル自身のブロック。ブロックのないファイルは下書きなし）が下書きする（v1.3.256、issue #71）。`0`: そのときは下書きなし（前の動き） |
| `STRATA_Q4X_DFLASH_N` | drafter のブロックサイズ − 1（Qwen4-35B-A3B の DFlash 2 は 7）。HIP の Qwen4 は 3（v1.3.255） | DFlash 2 の 1 回の下書きの上限（1〜7）。decode が下書きの確信度と実測の窓の時間でさらに幅を切る。HIP、AI PRO R9700、Qwen4-35B-A3B UD-Q4_K_XL、交互 3 ラウンドの中央値: コード 109.2 → 113.2 tok/s、英語 91.2 → 94.2、日本語 95.5 → 95.5（7 に対して 3。md5 は同じ）。Qwen3.8-Flash-Next は HIP でもこれまでの値。CUDA は変わらない |
| `STRATA_Q4X_DFLASH_FAST` | 1 | `qwen4exp`（Qwen4-35B-A3B、Qwen3.8-Flash-Next）で DFlash 2 ドラフターがあっても、token で `STRATA_Q4X_EARLY_BOUNDARY` と `STRATA_Q4X_PLE_SPEC` を使う（直後の verify 窓は token が済ませた boundary を飛ばす）。タイミングだけが変わる（v1.3.248）。`0`: ドラフターがあるときは両方なし（v1.3.246 と同じ） |
| `STRATA_INK_DSPARK_GATE_EARLY` | 4 | ゲートの早めの負け判定: 測定中に下書きをこの回数出した時点（16 未満）で、速さが 1 token ずつの 0.85 倍を下回ったら負けとして測定を打ち切る。散文・日本語で drafter が早く休む。`0`: 常に 16 回まで測る |
| `STRATA_INK_DSPARK_GATE_FIRST` | 0 | 答えの最初のこの数のステップは drafter を使わない（1 token ずつ）。そのあとでゲートが測り始める（試験用） |
| `STRATA_INK_DSPARK_GATE_AFTER0` | 0 | 下書きを出して 1 つも使わなかったステップの後、この数のステップ drafter を休ませる（試験用） |
| `STRATA_INK_DSPARK_PROBE` | 256 | ゲートが比べる 1 token ずつの速さ: 答えの最初の下書きなしのステップ（`STRATA_INK_DSPARK_PROBE_FIRST`）、続く下書き 16 回のあとに下書きなしの 8 ステップ、そのあとは下書きこの回数ごと、負けて休むあいだのステップでも測る（直近 8 ステップの中央値）。窓のあいだに挟まる 1 token のステップは窓が呼んだ expert の中で動くので遅い。24 GB のプールで 32K のプロンプトのあと、下書きなしの 7.9 ms に対して 16.5 ms かかり、下書きなし 127 tok/s に対して 97 tok/s の下書きが勝ちと判定されていた。Qwen4-35B-A3B の DFlash 2 は、expert がすべて VRAM にあるとき（NVIDIA）の既定が 0（1 token のステップの時間が変わらないため）。`0`: これまでの基準（窓のあいだの 1 token） |
| `STRATA_INK_DSPARK_PROBE_FIRST` | 6 | 答えの最初のこの数のステップは drafter を使わない。ゲートは最初の下書きの前に 1 token ずつの速さを知るので、早めの負け判定が最初の下書き 4 回から効き、コスト表にまだない幅の窓は 1 token の値段から見積もる（2 列目から 1 列ごとに 1.2 + 0.3 倍）。#58、RTX 3090、250K のプロンプト、`STRATA_INK_DSPARK_POOL_LOSS=8`、2 回: 256 token の答え 41.4〜43.5 → 43.2〜45.2 tok/s（off 40.4〜40.6）、1,536 token の答え 47.7〜47.9 → 47.7〜50.3。短いプロンプトは回ごとの揺れの範囲。token は同じ（Inkling 18 md5、RTX 5090 と RTX 3090）。`0`: 最初のプローブは下書き 8 回のあと（v1.3.204 と同じ） |
| `STRATA_INK_DSPARK_POOL_LOSS` | 0 | 試す人向け（`STRATA_INK_DSPARK` が未設定のとき）: drafter の VRAM で減る層あたりの expert スロットがこの % 以下なら読み込んだままにする（`0`: プールが変わらないときだけ。v1.3.200 と同じ）。`8` で測定（#58、2〜3 回ずつ）: RTX 3090 の `--max-context 262144`（102 → 96 スロット）と、24 / 20 / 16 GB に絞った RTX 5090（262144 で 101 → 94、65536 で 117 → 112 と 83 → 77）で残る。コード、編集、日本語、8K のプロンプト、思考ありの答え、128K / 250K のプロンプトは速くなる（3090 でコード 93 → 118〜126 tok/s、約 3K token の思考ありの答え 94 → 133〜143。24 GB の 5090 で 250K のプロンプトのあとの散文 74 → 88〜93）が、散文は 3〜6% 遅く（スロットが減る分だけで 2〜4%）、短いプロンプトが 3090 で 0.15〜0.25 s 長くかかる（プールの分）ので、既定にはしない |
| `STRATA_INK_DSPARK_GATE_LOG` | 未設定 | `1`: ゲートの測定が終わるたびに、位置・ステップ数・1 token ずつと比べた速さをログに出す。`2`: 1 ステップずつも出す（種類・下書き数・token・ms） |
| `STRATA_INK_CTL_BF16` | 1（CUDA）、0（HIP） | Inkling 2 Mini: ループの制御器の行（unsloth の F32 の `loop_*` の down / gain / forget、144 テンソル）を GPU 上で BF16 で持つ。中の値はどれも BF16 で表せる値（下位 16 bit が 0。読み込み時にテンソルごとに確かめ、そうでない値が 1 つでもあるテンソルは F32 のまま）なので、同じ値で bytes は半分。重みの領域の中でその場で詰める（VRAM の使用量は変わらない）。GEMV は F32 の GEMV と同じ積を同じ順に足す（結果は bit まで同じ。Inkling の md5 も KL の行も変わらない）。プロンプト経路は SGEMM の前に F32 に戻す。RTX 5090、UD-Q4_K_XL、server モード、3 回の中央値: 生成 189.7 → 193.0 tok/s、16K のプロンプトの後 201.5 → 204.6。16K のプロンプトは変わらず（8,366 / 8,360）。`0`: F32 の行のまま。AMD は `1` のときだけ（AMD では測っていない） |
| `STRATA_INK_CTL_CHECK` | 未設定 | `1`: 読み込み時に、詰めた制御器のテンソルごとに GEMV（1 列と 3 列）を同じ乱数の入力で F32 のものと bit まで比べ、層ごとに 1 行ログに出す（試験用） |
| `STRATA_INK_CTL_SPLIT` | 未設定 | `2` / `4` / `8`（opt-in）: 制御器の down の GEMV（4,608 の行が 64 本）を 1 行あたりその数の warp で計算し、部分和を順に足す。足す順番が変わるので結果は bit まで同じではない。RTX 5090、UD-Q4_K_XL、server モード: `2` で生成 192.9 → 193.0 tok/s（速くならない）、`4` で 192.9 → 195.1。llama.cpp の Q8_0 参照に対する KL（3,071 位置）: exact 0.005687（日本語 0.0068、同じ top token 96.94%）、`2` 0.005636（0.0068、96.97%）、`4` 0.005681（0.0071、96.71%）。`4` は速いが日本語が少し悪いので、どちらも既定にしていない |
| `STRATA_INK_FUSE` | 1 | Inkling 2 Mini の decode: 1 層の小さい kernel をまとめる。どれも元の kernel と同じ計算（結果は bit まで同じ）。深さ方向の attention の mix とその後の norm（または制御器の入力の norm）、その前の後置きの畳み込みと残差の加算を 2 本に（chunk ごとの和、その後 1 行 1 block）。制御器の apply と norm を 1 本に。attention の結合と sigmoid の gate と q8_1 を 1 本に。k / v の短い畳み込み、q / k / rel の clip、KV キャッシュへの書き込みを 1 本に。RTX 5090、UD-Q4_K_XL、短い文脈: `STRATA_INK_GRAPH`、`STRATA_GLM_PDL` と合わせて 131.8 → 185.6 tok/s（1 token の kernel 1,540 → 1,020 本）。`0`: 別々の kernel のまま（token の graph も使わない） |
| `STRATA_INK_MIX1` | 1 | Inkling 2 Mini の decode（token、verify window、DSpark の経路）: 深さ方向の attention の mix を、その前の後置きの畳み込みとその後の norm（または制御器の入力の norm）ごと、`STRATA_INK_FUSE` の 2 本から 1 本の launch に。chunk の block が和を作り、softmax と重み付きの和、最後の block が norm をやる（互いをカウンタで待つ）。どの和も今までと同じ順に足すので、結果は bit まで同じ。RTX 5090、UD-Q4_K_XL、server、3 回の中央値: prose 189.8 → 195.0 tok/s、code 189.7 → 195.1。128 行以上の prompt: mix を、その前の後置きの畳み込みと残差の足し算、その後の norm と FP16 の写しごと、1 行 1 block の 1 本の launch に（128 行未満は GPU を埋めやすい旧来の launch のまま）。結果は bit まで同じ。16K prompt prose 8343 → 9074 tok/s、code 8383 → 9083、2,048 行 6845 → 7278、512 行 3303 → 3386。`0`: どちらも旧来の launch のまま（HIP は常に旧来） |
| `STRATA_INK_GRAPH` | 1 | Inkling 2 Mini の decode: 1 token 分（48 回の層の適用と head の mix）を 1 本の CUDA graph で流す。同じ kernel を同じ順に（結果は bit まで同じ）。位置は device の 1 語から読む。graph は attention の split 数ごとに 1 本（それぞれ 1 回だけ記録、1 会話で多くて 70 本ほど）。プロファイルの印、dump、エキスパートの先読み、expert helper、画像の行があるときは使わない。`0`: kernel を 1 本ずつ起動 |
| `STRATA_INK_WIN_GRAPH` | 1 | Inkling 2 Mini の verify window（`STRATA_INK_DRAFT` / `STRATA_INK_DSPARK`）: 窓の 48 回の層の適用と head を、（幅, attention の split の格子）ごとに 1 本の CUDA graph で流す。同じ kernel を同じ順に（結果は bit まで同じ）。キーごとに 6 回目の窓の後で記録する（記録 1 回で約 13 ms）。split の格子は 2 のべき乗に切り上げ（最小 8）、長い文脈でも graph は少なくて済む。プロファイルの印、dump、エキスパートの先読み、expert helper、画像の行があるときは使わない。`0`: kernel を 1 本ずつ起動 |
| `STRATA_INK_WIN_CAP_AFTER` | 6 | graph のキーごとに、記録する前に 1 本ずつ起動する verify window の数（`STRATA_INK_WIN_GRAPH`。記録 1 回で約 13 ms） |
| `STRATA_INK_PREFILL_ATTN` | 1 | Inkling 2 Mini のプロンプト（CUDA は sm_80 以降。AMD は `STRATA_AMD_PATTN` の kernel）: プロンプト経路の attention をテンソルコアの kernel で（トークンのブロック x キーのタイル、FP16 の積を F32 で足す、相対バイアスは FP16 2 つに分けて F32 相当、窓の外のタイルは飛ばす）。attention のサブバッチは 2,048 行（`STRATA_INK_PREFILL_SUB` で変えられる）。RTX 5090、UD-Q4_K_XL で 8K プロンプト 3,784 → 6,874 tok/s、165K 765 → 5,298。足す順番と q / P の FP16 丸めでビットは変わるが、llama.cpp に対する KL は変わらない。`0`: トークン経路の kernel で 1 行ずつ、サブバッチ 512 行（前のビット）。AMD は常にこちら |
| `STRATA_INK_DECODE_ATTN` | 1 | Inkling 2 Mini の生成（CUDA、sm_80 以降）: global 層の attention を、1 トークン、verify の窓の行、`--parallel` の束ねた行のどれも、`STRATA_INK_DECODE_ATTN_FROM` 個を超えるキーの行はテンソルコアの split-K の kernel で。1 ブロックが KV head 1 つのキーの区間をすべての行の分まとめて持つ（窓の K / V のタイルは行ごとではなく 1 回読む）。q と確率はそれぞれ FP16 の 2 つ組（値と FP16 が落とした残り、ほぼ F32）で MMA に入り、和は F32、バイアスは F32: 変わるのは足し算の順番だけ。窓の行と束ねた行は、その位置の 1 トークンの生成と同じビット（下書きありでも同じトークン）。RTX 5090、UD-Q4_K_XL、下書きなし: 64K のプロンプトの後 147.3 -> 150.9 tok/s、128K 105.5 -> 113.6、165K 95.5 -> 106.3（DSpark の下書きありで 165K 107.8 -> 120.8。512 トークン、3 回の中央値）。kernel 1 回は 165K で 574 -> 417 us、8 行の窓で 1,388 -> 447 us。`0`: どの長さでも前の kernel（前のビット）。AMD は前の kernel |
| `STRATA_INK_DECODE_ATTN_FROM` | 65536 | `STRATA_INK_DECODE_ATTN` の kernel に回す行のキーの数の下限（これを超えた行）。これ以下は前の kernel と前のビット（RTX 5090 の 32K は新しい kernel で 170.5 -> 166.1 tok/s と遅いので、64K を超えてから） |
| `STRATA_LING_MTP` | オフ | Ling-3.2-air: GGUF の NextN ブロック（blk.42）が下書きし、verify window がモデルと突き合わせる。残るトークンはモデルのもの（greedy の md5 はオフと同じ。KDA 層の状態は window の前に写しを取り、残った列だけやり直す）。`1`: `<pack>/nextn.gguf`（2.11 GB。bartowski の Q4_0 のエキスパートを同じ値のまま Q5_0 に詰め直す。ggml は不要）。v1.3.215 から setup が pack の横に作る（すでに pack がある場合は `./setup-deepseek.sh --model ling32air` をもう一度。手で作るなら `.venv/bin/python tools/nextn_pack.py --gguf <1 本目のシャード> --out <pack>/nextn.gguf --experts q5_0`）。`<path>`: そのファイル。window あたりの下書き数は `STRATA_Q35_MTP_K`（Ling は 1。RTX 5090 + RAM、bartowski の Q4_K_M、4K と 16K の後の code / prose / ja / edit を 3 回ずつ: decode はオフに対して 1 で +3〜+16%、2 や 3 では -5〜+15%）。プロンプトは 6〜8% 遅くなる（ブロックの行の分）。既定はオフ: 測ったのは 1 台だけ（エキスパートの読み出しの 66% が 5090 の上）で、ファイルを作る手間もある |
| `STRATA_MUSE_DFLASH` | オフ | Muse-Glimmer-1.5-30B: リポジトリの DFlash-2 ドラフター（`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`）のパス。1 ステップで最大 7 トークンを下書きし、検証ウィンドウが確かめるので出力は変わりません。VRAM 約 3.1 GB。横に FFN が入らないとき（32 GB の GPU で Q8_0）は外します。`./setup-deepseek.sh --model muse-glimmer --dflash` が落として設定します。RTX 5090 で UD-Q4_K_XL: ドラフトなし 87 に対して 114〜209 tok/s。v1.3.284 から Meta の INT4 のドラフター（`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`、1.88 GB）も読めます。`muse-glimmer-meta`、`-unc`、`-chips`（v1.3.285 から `-abl` も）では `--dflash` がこれを入れます |
| `STRATA_NH_DFLASH` | オフ | Cascade-3-30B-A3B（v1.3.317）: DFlash 2 ドラフター（`Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-Q8_0.gguf`）のパス。`./setup-deepseek.sh --model cascade3 --dflash` が落として設定します。1 ステップで最大 7 トークンを下書きし、検証ウィンドウが確かめるので出力は変わりません。VRAM 約 1.3 GB。NVIDIA |
| `STRATA_NH_WINDOW` | オン | Cascade-3-30B-A3B（v1.3.317）: 検証ウィンドウ。繰り返しの写しとドラフターが使います。`0`: 前のように 1 トークンずつ。NVIDIA |
| `STRATA_NC_CPU_LANE` | オン | NemoChonk-Nano のデコード: RAM 層のエキスパートを CPU で計算する（CPU レーン）。`0`: オフ。レーン以前と同じく PCIe 越しに GPU へ送る（測ったデコード、unsloth の UD-Q4_K_XL で 156〜159 tok/s はオンのとき） |
| `STRATA_GEM4_MTP` | ファイルがあればオン | Gemma 4 26B-A4B（v1.3.316）: 配布元の MTP の下書きモデル（`mtp-*.gguf`、0.46 GB。本体のキーとバリューを読む 4 層）が最大 `STRATA_Q35_MTP_K` トークンを下書きし、検証窓が本体と突き合わせるので、残るトークンは本体のもの（全部が VRAM に載るとき、または `STRATA_DETERMINISTIC=1` では、greedy の出力はオンとオフで同じ）。未設定か `1`: モデルの隣の `mtp-*.gguf`（setup が取得する。すでに入れてある場合は `./setup-deepseek.sh --model gemma4` をもう一度）。パス: そのファイル。`0`: オフ（繰り返しの文は窓で写す）。NVIDIA。RTX 5090、UD-Q4_K_XL、サーバー経由で 400 トークン、なし → ありの tok/s: 日本語 209 → 275〜279、会話 209 → 334、コード 209 → 405、JSON 208 → 463、書き換え 204 → 678 |
| `STRATA_GEM4_PREFILL` | `1` | Gemma 4 26B-A4B（v1.3.318）: プロンプトをまとめて読む（RTX 5090 で約 15,000〜17,000 tok/s）。`0` で 1 トークンずつ（約 200 tok/s）。画像入りのプロンプトはいつも 1 トークンずつ。`STRATA_GEM4_Q51_MMQ=0`: Q5_1 のエキスパートを int8 でなく FP16 で計算する（確認用） |
| `STRATA_HY4_DFLY` | モデルの隣のファイル | Hy4.1-flash（v1.3.322）: DFly2.1 の下書き役（ISTA-DASLab の `dfly-Hy4.1-flash-Q8_0.gguf`）が本体のキャッシュを使って 1 ステップに最大 7 トークンを下書きし、検証窓が本体と突き合わせるので、残るトークンは本体のもの（窓の計算は 1 トークン版とビット単位で同じ。`STRATA_DETERMINISTIC=1` なら greedy の出力はオン / オフで同じ）。未設定か `1`: pack の親か、その上のディレクトリの `dfly-*.gguf`。パス: そのファイル。`0`: オフ。VRAM を 0.87 GB 使う。窓の幅は下書きの確信度と、計測した窓の時間で決める。NVIDIA。RTX 5090、256 トークン 6 問の平均、オフ → オン（tok/s）: GSQ-RCO IQ2_XXS 66 → 121、IQ2_S 62 → 99 |
| `STRATA_HY4_DFLY_N` | 7 | DFly2.1 が 1 ステップに下書きする最大のトークン数（1〜7） |
| `STRATA_HY4_WINDOW` | オン | Hy4-flash / Hy4.1-flash: 検証窓（繰り返しの多い文を窓で写し、下書きを確かめる）。`0`: 1 トークンずつ、下書きなし |
| `STRATA_GIGA_MTP` | オン | GigaChat4-37B-A4B（v1.3.317）: モデルに内蔵の MTP 層（blk.32。専用の埋め込み表とヘッドを持つ MLA 1 層）が最大 `STRATA_Q35_MTP_K` トークンを下書きし、検証窓が本体と突き合わせるので、残るトークンは本体のもの（全部が VRAM に載るとき、または `STRATA_DETERMINISTIC=1` では、greedy の出力はオンとオフで同じ）。エンジンが GGUF から直接読むので、pack は作り直さなくてよい。64K コンテキストで VRAM を 376 MB 使う。`0`: オフ（繰り返しの文は窓で写す）。NVIDIA。RTX 5090、Q4_K_M、サーバー経由の 400 トークン、tok/s、オフ → オン: 日本語 220 → 247〜252、会話 220 → 276、コード 223 → 315、JSON 237 → 335、書き直し 308 → 358。6 種の平均は 16 GB に絞って 172 → 200、12 GB で 148 → 163 |
| `STRATA_GIGA_NORM16`、`STRATA_IDX_SCORE32` | オン | GigaChat4 のゲート付き正規化と、疎な attention のインデクサの採点（GigaChat4 と、同じカーネルを使うモデル）を、ビットの同じ速いカーネルで計算する（v1.3.317）。`0`: 前のもの |
| `STRATA_DS32_MTP` | オフ | Xing4.1-Preview、`1`（v1.3.317）: モデルに内蔵の MTP 層（blk.45。32G96G のファイルに入っている）が 1 トークンずつ下書きし（`STRATA_Q35_MTP_K`）、検証窓が本体と突き合わせるので、残るトークンは本体のもの（`STRATA_DETERMINISTIC=1` では greedy の出力はオンとオフで同じ）。**希望するときだけ**: RTX 5090 での 32G96G の速さは VRAM に無いエキスパートの読み出しで決まり、検証窓のトークンどうしはそれをほとんど共有しない。6 種の文章で +2〜3%、そのかわり VRAM 1.1 GB と RAM 3.3 GB を使う。NVIDIA |
| `STRATA_DS32_MTP_SLOTS` | 64 | `STRATA_DS32_MTP=1` のとき、この層の 256 エキスパート（1 つ 12.8 MB）のうち VRAM に置く数（最近使ったもの） |
| `STRATA_NC_FUSE` | オン | NemoChonk（Mistral 5 Nano）: 同じ行に続けてかける処理（残差の書き込みと次の読み出し、ReLU^2 や正規化とその丸め）を GPU の 1 回の実行にまとめる。デコードとプロンプトの両方。結果は同じビット。`0`: 別々に実行 |
| `STRATA_NC_FORK` | オン | NemoChonk のデコード: MoE を 2 本目の GPU ストリームでミキサーと並べて動かす（`STRATA_NC_FORK_EARLY=0`: ルーターと射影は 1 本目のまま）。`0`: 1 本だけ。遅い |
| `STRATA_NC_HEAD2` | オン | NemoChonk のデコード、出力ヘッドが Q8_0 のとき: 2 ビットに縮めたヘッドで候補を選び、その行だけ Q8_0 で採点する。VRAM を約 250 MB 多く使う。`0`: 毎トークン Q8_0 のヘッド全体を読む |
| `STRATA_NC_SPARSE` | オン | NemoChonk のデコード、エキスパートが MXFP4 で、AVX-512 VNNI のある CPU と NVIDIA のカード: ReLU^2 のあと 0 でない列だけを down の積で読む。足す順序が変わるので末尾の桁は異なる。`0`: すべての列 |
| `STRATA_NC_GDP_TC` | オン | NemoChonk のプロンプト（RTX 40 シリーズ以降）: GDP 層の漸化式を BF16 でテンソルコアで計算する。`0`: 厳密な逐次計算。遅い |
| `STRATA_NC_DSA_ROW` | オン | NemoChonk のプロンプト: スパースアテンションの積を FP16 でテンソルコアで計算する。`0`: 以前のカーネル |
| `STRATA_NC_MTP` | オフ | NemoChonk-Nano、`1`: MTP ブロック（blk.40）が次のトークンを下書きし、verify window がモデルと突き合わせるので、残るトークンはモデルのもの（`STRATA_DETERMINISTIC=1` では greedy の出力はオンとオフで同じ。このモードは CPU レーンをオフにする: unsloth の UD-Q4_K_XL、ggml-org の MXFP4、BF16 + MXFP4 の変換）。ブロックはエンジンが GGUF から読むので、pack は作り直さなくてよい。モデルのファイルにブロックがあればそれを（ggml-org、lmstudio-community）、なければ別ファイルを使う。unsloth の `mtp/mtp-…-BF16.gguf` は量子化のフォルダの隣から自動で見つかり、`STRATA_GLM_MTP_GGUF=<ファイル>` で指定もできる（ブロックのない AtomicChat のファイルにも）。下書きは 1 ステップに 1 トークン（`STRATA_Q35_MTP_K`）。**オプトイン。** v1.3.282 から、window の列も RAM 層のエキスパートを 1 トークンのときと同じく CPU レーンに任せる（それまでは PCIe 越しに取りに行き、1 トークンあたり 12 回の読み込みでデコードが半分になっていた）。また、下書きありの速さ（測った 1 ms あたりのトークン数）が下書きなしを下回る間は、ドラフターを休ませる（`STRATA_NC_MTP_GATE=0` で常に下書きする）。unsloth の UD-Q4_K_XL、RTX 5090（PCIe Gen4 x4）+ RAM 層 60 GB、CPU レーンあり、greedy、2 プロセスの中央値、オフ → 下書き 1 個（かっこ内は v1.3.280 の下書き 1 個）: 128 トークンでコード 159.5 → 178.9 tok/s（78.8）、散文 156.9 → 159.4（54.6）、日本語 159.1 → 181.6（57.5）。512 トークンでコード 152.2 → 156.9（69.9）、散文 150.9 → 150.3（63.1）、日本語 152.9 → 150.2（73.3）。8K のプロンプトの後の 128 トークンは 110.8 → 109.1（46.4）。下書きの 63〜75% は残る。下書き 2 個でも良くならない。コードと短い回答は速くなり、長い散文と日本語は下書きなしの 2% 以内。既定でオンにするほどの差ではなく、セットアップも unsloth の `mtp/` のファイルは取得しない。llama.cpp 自身のこのモデルの MTP の下書き（`--spec-type draft-mtp`、同じファイルと `mtp/` の GGUF、`-ncmoe 21`）は、下書きなし 82〜83 tok/s、あり 34〜40。CPU レーンがオンのときは、エキスパートをそのステップでの置き場所によって CPU か GPU で計算するので、僅差の候補が丸めで入れ替わり、長い greedy の回答が MTP オフのものと途中から分かれることがある。ブロックはエキスパートのプールを 1 層分使う。（pack の使用プロファイルを共有する実行を続けて比べてはいけない: プロファイルがプロンプトを覚えるので、後の実行が勝つ。） NemoChonk-Flash（v1.3.317）は ggml-org の `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf`（9.4 GB）を `STRATA_GLM_MTP_GGUF` で読めますが、速くはなりません。なし 48〜50 tok/s、あり 47（RTX 5090、RAM 192 GB、IQ2_XXS） |
| `STRATA_RAON_EFFORT` | auto | Raon-1（raon1）: 12/14/16/18/20 層の MoE 出力に足す推論量（reasoning effort）のベクトルの係数 alpha。`auto`: モデルのコードの決まりどおり、最後の `<think>` がすぐ閉じているプロンプト（思考オフ）は 0.1、それ以外は GGUF の既定の effort（high: 0.05）。GGUF の名前（`low` 0.3、`medium` 0.1、`high` 0.05、`xhigh` 0.02、`max` 0）、`none`（0.1）、数値を渡すと全プロンプトでその値。サーバーはリクエストごとの `reasoning_effort` をそのまま渡す（この変数より優先）。別の alpha で計算した会話は再利用せず読み直す |
| `STRATA_RAON_PROMPT_ATTN` | 1 | Raon-1: プロンプトの MLA attention を Tensor Core で計算する（40 ヘッド、sm_80 以降）。`0`: トークン経路のカーネルで 1 行ずつ（遅い。確認用） |
| `STRATA_LING_PROMPT_ATTN` | 1 | Ling-3.2-air のプロンプト（CUDA、sm_80 以降）: MLA 層のプロンプトの attention をテンソルコアのフラッシュ kernel で（FP16 の積を F32 で足す、オンライン softmax、ヘッドごとのゲートは途中で掛ける）。アキュムレータの配置を初回に確かめ、合わなければ戻る。`0`: 1 行ずつ（行ごとに decode の kernel） |
| `STRATA_ERNIE_PREFILL` | 1 | ERNIE-5.5-Flash-Preview のプロンプトを束ねたプロンプト経路で読む（v1.3.224。4K でも 16K でも約 90 tok/s。アテンションはまだ 1 行ずつで、FFN とエキスパートを束ねる。トークン経路との KL は 0.006〜0.03）。`0`（または `--prefill 0`）: v1.3.223 と同じく 1 トークンずつ（4K のプロンプトで約 3.3 分） |
| `STRATA_INK_SLOT_PASSES` | 1 | Inkling 2 Mini で専門家の枠が VRAM に入りきらないとき（VRAM の上限、8〜16 GB のカード）: 層ごとの枠を「1 token に何回引かれるか」で配る。層 6〜17 は同じ重みを 1 token に 3 回通すので、そこの枠は 3 回効く。次の枠は、次の専門家が 1 byte あたり最も多く引かれる層へ（pack の `expert_counts.txt`、無ければこの機械の `expert_usage.txt` の割合 × 通る回数）。プロンプトに貸す tail は各層がそれぞれの分を出す（合計の byte は前と同じ）。profile がまだ無いとき（新しい pack の最初の起動）は前と同じ一様。ログ 1 行: `inkling: CUDA0 expert slots by lookups a token`。RTX 5090、4K プロンプト + 512 token、下書きなし、3 回の中央値: UD-Q4_K_XL を 12 GB に絞って decode 130.5 → 133.7 tok/s、プロンプト 1,517 → 1,901、8 GB で 88.2 → 101.3、プロンプト 1,071 → 1,148。UD-IQ3_XXS を 8 GB で 135.8 → 139.8、プロンプト 1,674 → 1,781、12 GB（128 のうち 114 枠）は変わらない。全部 VRAM なら何も変わらない（同じ token）。変わるのは専門家をどこから読むかだけで、`STRATA_DETERMINISTIC=1` と同じ `STRATA_GLM_USAGE` のファイル（全部の専門家を GPU が計算）では 12 / 8 GB とも v1.3.220 と同じ token。CPU レーンを使うと token は変わりうる（そこでは前から回ごとに変わる）。`0`: 前の配り方 |
| `STRATA_INK_KV_LEND` | 1 | Inkling 2 Mini を CUDA の GPU 1 枚で、`--max-context` が `--kv-min`（32768）より大きいとき: KV lending。全文脈にわたる full 層のキャッシュ（48 回の層の適用のうち 16 回分の K / V）を elastic KV（`--kv-elastic`）に置き、プロンプト・token・verify window がその位置に来たぶんだけ VRAM を割り当てます。まだどの位置も届いていない部分には、1 層あたりの専門家のスロットを増やして置きます。KV がその場所を使う前に、そこの専門家は出ていき（より使われていない専門家の上へ、または RAM の層へ）、新しい会話になると KV の使っていない部分を専門家に戻します。変わるのは専門家をどこから読むかだけです: `STRATA_DETERMINISTIC=1` では lending なしと同じ token（RTX 5090 と RTX 3090 で、setup の context と 262144 の両方で md5 を確認）。RTX 3090（24 GB）、`--max-context 262144`、UD-Q4_K_XL、1,024 token: 最初の専門家のスロット 102 -> 163 / 層（KV が約 160K を超えるまで全専門家が VRAM）、drafter なしの decode は散文 91.7 -> 97.1 tok/s、コード 92.2 -> 97.1、日本語 92.3 -> 96.9、編集 92.6 -> 96.7、8K のコードのプロンプト 89.0 -> 92.9。短いプロンプトの最初の token まで 1.1〜1.6 秒 -> 0.36〜0.58 秒、8K のプロンプト 4.4〜4.8 -> 3.0〜3.3 秒。250K のプロンプトでは decode は同じ（40.6 -> 40.9、43.2 -> 43.4 tok/s、2 回の平均）、プロンプトは 0.5〜1.2% 長くなります（ランクを返す 2.2 秒、全体 153 秒のうち）。RTX 5090 の 262144（drafter は既定どおり on）: コード 241 -> 293、散文 187 -> 191。65536（setup の値）では全専門家がもともと VRAM にあるので貸すものがなく（`glm elastic: ... nothing borrows the KV's room`）、速さは同じです。ログ: 起動時に `glm elastic: ... KV on demand` と `the expert pool takes N elastic slots a layer`、増減のたびに 1 行。`0`（または `--kv-elastic 0`）: 起動時にキャッシュを全部取る、これまでどおり。`--parallel` が 2 以上、HIP、分割、unified memory ではこれまでどおりです |
| `STRATA_INK_PASSES` / `--ink-passes N`（エンジンのフラグ。設定の `args` に書く） | ファイルの `loop.count`（3） | opt-in、v1.3.230 から: ループの回数を変えて学習した Inkling の GGUF（`loop.varying`。Thinking Machines の研究用チェックポイント TML-d24-varloop-research、[ggml-org/TML-d24-varloop-research-GGUF](https://huggingface.co/ggml-org/TML-d24-varloop-research-GGUF)、IQ4_NL 17.6 GB / Q8_0 27.8 GB。`tools/iq_pack.py` で手でパックします）で、ループする層（6〜17 層）を 1 トークンあたり N 回（1〜3）回します。回数を減らすと、同じ答えが速く出るのではなく、別の、弱いモデルの出力になります。ほかのファイル（Inkling 2 Mini 本体など、`loop.varying` のないもの）は、ファイルの回数以外を読み込み時に断ります。Q8_0 の重みで transformers の計算を float64 で書いた参照と比べました（513 トークン、同じ回数の参照との KL: 3 回 0.0072、2 回 0.0059、1 回 0.0035。ほかの回数の参照とは 0.06〜0.18）。RTX 5090、IQ4_NL、4K のプロンプト + 512 トークン、3 回の中央値、drafter なし、3 / 2 / 1 回: 生成 198.7 / 266.1 / 404.1 tok/s、プロンプト 5,709 / 7,174 / 9,567 tok/s。16 GB に抑えると 146.7 / 189.2 / 256.7。失うもの（3,071 位置、3 回との比較、どちらも Q8_0）: KL 0.053 / 0.119（日本語 0.059 / 0.144）、最上位のトークンが同じ割合 90.9% / 85.1%、nll +2.1% / +5.9%。日本語の事実（666、1 回ずつ）は 3 / 2 / 1 回で 573 / 569 / 563、コードのテストは 5/5、5/5、4/5（1 題は長すぎて途中で切れた）。unsloth の Inkling 2 Mini 用 DSpark drafter は 3 回なら使えます（同じトークン。コード 197.5 -> 239.7、編集 196.3 -> 287.9 tok/s、散文と日本語は -1% / -4%）。1 回・2 回では読み込まれず（48 回の層の適用から値を取るため）、drafter なしで動きます |
| `STRATA_INK_PARALLEL` / `--parallel` | 1 | Inkling 2 Mini、`--serve`: まとめて decode するリクエストの数（`N`、または `auto`: 全 expert が VRAM に残り、3 GB とプロンプト経路の領域が余る範囲で最大 8。それより大きい `N` はそこまで減らす）。実行設定の `"parallel"`。[複数のリクエストを同時に](#複数のリクエストを同時にparallelinkling-2-miniベータ) を参照 |
| `STRATA_PAR_CHUNK` | プロンプト経路の chunk | `"parallel"` が 2 以上: 他のリクエストが decode 中のとき、decode の合間に読むプロンプトのトークン数（`STRATA_PAR_PREFILL_MB` 2048 の 32 GB のカードで 1,280）。小さくすると走っているストリームの止まる時間が短くなり、プロンプトは遅くなる。また長いプロンプトの区切りがほかの decode の有無で変わるので、答えの最後のビットも変わりうる |
| `STRATA_PAR_YIELD` | 8 | `"parallel"` が 2 以上: 他のリクエストが decode 中に読むプロンプトの chunk の中で、48 層のこの数ごとにそれらの decode を 1 ステップ挟む（chunk の和は変わらない）。小さいほど止まりは短く、プロンプトは遅い（4: p99 23 ms、8K 1.84 s。12: 48 ms、1.31 s）。0: 無効（chunk 全部のあと `STRATA_PAR_SHARE`） |
| `STRATA_PAR_SHARE` | 0（`STRATA_PAR_YIELD=0` なら 0.5） | `"parallel"` が 2 以上: プロンプトの chunk のあと、その chunk にかかった時間のこの割合だけ走っているリクエストを decode してから次の chunk へ（0: chunk の間に decode 1 ステップ） |
| `STRATA_PAR_SNAP_ASYNC` | 1 | `"parallel"` が 2 以上: 読み終えたプロンプトの会話（その lane の次のリクエスト用）を、他のリクエストの decode 中にコピー用 stream でホストへ写す。そのリクエスト自身はコピーが終わってから始まる。0: decode の stream で（全ストリームが待つ。8K の会話で約 75 ms） |
| `STRATA_PAR_PREFILL_MB` | 2048 | `"parallel"` が 2 以上: プロンプト経路専用の VRAM 領域（MB）を起動時に確保し、expert pool の尾を借りない。借りると尾の expert が RAM へ行って戻り、その間ほかのリクエストが待った（40 トークンのプロンプトで約 150 ms）。0: 1 本のときと同じく借りる |
| `STRATA_PAR_TRACE` | 未設定 | `1`: プロンプトの chunk ごとに、各段階の時間（lane の切り替え、会話の復元かリセット、読み込み、snapshot）を 1 行出す |
| `STRATA_INK_FP4ACT` | 0 | Inkling 2 Mini のプロンプト、**丸めが変わる opt-in**（CUDA の sm_120 = RTX 50 シリーズだけ。既定のビルドにある sm_120a のコードを使う）: NVFP4 の専門家（層 0〜19。Q8_0 の層 20〜23 は MMQ のまま）を、活性も FP4 にしてブロックスケールの FP4 テンソルコアで。gate/up は専門家のスケールと SwiGLU まで 1 本の積で。`1`: 値ごとに FP4 1 項（16 値ごとの UE4M3 スケールの下の E2M1、行ごとに float のスケール 1 つ）。`2`: 2 項（1 項目の残差を同じ形で量子化、x ≈ q1 + q2、約 8 bit）。既定の `0` は今までの exact な int8 経路（bit まで同じ）。RTX 5090、UD-Q4_K_XL、server、16K プロンプト、6 回の中央値: prose 9,075 → 13,122 tok/s（`1`、+45%）/ 11,798（`2`、+30%）、code 9,064 → 13,117 / 11,792。プロンプト経路の KL（llama.cpp の Q8_0 参照、3,071 位置。括弧内は日本語の 1/3）: exact 0.0056（0.0059）、`1` 0.0141（0.0144）、`2` 0.0059（0.0077）。top-1 は 96.9% / 95.5% / 96.7%。decode、verify window、DSpark は変わらない。ほか（HIP、ほかの GPU）は stderr に 1 行出して exact な経路 |
| `STRATA_Q4X_FP4ACT` | 0 | RadixArk の NVFP4 チェックポイントから作った Qwen4-35B-A3B（`tools/q4_nvfp4_convert.py`、v1.3.249）のプロンプト、**丸めが変わる opt-in**、CUDA の sm_120 だけ: NVFP4 のエキスパートを、`STRATA_INK_FP4ACT` と同じく活性も FP4 にして計算（`1` は FP4 1 項、`2` は 2 項）。勧めません: RTX 5090 で 4K プロンプト 3,452 tok/s（5 回の中央値）→ 3,579（3 回の中央値）、+3.7% に対し、厳密な経路と比べたプロンプト経路の KL（4K プロンプトの最後の 512 位置）が 0.493（`1`）/ 0.306（`2`）、同じトップ 84.3% / 87.9%。decode は変わらない。既定の `0` は厳密な int8 経路。使えない形のときは理由を 1 行出して厳密な経路で動く |
| `STRATA_DS4_SPEC_GROUP` | 窓の半分 | pipelined の窓の 1 グループの列数（v1.3.43）。既定は ceil(T / 2) 列ずつの 2 グループ |
| `STRATA_DS4_WIN_COLS` | オン | 窓のグループで、VRAM にある expert の gate/up と down を列ごとではなく全列まとめて 1 回ずつ起動する（v1.3.43。ビット一致: `STRATA_DS4_WIN_COLS_CHECK=1` で 16 グループに 1 回、列ごとの起動と照合）。`0`: 列ごと |
| `STRATA_GLM_HC_COLS` | オン | DeepSeek V4.1 の先読みを確かめる窓で、mHC の読み出し（残差への書き込み、ゲート、正規化）を列ごとではなく全列まとめて 1 回で起動する（NVIDIA。ビット一致: `hc_cols_parity`）。0 = 列ごとに起動 |
| `STRATA_GLM_CPU_MULTI` | オン | batched の窓で、1 層ぶんの CPU レーンの expert を全列まとめて 1 回で計算し、重みの行は全列で 1 回だけ読む（v1.3.43。ビット一致）。`0`: 列ごと |

コンテキスト長は `--max-context` で決める。DeepSeek V4 の学習は 1M トークンだが、既定は 65536 で、131072（125K の
prompt）まで測った。アテンションのキャッシュは小さい（65536 で 0.44 GB）が、prompt 用のバッファはコンテキストに
比例して増える。

## llama.cpp との照合

`tools/dsv4_logits_dump.cpp` は、トークン列に対する llama.cpp の logits を書き出す（`deepseek4` に対応した llama.cpp に
対してビルドする）。エンジンの `STRATA_GLM_SCORE` モードで、エンジン自身の logits と比べられる。手順と結果は
[docs/deepseek4/PORT.md](deepseek4/PORT.md)。UD-Q2_K_XL では、3000 トークンで KL 0.009、次トークンの的中率も同じだった。

## うまくいかないとき

- **ビルドが `mma with block scale not supported on .target sm_120` で止まる** - `-DCMAKE_CUDA_ARCHITECTURES=120a` で
  構成し直す。
- **`the engine exited before it was ready`** - エンジンのログ（設定の `log`）を見る。RAM 層の確保でメモリが足りないなら、
  `STRATA_GLM_RAM_GB` を下げるか `STRATA_GLM_RAM_HEADROOM_GB` を上げる。
- **`refers to missing files` や `pack:` のエラー** - pack は、作ったときの 3 つのシャードと同じ場所に置く必要がある。
  シャードを移したら作り直す。
- **思考が一言で止まって回答が始まる** - `max_tokens` が小さすぎる（上の「思考」を参照）。
- **遅く、SSD がずっと動いている** - エキスパートに対して RAM + VRAM が足りない。ほかのプログラムを閉じるか、RAM を増やす。
- **ポートが使われている** - 別のサーバーが動いている。`--port` で変える。

## 制限

- MTP のドラフトはない。この GGUF には MTP ブロックがない。DeepSeek の DSpark ドラフトモデルは v1.3.43 から使える
  （`--dspark`、GPU 1 枚。[DSpark のドラフトモデル](#dspark-のドラフトモデルdeepseek-v4-flash)）。使わないときの投機デコードは、
  文章自体から候補を作る（`STRATA_DS4_SPEC`）。
- 会話スロット（`STRATA_GLM_SLOTS`）は DeepSeek V4 では無効。直前の会話の再利用は動く。
- 画像は扱わない（ここでは DeepSeek V4 Flash はテキストのみ）。
- 複数 GPU: 層の分割は動く（「複数の GPU」）が、遅い 2 枚目を足しても速い 1 枚 + iGPU レーンには
  届かない。そのとき `auto` は速いカード 1 枚で動かす。Windows は DeepSeek V4 では未確認。
- `./abyss.sh`（Maya から引き継いだインストーラ）は GLM 用。DeepSeek V4 は `./setup-deepseek.sh`。DeepSeek V4.1 は
  `./setup-deepseek.sh --model v41`（zephel01 の LDLQ GGUF）か手作業（[docs/deepseek41/README.md](deepseek41/README.md)）。
- DeepSeek V4.1: モデル自身の MTP 層でのドラフトはない（MTP 層を持つ GGUF がない。v1.3.53 からの DSpark ドラフター（任意）が
  代わり）。層の分割、会話のディスク保存はまだない。prompt のアテンションは v1.3.60 からまとめて計算する。v1.3.31 までは、
  コンテキストの 16,385 トークン目で落ちた（8K を超えるとアテンションの行選びも崩れていた）。長い会話には v1.3.32 以降を使う。
