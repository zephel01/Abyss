# Inkling 2 Small（ベータ）

English: [README.md](README.md)

Thinking Machines の [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small)（Apache-2.0）: 594B
パラメータ、1 トークンで約 17B が動きます。48 層（40 層がスライディング窓、8 層が全文脈）、hidden 4,608、GQA 48 / 8
ヘッド、1 層 384 専門家のうち 8 個。Abyss は [peasantsmith の IQ2_XXS-mix GGUF](https://huggingface.co/peasantsmith/Inkling-2-Small-GGUF)
（150.0 GB、4 分割。gate / up は IQ2_XXS、down は IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS、attention は Q8_0）を NVIDIA の
GPU 1 枚で動かします。VRAM と RAM 層に入らない専門家は SSD から読みます。テキストだけ、ドラフタはまだありません。

```sh
./setup-deepseek.sh --model inkling2small --download-model   # Inkling-2-Small-IQ2_XXS-mix-0000{1..4}-of-00004.gguf（150.0 GB）
```

setup は計測したときのコミット（`929dc580`）のファイルを取り、SHA-256 を確かめます。設定は 64K 文脈、RAM 層は RAM − 34 GB
（`STRATA_GLM_RAM_GB`。V4.1 / Hy4 と同じ。RAM 123 GB の PC で 89）、サンプリングはモデルのもの（temperature 1.0、top_p 1.0）
です。1 トークンの専門家 384 回のうち 2〜5 回は SSD から読むので、ファイルは速い NVMe に置いてください。

## ファイル

この GGUF は llama.cpp PR #32187 の `inkling2` レイアウトで、llama.cpp の master が読む形（Mini のファイルの形）とは違います。
テンソルとキーの名前、短い畳み込みの残差と出力スケールがタップに畳み込まれていること、全文脈層の動的タップが前もって
スケールされていること、相対位置の射影が `[d_rel][extent]` で入っていること、gate と up が別のテンソルであること、が違います。
`tools/iq_pack.py` は F32 のテンソルを master の名前と形で書くので、エンジンの Inkling カーネルは Mini と同じように読めます。
畳み込みはチェックポイントの BF16 のタップに戻し（書いた値を畳み込み直すとファイルのバイトと 1 ビットまで同じになることを
1 つずつ確かめます）、動的タップは 3 倍、射影は転置します。パックは 0.4 GB（F32 のテンソル。残りは分割ファイルから読みます）。
エンジンは PR のハイパーパラメータ名を読み、出力ヘッドは最初の 200,058 行を使います（ファイルの語彙はパディング込みです）。

## 正しさ

PR #32187 入りの llama.cpp はここでは使っていません。確認は、モデルの定義から書いた float64 の参照（Abyss-tools の
`bench/ink2s/ref_ink2s.py`。GGUF を PR の形のまま自分で読み、重みは gguf-py で戻します）で、17 トークンの英文を
teacher forcing で通しました。エンジンのトークン経路（`STRATA_DETERMINISTIC=1`）と比べて、16 位置中 16 位置でトップ 1 が同じ、
KL 平均 0.010、最大 0.038（エンジンの FP16 KV と q8_1 の活性値 対 float64 の差）。貪欲生成の答えは英語・日本語とも妥当です。

## 速さ

RTX 5090（PCIe Gen4 x4、32 GB）、RAM 123 GB、モデルはルートの NVMe、iGPU オフ、`--prefill auto`、512 トークン、
3 回の中央値（毎回起動し直し）:

| プロンプト | 文脈 | RAM 層 | decode | プロンプト |
|---|---|---|---:|---:|
| 4K（4,030 トークン） | 8K | 89 GB | 34.2 tok/s | 426 tok/s |
| 4K | 64K | 89 GB | 31.2 tok/s | 409 tok/s |
| 4K | 64K | 80 GB | 28.9 tok/s | 381 tok/s |
| 8K（8,024） | 64K | 89 GB | 30.8 tok/s | 636 tok/s |
| 32K（32,024） | 64K | 89 GB | 28.8 tok/s | 1,539 tok/s |

decode を決めているのは CPU レーン（1 トークンで RAM 層の専門家 160〜178 個、31〜36 ms のうち 16〜19 ms）と SSD
（1 トークン 2〜5 回）です。専門家の読み出しの 52〜59% が VRAM に当たります。hidden 4,608 は融合したトークン経路と
トークンのグラフを通ります（これまでは n_embd 4,096 以下だけ）: `STRATA_INK_FUSE=0` 比 32.4 → 34.2 tok/s（4K、文脈 8K）、
トークンは同じです（`STRATA_DETERMINISTIC=1` で md5 確認）。CPU レーンを使うと出力は回ごとに変わります（それを使う他のモデルと同じ）。

## サーバ

`serve/server.py` は Small のチャットテンプレート（PR のもの。ツールは OpenAI の形だけ、`effort_text` マクロ）を Inkling の
テンプレートとして読みます。effort 0（思考オフ）で Small は思考メッセージを書かず、答えがすぐ `<|content_text|>` で始まります
（Mini は短いのを書きます）。サーバはそのトークンをエンジンに `think_skip=` で渡すので、終わりのガードと思考の予算はその答えに
手を出しません（以前はガードが答えの終わりを「答えなし」と取って答えが 2 回出て、予算がコードの答えを途中で閉じていました）。
サーバ経由で英語・日本語・コード・ツール呼び出しを思考オン／オフで確認、Mini の答えは変わりません。

思考オフでも、Inkling は短いメモを 1 つ目の text メッセージに書き、2 つ目で答えることがあります。v1.3.231 からサーバは、その
ターンの最初の text メッセージを、改行・1,024 文字・ターンの終わりのどれかまで持っておきます。その前に（ツール呼び出しを挟まずに）
2 つ目の text メッセージが始まったら、持っていた分は答えにつなげずに理由づけ（OpenAI の `reasoning_content`、Anthropic の
thinking ブロック）として出します。1 メッセージの答えは前と同じバイト列です。ストリームでは最初の行が少し遅れて届くことがあります。

## まだのもの

- ドラフタ: repo の `Inkling-2-Small-MTP-BF16.gguf`（arch `inkling2-mtp`、3.4 GB）は Mini の DSpark と別物です
  （RoPE と文脈射影つきの密な 5 層が 8 か所のタップを読み、再帰型の Markov ヘッドを持つ）。まだ読めません。
- 画像（`mmproj`）、AMD の GPU、複数 GPU への層の分割、`--parallel`。
