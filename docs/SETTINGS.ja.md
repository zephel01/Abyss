# 設定ファイル

[English](SETTINGS.md)

Abyss の設定ファイルについては、このページにまとめています。初めて使う人向けに、次の順で説明します。
1. どのファイルがどこにあるか
2. 変えたいことはどこを書き換えるか
3. 書き換えたあと、どうすれば効くか

## 目次

- [セットアップと設定の違い](#セットアップと設定の違い)
- [変えたいこと別の早見表](#変えたいこと別の早見表)
- [ファイルの場所](#ファイルの場所)
- [いま使っている設定ファイルを見つける](#いま使っている設定ファイルを見つける)
- [書き換える手順](#書き換える手順)
- [設定ファイルの中身（実例）](#設定ファイルの中身実例)
- [すべての項目](#すべての項目)
- [Abyss が自分で書き換える項目](#abyss-が自分で書き換える項目)
- [そのほかのファイル](#そのほかのファイル)

## セットアップと設定の違い

| | セットアップ | 設定 |
| --- | --- | --- |
| いつ | 最初に 1 回（モデルを足すときにもう 1 回） | そのあと、必要なときにいつでも |
| すること | PC の確認、エンジンのビルド、モデルのダウンロード、pack の作成、**設定ファイルと起動スクリプトを書き出す** | 書き出された設定ファイルを開いて書き換え、サーバーを再起動する |
| 説明 | [MANUAL: まとめてセットアップ](MANUAL.ja.md#まとめてセットアップ) | このページ |

セットアップが最後に書き出すファイルが、このページで扱う「設定ファイル」です。セットアップをもう一度実行しても、すでにある
設定ファイルはそのまま残ります（書き直すのは `--rewrite-config` を付けたときだけです）。

## 変えたいこと別の早見表

ここでの「設定ファイル」は、Abyss フォルダーにある `abyss-<名前>.json` です。

| 変えたいこと | 書き換える場所 |
| --- | --- |
| コンテキストの長さ | 設定ファイルの `"args"` の `"--max-context"` の次の数字。ダッシュボードから変えても、ここに保存されます |
| 答えのランダムさ（temperature など） | 設定ファイルの `"sampling"` |
| 思考の既定の深さ | 設定ファイルの `"reasoning_effort"` |
| ポート番号 | 設定ファイルの `"port"` **と** 起動スクリプト `run-abyss-<名前>.sh` の `"--port"` の両方 |
| 他の PC から接続する | 設定ファイルに `"host": "0.0.0.0"` と `"api_key": "<合言葉>"`（必ず両方） |
| 使う GPU | 設定ファイルの `"gpu"`（AMD は `"gpu_pci"` も） |
| 無検閲化 | 設定ファイルの `"uncensor"`（[UNCENSOR](UNCENSOR.ja.md)） |
| エンジンの細かい調整（RAM の使い方など） | 設定ファイルの `"env"`（変数の一覧は [MANUAL: 設定項目](MANUAL.ja.md#設定項目)） |
| API が返すモデル名 | 設定ファイルの `"model_name"` |

どれも、書き換えたあとに**サーバーの再起動**が必要です（[書き換える手順](#書き換える手順)）。

## ファイルの場所

`git clone` した場所を `~/llm/apps/Abyss` とした場合の配置です。セットアップは、その隣に `Abyss-data` と `Abyss-tools` を作ります。

```
~/llm/apps/
├── Abyss/                                  プログラム本体（git で更新する）
│   ├── abyss-dsv4-q2_k_xl.json             ★ 設定ファイル（setup-deepseek.sh が書き出す）
│   ├── run-abyss-dsv4-q2_k_xl.sh           　 その起動スクリプト
│   ├── abyss-dsv4-q2_k_xl.log              　 エンジンのログ
│   ├── abyss-dsv4-q2_k_xl.shared-settings.json   チャット画面の共有設定（あれば）
│   ├── maya-<モデル>.json                   ★ 設定ファイル（GLM-5.3-Flash、./abyss.sh が書き出す）
│   ├── run-maya-<モデル>.sh                 　 その起動スクリプト
│   └── build/abyss                         エンジン（AMD は build-hip/abyss）
├── Abyss-data/models/...                   モデルのファイルと pack（数十〜数百 GB）
└── Abyss-tools/
    ├── abyss.sh                            起動・停止・状態確認（start | stop | restart | status | log | models）
    └── logs/
        ├── server-dsv4-q2_k_xl.log         サーバーのログ（abyss.sh log で見る）
        └── last-model                      最後に start したモデルの名前
```

ファイル名の `<名前>` は、セットアップで決まります。

| セットアップ | 設定ファイル | 起動スクリプト | 既定のポート |
| --- | --- | --- | --- |
| `./setup-deepseek.sh`（DeepSeek V4 / V4.1 とほかの `--model` すべて。GLM-5.3-Flash の自作 GGUF も） | `abyss-<名前>.json`。名前の既定は `<モデル>-<量子化>`（例: `abyss-dsv4-q2_k_xl.json`、`abyss-raon-q4_k_m.json`、`abyss-glm-32g96g.json`）。`--name` で変えられる | `run-abyss-<名前>.sh` | 8082 |
| `./abyss.sh`（GLM-5.3-Flash） | `maya-<モデル>.json`。AMD では `maya-<モデル>-hip.json` | `run-maya-<モデル>.sh`（Windows は `.bat`） | 8080 |
| 手で作る（[MANUAL: 設定と起動](MANUAL.ja.md#設定と起動)） | 好きな名前。Abyss フォルダーに置く | なし（`serve/server.py --config <file>` で起動） | 自分で指定 |

モデルを複数入れると、モデルごとに設定ファイルと起動スクリプトが 1 組ずつできます。

## いま使っている設定ファイルを見つける

起動スクリプトと設定ファイルは、名前で対応しています。`run-abyss-X.sh` が使うのは `abyss-X.json` です。

```sh
../Abyss-tools/abyss.sh models
```

表示の例:

```
* dsv4-q2_k_xl           ポート 8082
> dsv41-iq2xxs           ポート 8082
(* 起動中  > 最後に start したモデル。start / restart でモデル名を省くとこれを使う)
```

この例で起動中なのは `dsv4-q2_k_xl` なので、設定ファイルは `~/llm/apps/Abyss/abyss-dsv4-q2_k_xl.json` です。

確実に知りたいときは、起動スクリプトの中を見ます。`--config` の次に書いてあるのが、その設定ファイルです。

```sh
grep -o -- '--config" "[^"]*' ~/llm/apps/Abyss/run-abyss-dsv4-q2_k_xl.sh
```

## 書き換える手順

1. **バックアップを取る**: `cp abyss-dsv4-q2_k_xl.json abyss-dsv4-q2_k_xl.json.bak`
2. **テキストエディターで開いて書き換える**。JSON なので、次の点に気をつけてください。
   - 文字列は `"` で囲む（数字や `true` / `false` は囲まない）
   - 項目と項目の間に `,` を入れる。最後の項目の後ろには `,` を付けない
   - `"args"` の中は、オプションとその値を別々の文字列にする（`"--max-context", "65536"`）
3. **サーバーを再起動する**: `../Abyss-tools/abyss.sh restart`（GLM の場合は止めてから `./run-maya-<モデル>.sh`）
4. **ログで確かめる**: `../Abyss-tools/abyss.sh log` でサーバーのログ（`Abyss-tools/logs/server-<名前>.log`）が見られます。
   JSON の書き間違いや、起動しなかった理由はここに出ます。エンジンの詳しいログは、設定ファイルの `"log"` に書いたファイル
   （`Abyss/abyss-<名前>.log`）にあります。

動かなくなったら、手順 1 のバックアップに戻してください。

## 設定ファイルの中身（実例）

`./setup-deepseek.sh` が書き出す設定ファイルの例です（AMD の GPU、DSpark ドラフターあり）。

```json
{
 "exe": "/home/you/llm/apps/Abyss/build-hip/abyss",
 "args": ["--glm-pack", "/home/you/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-Q2_K_XL/pack",
          "--max-context", "65536", "--prefill", "auto"],
 "cwd": "/home/you/llm/apps/Abyss",
 "tokenizer": "/home/you/llm/apps/Abyss-data/models/unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-Q2_K_XL/pack/tokenizer",
 "model_name": "deepseek-v4-flash",
 "gpu": [0],
 "sampling": {"temperature": 1.0, "top_p": 0.95},
 "port": 8082,
 "log": "/home/you/llm/apps/Abyss/abyss-dsv4-q2_k_xl.log",
 "backend": "hip",
 "lib_dirs": ["/opt/rocm/lib"],
 "gpu_pci": ["0000:c7:00.0"],
 "env": {"STRATA_GLM_PREFILL_SUB": "1024", "STRATA_DS4_DSPARK": "/home/you/llm/apps/Abyss-data/models/bleysg/..."}
}
```

## すべての項目

**よく使う項目**

| 項目 | 意味 | 例 |
| --- | --- | --- |
| `exe` | エンジンの場所 | `".../Abyss/build/abyss"`（AMD は `build-hip/abyss`） |
| `args` | エンジンに渡すオプション。`--glm-pack` に pack のフォルダー、`--max-context` にコンテキスト長（トークン数）、`--prefill auto` はプロンプトをまとめて読む大きさ | 上の実例 |
| `cwd` | エンジンを動かすフォルダー | Abyss フォルダー |
| `tokenizer` | pack の中の `tokenizer` フォルダー（チャットテンプレートが入っている） | `".../pack/tokenizer"` |
| `model_name` | API が返すモデル名 | `"deepseek-v4-flash"` |
| `port` | サーバーのポート。起動スクリプトの `--port` と合わせる | `8082` |
| `log` | エンジンのログの書き出し先 | `".../abyss-<名前>.log"` |
| `sampling` | リクエストが指定しないときの既定値。`temperature`、`top_p`、`top_k`、`min_p`、`presence_penalty`、`repetition_penalty`、`frequency_penalty`、`penalty_last_n`、`seed`。リクエストに書いた値が優先 | `{"temperature": 1.0, "top_p": 0.95}` |
| `reasoning_effort` | 思考の既定の深さ（`none`、`low`、`high`、`max`） | `"high"` |
| `thinking_budget` | 思考の上限トークン数（既定 32768、0 で上限なし） | `16384` |
| `env` | エンジンの細かい設定（環境変数）。一覧は [MANUAL: 設定項目](MANUAL.ja.md#設定項目)。例は RAM 123 GB の機械で RAM 層を固定する値（66。94 GB の機械なら 60。設定しなければ空き RAM から決まる） | `{"STRATA_GLM_RAM_GB": "66"}` |
| `uncensor` | 無検閲化のファイル（[UNCENSOR](UNCENSOR.ja.md)） | `".../dsv4.abl"` |
| `parallel` | Inkling 2 Mini: いくつのリクエストを同時に decode するか（`"auto"`: 全 expert が VRAM に残る範囲で最大 8。既定 1 = 1 本ずつ）。1 本ごとに自分の KV キャッシュを起動時に確保する（[MANUAL: 複数のリクエストを同時に](MANUAL.ja.md#複数のリクエストを同時にparallelinkling-2-miniベータ)）。ほかのモデルは無視する | `4` |

**GPU**

| 項目 | 意味 | 例 |
| --- | --- | --- |
| `gpu` | 使う GPU の番号。複数書くと層を分けて載せる（1 枚目が主）。番号の代わりにカードの UUID（先頭だけでも、1 枚に決まればよい）も書ける。UUID は `nvidia-smi -L` で表示される（AMD は `rocm-smi --showuniqueid`）。`build/abyss --list-gpus` は全カードの番号・UUID・PCI アドレスを表示する。番号はカードを付けたり外したりすると変わる（PCI バスが若い USB4 のカードが先になる）が、UUID は変わらない。セットアップは番号を書く | `[0]`、`[0, 1]`、`["GPU-88044da7"]` |
| `layer_split` | 複数 GPU のとき、2 枚目以降が受け持つ最初の層。既定は `"auto"` | `"18"`、`"16,32"` |
| `backend` | `"hip"` で AMD。省くと NVIDIA | `"hip"` |
| `gpu_pci` | AMD: GPU の PCI アドレス。再起動で GPU の番号が変わっても同じカードを使うため（セットアップが書く） | `["0000:c7:00.0"]` |
| `lib_dirs` | AMD: ROCm のライブラリの場所（セットアップが書く） | `["/opt/rocm/lib"]` |

**接続とセキュリティ**

| 項目 | 意味 | 例 |
| --- | --- | --- |
| `host` | 待ち受けるアドレス。既定 `127.0.0.1`（この PC からだけ）。`0.0.0.0` で他の PC からも接続できる | `"0.0.0.0"` |
| `api_key` | `/v1/*` に必要な合言葉（`Authorization: Bearer ...` か `x-api-key`）。カンマ区切りで複数。`host` を開けるときは必ず設定 | `"my-secret"` |
| `allow_shutdown` | `false`: `POST /api/shutdown`（エンジン暴走時などに別のプログラムからサーバーとエンジンを止める）を断る。既定は有効で、`api_key` を送れば可、キーが無ければこの PC からだけ可。Tailscale 越しなら `api_key` を設定する（[MANUAL](MANUAL.ja.md#使い方)） | `false` |
| `fit_max_tokens` | `true`：`max_tokens` が残りのコンテキストを超えたら縮めて受ける。書かないとき：Anthropic API（`/v1/messages`）は縮めて受け（`max_tokens` は必須の上限で、Claude Code はコンテキストに関係なくモデルの最大値 128K を送る）、OpenAI API は 400 で断る。`false`：どちらも断る | `true` |
| `mcp_servers` | チャット画面から使う MCP サーバー（Claude Desktop と同じ形式）。サーバーの秘密（`*TOKEN*`・`*KEY*`・`*SECRET*`・`*PASSWORD*`・`*AUTH*` という名前の環境変数と、パスワード入りのプロキシ URL）は MCP サーバーに渡さない。必要なものはそのサーバーの `"env"` に書くか、`"inherit_secrets": true` にする | `{"name": {...}}` |
| `installer` | セットアップが選んだもの（モデルと量子化。Monitor の表示名用）。セットアップが書き、判断には使わない | `{"quant": "UD-IQ2_XXS"}` |

**画像（セットアップが入れるのは GLM-5.3-Flash。DeepSeek V4.1 は手で設定、下記）**: `vision` に画像エンコーダーの設定が入ります（`exe`、`mmproj`、`model`、`gpu`、`resident`、`lazy`、
`threads`、`max_tokens`、`no_flash_attn`、`prep`）。`./abyss.sh` が書くので、通常は触りません。

知らない項目は無視されます。ただし `sampling` の値が間違っていると、サーバーは起動しません（設定の書き間違いで答え方が
黙って変わらないようにするためです）。

## Abyss が自分で書き換える項目

次の操作をすると、設定ファイルの一部が書き換わります。ほかの項目はそのまま残ります。

| 操作 | 書き換わる項目 |
| --- | --- |
| ダッシュボードでコンテキスト長を変える | `"args"` の `--max-context` |
| セットアップをもう一度実行する | `"lib_dirs"`（AMD、ROCm を入れ替えたとき）。`--dspark` / `--no-dspark` を付けたときは `"env"` の `STRATA_DS4_DSPARK` |
| `./setup-deepseek.sh --rewrite-config` | サーバーの設定（`"port"`、`"host"`、`"api_key"`、`"allow_shutdown"`、`"reasoning_effort"`、`"thinking_budget"`、`"fit_max_tokens"`、`"mcp"`、`"mcp_servers"`）**以外の全部**（そのほかに手で書き換えた内容は消えます。`--port` を一緒に付けると、そのポートになります） |
| `./abyss.sh --gpu-tune` | 速かったカーネルの選択を `"env"` に |
| `./abyss.sh --calibrate`（GLM） | `"env"` の `STRATA_GLM_PCIE_SHARE`、`STRATA_GLM_CPU_LANE` |

## そのほかのファイル

| ファイル | 中身 | 書き換えるか |
| --- | --- | --- |
| `Abyss/<設定ファイル名>.shared-settings.json` | チャット画面で決めた、他のアプリにも渡す既定値（`POST /settings`。temperature、無検閲化の入り切りなど） | 画面から変える。消すと既定に戻る |
| `Abyss/.abyss-gpu-tune-<GPU 番号>.json`、`Abyss/abyss-gpu-tune.txt` | `--gpu-tune` の測定結果と、issue に貼る報告 | 触らない |
| `~/.config/project-maya/calibration.json` | `--calibrate` の結果（PC・モデル・コンテキスト・GPU の PCIe リンクとドライバごと。カードを別のスロットに移したりドライバを更新すると古い結果は使われず、1 行で知らせる） | 触らない |
| `Abyss-tools/logs/last-model` | `abyss.sh start` で最後に起動したモデル名 | 触らない |
| `Abyss-tools/abyss.sh`、`common.sh` | 起動・停止の道具。セットアップのたびに最新になる（古いものは `.bak`） | 触らない |

### 各位置の対数確率

`STRATA_GLM_LOGPOS` に未使用の出力パスを指定すると、エンジンの `LOGPOS <カンマ区切りのトークンID>` が各位置の正解トークンと上位トークンの対数確率を記録します。モデルの状態はリセットされます。`STRATA_GLM_LOGPOS_TOPK` は記録する上位トークン数（既定 64）です。`STRATA_GLM_LOGPOS_PREFILL=1` はプレフィルが有効な単一デバイスの DeepSeek V4.1 でプロンプト経路を使用します。既定はトークン経路です。両経路の数値は異なる場合があります。

### DeepSeek V4.1 の画像

v1.3.277 から、`./setup-deepseek.sh` の DeepSeek V4.1 のキー（`v41`、`v41-gsq`、`v41-coder`、`v41-1214`、`v41-1214-gsq`、`v41-1214-ista-gsq`、`v41-1214-ud`、`v41-1214-abl`、`v41-1214-huihui`、`v41-1214-gsq-unc`、`v41-1214-gsq-hh`、`v41-1214-atomic`、`v41-1214-maya`、`v41-1214-e312`）はすべて、画像を使えるようにするかを聞きます（既定は「はい」。`--no-vision` で飛ばす）。チェックポイントごとの unsloth の `mmproj-BF16.gguf`（0.97 GB。コミットに固定し、大きさと SHA-256 を確かめる。`v41`、`v41-gsq`、`v41-coder` は 1017 のもの、1214 のキーは 1214 のもの。1214 は画像の塔を学習し直しているので、2 つのファイルは入れ替えられません）を `<data>/models/unsloth/<リポジトリ>/` に 1 つだけ置き、`strata-vision` を 1 回だけ作り（llama.cpp の画像ライブラリに `tools/vision/dsv41v_patch.py` で `deepseek41v` の変換器を足したもの。固定している llama.cpp はこれより古いため。10～20 分）、`vision` を書きます。`exe` はエンコーダー、`mmproj` はそのファイル、`model` は `<パック>/vision-vocab.gguf`（モデルのトークナイザーを、固定している llama.cpp が知っているアーキテクチャーの名前で書いたもの。`deepseek41` は知らないため）、`"gpu": true`、`"no_flash_attn": true` です（fp16 の注意では、1017 の塔で新聞のページの数行が llama.cpp 自身のエンコーダーに対してコサイン 0.63 までずれた。全精度なら 0.9995）。エンコーダーは画像が来たときに起動し、エンジンがエキスパートのキャッシュから貸す GPU メモリで動き（RTX 5090 で、画像 1 枚の上限 1,024 トークンのとき 6.5 GB）、その要求の画像が終わると止まります。画像 1 枚は最大 1,024 行になり、読む順に並びます（開始、格子の各行とその改行、終了）。

Abyss には DeepSeek V4.1 用の自前エンコーダーもあります（`abyss-vision`、`"prep": "dsv41"`。HIP でもエンジンと一緒にビルドされます。`src/vision/dsv41_vision.cu`）。手で設定するには、`args` に `--vision` を足し、`vision` に `abyss-vision` 実行ファイル、mmproj GGUF、語彙 GGUF（`vision-vocab.gguf`。`tools/abyss_setup.py` の `vision_vocab_gguf` でモデルのトークナイザーから作る）、`"prep": "dsv41"`、`"gpu": true`、`"max_tokens": 1024` を書きます。塔の重みはホスト RAM に置かれ、画像 1 枚ごとに約 476 MiB の GPU メモリを借りて符号化後に返します（1024 トークン上限）。AMD/HIP（`"backend": "hip"`）では、この自前エンコーダーに限り `lazy` が既定です。エンコーダーのプロセスは要求の最初の新しい画像で起動し、その要求の画像を符号化してプロンプトの前に止まります。キャッシュ済みの画像では起動しません。常駐させるには `"lazy": false` か `"resident": true` を書きます。他のエンコーダーは AMD/HIP でも既定はオンデマンドのままです（エンジンが GPU メモリを貸します）。`"lazy": true` を明示すると lazy にできます。NVIDIA で lazy にすると、エンジンが残した空き（476 MiB に足りないことが多い）しか使えず、メモリ不足になります。NVIDIA では既定のまま（エンジンがメモリを貸す方式）にしてください。lazy ではエンジンはエキスパートのプールを丸ごと保ち、文字だけの要求は変わりません。

`STRATA_GLM_VL_BIAS` は、画像の位置で専門家を選ぶときの偏り（`exp_probs_b_vl`。層数 × 専門家数、リトルエンディアンの F32、ヘッダーなし）のファイルを指します。指定がなければ、パックの横の `exp_probs_b_vl.f32` を読みます。これは GGUF に `exp_probs_b_vl.bias` があるとき `tools/iq_pack.py` が書き出します。セットアップが扱う V4.1 の GGUF（zephel01、unsloth、AtomicChat、orcarouter、peasantsmith のもの）にはすべて入っていて、値は 1017 も 1214 も同じです。どちらも無ければモデルは普通に起動し、画像つきの要求は断られ、セットアップも画像を設定しません。画像の位置では、この偏りで専門家を選び、Engram は何も足しません。文字の位置は変わりません。NVIDIA、GPU 1 枚だけです。HIP のビルドでは画像は使えません。

### Gemma 4 26B-A4B の画像

v1.3.278 から、`./setup-deepseek.sh --model gemma4` は画像を使えるようにするかを聞きます（既定は「はい」。`--no-vision` で飛ばす）。unsloth の `mmproj-BF16.gguf`（1.19 GB。GGUF と同じコミットに固定し、大きさと SHA-256 を確かめる）を `<data>/models/unsloth/gemma-4-26B-A4B-it-GGUF/` に置き、`strata-vision` を 1 回だけ作り（llama.cpp の画像ライブラリ。固定している llama.cpp には `gemma4v` の変換器が入っていて、`tools/vision/gemma4v_patch.py` が活性化関数、縮小のしかた、既定の大きさを、その後の llama.cpp と同じにします。10～20 分）、`vision` を書きます。`exe` はエンコーダー、`mmproj` はそのファイル、`model` はモデル自身の GGUF（エンコーダーは語彙だけを読みます）、`"gpu": true`、`"max_tokens": 280` です。画像 1 枚は 70～280 行になります（HF のプロセッサーの既定と同じ。縮小後の 48 x 48 ピクセルごとに 1 行）。大きな画像を細かく読ませたいときは `"max_tokens"` を 560 か 1120 にします（遅くなります。1 行がプロンプトの 1 トークンで、プロンプトと同じ速さで読むため）。エンコーダーは画像が来たときに起動し、エンジンがエキスパートのキャッシュから貸す GPU メモリで動き（RTX 5090 で 280 行のとき 2.2 GB、1,120 行のとき 2.8 GB）、その要求の画像が終わると止まります。プロンプトの中の画像は `<|image>`、画像の行、`<image|>` です。スライディングウィンドウの層では、画像の行は同じ画像の後ろの行も読みます（モデルが学習したとおり。エンジンは 1 枚の画像の行をまとめて読みます）。文字だけの要求は変わりません。NVIDIA、GPU 1 枚だけです。HIP のビルドでは画像は使えません。

### NemoChonk-Nano の画像

v1.3.279 から、`./setup-deepseek.sh --model nemochonk-nano-ud`（NemoChonk-Nano のほかのキーも同じ）は画像を使えるようにするかを聞きます（既定は「はい」。`--no-vision` で飛ばす）。unsloth の `mmproj-BF16.gguf`（3.38 GB。GGUF と同じコミットに固定し、大きさと SHA-256 を確かめる）を `<data>/models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/` に置き、`strata-vision` を 1 回だけ作り（llama.cpp の画像ライブラリ。固定している llama.cpp には `pixtral` の変換器が入っていて、`tools/vision/nemochonkv_patch.py` がこのモデルの前処理を、その後の llama.cpp と同じように足します。10～20 分）、`vision` を書きます。`exe` はエンコーダー、`mmproj` はそのファイル、`model` はパックの `vision-vocab.gguf`（モデルのトークナイザーを、固定している llama.cpp が知っているアーキテクチャの名前で書いたもの。エンコーダーは語彙だけを読みます）、`"gpu": true`、`"max_tokens": 2116` です。画像 1 枚は 28 x 28 ピクセルごとに 1 行と、格子の 1 行ごとに 1 行になります。640 x 488 の画像は 431 行、550 x 368 は 293 行です。小さい画像は拡大しません。長辺が 1,540 ピクセルを超える画像は 1,540 に縮め、画像トークンが 2,116 個（46 x 46。llama.cpp の既定の上限）を超える画像はそこまで縮めます（1920 x 1464 は 2,119 行）。`"max_tokens": 3025` がモデル自身の上限です（1540 x 1540）。小さい数にすると大きな画像が小さくなります。1 行がプロンプトの 1 トークンで、プロンプトと同じ速さで読みます。エンコーダーは画像が来たときに起動し、エンジンがエキスパートのプールから貸す GPU メモリで動き（RTX 5090 で、画像トークン 2,116 個のとき測定値 4.9 GB、貸すのは 5.8 GB。その間、プールのその部分のエキスパートは RAM 層から使います）、その要求の画像が終わると止まります（RTX 5090 で、新しい画像のある要求 1 回につき 2～3 秒。同じ画像をもう一度送っても、エンコードし直しません）。プロンプトの中の画像は、1 行につき `[IMG]` 1 つ、最後に `[IMG_END]` です。行は文字と同じように順に読みます。文字だけの要求は変わりません。NemoChonk-Nano のどのキーもこの 1 つのファイルを使います。画像の塔は元のモデルのもので、テキストの量子化では変わらないためです（ggml-org と lmstudio-community のリポジトリには独自の mmproj がありますが、セットアップは使いません。AtomicChat のリポジトリにはありません）。AtomicChat のファイルで画像を使うには Mistral のチャットテンプレートが必要で、セットアップがパックに入れます。NVIDIA、GPU 1 枚だけです。HIP のビルドでは画像は使えません。

### Hy4-flash の画像

v1.3.277 から、`./setup-deepseek.sh --model hy4` は画像を使えるようにするかを聞きます（既定は「はい」。`--no-vision` で飛ばす）。AngelSlim の `mmproj-Hy4-flash-bf16.gguf`（1.04 GB。固定し、大きさと SHA-256 を確かめる。peasantsmith の Maya の mmproj と同じ塔を全精度で持つ）をダウンロードし、`strata-vision` を 1 回だけ作り（`tools/vision/hy4v_patch.py` 入り）、`vision` を書きます。`model` は `<パック>/vision-vocab.gguf`（トークナイザーを qwen2vl の名前で書いたもの。エンコーダーが画像を格子として並べるため）、`"gpu": true` です。行は M-RoPE の格子に、改行の列つきで置かれ、その前後はチャットテンプレート自身の画像の目印です。エンコーダーは画像が来たときに起動し、エンジンが貸す GPU メモリで動きます（RTX 5090 で、4,096 画像トークンのとき 2.5 GB）。NVIDIA、GPU 1 枚だけです。

### Muse-Glimmer-1.5-30B の画像

v1.3.279 から、`./setup-deepseek.sh --model muse-glimmer` は画像を使えるようにするかを聞きます（既定は「はい」。`--no-vision` で飛ばす）。unsloth の `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`（3.85 GB。GGUF と同じコミットに固定し、大きさと SHA-256 を確かめる）を `<data>/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/` に置き、`strata-vision` を 1 回だけ作り（llama.cpp の画像ライブラリ。固定している llama.cpp には `muse-glimmer` の画像タワーが入っていて、`tools/vision/musev_patch.py` がこのファイルを読めるようにします。変換器の名前 `muse-glimmer-1.5`、パッチ埋め込みの 2 つのカーネル、それに位置の表の引き伸ばしかたと既定の大きさをその後の llama.cpp と同じに。10～20 分）、`vision` を書きます。`exe` はエンコーダー、`mmproj` はそのファイル、`model` はパックの `vision-vocab.gguf`（モデルの語彙を、固定している llama.cpp が読めるアーキテクチャ名で入れたもの）、`"max_tokens": 1024` です。画像は 28 x 28 ピクセルごとに 1 行、最大 1,024 行になります（大きい画像は縮小します。640 x 488 のページは 374 行）。大きな画像を細かく読ませたいときは `"max_tokens"` を 4096 まで上げられます（遅くなります。1 行がプロンプトの 1 トークンで、エンコーダーの GPU メモリも 4.1 GB から 5.9 GB に増えます）。Muse-Glimmer は密なモデルで、エンコーダーに貸せるエキスパートのキャッシュがありません。そこでセットアップがエンコーダーの置き場所を決めます。ファイル、エンコーダー、64K のコンテキストが全部入る GPU（32 GB の GPU で UD-Q4_K_XL。モデルの 19.9 GB の横にエンコーダーの 4.6 GB）では GPU に常駐します（`"gpu": true, "resident": true`。画像 1 枚は 0.05～0.3 秒）。入らないときは CPU で動きます（`"gpu": false`）。新しい画像は 16 コアの CPU で 250～370 行なら 4～6 秒、972 行で 17 秒かかりますが、1 回だけで（行はキャッシュします）、テキストは画像なしのときと同じ速さです。24 GB の GPU と、32 GB の GPU での Q8_0 はこちらになります。そこでエンコーダーを常駐させると、エンジンは FFN の一部を RAM に置くからです（RTX 5090 で測定: UD-Q4_K_XL を 24 GB に絞ると 95 tok/s が 61 に、Q8_0 は 56 が 41 に）。変えたいときは設定の `gpu` / `resident` を書き換えます。DFlash-2 ドラフター（`STRATA_MUSE_DFLASH`、3.1 GB）は、32 GB の GPU なら UD-Q4_K_XL と常駐のエンコーダーの横に入ります（使用 27.9 GB、回答は同じ）。32 GB で Q8_0 のときは、画像なしのときと同じくドラフターを外します。プロンプトの中の画像は `<|image_start|>`、画像の行、`<|image_end|>` です。モデルは画像の行をテキストと同じように読みます（前から順に、テキストと同じ位置で）。NVIDIA、GPU 1 枚。v1.3.284 から、Muse-Glimmer のほかのキーも同じように画像を読みます。`muse-glimmer-meta` は Meta 自身の `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`（1.66 GB。行列は Q4_1 / Q8_0。常駐するエンコーダーは 4.6 GiB ではなく 2.5 GiB）、`muse-glimmer-unc`、`-chips` は上の unsloth のファイルを使います（AtomicChat のリポジトリの mmproj は同じファイルです）。v1.3.285 から、`muse-glimmer-abl` は orcarouter 自身の `mmproj-Muse-Glimmer-1.5-30B-abliterated-Q8_0.gguf`（2.06 GB。unsloth のテンソルの行列を Q8_0 にしたもの。常駐するエンコーダーは 4.6 GiB ではなく 2.9 GiB。リポジトリの BF16 のファイルは unsloth のものと 1 バイトも違いません）を使います。

### Qwen3.8-27B の画像

`./setup-deepseek.sh --model qwen38-27b` は、画像を使えるようにするかを聞きます（既定は「はい」。`--no-vision` で飛ばす）。unsloth の `mmproj-F16.gguf`（0.93 GB。大きさと SHA-256 を確かめる）をダウンロードし、`strata-vision`（llama.cpp の画像ライブラリ。初回だけ 10〜20 分）を作り、`vision` を書きます。`exe` はエンコーダー、`mmproj` は変換器のファイル、`model` はモデルの GGUF です（エンコーダーは語彙だけを読みます）。dense のモデルにはエンコーダーに貸すエキスパートのキャッシュがないため、モデルと文脈のほかに約 1.5 GB 空く GPU では `"gpu": true, "resident": true`（エンコーダーは GPU に置いたまま、約 1 GB）、空かなければ `"gpu": false`（CPU で動く。遅い）と書きます。画像は OpenAI の `image_url`、Anthropic の `image` ブロックで渡します。エンジンは画像の行をその 2 次元の格子に並べ（M-RoPE。回転の位置は GGUF の `qwen35.rope.dimension_sections` に従う）、画像のあとの文字はそこから続けます。文字だけの要求は変わりません。v1.3.277 から、派生モデル 2 つもそれぞれのリポジトリの BF16 の mmproj で同じように動きます（中身は unsloth の Qwen3.8-27B の mmproj と同じテンソル）。`qwen38-27b-cyber` と `bonsai27b` です。`bonsai27b` では、エンコーダーは GGUF のヘッダーの写し（隣に置く `<ファイル名>-vocab.gguf`）から語彙を読みます（llama.cpp は PTQ1_0 / Q2_0 の型を知らないため）。HIP のビルドでは画像は使えません。

### Qwen3.5 / 3.8 の MoE モデルの画像

v1.3.277 から、`./setup-deepseek.sh --model qwen38`（Qwen3.8-Flash-Next）、`--model qwen35`（Qwen3.5-122B-A10B）、`--model ornith35`、`--model cyber-tiel-35b`、`--model sensenova-loop-9b`（密でループするモデル。同じエンコーダーの形で幅 4096）も、Qwen4 と同じように画像を使えるようにするかを聞きます（既定は「はい」。`--no-vision` で飛ばす）。モデルの `qwen3vl_merger` の mmproj をコミットに固定してダウンロードし（大きさと SHA-256 を確かめる。Qwen3.8-Flash-Next と Qwen3.5-122B-A10B は unsloth の `mmproj-BF16.gguf`、各 0.91 GB。ornith-ai の `mmproj-Ornith-1.5-35B-BF16.gguf` と peculiar-ragdoll の `mmproj-BF16.gguf` は各 0.90 GB。SenseNova-Loop-9B は sensenova の `mmproj-SenseNova-Loop-9B-F16.gguf`、0.92 GB。guideboardlabs のリポジトリには無いため）、リポジトリのフォルダーに 1 つだけ置き、`vision` を書きます。`exe` は `abyss-vision`、`"gpu": true`、`"prep": "qwen3vl_merger"` です（サーバーが Qwen の前処理と同じように画像を縮める。縦横は 32 の倍数、65,536 画素以上）。エンコーダーは画像が来たときに起動し、エンジンがエキスパートのキャッシュから貸す GPU メモリで動き（RTX 5090 で、4096 画像トークンのとき約 2.9 GB）、その要求の画像が終わると止まります（SenseNova-Loop-9B は密なモデルで貸すキャッシュが無く、CPU で符号化します）。NVIDIA、GPU 1 枚だけです。配布しているビルド済みエンジンにはまだ `abyss-vision` が入っていません。

### Ling-3.2-air の画像

`./setup-deepseek.sh --model ling32air` は、画像を使えるようにするかを聞きます（既定は「はい」。`--no-vision` で飛ばす）。bartowski の `mmproj-Ling-3.2-air-f16.gguf`（0.87 GB）をダウンロードし、`vision` を書きます。`exe` は `abyss-vision` で、このモデル用に Abyss が自前で書いたエンコーダーです（`src/vision/abyss_vision.cu`。エンジンと一緒にコンパイルされ、llama.cpp のビルドは要らない）。`"gpu": true` と `"prep": "ling3vl"` も書きます（サーバーが画像をモデルの前処理と同じように縮めてからエンコーダーに渡す。縦横は 32 の倍数、画像トークンは `max_tokens` まで、既定 4096）。エンコーダーは画像が来たときに起動し、エンジンがエキスパートのキャッシュから貸す GPU メモリで動きます（RTX 5090 で、4096 画像トークンのとき 2.91 GB と測った）。その要求の画像が終わると止まります。画像は OpenAI の `image_url`、Anthropic の `image` ブロックで渡します。`tool_result` の中でも使えます。画像の行は Ling 独自の位置を取ります（HF の `get_rope_index`。格子は画像の位置を中心に置かれ、画像のあとの文字は 1 つ先の位置から続く）。文字だけの要求は変わりません（前と同じトークン）。今は NVIDIA だけです。配布しているビルド済みエンジンにはまだ `abyss-vision` が入っていないので、画像にはコンパイルしたエンジンが要ります。
