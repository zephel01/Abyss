# abyss-metal（Apple シリコン版、試験版）

Abyss の Apple シリコン（Metal）用エンジンです。Qwen4-35B-A3B（UD-Q4_K_XL）と engram（PLE）を Mac の GPU で動かし、Abyss 共通の `serve/server.py` から OpenAI 互換の API で使えます。

**試験版です。** 下の「確かめた範囲」の外では動作を確かめていません。

English: [README.md](README.md)

## 確かめた範囲

| 項目 | 内容 |
|---|---|
| Mac | MacBook Pro、M3 Max（GPU 40 コア）、メモリ 64 GB |
| macOS | 27.0（26A428） |
| 文脈の長さ | 8192 トークンまで（既定も上限も 8192） |
| 生成 | 貪欲生成（greedy）とサンプリング（temperature・top_k・top_p・min_p・penalty_*・seed）。MTP（下書きで先読み）あり・なしの両方 |
| サーバー | `serve/server.py`（変更なし）。OpenAI 互換の `/v1/chat/completions`、ストリーミングあり・なし、2 ターンの会話、途中で接続を切る |
| 再現性 | 同じ入力で 2 回流すと同じ出力（md5 一致） |

ほかの Mac（M1・M2・M4、メモリ 48 GB 以下など）では、まだ確かめていません。

## 動く条件

- Apple シリコン（M1 以降。Metal の Apple7 ファミリー）
- macOS 15 以降（`MTLResidencySet` を使うため）
- GPU が使えるメモリ（`recommendedMaxWorkingSetSize`）が、下の「必要なメモリ」より大きいこと
- ビルドする場合：Xcode（`metal` コンパイラー。Xcode 26 以降は Metal Toolchain を別に入れる）、CMake 3.20 以降。ビルド済みを使う場合は不要

### 必要なメモリ（文脈 8192、実測）

| 中身 | 量 |
|---|---|
| モデル（UD-Q4_K_XL） | 24.72 GB |
| engram（IQ4_NL） | 11.52 GB |
| KV・作業用（ub 2048） | 約 1.4 GB |
| **合計（ub 2048、既定）** | **37.61 GB** |
| 合計（`ABYSS_UBATCH=512`） | 36.88 GB |

- 64 GB の M3 Max では `recommendedMaxWorkingSetSize` が 53084 MB で、そのまま動きます。
- 起動時に合計が `recommendedMaxWorkingSetSize` を超えると、必要な量と次の案内を出して止まります（再起動で元に戻ります）。

  ```
  sudo sysctl iogpu.wired_limit_mb=<案内の値>
  ```

  macOS とほかのアプリのために数 GB は残してください。メモリの小さい Mac では未確認です。

## ビルド済みを使う（おすすめ）

コンパイラー、Xcode、CMake がなくても使えます。ターミナルで次の 1 行を実行すると、最新の試験版（タグが `metal-v` で始まる Release）を `~/abyss-metal/<タグ>` に入れ、`~/abyss-metal/current` をそこに向けます。

```sh
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

- 版を指定する場合：`... | bash -s -- --tag metal-v0.2.0-preview`。入れる場所を変える場合：`--dir <フォルダー>`。
- ダウンロードしたファイルの SHA-256 を確かめてから展開します。前の版は消さずに残ります。
- このあとは `~/abyss-metal/current/README.txt` のとおりに進めます（`./abyss-metal-test` → モデルのダウンロード → `./start.sh`）。
- Python などを入れる必要はありません。最初の `./start.sh` が、フォルダー専用の Python を用意します（uv で版を固定、約 40 MB。Homebrew や pyenv、すでに入っている Python には触りません）。

手動で入れる場合は、[Releases](https://github.com/zephel01/Abyss/releases) から `abyss-metal-macos-arm64.tar.gz` をダウンロードして展開します。バイナリは Apple の公証を受けていない（アドホック署名だけの）ため、ブラウザでダウンロードすると macOS に「開けません」「壊れています」と表示されることがあります。そのときは次のコマンドを実行します（`curl` でダウンロードした場合は不要です）。

```sh
xattr -dr com.apple.quarantine <展開したフォルダー>
```

## ビルド

Xcode 26 以降では、`metal` コンパイラーが別のコンポーネントになっています。先に入っているかを確かめ、なければ入れます。

```sh
xcrun -sdk macosx metal --version || xcodebuild -downloadComponent MetalToolchain
```

`cannot execute tool 'metal' due to missing Metal Toolchain` や `unable to find utility "metal"` でビルドが止まる場合も、この 1 行で直ります。`xcodebuild` が見つからない、またはコマンドラインツールだけを指している場合は、Xcode を入れて `sudo xcode-select -s /Applications/Xcode.app` を実行してから、もう一度試してください。それでも通らない場合は、上の「ビルド済みを使う」を使えます。

```sh
git clone https://github.com/zephel01/Abyss.git
cd Abyss
git checkout metal
cmake -S metal -B build-metal -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal -j
./build-metal/abyss-metal-test        # 単体テスト（OK: 521 passed）
```

`build-metal/abyss-metal`（エンジン）と `build-metal/abyss.metallib`（GPU のカーネル）ができます。

## モデル

| ファイル | 例 |
|---|---|
| モデル（GGUF、分割の 1 つ目を指定） | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` |
| engram（PLE） | `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` |

ダウンロード（Hugging Face の `hf` コマンド）:

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --local-dir ~/models/qwen4
```

- UD-Q4_K_XL の `00002-of-00002` は要りません。中身は engram と同じもの（同じ 11.52 GB）で、engram は `--ple` で別に渡すためです。
- abyss-metal は `00001` だけで読めます（`00001` だけを置いた状態で起動を確かめました）。
- 2026-12-07 に unsloth が MTP の層（blk.40）を更新しました。abyss-metal はこの更新版（`00001` の sha256 が `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6`）で確かめています。12/7 より前にダウンロードした場合は、次の手順で更新できます。

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/graft_mtp.py --local-dir <作業用の場所>
python <作業用の場所>/MTP/graft_mtp.py <00001 のパス>
shasum -a 256 <00001 のパス>   # df7f699d… になれば更新済み
```

## 起動の確かめ（エンジンだけ）

```sh
M=~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
E=~/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
echo QUIT | ./build-metal/abyss-metal --model $M --ple $E --serve
```

標準エラーに次のような行が出て、`READY 8192 stop` で準備ができます。

```
abyss-metal: system: chip Apple M3 Max, memory 64 GB, macOS 27.0 (26A428), recommendedMaxWorkingSetSize 53084 MB, iogpu.wired_limit_mb 0 (the macOS default)
abyss-metal: loaded in 1.2 s, ctx 8192, 37.61 GB resident
abyss-metal: prefill as GEMM, ubatch 2048
```

1 行目（`system:`）は不具合の報告に使います。

止まるときは、理由を書いてから `ERR ...` を出して終わります。

| 理由 | 出る内容 |
|---|---|
| macOS 15 より古い | `macOS 15 or later is needed ...` |
| Metal のデバイスがない、M1 より前の GPU | `no Metal device ...`、`... is not Apple7 or later ...` |
| metallib が読めない | `cannot load <path>: <理由>` |
| メモリが足りない | 必要な量と `sudo sysctl iogpu.wired_limit_mb=...` の案内 |
| 文脈が 8192 を超える | `ERR context N > 8192 (the checked limit)` |

## server.py での使い方

1. Python の環境を作ります（`jinja2` と `regex` が要ります）。

   ```sh
   python3 -m venv .venv
   .venv/bin/pip install jinja2 regex
   ```

2. GGUF からトークナイザを書き出します。

   ```sh
   .venv/bin/python tools/strata_tokenizer.py --gguf $M --out ~/models/qwen4/tok
   ```

   `~/models/qwen4/tok/tokenizer/` ができます。

3. 設定ファイル（例：`metal.json`）を書きます。パスは自分の環境に合わせてください。

   ```json
   {
     "exe": "/Users/you/Abyss/build-metal/abyss-metal",
     "args": ["--model", "/Users/you/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
              "--ple", "/Users/you/models/qwen4/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"],
     "tokenizer": "/Users/you/models/qwen4/tok/tokenizer",
     "model_name": "qwen4-35b-a3b",
     "log": "/Users/you/abyss-metal.log"
   }
   ```

   MTP は既定で入っています。切るときは `"env": {"ABYSS_MTP": "0"}` を足します。エンジンの標準エラーは `log` のファイルに書かれます。

4. 起動します。

   ```sh
   .venv/bin/python -m serve.server --engine strata --config metal.json --port 8095
   ```

   `ready: http://127.0.0.1:8095/v1 ... context 8192 tokens` と出たら使えます。

5. 試します。

   ```sh
   curl -s http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"日本の首都はどこですか？一文で答えてください。"}],"max_tokens":300}'
   ```

   `"stream": true` でストリーミングになります。

- `temperature`・`top_p`・`top_k`・`min_p`・`seed`・`penalty_repeat`・`penalty_freq`・`penalty_present`・`penalty_last_n` が使えます。`temperature` がない（または 0 以下）ときは貪欲生成です。サンプリングは CPU で行い（`metal/host/`、CUDA 版の sampler と同じ規則）、同じ seed なら MTP あり・なしで同じ出力になります。`seed` がないときは時計から決めます（エンジンのログに 1 行出します）。

## 主な環境変数

| 変数 | 既定 | 意味 |
|---|---|---|
| `ABYSS_MTP` | 1 | MTP（下書き 1 トークン＋2 列の検証）。生成が速くなり、出力は MTP なしと同じ（貪欲生成でも、同じ seed のサンプリングでも）。0 で切る |
| `ABYSS_PREFILL` | gemm | プロンプトの読み込み方。`gemv` は 1 位置ずつの基準の経路（遅い） |
| `ABYSS_PREFILL_SMALL` | 32 | `ABYSS_PREFILL=gemm` のとき、読むトークン数がこれ未満の読み込み（短い続きのターン、短いプロンプト）は、そこで速い gemv の経路で読みます。0 ですべて GEMM の経路 |
| `ABYSS_PREFIX` | 0 | 1 で serve の会話キャッシュを使います。前のリクエストのプロンプトと答えで始まるリクエストや、保存点（最後のターン、2048 トークン以上のシステムプロンプトの終わり）で始まるリクエストは、残りだけを読みます。保存点 1 つに約 66 MB |
| `ABYSS_PREFIX_MAX` | 6 | キャッシュが持つ保存点の数 |
| `ABYSS_PREFIX_LIVE` | 1 | 0 で保存点からだけ再開し、前のリクエストの状態からは続けません。`ABYSS_PREFILL=gemm` では、これで出力がキャッシュなしとまったく同じになります（live では答えが生成を通っていて、丸めが GEMM の prefill と違うため） |
| `ABYSS_PREFIX_CHECK` | 0 | 1 で再開の直後の状態を、0 から読み直したものと比べて stderr に出します（デバッグ用。gemm の live では後のトークンが変わります） |
| `ABYSS_UBATCH` | 2048 | プロンプトを GPU にまとめて流す幅。512 にするとメモリが約 0.7 GB 減り、prefill は遅くなります |
| `ABYSS_MM_X` | half | `float` で GEMM の入力を float にします（測定用） |
| `ABYSS_METALLIB` | ビルドしたもの | `abyss.metallib` の場所 |
| `ABYSS_CTX_UNCHECKED` | 0 | 1 で 8192 を超える文脈を警告つきで許します（未確認） |
| `ABYSS_MEM_UNCHECKED` | 0 | 1 でメモリの確認を警告だけにします |
| `ABYSS_MEM` | 0 | 1 で確保したメモリの内訳を出します |
| `ABYSS_TIME_TRACE` | なし | ファイル名を渡すと、生成の 1 トークンごとに GPU の終了・完了ハンドラ・次の開始の時刻を 1 行ずつ書きます。停止を調べるためのもので、出力は変わりません（[LOG.ja.md](LOG.ja.md#abyss_time_trace生成中の停止を調べる)） |

`--max-context N`（8192 まで）で文脈を短くできます。

## 速さ（M3 Max 40 コア、64 GB、単位は tok/s）

2026-12-12 に 2 つの条件で測りました。各欄は「クリーン / Chrome 使用中」で、3 巡の中央値です。熱の状態は両方とも 0 でした。

- クリーン：Chrome は終了。空きメモリ 4.7〜8.6 GB、メモリ圧迫のレベル 1、swap 約 2.1 GB。
- Chrome 使用中：タブ 101 個、Chrome のメモリ（ps の RSS 合計）6.3〜8.3 GB。空きメモリは最後に約 1.5 GB まで減り、swap は約 2.3 GB。

llama.cpp の行は以前に測った値です（Metal 版、llama-completion、`-fa on -b 4096 -ub 512`、同じモデル・同じ engram）。

### prefill（プロンプトの読み込み）

| | p512 | p4k | p8k（7900 トークン） |
|---|---|---|---|
| llama.cpp Metal（以前の測定） | 1083.6 | 1025.0 | – |
| abyss-metal gemm、MTP なし（ub 2048、既定） | 779.4 / 781.5 | 876.4 / 870.0 | 844.4 / 842.6 |
| abyss-metal gemm、MTP あり | 691.2 / 688.9 | 769.0 / 765.9 | 744.2 / 737.4 |
| abyss-metal gemv（基準の経路） | 194.4 / 194.5 | 186.9 / 186.1 | – |

### 生成（MTP なし・あり）

| | 短いプロンプト ja | 短いプロンプト code | p512 のあと | p4k のあと |
|---|---|---|---|---|
| llama.cpp Metal（MTP なし、以前の測定） | 60.9 | – | – | 60.0 |
| abyss-metal、MTP なし | 68.4 / 65.8 | 68.9 / 68.7 | 80.2 / 80.0 | 72.5 / 73.1 |
| abyss-metal、MTP あり | 87.2 / 87.7 | 96.7 / 96.9 | 94.3 / 94.2 | 84.2 / 84.6 |
| 停止（50 ms 超）、1000 トークンあたり、MTP なし | 3.9 / 5.2 | 2.6 / 3.9 | 2.6 / 2.6 | 0 / 0 |

- 生成は ja と code が 256 トークン、p512 と p4k のあとが 128 トークンです。
- 停止は `ABYSS_TIME_TRACE` で数えました（1 回 0.3〜0.7 秒）。MTP ありのときは記録していないので、表にありません。ja と code の MTP なしが p512 のあとより遅いのは、この停止が 256 トークンの中に入るためです。
- この日の測定では、2 つの条件の中央値の差は小さく、停止の回数が少し増えただけでした。既知の制限にある「最大で約 3 割遅い」は、別の測定（500 トークン × 3 回）の値です（[LOG.ja.md](LOG.ja.md#abyss_time_trace生成中の停止を調べる)）。
- MTP の効き方は文章によって変わります（下書きの受理率が 0.57〜0.78）。
- p8k のあとの生成は表に入れていません。p8k のプロンプトは同じ文書を 2 回つないだもので、生成した 256 トークンがすべてプロンプトの写しになり、MTP の受理率が 1.000 になったためです（ふつうの文章の速さを表しません）。

## 既知の制限

- **文脈は 8192 トークンまでです。** それを超える長さは確かめていません（`ABYSS_CTX_UNCHECKED=1` で動かせますが、保証しません）。
- **会話の続きを再利用しません。** 毎回プロンプト全体を読み直すので、長い会話ではターンごとに prefill の時間がかかります。
- **ほかの Mac では確かめていません。** M3 Max 64 GB、macOS 27.0 だけです。
- **生成中、1000 トークンに 1〜3 回、0.4〜0.6 秒ほど止まることがあります。** GPU の処理が終わってから macOS が完了を知らせるまでの遅れで、Abyss 側では回避できません（測定値と `ABYSS_TIME_TRACE` での見分け方は [LOG.ja.md](LOG.ja.md#abyss_time_trace生成中の停止を調べる)）。
- **Chrome など GPU を使うアプリを開いていると、停止は増えます**（測定では 1000 トークンに 3〜14 回。生成は、ある測定では最大で約 3 割遅く、別の測定ではほとんど変わりませんでした。開いているページの中身で変わります）。速さが気になるときは、それらのアプリを閉じてください。
- 出力の md5 は、CUDA 版や llama.cpp とは一致しません（足す順番が違うため。品質は llama.cpp と同じ基準で確かめています）。

## 不具合の報告

https://github.com/zephel01/Abyss/issues に、次を書いてください。

- 機種（例：MacBook Pro 14 インチ 2023）
- チップ（例：M3 Max、GPU のコア数）
- メモリ
- macOS の版
- 実行したコマンド（server.py なら設定ファイルも。パスは伏せてかまいません）
- 起動時の 1 行（`abyss-metal: system: ...`）と、エラーの行（`ERR ...` やその前の行）
