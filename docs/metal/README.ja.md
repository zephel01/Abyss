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

ほかの Mac（M1・M2・M4、メモリ 36 GB・48 GB など）では、まだ確かめていません。24〜35 GB の Mac は UD-IQ2_M（v0.2.4 から）、16〜23 GB の Mac は UD-IQ2_XXS（v0.2.3 から）を使います（下。実機では試していません）。

## 動く条件

- Apple シリコン（M1 以降。Metal の Apple7 ファミリー）
- macOS 15 以降（`MTLResidencySet` を使うため）
- GPU が使えるメモリ（`recommendedMaxWorkingSetSize`）が、下の「必要なメモリ」より大きいこと
- ビルドする場合：Xcode（`metal` コンパイラー。Xcode 26 以降は Metal Toolchain を別に入れる）、CMake 3.20 以降。ビルド済みを使う場合は不要

### 必要なメモリ（文脈 8192、実測）

| 中身 | 量 |
|---|---|
| モデル（UD-Q4_K_XL） | 24.72 GB |
| KV・作業用（ub 2048） | 約 1.4 GB |
| **合計（ub 2048、既定）** | **約 26.1 GB** |
| engram（IQ4_NL、11.52 GB） | SSD からページキャッシュ経由で読む。GPU には常駐しない |
| `ABYSS_PLE=gpu`（engram を GPU に置く。v0.2.2 より前の動き）の合計 | 37.61 GB |

- v0.2.2 から、engram は CPU が読みます（`ABYSS_PLE=host`、GGUF の既定）。読むのは 1 トークンに要る行だけで、16 行・約 1.2 KB です。メモリに余裕があれば macOS がファイルをページキャッシュに残し、足りなければ SSD から読みます。出力は `ABYSS_PLE=gpu` と同じです。
- 64 GB の M3 Max では `recommendedMaxWorkingSetSize` が 53084 MB で、そのまま動きます。36 GB の Mac では約 27 GB（75%）で、26.1 GB を上回ります。36 GB と 48 GB の Mac は、実機では試していません。
- 36 GB の Mac では、常駐する 26.1 GB と engram のファイル 11.5 GB を合わせると 36 GB を超えるので、engram はページキャッシュに残りきらず、一部は SSD から読むことになります。毎回 SSD から読む設定（`ABYSS_PLE_NOCACHE=1`）にして M3 Max 64 GB で測ると、生成はほとんど変わらず（差は 1% 以内）、p4k の prefill は約 5% 遅くなりました。測ったのは M3 Max の内蔵 SSD です。256 GB の機種などは SSD が遅いことがあり、確かめていません（1 トークンに読むのは 16 行なので、間に合う見込みは高いです）。
- 起動時に合計が `recommendedMaxWorkingSetSize` を超えると、必要な量と次の案内を出して、そのまま続けます（v0.2.3 から。macOS が場所を空けられることもあれば、読み込みに失敗することもあります）。`start.sh` は先に確かめて同じ案内を出して止まり、`--force` で続けます（v0.2.7 から：`abyss-metal --mem-check` が GGUF のメタデータと設定から GPU に要る量を計算し（重みは読みません）、512 MB の余裕を足して判定します。上限は `iogpu.wired_limit_mb` が設定されていればその値、なければ Metal の `recommendedMaxWorkingSetSize` です。両方の値と上限の出どころを `start.sh: GPU memory:` の 1 行に出します）。設定は再起動で元に戻ります（`sudo sysctl iogpu.wired_limit_mb=0` でも戻せます）。

  ```
  sudo sysctl iogpu.wired_limit_mb=<案内の値>
  ```

  macOS とほかのアプリのために数 GB は残してください。

### 36 GB 未満の Mac（v0.2.3 から）

これらの Mac は、小さいファイルを使います。24〜35 GB は UD-IQ2_M（15.09 GB、v0.2.4 から）、16〜23 GB は UD-IQ2_XXS（11.88 GB）です。engram は同じです。36 GB 未満では `./start.sh` がファイルと下の設定を自分で選びます。**16・24・32 GB の実機では試していません**。M3 Max で真似ただけです（`ABYSS_TEST_MEM_MB`、`ABYSS_TEST_WSET_MB`）。

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf \
  engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4
```

（16〜23 GB では UD-IQ2_M の行の代わりに `UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`。24〜35 GB で UD-IQ2_M がなく UD-IQ2_XXS があるときは、`start.sh` は UD-IQ2_XXS を UD-IQ2_M の設定で使い、UD-IQ2_M のほうが答えがよいと案内します。）

#### 24〜35 GB：UD-IQ2_M（v0.2.4 から）

| UD-IQ2_M（文脈 8192、ubatch 512） | GPU に置く量 |
|---|---|
| MTP 層あり | 15.73 GB |
| MTP 層なし（`ABYSS_MTP=0`）：24〜35 GB で `start.sh` が使う設定 | 15.21 GB |

- 24 GB の Mac で GPU が使える上限はメモリの 2/3（16384 MB、17.18 GB）で、15.21 GB は sysctl なしで収まります。macOS とほかのすべてに残るのは約 9 GB なので、使う間は Chrome や大きなアプリを閉じてください。32 GB の Mac の上限は 21.8 GB で、残りは約 17 GB です。
- ここでは MTP を切ります。この重みでは 2 列の検証にかかる計算が、得する分より大きいためです。M3 Max でこの設定を真似て 512 トークンを MTP あり／なしで測ると、code 86.9／92.0、p4k 90.7／92.1、ja 72.0／90.4 tok/s で、出力は同じでした。小さい Mac は GPU もメモリの帯域とほぼ同じ割合で小さいので、同じ傾向の見込みです。`ABYSS_MTP=1` で入ります。
- 答えは同じファイルの llama.cpp と同じ水準で（STAGE1.ja.md の 7 本がすべて線の内側）、UD-IQ2_XXS よりよくなります（kl_ja で 1 位の一致率 76.5%、KL 0.151。UD-IQ2_XXS は 73.8%、0.229。SMALL_MAC.ja.md の手順 4・5）。
- 速さ：24・32 GB の Mac では測っていません。見込み（SMALL_MAC.ja.md）は M2・M3（100 GB/s）で約 29 tok/s です。M3 Max でこの設定を真似た値は 90 tok/s でしたが、これは 24 GB の Mac の速さではありません。
- 24 GB でも engram（11.5 GB）はページキャッシュに残りきらないので、行の多くは SSD から読みます（上の 36 GB の注記）。

#### 16〜23 GB：UD-IQ2_XXS（v0.2.3 から）

| UD-IQ2_XXS | GPU に置く量 |
|---|---|
| 既定（MTP あり、文脈 8192） | 12.76 GB |
| MTP 層なし（`ABYSS_MTP=0`）、文脈 4096（`ABYSS_CTX`）、ubatch 256 | 11.76 GB |
| ＋ token_embd を CPU（`ABYSS_EMBED=host`）：16〜23 GB で `start.sh` が使う設定 | 11.48 GB |

- 16 GB の Mac で GPU が使える上限は macOS の版で変わります。macOS 27.2 までは 2/3（10922 MB）、macOS 27.3 では 12124 MB でした（M4 での報告）。この設定でエンジンに要るのは約 11.0 GB（v0.2.7 から正確に数えて、文脈 4096 で 10999 MB）で、これに余裕 512 MB を足して判定します。12124 MB なら収まり、10922 MB なら `start.sh` は止まって `sudo sysctl iogpu.wired_limit_mb=12800` を案内します（上の説明）。macOS とほかのすべてに残るのは約 3.5 GB なので、ブラウザなどのアプリは閉じてください。これより上げないでください。
- 答えは同じファイルの llama.cpp と同じ水準です（STAGE1.ja.md の 7 本がすべて線の内側：1 位の一致率の差 1.0 ポイント以内、KL の差 10% 以内）。ただ、2 ビットのファイルは Q4 より答えの質が落ちます。
- 速さ：小さい Mac では測っていません。見込み（SMALL_MAC.ja.md、メモリの帯域 × 0.64 ÷ 1 トークンに読む量）は、M1（68 GB/s）で約 21 tok/s で、帯域の広い Mac ではそれに比例して速くなる見込みです。小さい GPU では IQ の戻しの計算で頭打ちになり、これより遅くなることがあります。M3 Max（400 GB/s）で 16 GB の設定を真似た値は 88 tok/s でしたが、これは 16 GB の Mac の速さではありません。
- これらの Mac では engram がモデルと並んでページキャッシュに残らないので、行の多くは SSD から読みます（上の 36 GB の注記）。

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
abyss-metal: loaded in 1.2 s, ctx 8192, 26.09 GB resident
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
| `ABYSS_MTP` | 1 | MTP（下書き 1 トークン＋2 列の検証）。生成が速くなり、出力は MTP なしと同じ（貪欲生成でも、同じ seed のサンプリングでも）。0 で切り、MTP の層を GPU のメモリに載せません（UD-IQ2_XXS と UD-IQ2_M で約 0.5 GB。36 GB 未満では `start.sh` が 0 にします）。MLX のフォルダーも v0.2.6 から既定で ON（MTP の層はどちらでも読み込むので、ON でメモリは増えません。文脈 8192 で 37.66 GB。48 GB の Mac の GPU の上限 36864 MB に対して約 0.9 GB の余裕ですが、これは M3 Max で上限を真似た値で、48 GB の実機では試していません） |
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
| `ABYSS_MEM` | 0 | 1 で確保したメモリの内訳を出します |
| `ABYSS_PLE` | host | engram を読む場所。`host`：CPU がファイルから 1 トークンに要る行を読む（v0.2.2 からの GGUF の既定。GPU のメモリが約 11.5 GB 減る）。`gpu`：表全体を GPU に常駐させる（v0.2.2 より前の動き。MLX のフォルダーは常にこちら）。出力は同じ |
| `ABYSS_PLE_CACHE_MB` | 64 | `ABYSS_PLE=host` のとき、最近読んだ engram の行を CPU に持つキャッシュの大きさ |
| `ABYSS_PLE_NOCACHE` | 0 | 1 で engram のファイルを macOS のページキャッシュを通さずに開き、CPU のキャッシュにない行を毎回 SSD から読みます。メモリが足りずにファイルがキャッシュに残らないときの速さを確かめるためのものです（`--ple` で engram を別ファイルで渡したときだけ）。出力は同じ |
| `ABYSS_EMBED` | gpu | `host` で token_embd をファイルに置いたまま、CPU がトークンごとの行を写します（GPU のメモリが約 0.3 GB 減ります。`ABYSS_PLE=host` と `ABYSS_MTP=0` が要ります）。出力は同じです。16〜23 GB では `start.sh` が設定します |
| `ABYSS_CTX` | 8192 | `--max-context` がないときの文脈の長さ（16〜23 GB では `start.sh` が 4096 にします） |
| `ABYSS_TIME_TRACE` | なし | ファイル名を渡すと、生成の 1 トークンごとに GPU の終了・完了ハンドラ・次の開始の時刻を 1 行ずつ書きます。停止を調べるためのもので、出力は変わりません（[LOG.ja.md](LOG.ja.md#abyss_time_trace生成中の停止を調べる)） |
| `ABYSS_MTP_AUTO` | MLX：1、GGUF：0 | 1 で、直近 32 個の下書きの受理率が損益分岐（測った 1 反復と 1 トークンの時間から決める）を下回ると、64 トークンを下書きなしで生成し、16 個試してから戻ります。出力は同じ。ホストの engram、サンプリングでは入りません |
| `ABYSS_NC_CHECK` | 1 | 1 で、複数列の kernel が初めて出会う形ごとに、乱数の入力で 1 回だけ、戻り先の経路（1 列ずつ）と並べて動かします。1 ビットでも違えば、その形はそれ以降戻り先を使います（stderr に GPU 名つきの `[nc-check]` 行）。終わりに `nc-check <GPU>: N ok / M off / T ms` を出します（v0.2.7 から `(pipelines P ms, gpu wait G ms)` も：時間の内訳）。`0` で切る、`log` で全形の行を出す、`fail:<kernel 名の一部>`（`all` で全形）で試験用に戻り先を強制します |
| `ABYSS_PSO_WARM` | 1 | 0 で、最初のリクエストが使うパイプライン（prefill・decode・複数列の kernel）を、モデルを読む間にバックグラウンドで作るのをやめます（v0.2.7）。v0.2.6 までと同じく、使うときに作ります。作り終える前に来たリクエストは、その完成を待ちます。シェーダーのキャッシュが空のとき（インストールや macOS の更新のあと最初の起動）は、先に作っておくと M3 Max で最初の答えまでが約 0.3 秒縮みました。キャッシュが温まっているときは 10〜30 ms 遅くなります |
| `ABYSS_QSA_SG` | 6144 | 注意の indexer がブロックを選ぶとき、完成したブロックがこの数（文脈 24576）までは `qsa_rank_sg`、それより多いと `qsa_select` を使います（v0.2.6 から。選ぶブロックはどちらも同じで、時間だけが違います）。`0` で常に `qsa_select`（v0.2.5 のやり方） |
| `ABYSS_MTP_PRE` | 1 | 0 で、MTP の次の反復を前もって用意するのを止めます（MLX のフォルダーだけ） |
| `ABYSS_WAIT` | spin | `block` で、生成の待ちを v0.2.4 までの眠って待つやり方に戻します（`ABYSS_CBEV=shared` と一緒に） |

`--max-context N`（8192 まで）で文脈を短くできます。

`--mem-check`（v0.2.7、GGUF のみ）は `MEMCHECK need_mb=... lim_mb=... fits=...` の 1 行を出して終わります（収まれば 0、収まらなければ 3）。モデルと設定に要る GPU メモリを GGUF のメタデータから計算し（重みは読まず、GPU のメモリも取りません。0.1 秒未満）、512 MB の余裕を足して上限と比べます。`start.sh` が使います。

## 速さ（M3 Max 40 コア、64 GB、単位は tok/s）

2026-12-13 に v0.2.2 の既定（`ABYSS_PLE=host`）で、クリーン（Chrome は終了）、熱の状態 0、3 巡の中央値です（同じ日に測り直しました。測る前に engram を 1 回読んで、ページキャッシュに載せています）。[ ] の中は前の版（`ABYSS_PLE=gpu`、2026-12-12、3 巡の中央値、クリーン）の値です。

llama.cpp の行は以前に測った値です（Metal 版、llama-completion、`-fa on -b 4096 -ub 512`、同じモデル・同じ engram）。

### prefill（プロンプトの読み込み）

| | p512 | p4k | p8k（7900 トークン） |
|---|---|---|---|
| llama.cpp Metal（以前の測定） | 1083.6 | 1025.0 | – |
| abyss-metal gemm、MTP なし（ub 2048、既定） | 765.2 [779.4] | 874.2 [876.4] | 841.7 [844.4] |
| abyss-metal gemm、MTP あり | 691.1 [691.2] | 767.4 [769.0] | 742.6 [744.2] |
| abyss-metal gemv（基準の経路） | 194.4 [194.4] | 185.7 [186.9] | – |

### 生成（MTP なし・あり）

| | 短いプロンプト ja | 短いプロンプト code | p512 のあと | p4k のあと |
|---|---|---|---|---|
| llama.cpp Metal（MTP なし、以前の測定） | 60.9 | – | – | 60.0 |
| abyss-metal、MTP なし | 83.7 [68.4] | 83.7 [68.9] | 83.8 [80.2] | 75.4 [72.5] |
| abyss-metal、MTP あり | 87.1 [87.2] | 95.7 [96.7] | 94.7 [94.3] | 84.6 [84.2] |

- 生成は ja と code が 256 トークン、p512 と p4k のあとが 128 トークンです。
- prefill は前の版との差が 0.3% 以内です（p512 の MTP なしだけ −1.8%）。この版の最初の表は 1 巡で、p4k が −5% に見えていましたが、1 回ごとのぶれでした。
- ja と code の MTP なしが前より速いのは、主に停止が減ったためです。engram をホストで読むと、クリーンの 1024 トークンで 50 ms を超える停止が 1000 トークンあたり 0 回でした（`ABYSS_PLE=gpu` では 1〜2 回。手順 3）。Chrome 使用中は今も停止が増えます。この版では測り直していません。
- MTP の効き方は文章によって変わります（下書きの受理率が 0.57〜0.78）。
- p8k のあとの生成は表に入れていません。p8k のプロンプトは同じ文書を 2 回つないだもので、生成がプロンプトの写しになり、MTP の受理率が 1.000 になるためです（ふつうの文章の速さを表しません）。

### v0.2.5 の生成（2026-12-13、クリーン、gen 256、新旧を交互に 3 巡の中央値）

| | ja 新 / 0.2.4 | code 新 / 0.2.4 | p4k のあと 新 / 0.2.4 |
|---|---|---|---|
| GGUF、MTP なし | 83.3 / 83.8 | 84.0 / 83.5 | 75.4 / 75.5 |
| GGUF、MTP あり | 91.4 / 87.7 | 100.1 / 95.5 | 94.0 / 89.5 |
| MLX のフォルダー、MTP なし | 90.4 / 85.3 | 89.8 / 75.4 | 81.1 / 69.1 |
| MLX のフォルダー、MTP あり | 96.3 / 91.8 | 95.6 / 90.9 | 91.1 / 86.4 |

- この表の p4k のあとは 256 トークンです（上の表は 128）。
- GGUF の MTP ありの +4〜5% は、別に 1 巡だけ測った値（88.3 / 96.4 / 81.9）が上の表と同じだったので、どれだけが本当の差かは分けられていません。
- MLX の MTP なし ja の 0.2.4 の値は、起き遅れのない run の値です（起き遅れ込みでは 60.1）。
- MLX の MTP の自動切り替え（`ABYSS_MTP_AUTO`）：gen 1024 の ja は 86.1〜86.4 → 90.0〜90.1、code は 97.2 → 96.0 tok/s。gen 256 は変わりません。
- Chrome 使用中（ふだん使い）：MLX の MTP なし ja gen 1024 は 81.4 → 90.5。GGUF は MTP なし 81.9 → 81.6、MTP あり 83.9 → 87.9（各 1 本）。MLX の ja gen 1024 を 4 巡（中央値）：MTP なし 89.5、MTP あり 86.6、自動切り替えあり 89.6。

### v0.2.6（2026-12-13、クリーン、gen 256、新旧を交互に 3 巡、2・3 巡目の平均）

GGUF と MLX のフォルダーは分けて測りました（GGUF をすべて終えてから MLX）。経路を切り替えた直後の 1 巡目は新旧どちらも遅く出る（MLX の ja MTP なしで 65〜76 tok/s）ので外し、2・3 巡目の平均を載せています。MTP はどちらの版にも `ABYSS_MTP` を明示しています（0.2.5 の MLX の既定はオフ）。出力の md5 はすべての run で基準と同じでした。

生成（tok/s、新 / 0.2.5）：

| | ja | code | p512 のあと | p4k のあと |
|---|---|---|---|---|
| GGUF、MTP なし | 83.5 / 83.5 | 84.6 / 84.9 | 84.7 / 84.6 | 80.7 / 76.2 |
| GGUF、MTP あり | 90.8 / 90.5 | 100.8 / 100.5 | 100.4 / 99.0 | 92.4 / 88.8 |
| MLX のフォルダー、MTP なし | 89.8 / 89.8 | 90.0 / 90.5 | 89.3 / 88.8 | 87.1 / 81.6 |
| MLX のフォルダー、MTP あり | 95.7 / 96.0 | 94.3 / 95.3 | 100.1 / 100.3 | 95.2 / 90.7 |

prefill（tok/s、新 / 0.2.5）：

| | p512 | p4k |
|---|---|---|
| GGUF、MTP なし | 754.0 / 756.3 | 785.7 / 781.7 |
| GGUF、MTP あり | 684.5 / 666.2 | 713.8 / 694.3 |
| MLX のフォルダー、MTP なし | 810.2 / 810.2 | 920.0 / 915.6 |
| MLX のフォルダー、MTP あり | 752.2 / 732.7 | 848.0 / 811.7 |

- p4k のあとの生成が速くなったのは、indexer のブロック選びを `qsa_rank_sg` にしたためです（`ABYSS_QSA_SG`）。MTP ありの prefill が速くなったのは、MTP の層の行だけを作るとき `wq` と `iq_proj` を飛ばすようにしたためです。それ以外の差は 1% 前後で、ぶれの中です。
- MLX の code の MTP ありだけ 0.2.6 が 1% 遅く出ました。新旧を 2 本ずつ交互に測り直すと 94.3 / 94.3、94.0 / 94.4 tok/s で、1 反復の GPU 時間（17.22〜17.24 / 17.24〜17.31 ms）と起床の遅れ（0.13 ms）も同じでした。ぶれと見ています。
- 数字は M3 Max のものです。Chrome 使用中（ふだん使い）は、この版では測っていません。

## 既知の制限

- **文脈は 8192 トークンまでです。** それを超える長さは確かめていません（`ABYSS_CTX_UNCHECKED=1` で動かせますが、保証しません）。
- **会話の続きを再利用しません。** 毎回プロンプト全体を読み直すので、長い会話ではターンごとに prefill の時間がかかります。
- **ほかの Mac では確かめていません。** M3 Max 64 GB、macOS 27.0 だけです。
- **生成中、0.4〜0.6 秒ほど止まることがあります。** 既定（`ABYSS_PLE=host`）ではクリーンの測定で 0 回、`ABYSS_PLE=gpu` では 1000 トークンに 1〜3 回でした。 GPU の処理が終わってから macOS が完了を知らせるまでの遅れで、Abyss 側では回避できません（測定値と `ABYSS_TIME_TRACE` での見分け方は [LOG.ja.md](LOG.ja.md#abyss_time_trace生成中の停止を調べる)）。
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
