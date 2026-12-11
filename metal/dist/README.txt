abyss-metal (prebuilt) - Qwen4-35B-A3B on the Mac's GPU, with an OpenAI-compatible server
========================================================================================

日本語は下にあります。

Needs: Apple silicon (M1 or later), macOS 15 or later, about 40 GB of memory free for the GPU (checked on an
M3 Max 64 GB; other Macs: please report), Python 3.10+ (the Xcode command line tools' python3 or python.org's).
No compiler, Xcode or CMake.

Model (about 36 GB):

    hf download unsloth/Qwen4-35B-A3B-GGUF \
      UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
      engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4

(The 00002 part is not needed.)

Start:

    ./start.sh                      # or: ./start.sh --model <gguf> --ple <engram> --port 8095

The first run makes .venv and tok/ in this folder and writes metal.json.  "ready: http://127.0.0.1:8095/v1 ..."
means it is up.  --no-mtp turns the MTP drafts off (same answers, slower).  The engine's log is abyss-metal.log.

If macOS says the file "cannot be opened" or "is damaged": the archive came through a browser.  start.sh clears
that mark itself; by hand:  xattr -dr com.apple.quarantine <this folder>
(The binary is not notarised by Apple.  Downloading with curl avoids the mark.)

The engine alone:  ./abyss-metal --model <gguf> --ple <engram> --serve   (the wire serve/server.py speaks)

Reports (please include the first lines of abyss-metal.log, your Mac and macOS version, and COMMIT):
https://github.com/zephel01/Abyss/issues    Building from source: docs/metal/README.md on the metal branch.

----------------------------------------------------------------------------------------------------------

abyss-metal（ビルド済み）- Qwen4-35B-A3B を Mac の GPU で動かし、OpenAI 互換のサーバーで使う

必要なもの：Apple シリコン（M1 以降）、macOS 15 以降、GPU に使えるメモリ約 40 GB（確かめたのは M3 Max 64 GB だけ
です。ほかの Mac は報告をお願いします）、Python 3.10 以降（Xcode コマンドラインツールの python3 か python.org のもの）。
コンパイラー、Xcode、CMake は要りません。

モデル（約 36 GB）：上の hf download のコマンドのとおりです（00002 は要りません）。

起動：  ./start.sh   （モデルの場所が違うときは --model と --ple で指定）

初回は、このフォルダーに .venv と tok/ を作り、metal.json を書きます。「ready: http://127.0.0.1:8095/v1 ...」と
出たら使えます。--no-mtp で MTP を切れます（出力は同じで、遅くなります）。エンジンのログは abyss-metal.log です。

「開けません」「壊れています」と出たら、ブラウザーでダウンロードしたためです。start.sh が自動で外しますが、
手で外すときは：  xattr -dr com.apple.quarantine <このフォルダー>
（Apple の公証は受けていません。curl でダウンロードすれば、この印は付きません。）

不具合の報告：https://github.com/zephel01/Abyss/issues （abyss-metal.log の最初の数行、Mac の機種、macOS の版、
COMMIT の中身を書いてください）。ソースからのビルドは metal ブランチの docs/metal/README.ja.md にあります。
