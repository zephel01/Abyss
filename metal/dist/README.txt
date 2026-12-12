abyss-metal (prebuilt) - Qwen4-35B-A3B on the Mac's GPU, with an OpenAI-compatible server
========================================================================================

日本語は下にあります。

Needs: Apple silicon (M1 or later), macOS 15 or later, 48 GB of memory or more (64 GB recommended; the model and
its engram take about 38 GB; checked on an M3 Max 64 GB only, other Macs: please report), and Python 3.10 or newer
from python.org (https://www.python.org/downloads/macos/) or Homebrew (brew install python).  macOS's own python3
(from the Xcode command line tools) is 3.9, too old; start.sh finds a newer one, or set PYTHON=/path/to/python3.
No compiler, Xcode or CMake.  start.sh checks the Mac first and stops with the reason (--force skips the memory
check).

Check this Mac's GPU before the download (no model needed):  ./abyss-metal-test
(The last line is "OK: N passed, 0 failed"; please report a FAIL line.)

Model (about 36 GB):

    hf download unsloth/Qwen4-35B-A3B-GGUF \
      UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
      engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4

(The 00002 part is not needed.)

Start:

    ./start.sh                      # or: ./start.sh --model <gguf> --ple <engram> --port 8095

The first run makes .venv and tok/ in this folder and writes metal.json.  "ready: http://127.0.0.1:8095/v1 ..."
means it is up.  --no-mtp turns the MTP drafts off (same answers, slower).  The engine's log is abyss-metal.log.

The MLX build (mlx-community/Qwen4-35B-A3B-oQ4e-mtp, a folder):  ./start.sh --model <MLX folder> --tok-gguf <gguf>
The folder has no GGUF header, so the tokenizer (tok/) is written once from any Qwen4 GGUF (--tok-gguf; only its
header is read).  With an MLX folder MTP is off by default (it is not faster there); ABYSS_MTP=1 turns it on.

If macOS says a file "cannot be opened" or "is damaged": the archive came through a browser and macOS marked it.
start.sh clears that mark itself when run from Terminal; by hand:  xattr -dr com.apple.quarantine <this folder>
(The binaries are not notarised by Apple.  On macOS 15, right-click > Open no longer bypasses this: use the xattr
line, or System Settings > Privacy & Security > Open Anyway.  Downloading with curl avoids the mark.)

Using it comfortably (the model keeps about 38 GB of memory for itself; the rest is all macOS and your apps have):
- 64 GB or more is recommended.  48 GB should fit (not tried yet), with about 10 GB left: close Chrome and large apps
  while you use it.  start.sh says so on a 48-63 GB Mac.
- Less than 48 GB: not yet.  Planned: 36 GB with today's model file; 32, 24 and 16 GB with smaller quantizations
  (lower quality the smaller it gets; on 16 GB little memory is left for anything else).  The plan and its limits:
  docs/metal/SMALL_MAC.ja.md on the metal branch.
- start.sh compares the free memory with the model's size before it starts and, when it is short, names the apps
  holding the most.  A Mac short of memory compresses and swaps, and generation slows or stalls.  Chrome's
  Settings > Performance > Memory Saver helps.
- While the server runs, the Mac stays awake, display included (caffeinate -dims): otherwise it sleeps and the
  server stops answering.  ./start.sh --display-sleep lets the display go dark; --allow-sleep allows sleep.  On
  battery, or with a laptop's lid closed, macOS may still sleep it.
- Known: about 1-3 times per 1000 tokens, generation pauses for 0.4-0.6 s.  The GPU has finished, but macOS reports
  the completion late; Abyss cannot avoid it, and it is not seen on Linux.  With Chrome or other apps that use the
  GPU open, the pauses come more often (3-14 per 1000 tokens when measured; generation was up to about 30% slower in
  one measurement and barely slower in another, depending on the pages open); close them when speed matters.

The engine alone:  ./abyss-metal --model <gguf> --ple <engram> --serve   (the wire serve/server.py speaks)

Reports: https://github.com/zephel01/Abyss/issues    Building from source: docs/metal/README.md on the metal branch.
To report a problem: start with ./start.sh --debug (detailed records in abyss-metal.log), reproduce it, stop the
server, then run ./start.sh --report.  It writes report-<time>.tar.gz with this Mac's model and macOS, COMMIT,
metal.json and the log's last lines (home folders shown as ~; no prompts or answers).  Look inside, then attach it.

----------------------------------------------------------------------------------------------------------

abyss-metal（ビルド済み）- Qwen4-35B-A3B を Mac の GPU で動かし、OpenAI 互換のサーバーで使う

必要なもの：Apple シリコン（M1 以降）、macOS 15 以降、メモリ 48 GB 以上（64 GB を推奨。モデルと engram で約 38 GB
使います。確かめたのは M3 Max 64 GB だけです。ほかの Mac は報告をお願いします）、Python 3.10 以降（python.org
https://www.python.org/downloads/macos/ か Homebrew の brew install python）。macOS に最初から入っている python3
（Xcode コマンドラインツールのもの）は 3.9 で古すぎます。start.sh が新しいものを探します。PYTHON=/path/to/python3 で
指定もできます。コンパイラー、Xcode、CMake は要りません。start.sh は最初にこの Mac を確かめ、足りないものがあれば
理由を出して止まります（--force でメモリの確認だけ飛ばせます）。

ダウンロードの前に、この Mac の GPU で動くかを確かめられます（モデル不要）：  ./abyss-metal-test
（最後の行が「OK: N passed, 0 failed」なら大丈夫です。FAIL と出たら報告をお願いします。）

モデル（約 36 GB）：上の hf download のコマンドのとおりです（00002 は要りません）。

起動：  ./start.sh   （モデルの場所が違うときは --model と --ple で指定）

初回は、このフォルダーに .venv と tok/ を作り、metal.json を書きます。「ready: http://127.0.0.1:8095/v1 ...」と
出たら使えます。--no-mtp で MTP を切れます（出力は同じで、遅くなります）。エンジンのログは abyss-metal.log です。

MLX 版（mlx-community/Qwen4-35B-A3B-oQ4e-mtp、フォルダー）：  ./start.sh --model <MLX のフォルダー> --tok-gguf <gguf>
フォルダーには GGUF のヘッダーがないので、トークナイザー（tok/）は初回だけ Qwen4 の GGUF から作ります（--tok-gguf、
ヘッダーだけ読みます）。MLX のフォルダーでは MTP はデフォルト OFF です（速くならないため）。ABYSS_MTP=1 で ON。

「開けません」「壊れています」と出たら、ブラウザーでダウンロードしたため macOS が印を付けています。ターミナルから
start.sh を実行すれば自動で外します。手で外すときは：  xattr -dr com.apple.quarantine <このフォルダー>
（Apple の公証は受けていません。macOS 15 では右クリック →「開く」では通らないので、上の xattr か、システム設定 →
プライバシーとセキュリティ →「このまま開く」を使ってください。curl でダウンロードすれば、この印は付きません。）

快適に使うために（モデルがメモリを約 38 GB 確保します。残りを macOS とほかのアプリで分け合います）：
- メモリは 64 GB 以上を推奨します。48 GB でも収まる計算です（未確認）が、残りは約 10 GB です。使っている間は Chrome などの大きな
  アプリを閉じてください。48〜63 GB の Mac では start.sh が起動時にそう知らせます。
- 48 GB 未満の Mac：今はまだ動きません。36 GB は今のモデルのファイルで、32・24・16 GB は小さい量子化で動くようにする
  予定です（小さいほど答えの質は落ち、16 GB ではほかのアプリに使えるメモリがほとんど残りません）。計画と制限は
  metal ブランチの docs/metal/SMALL_MAC.ja.md にあります。
- start.sh は起動の前に空きメモリとモデルの大きさを比べ、足りなければメモリを多く使っているアプリを示します。
  メモリが足りないと macOS が圧縮やスワップを始め、生成が遅くなったり止まったりします。Chrome の
  設定 → パフォーマンス → メモリセーバー も効きます。
- サーバーが動いている間は、画面も含めて Mac がスリープしません（caffeinate -dims）。そうしないとスリープして、
  サーバーが応答しなくなります。./start.sh --display-sleep で画面だけ消せます。--allow-sleep でスリープを許します。
  バッテリー駆動のときや、ノートの蓋を閉じたときは、スリープすることがあります。
- 既知の制限：1000 トークンに 1〜3 回ほど、生成が 0.4〜0.6 秒止まります。GPU の計算は終わっているのに、macOS が
  完了を知らせるのが遅れるためです。Abyss 側では避けられず、Linux では起きません。Chrome など GPU を使うアプリを
  開いていると、停止は増えます（測定では 1000 トークンに 3〜14 回。生成は、ある測定では最大で約 3 割遅く、別の測定では
  ほとんど変わりませんでした。開いているページの中身で変わります）。速さが気になるときは、それらのアプリを閉じてください。

不具合の報告：https://github.com/zephel01/Abyss/issues 。ソースからのビルドは metal ブランチの docs/metal/README.ja.md にあります。
報告のしかた：./start.sh --debug で起動し（abyss-metal.log に詳しい記録が残ります）、不具合を再現してサーバーを止め、
./start.sh --report を実行します。Mac の機種と macOS の版、COMMIT、metal.json、ログの最後の部分をまとめた
report-<日時>.tar.gz ができます（ホームフォルダーは ~ に置き換え、プロンプトと回答は入りません）。中を確かめてから添付してください。
