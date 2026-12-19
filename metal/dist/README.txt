abyss-metal (prebuilt) - Qwen4-35B-A3B on the Mac's GPU, with an OpenAI-compatible server
========================================================================================

日本語は下にあります。

Needs: Apple silicon (M1 or later), macOS 15 or later, 16 GB of memory or more (64 GB recommended; the model keeps
about 26 GB, and its engram is read from the SSD as it goes; below 36 GB a smaller model, see below; checked on an
M3 Max 64 GB only: other sizes not tried yet, please report).  Nothing else to install: no Python, compiler, Xcode or CMake.  The first ./start.sh sets up this folder's own Python (a download of
about 40 MB, with fixed versions); it does not touch Homebrew, pyenv or any Python you have, and their updates
cannot break it.  start.sh checks the Mac first and stops with the reason (--force skips the memory
check).

Check this Mac's GPU before the download (no model needed):  ./abyss-metal-test
(The last line is "OK: N passed, 0 failed"; please report a FAIL line.)

Model for 36 GB or more (about 36 GB to download; below 36 GB, see "Using it comfortably"):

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
header is read).  MTP is on with an MLX folder too (since 0.2.6; --no-mtp turns it off).

If macOS says a file "cannot be opened" or "is damaged": the archive came through a browser and macOS marked it.
start.sh clears that mark itself when run from Terminal; by hand:  xattr -dr com.apple.quarantine <this folder>
(The binaries are not notarised by Apple.  On macOS 15, right-click > Open no longer bypasses this: use the xattr
line, or System Settings > Privacy & Security > Open Anyway.  Downloading with curl avoids the mark.)

Using it comfortably (the model keeps about 26 GB of memory for itself; the rest is all macOS and your apps have,
and macOS keeps what it can of the engram (11.5 GB) in its file cache, which makes it faster):
- 64 GB or more is recommended.  36 and 48 GB should fit (not tried yet), with about 10 and 22 GB left: close Chrome
  and large apps while you use it.  start.sh says so on a Mac with less than 64 GB.
- 24 to 35 GB (from 0.2.4, not tried on a real Mac): start.sh uses UD-IQ2_M (15.09 GB) with no MTP; it keeps
  about 15.2 GB, under the GPU's limit (17.2 GB on 24 GB), no sysctl needed.  Download it with the engram:
      hf download unsloth/Qwen4-35B-A3B-GGUF \
        UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf \
        engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4
  About 9 GB is then left for everything else on 24 GB (about 17 GB on 32 GB): close Chrome and large apps.
  Without UD-IQ2_M, start.sh uses UD-IQ2_XXS if it is there (and says UD-IQ2_M answers better).  A 2-bit file
  answers less well than Q4.  Speed is not measured on these Macs (estimated about 29 tok/s on an M2 or M3).
- 16 to 23 GB (from 0.2.3, not tried on a real Mac): start.sh uses UD-IQ2_XXS (11.88 GB) with no MTP, context
  4096; it keeps about 11.5 GB.  Download it with the engram:
      hf download unsloth/Qwen4-35B-A3B-GGUF \
        UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
        engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4
  On 16 GB the GPU's limit depends on macOS: 12124 MB on 27.3 fits; 10922 MB up to 27.2 does not, and start.sh
  stops and suggests  sudo sysctl iogpu.wired_limit_mb=12800  (undone by a restart, or by =0).  From 0.2.7
  start.sh prints one line, "start.sh: GPU memory: need ... limit ...", with what it checked.  About 3.5 GB is then left for everything else: quit the browser and other
  apps.  A 2-bit file answers less well than Q4.  Speed is not measured on these Macs (estimated about 21 tok/s
  on an M1).  Details: docs/metal/README.md on the metal branch.
- ABYSS_PLE=gpu ./start.sh keeps the engram on the GPU as before 0.2.2 (about 38 GB; 48 GB or more).
- start.sh compares the free memory with the model's size before it starts and, when it is short, names the apps
  holding the most.  A Mac short of memory compresses and swaps, and generation slows or stalls.  Chrome's
  Settings > Performance > Memory Saver helps.
- While the server runs, the Mac stays awake, display included (caffeinate -dims): otherwise it sleeps and the
  server stops answering.  ./start.sh --display-sleep lets the display go dark; --allow-sleep allows sleep.  On
  battery, or with a laptop's lid closed, macOS may still sleep it.
- Known: generation can pause for 0.4-0.6 s (none in a clean measurement since 0.2.2; 1-3 per 1000 tokens with
  ABYSS_PLE=gpu).  The GPU has finished, but macOS reports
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

必要なもの：Apple シリコン（M1 以降）、macOS 15 以降、メモリ 16 GB 以上（64 GB を推奨。モデルが約 26 GB を使い、
engram は使う分だけ SSD から読みます。36 GB 未満では小さいモデルを使います（下）。確かめたのは M3 Max 64 GB だけで、
ほかの大きさは試していません。報告をお願いします）。ほかに入れるものはありません。
Python、コンパイラー、Xcode、CMake は要りません。最初の ./start.sh が、このフォルダー専用の Python を用意します
（約 40 MB のダウンロード。版は固定）。Homebrew や pyenv、すでに入っている Python には触らないので、それらを
更新しても動かなくなることはありません。start.sh は最初にこの Mac を確かめ、足りないものがあれば
理由を出して止まります（--force でメモリの確認だけ飛ばせます）。

ダウンロードの前に、この Mac の GPU で動くかを確かめられます（モデル不要）：  ./abyss-metal-test
（最後の行が「OK: N passed, 0 failed」なら大丈夫です。FAIL と出たら報告をお願いします。）

モデル（36 GB 以上の Mac。約 36 GB のダウンロード）：上の hf download のコマンドのとおりです（00002 は要りません）。
36 GB 未満の Mac は、下の「快適に使うために」のファイルです。

起動：  ./start.sh   （モデルの場所が違うときは --model と --ple で指定）

初回は、このフォルダーに .venv と tok/ を作り、metal.json を書きます。「ready: http://127.0.0.1:8095/v1 ...」と
出たら使えます。--no-mtp で MTP を切れます（出力は同じで、遅くなります）。エンジンのログは abyss-metal.log です。

MLX 版（mlx-community/Qwen4-35B-A3B-oQ4e-mtp、フォルダー）：  ./start.sh --model <MLX のフォルダー> --tok-gguf <gguf>
フォルダーには GGUF のヘッダーがないので、トークナイザー（tok/）は初回だけ Qwen4 の GGUF から作ります（--tok-gguf、
ヘッダーだけ読みます）。MLX のフォルダーでも MTP は ON です（0.2.6 から。--no-mtp で OFF）。

「開けません」「壊れています」と出たら、ブラウザーでダウンロードしたため macOS が印を付けています。ターミナルから
start.sh を実行すれば自動で外します。手で外すときは：  xattr -dr com.apple.quarantine <このフォルダー>
（Apple の公証は受けていません。macOS 15 では右クリック →「開く」では通らないので、上の xattr か、システム設定 →
プライバシーとセキュリティ →「このまま開く」を使ってください。curl でダウンロードすれば、この印は付きません。）

快適に使うために（モデルがメモリを約 26 GB 確保します。残りを macOS とほかのアプリで分け合います。engram（11.5 GB）は
macOS がファイルのキャッシュに置ける分だけ置き、そのぶん速くなります）：
- メモリは 64 GB 以上を推奨します。36 GB と 48 GB でも収まる計算です（試していません）が、残りは約 10 GB と約 22 GB です。
  使っている間は Chrome などの大きなアプリを閉じてください。64 GB 未満の Mac では start.sh が起動時にそう知らせます。
- 24〜35 GB の Mac（0.2.4 から。実機では試していません）：start.sh は UD-IQ2_M（15.09 GB）を MTP なしで使います。
  約 15.2 GB を確保し、GPU の上限（24 GB で 17.2 GB）に収まるので sysctl は要りません。engram といっしょに
  ダウンロードしてください：
      hf download unsloth/Qwen4-35B-A3B-GGUF \
        UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf \
        engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4
  24 GB では、ほかに残るのは約 9 GB です（32 GB では約 17 GB）。Chrome などの大きなアプリは閉じてください。
  UD-IQ2_M がなく UD-IQ2_XXS があれば、start.sh はそちらを使います（UD-IQ2_M のほうが答えがよいと案内します）。
  2 ビットのファイルは Q4 より答えの質が落ちます。これらの Mac での速さは測っていません（M2・M3 で約 29 tok/s の見込み）。
- 16〜23 GB の Mac（0.2.3 から。実機では試していません）：start.sh は UD-IQ2_XXS（11.88 GB）を MTP なし、文脈 4096 で
  使います。約 11.5 GB を確保します。engram といっしょにダウンロードしてください：
      hf download unsloth/Qwen4-35B-A3B-GGUF \
        UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
        engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4
  16 GB での GPU の上限は macOS の版で変わります。27.3 の 12124 MB なら収まり、27.2 までの 10922 MB では収まらないので、
  start.sh は止まって  sudo sysctl iogpu.wired_limit_mb=12800  を案内します（再起動か =0 で元に戻ります）。0.2.7 から
  start.sh は確かめた値を「start.sh: GPU memory: need ... limit ...」の 1 行に出します。ほかに残るのは約 3.5 GB なので、ブラウザーなどのアプリは閉じてください。2 ビットの
  ファイルは Q4 より答えの質が落ちます。これらの Mac での速さは測っていません（M1 で約 21 tok/s の見込み）。
  詳しくは metal ブランチの docs/metal/README.ja.md にあります。
- ABYSS_PLE=gpu ./start.sh で、0.2.2 より前と同じく engram を GPU に置きます（約 38 GB。48 GB 以上）。
- start.sh は起動の前に空きメモリとモデルの大きさを比べ、足りなければメモリを多く使っているアプリを示します。
  メモリが足りないと macOS が圧縮やスワップを始め、生成が遅くなったり止まったりします。Chrome の
  設定 → パフォーマンス → メモリセーバー も効きます。
- サーバーが動いている間は、画面も含めて Mac がスリープしません（caffeinate -dims）。そうしないとスリープして、
  サーバーが応答しなくなります。./start.sh --display-sleep で画面だけ消せます。--allow-sleep でスリープを許します。
  バッテリー駆動のときや、ノートの蓋を閉じたときは、スリープすることがあります。
- 既知の制限：生成が 0.4〜0.6 秒止まることがあります（0.2.2 からはクリーンの測定で 0 回、ABYSS_PLE=gpu では
  1000 トークンに 1〜3 回）。GPU の計算は終わっているのに、macOS が
  完了を知らせるのが遅れるためです。Abyss 側では避けられず、Linux では起きません。Chrome など GPU を使うアプリを
  開いていると、停止は増えます（測定では 1000 トークンに 3〜14 回。生成は、ある測定では最大で約 3 割遅く、別の測定では
  ほとんど変わりませんでした。開いているページの中身で変わります）。速さが気になるときは、それらのアプリを閉じてください。

不具合の報告：https://github.com/zephel01/Abyss/issues 。ソースからのビルドは metal ブランチの docs/metal/README.ja.md にあります。
報告のしかた：./start.sh --debug で起動し（abyss-metal.log に詳しい記録が残ります）、不具合を再現してサーバーを止め、
./start.sh --report を実行します。Mac の機種と macOS の版、COMMIT、metal.json、ログの最後の部分をまとめた
report-<日時>.tar.gz ができます（ホームフォルダーは ~ に置き換え、プロンプトと回答は入りません）。中を確かめてから添付してください。
