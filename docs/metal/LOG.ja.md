# abyss-metal：ABYSS_LOG の行の形式

エンジン（abyss-metal）が stderr に出す記録の行の決まり。Linux 側の集計スクリプトと `start.sh --debug / --report` は、この形式だけを頼りに読む。

## レベル

| ABYSS_LOG | 出るもの |
|---|---|
| 0（既定・未設定） | 何も足さない。stdout・stderr とも、この仕組みを入れる前と 1 バイトも変わらない |
| 1 | system・model・engine・memory（起動時に 1 回ずつ）、req（リクエストごと）、error、exit |
| 2 | 1 に加えて ub（prefill の ubatch ごと）、mtp（MTP の反復ごと）、pso（その場で作ったパイプラインごと。0.2.7 から） |

範囲外の値は 0〜2 に丸める。値は起動時に 1 回だけ読む。

## 1 行の形

```
abyss-metal: log <kind> key=value key=value ...
```

- 1 行 1 記録。キーの順は下の表の順で固定（足すときは末尾に足す。読む側はキーの名前で読み、位置で読まない）。
- 値に空白・`"`・`=`・`\`・タブが入るとき、または空のときだけ `"..."` で囲み、中の `"` と `\` は `\` を前に付ける。それ以外は裸。
- 値が無いときは `-`。
- 真偽は `0` / `1`。
- `_mb` は 2^20 バイト（MiB）。`_ms` はミリ秒。
- 文字列としてのプロンプトや生成文は出さない（長さと数だけ）。パスはホームを `~` に置き換え、ファイルはファイル名だけ。

## kind ごとのキー

### system（起動時）

| キー | 中身 |
|---|---|
| chip | GPU の名前 |
| gpu_cores | GPU のコア数（IOKit の gpu-core-count） |
| mem_mb | 物理メモリ |
| macos / build | macOS の版とビルド番号 |
| rec_ws_mb | recommendedMaxWorkingSetSize |
| max_buf_mb | maxBufferLength |
| max_tg | 1 スレッドグループの最大スレッド数 |
| family | 対応する最も新しい Apple GPU ファミリ（apple7 = M1 …） |

### model（モデルを読めたあと）

| キー | 中身 |
|---|---|
| file / size_mb | 本体 GGUF（分割なら 1 つ目）のファイル名と大きさ |
| sha1m | 先頭 1 MB の SHA-256 の先頭 16 桁（同じファイルかどうかの目印。全体のハッシュではない） |
| mtp | MTP の層があるか |
| engram / engram_mb / engram_sha1m | engram の表（無ければ `engram=-` だけ） |

### engine（エンジンを用意できたあと）

| キー | 中身 |
|---|---|
| commit | ビルドした commit（短い形。作業中の変更があれば `-dirty`） |
| metallib | 読んだ metallib のパス |
| mode | serve / bench など（`--` を除いた名前） |
| env.ABYSS_* | 設定されていた ABYSS_ の環境変数すべて（名前順） |
| ctx / ctx_src | 文脈の長さ。src は default / arg（--max-context）/ ids（--ids で伸ばした） |
| prefill, ubatch, ub_split, mtp, prefix, prefix_max, prefix_live | 実際に使う値。それぞれ `<名前>_src` が env / default |

### memory（メモリの確認のとき）

weights_mb, engram_mb, kv_mb（K・V・ik・pooled）, state_mb（conv・ssm の状態）, scratch_mb（そのほかのバッファ）, ckpt_mb（prefix のチェックポイント分）, total_mb, rec_ws_mb, fits。小数 1 桁。

0.2.7 から（#75）：ncc_mb（nc-check が一時に取るバッファの最大）、wired_mb（sysctl iogpu.wired_limit_mb。0 は macOS の既定）、lim_mb（判定に使う上限）、lim_src（sysctl / metal：上限の出どころ）、margin_mb（判定の余裕。512）、macos。total_mb に ncc_mb が入り、fits は total_mb + margin_mb ≤ lim_mb。

### warm（0.2.7 から。モデルを読んだあと、make_resident の前）

pipelines（バックグラウンドで作り始めたパイプラインの数）、run（そのうち prefill と decode の kernel の分）、nc（nc-check の複数列の kernel の分）、ms（作り始める呼び出しにかかった時間。作るのは別のスレッド）。IQ2_XXS の 16 GB の設定で 174 = 68 + 106。ABYSS_PSO_WARM=0 のときは出ません。終わりの様子は stderr の `abyss-metal: pipelines: N made on use (W ms waited), background D of T in B ms` の 1 行に出ます（--gen は nc-check の行のあと、serve は最初のリクエストの nc-check のあと）。N はその場で作った本数、W はその場で作った時間とバックグラウンドの完成を待った時間の合計。

### ncc（0.2.7 から。nc-check の 1 本ごと）

key（重みの型と列数）、ok、ms（その 1 本にかかった時間、小数 2 桁）、pso_ms（パイプラインを作った、またはバックグラウンドの完成を待った時間）、pso_new（その 1 本で新しく作ったパイプラインの数）、gpu_wait_ms（コマンドバッファの完了を待った時間。GPU のほかの仕事の後ろに並んだ分も入る）、gpu_ms（GPU の上での時間、小数 3 桁）。

### pso（0.2.7 から。ABYSS_LOG=2 のときだけ）

name（kernel の名前）、ms（作るのにかかった時間、小数 2 桁）。前倒しに入っておらず、使うときにその場で作ったパイプラインを 1 本ずつ出します。

### req（serve のリクエストが終わるごと。DONE の直前）

| キー | 中身 |
|---|---|
| n | 何番目のリクエストか（1 から） |
| rid | GEN 行の `rid=` の値（無ければ `-`） |
| prompt | プロンプトのトークン数 |
| resume | gemv（gemv で読んだ）/ fresh / live / checkpoint（prefix の再利用元） |
| at / saves / row_rewritten | 再利用した長さ、保存したチェックポイントの数、MTP の行 L-1 を書き直したか |
| pf_gpu_ms / pf_wall_ms | 読み込みの GPU 時間と実時間 |
| gen / gen_wall_ms | 生成したトークン数と実時間 |
| gen_ms_tok | 1 トークンあたりの GPU 時間（1 個目を除く。1 個以下なら `-`） |
| mtp_acc / mtp_off | MTP の下書きが当たった数と出した数（MTP なしなら `-`） |
| finish | eos / eof / quit / stop / length |
| alloc_mb | その時点の currentAllocatedSize |
| thermal | NSProcessInfo の thermalState（0 = nominal … 3 = critical） |

### error（ERR を返すとき、起動に失敗したとき）

n と rid（リクエストのときだけ）、stage、reason。stage は init / load / memory / resident / request（GEN 行が正しくない）/ read（prefill 中）/ gen（生成中）。
ERR 行・起動失敗の stderr の文は今までどおりで、log error はレベル 1 以上のときだけ、それに添えて出る（レベル 0 を 1 バイトも変えないため）。

### exit（serve が終わるとき）

reason（quit = QUIT を受けた / eof = stdin が閉じた）、reqs（受けたリクエストの数）、last_n、last_finish。

### ub（レベル 2、prefill の ubatch ごと。そのリクエストの prefill が成功したとき、まとめて）

n, i（何番目の ubatch か）, p（開始位置）, t（トークン数）, cbs（コマンドバッファの数）, gpu_ms（小数 2 桁）。

### mtp（レベル 2、MTP の反復ごと）

n, step, gpu_ms, draft_ms, verify_ms（ABYSS_MTP_SPLIT なしでは 1 つのコマンドバッファなので `-`）, acc（その反復で当たった下書きの数）。

## serve の終わり方（この仕組みと一緒に入れたもの）

- SIGINT・SIGTERM・SIGPIPE は無視する（CUDA 版の generate.cpp と同じ考え）。止めるのは QUIT か stdin を閉じること。
- 生成の途中で stdin が閉じたら、そこで生成を止める（前は最後まで生成していた）。このとき `log error stage=gen reason=eof` と `log exit reason=eof`。

## 例（M3 Max、レベル 1・2）

```
abyss-metal: log system chip="Apple M3 Max" gpu_cores=40 mem_mb=65536 macos=27.0 build=26A428 rec_ws_mb=53084 max_buf_mb=39813 max_tg=1024 family=apple9
abyss-metal: log req n=1 rid=1 prompt=64 resume=fresh at=0 saves=1 row_rewritten=0 pf_gpu_ms=312.9 pf_wall_ms=338.3 gen=32 gen_wall_ms=310.7 gen_ms_tok=9.427 mtp_acc=15 mtp_off=17 finish=length alloc_mb=35930 thermal=0
abyss-metal: log error n=6 rid=6 stage=request reason="prefill= takes gemv or gemm"
abyss-metal: log ub n=1 i=1 p=60 t=3 cbs=5 gpu_ms=90.47
```

## ABYSS_TIME_TRACE（生成中の停止を調べる）

`ABYSS_TIME_TRACE=<ファイル>` を付けると、生成（decode）の 1 トークンごとに 1 行をそのファイルに追記する。run ごとに `# run n0 <n> max_new <n>` の行が先に入る。既定（未設定・空）では何もしない（完了ハンドラも足さず、時刻も取らない）。付けてもコマンドバッファの中身は同じで、出力のビットは変わらない（GGUF の 9 構成と MLX で md5 一致を確認）。行は run の最後にまとめて書くので、生成中にファイルの書き込みは入らない。

```
ABYSS_MTP=0 ABYSS_TIME_TRACE=/tmp/t.trace abyss-metal --model ... --gen 500 --runs 3
```

1 行の列（空白区切り、トークン n = 1 から）：

| 列 | 意味 |
|---|---|
| 1 t | トークンの番号 n |
| 2 hw | ホストが CB n の待ちから戻った時刻（秒） |
| 3 gap / 4 wake / 5 gpu / 6 step | CB n−1 の終わりから CB n の始まりまで、CB n の終わりからホストが戻るまで、CB n の GPU 時間、ホストの 1 トークンの間隔（ms） |
| 7 majflt / 8 minflt | 前のトークンからの、このプロセスのページフォルト（メジャー / マイナー） |
| 9 pageins | 前のトークンからの、システム全体の page-in（vm_stat の Pageins） |
| 10 t1 | CB n の GPUEndTime |
| 11 t2 | CB n の addCompletedHandler が呼ばれた時刻 |
| 12 t3 | ホストが waitUntilCompleted から戻った時刻 |
| 13 t4 | ホストが CB n+1 の gate を開けた時刻（サンプリングのとき。greedy は 0） |
| 14 commit | CB n+1 を commit した時刻 |
| 15 t5 | CB n+1 の GPUStartTime（無ければ 0） |

10〜15 列はすべて mach_absolute_time の秒（GPUStartTime / GPUEndTime と同じ時計）。

### 停止の見分け方

- **停止**：t5 − t1 > 50 ms（GPU が CB n を終えてから次の CB を始めるまで）。ふだんは 1 ms 未満。
- **A = t2 − t1** が停止のほぼ全部 → GPU は終わっているのに、macOS が完了を知らせるのが遅れている（ドライバー・ファームウェアの完了処理）。Abyss 側では回避できない。greedy では CB n+1 は t1 より前に commit 済みなので、その開始（t5）も同じだけ遅れる。
- **B = t3 − t2** が長い → ホストのスレッドの起床の遅れ。
- **C = t4 − t3** が長い → サンプリングなどホストの処理の遅れ。
- **D = t5 − max(t4, commit)** が長い → 次の CB の GPU への投入の遅れ。
- 停止のときの majflt が 0 で pageins も多くなければ、メモリ（ページアウト）は原因ではない。

### 測定値（2026-12-12、M3 Max 64 GB、macOS 27.0、thermal 0、500 トークン × 3 回、MTP なし）

クリーン（Chrome・Slack・Zed などを終了。memory_pressure 段階 1、空き 45〜79%）：

| 設定 | tok/s 中央値 | 停止 /1000 トークン | 停止の合計 /1000 トークン | 最長 | 停止のうち A が長かったもの | 停止時の majflt |
|---|---|---|---|---|---|---|
| MLX greedy | 78.9 | 2.0 | 0.85 s | 432 ms | 3 / 3 | 0 |
| MLX サンプリング | 76.8 | 2.0 | 0.79 s | 440 ms | 3 / 3 | 0 |
| GGUF greedy | 73.2 | 2.7 | 1.56 s | 613 ms | 4 / 4 | 0 |
| GGUF サンプリング | 73.6 | 1.3 | 0.80 s | 648 ms | 2 / 2 | 0 |
| 1 層だけ（小さい CB） | 181.6 | 7.3 | 2.97 s | 442 ms | 11 / 11 | 0 |

Chrome 使用中（Chrome の RSS 合計 5.5〜12.8 GB、memory_pressure 段階 1）：

| 設定 | tok/s 中央値 | 停止 /1000 トークン | 停止の合計 /1000 トークン | 最長 | 停止のうち A が長かったもの | 停止時の majflt |
|---|---|---|---|---|---|---|
| MLX greedy | 77.2 | 2.7 | 1.36 s | 577 ms | 4 / 4 | 0 |
| MLX サンプリング | 51.1 | 14.0 | 6.53 s | 577 ms | 21 / 21 | 0 |
| GGUF greedy | 60.7 | 7.3 | 4.30 s | 717 ms | 11 / 11 | 0 |
| GGUF サンプリング | 50.9 | 9.4 | 5.69 s | 734 ms | 14 / 14 | 0 |
| 1 層だけ（小さい CB） | 99.5 | 18.0 | 8.21 s | 553 ms | 27 / 27 | 0 |

- どの停止も A（t2 − t1）が 360〜730 ms で停止のほぼ全部、B は 0.01 ms 前後。ホストの起床・サンプリング・メモリではない。
- 停止の 1 秒間のほかのプロセスの GPU 時間（ioreg の AGXDeviceUserClient の accumulatedGPUTime、sudo なし）は、WindowServer・Claude デスクトップ・Chrome ともふだんと同程度で、ほかのプロセスが GPU を占めていたわけではない。
- 1 層だけの小さい CB でも同じ長さの停止が出るので、モデルの大きさや CB の重さによらない。Ubuntu（CUDA / HIP）では同じ現象は出ていない。
- このため macOS 側（GPU の完了処理）の現象と判断し、README の既知の制限に書いた。
