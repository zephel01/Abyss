# abyss-metal：ABYSS_LOG の行の形式

エンジン（abyss-metal）が stderr に出す記録の行の決まり。Linux 側の集計スクリプトと `start.sh --debug / --report` は、この形式だけを頼りに読む。

## レベル

| ABYSS_LOG | 出るもの |
|---|---|
| 0（既定・未設定） | 何も足さない。stdout・stderr とも、この仕組みを入れる前と 1 バイトも変わらない |
| 1 | system・model・engine・memory（起動時に 1 回ずつ）、req（リクエストごと）、error、exit |
| 2 | 1 に加えて ub（prefill の ubatch ごと）、mtp（MTP の反復ごと） |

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
