# #75 のあとの直し（0.2.7 に向けて）

#75（M4・16 GB で、start.sh が「GPU の上限を超える」と止まった／nc-check に 4.8 秒かかった）で約束した 2 点と、その確認の記録です。数字はすべて M3 Max（40 コア、64 GB、macOS 27.0）で、16 GB の Mac は `ABYSS_TEST_MEM_MB` などで**真似た値**です。小さい Mac の速さではありません。

## 1. start.sh の GPU の上限の見積もり

### それまで

start.sh はメモリの 2/3（24 GB 以上は 3/4）を上限とみなし、**ファイルの大きさ**と比べていました。#75 の Mac（macOS 27.3）は `recommendedMaxWorkingSetSize` が 12124 MB で、実際に要る量（約 11.0 GB）は収まるのに、start.sh は止まりました。macOS 27.2 では 10922 MB（2/3）で、こちらは本当に足りません。

### 0.2.7

- 上限：`sysctl iogpu.wired_limit_mb` が 0 より大きければその値、0（macOS の既定）なら Metal の `recommendedMaxWorkingSetSize`。
- 要る量：`abyss-metal --mem-check` が、GGUF のメタデータと設定（MTP、文脈、ubatch、ABYSS_EMBED、ABYSS_PLE）から、エンジンが確保するバッファを実際と同じ計算で数えます。重みのページには触れず、GPU のバッファも取りません（Mtl の dry モード：確保の代わりに大きさだけを数える）。
- 判定：要る量 + 余裕 512 MB ≤ 上限。収まらなければ、16 GB の Mac では `iogpu.wired_limit_mb=12800` を、それ以外は要る量 + 1.5 GB を 256 MB 単位に切り上げた値を案内します。案内の値 + 3 GB がメモリを超えるときは「この Mac では収まらない」と出します。
- 起動ログに 1 行：`start.sh: GPU memory: need X MB + margin 512 MB at context C, limit L MB from <出どころ>; macOS V, memory M MB`。エンジン自身も起動のたびに `abyss-metal: memory: need ... : fits` を出します。
- 単体テスト（`abyss-metal-test memfit`、8 本）：16 GB で sysctl 0・rec 12124（収まる）、sysctl 12800（収まる、出どころ sysctl）、rec 10922（収まらない、12800 を案内）、余裕の境目（need 11612 MB は収まり 11613 MB は収まらない：rec 12124 − 512）、need 13100（14848 を案内、too_small）、1 バイトの切り上げ。

### 余裕を 512 MB にした理由

- tracked_bytes に入っていなかったもの：nc-check が一時に取るバッファ（この重みで最大 53 MB）。0.2.7 で要る量に足しました（16 GB の設定で 10,945 → 10,999 MB）。
- make_resident のあと、Metal の `currentAllocatedSize` は tracked より約 0.9 MB 多いだけでした（パイプライン、コマンドバッファなど）。バッファの外で GPU が取る量は小さい。
- 分からないのは、macOS 自身やほかのアプリが同じ上限の中で使う量です。#75 の Mac は 12124 − 11.2 GB ほどで、928 MB の空きで動いていました。それより小さく、ずれを吸える量として 512 MB にしました。

### --mem-check の時間（16 GB の設定、IQ2_XXS、3 回）

| ページキャッシュ | 時間 |
|---|---|
| 空（ファイルを追い出したコピー） | 0.06 / 0.06 / 0.06 s |
| 温まっている | 0.05 / 0.04 / 0.04 s |

最大 RSS 128 MB、ブロック入力 0。自分の実行の直後に読まれているのはヘッダー（10.5 MB）と末尾の 1 ページだけでした。しばらくすると 57 MB ほどがキャッシュに入りますが、mincore で調べるだけのプロセスがファイルを開いても同じように増えるので、エンジンの読みではなく、システム側のスキャンと見ています。

### start.sh を真似た確認（パッケージから、ABYSS_TEST_*）

| メモリ | wired | rec | 結果 |
|---|---|---|---|
| 16 GB | 0 | 10922 | 止まって 12800 を案内（exit 1） |
| 16 GB | 0 | 12124 | 収まる |
| 16 GB | 12800 | – | 収まる（出どころ iogpu.wired_limit_mb） |
| 16 GB | 0 | 11400 | 止まって 12800 を案内 |
| 16 GB | 0 | 11511（境目） | 収まる |
| 24 GB | 0 | 16384 / 18432 | 文脈 8192 で need 14561 MB、収まる |

## 2. nc-check に 4.8 秒かかった理由

### 見立て

報告された時間は 1 本あたり 123〜160 ms（macOS 27.2.1：30 ok / 4813 ms、27.3：15 ok / 1842 ms）で、M3 Max の温まった状態（1 本 1 ms 前後）とも、シェーダーのキャッシュが空の状態（1 本 7〜10 ms）とも大きく離れています。nc-check の時間のほとんどは、初めて使う kernel のパイプラインを作る時間（Metal のコンパイラ）です。インストールや macOS の更新のあと最初の起動ではキャッシュが空で、M4 の 10 コアの GPU に付く CPU 側のコンパイルは M3 Max より遅いと見ています。GPU 自体の時間はどの本も 1 ms 未満です。

### 0.2.7 で入れたもの

- 内訳：`nc-check <GPU>: N ok / M off / T ms (pipelines P ms, gpu wait G ms)`。`log ncc` に 1 本ずつ。
- 前倒し：モデルを読んだあと、nc-check が使うパイプライン（この重みで 102 本）を、Metal の非同期の生成でバックグラウンドで作り始めます。nc-check が来たとき、まだできていないものはその完成を待ちます。`ABYSS_PSO_WARM=0` で 0.2.6 までと同じ。終わりに `abyss-metal: pipelines: N made on use (W ms waited), background D of T in B ms` を 1 行。

### 測定（16 GB の設定、--gen 16、ja、ABYSS_NC_CHECK=log）

キャッシュが空の状態は、ソースを変えずに `-O3 -g -fdebug-macro -D<別の名前>=1` で別の metallib を作って再現しました（中身が違うのでキャッシュが当たらない）。

| | 読み込み | nc-check（パイプライン／GPU 待ち） | その場で作ったパイプライン（待ち） | バックグラウンド | prefill | 起動から終わりまで |
|---|---|---|---|---|---|---|
| 前倒しなし、空 1 | 0.2 s | 422.2 ms（394.7／25.5） | 44（811.0 ms） | – | 1102.9 ms | 1.833 s |
| 前倒しなし、空 2 | 0.2 s | 441.1 ms（417.8／21.1） | 44（849.9 ms） | – | 1135.5 ms | 1.574 s |
| 前倒しあり、空 1 | 0.2 s | 22.7 ms（0.0／21.0） | 15（402.3 ms） | 102 本を 411.4 ms | 889.5 ms | 1.350 s |
| 前倒しあり、空 2 | 0.2 s | 250.4 ms（0.0／248.7） | 15（434.6 ms） | 102 本を 424.8 ms | 940.2 ms | 1.396 s |
| 前倒しなし、温 | 0.2 s | 27.1 ms | – | – | 532 ms | 0.955 s |
| 前倒しあり、温 | 0.2 s | 23.8 ms | – | 102 本を 5.4 ms | 524 ms | 0.952 s |

- 読み込みの時間は変わりません（作るのは別のスレッド）。
- 空 2 の GPU 待ち 248.7 ms は、prefill の仕事の後ろに並んだ分と見ています（パイプラインの待ちは 0）。
- 出力：md5 はすべて c40df426 で同じ。0.2.6（3b0b1a0）との比較も、mlx / q4 / iq2（16 GB の設定）の ja / code / p4k gen 256 と serve ja / code / ja ですべて同じ。テスト 916 本。
- 残り：nc-check の外の prefill・decode の kernel 15 本は、まだ使うときに作っていて、空のキャッシュで約 0.4 秒かかります。次の候補です。

## 報告者への手順（下書き。#75 への投稿は頼まれてから）

0.2.7 を入れたあと、1 回目（インストール直後）と 2 回目を、それぞれ `--debug` を付けて起動し、出力のうち次の行を貼ってください。

1. `start.sh: GPU memory: need ... limit ... from ...; macOS ..., memory ...`：start.sh が見た上限とその出どころ。
2. `abyss-metal: memory: need ... : fits`：エンジンが数えた量。
3. `nc-check <GPU>: N ok / M off / T ms (pipelines P ms, gpu wait G ms)`：T のうちパイプラインに P、GPU 待ちに G。
4. `abyss-metal: pipelines: N made on use (W ms waited), background D of T in B ms`：前倒しで作った本数と時間。
5. `abyss-metal: log ncc ...` の行（1 本ずつ：ms、pso_ms、pso_new、gpu_wait_ms、gpu_ms）と `log warm`。

見たいこと：1 回目は P（または B）が大きく、2 回目は小さくなるか（キャッシュの効き）。2 回目でも 1 本あたり 100 ms を超えるなら、キャッシュではない別の理由を疑います。比べるために、`ABYSS_PSO_WARM=0 ./start.sh --debug` の 1 回もお願いできると助かります。

メモリの判定だけを見るなら `./abyss-metal --model <gguf> --ple <engram> --mem-check`（0.1 秒ほどで `MEMCHECK ...` の 1 行）。
