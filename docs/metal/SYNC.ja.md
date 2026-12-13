# CB のつなぎと CPU との同期を軽くする（候補 5 の設計メモ）

OMLX_COMPARE.ja.md の 10 節と 12 節で見た「合間」（前の CB の GPU 終了から次の CB の GPU 開始まで）を縮める。
MLX の経路では、合間が MTP なしで 0.6 ms/トークン、MTP ありで 1.0 ms/iter あった。

## 5a：CB どうしのつなぎを MTLEvent に、待ちを spin に

**わかったこと**
- MTP なしの経路は、CB t＋1 を commit してから CB t を待つ。それでも 0.65 ms 空いていた。
- CB t＋1 は、先頭で CB t の signal を `encodeWaitForEvent` で待つ。このイベントが MTLSharedEvent だと、GPU だけで解決せず、合間がほぼこの待ちになっていた。
  - 試しに GPU 専用の MTLEvent にすると、合間は 0.001 ms になった。
  - GGUF の経路（host の PLE）の 0.2 ms も、ほぼ同じ理由だった。

**入れたもの**
- `Mtl::ievent`（MTLEvent）を足した。CB は ievent を待ち、終わりに ievent と event（shared）の両方に同じ値を signal する。
- ホストが見る値（`done()`、`signaledValue`、listener）は、今までどおり event のまま。
- `ABYSS_CBEV=shared` で元のやり方に戻せる。
- 待ち：`ABYSS_WAIT=spin`（既定）では、waitUntilCompleted の前に event を `ple_spin` で見る。`ABYSS_WAIT=block` で元に戻せる。
  - MTP なしでは次の CB がもう積んであるので、spin が効くのは CPU が CB 1 本分以上遅れたときだけ。要るかどうかは測定で決める。
- GPU に送る命令は変わらないので、md5 は変わらない。

## 5b：MTP ありで、次の iter を待っている間にエンコードしておく

**今の順番**
1 iter は次の順で進む。

- 待つ。
- out を読み、受理を判定する。
- emit する。
- 次の iter の CB をエンコードして commit する。

このため、エンコード（0.6 ms）の間 GPU が空く。

**変える順番**
- CB を commit したあと、待つ前に、次の iter の CB を 2 通り（受理した場合と、しなかった場合）エンコードしておく。commit はしない。
  - 次の iter の引数（q、rs、rows_p、rows_rs、c0・c1）は、2 通りとも今の iter の値から決まる。
  - 受理した場合：q＋2、rs＝c1、rows_p＝q＋1、rows_rs＝c0。
  - しなかった場合：q＋1、rs＝c0、rows_p＝−1。
- 待って、判定して、hist を書き、emit する。ここまでは今と同じ。
- 続けるときだけ、合うほうを commit する。もう一方は commit せずに捨てる。
- **投機で commit はしない**。commit の時点と、そのときの hist の中身は今と同じなので、止まったとき・キャンセルしたとき・serve で続きから再開したときの状態も、今と同じになる。

**ev_ の扱い**
- 今の CB が E を signal するとする。2 通りとも E を待ち、E＋1 を signal するようにエンコードする（2 本目の前に ev_ を E に戻す）。
- 捨てたまま抜けるとき（止まった、上限に達した）は、ev_ を E に戻してから finish() に入る。戻さないと、finish() の CB が来ない E＋1 を待ち続けてしまう。
- `Engine::end(cb, enc, commit)` に commit するかどうかの引数を足し、`Engine::set_ev()` を足す。

**エンコードがホストの状態を変えないこと**
- encode・encode_mtp が書き換えるのは、col_・pend_・enc_・disp_count・hz_ など、エンコード 1 回の中だけの状態。これらは begin で毎回戻る。
- ホスト側で hist を読むこともない。
- ただし、どこまで深く呼んでも同じかは md5 で確かめる。受理する iter としない iter が、どちらも何十回も通る。

**入れる範囲**
- greedy、split なし、host の PLE なし（MLX の経路）、ABYSS_PROFILE なし。
- それ以外（GGUF の host の PLE、sampled、split）は今のまま。GGUF の経路は、PLE の行を判定のあとに書くので、同じ形にはならない。
- `ABYSS_MTP_PRE=0` で元に戻せる。

**見込み**
- 1 iter あたり、合間 1.0 ms のうちエンコードの 0.6 ms ほどが消える。
- 残るのは、判定から commit までと、commit から GPU 開始までの分。
- TIME 行の enc は、エンコードではなく commit だけの時間になる。

## 見送ったもの

- 受理の判定を GPU でする、層をいくつかずつ GPU に流す。5a と 5b のあとに残る分（0.1〜0.2 ms）に比べて、作り替えが大きい。
