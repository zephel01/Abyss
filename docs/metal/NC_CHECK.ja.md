# NC 列 kernel の自己確認（ABYSS_NC_CHECK、0.2.6）

MTP の検証（2 列）では、重みを 1 回読んで 2 列分を計算する NC 列の kernel（`gemv_<型>_c<nc>`、`gemv_rg_f32_c<nc>`、
mix の `gemv_q8w_r1s1_c<nc>` / `gemv_r1_<a>_c<nc>` と `hc_up8_*_c<nc>`、和集合の `gemv_un_*` / `gemv_gu_un_*`）を使う。
これらは 1 列ずつの kernel と同じビットを出すように書いてあり、M3 Max の単体テストではビットまで一致している。
ただ、加算の順序やコンパイラの扱いは GPU の世代で変わりうるので、使う GPU の上で一度だけ確かめる。
考え方は oMLX の row_exact_qmv を参考にした（コードは写していない）。

## しくみ

- 各 NC dispatch（kernel 名と列数、K x M）を初めて encode するときに、その場で確認する。
  - 側の command queue（`Mtl::side_queue`）に同期で投げる。
  - 入力は乱数の x：[-1, 1) で、256 個に 1 個ほど ±64 の外れ値を混ぜる。
  - バッファは確認専用で、NCOL スクラッチは使わない。最初に要るときに確保し、encode が終わったら解放する。head（2048x248320）でも 8 列 × 248320 × 4 B ≈ 8 MB。
  - 同じ重みで、NC kernel と「不合格のとき実際に戻る経路」を両方動かし、出力を float ごとにビットで比べる。
- 比べる相手（戻り先）：

  | 経路 | 戻り先 |
  |---|---|
  | gemv_n / gemv_rg_n | 1 列ずつの gemv（同じ kernel 選択） |
  | mix | `mix(nc=1)` を列ごと（1 列用の r1 / hc_up8 kernel。inject の有無も同じ） |
  | 和集合 | 列ごとの専門家 gemv（ids つき）。union が不合格なら、ルーティングされた専門家はここへ戻る（nc kernel がない） |
  | 共有専門家 | gemv_n として別に確認 |

- 1 ビットでも違えば、その形は以後ずっと戻り先を使う。stderr に次の行を出す。
  `[nc-check] <GPU 名>: <形> bits: X/Y floats differ (first F, max |d| D) -> per-column`
- 答えは最初の dispatch の前に決まり、あとで変わらない。そのため保留の状態がなく、5b の先エンコードとぶつかることもない。
- 生成の終わり（serve では件数が変わったとき）に、stderr へ `nc-check <GPU 名>: N ok / M off / T ms` を出す。

| `ABYSS_NC_CHECK` | 動き |
|---|---|
| `1`（既定） | 確認する |
| `0` | 確認しない（NC kernel をそのまま使う） |
| `log` | 合格した形も 1 行ずつ出す |
| `fail:<kernel 名の一部>[,…]` / `fail:all` | 試験用。合っていても不合格として戻り先を使う |

## M3 Max の結果（2026-12-13）

全形が合格した。

| モデル | 形の数 | 確認の時間 |
|---|---|---|
| GGUF（UD-Q4_K_XL、MTP=1） | 15 | 10〜11.5 ms |
| MLX（oQ4e-mtp、MTP=1） | 13 | 11〜12.7 ms |
| GGUF、`ABYSS_UNION_MIN=2` | 19（和集合 4 を含む） | 13 ms |

- いちばん重いのは head（2048x248320）で、約 5 ms。
- MTP=0 は NC kernel を使わないので、確認は 0 件。

md5（gen 256。既定・`fail:all`・`0` のどれでも同じ）：

| | ja | code | p4k |
|---|---|---|---|
| GGUF | fafa07f9 | f523bef4 | bb0ba00f |
| MLX | 72416275 | f436bb3e | f11830ae |

これは MTP 0 / 1 とも同じ。`fail:all` で全形を戻り先にしても同じ md5 なので、戻り先が正しく動くことも確かめられている。

単体テスト：`abyss-metal-test nccheck`（合成した q8_0 / q6_k の重み、c2 / c8）。合格すること、`fail:all` と
`fail:<名前の一部>` で戻ること、答えを覚えていて 2 回目は確認しないこと、を見る。
