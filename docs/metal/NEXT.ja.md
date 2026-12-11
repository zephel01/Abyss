# abyss-metal：試験版のあとに回したもの

試験版（2026-12-11）の範囲から外して、あとで扱うもの。1 行ずつ。

- 16k・32k の文脈（今は既定・上限とも 8192。超える長さの prefill・生成・メモリ・タイムアウトを確かめる）。
  - 前提（GGUF のメタデータ、2026-12-11 に確認）：`context_length` = 1048576、`rope.freq_base` = 1e7、`rope.dimension_count` = 64、`rope.dimension_sections` = [11, 11, 10, 0]。
    `rope.scaling.*`・yarn・`original_context_length` のキーは無い。つまり 16k・32k は学習時の長さの内側で、RoPE の拡張（YaRN など）は要らない。
    確かめるのは、エンジン側の上限（8192）を上げたときの KV・状態・scratch のメモリ、prefill の時間、タイムアウトだけ。
- G3a：prefill の注意（attention）の中身を列ごとでなくまとめて流す（llama.cpp との prefill の差の残り）。
- ub 512 の調査（8k で ub 2048 より prefill が 2〜3 割遅く、生成は MTP なしで少し速く MTP ありで遅い理由）。
- prefix の再利用（会話の続きで、前のターンまでの KV と状態を使い回す）。v0.1.2 の目玉。
- 小さいメモリの Mac での試験（48 GB 以下、iogpu.wired_limit_mb の案内が正しいか、M1・M2・M4）。
- X を float にする測定（`ABYSS_MM_X=float` の速さと KL を、half と同じ条件で測る）。
- MTP の下書きを 2〜3 個に（見送り。測定は eaadc17 の `ABYSS_MTP_CHAIN` / `ABYSS_MTP_VCOLS`）：
  - 受け入れ率は十分（2〜3 個目も、前が当たったときの率で 0.57〜0.76）。ただし、検証の 3 列目・4 列目が 1 列 5.6〜6.4 ms（2 列目は 3.0〜3.7 ms）で、今は遅くなる。
  - 先に、列を足すコストを下げる（列をまたいでエキスパートをまとめて読む、など）。
  - 下書き N 個には、列ごとの GDN の状態が要る（今は位置の偶奇で 2 つのバッファを使い回すため、3 列目が、外れたときに戻る状態を上書きする）。
- `ABYSS_MTP_SPLIT=1` で、反復ごとに 50〜110 ms の空きが出る件（未調査）。
