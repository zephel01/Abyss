# abyss-metal：試験版のあとに回したもの

試験版（2026-12-11）の範囲から外して、あとで扱うもの。1 行ずつ。

- temperature・top_p・top_k などのサンプリング（今は貪欲生成のみ。指定はログに 1 行出して無視）と、サンプリングと MTP の組み合わせ。
- 16k・32k の文脈（今は既定・上限とも 8192。超える長さの prefill・生成・メモリ・タイムアウトを確かめる）。
- G3a：prefill の注意（attention）の中身を列ごとでなくまとめて流す（llama.cpp との prefill の差の残り）。
- ub 512 の調査（8k で ub 2048 より prefill が 2〜3 割遅く、生成は MTP なしで少し速く MTP ありで遅い理由）。
- prefix の再利用（会話の続きで、前のターンまでの KV と状態を使い回す）。
- 小さいメモリの Mac での試験（48 GB 以下、iogpu.wired_limit_mb の案内が正しいか、M1・M2・M4）。
- X を float にする測定（`ABYSS_MM_X=float` の速さと KL を、half と同じ条件で測る）。
