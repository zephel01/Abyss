# 自動で進めた作業の記録（2026-12-11 夜〜12-12 12:00）

返事を待たずに進めた作業の記録。項目ごとに 時刻・コミット・結果・数字・判断 を書く。
測定はすべて M3 Max（GPU 40 コア、64 GB）、温度状態 0 で行った。

## まとめ

- 短い prefill（32 トークン未満）を gemv で読むようにした（T=3 で約 90 → 20 ms）。GGUF の md5 の約束は変わらない。
- MLX 版（mlx-community/Qwen4-35B-A3B-oQ4e-mtp）を `--model <フォルダー>` で読めるようにした。`--score` の nll は GGUF 版とほぼ同じ。
- MLX 版の速さ（M3 Max、温度状態 0）：

  | | 始め | 今 | GGUF 版 |
  |---|---|---|---|
  | prefill ja 64 トークン | 約 70 tok/s | 326 tok/s | 302 tok/s |
  | prefill p4k 4028 トークン | 131〜135 tok/s | 908〜918 tok/s | 836〜877 tok/s |
  | decode ja（MTP なし） | 75.8 tok/s | 84.0 tok/s | 77〜81 tok/s（gemv） |

- MLX の MTP：受理率 ja 73.5%、code 78.3%、英文 92.5%。verify が幹を列ごとに読むので 1 反復 22〜25 ms かかり、損益分岐に届かない。MLX ではデフォルト OFF（`ABYSS_MTP=1` で ON）。GGUF はこれまでどおり ON。
- serve：start.sh に `--model <MLX のフォルダー> --tok-gguf <GGUF>` を足した。serve/server.py は変えていない。
- 次にやること：MLX の MTP を使えるようにするには、幹の 2 列 gemv と union の affine 版が要る（MLX.ja.md の 8 節）。
- 守ったこと：push は metal だけ。タグ、Release、HF へのアップロード、macOS の設定変更はしていない。

## 記録

### 1. 小さい T の prefill を gemv で読む（案 A）

- 12-11 23:47 開始（実装と交わる点の測定は 12-11 夜に済ませていた）。
- 中身：`ABYSS_PREFILL=gemm` のとき、読むトークン数が `ABYSS_PREFILL_SMALL`（既定 32）未満の読み込みは gemv の経路で読む。0 ですべて GEMM。交わる点の表と理由は PREFILL_GEMM.ja.md の「短い読み込みは gemv で読む」。
- md5（各 2 回、2 回とも同じ）：

  | 経路 | ja | code | p4k |
  |---|---|---|---|
  | gemv（SMALL=0 / 既定） | 340dd112 | d3001c78 | 8c29e913 |
  | gemm（SMALL=0 / 既定） | fafa07f9 | f523bef4 | bb0ba00f |
  | gemm + MTP（SMALL=0 / 既定） | fafa07f9 | f523bef4 | bb0ba00f |

  9 通り × 2（SMALL=0 と既定）すべて基準どおり。md5 の測定はプロンプトが 32 トークン以上なので、既定でも GEMM の経路を通る。
- PREFIX の 20 シナリオ（80e2f2e の実行ファイル と この版の SMALL=0）、6 構成 × greedy / sampled：
  - 生成トークン列は、比べられるところはすべて一致（新しい版で列がずれる箇所はない）。
  - 違いが出たのは MTP ありの e1-stop の長さ（12〜14 トークン、STOP 文字列のあとに MTP の下書き分が何個出るか）と、それを受けて続ける e2-cont（再開位置 36 / 37）だけ。e1-stop の長さは 80e2f2e 同士でも構成ごとに 12 / 13 / 14 と揺れているので、この変更によるものではない。
- 保存点のコピー（blit、4096 位置 121 MB）：save / restore とも中央値 0.68 ms（約 178 GB/s）。
- テスト：abyss-metal-test 521 件 OK、host テスト 70290 件 OK、test_abyss_log 11 件 OK、test_docs_pairs OK。
- 判断：既定にする（短い読み込みは gemv の方が、T=3 で約 90 → 20 ms、T=17 で約 225 → 96 ms 速い。md5 の約束は SMALL=0 で保たれる）。
- コミット 54599a0（metal に push 済み）。CI：tests・metal-build とも成功。

### 2. MLX 版（mlx-community/Qwen4-35B-A3B-oQ4e-mtp）を読む（ステップ 1：動かす）

- 12-12 00:00 頃開始（ユーザーの指示で最優先。設計は MLX.ja.md）。
- 中身：`--model <MLX のディレクトリ>` で safetensors を読む。量子化テンソルは affine のブロック型（A4G64 / A6G64 / A8G64 / A8G128）に詰め直し、PLE の表（4 bit / group 32、約 12.8 GB）はコピーなしで包む。gemv / gemv_gu / gemv_rg の affine 版、embed_a8g64、ple_gather_mlx を足した。prefill は gemv の経路。
- 結果：日本語・コードとも正しい文が出る。decode 75.9 tok/s（GGUF 版 gemv 77〜81）。MTP は受理 0.735 だが速くならない。
- `--score`：自然な文章 4 本の nll が GGUF 版とほぼ同じ（code 2.336 / 2.333、en 1.110 / 1.136、ja 3.271 / 3.277、md 2.494 / 2.465）。表は MLX.ja.md の 7 節。
- GGUF の経路：md5 9 組（2 回ずつ）すべて基準どおり。abyss-metal-test 541 件、host テスト 70290 件、test_abyss_log 11 件、test_docs_pairs OK。
- 途中で直したこと：safetensors の配列が奇数バイト目から始まるファイルがあり（3 本目）、PLE の scale / bias を 1 バイトずつ読むようにした。
- 判断：GGUF の経路は変わらないので入れる。速くするのは次（MLX.ja.md の 8 節）。
- コミット 38659d5（metal に push 済み）。CI：tests は成功。metal-build は 2 回とも GitHub の macOS arm64 ランナーが割り当てられず失敗（「The job was not acquired by Runner」、ビルドは走っていない）。コードの失敗ではないので戻さず、再実行で確かめる。手元のビルドとテストはすべて通っている。- 01:36 3 回目の再実行で metal-build も成功（tests・metal-build とも緑）。


### 3. MLX の MTP を測る（30 分）→ MLX ではデフォルト OFF

- 05:35〜05:45。ユーザーの指示（最適化の前に 30 分だけ測る。損益分岐 約 77% を超えそうになければ打ち切り）。
- 受理率（--gen 256）：ja 73.5%、code 78.3%、md 79.0%、英文 92.5%。1 反復 GPU 22.1 ms、MTP なし 1 トークン 12.34 ms → 損益分岐 約 79%。
- 内訳：verify 約 20.8 ms（幹の重みを列ごとに 2 回読む、lm_head 2 回）、draft head 約 1.3 ms、反復の間の CPU 約 1.5 ms（wall）。
- verify のエキスパート：1 層 16 個（列ごと）。MTP なしは 8 個、union があれば 11.9〜12.9 個。
- 判断：日本語で下回るので打ち切り。MLX ではデフォルト OFF にした（`ABYSS_MTP=1` で ON、GGUF はこれまでどおり ON）。詳しくは MLX.ja.md の 9 節。

### 4. MLX の prefill を GEMM に（affine の mm / mm_id）

- 05:45〜06:00。原因：affine 型に GEMM カーネルがなく ub = 0 で、prefill が 1 位置ずつの gemv（エキスパートも 1 列ずつ）だった。
- 中身：mm.metal に `MqA<BITS, G>` を足して mm_<a*> / mm_id_<a*>、ops.metal に embed_a8g64_t / ple_gather_mlx_t。MLX でも GGUF と同じ ubatch の経路。`ABYSS_MLX_GEMM=0` で前の経路。
- 結果（同じ条件で GGUF と比べる、tok/s）：ja 64 トークン 約 70 → 326（GGUF 302）、code 77 トークン 約 119 → 334（GGUF 309）、p4k 4028 トークン 131〜135 → 908〜918（GGUF 836〜877）。p4k 64 トークンの md5 は gemv の経路と同じ。
- md5 が変わる（MLX の ja 256 トークン f20874cb → 72416275）ので `--score` を取り直した：7 本とも gemv の経路と丸めの差の範囲（nll は 5 本で小さい。表は MLX.ja.md の 10 節）。
- 確認：GGUF の md5 9 組 × 2 回 × 2 周すべて基準どおり、abyss-metal-test 567 件（541 + affine の mm / mm_id 26 件）、host テスト 70290 件、test_docs_pairs、test_abyss_log すべて OK。
- commit 18af6b5（3・4 をまとめて）。CI：tests、metal-build とも成功。

### 5. serve から MLX 版を使う（start.sh）

- 06:00〜06:05。serve/server.py は変えていない（受け渡しは GGUF と同じ）。
- start.sh：`--model` がフォルダーなら MLX（`--ple` なし、MTP はデフォルト OFF）。トークナイザーは `--tok-gguf <gguf>` のヘッダーから初回だけ作る。README.txt（英・日）に使い方を足した。
- 確認：package.sh で作ったフォルダーから起動して ready、/v1/chat/completions（日本語・コード、stream あり・なし）と /v1/models が正しく返る。エンジンのバイナリは 18af6b5 から変えていないので、GGUF の md5 9 組と 567 件はその時の結果のまま（test_docs_pairs、`bash -n start.sh` は OK）。
- commit 28676ab。CI：tests、metal-build とも成功。

### 6. MLX の decode：hc の GEMV を affine 用に

- 06:30〜06:45。プロファイルで、MLX の hyper-connection の mix が GGUF 用の速い経路に乗らず、4 本のカーネル（8192→260 の gemv は 33 threadgroup しか使わない）だった。
- 中身：`gemv_r1_<a>`（1 行を 1 threadgroup）と `hc_up8_<a>`（hc_lo + up + hc_combine を 1 本）。行の和の順は前と同じで、ビットも同じ（テスト 12 件、md5 も同じなので `--score` は不要）。`ABYSS_OLD=hc_gemv` で前の経路。
- 結果（新旧を交互に 3 回の中央値）：decode ja 75.8 → 84.0 tok/s、code 75.8 → 84.6 tok/s（GPU 12.45 → 11.17 ms/トークン、−10%）。3% を超えるのでデフォルトにした。
- MTP を測り直した：反復 24.7 ms、1 トークン 14.3 ms で MTP なし（11.17 ms）より遅い。受理率 100% でも損益分岐に届かないので、MLX の MTP は OFF のまま。
- 確認：abyss-metal-test 579 件 OK、GGUF の md5 9 組を 2 回ずつ 2 巡すべて一致、host テスト 70290 件 OK、test_docs_pairs OK、test_abyss_log OK。
- commit 67fe126。CI：tests、metal-build とも成功。
