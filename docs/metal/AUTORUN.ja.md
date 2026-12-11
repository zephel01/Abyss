# 自動で進めた作業の記録（2026-12-11 夜〜12-12 12:00）

返事を待たずに進めた作業の記録。項目ごとに 時刻・コミット・結果・数字・判断 を書く。
測定はすべて M3 Max（GPU 40 コア、64 GB）、温度状態 0 で行った。

## まとめ

（最後に書く）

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

