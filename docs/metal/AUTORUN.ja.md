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

- MLX の MTP：受理率 ja 72〜74%、code 71〜78%、英文 92〜95%。verify が幹を列ごとに読むので、1 反復は 22 ms（decode を速くした後は 19.2 ms）。ja・code では MTP なしと同じくらいで、速くなるのは英文だけ（GPU で −13%）。MLX ではデフォルト OFF（`ABYSS_MTP=1` で ON）。GGUF はこれまでどおり ON。
- serve：start.sh に `--model <MLX のフォルダー> --tok-gguf <GGUF>` を足した。serve/server.py は変えていない。
- 次にやること：下の「TODO（次回）」。
- 守ったこと：push は metal だけ。タグ、Release、HF へのアップロード、macOS の設定変更はしていない。

## TODO（次回）

### MLX の MTP：verify の 2 トークンまとめ読み ＋ エキスパートの重複まとめ（affine 版）

- 中身：幹の 2 列 gemv（NC）の affine 版、verify の 2 列が選んだエキスパートの union を 1 回で読む mm_id の affine 版。GGUF の経路はどちらもある。
- 今（12-12 14:20、温度状態 0、GPU 時間）：MTP なし 1 トークン 11.28 ms。MTP あり 1 反復 19.2 ms（verify が幹を 2 回、エキスパート 16 個 / 層を読む）。損益分岐は受理率 70%。
- 1 反復の目標：**16.6 ms 以下**。根拠は GGUF 版の比（1 反復 17.6 ms ÷ MTP なし 12.0 ms = 1.47）を MLX の 11.28 ms にかけた値。union でエキスパートは 16 → 12〜13 個 / 層。損益分岐は受理率 47% まで下がる。
- 期待値（16.6 ms のとき、受理率は今の値。wall は GPU の 0.95 倍で見積もり）：

  | テキスト | 受理率 | 1 トークン GPU | 今（MTP なし） | 期待 | wall の見積もり |
  |---|---|---|---|---|---|
  | ja | 72.3% | 9.63 ms | 11.28 ms | −15%（+17% tok/s） | 約 99 tok/s |
  | code | 71.1% | 9.70 ms | 11.28 ms | −14%（+16% tok/s） | 約 98 tok/s |
  | 英文（kl_en） | 95.4% | 8.50 ms | 11.28 ms | −25%（+33% tok/s） | 約 112 tok/s |

- 確かめ方：md5 は MTP なしと同じになること（ja 72416275、code f436bb3e）、反復 16.6 ms 以下、ja で +3% 以上なら MLX でもデフォルト ON。
- 見積もり：2〜3 時間。

## 次回の準備（12-12 14:15〜14:50）

### 1. MLX oQ4e と GGUF の対比

- 大きさと bit 幅（safetensors / GGUF のヘッダーから。bit / 重みは scale・bias 込み）：

  | 部分 | GGUF GB | GGUF bit/重み | GGUF の型 | MLX GB | MLX bit/重み | MLX の型 |
  |---|---|---|---|---|---|---|
  | expert | 21.39 | 5.31 | Q5_K 8.86, Q4_K 7.25, Q6_K 5.28 | 18.12 | 4.50 | a4g64 18.12 |
  | shared expert | 0.13 | 8.52 | Q8_0 0.13, F32 | 0.13 | 8.25 | a8g128 0.13, a8g64 |
  | attention | 1.55 | 8.52 | Q8_0 1.54, F32 | 1.56 | 8.51 | a8g64 1.56, BF16 |
  | embed | 0.29 | 4.50 | IQ4_NL 0.29 | 0.54 | 8.50 | a8g64 0.54 |
  | lm_head | 0.42 | 6.56 | Q6_K 0.42 | 0.41 | 6.50 | a6g64 0.41 |
  | PLE | 11.56 | 4.51 | IQ4_NL 11.52, BF16, F32, F16 | 12.82 | 5.00 | a4g32 12.80, a8g64, BF16, I64 |
  | MTP | 0.59 | 5.53 | Q5_K 0.59, BF16, F32 | 0.51 | 4.75 | a4g64 0.45, a8g64 0.05, a8g128, BF16 |
  | hyper-conn | 0.19 | 8.55 | Q8_0 0.18, F32 | 0.18 | 8.51 | a8g64 0.18, BF16 |
  | vision | — | — | なし | 0.89 | 16.00 | BF16 0.89 |
  | other | 0.11 | 25.85 | F32 0.08, BF16 | 0.04 | 16.00 | BF16 |
  | 合計 | 36.23 | 5.14 | | 35.22 | 4.96 | |

  - GGUF は本体 23.6 GB ＋ engram（PLE の表）11.5 GB。MLX は 1 つのフォルダーで 35.2 GB（使わない vision 0.9 GB を含む）。
  - 大きな違いはエキスパート：GGUF は Q4_K / Q5_K / Q6_K を層ごとに混ぜて 5.31 bit、MLX は全部 4 bit（group 64）で 4.50 bit。読み込む量が 15% 少ないので decode が速い。
  - 埋め込みは MLX が 8 bit、GGUF が 4 bit（IQ4_NL）。PLE は MLX 5.0 bit、GGUF 4.5 bit。
- `--score` の差（参照は CUDA の GGUF、MLX は今の既定 = GEMM prefill、GGUF は 48b0eee）：

  | テキスト | top-1 GGUF | top-1 MLX | KL GGUF | KL MLX | nll GGUF | nll MLX | nll の差 |
  |---|---|---|---|---|---|---|---|
  | kl_code | 92.17% | 88.65% | 0.0309 | 0.0682 | 2.333 | 2.332 | −0.001 |
  | kl_en | 95.69% | 91.39% | 0.0167 | 0.0629 | 1.136 | 1.101 | −0.035 |
  | kl_ja | 88.06% | 82.19% | 0.0538 | 0.0987 | 3.277 | 3.260 | −0.017 |
  | kl_md | 91.98% | 92.37% | 0.0188 | 0.0375 | 2.465 | 2.497 | +0.032 |
  | gen_ja | 94.53% | 89.26% | 0.0396 | 0.1578 | 0.362 | 0.492 | +0.130 |
  | gen_code | 94.73% | 92.77% | 0.0143 | 0.0459 | 0.240 | 0.297 | +0.057 |
  | gen_p4k | 96.09% | 94.92% | 0.0144 | 0.0303 | 0.227 | 0.242 | +0.015 |

  - 参照が GGUF なので top-1 と KL は GGUF が有利。量子化に左右されにくい自然な文章（kl_*）の nll は 4 本中 3 本で MLX が同じか小さい。gen_* は GGUF 自身が生成した文なので GGUF が有利。

### 2. 温度状態 0 での再測定（3 回を交互に、中央値）

- --gen 256、GPU 時間（ms / トークン）。wall の tok/s は、ほかのアプリ（この作業で起動していないもの）が CPU を使っていて回ごとに 49〜85 tok/s と大きく揺れたので、GPU 時間で比べる。

  | | ja | code | 英文（kl_en） |
  |---|---|---|---|
  | MLX、MTP なし | 11.28 | 11.31 | 11.28 |
  | MLX、MTP あり（1 トークン） | 11.14 | 11.23 | 9.87 |
  | MLX、MTP あり（1 反復 / 受理率） | 19.19 / 72.3% | 19.22 / 71.1% | 19.21 / 95.4% |
  | GGUF、MTP なし | 12.02 | 12.03 | 12.01 |
  | GGUF、MTP あり（1 トークン） | 11.26 | 10.13 | 9.40 |
  | GGUF、MTP あり（1 反復 / 受理率） | 17.72 / 57.4% | 17.58 / 73.5% | 17.63 / 88.2% |

- prefill p4k（4028 トークン）：MLX 918 tok/s（892〜920）、GGUF 759〜848 tok/s（3 回目は温度状態 1 で 576）。
- md5 は MTP あり・なしで同じ（MLX ja 72416275 / code f436bb3e / en bf6a06f2、GGUF fafa07f9 / f523bef4 / a803889a）。
- MLX の MTP は、hc の GEMV（6）で verify も速くなり、22.1 → 19.2 ms / 反復。

### 3. prefill の GEMM 経路と `ABYSS_MLX_GEMM=0`、500 トークン生成の比較

- `--serve` で GEN 500（greedy）、プロンプトは gen_ja の 64 / gen_code の 77 トークン。全文は MLX_SAMPLES.ja.md。

  | | 分かれた位置 | 先頭 256 の md5（GEMM / gemv） | 中身 |
  |---|---|---|---|
  | ja | 190 トークン目 | 72416275 / f20874cb | どちらも正しい日本語。gemv の方には「左右的」「开学」と中国語が 2 か所混じる（190 トークン目以降）。GEMM の方には混じらない |
  | code | 94 トークン目 | f436bb3e / 3afdd000 | どちらも LRU キャッシュの設計を考える英文。分かれた後、GEMM は説明を続け、gemv はコードを書き始める |

  - 先頭 256 の md5 は `--gen` で測ったものと同じ（serve と --gen が同じ出力）。
  - 分かれるのは prefill の足し算の順（GEMM は half のタイル）で、1 位と 2 位が近い位置で入れ替わったため。どちらが良いとは言えないが、中国語の混じりは gemv の方だけだった（1 本だけなので傾向とは言えない）。

### 4. 配布用インストールの確認（ユーザーの依頼、14:43〜14:50）

- 先に、14:17〜14:43 にこちらが測定（2・3）で何度もエンジンを起動していた。ユーザーの 1 回目（16.9 tok/s、24 トークンの prefill に 30 秒）と 2 回目の OOM はこの時間と重なる（2 本のエンジンで約 36 GB ずつ、working set 53 GB を超える）。
- /tmp/abyss-try/inst2/current（e1a0307）の start.sh --debug で、日本語の質問 3 回（ストリームなし）：

  | | 回 | prompt | prefill | decode（wall） | decode（GPU） | MTP |
  |---|---|---|---|---|---|---|
  | GGUF | 1 | 33 | 46.0 tok/s | 102.8 tok/s | 9.43 ms | 17/20 |
  | GGUF | 2 | 28 | 52.4 tok/s | 92.2 tok/s | 9.38 ms | 116/141 |
  | GGUF | 3 | 32 | 165.1 tok/s | 91.3 tok/s | 10.37 ms | 114/180 |
  | MLX | 1 | 33 | 187.0 tok/s | 35.0 tok/s | 11.26 ms | OFF |
  | MLX | 2 | 28 | 44.0 tok/s | 33.1 tok/s | 11.37 ms | OFF |
  | MLX | 3 | 32 | 135.0 tok/s | 33.8 tok/s | 11.41 ms | OFF |
  | MLX | p4k | 4060 | 805〜920 tok/s | 24〜72 tok/s | 12.4〜12.7 ms | OFF |

  - OOM は出なかった（単独なら出ない）。ABYSS_UBATCH=512 での再試行は不要だった。
  - 答えはどれも正しい（東京、3,776 m、俳句の説明）。
  - 短いプロンプトの prefill は 30 トークン前後で、GPU は 0.14〜0.18 s。tok/s が小さく見えるのは、1 回目の読み込みの wall が長いことと、短いので割り算が小さくなるため。
  - MLX の decode は GPU 時間が開発時と同じ（11.3 ms ≒ 88 tok/s）なのに、wall は 33〜35 tok/s。GGUF（MTP あり、反復ごとに 2 トークン近く出る）は 91〜103 tok/s で揺れが小さい。MTP なしは 1 トークンごとに GPU を待つので、CPU 側の遅れが 1 トークンごとに乗る。2 の測定でも MTP なしの wall だけが大きく揺れていた。仮説：ほかのアプリが CPU を使っていて、トークンの間に GPU が待たされる（あるいは GPU のクロックが下がる）。ほかのアプリを止めた状態で測り直すまで、原因は決められない（修正はしていない）。
  - ./start.sh --report の summary.txt：9 件、すべて温度状態 0、decode GPU の中央値 11.26 ms、エラー 1 件（ユーザーの 2 回目の OOM）。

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
- MTP を測り直した：温度状態 1 では反復 24.7 ms だった。温度状態 0 で測り直すと 19.2 ms（「次回の準備」の 2）で、ja・code は MTP なしと同じくらい、英文だけ速い。MLX の MTP は OFF のまま。
- 確認：abyss-metal-test 579 件 OK、GGUF の md5 9 組を 2 回ずつ 2 巡すべて一致、host テスト 70290 件 OK、test_docs_pairs OK、test_abyss_log OK。
- commit 67fe126。CI：tests、metal-build とも成功。
