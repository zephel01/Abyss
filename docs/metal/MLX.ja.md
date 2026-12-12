# MLX 版（mlx-community/Qwen4-35B-A3B-oQ4e-mtp）を abyss-metal で読む

方針は「まず正しく動かし、速くするのはその後」。この文書は設計と、テンソルの対応を数値で確かめた結果の記録。

## 1. 範囲（ステップ 1）

| 項目 | ステップ 1 でやること | 後回し |
|---|---|---|
| 読み込み | `--model <dir>`（config.json と *.safetensors）。GGUF の読み込みはそのまま残す | — |
| 量子化 | MLX の affine（w = scale·q + bias、bf16 の scale / bias）を読む gemv カーネル | GEMM（prefill）、NC 列カーネル、wide 系 |
| prefill | gemv の経路だけ（MLX のときは ABYSS_PREFILL=gemv と同じ扱い） | GEMM prefill |
| MTP | gemv の経路で動かす（列ごとに gemv） | MTP 用の NC / union カーネル |
| トークナイザ | 不要（エンジンはトークン id を受け取る。文字列化は serve/server.py 側） | serve から MLX ディレクトリを指す配線 |

GGUF の経路の md5（gemv / gemm / MTP の 9 組）と abyss-metal-test は変わらないことを毎回確かめる。

## 2. MLX ファイルの形

- safetensors 7 本、3260 テンソル（vision_tower.* は使わない）。
- 量子化テンソルは `X.weight`（U32、下位ビットから詰める）・`X.scales`・`X.biases`（どちらも BF16、[行, K/G]）の 3 つ組。
- 既定は 4 bit / group 64。config.json の `quantization` にテンソルごとの上書きがある。

| テンソル | bits | group |
|---|---|---|
| embed_tokens | 8 | 64 |
| lm_head | 6 | 64 |
| hyper connection（down / up / inject） | 8 | 64 |
| linear_attn の in_proj_* と out_proj | 8 | 64 |
| self_attn の q/k/v/o と index_qk_proj | 8 | 64 |
| shared_expert の gate / up / down | 8 | 128 |
| shared_expert_gate（1 行） | 8 | 64 |
| switch_mlp（エキスパート 256 個） | 4 | 64 |
| PLE の n-gram 表（shards.0..127） | 4 | 32 |

量子化されていないもの（BF16）: mlp.gate（ルーター）、A_log、dt_bias、conv1d、各ノルム。

## 3. テンソルの対応（GGUF 名 ← MLX 名）

数値の確認は、MLX 側を affine で、GGUF 側を tools/gguf_io.py で dequant して cos を比べた。
「一致」は値がそのまま同じ（cos 1.00000）。量子化の違うもの同士は cos 0.999 台を一致とみなす。

MLX 名の頭は `language_model.model.`（L は `layers.N.`）、MTP は `mtp.`。

| GGUF | MLX | 読み込み時の変換 | 確認 |
|---|---|---|---|
| token_embd | embed_tokens | なし（affine 8/64 のまま） | cos 0.994〜0.997（7 行） |
| output | language_model.lm_head | なし（6/64） | cos 0.9996 |
| output_hc_norm | hyper_connection_mixer.hc_norm | 1 + w | 一致 |
| output_hc_down / _up | hyper_connection_mixer.input_mix_weight_down / _up | なし | cos 0.9999 |
| hc_{attn,ffn}_norm | L.{attn,mlp}_hyper_connection.hc_norm | 1 + w | 一致 |
| hc_{attn,ffn}_down_inject | [input_mix_weight_down（256 行）; block_inject_weight（4 行）] | 行で連結 | cos 0.9999 |
| hc_{attn,ffn}_up | input_mix_weight_up | なし | cos 0.9999 |
| attn_qkv_gate | [linear_attn.in_proj_qkv; in_proj_z] | 行で連結、v と z は値ヘッドの並べ替え（下） | cos 0.9999 |
| ssm_beta_alpha | [in_proj_b; in_proj_a] | 行で連結、並べ替え | cos 0.9999 |
| ssm_conv1d | linear_attn.conv1d（[8192,1,4]） | [8192,4]、v の部分を並べ替え、F32 | 一致 |
| ssm_a | linear_attn.A_log | −exp(A_log)、並べ替え、F32 | 一致 |
| ssm_dt.bias | linear_attn.dt_bias | 並べ替え、F32 | 一致 |
| ssm_norm | linear_attn.norm | なし（1 + w ではない）、F32 | 一致 |
| ssm_out | linear_attn.out_proj | 列を並べ替え（128 列 = 64 の group 2 つずつ動かす） | cos 0.9999 |
| attn_q / _k / _v / _output | self_attn.q_proj / k_proj / v_proj / o_proj | なし | cos 0.9999 |
| attn_q_norm / attn_k_norm | self_attn.q_norm / k_norm | 1 + w | 一致 |
| indexer.q_norm / k_norm | self_attn.indexer.q_layernorm / k_layernorm | 1 + w | 一致 |
| indexer.q_proj / k_proj | self_attn.indexer.index_qk_proj の行 [0,512) / [512,1024) | 行で分ける | cos 0.9999 |
| ffn_gate_inp | mlp.gate | F32（BF16 から、値はそのまま） | 一致 |
| ffn_gate_inp_shexp | mlp.shared_expert_gate | F32（ルーターと同じ型にして、1 本の rg カーネルで読む） | cos 0.9999 |
| ffn_{gate,up,down}_shexp | mlp.shared_expert.{gate,up,down}_proj | なし（8/128） | cos 0.9999 |
| ffn_{gate,up,down}_exps | mlp.switch_mlp.{gate,up,down}_proj | なし（4/64） | cos 0.994〜0.996（4 bit 同士の差） |
| blk.1.ple_key / ple_value | layers.1.ple.key_proj / value_proj | なし | cos 0.99999 |
| blk.1.ple_norm_{conv,key,query} | layers.1.ple.norm_{conv,key,query} | 1 + w | 一致 |
| blk.1.ple_conv1d | layers.1.ple.conv1d | [8192,4]、F16 | 一致 |
| per_layer_token_embd（engram） | layers.1.ple.ple_embedding.ngram_embedding.shards.0..127 | 動かさない（下） | cos 0.993〜0.995（7 行、shard の境目を含む） |
| ple の定数（engram の metadata） | ple_embedding.layer_multipliers / ngram_heads_offsets / ngram_heads_vocab_sizes（I64） | そのまま読む | 値が一致 |
| nextn.enorm / hnorm | mtp.pre_fc_norm_embedding / pre_fc_norm_hidden | 1 + w、F32 | 一致 |
| nextn.eh_proj | [mtp.fc_embedding \| mtp.fc_hidden] | 列（K）で連結、embedding が先 | cos 0.9992（逆順は 0.002） |
| nextn.hc_head_norm | mtp.hyper_connection_mixer.hc_norm | 1 + w、F32 | 一致 |
| nextn.hc_head_down / _up | mtp.hyper_connection_mixer.input_mix_weight_down / _up | なし | cos 0.999 |
| blk.40.* | mtp.layers.0.* | 層と同じ規則 | cos 0.999 |

注意：

- 値ヘッドの並べ替え（GDN）：GGUF のヘッド j ← MLX のヘッド perm[j] = (j % 16)·2 + j / 16（HV 32、HK 16）。
- config の `ple_layer_ids` は [2] だが、テンソルは layers.1 にある（GGUF も ple.layers = [1]）。テンソルのある層を使う。
- weight_scale は 1。1 でなければ、PLE の値に掛ける。
- eos は 248046 と 248044（generation_config.json）。PLE の eos は 248044（GGUF と同じ）。

## 4. 読み込み（`--model` にディレクトリを渡す）

- 新しいファイル `metal/src/model_mlx.mm`（`Model::load_mlx`）。config.json と safetensors のヘッダー（8 バイトの長さ + JSON）は、小さな JSON の読み手で読む（外のライブラリは使わない）。
- safetensors は mmap する。量子化テンソルは、読み込み時に「group ごとのブロック」に詰め直して、Metal のバッファー（匿名メモリ）に置く：

  | 型（新しい id、200 番台） | 中身 | ブロック |
  |---|---|---|
  | A4G64 | 4 bit、group 64 | 36 B（bf16 の scale・bias、32 B の値） |
  | A6G64 | 6 bit、group 64 | 52 B |
  | A8G64 | 8 bit、group 64 | 68 B |
  | A8G128 | 8 bit、group 128 | 132 B |
  | A4G32 | 4 bit、group 32（PLE だけ、詰め直さない） | — |

  詰め直す理由：行の中で scale と値を隣に置くと、カーネルは GGUF のブロック型と同じ形（行 = ブロックの並び、row_bytes）で読める。GGUF の経路のコードをそのまま使える。
- 詰め直しのときに、上の表の連結・並べ替え・分割をする。小さなテンソル（ノルム、ssm_a、dt_bias、conv1d、ルーター、MTP のノルム）は F32 に、ple_conv は F16 にする。
- 詰め直しは dispatch_apply で並列にする（約 19 GB）。
- PLE の表（約 12.8 GB）は詰め直さない。safetensors の 3 ファイルを、ページ単位でコピーなしに Metal バッファーで包み、shard の表（ファイル、w / scales / biases の位置）をカーネルに渡す。
- main.mm でファイルを前提にしている所（ログのモデル行、--tensors、メモリーのログ）は、MLX のときはディレクトリ名と合計の大きさを出す。

## 5. カーネル

- gemv.metal：`DqA<BITS, G>`（1 単位 = 32 値の dot。Σ scale·q·x + bias·Σx）。gemv / gemv_rg / gemv_gu を 5 つの型で用意する（gemv_a4g64 など）。
- ops.metal：
  - `embed_a8g64`：埋め込みの 1 行を dequant する。prefill 用の `embed_a8g64_t`（10 節で追加）。
  - `ple_gather_mlx`：n-gram のハッシュは ple_gather と同じ（共通の関数に切り出す。整数の計算なので GGUF の経路のビットは変わらない）。行 → shard = 行 / 1250028、shard の中の行 r。1 行 = 64 B の値、8 B の scale、8 B の bias。
    scale / bias は 1 バイトずつ読む（safetensors の配列はファイルの中で奇数バイト目から始まることがある。3 本目のファイルはデータの先頭が 4 で割って 3 余る）。
- forward.mm：gemv_kernel / gu_kernel / rg_kernel に新しい型を足す。NC・union・wide 系は対応しない（型が合わないので、今ある判定で 1 列ずつの gemv に落ちる）。GEMM（mm / mm_id）は 10 節で追加。
- bf16 は ushort で読み、16 ビットずらして float にする（bfloat 型は使わない。M1 でも動く）。

## 6. 確かめ方

1. GGUF の経路が変わらないこと：md5 の 9 組（2 回ずつ）、abyss-metal-test 521 件、host テスト、test_docs_pairs。
2. 新しいカーネルの単体テスト（abyss-metal-test に足す）：affine の行を CPU で dequant した dot と、gemv_a* を比べる（5 型）。
3. MLX 版を動かす：日本語・コードの短いプロンプトで、文として正しい答えが出ること。
4. `--score`（~/abyss-bench/ref の llama.cpp 参照）で top-1 と KL を測り、GGUF 版（UD-Q4_K_XL）と並べて記録する。
5. 速さは測って記録するだけ（ステップ 1 では速くしない）。

## 7. 結果（ステップ 1、2026-12-12）

- 読み込み 10.2 s（ページキャッシュに載った状態）、常駐 36.7 GB（詰め直した重み + PLE の表）。
- 出力：日本語（四季）とコード（LRU キャッシュ）の 64 トークンで、GGUF 版と同じ内容の文が出る（先頭の数十トークンは同じ文で、量子化の違いで言い回しが分かれる）。
- MTP：ja 256 トークンで受理 108/147（0.735）、md5 は MTP なしと同じ。ただし 1 反復 22.0 ms で、速くはならない（列ごとの gemv のため。後回しの NC / union カーネルが要る）。
- 速さ（温度状態 0、ja 256 トークン、MTP なし）：decode 75.9 tok/s（GPU 12.4 ms/トークン）。GGUF 版の gemv の経路は 77〜81 tok/s（11.8〜12.5 ms）。prefill は gemv なので 60〜120 tok/s。
- `--score`（~/abyss-bench/ref、CUDA の UD-Q4_K_XL が参照）：

  | テキスト | top-1（MLX） | top-1（GGUF、48b0eee） | KL（MLX） | KL（GGUF） | nll（MLX） | nll（GGUF） |
  |---|---|---|---|---|---|---|
  | kl_code | 87.87% | 92.17% | 0.0672 | 0.0309 | 2.336 | 2.333 |
  | kl_en | 91.39% | 95.69% | 0.0611 | 0.0167 | 1.110 | 1.136 |
  | kl_ja | 84.34% | 88.06% | 0.0964 | 0.0538 | 3.271 | 3.277 |
  | kl_md | 91.78% | 91.98% | 0.0374 | 0.0188 | 2.494 | 2.465 |
  | gen_ja | 89.06% | 94.53% | 0.1583 | 0.0396 | 0.494 | 0.362 |
  | gen_code | 92.97% | 94.73% | 0.0469 | 0.0143 | 0.300 | 0.240 |
  | gen_p4k | 95.12% | 96.09% | 0.0293 | 0.0144 | 0.245 | 0.227 |

  - 参照は GGUF（同じ量子化）なので、GGUF 版の top-1 / KL が近いのは当然で、MLX 版との差は量子化の違いを含む。
  - 量子化に左右されない比べ方は、自然な文章（kl_*）の nll。4 本とも GGUF 版とほぼ同じ（en・ja は MLX の方が小さい）。テンソルの対応や並べ替えに誤りがあれば、ここが大きく悪くなるので、読み込みは正しいと判断した。
  - gen_* は GGUF の CUDA 版が自分で生成した文なので、GGUF の方が nll が小さく出る。
- GGUF の経路：md5 の 9 組（--gen 256、2 回ずつ）すべて基準どおり。abyss-metal-test 541 件（521 + affine の 20 件）、host テスト 70290 件、test_abyss_log、test_docs_pairs すべて OK。

## 8. 次（速くする順）

1. ~~MTP の検証を NC / union カーネルで~~ → 9 節の計測で、いまは打ち切り（MLX ではデフォルト OFF）。
2. ~~GEMM prefill（affine の GEMM カーネル）~~ → 10 節で済み。
3. ~~serve から MLX ディレクトリを指す配線~~ → 11 節で済み（serve/server.py は変えていない）。

## 9. MTP の計測（2026-12-12 05:40）

温度状態 0、`--gen 256`、MLX 版、MTP なしは 1 トークン GPU 12.34 ms。

- 受理率と速さ：

  | テキスト | 受理 | 受理率 | 1 反復 GPU | decode（MTP あり） | MTP なし |
  |---|---|---|---|---|---|
  | gen_ja（from 64） | 108/147 | 73.5% | 22.10 ms | 73.4 tok/s | 76.4 tok/s |
  | gen_code（from 77） | 112/143 | 78.3% | 22.01 ms | 75.9 tok/s | — |
  | kl_md（from 64） | 113/143 | 79.0% | 22.19 ms | 75.1 tok/s | — |
  | kl_en（from 64、英文） | 123/133 | 92.5% | 22.09 ms | 81.3 tok/s | — |

- 損益分岐：1 反復 22.1 ms ÷ 1 トークン 12.34 ms = 1.79 トークン → 受理率 約 79%。ja は下回り、code・md はほぼ同じ、英文だけが上回る（+6%）。
- 1 反復の内訳（GPU 22.1 ms、wall 23.6 ms。draft head は ABYSS_PROFILE の MTP 専用カーネルの和を、プロファイルなしの GPU 時間に比例で直した見積もり）：

  | 部分 | 時間 | 中身 |
  |---|---|---|
  | verify（2 列） | 約 20.8 ms（GPU） | 幹の重みを列ごとに 2 回読む（qkvz 2048x12288 が 60 回 / MTP なし 30 回）、lm_head 2 回（1 回 1.18 ms） |
  | draft head | 約 1.3 ms（GPU） | MTP 層 1 層（注意 1 層 + エキスパート 8）と lm_head 1 回 |
  | その他 | 約 1.5 ms（wall） | 反復の間の CPU 側の処理で GPU が空く時間（wall 23.6 − GPU 22.1） |

- verify で読むエキスパート：MTP なしは 1 層 8 個。verify は affine の union カーネルがないので列ごとに読み、1 層 16 個（40 層で 1.13 GB / 反復、MTP なしは 0.57 GB / トークン）。union があれば 1 層 11.9〜12.9 個（重なり 3〜4 個）で済む。
- 判断：日本語で損益分岐を下回り、コードもほぼ同じなので、MLX ではデフォルト OFF（`ABYSS_MTP=1` で ON）。GGUF はこれまでどおり ON。MTP を速くするには幹の 2 列 gemv（NC）と union の affine 版が要る（verify が 1 列 + α になれば分岐点は大きく下がる）。

## 10. GEMM prefill（2026-12-12 06:00）

- 原因：MLX の型には GEMM カーネルがなく ub = 0 で、prefill が 1 位置ずつの gemv だった（エキスパートも 1 列ずつ。重みをトークン数ぶん読み直す）。
- 中身：mm.metal に `MqA<BITS, G>`（16 値の dequant）を足し、`mm_<a*>` と `mm_id_<a*>`（5 型 × half / xf / xf32）を作った。prefill 用に `embed_a8g64_t`、`ple_gather_mlx_t`。forward.mm の型表と mm_id の判定に affine を足し、MLX でも ub > 0（GGUF と同じ ubatch の経路）。`ABYSS_MLX_GEMM=0` で前の gemv の経路に戻る。
- 結果（温度状態 0、--runs 3 の 2・3 回目、MTP なし）：

  | プロンプト | MLX（gemv、前） | MLX（GEMM） | GGUF（GEMM、同じ条件） |
  |---|---|---|---|
  | ja 64 トークン | 約 70 tok/s | 326 tok/s | 302 tok/s |
  | code 77 トークン | 約 119 tok/s | 334 tok/s | 309 tok/s |
  | p4k 4028 トークン | 131〜135 tok/s | 908〜918 tok/s | 836〜877 tok/s |

- 出力：p4k 64 トークンの md5 は gemv の経路と同じ（1e7acf40）。

- 短いプロンプトの md5 は変わる（ja 256 トークン f20874cb → 72416275。GEMM は half のタイルで足す順が違う）。そこで `--score` を取り直した（7 節と同じ参照）：

  | テキスト | top-1（gemv） | top-1（GEMM） | KL（gemv） | KL（GEMM） | nll（gemv） | nll（GEMM） |
  |---|---|---|---|---|---|---|
  | kl_code | 87.87% | 88.65% | 0.0672 | 0.0682 | 2.336 | 2.332 |
  | kl_en | 91.39% | 91.39% | 0.0611 | 0.0629 | 1.110 | 1.101 |
  | kl_ja | 84.34% | 82.19% | 0.0964 | 0.0987 | 3.271 | 3.260 |
  | kl_md | 91.78% | 92.37% | 0.0374 | 0.0375 | 2.494 | 2.497 |
  | gen_ja | 89.06% | 89.26% | 0.1583 | 0.1578 | 0.494 | 0.492 |
  | gen_code | 92.97% | 92.77% | 0.0469 | 0.0459 | 0.300 | 0.297 |
  | gen_p4k | 95.12% | 94.92% | 0.0293 | 0.0303 | 0.245 | 0.242 |

  - 丸めの違いの範囲（nll は 7 本中 5 本で GEMM の方が小さい）。kl_ja の top-1 は 2 点下がるが、nll は下がっているので、僅差の 1 位が入れ替わっただけと判断した。
  - gen_p4k の `--score` は 38.3 s → 12.6 s。

## 11. serve から MLX 版を使う（2026-12-12 06:05）

- serve/server.py は変えていない。エンジンとの受け渡しは GGUF と同じで、`--model <MLX のフォルダー>` を渡すだけで動く。
- start.sh：`--model` にフォルダーを渡すと MLX として扱う（config.json があるか確かめ、`--ple` は付けない、MTP はデフォルト OFF）。MLX のフォルダーには GGUF のヘッダーがないので、トークナイザーとチャットテンプレート（tok/）は初回だけ `--tok-gguf <Qwen4 の GGUF>` から作る（ヘッダーだけ読む）。
- 確認：package.sh で作ったフォルダーで `./start.sh --model ~/models/qwen4/mlx-oQ4e-mtp --tok-gguf <gguf>` → venv と tok/ を作って ready。/v1/chat/completions（日本語・コード、stream あり・なし）と /v1/models が正しく返る。エンジンのログは「prefill as GEMM, ubatch 2048」「serve, MTP off」。

## 12. decode：hyper-connection の GEMV（2026-12-12 06:40）

- プロファイルで、MLX の hc の mix が GGUF 用の経路（gemv_q8w_r1s1、hc_up8_a4）に乗らず、gemv（8192→260、33 threadgroup）＋ hc_lo ＋ gemv（256→8192）＋ hc_combine の 4 本だった（プロファイルで 3.65 ms/トークン、GGUF は 2.29 ms）。
- 中身：gemv.metal に `gemv_r1_<a>`（1 行を 32 スレッドの threadgroup 1 つ、8192→260 を 260 個に分ける）と `hc_up8_<a>`（hc_lo + up + hc_combine を 1 本、8 レーンで 1 出力）。行の和は gemv_t<Q> と同じ順なので、結果のビットは前と同じ（テスト 12 件で確認、md5 も同じ）。`ABYSS_OLD=hc_gemv` で前の経路。
- 結果（温度状態 0、--gen 256、MTP なし、新旧を交互に 3 回、中央値）：

  | テキスト | 前 decode | 後 decode | 前 GPU | 後 GPU | md5 |
  |---|---|---|---|---|---|
  | ja | 75.8 tok/s | 84.0 tok/s | 12.46 ms | 11.18 ms | 72416275（同じ） |
  | code | 75.8 tok/s | 84.6 tok/s | 12.45 ms | 11.16 ms | f436bb3e（同じ） |

  - GPU 時間で 10% 短い。GGUF の gemv の経路（77〜81 tok/s）より速くなった。
  - MTP を測り直した（`ABYSS_MTP=1`、温度状態 0、3 回の中央値）：1 反復 19.2 ms（verify も hc の GEMV で速くなった。前は 22.1 ms）。1 トークンにすると ja 11.14 ms、code 11.23 ms で MTP なし（11.28 ms）と同じくらい、英文（受理 95.4%）だけ 9.87 ms と速い。損益分岐は受理率 70%。ja で +3% に届かないので、MLX の MTP は OFF のまま（次は AUTORUN の TODO）。

