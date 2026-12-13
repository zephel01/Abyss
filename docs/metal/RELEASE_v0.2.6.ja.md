# abyss-metal 0.2.6-preview リリースノート（下書き）

GitHub Release の本文の下書き。英語・日本語の順に並べる。「## English」から下を本文にする。
数値の出どころは README の「v0.2.6」の表（2026-12-13、M3 Max 64 GB、クリーン、新旧を交互に 3 巡、2・3 巡目の平均）と、
各 commit の測定（NC_CHECK.ja.md も）。小さい Mac では試していない。48 GB は M3 Max で GPU の上限を真似ただけ。

---

## English

### Install

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

Installs to `~/abyss-metal/metal-v0.2.6-preview` and points `~/abyss-metal/current` at it (an older version stays where
it was). Then `~/abyss-metal/current/start.sh`.

### Needs

The same as 0.2.5: Apple silicon (M1 or later), macOS 15 or later, 16 GB of memory or more (64 GB recommended).
Checked on an M3 Max 64 GB only; **16, 24, 32, 36 and 48 GB Macs have not been tried on real hardware**.

### What's new since metal-v0.2.5-preview

All numbers below are from an M3 Max (400 GB/s). They are not the speed of a smaller Mac.

- **Fixed: the second and later generations could go wrong** in 0.2.5 with MTP's automatic switch: an MLX folder with
  `ABYSS_MTP=1`, or a GGUF file with `ABYSS_PLE=gpu` and `ABYSS_MTP_AUTO=1`. When one generation stopped while drafts
  were off, the next one (`--runs` 2 or more, or the server's next request) started from a wrong GPU event and its
  tokens went wrong. `start.sh`'s default (GGUF, `ABYSS_PLE=host`) was not affected. In 0.2.5, `ABYSS_MTP_AUTO=0`
  avoids it. Now `--runs 3` and three server requests in a row give the reference output on both paths.
- **MLX folders: MTP is on by default.** An MLX folder loads its MTP weights either way (37.66 GB resident at context
  8192, with MTP on or off), so turning it on costs no memory. `start.sh --no-mtp` or `ABYSS_MTP=0` turns it off.
  On a 48 GB Mac the GPU limit is 36864 MB, which leaves about 0.9 GB; this was **imitated on the M3 Max**
  (`ABYSS_TEST_WSET_MB=36864`) and has not been tried on a real 48 GB Mac.
- **Faster generation after long prompts.** The attention's indexer picks its blocks with a kernel that ranks them in
  one pass (`qsa_rank_sg`) up to 6144 complete blocks (context 24576), and with `qsa_select` above. The same blocks
  either way. After p4k (gen 256): GGUF 76.2 → 80.7 tok/s without MTP, 88.8 → 92.4 with MTP; MLX 81.6 → 87.1 and
  90.7 → 95.2. `ABYSS_QSA_SG=<n>` sets the bound; `ABYSS_QSA_SG=0` always uses `qsa_select` (0.2.5's way).
- **Faster prefill with MTP.** The MTP layer's rows of a prefill only fill its caches, so they now skip `wq` and
  `iq_proj`. p512 / p4k: GGUF 666 → 685 / 694 → 714 tok/s, MLX 733 → 752 / 812 → 848 tok/s.
- **nc-check** (`ABYSS_NC_CHECK`, on by default). The first time a multi-column kernel meets a shape, it runs once on
  random input next to its fallback (one column at a time). If even one bit differs, that shape uses the fallback from
  then on, and stderr gets a `[nc-check]` line with the GPU's name. At the end a line `nc-check <GPU>: N ok / M off / T ms`
  is printed. This is a guard for GPUs we have not tried; on the M3 Max every shape passed, at about 9 ms once per
  process, and speed did not change. `ABYSS_NC_CHECK=0` turns it off, `log` prints a line for every shape.
- Other short-prompt numbers are within about 1% of 0.2.5 (README, "v0.2.6").
- **The output is unchanged** (md5 equal for the GGUF and MLX files, with and without MTP).

### Known issues

- Pauses of 0.4–0.6 s can still happen, more with Chrome and other apps that use the GPU open.
- Context is up to 8192 tokens (4096 on Macs below 24 GB).

---

## 日本語

### インストール

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

`~/abyss-metal/metal-v0.2.6-preview` に入り、`~/abyss-metal/current` がそこを指します（前の版は残ります）。
そのあと `~/abyss-metal/current/start.sh`。

### 必要なもの

0.2.5 と同じです。Apple silicon（M1 以降）、macOS 15 以降、メモリ 16 GB 以上（64 GB 推奨）。
確かめたのは M3 Max 64 GB だけです。**16・24・32・36・48 GB の Mac は、実機では試していません**。

### metal-v0.2.5-preview からの変更

下の数値はすべて M3 Max（400 GB/s）のものです。小さい Mac の速さではありません。

- **直したこと：2 回目以降の生成がずれることがありました。** 0.2.5 で MTP の自動切り替えが動くとき（MLX のフォルダーで
  `ABYSS_MTP=1`、または GGUF で `ABYSS_PLE=gpu` と `ABYSS_MTP_AUTO=1`）に起きます。下書きを止めているあいだに生成が終わると、
  次の生成（`--runs` 2 以上、server の次のリクエスト）が誤った GPU の event から始まり、トークンがずれました。
  `start.sh` の既定（GGUF、`ABYSS_PLE=host`）では起きません。0.2.5 では `ABYSS_MTP_AUTO=0` で避けられます。
  今は `--runs 3` と server への 3 回続けたリクエストで、どちらの経路も基準どおりの出力になります。
- **MLX のフォルダーで MTP が既定でオンになりました。** MLX のフォルダーは MTP の重みを MTP のあり・なしに関係なく読む
  （文脈 8192 で 37.66 GB）ので、オンにしてもメモリは増えません。`start.sh --no-mtp` か `ABYSS_MTP=0` で切れます。
  48 GB の Mac は GPU の上限が 36864 MB で、残りは約 0.9 GB です。これは **M3 Max で上限を真似て**
  （`ABYSS_TEST_WSET_MB=36864`）確かめただけで、48 GB の実機では試していません。
- **長いプロンプトのあとの生成が速くなりました。** 注意の indexer がブロックを選ぶとき、完成したブロックが 6144
  （文脈 24576）までは 1 回で順位を付ける kernel（`qsa_rank_sg`）、それより多いと `qsa_select` を使います。選ぶブロックは
  どちらも同じです。p4k のあと（gen 256）：GGUF は MTP なし 76.2 → 80.7 tok/s、MTP あり 88.8 → 92.4。MLX は 81.6 → 87.1、
  90.7 → 95.2。`ABYSS_QSA_SG=<n>` で境を変えられ、`ABYSS_QSA_SG=0` で常に `qsa_select`（0.2.5 のやり方）です。
- **MTP ありの prefill が速くなりました。** prefill での MTP の層の行はキャッシュを埋めるだけなので、`wq` と `iq_proj` を
  飛ばします。p512 / p4k：GGUF 666 → 685 / 694 → 714 tok/s、MLX 733 → 752 / 812 → 848 tok/s。
- **nc-check**（`ABYSS_NC_CHECK`、既定でオン）。複数列の kernel が初めて出会う形ごとに、乱数の入力で 1 回だけ、
  戻り先の経路（1 列ずつ）と並べて動かします。1 ビットでも違えば、その形はそれ以降戻り先を使い、stderr に GPU 名つきの
  `[nc-check]` 行を出します。終わりに `nc-check <GPU>: N ok / M off / T ms` を出します。試していない GPU のための備えで、
  M3 Max ではすべての形が通り、1 プロセスに 1 回約 9 ms、速さは変わりませんでした。`ABYSS_NC_CHECK=0` で切る、
  `log` で全形の行を出します。
- そのほかの短いプロンプトの数値は 0.2.5 と 1% 前後の差です（README の「v0.2.6」）。
- **出力は変わりません**（GGUF と MLX のどちらも、MTP あり・なしで md5 が一致）。

### 既知の問題

- 0.4〜0.6 秒の停止は、まだ起きることがあります。Chrome など GPU を使うアプリを開いていると増えます。
- 文脈は 8192 トークンまで（24 GB 未満の Mac では 4096）。
