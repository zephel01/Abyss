# abyss-metal 0.2.5-preview リリースノート（下書き）

GitHub Release の本文の下書き。英語・日本語の順に並べる。「## English」から下を本文にする。
数値の出どころは OMLX_COMPARE.ja.md の 15 節と、MTP の自動切り替えの測定（2026-12-13、M3 Max 64 GB）。小さい Mac では試していない。

---

## English

### Install

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

Installs to `~/abyss-metal/metal-v0.2.5-preview` and points `~/abyss-metal/current` at it (an older version stays where
it was). Then `~/abyss-metal/current/start.sh`.

### Needs

The same as 0.2.4: Apple silicon (M1 or later), macOS 15 or later, 16 GB of memory or more (64 GB recommended).
Checked on an M3 Max 64 GB only; **16, 24, 32, 36 and 48 GB Macs have not been tried on real hardware**.

### What's new since metal-v0.2.4-preview

All numbers below are from an M3 Max (400 GB/s). They are not the speed of a smaller Mac.

- **Less waiting between GPU buffers.** The buffers of one token now wait for each other on a plain Metal event, and
  the generation loop checks for the GPU's end in a short spin before it sleeps. This removes most of the late
  wake-ups after a token's work is done.
  - The GGUF files (what `start.sh` uses): with MTP (36 GB or more), alternating runs gave ja 87.7 → 91.4,
    code 95.5 → 100.1, after p4k 89.5 → 94.0 tok/s (clean, gen 256, median of 3). A separate single run gave the
    same as the README, so how much of the +4–5% is real is not settled. Without MTP: unchanged.
  - The CPU use without MTP is about 0.3 ms per token more (one core's 12% → 14%).
  - `ABYSS_CBEV=shared ABYSS_WAIT=block` goes back to the old way.
- **MLX folders** (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`): much faster.
  - Several columns at once for the affine weight types, and the next MTP step encoded while the GPU runs this one.
  - Without MTP: ja 85.3 → 90.4 tok/s with no wake-up delay, and with Chrome open 81.4 → 90.5 (ja, gen 1024).
  - With MTP (`ABYSS_MTP=1`; still off by default for MLX): ja 91.8 → 96.3, code 90.9 → 95.6, after p4k
    86.4 → 91.1 tok/s.
  - **MTP turns its drafts off by itself** when they stop paying: when the last 32 drafts' acceptance is below what
    the measured times need, it runs 64 tokens without drafts, then tries 16 drafts again. On by default for MLX
    folders with MTP, off for GGUF files (`ABYSS_MTP_AUTO=1` turns it on, `=0` off). Long Japanese answers
    (gen 1024): 86.1–86.4 → 90.0–90.1 tok/s. Code gen 1024: 97.2 → 96.0 (−1%, still +6% over no MTP). Short
    answers: unchanged.
- **The output is unchanged** (md5 equal for the GGUF and MLX files, with and without MTP, with the automatic
  switch on and off).

### Known issues

- Pauses of 0.4–0.6 s can still happen, more with Chrome and other apps that use the GPU open.
- Context is up to 8192 tokens (4096 on Macs below 24 GB).

---

## 日本語

### インストール

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

`~/abyss-metal/metal-v0.2.5-preview` に入り、`~/abyss-metal/current` がそこを指します（前の版は残ります）。
そのあと `~/abyss-metal/current/start.sh`。

### 必要なもの

0.2.4 と同じです。Apple silicon（M1 以降）、macOS 15 以降、メモリ 16 GB 以上（64 GB 推奨）。
確かめたのは M3 Max 64 GB だけです。**16・24・32・36・48 GB の Mac は、実機では試していません**。

### metal-v0.2.4-preview からの変更

下の数値はすべて M3 Max（400 GB/s）のものです。小さい Mac の速さではありません。

- **GPU の buffer どうしの待ちを減らしました。** 1 トークンの buffer どうしは普通の Metal の event で待ち合い、
  生成のループは眠る前に少しのあいだ GPU の終わりを見に行きます。トークンの計算が終わったあとの起き遅れが、ほぼなくなりました。
  - GGUF（`start.sh` が使うファイル）：MTP あり（36 GB 以上）は、交互に測って ja 87.7 → 91.4、code 95.5 → 100.1、
    p4k のあと 89.5 → 94.0 tok/s でした（クリーン、gen 256、3 巡の中央値）。ただ、別に 1 巡だけ測った値は README と
    同じで、+4〜5% のうちどれだけが本当の差かは分けられていません。MTP なしは変わりません。
  - MTP なしの CPU は 1 トークンあたり約 0.3 ms 増えます（1 コアの 12% → 14%）。
  - `ABYSS_CBEV=shared ABYSS_WAIT=block` で元の待ち方に戻せます。
- **MLX のフォルダー**（`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`）が大きく速くなりました。
  - affine の重みの型で、複数の列をまとめて計算します。MTP の次の反復を、GPU が今の反復を計算しているあいだに用意します。
  - MTP なし：起き遅れのない run どうしで ja 85.3 → 90.4 tok/s。Chrome 使用中は 81.4 → 90.5（ja、gen 1024）。
  - MTP あり（`ABYSS_MTP=1`。MLX の既定は今も MTP なし）：ja 91.8 → 96.3、code 90.9 → 95.6、p4k のあと
    86.4 → 91.1 tok/s。
  - **MTP は、得をしないときに下書きを自分で止めます。** 直近 32 個の下書きの受理率が、測った時間から決まる損益分岐を
    下回ると、64 トークンを下書きなしで生成し、そのあと 16 個だけ下書きを試します。MLX のフォルダーで MTP を入れたときは
    既定で入り、GGUF では切っています（`ABYSS_MTP_AUTO=1` で入れ、`=0` で切る）。長い日本語の答え（gen 1024）：
    86.1〜86.4 → 90.0〜90.1 tok/s。コードの gen 1024：97.2 → 96.0（−1%、MTP なしよりは +6%）。短い答えは変わりません。
- **出力は変わりません**（GGUF と MLX のどちらも、MTP あり・なし、自動切り替えのあり・なしで md5 が一致）。

### 既知の問題

- 0.4〜0.6 秒の停止は、まだ起きることがあります。Chrome など GPU を使うアプリを開いていると増えます。
- 文脈は 8192 トークンまで（24 GB 未満の Mac では 4096）。
