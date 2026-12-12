# abyss-metal 0.2.1-preview リリースノート（下書き）

GitHub Release の本文の下書き。0.2.0 と同じく英語・日本語の順に並べる。タグ（`metal-v0.2.1-preview`）を打つかどうかは、
README とこの下書きを人が見てから決める。数字はすべて README.md の「Speed」と同じ測定（2026-12-12、M3 Max 64 GB）。

---

## English

### Install

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

Installs to `~/abyss-metal/metal-v0.2.1-preview` and points `~/abyss-metal/current` at it (an older version stays where
it was). Then `~/abyss-metal/current/start.sh`.

### Needs

Apple silicon (M1 or later), macOS 15 or later, 48 GB of memory or more (48 GB not tried yet; 64 GB recommended), Python 3.10+ for
`start.sh`. Checked on an M3 Max 64 GB only.

### The speed that varied (0.2.0's known issue, answered)

0.2.0 said "speed varies by environment, about 30–90 tok/s (under investigation)". The main causes are two:

1. **macOS reports the GPU's completion late.** The GPU finishes a token on time, but the notification that it has
   finished sometimes comes 0.4–0.6 s later. Generation pauses for that long. It is not in Abyss's code and not on
   Linux (the CUDA build on the same model does not show it). It happens more with Chrome and other apps that use the
   GPU: measured, 3–14 pauses per 1000 tokens; generation was up to about 30% slower in one measurement and barely
   slower in another, depending on the pages open.
2. **When memory runs short, macOS compresses and swaps, and generation slows down** (likely on a 48 GB Mac).
   start.sh now checks the free memory before it starts and warns when it is short.

If speed matters, close Chrome and other large apps. `ABYSS_TIME_TRACE=<file>` (new) writes one line per token with the GPU's end time,
the completion notification and the next start, so a pause can be told apart from slow work.

### What's new since metal-v0.2.0-preview

- **start.sh, for a Mac left serving**
  - 48–63 GB Macs: a warning that the model keeps about 38 GB, and the advice to close Chrome and other large apps.
  - Before it starts: free memory against the model's size; when short, a warning naming the five apps that hold the most
    (and Chrome's Memory Saver). A warning only; it still starts.
  - The Mac stays awake while the server runs, display included (`caffeinate -dims`). `--display-sleep` lets the display
    go dark (the Mac stays awake); `--allow-sleep` turns it off.
- **About shows the CPU name** ("Apple M3 Max" instead of "arm").
- **`ABYSS_TIME_TRACE`** (above). Off by default; output unchanged.
- **The speed table re-measured**, clean and with Chrome in use (101 tabs) side by side:

| tok/s (clean / Chrome in use) | ja | code | after p512 | after p4k |
|---|---|---|---|---|
| Generation, no MTP | 68.4 / 65.8 | 68.9 / 68.7 | 80.2 / 80.0 | 72.5 / 73.1 |
| Generation, MTP | 87.2 / 87.7 | 96.7 / 96.9 | 94.3 / 94.2 | 84.2 / 84.6 |

| tok/s (clean / Chrome in use) | p512 | p4k | p8k |
|---|---|---|---|
| Prefill, no MTP | 779.4 / 781.5 | 876.4 / 870.0 | 844.4 / 842.6 |
| Prefill, MTP | 691.2 / 688.9 | 769.0 / 765.9 | 744.2 / 737.4 |

  Median of 3 runs, thermal state 0. The medians barely differ; the "up to about 30%" above is from a separate
  measurement (500 tokens × 3 runs). Conditions and pauses per 1000 tokens: README.md "Speed".

### Known issues

- Pauses of 0.4–0.6 s, 1–3 per 1000 tokens (more with Chrome and other GPU apps; above).
- Context is up to 8192 tokens.
- **Macs with less than 48 GB: not yet.** Planned in this order: 36 GB (today's model file), then 16 GB (UD-IQ2_XXS),
  then 24 GB (UD-IQ2_M). 32 GB (UD-IQ4_XS) only on request. Smaller quantizations answer less well than Q4.

---

## 日本語

### インストール

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

`~/abyss-metal/metal-v0.2.1-preview` に入り、`~/abyss-metal/current` がそこを指します（前の版は残ります）。
そのあと `~/abyss-metal/current/start.sh`。

### 必要なもの

Apple silicon（M1 以降）、macOS 15 以降、メモリ 48 GB 以上（48 GB はまだ試していない。64 GB 推奨）、`start.sh` に Python 3.10 以上。
確かめたのは M3 Max 64 GB だけです。

### 速さのばらつき（0.2.0 の既知の問題への答え）

0.2.0 では「速さが環境によって 30〜90 tok/s ほどばらつく（調査中）」と書きました。主な原因は 2 つです。

1. **macOS が GPU の完了を知らせるのが遅れる。** GPU は時間どおりに 1 トークンを終えていますが、終わったという知らせが
   ときどき 0.4〜0.6 秒遅れて届きます。その間、生成が止まります。Abyss のコードの問題ではなく、Linux では起きません
   （同じモデルの CUDA 版では見られません）。Chrome など GPU を使うアプリを開いていると増えます。測定では 1000 トークンに
   3〜14 回。生成は、ある測定では最大で約 3 割遅く、別の測定ではほとんど変わりませんでした。開いているページの中身で変わります。
2. **メモリが足りないと macOS が圧縮・スワップして遅くなる**（48 GB の Mac では起きやすい）。start.sh は起動の前に
   空きメモリを確かめて警告するようにしました。

速さが気になるときは、Chrome などの大きいアプリを閉じてください。新しく入れた `ABYSS_TIME_TRACE=<ファイル>` は、1 トークンごとに
GPU の終了・完了の知らせ・次の開始の時刻を 1 行ずつ書くので、止まったのか処理が遅いのかを見分けられます。

### metal-v0.2.0-preview からの変更

- **start.sh（Mac をサーバーとして置いておくために）**
  - 48〜63 GB の Mac：モデルが約 38 GB を使うこと、Chrome などの大きいアプリを閉じることを警告します。
  - 起動の前に、空きメモリをモデルの大きさと比べます。足りないときは、メモリを多く使っているアプリ 5 つの名前（と Chrome の
    メモリセーバー）を出します。警告だけで、起動はします。
  - サーバーが動いている間、Mac を画面も含めてスリープさせません（`caffeinate -dims`）。`--display-sleep` で画面だけ
    消せます（本体は起きたまま）。`--allow-sleep` で止めません。
- **About に CPU の名前**（「arm」ではなく「Apple M3 Max」）。
- **`ABYSS_TIME_TRACE`**（上）。既定は切で、出力は変わりません。
- **速さの表を測り直し**、クリーンと Chrome 使用中（101 タブ）を並べました。

| tok/s（クリーン / Chrome 使用中） | ja | code | p512 のあと | p4k のあと |
|---|---|---|---|---|
| 生成、MTP なし | 68.4 / 65.8 | 68.9 / 68.7 | 80.2 / 80.0 | 72.5 / 73.1 |
| 生成、MTP あり | 87.2 / 87.7 | 96.7 / 96.9 | 94.3 / 94.2 | 84.2 / 84.6 |

| tok/s（クリーン / Chrome 使用中） | p512 | p4k | p8k |
|---|---|---|---|
| prefill、MTP なし | 779.4 / 781.5 | 876.4 / 870.0 | 844.4 / 842.6 |
| prefill、MTP あり | 691.2 / 688.9 | 769.0 / 765.9 | 744.2 / 737.4 |

  3 回の中央値、熱の状態 0。中央値はほとんど変わりません。上の「最大で約 3 割」は別の測定（500 トークン × 3 回）の値です。
  条件と 1000 トークンあたりの停止の回数は README.ja.md の「速さ」。

### 既知の問題

- 1000 トークンに 1〜3 回、0.4〜0.6 秒止まる（Chrome など GPU を使うアプリで増える。上）。
- 文脈は 8192 トークンまで。
- **48 GB 未満の Mac はまだ動きません。** 36 GB（今のモデルのファイル）→ 16 GB（UD-IQ2_XXS）→ 24 GB（UD-IQ2_M）の順で
  対応する予定です。32 GB（UD-IQ4_XS）は要望があれば。小さい量子化は Q4 より答えの質が落ちます。
