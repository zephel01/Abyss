# abyss-metal 0.2.2-preview リリースノート（下書き）

GitHub Release の本文の下書き。0.2.1 と同じく英語・日本語の順に並べる。「## English」から下を本文にする。
速さの表は README.md の「Speed」と同じ測定（2026-12-13、M3 Max 64 GB、クリーン）。host と gpu の比較は SMALL_MAC.ja.md の手順 3。

---

## English

### Install

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

Installs to `~/abyss-metal/metal-v0.2.2-preview` and points `~/abyss-metal/current` at it (an older version stays where
it was). Then `~/abyss-metal/current/start.sh`.

### Needs

Apple silicon (M1 or later), macOS 15 or later, 36 GB of memory or more (64 GB recommended). Nothing else to install:
Python is not needed (the first `start.sh` sets up the folder's own). Checked on an M3 Max 64 GB only; 36 GB and 48 GB
Macs have not been tried on real hardware.

### What's new since metal-v0.2.1-preview

- **The engram is read on the CPU** (`ABYSS_PLE=host`, now the default for a GGUF). The CPU copies the 16 rows each
  token needs (about 1.2 KB) from the file; macOS keeps the file in its page cache while memory allows.
  - The GPU keeps **26.1 GB instead of 37.6 GB**.
  - Generation without MTP is faster and pauses less (clean, 1024 tokens: 83.9 vs 75.8 tok/s; pauses per 1000 tokens
    0 vs 1–2). With MTP about 3% slower (81.1 vs 83.4 tok/s). Prefill unchanged (−0.1%).
  - The output is the same as before (md5 equal on 21 configurations).
  - `ABYSS_PLE=gpu ./start.sh` gives the previous behaviour (the engram resident on the GPU, about 38 GB). An MLX
    model folder always uses the GPU.
- **36 GB Macs** (was 48 GB). start.sh: below 36 GB it stops with the reason (`--force` goes on); 36–63 GB it warns
  that the model keeps about 26 GB and to close Chrome and other large apps.
- **The weights' GPU buffers are split** at the GPU's maximum buffer length, for Macs whose limit is below the model
  file's size. The output is unchanged.
- **No Python needed.** The first `start.sh` sets up the folder's own pinned Python (uv + CPython 3.12, hashed
  requirements; about 40 MB). Homebrew, pyenv and any Python you have are not touched.
- **`start.sh --report` includes the Python version** (#75).

### Speed (M3 Max 40-core GPU, 64 GB, tok/s, clean)

| tok/s (v0.2.2 [v0.2.1]) | ja | code | after p512 | after p4k |
|---|---|---|---|---|
| Generation, no MTP | 83.5 [68.4] | 83.6 [68.9] | 77.7 [80.2] | 75.2 [72.5] |
| Generation, MTP | 87.0 [87.2] | 94.9 [96.7] | 95.5 [94.3] | 84.1 [84.2] |

| tok/s (v0.2.2 [v0.2.1]) | p512 | p4k | p8k |
|---|---|---|---|
| Prefill, no MTP | 779.0 [779.4] | 829.2 [876.4] | 843.5 [844.4] |
| Prefill, MTP | 686.8 [691.2] | 760.4 [769.0] | 740.2 [744.2] |

One round, thermal state 0, Chrome quit (v0.2.1: median of 3 rounds). A single run's noise of a few % is in these;
compared in alternation, p4k prefill was 872.5 (host) vs 873.7 (gpu). Details: README.md "Speed".

### Known issues

- Pauses of 0.4–0.6 s can still happen, more with Chrome and other apps that use the GPU open.
- Context is up to 8192 tokens.
- **Macs with less than 36 GB: not yet.** Next 16 GB (UD-IQ2_XXS), then 24 GB (UD-IQ2_M). Smaller quantizations
  answer less well than Q4.

---

## 日本語

### インストール

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

`~/abyss-metal/metal-v0.2.2-preview` に入り、`~/abyss-metal/current` がそこを指します（前の版は残ります）。
そのあと `~/abyss-metal/current/start.sh`。

### 必要なもの

Apple silicon（M1 以降）、macOS 15 以降、メモリ 36 GB 以上（64 GB 推奨）。ほかに入れるものはありません。Python も不要です
（最初の `start.sh` がフォルダー専用の Python を用意します）。確かめたのは M3 Max 64 GB だけです。36 GB と 48 GB の Mac は、
実機では試していません。

### metal-v0.2.1-preview からの変更

- **engram を CPU で読む**（`ABYSS_PLE=host`。GGUF の既定になりました）。1 トークンに要る 16 行（約 1.2 KB）を CPU が
  ファイルからコピーします。メモリに余裕があれば、macOS がファイルをページキャッシュに残します。
  - GPU に常駐する量が **37.6 GB から 26.1 GB** に減りました。
  - MTP なしの生成は速くなり、停止が減りました（クリーン、1024 トークン：83.9 対 75.8 tok/s、1000 トークンあたりの停止
    0 対 1〜2）。MTP ありは約 3% 遅くなります（81.1 対 83.4 tok/s）。prefill は変わりません（−0.1%）。
  - 出力は前と同じです（21 構成で md5 が一致）。
  - `ABYSS_PLE=gpu ./start.sh` で前の動き（engram を GPU に常駐、約 38 GB）になります。MLX のモデルのフォルダーは
    常に GPU を使います。
- **36 GB の Mac に対応**（前は 48 GB）。start.sh は、36 GB 未満では理由を出して止まります（`--force` で続けます）。
  36〜63 GB では、モデルが約 26 GB を使うこと、Chrome などの大きいアプリを閉じることを警告します。
- **重みの GPU バッファを分割**しました。GPU のバッファの上限がモデルのファイルより小さい Mac のためです。出力は変わりません。
- **Python が不要になりました。** 最初の `start.sh` が、フォルダー専用の Python を用意します（uv ＋ CPython 3.12、ハッシュで
  固定した requirements、約 40 MB）。Homebrew や pyenv、すでに入っている Python には触りません。
- **`start.sh --report` に Python の版を入れました**（#75）。

### 速さ（M3 Max 40 コア、64 GB、tok/s、クリーン）

| tok/s（v0.2.2 [v0.2.1]） | ja | code | p512 のあと | p4k のあと |
|---|---|---|---|---|
| 生成、MTP なし | 83.5 [68.4] | 83.6 [68.9] | 77.7 [80.2] | 75.2 [72.5] |
| 生成、MTP あり | 87.0 [87.2] | 94.9 [96.7] | 95.5 [94.3] | 84.1 [84.2] |

| tok/s（v0.2.2 [v0.2.1]） | p512 | p4k | p8k |
|---|---|---|---|
| prefill、MTP なし | 779.0 [779.4] | 829.2 [876.4] | 843.5 [844.4] |
| prefill、MTP あり | 686.8 [691.2] | 760.4 [769.0] | 740.2 [744.2] |

1 巡、熱の状態 0、Chrome は終了（v0.2.1 は 3 巡の中央値）。1 回ごとのぶれ（数 %）が入っています。交互に比べたときの p4k の
prefill は host 872.5、gpu 873.7 でした。詳しくは README.ja.md の「速さ」。

### 既知の問題

- 0.4〜0.6 秒の停止は、まだ起きることがあります。Chrome など GPU を使うアプリを開いていると増えます。
- 文脈は 8192 トークンまで。
- **36 GB 未満の Mac はまだ動きません。** 次は 16 GB（UD-IQ2_XXS）、そのあと 24 GB（UD-IQ2_M）です。小さい量子化は Q4 より
  答えの質が落ちます。
