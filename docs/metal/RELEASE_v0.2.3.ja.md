# abyss-metal 0.2.3-preview リリースノート（下書き）

GitHub Release の本文の下書き。英語・日本語の順に並べる。「## English」から下を本文にする。
数値の出どころは SMALL_MAC.ja.md の手順 4（2026-12-13、M3 Max 64 GB、クリーン）。16・24・32 GB の実機では試していない。

---

## English

### Install

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

Installs to `~/abyss-metal/metal-v0.2.3-preview` and points `~/abyss-metal/current` at it (an older version stays where
it was). Then `~/abyss-metal/current/start.sh`.

### Needs

Apple silicon (M1 or later), macOS 15 or later, 16 GB of memory or more (64 GB recommended). Nothing else to install.
Checked on an M3 Max 64 GB only; **16, 24, 32, 36 and 48 GB Macs have not been tried on real hardware** (the small
setting was checked by pretending on the M3 Max).

### What's new since metal-v0.2.2-preview

- **Macs with 16 to 35 GB** run UD-IQ2_XXS (11.88 GB, with the same engram). Below 36 GB `start.sh` picks it with no
  MTP layer, token_embd on the CPU, context 4096 and ubatch 256: the GPU keeps 11.48 GB.
  - Download: `hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
    engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4`
  - On a 16 GB Mac that is just over the GPU's limit (about 2/3 of memory, 11.45 GB). `start.sh` stops and suggests
    `sudo sysctl iogpu.wired_limit_mb=12800` (undone by a restart, or by setting 0); `--force` tries anyway. About
    3.5 GB is then left for macOS and everything else: quit the browser and other apps.
  - The answers match llama.cpp on the same file (7 checks, top-1 within 1.0 point, KL within 10%), but a 2-bit file
    answers less well than Q4.
  - Speed on these Macs is not measured. Estimated from memory bandwidth: about 21 tok/s on an M1 (68 GB/s), more on
    faster memory. (The M3 Max imitating the 16 GB setting gave 88 tok/s; that is the M3 Max's 400 GB/s, not a
    16 GB Mac's speed.)
- **New weight types:** IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS (generation and prefill).
- **The engine warns and goes on** when the model is over the GPU's limit (it used to stop); `start.sh` still checks
  first.
- New settings: `ABYSS_MTP=0` leaves the MTP layer out (was: loaded but unused), `ABYSS_EMBED=host`, `ABYSS_CTX`,
  and `ABYSS_PLE_NOCACHE=1` (reads engram rows from the SSD every time, to check the speed when memory is short).
- Q4_K_XL output is unchanged (md5 equal on 9 configurations).

### 36 GB Macs and the SSD

On a 36 GB Mac the 26.1 GB the model keeps plus the 11.5 GB engram file is more than 36 GB, so the engram cannot all
stay in the page cache and some rows come from the SSD. With every row read from the SSD (`ABYSS_PLE_NOCACHE=1`),
generation was about the same (within 1%) and the p4k prefill about 5% slower. That was the M3 Max's internal SSD;
some Macs (256 GB models, for example) have slower SSDs, not checked (a token reads only 16 rows, so it will most
likely keep up).

### Speed (M3 Max 40-core GPU, 64 GB, Q4_K_XL, tok/s, clean, median of 3 rounds)

Unchanged from 0.2.2: generation 83.7 (no MTP) / 87.1 (MTP) on ja, prefill p4k 874.2 / 767.4. Details: README.md
"Speed".

### Known issues

- Pauses of 0.4–0.6 s can still happen, more with Chrome and other apps that use the GPU open.
- Context is up to 8192 tokens (4096 on Macs below 36 GB).
- 24 GB Macs use UD-IQ2_XXS for now; UD-IQ2_M (better answers) is next.

---

## 日本語

### インストール

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

`~/abyss-metal/metal-v0.2.3-preview` に入り、`~/abyss-metal/current` がそこを指します（前の版は残ります）。
そのあと `~/abyss-metal/current/start.sh`。

### 必要なもの

Apple silicon（M1 以降）、macOS 15 以降、メモリ 16 GB 以上（64 GB 推奨）。ほかに入れるものはありません。
確かめたのは M3 Max 64 GB だけです。**16・24・32・36・48 GB の Mac は、実機では試していません**（小さい Mac 向けの
設定は、M3 Max で真似て確かめました）。

### metal-v0.2.2-preview からの変更

- **16〜35 GB の Mac で動きます。** UD-IQ2_XXS（11.88 GB、engram は同じ）を使います。36 GB 未満では `start.sh` が
  このファイルを選び、MTP 層を読み込まない、token_embd を CPU に置く、文脈 4096、ubatch 256 にします。GPU に置く量は
  11.48 GB です。
  - ダウンロード：`hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
    engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4`
  - 16 GB の Mac では GPU の上限（メモリの約 2/3、11.45 GB）をわずかに超えます。`start.sh` は止まって
    `sudo sysctl iogpu.wired_limit_mb=12800` を案内します（再起動か、0 にすると戻ります）。`--force` で続けます。
    macOS とほかのすべてに残るのは約 3.5 GB なので、ブラウザなどのアプリは閉じてください。
  - 答えは同じファイルの llama.cpp と同じ水準です（7 本で 1 位の一致率の差 1.0 ポイント以内、KL の差 10% 以内）。
    ただ、2 ビットのファイルは Q4 より答えの質が落ちます。
  - これらの Mac での速さは測っていません。メモリの帯域からの見込みは、M1（68 GB/s）で約 21 tok/s、帯域の広い Mac では
    それより速くなります。（M3 Max で 16 GB の設定を真似た値は 88 tok/s でしたが、M3 Max の 400 GB/s によるもので、
    16 GB の Mac の速さではありません。）
- **重みの型を追加：** IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS（生成と prefill）。
- **エンジンは、モデルが GPU の上限を超えても警告して続けます**（前は止まりました）。`start.sh` は先に確かめます。
- 新しい設定：`ABYSS_MTP=0` で MTP 層を読み込みません（前は読み込んで使わないだけ）。`ABYSS_EMBED=host`、`ABYSS_CTX`、
  `ABYSS_PLE_NOCACHE=1`（engram の行を毎回 SSD から読む。メモリが足りないときの速さを確かめるため）。
- Q4_K_XL の出力は変わりません（9 構成で md5 が一致）。

### 36 GB の Mac と SSD

36 GB の Mac では、モデルが確保する 26.1 GB と engram のファイル 11.5 GB を合わせると 36 GB を超えるので、engram は
ページキャッシュに残りきらず、一部は SSD から読みます。毎回 SSD から読む設定（`ABYSS_PLE_NOCACHE=1`）で測ると、生成は
ほとんど変わらず（差は 1% 以内）、p4k の prefill は約 5% 遅くなりました。測ったのは M3 Max の内蔵 SSD です。256 GB の
機種などは SSD が遅いことがあり、確かめていません（1 トークンに読むのは 16 行なので、間に合う見込みは高いです）。

### 速さ（M3 Max 40 コア、64 GB、Q4_K_XL、tok/s、クリーン、3 巡の中央値）

0.2.2 と同じです：ja の生成 83.7（MTP なし）／87.1（MTP あり）、p4k の prefill 874.2／767.4。詳しくは README.ja.md の
「速さ」。

### 既知の問題

- 0.4〜0.6 秒の停止は、まだ起きることがあります。Chrome など GPU を使うアプリを開いていると増えます。
- 文脈は 8192 トークンまで（36 GB 未満の Mac では 4096）。
- 24 GB の Mac も今は UD-IQ2_XXS を使います。答えのよい UD-IQ2_M は次の版です。
