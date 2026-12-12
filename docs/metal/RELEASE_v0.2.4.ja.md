# abyss-metal 0.2.4-preview リリースノート（下書き）

GitHub Release の本文の下書き。英語・日本語の順に並べる。「## English」から下を本文にする。
数値の出どころは SMALL_MAC.ja.md の手順 5（2026-12-13、M3 Max 64 GB）。16・24・32 GB の実機では試していない。

---

## English

### Install

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

Installs to `~/abyss-metal/metal-v0.2.4-preview` and points `~/abyss-metal/current` at it (an older version stays where
it was). Then `~/abyss-metal/current/start.sh`.

### Needs

Apple silicon (M1 or later), macOS 15 or later, 16 GB of memory or more (64 GB recommended). Nothing else to install.
Checked on an M3 Max 64 GB only; **16, 24, 32, 36 and 48 GB Macs have not been tried on real hardware** (the small
settings were checked by pretending on the M3 Max).

### What's new since metal-v0.2.3-preview

- **Macs with 24 to 35 GB** run UD-IQ2_M (15.09 GB, with the same engram), which answers better than UD-IQ2_XXS.
  On 24 to 35 GB `start.sh` picks it with no MTP layer, context 8192 and ubatch 512: the GPU keeps 15.21 GB.
  - Download: `hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf
    engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4`
  - A 24 GB Mac's GPU limit is 2/3 of its memory (17.18 GB), so no sysctl is needed. About 9 GB is left for macOS
    and everything else (about 17 GB on 32 GB): close Chrome and large apps while you use it.
  - Without UD-IQ2_M, `start.sh` uses UD-IQ2_XXS if it is there and says UD-IQ2_M answers better.
  - The answers match llama.cpp on the same file (7 checks, top-1 within 1.0 point, KL within 10%), and are better
    than UD-IQ2_XXS's on all 7 (Japanese: top-1 73.8% → 76.5%, KL 0.229 → 0.151). Still a 2-bit file: less good
    than Q4.
  - MTP is off on these Macs: with these weights the verify costs more than it saves (on the M3 Max 2-25% slower,
    the same output). `ABYSS_MTP=1` turns it on.
  - Speed on these Macs is not measured. Estimated from memory bandwidth: about 29 tok/s on an M2 or M3
    (100 GB/s). (The M3 Max imitating the 24 GB setting gave 90 tok/s; that is the M3 Max's 400 GB/s, not a
    24 GB Mac's speed.)
- **New weight type:** IQ3_S (generation and prefill).
- `install.sh` names the model for this Mac's memory at the end (UD-Q4_K_XL, UD-IQ2_M or UD-IQ2_XXS), and no longer
  asks for Python 3.10 (`start.sh` sets up its own Python since 0.2.2).
- Fixed: on Macs below 36 GB, `start.sh`'s free-memory warning counted the engram, which is read from the SSD there,
  so it warned almost every time.
- Q4_K_XL and UD-IQ2_XXS output is unchanged (md5 equal).

### Memory by Mac (what `start.sh` picks)

| Memory | Model | On the GPU | Left for the rest |
|---|---|---|---|
| 16 to 23 GB | UD-IQ2_XXS, no MTP, context 4096 | 11.48 GB (16 GB: `sudo sysctl iogpu.wired_limit_mb=12800`) | about 3.5 GB on 16 GB |
| 24 to 35 GB | UD-IQ2_M, no MTP, context 8192 | 15.21 GB | about 9 GB on 24 GB |
| 36 GB or more | UD-Q4_K_XL, MTP, context 8192 | about 26.1 GB | about 10 GB on 36 GB |

### Known issues

- Pauses of 0.4–0.6 s can still happen, more with Chrome and other apps that use the GPU open.
- Context is up to 8192 tokens (4096 on Macs below 24 GB).

---

## 日本語

### インストール

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

`~/abyss-metal/metal-v0.2.4-preview` に入り、`~/abyss-metal/current` がそこを指します（前の版は残ります）。
そのあと `~/abyss-metal/current/start.sh`。

### 必要なもの

Apple silicon（M1 以降）、macOS 15 以降、メモリ 16 GB 以上（64 GB 推奨）。ほかに入れるものはありません。
確かめたのは M3 Max 64 GB だけです。**16・24・32・36・48 GB の Mac は、実機では試していません**（小さい Mac 向けの
設定は、M3 Max で真似て確かめました）。

### metal-v0.2.3-preview からの変更

- **24〜35 GB の Mac は UD-IQ2_M を使います。** UD-IQ2_M（15.09 GB、engram は同じ）は UD-IQ2_XXS より答えがよい
  ファイルです。24〜35 GB では `start.sh` がこのファイルを選び、MTP 層を読み込まない、文脈 8192、ubatch 512 にします。
  GPU に置く量は 15.21 GB です。
  - ダウンロード：`hf download unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf
    engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir ~/models/qwen4`
  - 24 GB の Mac で GPU が使える上限はメモリの 2/3（17.18 GB）なので、sysctl は要りません。macOS とほかのすべてに
    残るのは約 9 GB です（32 GB では約 17 GB）。使う間は Chrome や大きなアプリを閉じてください。
  - UD-IQ2_M がなく UD-IQ2_XXS があれば、`start.sh` はそちらを使い、UD-IQ2_M のほうが答えがよいと案内します。
  - 答えは同じファイルの llama.cpp と同じ水準です（7 本で 1 位の一致率の差 1.0 ポイント以内、KL の差 10% 以内）。
    7 本すべてで UD-IQ2_XXS よりよくなりました（日本語：1 位の一致率 73.8% → 76.5%、KL 0.229 → 0.151）。ただ、
    2 ビットのファイルなので Q4 には及びません。
  - これらの Mac では MTP を切ります。この重みでは検証にかかる計算が得する分より大きいためです（M3 Max で 2〜25% 遅く、
    出力は同じ）。`ABYSS_MTP=1` で入ります。
  - これらの Mac での速さは測っていません。メモリの帯域からの見込みは、M2・M3（100 GB/s）で約 29 tok/s です。
    （M3 Max で 24 GB の設定を真似た値は 90 tok/s でしたが、M3 Max の 400 GB/s によるもので、24 GB の Mac の速さでは
    ありません。）
- **重みの型を追加：** IQ3_S（生成と prefill）。
- `install.sh` の最後の案内が、この Mac のメモリに合うモデル（UD-Q4_K_XL、UD-IQ2_M、UD-IQ2_XXS）を示すようになりました。
  Python 3.10 の案内はなくしました（0.2.2 から `start.sh` が自分の Python を用意します）。
- 修正：36 GB 未満の Mac で、`start.sh` の空きメモリの警告が、SSD から読む engram まで数えていたため、ほぼ毎回出ていました。
- Q4_K_XL と UD-IQ2_XXS の出力は変わりません（md5 が一致）。

### メモリごとの設定（`start.sh` が選ぶもの）

| メモリ | モデル | GPU に置く量 | ほかに残る量 |
|---|---|---|---|
| 16〜23 GB | UD-IQ2_XXS、MTP なし、文脈 4096 | 11.48 GB（16 GB は `sudo sysctl iogpu.wired_limit_mb=12800`） | 16 GB で約 3.5 GB |
| 24〜35 GB | UD-IQ2_M、MTP なし、文脈 8192 | 15.21 GB | 24 GB で約 9 GB |
| 36 GB 以上 | UD-Q4_K_XL、MTP あり、文脈 8192 | 約 26.1 GB | 36 GB で約 10 GB |

### 既知の問題

- 0.4〜0.6 秒の停止は、まだ起きることがあります。Chrome など GPU を使うアプリを開いていると増えます。
- 文脈は 8192 トークンまで（24 GB 未満の Mac では 4096）。
