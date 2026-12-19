# abyss-metal 0.2.7-preview リリースノート

GitHub Release（metal-v0.2.7-preview、88f7e9d、2026-12-20 公開）の本文と同じもの。「---」から下が本文で、日本語 → 報告のお願い（issue）→ English の順。
数値の出どころは ISSUE75.ja.md の測定（M3 Max 40 コア、64 GB）。16 GB の Mac の判定は M3 Max で真似ただけで、小さい Mac では試していない。

---

**#75 の 2 点を直しました：start.sh の GPU メモリの判定と、最初の起動で nc-check が遅いこと。**

#75 では、M4・16 GB の Mac で 2 つのことが起きていました。
- start.sh が「GPU の上限を超える」と止まりました。実際に要る量（約 11.0 GB）は、この Mac の GPU の上限（12124 MB）に収まっていました。
- nc-check に 4.8 秒かかりました。

下の数値はすべて M3 Max（40 コア、64 GB）のものです。16 GB の Mac での判定は、M3 Max で上限を**真似て**確かめただけで、小さい Mac の速さではありません。

## インストール

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

`~/abyss-metal/metal-v0.2.7-preview` に入り、`~/abyss-metal/current` がそこを指します（前の版は残ります）。そのあと `~/abyss-metal/current/start.sh`。

必要なものは 0.2.6 と同じです。Apple silicon（M1 以降）、macOS 15 以降、メモリ 16 GB 以上（64 GB 推奨）。確かめたのは M3 Max 64 GB だけです。

## metal-v0.2.6-preview からの変更

- **GPU メモリの判定を直しました。**
  - 上限：`sysctl iogpu.wired_limit_mb` が 0 より大きければその値を使います。0（macOS の既定）なら、Metal の `recommendedMaxWorkingSetSize` を使います。これまでは、メモリの 2/3（24 GB 以上は 3/4）を上限とみなしていました。
  - 要る量：これまではファイルの大きさと比べていました。今は `abyss-metal --mem-check` が、GGUF のメタデータと設定（MTP、文脈、ubatch、ABYSS_EMBED、ABYSS_PLE）から、エンジンが確保するバッファを実際と同じ計算で数えます。重みは読まず、0.1 秒ほどで終わります。
  - 判定：要る量に余裕 512 MB を足して、上限に収まるかを見ます。収まらないときは、`iogpu.wired_limit_mb` に入れる値を案内します（16 GB の Mac では 12800）。
  - start.sh は起動のたびに `start.sh: GPU memory: need ... limit ... from ...` を、エンジンは `abyss-metal: memory: need ... : fits` を出します。
- **最初の起動（インストールや macOS の更新のあと）の待ちを減らしました。**
  - nc-check の時間のほとんどは、kernel のパイプラインを作る時間（Metal のコンパイラ）でした。
  - 今は、最初のリクエストが使うパイプラインを、モデルを読む間にバックグラウンドで作ります。prefill・decode・nc-check の kernel で、16 GB の設定の IQ2_XXS で 174 本です。
  - 作り終える前にリクエストが来たら、その完成を待ちます。出力は変わりません。
  - M3 Max で空のシェーダーキャッシュを再現して測りました（16 GB の設定、各 2 回）。最初の答えまでは 1.44〜1.46 秒から 1.11〜1.13 秒に、prefill は 1176〜1197 ms から 805〜837 ms に縮みました。
  - キャッシュが温まっているときは、10〜30 ms 遅くなります。
- **ABYSS_PSO_WARM=0 で 0.2.6 と同じ動きに戻せます**（パイプラインは使うときに作ります）。
- nc-check の終わりの行に内訳が付きました：`nc-check <GPU>: N ok / M off / T ms (pipelines P ms, gpu wait G ms)`。パイプラインの行も足しました：`abyss-metal: pipelines: N made on use (W ms waited), background D of T in B ms`。
- **出力は変わりません**（GGUF と MLX のどちらも、0.2.6 と md5 が一致）。

## 既知の問題

- 0.4〜0.6 秒の停止は、まだ起きることがあります。Chrome など GPU を使うアプリを開いていると増えます。
- 文脈は 8192 トークンまで（24 GB 未満の Mac では 4096）。

#75 で、起動のログと macOS の版ごとの違いを詳しく教えてくださった方、ありがとうございました。

## 報告のお願い（issue）

**16・24 GB の Mac をお使いの方**：インストール直後の 1 回目と 2 回目を `./start.sh --debug` で起動して、次の行を貼ってください。
- `start.sh: GPU memory: ...`
- `abyss-metal: memory: ...`
- `abyss-metal: loaded in ...`
- `nc-check ...`
- `abyss-metal: pipelines: ...`

あわせて、Mac の機種、チップ、メモリ、macOS の版もお願いします。

## English

**#75: start.sh's GPU memory check, and a slow nc-check on the first start.** On an M4 16 GB Mac, start.sh stopped with "over the GPU limit" although what the engine needs (about 11.0 GB) fit that Mac's limit (12124 MB), and nc-check took 4.8 s. All numbers below are from an M3 Max (40 cores, 64 GB); the 16 GB checks were **imitated** on it and are not a small Mac's speed.

### Install

```
curl -fsSL https://raw.githubusercontent.com/zephel01/Abyss/metal/metal/dist/install.sh | bash
```

Installs to `~/abyss-metal/metal-v0.2.7-preview` and points `~/abyss-metal/current` at it (an older version stays where it was). Then `~/abyss-metal/current/start.sh`. Needs are the same as 0.2.6: Apple silicon (M1 or later), macOS 15 or later, 16 GB of memory or more (64 GB recommended); checked on an M3 Max 64 GB only.

### What's new since metal-v0.2.6-preview

- **The GPU memory check.**
  - The limit is `sysctl iogpu.wired_limit_mb` when it is above 0, else Metal's `recommendedMaxWorkingSetSize`. It used to be 2/3 of the memory, or 3/4 from 24 GB.
  - What is needed used to be the file size. Now `abyss-metal --mem-check` counts the buffers the engine allocates, from the GGUF metadata and the settings (MTP, context, ubatch, ABYSS_EMBED, ABYSS_PLE), with the same arithmetic as the real load. It reads no weights and takes about 0.1 s.
  - The need plus a 512 MB margin must fit the limit. If it does not, start.sh suggests a value for `iogpu.wired_limit_mb` (12800 on a 16 GB Mac).
  - Each start prints `start.sh: GPU memory: need ... limit ... from ...` and `abyss-metal: memory: need ... : fits`.
- **Less waiting on the first start after an install or a macOS update.**
  - Most of nc-check's time was building kernel pipelines (Metal's compiler).
  - The pipelines the first request uses (prefill, decode and nc-check: 174 for IQ2_XXS at the 16 GB settings) are now built in the background while the model loads. A request that comes before one is done waits for it; the output does not change.
  - With a cold shader cache reproduced on the M3 Max (16 GB settings, 2 runs each), the first answer took 1.11–1.13 s instead of 1.44–1.46 s, and prefill 805–837 ms instead of 1176–1197 ms.
  - With a warm cache it costs 10–30 ms.
- **`ABYSS_PSO_WARM=0` gives 0.2.6's behaviour** (pipelines are made when first used).
- nc-check's last line now has a breakdown, `nc-check <GPU>: N ok / M off / T ms (pipelines P ms, gpu wait G ms)`, and a new line reads `abyss-metal: pipelines: N made on use (W ms waited), background D of T in B ms`.
- **The output is unchanged** (md5 equal to 0.2.6's for the GGUF and MLX files).

### Known issues

- Pauses of 0.4–0.6 s can still happen, more with Chrome and other apps that use the GPU open.
- Context is up to 8192 tokens (4096 on Macs below 24 GB).

Thanks to the #75 reporter for the start-up logs and the macOS version comparison.

**Reports welcome (issues):** on a 16 or 24 GB Mac, please run `./start.sh --debug` twice right after installing, and paste these lines from each run: `start.sh: GPU memory:`, `abyss-metal: memory:`, `abyss-metal: loaded in`, `nc-check`, and `abyss-metal: pipelines:`. Please add the Mac model, chip, memory and macOS version.
