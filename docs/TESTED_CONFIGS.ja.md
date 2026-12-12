# 実機検証済みハードウェア構成・ライブ通話ベンチマーク

[English](TESTED_CONFIGS.md) | 日本語 · [README に戻る](../README.ja.md) · [詳細フラグ解説](CLI_OPTIONS.ja.md)

以下の全 8 構成は、実機上で **`Haru-122B-A10B-Preview-GGUF`（`NVFP4`、`--lm-head-int8`）** を起動し、WebUI E2E／ライブ WebSocket 音声会話まで完走させた実測記録です（NVIDIA CUDA 6 構成は Tailscale HTTPS 経由 `--network-profile internet --webrtc off`、AMD ROCm/HIP RDNA4 2 構成は RX 9060 XT 16GB × 2 および × 1 で検証済み）。

Haru のリアルタイム動作基準は **`133.33 ms/frame`**（`7.5 Hz`、`RTF < 1.0`）です。

---

## 検証環境スペック

| 項目 | 仕様 |
| :--- | :--- |
| **OS** | Linux (`x86_64`) |
| **CPU** | Intel Core i7-6700K @ 4.00 GHz（**物理 4 コア / 8 スレッド**、AVX2・AVX-512 なし） |
| **システム RAM** | **64 GB DDR4**（実効 `62 GiB`） |
| **GPU** | GPU 0: NVIDIA Tesla V100-PCIE-32GB (`sm_70`)<br>GPU 1: NVIDIA Tesla PG500-216 32GB (`sm_70`) |
| **PCIe トポロジ** | **両 GPU とも PCIe Gen3 x8 / x8**（CPU ホストブリッジ経由の `PHB` 接続・NVLink なし） |
| **CUDA Toolkit** | CUDA 12.9 (`sm_70`) |
| **モデル** | `Haru-122B-A10B-Preview-GGUF`（`NVFP4`、全 48 MoE 層 × 256 エキスパート、`1.266 GiB/層`） |

> **VRAM 制限テストについて**: 24 GB / 16 GB / 12 GB カード相当の検証は、32 GB V100 上で OS・画面表示分の現実的な余白を見込んだ上限（24 GB → `23.0 GiB`、16 GB → `15.5 GiB`、12 GB → `11.5 GiB`）を `--max-vram` / `--peer-max-vram` で指定し、実際の `nvidia-smi` 使用量が各カードの物理容量未満に収まることを確認しています。

---

## 検証済み構成一覧（8 / 8 PASS）

| # | 対象構成 | 主な起動フラグ | 実使用 VRAM | 層分割（GPU0 / GPU1 / RAM アリーナ） | RAM 使用 / 空き | CLI デコード速度 (`ms/frame` / RTF) | WebUI / 検証結果 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **1GPU 32 GB**（フル） | `--device 0 --peer -1 --threads 3 --kv fp16` | GPU0: `31.1 GiB` | `14 / 0 / 34`（RAM `43.03 GiB`） | `47 GiB` / `15 GiB` | `71.93 ms`（**RTF 0.539**）※`--kv int8`: `66.39 ms` / RTF 0.498 | **PASS** — **4 分 20 秒**（1,959 フレーム）、`p50=412 ms`、**欠落 `0 ms`** |
| **2** | **1GPU 24 GB**（`23.0 GiB` 上限） | `--device 0 --peer -1 --max-vram 23 --threads 3 --kv fp16` | GPU0: **`22.2 GiB`** | `7 / 0 / 41`（RAM `51.89 GiB`） | `55 GiB` / `6.8 GiB` | `86.87 ms`（**RTF 0.652**）※170 tok prefill: `6.66 s` | **PASS** — **13 分 25 秒**（6,046 フレーム）、`p50=412 ms / p95=415 ms`、後半 10 分以上欠落増加ゼロ |
| **3** | **2GPU 32 GB + 32 GB**（フル・x8/x8） | `--device 0 --peer 1 --threads 3 --kv fp16` | GPU0: `31.1 GiB`<br>GPU1: `30.8 GiB` | `14 / 24 / 10`（RAM `12.66 GiB`） | `16 GiB` / `45 GiB` | **`41.03 ms`**（**RTF 0.308**）※170 tok prefill: `2.42 s` | **PASS** — 快適なリアルタイム会話＋音声・動画書き出し確認 |
| **4** | **2GPU 24 GB + 24 GB**（`23 + 23 GiB`・x8/x8） | `--device 0 --peer 1 --max-vram 23 --peer-max-vram 23 --threads 3` | GPU0: **`22.2 GiB`**<br>GPU1: **`21.9 GiB`** | `7 / 17 / 24`（RAM `30.38 GiB`） | `35 GiB` / `27 GiB` | **`61.64 ms`**（**RTF 0.462**）※170 tok prefill: `6.31 s` | **PASS** — 快適なリアルタイム会話＋WebM 録画確認 |
| **5** | **2GPU 24 GB + 16 GB**（`23 + 15.5 GiB`・x8/x8） | `--device 0 --peer 1 --max-vram 23 --peer-max-vram 15.5 --threads 3` | GPU0: **`22.2 GiB`**<br>GPU1: **`14.3 GiB`** | `7 / 11 / 30`（RAM `37.97 GiB`） | `42 GiB` / `19 GiB` | **`70.77 ms`**（**RTF 0.531**）※170 tok prefill: `7.70 s` | **PASS** — 162 フレーム、**欠落 `0 ms`**、音声＋H.264 WebM 動画ともに良好 |
| **6** | **2GPU 12 GB + 12 GB**（`11.5 + 11.5 GiB`・x8/x8） | `--device 0 --peer 1 --max-vram 11.5 --peer-max-vram 11.5 --dense-q8 --kv int8 --threads 3` | GPU0: **`10.48 GiB`**<br>GPU1: **`10.53 GiB`** | `1 / 8 / 39`（RAM `49.36 GiB`） | `53 GiB` / `8.9 GiB` | ※6A 既定 FP16 は GPU0 が `13.27 GiB` で 12 GB 超過<br>**6B（`--dense-q8 --kv int8`）で両 GPU 10.5 GiB に収容** | **PASS** — 70 秒（529 フレーム）、`p50=522 ms / p95=524 ms`（ジッタ 2 ms）、**欠落 `0 ms`**、414 tok prefill `9.84 s` |
| **7** | **AMD 2GPU 16 GB + 16 GB**（`RX 9060 XT × 2`, `gfx1200`, ROCm/HIP, Ryzen 5 7600 + 60 GiB DDR5, P2P） | `--device 0 --peer 1 --dense-q8 all --kv int8 --lm-head-int8 --host-mmap on --reserve-gib 0.5 --context 32768 --threads 6` | GPU0: **`14.9 GiB`**<br>GPU1: **`15.5 GiB`**（※Peer TextIOHead 含む） | `6 / 11 / 31`（ホスト `39.24 GiB`）※`--dense-q5` 時 `7 / 11 / 30`（`37.97 GiB`） | Max RSS `42.54 GiB`（スワップ 0） | **`59.72 ms`**（**RTF 0.448**, Q8_0 完全無劣化）<br>**`54.86 ms`**（**RTF 0.411**, `--dense-q5`） | **PASS** — Zero-PyTorch WebUI E2E（`47.2 s` 準備完了、`/api/ready`・`/`・`/api/config` 200 OK）＋全 6 種の C++ 単体・パリティテスト PASS |
| **8** | **AMD 1GPU 16 GB**（`RX 9060 XT × 1`, `gfx1200`, ROCm/HIP, Ryzen 5 7600 + 60 GiB DDR5） | `--device 0 --peer -1 --dense-q5 --kv int8 --lm-head-int8 --reserve-gib 0.5 --context 8192 --threads 6`（※`direct-mmap`＋`--lazy-embed` 自動有効） | GPU0: **`15.0 GiB`** | `7 / 0 / 41`（ホスト `51.89 GiB`）※Q8_0 無劣化 `--dense-q8 all` 時 `5 / 0 / 43`（`54.42 GiB`） | Max RSS `53.35 GiB`（スワップ 0、`--allow-oom` 不使用） | **`63.82 ms`**（**RTF 0.479**, Q5_0 推奨）<br>**`98.07 ms`**（**RTF 0.736**, Q8_0 無劣化） | **PASS** — Zero-PyTorch WebUI E2E（`44.1 s` 準備完了、`/api/ready`・`/api/config`・WS `/api/chat` ハンドシェイク OK）、ピン留め Dense ステージングにより `8.12 GiB` ページキャッシュ解放 |

---

## 実測から得られた重要な知見

1. **PCIe Gen3 x8 / x8（PHB・NVLink なし）で 2GPU リアルタイム会話は余裕で成立します**
   - サブ GPU に配置された MoE 層はサブ GPU 上で直接カーネル実行され、PCIe 上を流れるのは小さな活性パケット（`T × top_k × H`）のみです。Gen3 x8/x8 でも 1GPU 32GB の `72 ms` から **`41 ms`（RTF 0.308）** まで高速化しました。
2. **1GPU 24 GB + 64 GB RAM では RAM アリーナ強制（既定値）が必須です**
   - SSD 参照の `direct-mmap` では、219 トークンの WebUI プロンプトで **3,072,269 回のメジャーページフォールト** が発生し（prefill `93.8 s`、デコード `~857 ms/frame` / RTF ~6.4）、会話不能になりました。
   - 無名 hugepage RAM アリーナ強制に切り替えたところ、SSD スラッシングが完全に解消し、prefill `6.66 s`・デコード **`86.87 ms/frame`（RTF 0.652）**、実会話 **13 分 25 秒** を安定完走しました。
   - この結果を受け、現在は既定で RAM アリーナ強制とし、空き RAM 余裕が 4 GiB 未満の場合は安全のため起動拒否（強制起動は `--allow-oom`）としています。
3. **12 GB メイン GPU（例: RTX 3060 / 4070 × 2）では `--dense-q8 --kv int8` が必須です**
   - 既定の FP16 密行列（`8.71 GiB`）＋音声モジュール（`2.06 GiB`）＋32K FP16 KV/エンジン領域（`~1.84 GiB`）＋CUDA コンテキストだけで GPU 0 が **`13.27 GiB`** 必要となり、12 GB カードは MoE 0 層の時点で OOM になります。
   - `--dense-q8`（`8.51 → 4.52 GiB`、`-3.99 GiB`）＋ `--kv int8`（`768 → 396 MiB`）を有効化することで、両 GPU とも **`10.5 GiB`**（12 GB 枠に 1.5 GiB の余裕）に収まり、**欠落 `0 ms`** で会話できました。
4. **Tailscale / 遠隔接続では `--network-profile internet`（＋4 コア CPU では `--threads 3`）が有効です**
   - Tailscale 経由（`p50 ≈ 250–410 ms`）で `--network-profile local`（133 ms バッファ）を使うと 92 秒で `1,135 ms` の音切れが発生しましたが、`--network-profile internet`＋`--threads 3` で **欠落 `0 ms`** になりました。
