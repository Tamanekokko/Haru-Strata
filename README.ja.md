# Haru-Strata（AMD ROCm/HIP フォーク）

[![CI](https://github.com/Tamanekokko/Haru-Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/Tamanekokko/Haru-Strata/actions/workflows/ci.yml)
[![Model: Haru-122B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Haru--122B--GGUF-yellow)](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)
![Platform: Linux + AMD ROCm/HIP & NVIDIA CUDA](https://img.shields.io/badge/Platform-Linux%20%2B%20AMD%20ROCm%20%2F%20CUDA-ED1C24)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | 日本語

[`kuraneko1/Haru-Strata`](https://github.com/kuraneko1/Haru-Strata) の **AMD ROCm/HIP（RDNA4 / `gfx1200`）移植＆ハードウェア最適化フォーク** です。[`higurashi-ai/Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)（`NVFP4`）を、コンシューマ向け AMD GPU 上で **PyTorch 不要（Zero-PyTorch）** のリアルタイム全二重日本語音声会話エンジンとして動かします（上流の NVIDIA CUDA `sm_70`–`sm_120` 互換も完全維持）。

上流 [`Niko1221/Strata`](https://github.com/Niko1221/Strata)（`v0.2.19` / `c6f6427d9`）に対するクリーンなパッチセット（`patches/haru-strata.patch`）として構成しています。

> [!NOTE]
> - **動作環境**:
>   - **Linux + AMD ROCm/HIP**（**Radeon RX 9060 XT 16GB × 2 および × 1**, `gfx1200` RDNA4, P2P 有効 + Ryzen 5 7600 AVX-512 + 60 GiB DDR5 で WebUI E2E まで実機検証済み）
>   - **Linux + NVIDIA CUDA**（V100 `sm_70` 〜 Blackwell `sm_120`, 1GPU・2GPU — 上流サポートを維持）
> - **対応量子化**: 公式 `NVFP4` GGUF（`Haru-122B-A10B-Preview-GGUF`, 約 74 GiB）を再変換なしで直接読み込み。
> - **非公式フォーク**: 独立したコミュニティフォークであり、`kuraneko1`、`Niko1221`、`higurashi-ai`、Alibaba Cloud、Microsoft、Kyutai とは無関係です。詳細は [`LICENSE`](LICENSE) を参照してください。

**ドキュメント**
- [詳細フラグ・オプション解説](docs/CLI_OPTIONS.ja.md) — WebUI / CLI / ビルド全フラグと構成別レシピ
- [実機検証済み構成・ベンチマーク](docs/TESTED_CONFIGS.ja.md) — 1GPU / 2GPU 全 8 構成の実測データ（AMD ROCm 16 GB / 16+16 GB・CUDA 12–32 GB）
- [トラブルシューティング＆会話チューニング](docs/TROUBLESHOOTING.ja.md) — GPU/RAM エラー、Tailscale 音切れ、無言/CFG/温度調整
- [手動ビルド・WebRTC ガイド](docs/HARU_STANDALONE.ja.md) — 手動 CMake ビルドと WebRTC 設定

<p align="center">
  <img src="docs/images/webui-home.png" alt="PyTorch 不要で動作する公式 Haru React WebUI" width="860">
</p>

---

## 上流からの主な変更点（このフォークの追加機能）

上流の `kuraneko1/Haru-Strata` は NVIDIA CUDA 専用でした。本フォークでは CUDA ビルド互換を保ったまま、AMD ROCm/HIP への完全移植と RDNA4 + Zen 4 向けカーネル最適化を実装しています。

### 1. AMD ROCm/HIP 移植＆マルチ GPU 安全対策
- **HIP ビルド＆互換シム修正**: `__HIPCC__` 下で除外されていた `bf16_to_f16` / `f32_to_f16_clamped_kernel` / `dequant_or_cast_f16` を解放し、`engine/include/strata/hip_compat/` に不足していた cuBLAS/CUDA 定数を追加、`strata_haru_core` のインクルード可視性を修正。
- **iGPU 自動除外＆アーキテクチャ誤認修正**: Ryzen 環境で列挙される非互換 iGPU（例: `gfx1036`, `integrated=1`）を `STRATA_HIP_ARCHS` フィルタで peer GPU 候補から自動除外。また RDNA4（`12.0`）を NVIDIA Blackwell（`sm_120`）と誤認する `sm_version()` 判定を修正。
- **自動検出ビルド＆Zero-PyTorch ローダー**:
  - `./scripts/apply_and_build.sh` が `HARU_BACKEND=hip|cuda`・`ROCM_PATH`・`HIP_ARCHS` を自動検出し、`CMAKE_BUILD_RPATH` を埋め込むことでディストロ同梱の古い ROCm との誤リンクを防止。
  - `scripts/run_haru_webui.py` が HIP 共有ライブラリを判別し、`ctypes.CDLL` の**前**に ROCm `.so` を `RTLD_GLOBAL` でプリロード。`LD_LIBRARY_PATH` 未設定時でも `/usr/lib` のシステム版 ROCm と混在しません。

### 2. RDNA4（`gfx1200`）＆ Zen 4 AVX-512 カーネル最適化
すべての最適化は実機で A/B 実測およびパリティ検証（`max_diff=0` または出力一致）を行って採用しています。

| 対象カーネル／モジュール | 最適化内容 | 実測効果（RX 9060 XT × 2 + Ryzen 5 7600） |
| :--- | :--- | :--- |
| **`k_lm_head_i8_gemv`**（`audio_head.cu`） | 4 rows/block（スカラー LDS）→ **32 rows/block**（8 warps × 4 rows、`float4` LDS 共有＋128-bit 重みロード、FP32 活性維持で無劣化） | `post` レイテンシ **`12.63 ms → 4.97–5.20 ms`**（約 **2.4×**、VRAM 帯域天井 ~270 GB/s） |
| **`k_vc_i8_gemm_f16` / `k_mf_i8_gemm_f16`**（`vibevoice_codec.cu`, `audio_head.cu`） | 4 rows/block → **16 rows/block**（8 warps × 2 rows、活性量子化を 1/4 化） | `enc` `3.84 → 3.47 ms`、`dec` `3.66 → 3.29 ms`（`max_diff = 0.0`） |
| **`k_gemv_q8_0_f32_v4`**（`q36_engine.cu`） | Wave32 2-row/warp、4 Q8_0 ブロック並列、4B コアレスロード＋`float4` 活性再利用 | 3072×3072 dense GEMV **`161.0 → 241.8 GB/s`**（**1.50×**） |
| **`iq_kernels.cu`**（`get_int_b2`, `get_int_from_table_16`） | 4B `__builtin_memcpy` 化＋`__builtin_amdgcn_perm` を `__HIPCC__` 全般へ拡張 | RDNA4 NVFP4 逆量子化のメモリ命令数を削減 |
| **`nvfp4_avx512.cpp`**（`row_dot_quad_t1`, `codes64`） | `NT==1` 向け 4 行同時カーネル＋`_mm512_permutexvar_epi64`（`vpermq`）単一命令化 | CPU MoE **`50.8 → 61.0 GB/s`**（物理 6 コアで DDR5-5200 帯域天井に到達） |
| **Peer `TextIOHead` オフロード**（`haru_engine.cpp`） | 2GPU P2P INT8 時に `TextIOHead`（`0.71 GiB`）を GPU 1 へ配置（`STRATA_NO_PEER_LM_HEAD=1` で無効化可） | `post` レイテンシ **`5.18 → 2.70 ms`**、GPU 0 の MoE 層数も増加 |
| **無劣化 VRAM・ページキャッシュ回収**（`q36_engine.cu`, `dense_q8_quant.cuh`, `gguf_reader.hpp`, `audio_head.cu`） | Attention/GEMM バッファ上限化（`+786 MiB` VRAM）、Dense 量子化用ピン留めホストステージング＋二重 `POSIX_FADV_DONTNEED`（`+8.12 GiB` ページキャッシュ解放）、1GPU 時 `direct-mmap`＋`--lazy-embed`（`-1.42 GiB` 無名 RAM）自動有効化 | 2GPU Q8_0 **`62.46 → 59.72 ms/frame`**（`6/11/31`）、1GPU Q5_0 **`355 → 63.82 ms/frame`**（**5.57×**、`RTF 0.479`、60 GiB DDR5 スワップ 0） |

---

## RX 9060 XT 16GB（`gfx1200`）実機ベンチマーク（2GPU・1GPU）

Haru のリアルタイム動作基準は **7.5 Hz**（`133.33 ms/frame`、`RTF < 1.0`）です。**AMD Radeon RX 9060 XT 16GB**（`gfx1200`, PCIe Gen5 x16 P2P）+ **Ryzen 5 7600**（6C/12T AVX-512）+ **60 GiB DDR5** にて `Haru-122B-A10B-Preview-GGUF`（`NVFP4`, `--kv int8 --lm-head-int8 --reserve-gib 0.5 --threads 6`、スワップ 0、`--allow-oom` 不使用）で実測した結果です。

| 構成プロファイル | 層分割（GPU0 / GPU1 / Host） | 定常レイテンシ | RTF | 内訳（`enc / lm / post / dec`） | 備考 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 移植直後（2GPU ベースライン） | `4 / 12 / 32` | `70.25 ms/frame` | `0.527` | `3.84 / 50.11 / 12.63 / 3.66` | RDNA4 最適化前 |
| **2GPU Q8_0（完全無劣化・推奨）**（`--dense-q8 all --host-mmap on --context 32768`） | **`6 / 11 / 31`** | **`59.72 ms/frame`** | **`0.448`** | `3.47 / 50.25 / 2.70 / 3.30` | Peer `TextIOHead` を GPU 1 へ配置、Max RSS `42.54 GiB`、**Zero-PyTorch WebUI E2E PASS**（`47.2 s` 準備完了） |
| **2GPU Q5_0（高速）**（`--dense-q5 --host-mmap on --context 32768`） | **`7 / 11 / 30`** | **`54.86 ms/frame`** | **`0.411`** | `3.47 / 45.36 / 2.73 / 3.31` | Peer `TextIOHead` を GPU 1 へ配置、Max RSS `39.82 GiB`、ロード `20.7 s` |
| **1GPU Q5_0（1GPU 推奨）**（`--peer -1 --dense-q5 --context 8192`） | **`7 / 0 / 41`** | **`63.82 ms/frame`** | **`0.479`** | `3.47 / 52.09 / 4.97 / 3.28` | `direct-mmap`＋`--lazy-embed` 自動有効、Max RSS `53.35 GiB`・スワップ 0、**Zero-PyTorch WebUI E2E PASS**（`44.1 s` 準備完了） |
| **1GPU Q8_0（1GPU 完全無劣化）**（`--peer -1 --dense-q8 all --context 8192`） | **`5 / 0 / 43`** | **`98.07 ms/frame`** | **`0.736`** | `3.47 / 83.89 / 7.39 / 3.32` | `direct-mmap`＋`--lazy-embed` 自動有効、Max RSS `55.21 GiB`・スワップ 0 |

> [!IMPORTANT]
> **16 GB GPU で WebUI のライブ音声通話を行う場合は、必ず `--reserve-gib 0.5`（既定値）を使ってください。**
> WebUI でリファレンス音声を登録すると `VibeVoiceCodec::encode_clip_host` が GPU 0 に約 176 MiB の動的ワークスペースを確保します。`--reserve-gib 0.3` では GPU 0 に 5 層目が載ってしまい、ワークスペース＋hipBLASLt モジュール読み込みで VRAM が枯渇して `hipModuleLoad failed / cublas status 6` で停止します。`--reserve-gib 0.5` なら GPU 0 に約 1.0 GiB の余白を残しつつ速度差も `0.37 ms/frame` のみで完全安定します。

CUDA 6 構成を含む全 8 構成の詳細は [実機検証済み構成・ベンチマーク](docs/TESTED_CONFIGS.ja.md) を参照してください。

---

## クイックスタート（AMD ROCm/HIP・NVIDIA CUDA 両対応）

### 1. クローン＆ビルド

```bash
git clone https://github.com/Tamanekokko/Haru-Strata.git
cd Haru-Strata

# AMD ROCm/HIP（gfx1200 等）または NVIDIA CUDA を自動検出してビルド
./scripts/apply_and_build.sh
```

バックエンドやツールチェーンを明示指定する場合：

```bash
# AMD ROCm/HIP（例: ユーザー導入 ROCm + RX 9060 XT gfx1200）
HARU_BACKEND=hip ROCM_PATH=$HOME/rocm-10.1.0/install HIP_ARCHS=gfx1200 ./scripts/apply_and_build.sh

# NVIDIA CUDA（例: V100 sm_70 は CUDA 12.1–12.9 必須、Blackwell sm_120 は CUDA 13.0+ 推奨）
HARU_BACKEND=cuda CUDACXX=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70 ./scripts/apply_and_build.sh
```

生成物：
- オフライン CLI: `Strata/build/strata-haru`
- Zero-PyTorch C ABI 共有ライブラリ: `Strata/build/libstrata_haru_standalone.so`

### 2. 公式モデルのダウンロード（`NVFP4`, 約 74 GiB）

[`higurashi-ai/Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF) から以下の `NVFP4` ファイル群を `./Haru-122B-A10B-Preview-GGUF` 等に配置します：
- `NVFP4/Haru-122B-A10B-Preview-NVFP4-00001-of-00002.gguf`
- `NVFP4/Haru-122B-A10B-Preview-NVFP4-00002-of-00002.gguf`
- `NVFP4/Haru-122B-A10B-Preview-NVFP4-audio.safetensors`

### 3. オフライン CLI 動作確認

```bash
./Strata/build/strata-haru \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --quant NVFP4 \
  --device 0 --peer 1 \
  --dense-q8 --kv int8 --lm-head-int8 \
  --reserve-gib 0.5 --threads 6 --context 32768 \
  --system-prompt "あなたは親しみやすい日本語の音声アシスタントです。短く元気に挨拶してください。" \
  --speak-first --frames 45 \
  --out-wav /tmp/haru_test.wav
```

### 4. 公式 React WebUI の起動（Zero PyTorch）

公式 [`higurashi-ai/Haru`](https://github.com/higurashi-ai/Haru) からフロントエンドを取得し、軽量な Python 依存のみ導入します（`torch` 不要）：

```bash
git clone --depth 1 https://github.com/higurashi-ai/Haru.git ./Haru
python3 -m venv .venv-webui
.venv-webui/bin/pip install "aiohttp>=3.10,<4" "numpy>=1.26" "sphn>=0.2,<0.3" "soundfile>=0.13" "scipy>=1.13"

# AMD 2GPU 16 GB + 16 GB（例: RX 9060 XT × 2）+ 60 GB DDR5
.venv-webui/bin/python scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --device 0 --peer 1 \
  --dense-q8 all --kv int8 --lm-head-int8 --host-mmap on \
  --reserve-gib 0.5 --threads 6 \
  --network-profile local --webrtc off \
  --host 0.0.0.0 --port 8998

# AMD 1GPU 16 GB（例: RX 9060 XT × 1）+ 60 GB DDR5（direct-mmap + lazy-embed 自動有効・スワップ 0）
.venv-webui/bin/python scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --device 0 --peer -1 \
  --dense-q5 --kv int8 --lm-head-int8 \
  --reserve-gib 0.5 --context 8192 --threads 6 \
  --network-profile local --webrtc off \
  --host 0.0.0.0 --port 8998
```

ブラウザで `http://<ホスト>:8998` を開いて通話できます（マイク権限用の Tailscale HTTPS 設定などは [詳細フラグ・オプション解説](docs/CLI_OPTIONS.ja.md) および [トラブルシューティング＆会話チューニング](docs/TROUBLESHOOTING.ja.md) を参照してください）。

---

## 主なエンジン機能（上流継承＋拡張）

- **Zero PyTorch ランタイム**: 純 C++20 + HIP/CUDA 実装（`VibeVoiceCodec`・`MeanFlowHead`・`AudioProjector`・`TextIOHead` は計 約 2.06 GiB VRAM、MoE LM は Strata Qwen3.6 エンジンで実行）。
- **声の Latent キャッシュ＋プロンプトスナップショットキャッシュ**: 同一参照音声の再利用時はエンコード 0 ms、同一キャラカード＋音声での再接続時は KV と Gated DeltaNet 状態を約 24 ms で復元。
- **INT8 KV キャッシュ＆Q8 Dense 重み**: `--kv int8` で 32K コンテキストの KV キャッシュを 1.5 GiB → 396 MiB へ圧縮、`--dense-q8` で Dense 重み VRAM を半減（8.51 → 4.52 GiB）。
- **柔軟なコンテキスト長**: 既定 `--context 32768`（最大約 72 分通話・INT8 KV 396 MiB）のほか、`4096`（約 9 分）〜`65536`（約 145 分）まで指定可能。

---

## リポジトリ構成

- `patches/haru-strata.patch` — 上流 `Niko1221/Strata`（`c6f6427d9`）に対する Haru エンジン本体・AMD ROCm/HIP 移植・RDNA4 / Zen 4 最適化パッチ。
- `scripts/apply_and_build.sh` — クローン・パッチ適用・HIP/CUDA 自動検出ビルドスクリプト。
- `scripts/run_haru_webui.py` — 公式 Haru React WebUI を `libstrata_haru_standalone.so` の C ABI へ接続する Zero-PyTorch ランチャー。
- `scripts/haru_sampling_ui.py` — WebUI の `⚙ 詳細設定` サンプリングパネル拡張。
- `docs/` — 日英同期の CLI フラグ解説・実機検証ベンチマーク・トラブルシューティング・手動ビルド／WebRTC ガイド。

## クレジット＆ライセンス

- フォーク元: [`kuraneko1/Haru-Strata`](https://github.com/kuraneko1/Haru-Strata)
- 上流推論エンジン: [`Niko1221/Strata`](https://github.com/Niko1221/Strata)
- 公式 Haru モデル＆WebUI: [`higurashi-ai/Haru`](https://github.com/higurashi-ai/Haru) / [`Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)
- ライセンス: [MIT License](LICENSE)
