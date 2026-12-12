# Haru-Strata

[![CI](https://github.com/kuraneko1/Haru-Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/kuraneko1/Haru-Strata/actions/workflows/ci.yml)
[![Model: Haru-122B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Haru--122B--GGUF-yellow)](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)
![Platform: Linux + NVIDIA CUDA / AMD ROCm](https://img.shields.io/badge/Platform-Linux%20%2B%20CUDA%20%2F%20ROCm-76B900)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) | 日本語

上流 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.19` / `c6f6427d9`) に対するクリーンな **Haru 専用パッチセット** です。[`higurashi-ai/Haru`](https://github.com/higurashi-ai/Haru) ([`Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)) のリアルタイム全二重音声対話を **PyTorch 不要の C++20/CUDA/HIP** で実行できます。

> [!NOTE]
> - **動作環境**: **Linux + NVIDIA CUDA**（V100 `sm_70` 〜 Blackwell `sm_120`、1GPU・2GPU 対応）および **Linux + AMD ROCm/HIP**（Radeon RX 9060 XT 16GB × 2 RDNA4 `gfx1200`・ネイティブ P2P 実機検証済み、`NVFP4` 公式サポート）。Windows・macOS は非対応です。
> - **非公式コミュニティパッチ**: 独立プロジェクトであり、`Niko1221`、`higurashi-ai`、Alibaba Cloud、Microsoft、Kyutai とは無関係です。詳細は [`LICENSE`](LICENSE)・[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) を参照してください。

**ドキュメント**
- [詳細フラグ・オプション解説](docs/CLI_OPTIONS.ja.md) — WebUI / CLI / ビルド全フラグと構成別レシピ
- [実機検証済み構成・ベンチマーク](docs/TESTED_CONFIGS.ja.md) — 1GPU / 2GPU 全 7 構成の実測データ（CUDA 12–32 GB・AMD ROCm 16+16 GB）
- [トラブルシューティング＆会話チューニング](docs/TROUBLESHOOTING.ja.md) — CUDA/RAM エラー、Tailscale 音切れ、無言/CFG/温度調整
- [手動ビルド・WebRTC ガイド](docs/HARU_STANDALONE.ja.md) — 手動 CMake ビルドと WebRTC 設定

<p align="center">
  <img src="docs/images/webui-home.png" alt="PyTorch 不要で動作する公式 Haru React WebUI（右上に詳細設定パネルを搭載）" width="860">
</p>

## 特徴（公式・コミュニティ実装との比較）

| 機能 | `vLLM-Omni` (`haru_vllm`) | `haru_llama`（公式） | `speech.cpp` | **`Haru-Strata`（本リポジトリ）** |
| :--- | :--- | :--- | :--- | :--- |
| **Zero PyTorch / ランタイム** | 非対応 | 非対応（音声・LM head は PyTorch） | 対応（ggml C++） | **Zero PyTorch（CLI/C ABI: 純 C++20/CUDA/HIP、WebUI: Python）** |
| **ネイティブ GPU カーネル + CUDA/HIP Graph** | 対応 | LM のみ（`llama.cpp`） | 非対応（Vulkan / Metal / CPU） | **対応（CUDA `sm_70`..`sm_120` ＆ AMD ROCm/HIP RDNA4 `gfx1200`）** |
| **公式 GGUF の直接読み込み（再変換不要）** | 非対応（HF safetensors） | 対応 | 非対応（80 GB 独自 GGUF） | **対応（`NVFP4` 公式サポート）** |
| **単一 GPU ハイブリッド・ストリーミング Prefill** | 対象外（全層 GPU 前提） | 非対応（ホスト層は CPU prefill） | Vulkan ハイブリッド | **対応（ダブルバッファ H2D + GPU MoE）** |
| **非 P2P デュアル GPU レイヤ分割** | TP は NVLink/P2P 必須 | 非対応（単一 GPU） | 非対応 | **対応（ホスト経由 `cudaMemcpyPeerAsync`）** |
| **公式 React WebUI + WebRTC（Zero PyTorch）** | 対応 | 対応（PyTorch あり） | 内蔵 UI | **対応（Zero-PyTorch + `aiortc` WebRTC）** |
| **Haru-122B NVFP4 最小メモリ目安** | 96 GB Blackwell GPU | 約 20 GB VRAM + 64 GB RAM | 合計 80 GB（VRAM+RAM） | **1GPU: 24–32 GB / 2GPU: 12+12 GB（`--dense-q8`併用）+ 64 GB RAM** |

### 主なエンジン最適化
- **単一 GPU ストリーミング Prefill（`--stream-prefill` / `STRATA_HARU_MAIN_STREAM_PF`）**: ホスト常駐の MoE 層を 16 エキスパート単位のダブルバッファ VRAM ステージング領域（約 170 MiB）へ転送しつつ、GPU の `native_expert_grouped` 実行とオーバーラップさせます。既定ではホスト層を常に RAM アリーナへ常駐させ（SSD 経由の direct-mmap ストリーミングは自動有効化しません）、`T >= 256` のプロンプトで自動有効化されます。空き RAM（`MemAvailable`）の余裕が 4 GiB 未満の場合は OOM 防止のため起動を拒否します（OOM／スワップ覚悟で強制起動する場合のみ `--allow-oom` を指定）。`on` / `=1` で `T >= 32` から強制有効、`off` / `=0` で無効化できます。
- **声の Latent キャッシュ + プロンプトスナップショットキャッシュ**: キャラクターカード変更時も `VibeVoiceCodec` の参照音声エンコード結果をキャッシュして再利用（0 ms）し、KV + Gated DeltaNet 状態全体のスナップショットにより再開始を高速化します。
- **オプションの INT8 KV キャッシュ**: `--kv int8`（または `STRATA_HARU_KV_Q8=1`）で、64 要素ごとに FP16 スケールを持つ対称 INT8 量子化により Attention KV キャッシュ VRAM を約半分（`--context 32768` で `768 MiB → 396 MiB`）に削減できます。わずかな量子化丸め誤差が入るため、精度最優先なら既定の `--kv fp16`、VRAM 節約や長コンテキスト優先なら `--kv int8` を選んでください。
- **省 VRAM な非 LM モジュール（約 2.06 GiB VRAM）**: ネイティブ CUDA 実装の `VibeVoiceCodec`、`MeanFlowHead`、`AudioProjector`、およびストリーム制御トークン行を FP32 のまま高精度保持する行単位 INT8 `lm_head` により、GPU 常駐 MoE 層のための VRAM を最大限に確保します。
- **低遅延 WebRTC + 公式 React WebUI**: 公式 `haru.webrtc`（`aiortc` 20 ms Opus + ジッタバッファ + PLC）および `local` ネットワークプロファイル（再生開始 133.3 ms / キャッチアップ 60 ms）を **`torch` の import ゼロ** でサポートします。

### コンテキスト長と通話時間の目安

Haru は **7.5 フレーム/秒**（`133.33 ms/フレーム`、24 kHz / 3,200 サンプル）で動作します。システムプロンプトと参照音声（通常 約 400〜600 フレーム分）も同じ `--context` 枠を消費します。

| `--context`（フレーム数） | 最大通話時間の目安 | Attention KV VRAM（`--kv fp16` / `--kv int8`） |
| ---: | :--- | :--- |
| `4096` | 約 9 分 | `96 MiB` / `49.5 MiB` |
| `8192` | 約 18 分 | `192 MiB` / `99 MiB` |
| `16384` | 約 36 分 | `384 MiB` / `198 MiB` |
| **`32768`（既定）** | **約 72 分（約 1 時間 12 分）** | **`768 MiB` / `396 MiB`** |
| `65536` | 約 145 分（約 2 時間 25 分） | `1,536 MiB` / `792 MiB` |

## クイックスタート

### 1. 上流 Strata にパッチを当ててビルド

```bash
git clone https://github.com/kuraneko1/Haru-Strata.git
cd Haru-Strata
./scripts/apply_and_build.sh
```

**GPU ツールチェーン要件（1GPU & 2GPU 対応）:**
- **NVIDIA CUDA**:
  - **V100 (`sm_70`)**: CUDA 12.1–12.9（**12.9 推奨**。CUDA 13 では Volta サポートが削除されています）。`CUDACXX=/usr/local/cuda-12.9/bin/nvcc ./scripts/apply_and_build.sh` でビルドしてください。
  - **Turing〜Hopper (`sm_75`..`sm_90`)**: CUDA 12.1+ または CUDA 13.0+。
  - **Blackwell (`sm_120`, RTX 5090 / RTX PRO 6000)**: **CUDA 13.0+**（Blackwell 向け `strata_pf_fp4` FP4 カーネルを有効化し、CUDA 12.8 の長プロンプト不安定性を避けるため強く推奨）。
- **AMD ROCm/HIP**:
  - **RDNA4 (`gfx1200`、例: Radeon RX 9060 XT 16GB × 2)**: ROCm 環境では `./scripts/apply_and_build.sh` が自動検出します（明示指定時は `HARU_BACKEND=hip ROCM_PATH=/opt/rocm HIP_ARCHS=gfx1200 ./scripts/apply_and_build.sh`）。非互換 iGPU（例: `gfx1036`）は自動除外されます。

ビルドオプションの詳細は `./scripts/apply_and_build.sh --help`、手動ビルド手順は [手動ビルドガイド](docs/HARU_STANDALONE.ja.md) を参照してください。

出力物:
- `./Strata/build/strata-haru` — 単体動作する C++20/CUDA オフライン CLI・ベンチマークツール
- `./Strata/build/libstrata_haru_standalone.so` — 公式 Haru React WebUI 向け C ABI 共有ライブラリ

### 2. `Haru-122B-A10B-Preview-GGUF` の選択ダウンロード

本リリースでの公式サポート対象は **`NVFP4` のみ** です（他の量子化形式は将来のリリースで追加される可能性があります）。約 246 GiB の全量 `git clone` は避け、`NVFP4` 関連ファイルのみ取得してください。

```bash
# 公式サポート NVFP4（約 74 GiB）
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "NVFP4/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF
```

### 3. 公式 `higurashi-ai/Haru` React WebUI（Zero PyTorch）

```bash
git clone --branch haru-speech-v0.2.0 https://github.com/higurashi-ai/Haru.git ./Haru
pip install "aiohttp>=3.10,<4" numpy "sphn>=0.2,<0.3" soundfile scipy

# 単一 24–32 GB GPU（V100 32GB / RTX 4090 / RTX 5090）+ 64 GB 以上 RAM
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 --device 0 --peer -1 \
  --lm-head-int8 --network-profile local --webrtc off \
  --host 127.0.0.1 --port 8998

# デュアル GPU（2x RTX 3090 / 4090 / 5090 / V100 — PCIe P2P の有無を問わず動作）
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 --device 0 --peer 1 \
  --lm-head-int8 --network-profile local --webrtc off \
  --host 127.0.0.1 --port 8998

# 大容量 VRAM 単一 GPU（RTX PRO 6000 96GB / H100 / H200 — 全 48 層を単一 CUDA Graph で実行）
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 --device 0 --peer -1 \
  --lm-head-int8 --network-profile local --webrtc off \
  --host 127.0.0.1 --port 8998
```

CPU スレッド数は既定で自動選択されます（物理コア数 − 1。4 コア CPU では WebSocket / Opus 処理用に 1 コア空けるため `--threads 3` の明示指定を推奨します）。`--kv int8` を付けると KV キャッシュ VRAM を約半分に抑えられます。全オプションと既定値は `python3 scripts/run_haru_webui.py --help` で確認できます。

> **Tailscale / リモート / スマホ経由で接続する場合**: 音切れやバッファ欠落を防ぐため、`--network-profile local` ではなく **`--network-profile internet`**（既定値・267 ms バッファ）で起動してください。4 コア CPU では `--threads 3` も併せて指定すると安定します。接続プロファイル（`internet` / `local`）は WebUI 右上の **⚙ 詳細設定** からも切り替えられます。

ブラウザで `http://localhost:8998/` を開き、マイクを許可して参照音声をアップロードまたは録音してください。右上の **⚙ 詳細設定**（**⚙ Advanced settings**）から、次回会話以降のサンプリング設定・話し始めやすさ（`eop_bias`）・接続プロファイルを変更できます。WebRTC を有効にする手順は [手動ビルド・WebRTC ガイド](docs/HARU_STANDALONE.ja.md) を参照してください。

- **参照音声について**: 本リポジトリには参照音声ファイルは同梱していません。ノイズや BGM の少ない **3〜180 秒** の単一話者音声をアップロードまたは録音してください（24 kHz モノラルへ自動変換・無音トリムされます）。同じ声のままキャラ設定だけ変えた場合はキャッシュを再利用するため再エンコード時間 0 ms です。
- **CFG scale（`guidance_scale`）について**: WebUI から再起動なしで調整できます（範囲 `1.0`〜`2.0`、既定 `1.5`）。上げるほど発音が明瞭になり参照音声への忠実度が増し、下げるほど柔らかく自然な抑揚になります。

Python を使わずにオフライン WAV ベンチマークを実行する場合は、`./Strata/build/strata-haru --model-dir ./Haru-122B-A10B-Preview-GGUF --quant NVFP4 --device 0 --peer -1 --lm-head-int8 --out-wav out.wav` を実行します（全オプションは `./Strata/build/strata-haru --help`）。

## ドキュメント・参考資料

- **[詳細フラグ・環境変数リファレンス](docs/CLI_OPTIONS.ja.md)** — WebUI / CLI / ビルドスクリプトの全フラグ（`--kv`、`--dense-q8`、`--max-vram`、`--peer-max-vram`、`--gpu-layers`、`--allow-oom`、`--network-profile` 等）の詳細解説と、12GB×2・Tailscale 向けなどの構成別レシピ。
- **[実機検証済み構成・ベンチマーク一覧](docs/TESTED_CONFIGS.ja.md)** — PCIe Gen3 x8/x8（PHB）環境での 1GPU（32GB / 24GB）・2GPU（32+32GB / 24+24GB / 24+16GB / 12+12GB）全 6 構成の実測データと会話ログ結果。
- **[トラブルシューティング＆会話チューニング](docs/TROUBLESHOOTING.ja.md)** — CUDA/RAM/OOM 対処、Tailscale 音切れ対策、無言時の CFG / 温度 / 相づち / `eop_bias` 調整、録画負荷軽減。
- **[手動ビルド・WebRTC ガイド](docs/HARU_STANDALONE.ja.md)** — 手動 CMake 手順、WebRTC 追加設定、CUDA スモークテスト。
- **[リポジトリ運用・ドキュメント同期ルール（英語）](AGENTS.md)** — EN↔JA 同期・CI チェック・パッチ保守の厳格なルール。

## 利用上の注意・ライセンス

- **音声クローンについて**: `--ref-wav` や WebUI の参照音声アップロードでは、ご自身の声、または明確な許諾を得た音声のみを使用してください。
- **ライセンス**: 本リポジトリは **MIT License**（[`LICENSE`](LICENSE)）で提供されます。上流 Strata（MIT）、Haru / Qwen3.5（Apache-2.0）、VibeVoice（MIT）、およびフロントエンド資産（MIT / BSD-3-Clause）はそれぞれのライセンスに従います。詳細は [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) を参照してください。
