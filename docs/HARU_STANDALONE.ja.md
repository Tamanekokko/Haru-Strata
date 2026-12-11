# Haru-122B スタンドアロン C++20/CUDA ビルド・運用ガイド

[English](HARU_STANDALONE.md) | 日本語 · [README に戻る](../README.ja.md) · [詳細フラグ解説](CLI_OPTIONS.ja.md) · [実機検証済み構成一覧](TESTED_CONFIGS.ja.md)

`Haru-Strata` は、上流 [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.19` / `c6f6427d9`) にパッチを適用し、`higurashi-ai/Haru-122B-A10B-Preview-GGUF` を PyTorch なしの純 C++20/CUDA で動作させるパッチセットです（**Linux + NVIDIA CUDA 専用**）。

## 手動ビルド手順

`./scripts/apply_and_build.sh`（オプションは `./scripts/apply_and_build.sh --help`）を使わず手動でビルドする場合の手順です。

**CUDA Toolkit 要件（CUDA 専用）:**
- **V100 (`sm_70`)**: CUDA 12.1–12.9（**12.9 推奨**）。ビルド前に `CUDACXX=/usr/local/cuda-12.9/bin/nvcc` を設定してください。CUDA 13 では Volta のコンパイルサポートが削除されています（[NVIDIA CUDA 13 リリースノート](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html)）。
- **Turing〜Hopper (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`)**: CUDA 12.1+ または CUDA 13.0+（CUDA 12.0 は上流 `iq_kernels.cu` のビルドに失敗するため非対応）。
- **Blackwell (`sm_120`, RTX 5090 / RTX PRO 6000)**: **CUDA 13.0+** を強く推奨（`strata_pf_fp4` FP4 カーネルを有効化し、CUDA 12.8 の長プロンプト不安定性を回避するため）。

```bash
git clone --no-checkout https://github.com/Niko1221/Strata.git Strata
git -C Strata checkout c6f6427d9de9016fd92d13e29740f65625261df7
git -C Strata apply --whitespace=nowarn ../patches/haru-strata.patch

# リポジトリルートから設定（`-S Strata/engine -B Strata/build`）
# 70 はお使いの GPU SM に置き換えてください（例: 80=A100, 86=RTX 3090, 89=RTX 4090, 90=H100, 120=RTX 5090/PRO 6000）
cmake -S Strata/engine -B Strata/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70"

cmake --build Strata/build \
  --target strata-haru strata_haru_standalone \
  -j"$(nproc)"
```

出力バイナリ:
- `Strata/build/strata-haru`
- `Strata/build/libstrata_haru_standalone.so`

## モデル重みのダウンロード

本リリースでの公式サポート対象は **`NVFP4` のみ** です（他量子化は将来対応予定）。約 246 GiB の全量取得を避けるため選択ダウンロードを行ってください。

```bash
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "NVFP4/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF
```

想定ディレクトリ構成:
```text
Haru-122B-A10B-Preview-GGUF/
├── config.json
├── codec.safetensors
├── tokenizer.json
└── NVFP4/
    ├── haru-122b-a10b-nvfp4-00001-of-00002.gguf
    ├── haru-122b-a10b-nvfp4-00002-of-00002.gguf
    └── haru-122b-a10b-nvfp4-audio.safetensors
```

## 公式 Haru React WebUI（Zero PyTorch）

```bash
git clone --branch haru-speech-v0.2.0 https://github.com/higurashi-ai/Haru.git ./Haru
pip install "aiohttp>=3.10,<4" numpy "sphn>=0.2,<0.3" soundfile scipy

python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 \
  --device 0 --peer -1 \
  --lm-head-int8 --network-profile local --webrtc off --host 127.0.0.1 --port 8998
```

ブラウザで `http://localhost:8998/` を開き、参照音声をアップロードまたは録音してください（本リポジトリに参照音声は含まれません）。Tailscale やスマホ等の遠隔接続では `--network-profile internet` を使用してください。

WebRTC を使う場合は追加で `pip install aiortc==1.15.0 "av>=14"` を導入し、`--webrtc on`（LAN/localhost）または `--webrtc auto`（TURN 設定時）を指定してください。

`run_haru_webui.py` は軽量なモジュールシムを組み込むことで、`torch` を一切 import せず（`assert "torch" not in sys.modules`）公式 `haru.server` を動作させます。

ホーム画面右上の **⚙ 詳細設定**（**⚙ Advanced settings**）から、Temperature・Top-k・Top-p・Seed・話し始めやすさ（`eop_bias`）・接続プロファイル・会話の録画モードを変更できます。

## 主なオプション一覧

全フラグと環境変数の詳細な解説は **[詳細フラグ解説（`docs/CLI_OPTIONS.ja.md`）](CLI_OPTIONS.ja.md)**、および `python3 scripts/run_haru_webui.py --help` / `./Strata/build/strata-haru --help` を参照してください。

## CUDA スモークテスト

モデルファイルなしで Attention・スナップショット（オプションの INT8 KV キャッシュ含む）の CUDA 経路を検証できます。

```bash
cmake --build Strata/build --target haru_bridge_test -j"$(nproc)"
./Strata/build/haru_bridge_test
```
