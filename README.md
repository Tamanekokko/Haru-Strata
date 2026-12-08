# Haru-Strata

A clean, **Haru-only patch set** on top of upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.19` / `c6f6427d9`) enabling **100% lossless, zero-PyTorch, pure C++20/CUDA** real-time full-duplex speech inference for [`higurashi-ai/Haru`](https://github.com/higurashi-ai/Haru) (`Haru-122B-A10B-Preview-GGUF`).

> **Unofficial Community Patch**: `Haru-Strata` is an independent project not affiliated with `Niko1221`, `higurashi-ai`, Alibaba Cloud, Microsoft, or Kyutai. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Contents

- `patches/haru-strata.patch` — Unified git patch against `Niko1221/Strata` (`c6f6427d9de9016fd92d13e29740f65625261df7`) adding:
  - `strata-haru`: standalone C++20/CUDA CLI + built-in HTTP/WebSocket server (zero Python/PyTorch)
  - `libstrata_haru_standalone.so`: minimal C ABI shared library for the official Haru React WebUI
  - Native CUDA `VibeVoiceCodec`, `MeanFlowHead`, `AudioProjector`, `TextIOHead`, BPE tokenizer, DRY sampler, prompt snapshot cache, and multi-arch CUDA support (`sm_70`..`sm_120`)
- `scripts/apply_and_build.sh` — Clones upstream Strata at `c6f6427d9`, applies the patch, and builds `strata-haru` + `libstrata_haru_standalone.so`
- `scripts/run_haru_webui.py` — Zero-PyTorch launcher for the official `higurashi-ai/Haru` React WebUI (compatible with upstream `v0.2.0`)
- `docs/HARU_STANDALONE.md` — Architecture, manual build instructions, tuning flags, and troubleshooting

## Quickstart

### 1. Patch and build on top of upstream Strata

```bash
git clone https://github.com/kuraneko1/Haru-Strata.git
cd Haru-Strata
./scripts/apply_and_build.sh
```

This produces:
- `./Strata/build/strata-haru`
- `./Strata/build/libstrata_haru_standalone.so`

### 2. Download `Haru-122B-A10B-Preview-GGUF` (selective download)

Avoid `git clone` (all quantizations total ~246 GiB). Download only the quantization you need via `huggingface-cli` / `hf`:

```bash
# Recommended NVFP4 (~74 GiB)
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "voices/*" "NVFP4/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF

# Or smaller IQ2_S-IQ4_XS (~50 GiB)
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "voices/*" "IQ2_S-IQ4_XS/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF
```

### 3a. Run standalone C++ CLI / built-in WebUI (zero Python, zero PyTorch)

```bash
# Offline speech generation test
./Strata/build/strata-haru \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --quant NVFP4 \
  --device 0 --peer -1 --threads 3 \
  --lm-head-int8 --speak-first --frames 20 \
  --out-wav out.wav

# Built-in HTTP + WebSocket server (binds 127.0.0.1:8998 by default)
./Strata/build/strata-haru \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --quant NVFP4 \
  --device 0 --peer -1 --threads 3 \
  --lm-head-int8 --serve --host 127.0.0.1 --port 8998
```

### 3b. Run with the official `higurashi-ai/Haru` React WebUI (zero PyTorch)

Clone official Haru (`v0.2.0`) and install lightweight audio/web dependencies (no `torch` required):

```bash
git clone --branch v0.2.0 https://github.com/higurashi-ai/Haru.git ./Haru
pip install aiohttp numpy sphn soundfile scipy

python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 \
  --device 0 --peer -1 --threads 3 \
  --lm-head-int8 --host 127.0.0.1 --port 8998
```

## Responsible Use & Licensing

- **Voice Cloning**: When using `--ref-wav` or WebUI voice uploads, only use voices you own or have explicit permission to use.
- **Licenses**: This patch repository is licensed under the **MIT License** ([`LICENSE`](LICENSE)). Upstream Strata (MIT), Haru / Qwen3.5 (Apache-2.0), VibeVoice (MIT), and frontend assets (MIT / BSD-3-Clause) remain under their respective licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
