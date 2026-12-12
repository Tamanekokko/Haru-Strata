# Haru-Strata

[![CI](https://github.com/kuraneko1/Haru-Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/kuraneko1/Haru-Strata/actions/workflows/ci.yml)
[![Model: Haru-122B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Haru--122B--GGUF-yellow)](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)
![Platform: Linux + NVIDIA CUDA / AMD ROCm](https://img.shields.io/badge/Platform-Linux%20%2B%20CUDA%20%2F%20ROCm-76B900)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

English | [日本語](README.ja.md)

A clean **Haru-only patch set** on top of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.19` / `c6f6427d9`) enabling **zero-PyTorch C++20/CUDA/HIP** real-time full-duplex speech inference for [`higurashi-ai/Haru`](https://github.com/higurashi-ai/Haru) ([`Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)).

> [!NOTE]
> - **Platform**: **Linux + NVIDIA CUDA** (V100 `sm_70` – Blackwell `sm_120`, 1GPU & 2GPU) and **Linux + AMD ROCm/HIP** (verified on 2× Radeon RX 9060 XT 16GB RDNA4 `gfx1200`, native P2P, `NVFP4` officially supported). Windows and macOS are not supported.
> - **Unofficial Community Patch**: Independent project not affiliated with `Niko1221`, `higurashi-ai`, Alibaba Cloud, Microsoft, or Kyutai. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

**Documentation**
- [CLI Flags & Options](docs/CLI_OPTIONS.md) — Full WebUI, CLI, and build flag reference + recipes
- [Verified Hardware & Benchmarks](docs/TESTED_CONFIGS.md) — 7 live-tested 1GPU / 2GPU configs (CUDA 12–32 GB & AMD ROCm 16+16 GB)
- [Troubleshooting & Tuning](docs/TROUBLESHOOTING.md) — CUDA/RAM fixes, Tailscale buffering, silence/CFG/temperature tips
- [Manual Build & WebRTC Guide](docs/HARU_STANDALONE.md) — Manual CMake build and optional WebRTC setup

<p align="center">
  <img src="docs/images/webui-home.png" alt="Haru-Strata running the official Haru React WebUI with zero PyTorch and the top-right Advanced settings panel" width="860">
</p>

## Why Haru-Strata? (Comparison with Official & Community Engines)

| Feature | `vLLM-Omni` (`haru_vllm`) | `haru_llama` (Official) | `speech.cpp` | **`Haru-Strata` (This Repo)** |
| :--- | :--- | :--- | :--- | :--- |
| **Zero PyTorch / Runtime** | No | No (Audio/LM head in PyTorch) | Yes (ggml C++) | **Zero PyTorch (CLI/C ABI: Pure C++20/CUDA/HIP; WebUI: Python)** |
| **Native GPU Kernels + CUDA/HIP Graphs** | Yes | LM only (`llama.cpp`) | No (Vulkan / Metal / CPU) | **Yes (CUDA `sm_70`..`sm_120` & AMD ROCm/HIP RDNA4 `gfx1200`)** |
| **Runs Official GGUF Directly (No Re-conversion)** | No (HF safetensors) | Yes | No (80 GB custom GGUF) | **Yes (`NVFP4` officially supported)** |
| **Single-GPU Hybrid GPU Streaming Prefill** | N/A (Full GPU only) | No (CPU prefill for host layers) | Vulkan hybrid | **Yes (Double-buffered H2D + GPU MoE)** |
| **Non-P2P Dual-GPU Layer-Split** | TP requires NVLink/P2P | No (single GPU) | No | **Yes (Host-staged `cudaMemcpyPeerAsync`)** |
| **Official React WebUI + WebRTC (Zero PyTorch)** | Yes | Yes (with PyTorch) | Built-in UI | **Yes (Zero-PyTorch + `aiortc` WebRTC)** |
| **Minimum Haru-122B NVFP4 Memory** | 96 GB Blackwell GPU | ~20 GB VRAM + 64 GB RAM | 80 GB total (VRAM+RAM) | **24–32 GB (1GPU) or 12+12 GB (2GPU w/ `--dense-q8`) + 64 GB RAM** |

### Key Engine Optimizations
- **Single-GPU Streaming Prefill (`STRATA_HARU_MAIN_STREAM_PF`)**: Streams host-resident MoE layers into double-buffered 16-expert VRAM staging buffers (`~170 MiB`) overlapped with GPU `native_expert_grouped` execution. Auto-enabled for `T >= 256` prompt prefills with RAM-resident host experts (the default; SSD direct-mmap streaming is disabled by default, and startup refuses cleanly if `MemAvailable` lacks 4 GiB OS headroom unless `--allow-oom` is explicitly passed); `=1` forces it on for `T >= 32`, `=0` disables it.
- **Voice Latent Cache + Prompt Snapshot Cache**: Caches encoded `VibeVoiceCodec` reference latents across character-card changes (0 ms re-encode) and snapshots full KV + Gated DeltaNet states for instant repeated starts.
- **Optional INT8 KV cache**: Pass `--kv int8` (or set `STRATA_HARU_KV_Q8=1`) to halve attention KV cache VRAM (`768 MiB → 396 MiB` at `--context 32768`) using per-64-element FP16-scaled INT8 blocks. This introduces a small quantization rounding error; keep the default `--kv fp16` when exact FP16 attention fidelity is preferred, and use `--kv int8` when freeing VRAM for extra GPU layers or longer contexts.
- **Compact Non-LM Footprint (`~2.06 GiB` VRAM)**: Native CUDA `VibeVoiceCodec`, `MeanFlowHead`, `AudioProjector`, and per-row INT8 `lm_head` with exact FP32 stream-token rows leave maximum VRAM for GPU-resident MoE layers.
- **Low-Latency WebRTC + Official React WebUI**: Supports official `haru.webrtc` (`aiortc` 20 ms Opus + jitter buffer + PLC) and `local` network profile (`133.3 ms` playout start / `60 ms` catchup) with **zero `torch` import**.

### Context Length & Conversation Duration

Haru runs at **7.5 frames/s** (`133.33 ms/frame`, 3,200 samples @ 24 kHz). The prompt and reference voice clip (typically ~400–600 frames) share the same `--context` budget as the conversation:

| `--context` (frames) | Max Conversation Time (approx.) | Attention KV VRAM (`--kv fp16` / `--kv int8`) |
| ---: | :--- | :--- |
| `4096` | ~9 min | `96 MiB` / `49.5 MiB` |
| `8192` | ~18 min | `192 MiB` / `99 MiB` |
| `16384` | ~36 min | `384 MiB` / `198 MiB` |
| **`32768` (default)** | **~72 min (~1 h 12 m)** | **`768 MiB` / `396 MiB`** |
| `65536` | ~145 min (~2 h 25 m) | `1,536 MiB` / `792 MiB` |

## Quickstart

### 1. Patch and build on top of upstream Strata

```bash
git clone https://github.com/kuraneko1/Haru-Strata.git
cd Haru-Strata
./scripts/apply_and_build.sh
```

**GPU toolchain requirements (1GPU & 2GPU):**
- **NVIDIA CUDA**:
  - **V100 (`sm_70`)**: CUDA 12.1–12.9 (**12.9 recommended**; CUDA 13 removed Volta support). Pass `CUDACXX=/usr/local/cuda-12.9/bin/nvcc ./scripts/apply_and_build.sh`.
  - **Turing–Hopper (`sm_75`..`sm_90`)**: CUDA 12.1+ or CUDA 13.0+.
  - **Blackwell (`sm_120`, RTX 5090 / RTX PRO 6000)**: **CUDA 13.0+** (strongly recommended to enable `strata_pf_fp4` FP4 kernels and avoid CUDA 12.8 long-prompt instability).
- **AMD ROCm/HIP**:
  - **RDNA4 (`gfx1200`, e.g. 2× Radeon RX 9060 XT 16GB)**: Auto-detected by `./scripts/apply_and_build.sh` when ROCm is present (or force with `HARU_BACKEND=hip ROCM_PATH=/opt/rocm HIP_ARCHS=gfx1200 ./scripts/apply_and_build.sh`). Incompatible iGPUs (e.g. `gfx1036`) are automatically filtered out.

Run `./scripts/apply_and_build.sh --help` for build options, or see the [Build guide](docs/HARU_STANDALONE.md).

Outputs:
- `./Strata/build/strata-haru` — Standalone C++20/CUDA offline CLI & benchmark tool
- `./Strata/build/libstrata_haru_standalone.so` — C ABI shared library for the official Haru React WebUI

### 2. Download `Haru-122B-A10B-Preview-GGUF` (selective download)

This release officially supports **`NVFP4`** only (additional quantizations may be added in future releases). Avoid full `git clone` (~246 GiB) and download only the `NVFP4` files:

```bash
# Official NVFP4 (~74 GiB)
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "NVFP4/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF
```

### 3. Official `higurashi-ai/Haru` React WebUI (Zero PyTorch)

```bash
git clone --branch haru-speech-v0.2.0 https://github.com/higurashi-ai/Haru.git ./Haru
pip install "aiohttp>=3.10,<4" numpy "sphn>=0.2,<0.3" soundfile scipy

# Single 24-32 GB GPU (V100 32GB / RTX 4090 / RTX 5090) + 64 GB+ RAM
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 --device 0 --peer -1 \
  --lm-head-int8 --network-profile local --webrtc off \
  --host 127.0.0.1 --port 8998

# Dual GPU (2x RTX 3090 / 4090 / 5090 / V100 — works with OR without PCIe P2P)
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 --device 0 --peer 1 \
  --lm-head-int8 --network-profile local --webrtc off \
  --host 127.0.0.1 --port 8998

# High-VRAM Single GPU (RTX PRO 6000 96GB / H100 / H200 — all 48 layers in single CUDA Graph)
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --lib ./Strata/build/libstrata_haru_standalone.so \
  --quant NVFP4 --device 0 --peer -1 \
  --lm-head-int8 --network-profile local --webrtc off \
  --host 127.0.0.1 --port 8998
```

CPU thread count is auto-selected by default (physical cores − 1; e.g. pass `--threads 3` explicitly on a 4-core CPU so 1 core remains free for WebSocket/Opus I/O). Add `--kv int8` to halve attention KV cache VRAM. Run `python3 scripts/run_haru_webui.py --help` to list all options and defaults.

> **Tailscale / Remote / Mobile access**: Use **`--network-profile internet`** (the default; thicker 267 ms playout buffer) instead of `--network-profile local` to prevent audio dropouts over higher-jitter links. On 4-core CPUs, also pass `--threads 3`. You can also switch the browser's network profile (`internet` / `local`) from **⚙ Advanced settings** (**⚙ 詳細設定**) in the top-right corner of the WebUI.

Open `http://localhost:8998/`, grant microphone access, and upload or record a reference voice. Use **⚙ Advanced settings** (**⚙ 詳細設定**, top-right) to change sampling, speech onset bias, and network buffering profile for new conversations. [WebUI and optional WebRTC setup](docs/HARU_STANDALONE.md#official-haru-react-webui-zero-pytorch)

- **Reference voice**: No reference audio is bundled in this repository; upload or record a **3–180 s** clip of clean single-speaker speech (automatically trimmed and resampled to 24 kHz mono). Changing the character card while keeping the same voice reuses the cached voice latents (0 ms re-encode).
- **CFG scale (`guidance_scale`)**: Adjustable directly in the WebUI (`1.0`–`2.0`, default `1.5`, no server restart required). Higher values sharpen pronunciation and adhere more closely to the reference voice; lower values sound softer and more relaxed.

For offline WAV benchmarking without Python, run `./Strata/build/strata-haru --model-dir ./Haru-122B-A10B-Preview-GGUF --quant NVFP4 --device 0 --peer -1 --lm-head-int8 --out-wav out.wav` (`./Strata/build/strata-haru --help` lists all options).

## Documentation & Reference

- **[CLI Flags & Environment Options](docs/CLI_OPTIONS.md)** — Full explanation of every WebUI, CLI, and build flag (`--kv`, `--dense-q8`, `--max-vram`, `--peer-max-vram`, `--gpu-layers`, `--allow-oom`, `--network-profile`, etc.) and configuration recipes (including 2× 12 GB GPUs and Tailscale).
- **[Verified Hardware & Live-Call Benchmarks](docs/TESTED_CONFIGS.md)** — Real-hardware measurements across 6 verified 1GPU / 2GPU setups (PCIe Gen3 x8/x8, 32 GB, 24 GB, 24+16 GB, and 12+12 GB).
- **[Troubleshooting & Conversation Tuning](docs/TROUBLESHOOTING.md)** — Build/RAM/OOM fixes, Tailscale dropout prevention, CFG/temperature/`eop_bias` tuning, and browser recording tips.
- **[Manual Build & WebRTC Guide](docs/HARU_STANDALONE.md)** — Manual CMake commands, optional WebRTC setup, and CUDA smoke tests.
- **[Repository Maintenance Rules](AGENTS.md)** — Strict EN↔JA documentation sync and CI hygiene rules.

## Responsible Use & Licensing

- **Voice Cloning**: When using `--ref-wav` or WebUI voice uploads, only use voices you own or have explicit permission to use.
- **Licenses**: Licensed under the **MIT License** ([`LICENSE`](LICENSE)). Upstream Strata (MIT), Haru / Qwen3.5 (Apache-2.0), VibeVoice (MIT), and frontend assets (MIT / BSD-3-Clause) remain under their respective licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
