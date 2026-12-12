# Haru-Strata (AMD ROCm/HIP Fork)

[![CI](https://github.com/Tamanekokko/Haru-Strata/actions/workflows/ci.yml/badge.svg)](https://github.com/Tamanekokko/Haru-Strata/actions/workflows/ci.yml)
[![Model: Haru-122B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Haru--122B--GGUF-yellow)](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)
![Platform: Linux + AMD ROCm/HIP & NVIDIA CUDA](https://img.shields.io/badge/Platform-Linux%20%2B%20AMD%20ROCm%20%2F%20CUDA-ED1C24)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

English | [日本語](README.ja.md)

**AMD ROCm/HIP (RDNA4 / `gfx1200`) port and hardware-level optimization fork** of [`kuraneko1/Haru-Strata`](https://github.com/kuraneko1/Haru-Strata), running [`higurashi-ai/Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF) (`NVFP4`) as a **zero-PyTorch**, real-time full-duplex Japanese voice engine on consumer AMD GPUs — while preserving full upstream NVIDIA CUDA (`sm_70`–`sm_120`) compatibility.

Built as a clean patch set (`patches/haru-strata.patch`) on top of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.19` / `c6f6427d9`).

> [!NOTE]
> - **Supported Platforms**:
>   - **Linux + AMD ROCm/HIP** (verified end-to-end on dual **Radeon RX 9060 XT 16GB**, `gfx1200` RDNA4, P2P enabled + Ryzen 5 7600 AVX-512 + 60 GiB DDR5)
>   - **Linux + NVIDIA CUDA** (`sm_70` V100 through `sm_120` Blackwell, 1GPU & 2GPU — upstream support preserved)
> - **Quantization**: Official `NVFP4` GGUF (`Haru-122B-A10B-Preview-GGUF`, ~74 GiB) loaded directly with zero conversion.
> - **Unofficial Fork**: Independent community fork not affiliated with `kuraneko1`, `Niko1221`, `higurashi-ai`, Alibaba Cloud, Microsoft, or Kyutai. See [`LICENSE`](LICENSE).

**Documentation**
- [CLI Flags & Options](docs/CLI_OPTIONS.md) — Full WebUI, CLI, and build flag reference + ready-to-run recipes
- [Verified Hardware & Benchmarks](docs/TESTED_CONFIGS.md) — 7 live-tested 1GPU / 2GPU configs (AMD ROCm 16+16 GB & CUDA 12–32 GB)
- [Troubleshooting & Tuning](docs/TROUBLESHOOTING.md) — GPU/RAM fixes, Tailscale buffering, silence/CFG/temperature tuning
- [Manual Build & WebRTC Guide](docs/HARU_STANDALONE.md) — Manual CMake build and optional WebRTC setup

<p align="center">
  <img src="docs/images/webui-home.png" alt="Haru-Strata running the official Haru React WebUI with zero PyTorch" width="860">
</p>

---

## What This Fork Adds Over Upstream

Upstream `kuraneko1/Haru-Strata` targets NVIDIA CUDA only. This fork brings full AMD ROCm/HIP support and RDNA4 + Zen 4 kernel-level tuning without breaking CUDA builds:

### 1. AMD ROCm/HIP Porting & Multi-GPU Safety
- **HIP build & compatibility shims**: Unblocked `bf16_to_f16` / `f32_to_f16_clamped_kernel` / `dequant_or_cast_f16` under `__HIPCC__`, added missing cuBLAS/CUDA enum aliases in `engine/include/strata/hip_compat/`, and fixed `strata_haru_core` include visibility.
- **Discrete-GPU filtering & arch detection**: Automatically filters out incompatible integrated GPUs (e.g., Ryzen iGPU `gfx1036`, `integrated=1`) via `STRATA_HIP_ARCHS` during peer selection, and fixes `sm_version()` checks that otherwise misidentify RDNA4 (`12.0`) as NVIDIA Blackwell (`sm_120`).
- **Auto-detecting build & Zero-PyTorch loader**:
  - `./scripts/apply_and_build.sh` auto-detects `HARU_BACKEND=hip|cuda`, `ROCM_PATH`, and `HIP_ARCHS`, and bakes `CMAKE_BUILD_RPATH` so binaries never accidentally bind stale distro ROCm libraries.
  - `scripts/run_haru_webui.py` detects HIP shared libraries and preloads ROCm `.so` files (`RTLD_GLOBAL`) *before* `ctypes.CDLL`, preventing `/usr/lib` distro-ROCm vs. user-ROCm mixing even when `LD_LIBRARY_PATH` is unset.

### 2. RDNA4 (`gfx1200`) & Zen 4 AVX-512 Kernel Optimizations
Every optimization below was A/B benchmarked on real hardware and parity-verified (`max_diff=0` or bit-compatible):

| Target Kernel / Module | Optimization | Measured Impact (Dual RX 9060 XT + Ryzen 5 7600) |
| :--- | :--- | :--- |
| **`k_lm_head_i8_gemv`** (`audio_head.cu`) | Expanded 4 rows/block (scalar LDS) → **32 rows/block** (8 warps × 4 rows, `float4` LDS sharing + 128-bit weight loads, FP32 activations preserved) | `post` latency **`12.63 ms → 4.97–5.20 ms`** (~**2.4×**, ~270 GB/s VRAM ceiling) |
| **`k_vc_i8_gemm_f16` / `k_mf_i8_gemm_f16`** (`vibevoice_codec.cu`, `audio_head.cu`) | Expanded 4 rows/block → **16 rows/block** (8 warps × 2 rows, 4× less activation quantization) | `enc` `3.84 → 3.47 ms`, `dec` `3.66 → 3.29 ms` (`max_diff = 0.0`) |
| **`k_gemv_q8_0_f32_v4`** (`q36_engine.cu`) | Wave32 2-row/warp, 4 Q8_0 blocks/iter, 4B coalesced loads + `float4` activation reuse | 3072×3072 dense GEMV **`161.0 → 241.8 GB/s`** (**1.50×**) |
| **`iq_kernels.cu`** (`get_int_b2`, `get_int_from_table_16`) | Unaligned 4B `__builtin_memcpy` + `__builtin_amdgcn_perm` enabled across `__HIPCC__` | Reduced RDNA4 NVFP4 dequant memory instructions |
| **`nvfp4_avx512.cpp`** (`row_dot_quad_t1`, `codes64`) | 4-row simultaneous `NT==1` kernel + single-instruction `_mm512_permutexvar_epi64` (`vpermq`) | CPU MoE **`50.8 → 61.0 GB/s`** (DDR5-5200 ceiling on 6 physical cores) |

---

## Dual RX 9060 XT 16GB (`gfx1200`) Real-Hardware Benchmarks

Haru runs at **7.5 Hz** (`133.33 ms/frame` real-time budget, `RTF < 1.0`). Measured on **2× AMD Radeon RX 9060 XT 16GB** (`gfx1200`, PCIe Gen5 x16 P2P) + **Ryzen 5 7600** (6C/12T AVX-512) + **60 GiB DDR5** with `Haru-122B-A10B-Preview-GGUF` (`NVFP4`, `--dense-q8 --kv int8 --lm-head-int8 --context 32768 --threads 6`):

| Profile | Layer Split (GPU0 / GPU1 / RAM) | Steady-State Latency | RTF | Breakdown (`enc / lm / post / dec`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Initial HIP port (before tuning) | `4 / 12 / 32` | `70.25 ms/frame` | `0.527` | `3.84 / 50.11 / 12.63 / 3.66` | Baseline after ROCm port |
| **WebUI / Live Call Recommended** (`--reserve-gib 0.5 --host-topk 8`) | **`4 / 12 / 32`** | **`62.46 ms/frame`** (CLI)<br>**`64.61 ms/frame`** (WS burst) | **`0.468`**<br>**`0.485`** | `3.47 / 50.72 / 4.97 / 3.30` | **Live WS voice call PASS** (11.2 s ref-audio, 3.27 s initial / **24 ms** cached reconnect, GPU0 `14.9 GiB`, GPU1 `15.6 GiB`, RAM `45 GiB`) |
| Offline CLI, tight VRAM (`--reserve-gib 0.3 --host-topk 8`) | `5 / 12 / 31` | **`62.09 ms/frame`** | **`0.466`** | `3.47 / 50.15 / 5.17 / 3.30` | No-reference CLI only (see note below) |
| Offline CLI, fast mode (`--reserve-gib 0.3 --host-topk 6`) | `5 / 12 / 31` | **`56.71 ms/frame`** | **`0.425`** | `3.47 / 44.69 / 5.24 / 3.31` | Top-6 host experts for max speed |

> [!IMPORTANT]
> **Always use `--reserve-gib 0.5` (the default) for WebUI live voice calls on 16 GB GPUs.**
> Uploading a reference voice clip triggers `VibeVoiceCodec::encode_clip_host` (~176 MiB dynamic workspace on GPU 0). At `--reserve-gib 0.3`, GPU 0 maps a 5th expert layer leaving too little headroom for the codec workspace + hipBLASLt module load, causing `hipModuleLoad failed / cublas status 6`. `--reserve-gib 0.5` keeps ~1.0 GiB free on GPU 0 at only `0.37 ms/frame` difference.

See [Verified Hardware & Benchmarks](docs/TESTED_CONFIGS.md) for the full 7-configuration matrix (including 6 NVIDIA CUDA setups).

---

## Quick Start (AMD ROCm/HIP & NVIDIA CUDA)

### 1. Clone and Build

```bash
git clone https://github.com/Tamanekokko/Haru-Strata.git
cd Haru-Strata

# Auto-detects AMD ROCm/HIP (e.g. gfx1200) or NVIDIA CUDA
./scripts/apply_and_build.sh
```

Explicit backend overrides when needed:

```bash
# AMD ROCm/HIP (example: user-local ROCm + RX 9060 XT gfx1200)
HARU_BACKEND=hip ROCM_PATH=$HOME/rocm-10.1.0/install HIP_ARCHS=gfx1200 ./scripts/apply_and_build.sh

# NVIDIA CUDA (example: V100 sm_70 requires CUDA 12.1–12.9; Blackwell sm_120 recommends CUDA 13.0+)
HARU_BACKEND=cuda CUDACXX=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70 ./scripts/apply_and_build.sh
```

Build outputs:
- Offline CLI: `Strata/build/strata-haru`
- Zero-PyTorch C ABI shared library: `Strata/build/libstrata_haru_standalone.so`

### 2. Download the Official Model (`NVFP4`, ~74 GiB)

Download the `NVFP4` shards and audio safetensors from [`higurashi-ai/Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF) into e.g. `./Haru-122B-A10B-Preview-GGUF`:
- `NVFP4/Haru-122B-A10B-Preview-NVFP4-00001-of-00002.gguf`
- `NVFP4/Haru-122B-A10B-Preview-NVFP4-00002-of-00002.gguf`
- `NVFP4/Haru-122B-A10B-Preview-NVFP4-audio.safetensors`

### 3. Run Offline CLI Test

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

### 4. Launch the Official React WebUI (Zero PyTorch)

Clone the official [`higurashi-ai/Haru`](https://github.com/higurashi-ai/Haru) repository for the web frontend and install only lightweight Python deps (no `torch` required):

```bash
git clone --depth 1 https://github.com/higurashi-ai/Haru.git ./Haru
python3 -m venv .venv-webui
.venv-webui/bin/pip install "aiohttp>=3.10,<4" "numpy>=1.26" "sphn>=0.2,<0.3" "soundfile>=0.13" "scipy>=1.13"

# AMD 2GPU 16 GB + 16 GB (e.g. 2× RX 9060 XT) + 60 GB DDR5
.venv-webui/bin/python scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF \
  --haru-pkg ./Haru/haru \
  --device 0 --peer 1 \
  --dense-q8 --kv int8 --lm-head-int8 \
  --reserve-gib 0.5 --threads 6 \
  --network-profile local --webrtc off \
  --host 0.0.0.0 --port 8998
```

Then open `http://<host>:8998` in a browser (for remote access over Tailscale / HTTPS with microphone permissions, see [CLI Flags & Options](docs/CLI_OPTIONS.md) and [Troubleshooting & Tuning](docs/TROUBLESHOOTING.md)).

---

## Core Engine Capabilities (Inherited + Extended)

- **Zero PyTorch runtime**: Pure C++20 + HIP/CUDA (`VibeVoiceCodec`, `MeanFlowHead`, `AudioProjector`, `TextIOHead` in ~2.06 GiB VRAM; MoE LM via Strata Qwen3.6 engine).
- **Voice Latent Cache + Prompt Snapshot Cache**: Re-using a reference voice skips `VibeVoiceCodec` encoding (0 ms); reconnecting with the same card + voice restores KV + Gated DeltaNet state in ~24 ms.
- **INT8 KV Cache & Q8 Dense Weights**: `--kv int8` cuts 32K-context KV cache from 1.5 GiB to 396 MiB; `--dense-q8` halves dense weight VRAM (8.51 → 4.52 GiB) with fast Wave32 Q8_0 GEMV.
- **Flexible Context Budgets**: Default `--context 32768` (~72 min call, 396 MiB INT8 KV), scalable from `4096` (~9 min) to `65536` (~145 min).

---

## Repository Layout

- `patches/haru-strata.patch` — Clean diff against upstream `Niko1221/Strata` (`c6f6427d9`) containing the Haru engine, AMD ROCm/HIP port, and RDNA4 / Zen 4 optimizations.
- `scripts/apply_and_build.sh` — One-shot clone, patch, and HIP/CUDA CMake build script.
- `scripts/run_haru_webui.py` — Zero-PyTorch launcher bridging the official Haru React WebUI to `libstrata_haru_standalone.so` via C ABI.
- `scripts/haru_sampling_ui.py` — Optional WebUI `⚙ Advanced settings` sampling panel injector.
- `docs/` — Bilingual (EN / JA) CLI reference, verified hardware benchmarks, troubleshooting, and standalone/WebRTC guide.

## Credits & License

- Forked from [`kuraneko1/Haru-Strata`](https://github.com/kuraneko1/Haru-Strata)
- Upstream inference engine: [`Niko1221/Strata`](https://github.com/Niko1221/Strata)
- Official Haru model & WebUI: [`higurashi-ai/Haru`](https://github.com/higurashi-ai/Haru) / [`Haru-122B-A10B-Preview-GGUF`](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF)
- Released under the [MIT License](LICENSE).
