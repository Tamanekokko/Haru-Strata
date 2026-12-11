# Haru-122B Standalone C++20/CUDA Guide

English | [日本語](HARU_STANDALONE.ja.md) · [Back to README](../README.md) · [CLI Options Reference](CLI_OPTIONS.md) · [Tested Configs](TESTED_CONFIGS.md)

`Haru-Strata` patches upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.19` / `c6f6427d9`) to run `higurashi-ai/Haru-122B-A10B-Preview-GGUF` in pure C++20/CUDA without PyTorch (**Linux + NVIDIA CUDA only**).

## Manual Build Instructions

If you prefer applying the patch manually instead of running `./scripts/apply_and_build.sh` (see `./scripts/apply_and_build.sh --help`):

**CUDA toolkit requirements (CUDA only):**
- **V100 (`sm_70`)**: CUDA 12.1–12.9 (**12.9 recommended**). Set `CUDACXX=/usr/local/cuda-12.9/bin/nvcc` before configuring CMake or running the build script. CUDA 13 removed Volta compilation support ([NVIDIA CUDA 13 release notes](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html)).
- **Turing–Hopper (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`)**: CUDA 12.1+ or CUDA 13.0+ (CUDA 12.0 is not supported because upstream `iq_kernels.cu` fails to compile).
- **Blackwell (`sm_120`, RTX 5090 / RTX PRO 6000)**: **CUDA 13.0+** is strongly recommended to enable Blackwell FP4 kernels (`strata_pf_fp4`) and avoid CUDA 12.8 long-prompt instability.

```bash
git clone --no-checkout https://github.com/Niko1221/Strata.git Strata
git -C Strata checkout c6f6427d9de9016fd92d13e29740f65625261df7
git -C Strata apply --whitespace=nowarn ../patches/haru-strata.patch

# Configure from repo root (`-S Strata/engine -B Strata/build`)
# Replace 70 with your GPU SM (e.g. 80=A100, 86=RTX 3090, 89=RTX 4090, 90=H100, 120=RTX 5090/PRO 6000)
cmake -S Strata/engine -B Strata/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70"

cmake --build Strata/build \
  --target strata-haru strata_haru_standalone \
  -j"$(nproc)"
```

Output binaries:
- `Strata/build/strata-haru`
- `Strata/build/libstrata_haru_standalone.so`

## Downloading Model Weights

This release officially supports **`NVFP4`** only (additional quantizations may be added in future releases). Use selective download so you do not pull all ~246 GiB of quantization variants:

```bash
hf download higurashi-ai/Haru-122B-A10B-Preview-GGUF \
  --include "*.json" "*.safetensors" "NVFP4/*" \
  --local-dir ./Haru-122B-A10B-Preview-GGUF
```

Expected directory layout:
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

## Official Haru React WebUI (Zero PyTorch)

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

Open `http://localhost:8998/` and upload or record a reference voice. The source distribution contains no reference audio. For optional WebRTC support, install `aiortc==1.15.0` and `av>=14`, then choose a WebRTC mode from the options below.

`run_haru_webui.py` installs lightweight module shims so `haru.server` runs without importing `torch` (`assert "torch" not in sys.modules`).

Open **Advanced settings** (**詳細設定**) in the WebUI to adjust temperature, top-k, top-p, seed, and speech onset bias. The browser saves the settings for new conversations. **Use startup defaults** resets them to the server's startup values. Rebuild the standalone library to use speech onset bias with an older installation.

## Key CLI & Environment Options

Run `python3 scripts/run_haru_webui.py --help` or `./Strata/build/strata-haru --help` to view all options and defaults.

| Option / Env | Default (`strata-haru` / `run_haru_webui.py`) | Description |
| :--- | :--- | :--- |
| `--quant NAME` | `NVFP4` | Quantization folder under `--model-dir` (`NVFP4` is the officially supported quant in this release) |
| `--device N` | `-1` (auto) / `0` | Primary CUDA GPU index |
| `--peer N` | `-2` (auto 2GPU) / `-1` (single GPU) | Peer CUDA GPU index: `-2` auto-selects a second GPU (P2P preferred, non-P2P host-staged fallback), `-1` disables peer GPU, `>=0` explicit peer |
| `--threads N` | `0` (auto) | Total CPU threads for host-resident MoE layers (0 = physical cores − 1; e.g. `3` on 4-core CPUs) |
| `--context N` | `32768` | Maximum context length in frames |
| `--kv fp16\|int8` / `STRATA_HARU_KV_Q8=1` | `fp16` | Store attention K and V in FP16 (default) or INT8 with one FP16 scale per 64 values (~half KV VRAM) |
| `--dense-q8 [off\|all\|safe\|shexp]` / `STRATA_Q36_DENSE_Q8` | `off` | Quantize LM dense matrices to Q8_0 on load (saves ~4.0 GiB VRAM; required for 12 GB primary GPUs) |
| `--lm-head-int8` | off / on (`--no-lm-head-int8` disables) | Per-row INT8 `lm_head` with exact FP32 stream token rows (saves ~0.7 GiB VRAM) |
| `--host-mmap off\|on` / `STRATA_HOST_MMAP=0/1` | `off` (RAM arena) | Host experts always live in an anonymous RAM arena by default (SSD direct-mmap streaming is disabled by default). If `MemAvailable` leaves < 4 GiB OS headroom, startup fails cleanly. |
| `--allow-oom` / `STRATA_ALLOW_OOM=1` | off | **DANGEROUS**: bypass the 4 GiB host RAM headroom pre-flight check and attempt to start anyway (may trigger OS OOM-killer or severe swap). |
| `--stream-prefill auto\|on\|off` / `STRATA_HARU_MAIN_STREAM_PF=0/1` | `auto` | Single-GPU streaming prefill of host MoE layers (`auto`: `T >= 256` with RAM-arena experts; `on`/`1` forces on, `off`/`0` disables) |
| `--temperature N` | N/A / `0.7` | Text sampling temperature. Use `0` to pick the most likely token. |
| `--top-k N` | N/A / `25` | Cap the number of text token candidates. Use `0` to include all candidates. |
| `--top-p N` | N/A / `1.0` | Keep the smallest set of candidates that reaches this cumulative probability. Set a value above `0` and up to `1`. |
| `--seed N` | `42` / random | Fix the sampling seed for each conversation. |
| `--eop-bias N` | N/A / `0` | Adjust the likelihood of Haru starting to speak during a pause. Positive values encourage speech and negative values encourage waiting. Range: `-5` to `5`. |
| `--webrtc` | N/A / `auto` | `run_haru_webui.py` WebRTC mode: `on` for local/LAN without TURN, `auto` when TURN is configured, `off` to disable |
| `--max-vram G` / `STRATA_HARU_MAX_VRAM_GIB=G` | auto | Cap total VRAM used on the primary GPU in GiB (useful when sharing a GPU with other workloads) |
| `--peer-max-vram G` / `STRATA_HARU_PEER_MAX_VRAM_GIB=G` | auto | Cap total VRAM used on the peer GPU in GiB |
| `--gpu-layers N` / `STRATA_HARU_GPU_LAYERS=N` | auto | Cap total number of MoE layers placed on GPU(s); remaining layers stay in the host RAM arena |
| `HARU_NO_PROMPT_CACHE=1` | `0` | Disable prompt KV/GDN snapshot caching |

## CUDA Smoke Test

Build and run the synthetic test on a CUDA GPU to check the attention and snapshot paths, including the optional INT8 KV cache. It runs without the Haru model files.

```bash
cmake --build Strata/build --target haru_bridge_test -j"$(nproc)"
./Strata/build/haru_bridge_test
```
