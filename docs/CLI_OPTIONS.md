# Haru-Strata CLI Flags & Environment Options Reference

English | [日本語](CLI_OPTIONS.ja.md) | [Back to README](../README.md) | [Tested Configs](TESTED_CONFIGS.md)

Complete reference for all command-line flags, browser settings, and environment variables across `scripts/run_haru_webui.py` (Official React WebUI), `strata-haru` (offline CLI), and `scripts/apply_and_build.sh` (build script).

Every command also supports `--help` (`-h`) directly from the terminal without requiring third-party packages.

---

## 1. WebUI Launcher (`scripts/run_haru_webui.py`)

### Model & Paths

| Flag | Default | Env | Description |
| :--- | :--- | :--- | :--- |
| `--model-dir DIR` | *(required)* | `HARU_MODEL_DIR` | Directory containing `config.json`, `codec.safetensors`, `tokenizer.json`, and `<quant>/`. |
| `--quant NAME` | `NVFP4` | — | Quantization directory under `--model-dir`. **`NVFP4` is the only officially supported quant in this release.** |
| `--lib PATH` | auto (`./Strata/build/libstrata_haru_standalone.so`) | `STRATA_HARU_LIB` | Path to `libstrata_haru_standalone.so`. |
| `--haru-pkg DIR` | `""` | `HARU_PKG_DIR` | Path to official `higurashi-ai/Haru` Python package root (e.g. `./Haru/haru`, added to `sys.path`). |

### Strata Engine (CUDA / Multi-GPU / CPU Offload)

| Flag | Default | Env | Description |
| :--- | :--- | :--- | :--- |
| `--device N` | `0` (`-1` in `strata-haru`) | — | Primary CUDA GPU index (`-1` selects the GPU with the most free VRAM). Holds Non-LM modules, LM dense weights, KV/GDN cache, and the first MoE layers. |
| `--peer N` | `-1` (`-2` in `strata-haru`) | — | Peer CUDA GPU index for layer-split 2GPU: `-1` single GPU, `-2` auto-select second GPU (P2P preferred, automatic host-staged `cudaMemcpyPeerAsync` fallback when P2P is unavailable), `>=0` explicit peer GPU. |
| `--threads N` | `0` (auto) | — | CPU worker threads for host-resident MoE layers. `0` auto-selects physical cores − 1. On 4-core CPUs, explicitly passing `--threads 3` keeps 1 core free for WebSocket/Opus I/O. |
| `--context N` | `32768` | — | Context capacity in frames at **7.5 Hz** (`133.33 ms/frame`). `32768` ≈ **72 min** (`768 MiB` FP16 KV / `396 MiB` INT8 KV). Minimum `64`. |
| `--kv {fp16,int8}` | `fp16` | `STRATA_HARU_KV_Q8` | Attention KV cache format. `int8` uses per-64-element FP16-scaled symmetric INT8 blocks to roughly halve KV VRAM with minor quantization rounding error. |
| `--dense-q8 [off\|all\|safe\|shexp\|q5]` | `off` | `STRATA_Q36_DENSE_Q8` | Quantize LM dense matrices on load (`--dense-q8` alone = `all`). `all` (Q8_0) saves **~4.0 GiB VRAM** (`8.51 → 4.52 GiB`, 100% lossless); `q5` (Q5_0) saves an extra ~1.3 GiB to fit +1 MoE layer on 16 GB GPUs while preserving Japanese quality. |
| `--dense-q5` | off | `STRATA_Q36_DENSE_Q8=q5` | Shorthand for `--dense-q8 q5` (Q5_0 dense quantization, recommended for 1× 16 GB RX 9060 XT + 60 GiB RAM). |
| `--lazy-embed` / `--no-lazy-embed` | auto (on for 1GPU) | `STRATA_HARU_LAZY_EMBED` | Stream token embedding rows on demand from GGUF instead of holding a `1.42 GiB` FP16 table in anonymous RAM (bit-identical). Auto-enabled on single-GPU setups to maximize host page-cache headroom. |
| `--lm-head-int8` / `--no-lm-head-int8` | on (WebUI) / off (CLI) | — | Per-row INT8 `lm_head` with exact FP32 stream-control token rows. Saves **~0.71 GiB VRAM**. Recommended ON for 12–32 GB GPUs. |
| `--host-topk N` | `0` (WebUI) / `8` (CLI) | `STRATA_HOST_TOPK` | Active experts per token on host-only MoE layers (`0..8` in WebUI where `0` = full `8`; `1..8` in `strata-haru`). Prefill and the last 4 layers always keep `K=8`. Setting `6` cuts host memory bandwidth by ~22.5% on slower CPUs. |
| `--reserve-gib G` | `0.5` | — | VRAM kept free on the primary (and peer) GPU for runtime workspaces/staging buffers. |
| `--max-vram G` | auto (full free) | `STRATA_HARU_MAX_VRAM_GIB` | Cap total VRAM used on the primary GPU in GiB. Useful when sharing a GPU with other workloads or reproducing smaller-VRAM cards. |
| `--peer-max-vram G` | auto (full free) | `STRATA_HARU_PEER_MAX_VRAM_GIB` | Cap total VRAM used on the peer GPU in GiB. |
| `--gpu-layers N` | auto | `STRATA_HARU_GPU_LAYERS` | Cap the total number of MoE layers placed across GPU(s); remaining layers stay in the host RAM arena. |
| `--host-mmap {off,on}` | `off` (RAM arena) | `STRATA_HOST_MMAP` | Host expert storage. **`off` (RAM arena) is always used by default** — SSD `direct-mmap` streaming is never auto-enabled because page-cache eviction causes severe NVMe thrashing. Startup refuses cleanly if `MemAvailable` leaves < 4 GiB OS headroom. |
| `--allow-oom` | off | `STRATA_ALLOW_OOM=1` | **DANGEROUS**: bypass the 4 GiB host RAM pre-flight safety check and attempt allocation anyway (may trigger OS OOM-killer or heavy swap). |
| `--stream-prefill {auto,on,off}` | `auto` | `STRATA_HARU_MAIN_STREAM_PF` | Single-GPU double-buffered streaming prefill (`~170 MiB` VRAM staging). `auto` engages for `T >= 256` with RAM-arena experts; `on` forces from `T >= 32`; `off` uses CPU sparse prefill. |

### Sampling Defaults (for New Conversations; Editable in WebUI)

| Flag | Default | Range | Description |
| :--- | :--- | :--- | :--- |
| `--temperature N` | `0.7` | `>= 0` | Text sampling temperature (`0` selects the most likely token). |
| `--top-k N` | `25` | `0..2147483647` | Maximum candidate text tokens per frame (`0` includes all tokens). |
| `--top-p N` | `1.0` | `(0, 1]` | Nucleus sampling cumulative probability cutoff. |
| `--seed N` | random | `0..2^63-1` | Fixed sampling seed for reproducible conversations. |
| `--eop-bias N` | `0` | `-5..5` | Speech onset bias (added to the end-of-padding token logit). Positive encourages Haru to start speaking during pauses; negative encourages waiting. |

### Server & Transport

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host ADDR` | `127.0.0.1` | Bind address (`0.0.0.0` listens on all interfaces). |
| `--port N` | `8998` | HTTP/WebSocket port. |
| `--language CODE` | `ja` | Default UI language preselected on first visit (`ja`, `en`, `zh`, `ko`, `es`, `fr`, `de`, `pt`, `ru`). |
| `--time-limit SEC` | `7200` | Maximum conversation length in seconds. |
| `--network-profile {internet,local}` | `internet` | Client/server buffering profile. Use **`internet`** (267 ms start / 233 ms catchup / 2 mic frames per page) for **Tailscale, mobile, or remote connections** to avoid audio dropouts. Use **`local`** (133 ms / 60 ms / 1 frame) for same-machine `localhost` or low-jitter LAN. |
| `--webrtc {auto,on,off}` | `auto` | WebRTC Opus transport (`aiortc` + `av` required). `auto` enables when TURN is configured, `on` enables over LAN/localhost without TURN, `off` forces WebSocket only. |
| `--ice-servers-file PATH` | `None` | Optional JSON file of `RTCIceServer` entries for WebRTC. |
| `--playout-start-ms MS` | from profile | Override browser playback start buffer in ms (e.g. `200`). |
| `--catchup-target-ms MS` | from profile | Override browser catch-up buffer target in ms (e.g. `150`). |

---

## 2. Browser UI Settings (**⚙ Advanced settings** / **⚙ 詳細設定**)

Visible in the **top-right corner of the Home screen** (automatically hidden once a conversation starts). Stored per browser in an `HttpOnly`, `SameSite=Lax` cookie:

- **Temperature / Top-k / Top-p / Seed / Speech onset bias (`eop_bias`)** — applied to the next conversation started in that browser.
- **Network profile (`internet` / `local` / server default)** — overrides browser-side WebSocket playout buffering (`playout_start_ms`, `catchup_target_ms`, `mic_frames_per_page`) without restarting the server (reload page to apply; server-side WebRTC jitter buffers continue to use the startup `--network-profile`).
- **Conversation recording (`Audio + Video` / `Audio only` / `Off`)** — controls client-side browser recording overhead during long conversations without affecting Home-screen reference voice recording.
- **CFG scale (`guidance_scale`, `1.0–2.0`, default `1.5`)** — directly on the main WebUI setup screen (no restart needed).

---

## 3. Offline CLI (`./Strata/build/strata-haru`)

Supports all engine flags above (`--model-dir`, `--quant`, `--device`, `--peer`, `--threads`, `--context`, `--kv`, `--dense-q8`, `--lm-head-int8`, `--no-lm-head-int8`, `--host-topk`, `--reserve-gib`, `--max-vram`, `--peer-max-vram`, `--gpu-layers`, `--host-mmap`, `--allow-oom`, `--stream-prefill`) plus offline I/O flags:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--system-prompt TEXT` | `""` | Character card / system prompt text. |
| `--user-wav PATH` | `""` | Input user dialogue WAV (auto-resampled to 24 kHz mono). |
| `--ref-wav PATH` | `""` | Reference voice WAV (3–180 s). |
| `--out-wav PATH` | `""` | Output model reply WAV path. |
| `--frames N` | from `--user-wav` or `30` | Number of 133.33 ms frames to run. |
| `--speak-first` | off | Have the model open the conversation. |
| `--batch N` | `0` (auto) | Prompt prefill chunk size (`0` auto-selects `256` on 2GPU, `64` on 1GPU). |
| `--seed N` | `42` | RNG seed. |

Exit codes follow Strata convention: `0` success / `--help`, `1` runtime failure, `2` CLI usage error.

---

## 4. Build Script (`./scripts/apply_and_build.sh`)

| Env / Arg | Default | Description |
| :--- | :--- | :--- |
| `STRATA_DIR` (arg 1) | `./Strata` | Target upstream Strata checkout directory. |
| `HARU_BACKEND` | `auto` | GPU backend selection: `auto`, `cuda`, or `hip` (AMD ROCm). |
| `ROCM_PATH` | auto-resolved | ROCm installation root when building with `hip` (e.g. `/opt/rocm`). |
| `HIP_ARCHS` | auto via `rocminfo` | Semicolon-separated AMD GPU target list (e.g. `gfx1200`). Incompatible iGPUs (e.g. `gfx1036`) are skipped automatically. |
| `CUDACXX` | auto-resolved | Explicit `nvcc` path (e.g. `/usr/local/cuda-12.9/bin/nvcc` for V100 `sm_70`). |
| `CUDA_ARCHS` | auto via `nvidia-smi` | Semicolon-separated SM list (e.g. `70`, `86`, `89`, `70;89`, `120`). |
| `JOBS` | `nproc` | Parallel build jobs. |
| `HARU_FORCE_REAPPLY=1` | `0` | Reset an existing patched checkout cleanly to base commit (`git reset --hard`) while preserving `build/` for fast incremental rebuilds. |

---

## 5. Additional Environment Variables

| Env | Default | Description |
| :--- | :--- | :--- |
| `HARU_NO_PROMPT_CACHE=1` | `0` | Disable prompt KV/GDN snapshot cache (saves up to ~1.5–2 GiB host RAM). |
| `STRATA_HARU_STREAM_PF=0/1` | auto | 2GPU peer streaming prefill (auto when peer GPU has >= 1.8 GiB free). |
| `STRATA_NO_PEER_LM_HEAD=1` | `0` | Disable offloading INT8 `TextIOHead` (`lm_head`) onto GPU 1 in 2GPU P2P mode. |
| `STRATA_ZC_HOST_PKT=1` | `0` | Opt-in zero-copy pinned host packet transport (disabled by default on RDNA4 to avoid non-coherent `atomicAdd` hangs). |

---

## 6. Recommended Recipes

```bash
# 1) 1GPU 24-32 GB + 64 GB RAM (localhost)
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer -1 --lm-head-int8 --network-profile local --webrtc off

# 2) Tailscale / Remote / Mobile (4-core CPU example)
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer -1 --threads 3 --lm-head-int8 --network-profile internet --webrtc off

# 3) 2GPU (2x 24 GB or 24 GB + 16 GB or 2x 32 GB)
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer 1 --lm-head-int8 --network-profile internet --webrtc off

# 4) 2GPU 12 GB + 12 GB (e.g. 2x RTX 3060 / 4070) + 64 GB RAM
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer 1 --dense-q8 --kv int8 --lm-head-int8 \
  --network-profile internet --webrtc off

# 5) AMD ROCm/HIP 2GPU 16 GB + 16 GB (e.g. 2x RX 9060 XT 16GB) + 60 GB DDR5
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer 1 --dense-q8 all --kv int8 --lm-head-int8 --host-mmap on \
  --reserve-gib 0.5 --threads 6 --network-profile local --webrtc off

# 6) AMD ROCm/HIP 1GPU 16 GB (e.g. 1x RX 9060 XT 16GB) + 60 GB DDR5 (zero swap)
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer -1 --dense-q5 --kv int8 --lm-head-int8 \
  --reserve-gib 0.5 --context 8192 --threads 6 --network-profile local --webrtc off
```
