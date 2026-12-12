# Troubleshooting & Conversation Tuning Guide

English | [日本語](TROUBLESHOOTING.ja.md) · [Back to README](../README.md) · [CLI Options](CLI_OPTIONS.md) · [Tested Configs](TESTED_CONFIGS.md)

Practical fixes for build errors, memory limits, Tailscale audio dropouts, conversation responsiveness (silence / CFG / temperature / speech onset bias), and WebUI recording.

---

## 1. Build & CUDA Toolkit Issues

### `iq_kernels.cu`: `"incomplete type is not allowed"` (CUDA 12.0)
- **Cause**: Ubuntu's distro `/usr/bin/nvcc` (CUDA 12.0) cannot compile upstream Strata's `iq_kernels.cu`.
- **Fix**: Install CUDA 12.1–12.9 (12.9 recommended) or CUDA 13.0+ and point `CUDACXX` to it:
  ```bash
  CUDACXX=/usr/local/cuda-12.9/bin/nvcc ./scripts/apply_and_build.sh
  ```

### V100 (`sm_70`) fails under CUDA 13 (`Unsupported gpu architecture 'compute_70'`)
- **Cause**: NVIDIA CUDA 13 removed Volta (`sm_70`) compilation support.
- **Fix**: Build with **CUDA 12.9**:
  ```bash
  CUDACXX=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70 ./scripts/apply_and_build.sh
  ```

### Blackwell (`sm_120`, RTX 5090 / RTX PRO 6000) warning on CUDA 12.x
- **Cause**: Blackwell FP4 kernels (`strata_pf_fp4`) require **CUDA 13.0+**, and CUDA 12.8 has known long-prompt instability on `sm_120`.
- **Fix**: Use **CUDA 13.0+** (`CUDACXX=/usr/local/cuda-13.0/bin/nvcc`).

### Updating an existing `Strata/` checkout fails at `[2/4] Applying patches/haru-strata.patch`
- **Cause**: `Strata/` already has an older `haru-strata.patch` applied.
- **Fix**: Reapply cleanly while keeping `Strata/build` for fast incremental rebuilds:
  ```bash
  HARU_FORCE_REAPPLY=1 ./scripts/apply_and_build.sh
  ```

---

## 2. RAM & VRAM Startup Issues

### `insufficient host RAM for RAM-resident host experts`
- **Cause**: Haru-Strata keeps host-resident MoE layers in an anonymous RAM arena by default and requires **>= 4 GiB** of free OS headroom (`MemAvailable >= host_bytes + 4 GiB`). SSD `direct-mmap` streaming is intentionally disabled by default because page-cache eviction on 64 GB RAM machines causes millions of NVMe page faults and collapses decode speed to ~850 ms/frame (non-realtime).
- **Fixes (in order of recommendation)**:
  1. Close other memory-heavy processes (e.g. browsers, other LLM servers).
  2. Free GPU VRAM so more layers stay on GPU (fewer layers in host RAM):
     - Add **`--dense-q8`** (saves ~4.0 GiB VRAM → +3 GPU layers → **−3.8 GiB host RAM**).
     - Add **`--kv int8`** and/or reduce **`--context 16384`** (36 min) or **`8192`** (18 min).
     - Ensure **`--lm-head-int8`** is enabled (WebUI default ON; CLI requires explicit flag).
  3. Disable prompt snapshot caching with **`HARU_NO_PROMPT_CACHE=1`** (saves up to ~1.5–2 GiB RAM).
  4. **Last resort (OOM risk)**: Pass **`--allow-oom`** (`STRATA_ALLOW_OOM=1`) to bypass the 4 GiB pre-flight check at your own risk of OS OOM-killer or swap.

### OOM on a 12 GB primary GPU (e.g. 2× 12 GB RTX 3060 / 4070)
- **Cause**: With default FP16 dense weights (`8.71 GiB`) + Non-LM modules (`2.06 GiB`) + FP16 32K KV/engine buffers (`~1.84 GiB`) + CUDA context, GPU 0 needs **`~13.3 GiB`** before placing a single MoE layer.
- **Fix**: Enable both **`--dense-q8`** and **`--kv int8`** (verified at `10.5 GiB` per GPU on 2× 12 GB):
  ```bash
  python3 scripts/run_haru_webui.py \
    --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
    --device 0 --peer 1 --dense-q8 --kv int8 --lm-head-int8 \
    --network-profile internet --webrtc off
  ```

### Sharing GPUs with other apps
- Use **`--max-vram <GiB>`**, **`--peer-max-vram <GiB>`**, or **`--gpu-layers <N>`** to leave predictable VRAM headroom for other processes.

### `Speech onset bias (--eop-bias) requires rebuilding libstrata_haru_standalone.so`
- **Cause**: Your compiled `libstrata_haru_standalone.so` predates the `strata_haru_standalone_start_with_eop_bias` symbol.
- **Fix**: Rebuild with `HARU_FORCE_REAPPLY=1 ./scripts/apply_and_build.sh`.

---

## 3. Audio Dropouts, Latency & Tailscale / Remote Links

### Audio cuts out / `missed ms` increases over Tailscale, mobile, or remote links
- **Cause**: `--network-profile local` uses a thin `133 ms` playback buffer and 1-frame mic pages. Over Tailscale (`p50 ≈ 250–410 ms`), jitter causes buffer underflows. Additionally, on 4-core CPUs, using all 4 cores for CPU MoE starves the Python WebSocket/Opus thread.
- **Fix**:
  1. Launch with **`--network-profile internet`** (the default; `267 ms` start buffer, 2-frame mic pages).
  2. On 4-core CPUs, also pass **`--threads 3`** so 1 core remains dedicated to OS & WebSocket/Opus I/O.
  3. You can also switch **Network profile** to `internet` per browser inside **⚙ Advanced settings** (reload page to apply) without restarting the server.

### ~400 ms response latency feels slightly long on a very stable Tailscale/LAN link
- **Cause**: `--network-profile internet` intentionally buffers `267 ms` playout + 2-frame mic batching + inference (~70 ms) ≈ `410 ms` to achieve `missed 0 ms`.
- **Tuning**:
  - If your connection jitter is very low, trim buffers gradually via **`--playout-start-ms 200 --catchup-target-ms 150`**.
  - On the **same machine (`http://localhost:8998`)**, use **`--network-profile local --webrtc off`** (~133 ms playout buffer).
  - On a direct LAN where UDP works, install `aiortc==1.15.0` + `av>=14` and use **`--webrtc on --network-profile local`**.

### CPU offload cannot keep up with real time (`RTF > 1.0`, > 133 ms/frame)
- Check `strata-haru` steady-state output or server logs, and try in order:
  1. Ensure host experts are in the **RAM arena** (not `--host-mmap on`) and swap is not thrashing.
  2. Add **`--dense-q8`** to move +3 layers from CPU RAM onto GPU.
  3. Pass **`--host-topk 6`** to reduce host RAM bandwidth by ~22.5% (prefill and the final 4 layers stay at full `K=8`).
  4. On 2-GPU systems, pass **`--peer 1`** (even PCIe Gen3 x8/x8 without NVLink delivers ~2× speedup).

---

## 4. Conversation Quality: Silence, Turn-Taking, CFG & Sampling

### Model stays silent or hesitates too long before replying
1. **Raise Speech onset bias (`eop_bias`)**:
   - Open **⚙ Advanced settings** (top-right on the Home screen) and increase **Speech onset bias** slightly to **`+1.0` – `+2.0`** (or launch with `--eop-bias 1.5`).
   - Avoid setting it too high (`+4` to `+5` makes the model speak immediately during silence or interrupt mid-sentence).
2. **Increase Backchannel (相槌) & prompt responsiveness**:
   - On the Home screen character card, set **Backchannel** higher (e.g. more frequent) and include instructions such as *"reply concisely in a lively phone-call tempo and ask short follow-up questions"*.
3. **Check Temperature & Top-k / Top-p**:
   - Very low **`temperature`** (`0.0`–`0.3`) makes the model overly conservative and more likely to stay on silence/padding tokens.
   - Start from **`temperature = 0.7`** (try `0.75–0.85` for more talkative replies), **`top_k = 25`** (try `30–40`), and **`top_p = 1.0`** (or `0.9–0.95` to trim low-probability noise).
4. **Verify microphone capture**:
   - Confirm the green user waveform lane moves when you speak; if flat, check browser mic permissions and OS input device.

### Pronunciation is unclear OR voice sounds harsh/stiff (**CFG scale**)
- Adjust **CFG scale (`guidance_scale`, `1.0–2.0`, default `1.5`)** directly on the WebUI Home screen (no restart needed):
  - **Higher CFG (`1.6` – `1.8`)**: Clearer articulation and stronger match to the reference voice timbre; too high (`>= 1.9`) can sound tense or slightly metallic.
  - **Lower CFG (`1.2` – `1.4`)**: Softer, more natural intonation; too low (`1.0–1.1`) can make pronunciation softer or drift away from the reference voice.
- **Reference voice quality matters most**: Use a clean **5–15 s** single-speaker clip with no BGM, reverb, or clipping.

---

## 5. WebUI, Advanced Settings & Browser Recording

### Cannot find the **⚙ Advanced settings** button
- The button is shown in the **top-right corner of the Home screen only** and hides automatically once a conversation starts so it does not cover the conversation view. End the conversation to return to the Home screen.
- Its label and contents switch automatically between **English** and **日本語** when you change the language dropdown on the Home screen.
- Note: **Temperature / Top-k / Top-p / Seed / Speech onset bias** apply on the next conversation; **Network profile** and **Conversation recording** take effect after **reloading the page**.

### High browser CPU/RAM usage during long calls or video export issues
- By default, the browser records both audio and a 1080×1080 video in memory throughout the call.
- Open **⚙ Advanced settings** and change **Conversation recording** to:
  - **`Audio only (lightweight)`** — keeps clean audio export while removing video encoding CPU/RAM overhead.
  - **`Off`** — zero recording overhead for 30–70 minute calls.
- Disabling conversation recording does **not** affect recording a reference voice on the Home screen.
