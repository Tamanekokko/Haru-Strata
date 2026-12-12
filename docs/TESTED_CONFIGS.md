# Verified Hardware Configurations & Live-Call Benchmarks

English | [日本語](TESTED_CONFIGS.ja.md) · [Back to README](../README.md) · [CLI Options Reference](CLI_OPTIONS.md)

All 8 configurations below were verified end-to-end on real hardware using `Haru-122B-A10B-Preview-GGUF` (`NVFP4`, `--lm-head-int8`) with WebUI E2E / live WebSocket voice verification (6 NVIDIA CUDA setups over Tailscale HTTPS with `--network-profile internet --webrtc off`, plus 2 AMD ROCm/HIP RDNA4 setups: 2× and 1× RX 9060 XT 16GB).

Real-time budget for Haru is **`133.33 ms/frame`** (`7.5 Hz`, `RTF < 1.0`).

---

## Test Bench Hardware

| Component | Specification |
| :--- | :--- |
| **OS / Kernel** | Linux (x86_64) |
| **CPU** | Intel Core i7-6700K @ 4.00 GHz (**4 physical cores / 8 threads**, AVX2, no AVX-512) |
| **System RAM** | **64 GB DDR4** (`62 GiB` usable) |
| **GPUs** | GPU 0: NVIDIA Tesla V100-PCIE-32GB (`sm_70`)<br>GPU 1: NVIDIA Tesla PG500-216 32GB (`sm_70`) |
| **PCIe Topology** | **Both GPUs on PCIe Gen3 x8 / x8** (`PHB` via CPU host bridge — no NVLink) |
| **CUDA Toolkit** | CUDA 12.9 (`sm_70`) |
| **Model** | `Haru-122B-A10B-Preview-GGUF` (`NVFP4`, 48 MoE layers × 256 experts, `1.266 GiB/layer`) |

> **Note on VRAM-limited tests**: Smaller-VRAM cards (24 GB, 16 GB, 12 GB) were reproduced on the 32 GB V100s using `--max-vram` / `--peer-max-vram` with realistic OS/display headroom (`23.0 GiB` for 24 GB, `15.5 GiB` for 16 GB, `11.5 GiB` for 12 GB), and actual `nvidia-smi` VRAM usage was verified to stay strictly within each card's physical capacity.

---

## Verified Configuration Matrix (8 / 8 PASS)

| # | Target Configuration | Key Flags | Actual VRAM Used | Layer Split (GPU0 / GPU1 / RAM Arena) | Host RAM Used / Avail | CLI Decode Speed (`ms/frame` / RTF) | WebUI / Verification Result |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **1GPU 32 GB** (Full) | `--device 0 --peer -1 --threads 3 --kv fp16` | GPU0: `31.1 GiB` | `14 / 0 / 34` (`43.03 GiB` RAM) | `47 GiB` / `15 GiB` | `71.93 ms` (**RTF 0.539**) *(INT8 KV: `66.39 ms` / RTF 0.498)* | **PASS** — **4m 20s** (1,959 frames), `p50=412 ms`, **`missed 0 ms`** |
| **2** | **1GPU 24 GB** (`23.0 GiB` cap) | `--device 0 --peer -1 --max-vram 23 --threads 3 --kv fp16` | GPU0: **`22.2 GiB`** | `7 / 0 / 41` (`51.89 GiB` RAM) | `55 GiB` / `6.8 GiB` | `86.87 ms` (**RTF 0.652**) *(170-tok prefill: `6.66 s`)* | **PASS** — **13m 25s** (6,046 frames), `p50=412 ms / p95=415 ms`, zero dropouts over final 10+ min |
| **3** | **2GPU 32 GB + 32 GB** (Full, x8/x8) | `--device 0 --peer 1 --threads 3 --kv fp16` | GPU0: `31.1 GiB`<br>GPU1: `30.8 GiB` | `14 / 24 / 10` (`12.66 GiB` RAM) | `16 GiB` / `45 GiB` | **`41.03 ms`** (**RTF 0.308**) *(170-tok prefill: `2.42 s`)* | **PASS** — smooth real-time dialogue & audio/video export |
| **4** | **2GPU 24 GB + 24 GB** (`23 + 23 GiB`, x8/x8) | `--device 0 --peer 1 --max-vram 23 --peer-max-vram 23 --threads 3` | GPU0: **`22.2 GiB`**<br>GPU1: **`21.9 GiB`** | `7 / 17 / 24` (`30.38 GiB` RAM) | `35 GiB` / `27 GiB` | **`61.64 ms`** (**RTF 0.462**) *(170-tok prefill: `6.31 s`)* | **PASS** — smooth real-time dialogue & WebM recording |
| **5** | **2GPU 24 GB + 16 GB** (`23 + 15.5 GiB`, x8/x8) | `--device 0 --peer 1 --max-vram 23 --peer-max-vram 15.5 --threads 3` | GPU0: **`22.2 GiB`**<br>GPU1: **`14.3 GiB`** | `7 / 11 / 30` (`37.97 GiB` RAM) | `42 GiB` / `19 GiB` | **`70.77 ms`** (**RTF 0.531**) *(170-tok prefill: `7.70 s`)* | **PASS** — 162 frames, **`missed 0 ms`**, audio + H.264 WebM video clean |
| **6** | **2GPU 12 GB + 12 GB** (`11.5 + 11.5 GiB`, x8/x8) | `--device 0 --peer 1 --max-vram 11.5 --peer-max-vram 11.5 --dense-q8 --kv int8 --threads 3` | GPU0: **`10.48 GiB`**<br>GPU1: **`10.53 GiB`** | `1 / 8 / 39` (`49.36 GiB` RAM) | `53 GiB` / `8.9 GiB` | *(6A default FP16: `13.27 GiB` on GPU0 → exceeds 12 GB!)*<br>**6B (`--dense-q8 --kv int8`): fits 12 GB with 1.5 GiB spare** | **PASS** — 70s (529 frames), `p50=522 ms / p95=524 ms` (2 ms jitter), **`missed 0 ms`**, 414-tok prefill `9.84 s` |
| **7** | **AMD 2GPU 16 GB + 16 GB** (`2× RX 9060 XT`, `gfx1200`, ROCm/HIP, Ryzen 5 7600 + 60 GiB DDR5, P2P) | `--device 0 --peer 1 --dense-q8 all --kv int8 --lm-head-int8 --host-mmap on --reserve-gib 0.5 --context 32768 --threads 6` | GPU0: **`14.9 GiB`**<br>GPU1: **`15.5 GiB`** *(incl. Peer TextIOHead)* | `6 / 11 / 31` (`39.24 GiB` host) *(with `--dense-q5`: `7 / 11 / 30`, `37.97 GiB` host)* | `42.54 GiB` Max RSS (zero swap) | **`59.72 ms`** (**RTF 0.448**, Q8_0 lossless)<br>**`54.86 ms`** (**RTF 0.411**, `--dense-q5`) | **PASS** — Zero-PyTorch WebUI E2E (`47.2 s` ready, `/api/ready`, `/`, `/api/config` 200 OK) + all 6 C++ unit/parity tests (`haru_bridge_test`, `haru_m2/m3_test`, `nvfp4_avx512_parity`) PASS |
| **8** | **AMD 1GPU 16 GB** (`1× RX 9060 XT`, `gfx1200`, ROCm/HIP, Ryzen 5 7600 + 60 GiB DDR5) | `--device 0 --peer -1 --dense-q5 --kv int8 --lm-head-int8 --reserve-gib 0.5 --context 8192 --threads 6` *(auto `direct-mmap` + `--lazy-embed`)* | GPU0: **`15.0 GiB`** | `7 / 0 / 41` (`51.89 GiB` host) *(Q8_0 lossless `--dense-q8 all`: `5 / 0 / 43`, `54.42 GiB` host)* | `53.35 GiB` Max RSS (zero swap, no `--allow-oom`) | **`63.82 ms`** (**RTF 0.479**, Q5_0 recommended)<br>**`98.07 ms`** (**RTF 0.736**, Q8_0 lossless) | **PASS** — Zero-PyTorch WebUI E2E (`44.1 s` ready, `/api/ready`, `/api/config`, WS `/api/chat` handshake OK) with pinned dense staging freeing `8.12 GiB` page cache |

---

## Key Empirical Takeaways

1. **PCIe Gen3 x8 / x8 (PHB, no NVLink) is completely sufficient for 2GPU real-time speech.**
   - Peer layers execute their grouped MoE kernels directly on GPU 1, transferring only tiny activation packets (`T × top_k × H`) over PCIe. Even at Gen3 x8/x8, 2GPU cuts decode latency from `72 ms` (1GPU 32GB) down to **`41 ms` (RTF 0.308)**.
2. **RAM arena (`--host-mmap off`, now the default) is mandatory for 1GPU 24 GB + 64 GB RAM.**
   - Under `direct-mmap` (SSD-backed page cache), a 219-token WebUI prompt on 24 GB VRAM + 64 GB RAM triggered **3,072,269 major page faults** (`prefill 93.8 s`, decode collapsed to `~857 ms/frame` / RTF ~6.4).
   - Forcing the anonymous hugepage RAM arena eliminated SSD thrashing completely: `prefill 6.66 s`, decode **`86.87 ms/frame` (RTF 0.652)**, and a **13 min 25 sec** continuous live conversation ran smoothly.
   - As a result, Haru-Strata now keeps host experts in RAM by default and fails cleanly before OOM if `MemAvailable < host + 4 GiB` (override only via `--allow-oom`).
3. **12 GB primary GPUs (e.g. 2× RTX 3060 / 4070) require `--dense-q8 --kv int8`.**
   - Default FP16 dense (`8.71 GiB`) + Non-LM (`2.06 GiB`) + FP16 32K KV/engine buffers (`~1.84 GiB`) + CUDA context require **`~13.27 GiB`** on GPU 0 before placing a single MoE layer.
   - Adding `--dense-q8` (`8.51 → 4.52 GiB`, `-3.99 GiB`) + `--kv int8` (`768 → 396 MiB`) brings GPU 0 down to **`10.48 GiB`** (1 MoE layer) and GPU 1 to **`10.53 GiB`** (8 MoE layers), running live conversation with **`missed 0 ms`**.
4. **Tailscale / remote links need `--network-profile internet` (+ `--threads 3` on 4-core CPUs).**
   - Over Tailscale (`p50 ≈ 250–410 ms`), `--network-profile local` (133 ms buffer) caused `1,135 ms` of dropouts in 92 seconds; switching to `--network-profile internet` + `--threads 3` dropped dropouts to **`0 ms`**.
