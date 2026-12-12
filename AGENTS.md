# Repository Operating & Documentation Maintenance Rules (`AGENTS.md`)

These rules apply to all contributors and coding agents working on `Haru-Strata`.

---

## 1. Strict Documentation Synchronization Rules (Mandatory)

Every pull request or commit that changes behavior, flags, build requirements, WebUI UI, or verified configurations **MUST** update the corresponding documentation in the **same commit** (never leave docs stale).

### 1.1 Mandatory EN ↔ JA Document Pairs
Every user-facing Markdown document has a strict English + Japanese pair with bidirectional top navigation links (English → Japanese, Japanese → English):

| English (Primary) | Japanese (Companion) |
| :--- | :--- |
| `README.md` | `README.ja.md` |
| `docs/CLI_OPTIONS.md` | `docs/CLI_OPTIONS.ja.md` |
| `docs/TESTED_CONFIGS.md` | `docs/TESTED_CONFIGS.ja.md` |
| `docs/TROUBLESHOOTING.md` | `docs/TROUBLESHOOTING.ja.md` |
| `docs/HARU_STANDALONE.md` | `docs/HARU_STANDALONE.ja.md` |

- Whenever any file on the left is edited, its paired `.ja.md` file on the right **MUST** be updated in the same commit (and vice versa).
- Whenever a new doc is added under `docs/<NAME>.md`, create `docs/<NAME>.ja.md` and link both directions at the top.
- `README.md` / `README.ja.md` must keep **two clear navigation links** to the CLI Options doc and Tested Configs doc (once near the top, once near the bottom) without raw file paths cluttering mobile link text.

### 1.2 Change-to-Document Sync Matrix

| If you change... | You MUST also update... |
| :--- | :--- |
| CLI flags or defaults in `scripts/run_haru_webui.py` or `engine/src/haru/haru_cli.cpp` | `--help` text in both CLI & WebUI, `docs/CLI_OPTIONS.md`, `docs/CLI_OPTIONS.ja.md`, `docs/HARU_STANDALONE.md`, `docs/HARU_STANDALONE.ja.md` (and `README.md` / `README.ja.md` if it affects Quickstart or memory requirements) |
| Engine environment variables or memory/placement behavior in `patches/haru-strata.patch` (`q36_engine.cu`, `haru_engine.cpp`, etc.) | `docs/CLI_OPTIONS.md`, `docs/CLI_OPTIONS.ja.md`, `README.md`, `README.ja.md` |
| CUDA version / SM architecture guards in `scripts/apply_and_build.sh` or `engine/cmake/` | `scripts/apply_and_build.sh --help`, `README.md`, `README.ja.md`, `docs/HARU_STANDALONE.md`, `docs/HARU_STANDALONE.ja.md`, and `.github/workflows/ci.yml` guard tests |
| WebUI controls / `⚙ Advanced settings` in `scripts/haru_sampling_ui.py` | `docs/CLI_OPTIONS.md`, `docs/CLI_OPTIONS.ja.md`, `README.md`, `README.ja.md`, WebUI unit tests in `.github/workflows/ci.yml` (and refresh `docs/images/webui-home.png` if visible Home layout changes) |
| Hardware / VRAM benchmarks or newly verified configurations | `docs/TESTED_CONFIGS.md`, `docs/TESTED_CONFIGS.ja.md` |

---

## 2. Support Policy & Architecture Invariants

- **Platform**: **Linux + NVIDIA CUDA GPU only** (`sm_70` V100 through `sm_120` Blackwell; 1GPU and 2GPU P2P/non-P2P). Do not claim Windows, macOS, or AMD GPU support.
- **Quantization**: Official support in this release is **`NVFP4` only**. Keep `--quant` extensible for future quantizations, but do not list unverified quantizations as officially supported.
- **Memory safety**: Host-resident MoE layers stay in the **anonymous RAM arena by default**. Never auto-enable SSD `direct-mmap` streaming; keep the pre-flight OS RAM headroom check and require explicit `--allow-oom` (`STRATA_ALLOW_OOM=1`) to bypass it.
- **Dependency-free `--help`**: `scripts/run_haru_webui.py --help` and `scripts/apply_and_build.sh --help` must always succeed with exit code `0` even without `numpy` / `aiohttp` installed.
- **C ABI stability**: Preserve existing exported `strata_haru_standalone_*` symbols in `libstrata_haru_standalone.so` (additive changes only; never break existing signatures).

---

## 3. Patch, Privacy & Release Hygiene

- `patches/haru-strata.patch` must apply cleanly (`git apply --check`) onto upstream `Niko1221/Strata` commit `c6f6427d9de9016fd92d13e29740f65625261df7`.
- Never commit model weights, audio recordings (`.wav`, `.flac`, `.mp3`, `.ogg`, `.gguf`, `.safetensors`), temporary build trees (`Strata/`), or private hostnames / local user paths.
- Use GitHub noreply commit author emails (`<id>+<user>@users.noreply.github.com`).
- Before pushing to `main`, ensure all GitHub Actions CI checks (`.github/workflows/ci.yml`) pass:
  1. Patch clean-apply, repo hygiene, EN↔JA doc parity & local link check, `apply_and_build.sh` guards, and WebUI HTTP/JS tests
  2. C++ CPU unit & NVFP4 parity tests (`model_family_test`, `expert_placement_policy_test`, `nvfp4_avx512_parity`)
  3. CUDA 12.9 build (`sm_70;89`), C ABI export check, and `strata-haru --help` / exit-code checks
