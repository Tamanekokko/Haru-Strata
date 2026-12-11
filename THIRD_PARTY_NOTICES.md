# Third-Party Notices & Attribution

`Haru-Strata` is an **independent, unofficial community patch set** maintained by `kuraneko1`. It is not affiliated with, endorsed by, or officially supported by `Niko1221`, `higurashi-ai`, Alibaba Cloud, Microsoft, or Kyutai.

## Upstream & Companion Projects

1. **Strata** (`https://github.com/Niko1221/Strata`)
   - License: **MIT License**
   - Copyright (c) 2026 Niko1221 and the Strata contributors
   - `patches/haru-strata.patch` applies against upstream commit `c6f6427d9de9016fd92d13e29740f65625261df7` (`v0.2.19`) and includes minimal upstream diff context under MIT terms.

2. **Haru** (`https://github.com/higurashi-ai/Haru`) & **Haru-122B-A10B-Preview-GGUF** (`https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-GGUF`)
   - License: **Apache License 2.0** (higurashi-ai / Alibaba Cloud Qwen3.5-122B-A10B derivative)
   - Official WebUI frontend static assets (depicted in `docs/images/webui-home.png`, installed separately by the user) include components under **MIT License** (Kyutai / higurashi-ai / `opus-recorder`), **BSD-3-Clause** (`libopus`, `speexdsp`, `ieee754`), and **ISC License** (`lucide-react`, `webm-duration-fix`).

3. **VibeVoice Audio Codec** (Microsoft VibeVoice)
   - License: **MIT License** (Microsoft Corporation)
   - Acoustic codec architecture and weights referenced by Haru.

4. **Unicode Character Database (Unicode 15.0.0)** (`https://www.unicode.org/license.txt`)
   - License: **Unicode License v3 (`Unicode-3.0`)**
   - Copyright © 1991–2026 Unicode, Inc.
   - Used in `engine/src/haru/unicode_tables.hpp` (inside `patches/haru-strata.patch`) for Unicode NFC normalization and BPE pre-tokenizer character-class tables.

## Responsible Voice-Cloning Notice

When supplying custom reference audio (`--ref-wav` or WebUI voice upload), **only use voices that you own or have explicit permission and consent to use**. Do not use this software to impersonate individuals without authorization.
