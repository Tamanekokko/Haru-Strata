#!/usr/bin/env bash
# Clone upstream Niko1221/Strata at the tested base commit, apply patches/haru-strata.patch,
# and build `strata-haru` (offline CLI) and `libstrata_haru_standalone.so` (zero-PyTorch C ABI)
# for AMD ROCm/HIP (RDNA3/RDNA4, e.g. RX 9060 XT gfx1200) or NVIDIA CUDA.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

UPSTREAM_URL="${STRATA_UPSTREAM_URL:-https://github.com/Niko1221/Strata.git}"
BASE_COMMIT="c6f6427d9de9016fd92d13e29740f65625261df7"

print_usage() {
    cat <<EOF
Usage: $0 [STRATA_DIR]

Clone upstream Niko1221/Strata (${BASE_COMMIT:0:9}), apply patches/haru-strata.patch,
and build strata-haru (offline CLI) and libstrata_haru_standalone.so (C ABI).
Supports both AMD ROCm/HIP (RDNA3/RDNA4 wave32) and NVIDIA CUDA backends.

Arguments:
  STRATA_DIR               Target checkout directory (default: ${REPO_ROOT}/Strata)

Options:
  -h, --help               Show this help message and exit

Environment variables:
  HARU_BACKEND             Backend selection: auto (default), hip, or cuda
  ROCM_PATH                Path to ROCm install root for HIP builds (auto-detected: ~/rocm-*/install or /opt/rocm)
  HIP_ARCHS                Semicolon-separated AMD GCN arch list (default: auto-detected via rocminfo, e.g. gfx1200)
  CUDACXX                  Path to nvcc (e.g. /usr/local/cuda-12.9/bin/nvcc for V100)
  CUDA_ARCHS               Semicolon-separated SM list (default: auto-detected via nvidia-smi)
  JOBS                     Parallel build jobs (default: nproc)
  HARU_FORCE_REAPPLY=1     Reset an existing patched Strata checkout (git reset --hard + clean -fd -e build; removes untracked files outside build/) and reapply cleanly
  STRATA_UPSTREAM_URL      Override upstream Strata git URL

Examples:
  # Auto-detect AMD ROCm/HIP or NVIDIA CUDA GPUs
  $0

  # Explicit AMD ROCm/HIP build for RX 9060 XT (gfx1200)
  HARU_BACKEND=hip HIP_ARCHS=gfx1200 $0

  # V100 (sm_70) requires CUDA 12.1-12.9 (12.9 recommended; CUDA 13 removed Volta)
  CUDACXX=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70 $0

  # Reapply updated patch onto an existing checkout
  HARU_FORCE_REAPPLY=1 $0
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    print_usage
    exit 0
fi
if [[ "${1:-}" == -* ]]; then
    echo "ERROR: unknown option: $1" >&2
    echo "Run '$0 --help' for usage." >&2
    exit 2
fi
if (( $# > 1 )); then
    echo "ERROR: expected at most one positional argument (STRATA_DIR)." >&2
    echo "Run '$0 --help' for usage." >&2
    exit 2
fi

STRATA_DIR="${1:-${REPO_ROOT}/Strata}"
PATCH_FILE="${REPO_ROOT}/patches/haru-strata.patch"

if [[ ! -f "${PATCH_FILE}" ]]; then
    echo "ERROR: patch file not found: ${PATCH_FILE}" >&2
    exit 1
fi

if [[ ! -d "${STRATA_DIR}/.git" ]]; then
    echo "[1/4] Cloning upstream Strata into ${STRATA_DIR} ..."
    git clone --no-checkout "${UPSTREAM_URL}" "${STRATA_DIR}"
    git -C "${STRATA_DIR}" checkout "${BASE_COMMIT}"
else
    echo "[1/4] Using existing Strata repo at ${STRATA_DIR}"
    CUR_HEAD="$(git -C "${STRATA_DIR}" rev-parse HEAD 2>/dev/null || true)"
    if [[ "${CUR_HEAD}" != "${BASE_COMMIT}" ]]; then
        echo "      Checking out expected base commit ${BASE_COMMIT} (was ${CUR_HEAD:-unknown}) ..."
        git -C "${STRATA_DIR}" fetch --tags origin 2>/dev/null || true
        git -C "${STRATA_DIR}" checkout "${BASE_COMMIT}"
    fi
fi

echo "[2/4] Applying patches/haru-strata.patch ..."
if git -C "${STRATA_DIR}" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
    echo "      Patch already applied; skipping."
elif git -C "${STRATA_DIR}" apply --check "${PATCH_FILE}" 2>/dev/null; then
    git -C "${STRATA_DIR}" apply --whitespace=nowarn "${PATCH_FILE}"
else
    if [[ -n "$(git -C "${STRATA_DIR}" status --porcelain)" ]]; then
        if [[ "${HARU_FORCE_REAPPLY:-0}" == "1" ]]; then
            echo "      Existing Strata tree has an older patch or local edits; resetting (HARU_FORCE_REAPPLY=1) ..."
            git -C "${STRATA_DIR}" reset --hard "${BASE_COMMIT}"
            git -C "${STRATA_DIR}" clean -fd -e build -e build-hip
            git -C "${STRATA_DIR}" apply --check "${PATCH_FILE}"
            git -C "${STRATA_DIR}" apply --whitespace=nowarn "${PATCH_FILE}"
        else
            echo "ERROR: ${STRATA_DIR} has an older haru-strata.patch or uncommitted changes that conflict with the current patch." >&2
            echo "       Re-run with HARU_FORCE_REAPPLY=1 ./scripts/apply_and_build.sh to reset ${STRATA_DIR} to ${BASE_COMMIT} and reapply cleanly." >&2
            exit 1
        fi
    else
        git -C "${STRATA_DIR}" apply --check "${PATCH_FILE}"
        git -C "${STRATA_DIR}" apply --whitespace=nowarn "${PATCH_FILE}"
    fi
fi

# ---- Backend selection: auto | hip | cuda ------------------------------------
resolve_rocm_path() {
    if [[ -n "${ROCM_PATH:-}" && -x "${ROCM_PATH}/lib/llvm/bin/clang++" ]]; then
        echo "${ROCM_PATH}"
        return 0
    fi
    local best=""
    for cand in "${HOME}"/rocm-*/install /opt/rocm; do
        if [[ -x "${cand}/lib/llvm/bin/clang++" ]]; then
            best="${cand}"
        fi
    done
    if [[ -n "${best}" ]]; then
        echo "${best}"
        return 0
    fi
    return 1
}

BACKEND="${HARU_BACKEND:-auto}"
if [[ "${BACKEND}" == "auto" ]]; then
    if [[ -n "${CUDACXX:-}" || -n "${CUDA_ARCHS:-}" ]]; then
        BACKEND="cuda"
    elif [[ -n "${HIP_ARCHS:-}" ]]; then
        BACKEND="hip"
    elif command -v nvcc >/dev/null 2>&1 || [[ -x /usr/local/cuda/bin/nvcc ]]; then
        BACKEND="cuda"
    elif resolve_rocm_path >/dev/null 2>&1; then
        BACKEND="hip"
    else
        BACKEND="cuda"
    fi
fi

if [[ "${BACKEND}" != "hip" && "${BACKEND}" != "cuda" ]]; then
    echo "ERROR: unsupported HARU_BACKEND='${BACKEND}' (expected auto, hip, or cuda)" >&2
    exit 2
fi

JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

if [[ "${BACKEND}" == "hip" ]]; then
    ROCM_ROOT="$(resolve_rocm_path || true)"
    if [[ -z "${ROCM_ROOT}" ]]; then
        echo "ERROR: ROCm toolchain not found. Set ROCM_PATH (e.g. \$HOME/rocm-10.1.0/install or /opt/rocm)." >&2
        exit 1
    fi
    export ROCM_PATH="${ROCM_ROOT}"
    export HIP_PATH="${ROCM_ROOT}"
    export PATH="${ROCM_ROOT}/bin:${ROCM_ROOT}/lib/llvm/bin:${PATH}"
    export LD_LIBRARY_PATH="${ROCM_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

    if [[ -z "${HIP_ARCHS:-}" ]]; then
        DETECTED_HIP=""
        if command -v rocminfo >/dev/null 2>&1; then
            # Prefer discrete RDNA3/RDNA4 (gfx11xx/gfx12xx), excluding unsupported/iGPU (e.g. gfx1036)
            DETECTED_HIP="$(rocminfo 2>/dev/null | grep -oE 'gfx(110[0-3]|115[0-2]|120[01])' | sort -u | paste -sd ';' - || true)"
            if [[ -z "${DETECTED_HIP}" ]]; then
                DETECTED_HIP="$(rocminfo 2>/dev/null | grep -oE 'gfx103[0-4]' | sort -u | paste -sd ';' - || true)"
            fi
        fi
        HIP_ARCHS="${DETECTED_HIP:-gfx1200}"
    fi

    BUILD_DIR="${STRATA_DIR}/build"
    if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]] && grep -q '^STRATA_ENABLE_CUDA:BOOL=ON' "${BUILD_DIR}/CMakeCache.txt"; then
        echo "NOTE: Switching existing CUDA build cache in ${BUILD_DIR} to HIP; clearing CMakeCache." >&2
        rm -rf "${BUILD_DIR}/CMakeCache.txt" "${BUILD_DIR}/CMakeFiles"
    fi

    echo "[3/4] Configuring CMake for AMD ROCm/HIP (HIP_ARCHS=${HIP_ARCHS}, ROCM_PATH=${ROCM_ROOT}) ..."
    cmake -S "${STRATA_DIR}/engine" -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_HIP=ON \
        -DSTRATA_PORTABLE=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_HIP_ARCHITECTURES="${HIP_ARCHS}" \
        -DCMAKE_PREFIX_PATH="${ROCM_ROOT}" \
        -DCMAKE_HIP_PLATFORM=amd \
        -DCMAKE_HIP_COMPILER="${ROCM_ROOT}/lib/llvm/bin/clang++" \
        -DCMAKE_BUILD_RPATH="${ROCM_ROOT}/lib" \
        -DCMAKE_HIP_FLAGS="--rocm-path=${ROCM_ROOT} -isystem ${ROCM_ROOT}/include"

    echo "[4/4] Building strata-haru and strata_haru_standalone (-j${JOBS}) ..."
    cmake --build "${BUILD_DIR}" \
        --target strata-haru strata_haru_standalone \
        -j"${JOBS}"

    echo ""
    echo "Build complete (AMD ROCm/HIP ${HIP_ARCHS}):"
    echo "  Offline CLI          : ${BUILD_DIR}/strata-haru"
    echo "  Zero-PyTorch C ABI   : ${BUILD_DIR}/libstrata_haru_standalone.so"
    exit 0
fi

# ---- NVIDIA CUDA build path (preserved for upstream/CI compatibility) --------
nvcc_release() {
    "$1" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || true
}

if [[ -z "${CUDACXX:-}" ]]; then
    if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
        export CUDACXX="${CUDA_HOME}/bin/nvcc"
    elif [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
        export CUDACXX="${CUDA_PATH}/bin/nvcc"
    elif command -v nvcc >/dev/null 2>&1; then
        CUDACXX="$(command -v nvcc)"
        if [[ -x /usr/local/cuda/bin/nvcc && "$(readlink -f "${CUDACXX}")" != "$(readlink -f /usr/local/cuda/bin/nvcc)" ]]; then
            V_PATH="$(nvcc_release "${CUDACXX}")"
            V_LOCAL="$(nvcc_release /usr/local/cuda/bin/nvcc)"
            if [[ -n "${V_LOCAL}" && "${V_PATH}" != "${V_LOCAL}" &&
                  "$(printf '%s\n%s\n' "${V_PATH:-0}" "${V_LOCAL}" | sort -V | tail -n1)" == "${V_LOCAL}" ]]; then
                echo "NOTE: ${CUDACXX} (CUDA ${V_PATH:-unknown}) is older than /usr/local/cuda (CUDA ${V_LOCAL});" \
                     "using /usr/local/cuda/bin/nvcc. Set CUDACXX to override." >&2
                CUDACXX=/usr/local/cuda/bin/nvcc
            fi
        fi
        export CUDACXX
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
        export CUDACXX=/usr/local/cuda/bin/nvcc
    fi
fi
if [[ -n "${CUDACXX:-}" ]]; then
    if [[ "${CUDACXX}" != */* ]] && command -v "${CUDACXX}" >/dev/null 2>&1; then
        CUDACXX="$(command -v "${CUDACXX}")"
        export CUDACXX
    fi
    NVCC_DIR="$(dirname "${CUDACXX}")"
    export PATH="${NVCC_DIR}:${PATH}"
fi

CUDA_MAJOR=12
CUDA_MINOR=0
NVCC_VER=""
if [[ -n "${CUDACXX:-}" && -x "${CUDACXX}" ]]; then
    NVCC_VER="$("${CUDACXX}" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || true)"
    if [[ -n "${NVCC_VER}" ]]; then
        CUDA_MAJOR="${NVCC_VER%%.*}"
        CUDA_MINOR="${NVCC_VER#*.}"
    fi
fi

if [[ -n "${NVCC_VER:-}" ]] && (( CUDA_MAJOR < 12 || (CUDA_MAJOR == 12 && CUDA_MINOR == 0) )); then
    echo "ERROR: CUDA ${NVCC_VER} (${CUDACXX}) is not supported (CUDA 12.0 fails on upstream iq_kernels.cu). Use CUDA 12.1-12.9 (12.9 recommended for V100) or CUDA 13.0+ (for Blackwell sm_120). Set CUDACXX to select another toolkit." >&2
    exit 1
fi

if [[ -z "${CUDA_ARCHS:-}" ]]; then
    DETECTED=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        DETECTED="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '. ' | grep -E '^[0-9]+$' | sort -u | paste -sd ';' - || true)"
    fi
    if [[ -n "${DETECTED}" ]]; then
        CUDA_ARCHS="${DETECTED}"
    elif (( CUDA_MAJOR >= 13 )); then
        CUDA_ARCHS="75;80;86;89;90;120"
    else
        CUDA_ARCHS="75;80;86;89;90"
    fi
fi

HAS_SM70=0
HAS_SM120=0
IFS=';' read -ra _ARCH_LIST <<< "${CUDA_ARCHS}"
for a in "${_ARCH_LIST[@]}"; do
    a_base="${a%%[^0-9]*}"
    case "${a_base}" in
        60|61|70) HAS_SM70=1 ;;
        120|121) HAS_SM120=1 ;;
    esac
done

if (( HAS_SM70 == 1 )) && [[ -n "${NVCC_VER:-}" ]] && (( CUDA_MAJOR >= 13 )); then
    echo "ERROR: CUDA_ARCHS (${CUDA_ARCHS}) includes sm_70/Volta, which CUDA ${NVCC_VER} removed. Install CUDA 12.9 and pass CUDACXX=/usr/local/cuda-12.9/bin/nvcc." >&2
    exit 1
fi

if (( HAS_SM120 == 1 )) && [[ -n "${NVCC_VER:-}" ]] && (( CUDA_MAJOR < 13 )); then
    echo "WARNING: CUDA_ARCHS (${CUDA_ARCHS}) includes Blackwell sm_120 with CUDA ${NVCC_VER}. CUDA 13.0+ is strongly recommended for sm_120 (enables strata_pf_fp4 and avoids CUDA 12.8 long-prompt instability)." >&2
fi

if [[ -n "${CUDACXX:-}" && -f "${STRATA_DIR}/build/CMakeCache.txt" ]]; then
    CACHED_CUDA="$(grep -m1 '^CMAKE_CUDA_COMPILER:FILEPATH=' "${STRATA_DIR}/build/CMakeCache.txt" | cut -d= -f2- || true)"
    if [[ -n "${CACHED_CUDA}" && "$(readlink -f "${CACHED_CUDA}" 2>/dev/null || echo "${CACHED_CUDA}")" != "$(readlink -f "${CUDACXX}" 2>/dev/null || echo "${CUDACXX}")" ]]; then
        echo "NOTE: Cached CMAKE_CUDA_COMPILER (${CACHED_CUDA}) differs from CUDACXX (${CUDACXX}); clearing stale CMake cache." >&2
        rm -rf "${STRATA_DIR}/build/CMakeCache.txt" "${STRATA_DIR}/build/CMakeFiles"
    fi
fi

if [[ -f "${STRATA_DIR}/build/CMakeCache.txt" ]]; then
    CACHED_SM60="$(grep -m1 '^STRATA_EXPERIMENTAL_SM60:BOOL=' "${STRATA_DIR}/build/CMakeCache.txt" | cut -d= -f2- || true)"
    if { (( HAS_SM70 == 1 )) && [[ "${CACHED_SM60}" == "OFF" ]]; } || { (( HAS_SM70 == 0 )) && [[ "${CACHED_SM60}" == "ON" ]]; }; then
        echo "NOTE: Cached STRATA_EXPERIMENTAL_SM60 (${CACHED_SM60}) does not match CUDA_ARCHS (${CUDA_ARCHS}); clearing stale CMake cache." >&2
        rm -rf "${STRATA_DIR}/build/CMakeCache.txt" "${STRATA_DIR}/build/CMakeFiles"
    fi
fi

echo "[3/4] Configuring CMake (CUDA_ARCHS=${CUDA_ARCHS}, CUDACXX=${CUDACXX:-auto}) ..."
cmake -S "${STRATA_DIR}/engine" -B "${STRATA_DIR}/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}"

echo "[4/4] Building strata-haru and strata_haru_standalone (-j${JOBS}) ..."
cmake --build "${STRATA_DIR}/build" \
    --target strata-haru strata_haru_standalone \
    -j"${JOBS}"

echo ""
echo "Build complete:"
echo "  Offline CLI          : ${STRATA_DIR}/build/strata-haru"
echo "  Zero-PyTorch C ABI   : ${STRATA_DIR}/build/libstrata_haru_standalone.so"
