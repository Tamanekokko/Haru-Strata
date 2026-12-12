#!/usr/bin/env bash
# Clone upstream Niko1221/Strata at the tested base commit, apply patches/haru-strata.patch,
# and build `strata-haru` (offline CLI) and `libstrata_haru_standalone.so` (zero-PyTorch C ABI).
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

Arguments:
  STRATA_DIR               Target checkout directory (default: ${REPO_ROOT}/Strata)

Options:
  -h, --help               Show this help message and exit

Environment variables:
  CUDACXX                  Path to nvcc (e.g. /usr/local/cuda-12.9/bin/nvcc for V100)
  CUDA_ARCHS               Semicolon-separated SM list (default: auto-detected via nvidia-smi)
  JOBS                     Parallel build jobs (default: nproc)
  HARU_FORCE_REAPPLY=1     Reset an existing patched Strata checkout (git reset --hard + clean -fd -e build; removes untracked files outside build/) and reapply cleanly
  STRATA_UPSTREAM_URL      Override upstream Strata git URL

Examples:
  # Auto-detect installed CUDA GPUs (Turing..Hopper: CUDA 12.1+/13+; Blackwell: CUDA 13.0+)
  $0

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
            git -C "${STRATA_DIR}" clean -fd -e build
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

nvcc_release() {
    "$1" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' || true
}

# Resolve nvcc respecting CUDACXX -> CUDA_HOME/CUDA_PATH -> PATH -> /usr/local/cuda/bin/nvcc
if [[ -z "${CUDACXX:-}" ]]; then
    if [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
        export CUDACXX="${CUDA_HOME}/bin/nvcc"
    elif [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
        export CUDACXX="${CUDA_PATH}/bin/nvcc"
    elif command -v nvcc >/dev/null 2>&1; then
        CUDACXX="$(command -v nvcc)"
        # A distro nvcc on PATH (e.g. Ubuntu's /usr/bin/nvcc 12.0) can shadow a newer /usr/local/cuda toolkit, and
        # CUDA 12.0 fails on upstream Strata's iq_kernels.cu ("incomplete type is not allowed"): take the newer one.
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

# Detect CUDA version for safe fallback architecture list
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

# Reject CUDA < 12.1 (e.g. CUDA 12.0) early
if [[ -n "${NVCC_VER:-}" ]] && (( CUDA_MAJOR < 12 || (CUDA_MAJOR == 12 && CUDA_MINOR == 0) )); then
    echo "ERROR: CUDA ${NVCC_VER} (${CUDACXX}) is not supported (CUDA 12.0 fails on upstream iq_kernels.cu). Use CUDA 12.1-12.9 (12.9 recommended for V100) or CUDA 13.0+ (for Blackwell sm_120). Set CUDACXX to select another toolkit." >&2
    exit 1
fi

# Auto-detect all unique installed GPU SM architectures unless CUDA_ARCHS is explicitly set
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

# Inspect CUDA_ARCHS for Volta (sm_70) and Blackwell (sm_120)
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

# Clear stale CMakeCache if CMAKE_CUDA_COMPILER differs from resolved CUDACXX
if [[ -n "${CUDACXX:-}" && -f "${STRATA_DIR}/build/CMakeCache.txt" ]]; then
    CACHED_CUDA="$(grep -m1 '^CMAKE_CUDA_COMPILER:FILEPATH=' "${STRATA_DIR}/build/CMakeCache.txt" | cut -d= -f2- || true)"
    if [[ -n "${CACHED_CUDA}" && "$(readlink -f "${CACHED_CUDA}" 2>/dev/null || echo "${CACHED_CUDA}")" != "$(readlink -f "${CUDACXX}" 2>/dev/null || echo "${CUDACXX}")" ]]; then
        echo "NOTE: Cached CMAKE_CUDA_COMPILER (${CACHED_CUDA}) differs from CUDACXX (${CUDACXX}); clearing stale CMake cache." >&2
        rm -rf "${STRATA_DIR}/build/CMakeCache.txt" "${STRATA_DIR}/build/CMakeFiles"
    fi
fi

# Clear stale CMakeCache on STRATA_EXPERIMENTAL_SM60 mismatch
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

JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
echo "[4/4] Building strata-haru and strata_haru_standalone (-j${JOBS}) ..."
cmake --build "${STRATA_DIR}/build" \
    --target strata-haru strata_haru_standalone \
    -j"${JOBS}"

echo ""
echo "Build complete:"
echo "  Offline CLI          : ${STRATA_DIR}/build/strata-haru"
echo "  Zero-PyTorch C ABI   : ${STRATA_DIR}/build/libstrata_haru_standalone.so"
