#!/usr/bin/env bash
# Portable CPU-only installer/builder for Lachesis `evtchk` on ARM64 (aarch64, e.g., GB10)
# and x86_64 Linux hosts with the SM120/Blackwell PTX frontend patch.
#
# Usage:
#   CUDA_VISIBLE_DEVICES="" ./scripts/install_lachesis_arm64.sh [TARGET_DIR]
#
# Optional environment variables:
#   LACHESIS_BUILD_DIR : Build directory (default: ${HOME}/.local/share/cuda-xray/lachesis-sm120)
#   INSTALL_BIN_DIR    : Symlink/copy directory on PATH (default: ${HOME}/.local/bin)
#   LEAN_NUM_THREADS   : Parallel Lean compiler threads (default: nproc capped at 8)
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -P "${SCRIPT_DIR}/.." && pwd -P)"
BUILD_HELPER="${REPO_ROOT}/patches/build-lachesis-evtchk.sh"
HOST_ARCH="$(uname -m)"

DEFAULT_THREADS="$(nproc 2>/dev/null || echo 4)"
if [[ "${DEFAULT_THREADS}" -gt 8 ]]; then
  DEFAULT_THREADS=8
fi
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-${DEFAULT_THREADS}}"

TARGET_DIR="${1:-${LACHESIS_BUILD_DIR:-${HOME}/.local/share/cuda-xray/lachesis-sm120}}"
INSTALL_BIN_DIR="${INSTALL_BIN_DIR:-${HOME}/.local/bin}"

echo "=== CUDA X-Ray Portable Lachesis evtchk Installer (${HOST_ARCH}, CPU-only) ==="

if [[ "${HOST_ARCH}" != "aarch64" && "${HOST_ARCH}" != "arm64" && "${HOST_ARCH}" != "x86_64" ]]; then
  echo "WARN: Unrecognized architecture '${HOST_ARCH}'; proceeding with Lean 4 elan toolchain." >&2
fi

# Step 1: Ensure elan + lake (Lean 4) are installed on PATH
export PATH="${HOME}/.elan/bin:${PATH}"
if ! command -v lake >/dev/null 2>&1; then
  echo "[1/3] Lean 4 'lake' not found; installing elan for ${HOST_ARCH} ..."
  if ! command -v curl >/dev/null 2>&1; then
    echo "ERROR: 'curl' is required to install elan. Install curl and re-run." >&2
    exit 1
  fi
  curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
    | sh -s -- -y --no-modify-path
  export PATH="${HOME}/.elan/bin:${PATH}"
fi

if ! command -v lake >/dev/null 2>&1; then
  echo "ERROR: 'lake' still unavailable after elan installation." >&2
  exit 1
fi

echo "[2/3] Building patched Lachesis evtchk via ${BUILD_HELPER} (LEAN_NUM_THREADS=${LEAN_NUM_THREADS}) ..."
bash "${BUILD_HELPER}" "${TARGET_DIR}"

BIN_PATH="${TARGET_DIR}/Lachesis/.lake/build/bin/evtchk"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "ERROR: Built evtchk binary missing at ${BIN_PATH}" >&2
  exit 1
fi

echo "[3/3] Installing evtchk into ${INSTALL_BIN_DIR}/evtchk ..."
mkdir -p "${INSTALL_BIN_DIR}"
ln -sf "${BIN_PATH}" "${INSTALL_BIN_DIR}/evtchk"

echo "SUCCESS: Installed ${HOST_ARCH} evtchk -> ${INSTALL_BIN_DIR}/evtchk"
echo "Verify CPU-only: CUDA_VISIBLE_DEVICES=\"\" cuda-xray verify-sync --install-hint"
echo "Export if needed: export CUDA_XRAY_EVTCHK=\"${BIN_PATH}\""
