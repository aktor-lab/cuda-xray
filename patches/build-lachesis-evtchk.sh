#!/usr/bin/env bash
# Reproducible CPU-only build script for Lachesis + evtchk with the SM120/Blackwell
# PTX frontend patch (patches/lachesis-sm120.patch).
#
# Usage:
#   CUDA_VISIBLE_DEVICES="" ./patches/build-lachesis-evtchk.sh [TARGET_DIR]
#
# Defaults:
#   TARGET_DIR: ${LACHESIS_BUILD_DIR:-/tmp/lachesis-sm120}
#   LACHESIS_REPO: https://github.com/builtin-pb/Lachesis.git
#   LACHESIS_REV:  bff6b9f7802ff73a7f4776241f99f93f0fa5f50b
#   LEAN_NUM_THREADS: 8
set -euo pipefail

export CUDA_VISIBLE_DEVICES=""

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PATCH_FILE="${SCRIPT_DIR}/lachesis-sm120.patch"
TARGET_DIR="${1:-${LACHESIS_BUILD_DIR:-/tmp/lachesis-sm120}}"
LACHESIS_REPO="${LACHESIS_REPO:-https://github.com/builtin-pb/Lachesis.git}"
LACHESIS_REV="${LACHESIS_REV:-bff6b9f7802ff73a7f4776241f99f93f0fa5f50b}"
LEAN_THREADS="${LEAN_NUM_THREADS:-8}"

if [[ ! -f "${PATCH_FILE}" ]]; then
  echo "ERROR: patch file not found: ${PATCH_FILE}" >&2
  exit 1
fi

if ! command -v lake >/dev/null 2>&1; then
  echo "ERROR: Lean 4 'lake' not found on PATH. Install elan (https://github.com/leanprover/elan) first." >&2
  exit 1
fi

if [[ ! -d "${TARGET_DIR}/.git" ]]; then
  echo "[1/4] Cloning Lachesis (${LACHESIS_REV}) into ${TARGET_DIR} ..."
  git clone "${LACHESIS_REPO}" "${TARGET_DIR}"
fi

cd "${TARGET_DIR}"
git fetch --all --tags >/dev/null 2>&1 || true
git checkout "${LACHESIS_REV}"

echo "[2/4] Applying ${PATCH_FILE} ..."
if git apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
  echo "Patch already applied."
else
  git apply "${PATCH_FILE}"
fi

cd "${TARGET_DIR}/Lachesis"
echo "[3/4] Fetching prebuilt Mathlib/dependency oleans (lake exe cache get) ..."
lake exe cache get || true

echo "[4/4] Building evtchk on CPU (LEAN_NUM_THREADS=${LEAN_THREADS}) ..."
LEAN_NUM_THREADS="${LEAN_THREADS}" nice -n 10 lake build evtchk

BIN_PATH="${TARGET_DIR}/Lachesis/.lake/build/bin/evtchk"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "ERROR: expected binary not produced at ${BIN_PATH}" >&2
  exit 1
fi

echo "SUCCESS: built patched evtchk at ${BIN_PATH}"
echo "Export CUDA_XRAY_EVTCHK=${BIN_PATH} or pass --evtchk-bin ${BIN_PATH}"
