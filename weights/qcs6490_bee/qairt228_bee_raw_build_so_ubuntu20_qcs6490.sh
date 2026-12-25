#!/usr/bin/env bash
# Build aarch64 QNN model .so for QCS6490 from bee QNN .cpp/.bin.
# Run on Ubuntu 20.04/gcc9 so the output is compatible with board glibc 2.31.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/d/Bee}"
QAIRT_ROOT="${QAIRT_ROOT:-/mnt/d/qairt/2.46.0.260424}"
QAIRT_BIN="${QAIRT_BIN:-$QAIRT_ROOT/bin/x86_64-linux-clang}"
QAIRT_LIB="${QAIRT_LIB:-$QAIRT_ROOT/lib/x86_64-linux-clang}"
MODEL_DIR="$PROJECT_ROOT/weights/qcs6490_bee"
ACT_BITWIDTH="${ACT_BITWIDTH:-8}"
WEIGHTS_BITWIDTH="${WEIGHTS_BITWIDTH:-8}"
MODEL_PREFIX="${MODEL_PREFIX:-best27_bee_raw_qcs6490_htp_v68_w${WEIGHTS_BITWIDTH}a${ACT_BITWIDTH}}"
QNN_SRC_DIR="${QNN_SRC_DIR:-$MODEL_DIR/best27_bee_raw_qcs6490_htp_v68_qnn_src}"
QNN_LIBS_DIR="${QNN_LIBS_DIR:-$MODEL_DIR/best27_bee_raw_qcs6490_htp_v68_qnn_libs}"

export PATH="$QAIRT_BIN:$PATH"
export LD_LIBRARY_PATH="$QAIRT_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$QAIRT_ROOT/lib/python:${PYTHONPATH:-}"
export QNN_AARCH64_UBUNTU_GCC_94="${QNN_AARCH64_UBUNTU_GCC_94:-/}"

[ -x "$QAIRT_BIN/qnn-model-lib-generator" ] || { echo "ERROR: qnn-model-lib-generator not found: $QAIRT_BIN"; exit 1; }
[ -f "$QNN_SRC_DIR/$MODEL_PREFIX.cpp" ] || { echo "ERROR: missing QNN cpp. Run qairt228_bee_raw_convert_qcs6490.sh first."; exit 1; }
[ -f "$QNN_SRC_DIR/$MODEL_PREFIX.bin" ] || { echo "ERROR: missing QNN bin. Run qairt228_bee_raw_convert_qcs6490.sh first."; exit 1; }
[ -x "${QNN_AARCH64_UBUNTU_GCC_94}/usr/bin/aarch64-linux-gnu-g++" ] || { echo "ERROR: missing aarch64-linux-gnu-g++"; exit 1; }

echo "=== Build environment ==="
if command -v lsb_release >/dev/null 2>&1; then
  lsb_release -ds || true
elif [ -f /etc/os-release ]; then
  . /etc/os-release
  echo "${PRETTY_NAME:-unknown Linux}"
fi
echo "glibc: $(getconf GNU_LIBC_VERSION 2>/dev/null || echo unknown)"
"${QNN_AARCH64_UBUNTU_GCC_94}/usr/bin/aarch64-linux-gnu-g++" --version | head -n 1

if [ "${CLEAN_LIBS:-0}" = "1" ]; then
  rm -rf "$QNN_LIBS_DIR"
fi
mkdir -p "$QNN_LIBS_DIR"

echo "=== qnn-model-lib-generator -> aarch64 model library ==="
"$QAIRT_BIN/qnn-model-lib-generator" \
  -c "$QNN_SRC_DIR/$MODEL_PREFIX.cpp" \
  -b "$QNN_SRC_DIR/$MODEL_PREFIX.bin" \
  -t "aarch64-ubuntu-gcc9.4" \
  -l "$MODEL_PREFIX" \
  -o "$QNN_LIBS_DIR"

MODEL_SO="$QNN_LIBS_DIR/aarch64-ubuntu-gcc9.4/lib$MODEL_PREFIX.so"
file "$MODEL_SO"
readelf --version-info "$MODEL_SO" | grep -o 'GLIBC_[0-9.]*' | sort -Vu || true
if readelf --version-info "$MODEL_SO" | grep -q 'GLIBC_2\.3[2-9]\|GLIBC_[3-9]'; then
  echo "ERROR: output .so requires glibc newer than board glibc 2.31." >&2
  echo "Run this script inside WSL Ubuntu-20.04 with gcc-9." >&2
  exit 1
fi

echo "Build done: $MODEL_SO"

