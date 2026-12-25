#!/usr/bin/env bash
# Build aarch64 QNN model .so for QCS6490 from YOLOv5 QNN .cpp/.bin.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/d/Bee}"
QAIRT_ROOT="${QAIRT_ROOT:-/mnt/d/qairt/2.43.0.260128}"
QAIRT_BIN="${QAIRT_BIN:-$QAIRT_ROOT/bin/x86_64-linux-clang}"
QAIRT_LIB="${QAIRT_LIB:-$QAIRT_ROOT/lib/x86_64-linux-clang}"
MODEL_DIR="${MODEL_DIR:-$PROJECT_ROOT/weights/qcs6490_vehicle}"
MODEL_PREFIX="${MODEL_PREFIX:-yolov5x_raw_qcs6490_w8a16}"
QNN_SRC_DIR="${QNN_SRC_DIR:-$MODEL_DIR/yolov5x_raw_qcs6490_htp_v68_qnn_src}"
QNN_LIBS_DIR="${QNN_LIBS_DIR:-$MODEL_DIR/yolov5x_raw_qcs6490_htp_v68_qnn_libs}"

export PATH="$QAIRT_BIN:$PATH"
export LD_LIBRARY_PATH="$QAIRT_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$QAIRT_ROOT/lib/python:${PYTHONPATH:-}"
export QNN_AARCH64_UBUNTU_GCC_94="${QNN_AARCH64_UBUNTU_GCC_94:-/}"

[ -x "$QAIRT_BIN/qnn-model-lib-generator" ] || { echo "ERROR: qnn-model-lib-generator not found: $QAIRT_BIN"; exit 1; }
[ -f "$QNN_SRC_DIR/$MODEL_PREFIX.cpp" ] || { echo "ERROR: missing QNN cpp: $QNN_SRC_DIR/$MODEL_PREFIX.cpp"; exit 1; }
[ -f "$QNN_SRC_DIR/$MODEL_PREFIX.bin" ] || { echo "ERROR: missing QNN bin: $QNN_SRC_DIR/$MODEL_PREFIX.bin"; exit 1; }
[ -x "${QNN_AARCH64_UBUNTU_GCC_94}/usr/bin/aarch64-linux-gnu-g++" ] || { echo "ERROR: missing aarch64-linux-gnu-g++"; exit 1; }

if [ "${CLEAN_LIBS:-0}" = "1" ]; then
  rm -rf "$QNN_LIBS_DIR"
fi
mkdir -p "$QNN_LIBS_DIR"
"$QAIRT_BIN/qnn-model-lib-generator" \
  -c "$QNN_SRC_DIR/$MODEL_PREFIX.cpp" \
  -b "$QNN_SRC_DIR/$MODEL_PREFIX.bin" \
  -t "aarch64-ubuntu-gcc9.4" \
  -l "$MODEL_PREFIX" \
  -o "$QNN_LIBS_DIR"

MODEL_SO="$QNN_LIBS_DIR/aarch64-ubuntu-gcc9.4/lib$MODEL_PREFIX.so"
file "$MODEL_SO"
readelf --version-info "$MODEL_SO" | grep -o 'GLIBC_[0-9.]*' | sort -Vu || true
echo "Build done: $MODEL_SO"



