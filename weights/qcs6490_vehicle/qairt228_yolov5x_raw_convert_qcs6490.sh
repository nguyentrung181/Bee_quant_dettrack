#!/usr/bin/env bash
# Convert YOLOv5 raw-head ONNX to QNN source for QCS6490/edge experiments.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/d/Bee}"
QAIRT_ROOT="${QAIRT_ROOT:-/mnt/d/qairt/2.43.0.260128}"
QAIRT_BIN="${QAIRT_BIN:-$QAIRT_ROOT/bin/x86_64-linux-clang}"
QAIRT_LIB="${QAIRT_LIB:-$QAIRT_ROOT/lib/x86_64-linux-clang}"
MODEL_DIR="${MODEL_DIR:-$PROJECT_ROOT/weights/qcs6490_vehicle}"
ONNX_RAW="${ONNX_RAW:-$MODEL_DIR/yolov5x_raw_heads_640.onnx}"
META="${META:-$MODEL_DIR/yolov5x_raw_heads_640_meta.json}"
CAL_LIST_HOST="${CAL_LIST_HOST:-$MODEL_DIR/calib_inputs_letterbox_640/input_list.txt}"
CAL_LIST_WSL="${CAL_LIST_WSL:-$MODEL_DIR/calib_inputs_letterbox_640/input_list_wsl.txt}"
QNN_SRC_DIR="${QNN_SRC_DIR:-$MODEL_DIR/yolov5x_raw_qcs6490_htp_v68_qnn_src}"
ACT_BITWIDTH="${ACT_BITWIDTH:-16}"
WEIGHTS_BITWIDTH="${WEIGHTS_BITWIDTH:-8}"
QUANTIZE="${QUANTIZE:-1}"
if [ "$QUANTIZE" = "0" ]; then
  MODEL_PREFIX="${MODEL_PREFIX:-yolov5x_raw_qcs6490_fp32}"
else
  MODEL_PREFIX="${MODEL_PREFIX:-yolov5x_raw_qcs6490_w${WEIGHTS_BITWIDTH}a${ACT_BITWIDTH}}"
fi

export PATH="$QAIRT_BIN:$PATH"
export LD_LIBRARY_PATH="$QAIRT_LIB:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$QAIRT_ROOT/lib/python:${PYTHONPATH:-}"

[ -x "$QAIRT_BIN/qnn-onnx-converter" ] || { echo "ERROR: qnn-onnx-converter not found: $QAIRT_BIN"; exit 1; }
[ -f "$ONNX_RAW" ] || { echo "ERROR: ONNX not found: $ONNX_RAW"; exit 1; }
[ -f "$META" ] || { echo "ERROR: meta not found: $META"; exit 1; }
if [ "$QUANTIZE" != "0" ]; then
  [ -f "$CAL_LIST_HOST" ] || { echo "ERROR: calibration list not found: $CAL_LIST_HOST"; exit 1; }
fi

IMG_SIZE="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["img_size"])' "$META")"
python3 -c 'import sys, numpy, onnx, pandas; print("Python deps OK: numpy", numpy.__version__, "onnx", onnx.__version__, "pandas", pandas.__version__)'

if [ "${CLEAN:-1}" = "1" ]; then
  rm -rf "$QNN_SRC_DIR"
fi
mkdir -p "$QNN_SRC_DIR"

echo "=== qnn-onnx-converter YOLOv5 raw heads -> QNN source: $MODEL_PREFIX ==="
echo "input dims: 1,3,$IMG_SIZE,$IMG_SIZE"
if [ "$QUANTIZE" = "0" ]; then
  "$QAIRT_BIN/qnn-onnx-converter" \
    --input_network "$ONNX_RAW" \
    -d "images" "1,3,$IMG_SIZE,$IMG_SIZE" \
    --float_bitwidth 32 \
    -o "$QNN_SRC_DIR/$MODEL_PREFIX"
else
  sed -E 's#([A-Za-z]):/#/mnt/\L\1/#g' "$CAL_LIST_HOST" > "$CAL_LIST_WSL"
  "$QAIRT_BIN/qnn-onnx-converter" \
    --input_network "$ONNX_RAW" \
    -d "images" "1,3,$IMG_SIZE,$IMG_SIZE" \
    --input_list "$CAL_LIST_WSL" \
    --act_bitwidth "$ACT_BITWIDTH" \
    --weights_bitwidth "$WEIGHTS_BITWIDTH" \
    --bias_bitwidth 32 \
    --use_per_channel_quantization \
    --float_bitwidth 32 \
    -o "$QNN_SRC_DIR/$MODEL_PREFIX"
fi

cp "$QNN_SRC_DIR/$MODEL_PREFIX" "$QNN_SRC_DIR/$MODEL_PREFIX.cpp"
ls -lh "$QNN_SRC_DIR/$MODEL_PREFIX.cpp" "$QNN_SRC_DIR/$MODEL_PREFIX.bin"
echo "Convert done. Build with: MODEL_PREFIX=$MODEL_PREFIX bash weights/qcs6490_vehicle/qairt228_yolov5x_raw_build_so_ubuntu20_qcs6490.sh"


