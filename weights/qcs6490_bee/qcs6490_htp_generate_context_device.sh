#!/usr/bin/env bash
# Optional: generate a QCS6490 HTP/V68 QNN context binary on the board.
set -euo pipefail

DEPLOY="${DEPLOY:-/trung/yolo_bee}"
QAIRT_ROOT="${QAIRT_ROOT:-$HOME/qairt/2.46.0.260424}"
QNN_TARGET="${QNN_TARGET:-aarch64-ubuntu-gcc9.4}"
HEXAGON_DIR="${HEXAGON_DIR:-hexagon-v68}"
QAIRT_BIN="${QAIRT_BIN:-$QAIRT_ROOT/bin/$QNN_TARGET}"
QAIRT_LIB="${QAIRT_LIB:-${QAIRT_LIB_DIR:-$QAIRT_ROOT/lib/$QNN_TARGET}}"
if [ -z "${QAIRT_DSP:-}" ]; then
  if [ -d "$DEPLOY/htp_lib" ]; then
    QAIRT_DSP="$DEPLOY/htp_lib"
  else
    QAIRT_DSP="$QAIRT_ROOT/lib/$HEXAGON_DIR/unsigned"
  fi
fi
MODEL_PREFIX="${MODEL_PREFIX:-best27_bee_raw_qcs6490_htp_v68_w8a8}"
MODEL_SO="${MODEL_SO:-$DEPLOY/lib$MODEL_PREFIX.so}"
BACKEND="${BACKEND:-$QAIRT_LIB/libQnnHtp.so}"
OUTPUT_DIR="${OUTPUT_DIR:-$DEPLOY/context_htp_v68}"
BINARY_FILE="${BINARY_FILE:-${MODEL_PREFIX}_context}"
LOG_LEVEL="${LOG_LEVEL:-}"
PLATFORM_OPTIONS="${PLATFORM_OPTIONS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export LD_LIBRARY_PATH="$DEPLOY:$DEPLOY/qnn_lib:$QAIRT_LIB:$QAIRT_DSP:/usr/lib:${LD_LIBRARY_PATH:-}"
export ADSP_LIBRARY_PATH="$QAIRT_DSP;/usr/lib/rfsa/adsp;/usr/lib/dsp/cdsp;/usr/lib/dsp${ADSP_LIBRARY_PATH:+;$ADSP_LIBRARY_PATH}"

[ -x "$QAIRT_BIN/qnn-context-binary-generator" ] || { echo "ERROR: missing qnn-context-binary-generator"; exit 1; }
[ -f "$MODEL_SO" ] || { echo "ERROR: model library not found: $MODEL_SO"; exit 1; }
[ -f "$BACKEND" ] || { echo "ERROR: HTP backend not found: $BACKEND"; exit 1; }

rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

args=(
  --model "$MODEL_SO" \
  --backend "$BACKEND" \
  --binary_file "$BINARY_FILE" \
  --output_dir "$OUTPUT_DIR"
)

if [ -n "$PLATFORM_OPTIONS" ]; then
  args+=(--platform_options "$PLATFORM_OPTIONS")
fi

if [ -n "$LOG_LEVEL" ]; then
  args+=(--log_level "$LOG_LEVEL")
fi

# shellcheck disable=SC2086
"$QAIRT_BIN/qnn-context-binary-generator" "${args[@]}" $EXTRA_ARGS

echo "Context output:"
find "$OUTPUT_DIR" -maxdepth 1 -type f -ls
