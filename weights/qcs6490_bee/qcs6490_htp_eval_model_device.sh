#!/usr/bin/env bash
# Run QCS6490 HTP/V68 bee raw-head QNN model library with qnn-net-run.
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
MODEL_LIB="${MODEL_LIB:-$DEPLOY/lib$MODEL_PREFIX.so}"
BACKEND="${BACKEND:-$QAIRT_LIB/libQnnHtp.so}"
INPUT_LIST="${INPUT_LIST:-$DEPLOY/data/video_inputs_letterbox/input_list_device.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-$DEPLOY/data/qnn_htp_v68_output}"
PERF_PROFILE="${PERF_PROFILE:-burst}"
PROFILING_LEVEL="${PROFILING_LEVEL:-basic}"
LOG_LEVEL="${LOG_LEVEL:-}"
PLATFORM_OPTIONS="${PLATFORM_OPTIONS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export LD_LIBRARY_PATH="$DEPLOY:$DEPLOY/qnn_lib:$QAIRT_LIB:$QAIRT_DSP:/usr/lib:${LD_LIBRARY_PATH:-}"
export ADSP_LIBRARY_PATH="$QAIRT_DSP;/usr/lib/rfsa/adsp;/usr/lib/dsp/cdsp;/usr/lib/dsp${ADSP_LIBRARY_PATH:+;$ADSP_LIBRARY_PATH}"

[ -x "$QAIRT_BIN/qnn-net-run" ] || { echo "ERROR: missing qnn-net-run: $QAIRT_BIN/qnn-net-run"; exit 1; }
[ -f "$BACKEND" ] || { echo "ERROR: HTP backend not found: $BACKEND"; exit 1; }
[ -f "$MODEL_LIB" ] || { echo "ERROR: model library not found: $MODEL_LIB"; exit 1; }
[ -f "$INPUT_LIST" ] || { echo "ERROR: input list not found: $INPUT_LIST"; exit 1; }

rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

echo "model      : $MODEL_LIB"
echo "backend    : $BACKEND"
echo "qnn_lib    : $QAIRT_LIB"
echo "htp_skel   : $QAIRT_DSP"
for lib in libQnnHtpPrepare.so libQnnHtpV68Stub.so; do
  for d in "$DEPLOY/qnn_lib" "$QAIRT_LIB"; do
    [ -f "$d/$lib" ] && { echo "$lib: $d/$lib"; break; }
  done
done
echo "input_list : $INPUT_LIST"
echo "output_dir : $OUTPUT_DIR"
echo "inputs     : $(wc -l < "$INPUT_LIST")"
first_input=$(sed -n '1s/^images:=//p' "$INPUT_LIST")
[ -n "$first_input" ] && [ -f "$first_input" ] && ls -lh "$first_input"

args=(
  --backend "$BACKEND"
  --model "$MODEL_LIB"
  --input_list "$INPUT_LIST"
  --output_dir "$OUTPUT_DIR"
  --perf_profile "$PERF_PROFILE"
  --profiling_level "$PROFILING_LEVEL"
)

if [ -n "$PLATFORM_OPTIONS" ]; then
  args+=(--platform_options "$PLATFORM_OPTIONS")
fi

if [ -n "$LOG_LEVEL" ]; then
  args+=(--log_level "$LOG_LEVEL")
fi

# shellcheck disable=SC2086
"$QAIRT_BIN/qnn-net-run" "${args[@]}" $EXTRA_ARGS

expected=$(wc -l < "$INPUT_LIST")
actual=$(find "$OUTPUT_DIR" -maxdepth 1 -type d -name 'Result_*' | wc -l)
echo "Result directories: $actual / $expected"
for name in output_s8 output_s16 output_s32; do
  count=$(find "$OUTPUT_DIR" -type f -name "$name.raw" | wc -l)
  echo "$name: $count / $expected"
done
[ -f "$OUTPUT_DIR/execution_metadata.yaml" ] && cat "$OUTPUT_DIR/execution_metadata.yaml" || true
