#!/usr/bin/env sh
# Probe a QCS6490 board for QAIRT/QNN HTP/V68 deployment.
set -eu

DEPLOY="${DEPLOY:-/trung/yolo_bee}"
QAIRT_ROOT="${QAIRT_ROOT:-}"
if [ -z "$QAIRT_ROOT" ]; then
  for d in "$HOME/qairt/2.46.0.260424" "/root/qairt/2.46.0.260424" "$DEPLOY/qairt/2.46.0.260424"; do
    [ -d "$d" ] && { QAIRT_ROOT="$d"; break; }
  done
fi
QNN_TARGET="${QNN_TARGET:-aarch64-ubuntu-gcc9.4}"
HEXAGON_DIR="${HEXAGON_DIR:-hexagon-v68}"
MODEL_PREFIX="${MODEL_PREFIX:-best27_bee_raw_qcs6490_htp_v68_w8a8}"
MODEL_SO="${MODEL_SO:-$DEPLOY/lib$MODEL_PREFIX.so}"

QAIRT_BIN_DIR="${QAIRT_BIN_DIR:-}"
QAIRT_LIB_DIR="${QAIRT_LIB_DIR:-}"
QAIRT_DSP_DIR="${QAIRT_DSP_DIR:-}"
[ -n "$QAIRT_ROOT" ] && [ -z "$QAIRT_BIN_DIR" ] && QAIRT_BIN_DIR="$QAIRT_ROOT/bin/$QNN_TARGET"
[ -d "$DEPLOY/qnn_lib" ] && [ -z "$QAIRT_LIB_DIR" ] && QAIRT_LIB_DIR="$DEPLOY/qnn_lib"
[ -n "$QAIRT_ROOT" ] && [ -z "$QAIRT_LIB_DIR" ] && QAIRT_LIB_DIR="$QAIRT_ROOT/lib/$QNN_TARGET"
if [ -z "$QAIRT_DSP_DIR" ]; then
  if [ -d "$DEPLOY/htp_lib" ]; then
    QAIRT_DSP_DIR="$DEPLOY/htp_lib"
  elif [ -n "$QAIRT_ROOT" ]; then
    QAIRT_DSP_DIR="$QAIRT_ROOT/lib/$HEXAGON_DIR/unsigned"
  fi
fi

export LD_LIBRARY_PATH="${DEPLOY:+$DEPLOY:$DEPLOY/qnn_lib:}${QAIRT_LIB_DIR:+$QAIRT_LIB_DIR:}${QAIRT_DSP_DIR:+$QAIRT_DSP_DIR:}${LD_LIBRARY_PATH:-}"
export ADSP_LIBRARY_PATH="${QAIRT_DSP_DIR:+$QAIRT_DSP_DIR;}/usr/lib/rfsa/adsp;/usr/lib/dsp/cdsp;/usr/lib/dsp${ADSP_LIBRARY_PATH:+;$ADSP_LIBRARY_PATH}"

find_tool() {
  name="$1"
  if [ -n "$QAIRT_BIN_DIR" ] && [ -x "$QAIRT_BIN_DIR/$name" ]; then
    printf '%s\n' "$QAIRT_BIN_DIR/$name"
    return 0
  fi
  command -v "$name" 2>/dev/null || true
}

find_lib() {
  name="$1"
  if [ -n "$QAIRT_LIB_DIR" ] && [ -f "$QAIRT_LIB_DIR/$name" ]; then
    printf '%s\n' "$QAIRT_LIB_DIR/$name"
    return 0
  fi
  for d in /usr/lib /usr/lib64 /usr/lib/aarch64-linux-gnu /lib /lib64 /lib/aarch64-linux-gnu "$DEPLOY" "$DEPLOY/lib"; do
    [ -f "$d/$name" ] && { printf '%s\n' "$d/$name"; return 0; }
  done
  return 1
}

echo "=== OS / CPU ==="
uname -a || true
[ -f /etc/os-release ] && cat /etc/os-release || true
getconf GNU_LIBC_VERSION 2>/dev/null || true

echo
echo "=== QAIRT env ==="
[ -n "$QAIRT_ROOT" ] && echo "QAIRT_ROOT: $QAIRT_ROOT" || echo "QAIRT_ROOT: not set/found"
echo "QNN_TARGET: $QNN_TARGET"
[ -n "$QAIRT_BIN_DIR" ] && echo "QAIRT_BIN_DIR: $QAIRT_BIN_DIR"
[ -n "$QAIRT_LIB_DIR" ] && echo "QAIRT_LIB_DIR: $QAIRT_LIB_DIR"
[ -n "$QAIRT_DSP_DIR" ] && echo "QAIRT_DSP_DIR: $QAIRT_DSP_DIR"
echo "ADSP_LIBRARY_PATH: $ADSP_LIBRARY_PATH"

echo
echo "=== QNN tools/libs ==="
QNN_NET_RUN="$(find_tool qnn-net-run)"
QNN_CONTEXT_GEN="$(find_tool qnn-context-binary-generator)"
QNN_PLATFORM_VALIDATOR="$(find_tool qnn-platform-validator)"
[ -n "$QNN_NET_RUN" ] && echo "qnn-net-run: $QNN_NET_RUN" || echo "MISSING: qnn-net-run"
[ -n "$QNN_CONTEXT_GEN" ] && echo "qnn-context-binary-generator: $QNN_CONTEXT_GEN" || echo "MISSING: qnn-context-binary-generator"
[ -n "$QNN_PLATFORM_VALIDATOR" ] && echo "qnn-platform-validator: $QNN_PLATFORM_VALIDATOR" || echo "WARN: qnn-platform-validator not found"
QNN_HTP="$(find_lib libQnnHtp.so || true)"
[ -n "$QNN_HTP" ] && echo "libQnnHtp.so: $QNN_HTP" || echo "MISSING: libQnnHtp.so"

echo
echo "=== Model library dependency check ==="
if [ -f "$MODEL_SO" ]; then
  echo "model: $MODEL_SO"
  file "$MODEL_SO" || true
  readelf -d "$MODEL_SO" 2>/dev/null | grep NEEDED || true
  ldd "$MODEL_SO" 2>/dev/null || true
else
  echo "WARN: model library not found yet: $MODEL_SO"
fi

echo
echo "=== DSP/HTP validator ==="
if [ -n "$QNN_PLATFORM_VALIDATOR" ]; then
  "$QNN_PLATFORM_VALIDATOR" --backend dsp --testBackend || true
else
  echo "SKIP: qnn-platform-validator missing"
fi

echo
echo "Probe complete."
