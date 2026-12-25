#!/usr/bin/env bash
# B4 profiling helpers (WSL, QAIRT 2.43), handbook 14.
#   bash optrace.sh ctx  <name> <O>          context with --profiling_level detailed --profiling_option optrace (+ schematic)
#   bash optrace.sh qhas <name> <O> <log>    qnn-profile-viewer optrace reader -> chrometrace + QHAS html/json
# Files: /mnt/d/Bee/phase6/build/<name>/optrace_O<O>/
set -uo pipefail
MODE=$1; NAME=$2; OPT=$3
Q=/mnt/d/qairt/2.43.0.260128
source ~/venv-qairt-243/bin/activate
set +u; source $Q/bin/envsetup.sh >/dev/null 2>&1; set -u
LIBH=$QNN_SDK_ROOT/lib/x86_64-linux-clang
B=~/bee6/build/$NAME
D=$B/optrace_O$OPT; OUT=/mnt/d/Bee/phase6/build/$NAME/optrace_O$OPT
mkdir -p $D $OUT
case $MODE in
  ctx)
    cd $D   # schematic is written to the cwd
    qnn-context-binary-generator --backend $LIBH/libQnnHtp.so --model $LIBH/libQnnModelDlc.so --dlc_path $B/${NAME}_quant.dlc \
      --config_file $B/ctx_O$OPT.json --binary_file ${NAME}_O${OPT}_optrace --output_dir . \
      --profiling_level detailed --profiling_option optrace > ctxgen.log 2>&1 || { echo OPTRACE_CTX_FAIL; tail -n 8 ctxgen.log; exit 1; }
    ls -la
    cp ${NAME}_O${OPT}_optrace.bin *schematic* ctxgen.log $OUT/
    echo OPTRACE_CTX_DONE ;;
  qhas)
    LOG=$4; cd $D
    cp "$LOG" ./qnn-profiling-data_0.log
    cat > profile-config.json <<'J'
{"features":{"enable_input_output_flow_events":true,"enable_sequencer_flow_events":true,"htp_json":true,"runtrace":true,
 "memory_info":true,"traceback":true,"qhas_schema":true,"qhas_json":true}}
J
    SCH=$(ls *schematic*.bin | head -n 1)
    qnn-profile-viewer --reader $LIBH/libQnnHtpOptraceProfilingReader.so --input_log qnn-profiling-data_0.log \
      --schematic $SCH --config ./profile-config.json --dlc $B/${NAME}_quant.dlc --output ./${NAME}_O${OPT}_chrometrace.json > viewer.log 2>&1 \
      || { echo QHAS_FAIL; tail -n 8 viewer.log; exit 1; }
    cp *qnn_htp_analysis_summary* viewer.log $OUT/ 2>/dev/null
    gzip -c ${NAME}_O${OPT}_chrometrace.json > $OUT/${NAME}_O${OPT}_chrometrace.json.gz
    ls $OUT; echo QHAS_DONE ;;
esac
