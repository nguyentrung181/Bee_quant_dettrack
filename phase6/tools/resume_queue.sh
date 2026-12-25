#!/usr/bin/env bash
# Resume after the 2026-11-06 overnight run: reuses all functions/config of overnight_queue.sh, runs only what is missing.
#  - v4 (CLE) / v5 (percentile): failed to build (envsetup.sh saw the quantizer args; fixed in build_variant.sh)
#  - Stage 2 videos whose upload failed (now gzipped 15-frame batches)
#  - Stage 3 optrace for the best W8A8 if it changed
# Every (variant, video) pair that already has results/<tag>/<video>/summary.json is skipped.
cd /d/Bee || exit 1
eval "$(sed -n '/^export MSYS_NO_PATHCONV/,/^log "QUEUE START/p' phase6/tools/overnight_queue.sh | sed '$d')"

have() { [ -f phase6/results/$1/$2/summary.json ]; }   # have <tag> <video>

log "QUEUE START resume (board $DEV:$RB)"
SSH "mkdir -p $RB/ctx $RB/eval $RB/runs" && scp -q -o BatchMode=yes phase6/tools/board_run.sh $DEV:$RB/board_run.sh \
  || { log "FAIL  board not reachable, stopping"; exit 1; }
log "INFO  board free $(board_free_gb) GB; other qnn-net-run: $(SSH 'ps | grep qnn-net-run | grep -v grep | wc -l')"

# ---- Stage 1 leftovers (need Video2 on the board) ----
push_inputs $V2
variant v4_g12_w8a8_cle  bee640_g12 8 --apply_algorithms cle
variant v5_g12_w8a8_pct  bee640_g12 8 --act_quantizer_calibration percentile --percentile_calibration_value 99.99
$PY phase6/tools/summarize.py > /dev/null 2>&1
log "STAGE1 (resume) DONE"

# ---- Stage 2 leftovers ----
BEST=$($PY phase6/tools/summarize.py --best-a8 | sed -E 's/_O[23]_dev.*//' | tr -d '\r')
log "INFO  best W8A8 on Video2: ${BEST:-none}"
FIN="v1_g0_w8a16 v2_g12_w8a16 $BEST"
SSH "rm -rf $RB/eval/$V2"
for v in $OTHERS; do
  todo=""
  for n in $FIN; do [ -f phase6/build/$n/best_O ] && ! have ${n}_O$(best_o $n)_dev $v && todo="$todo $n"; done
  if [ -n "$todo" ]; then
    push_inputs $v || continue
    for n in $todo; do
      g=bee640_g12; [[ $n == *_g0_* ]] && g=bee640_g0; [[ $n == *_g1_* ]] && g=bee640_g1
      device_acc $n phase6/onnx/${g}_meta.json $v
    done
    SSH "rm -rf $RB/eval/$v"
  fi
  have fp32_g0 $v && continue
  step "ort fp32_g0 $v" $L/ort_fp32_g0_$v.log $PY phase6/tools/ort_run.py --onnx phase6/onnx/bee640_g0.onnx \
    --eval-dir phase6/data/eval_640_f32/$v --out phase6/runs/fp32_g0/$v \
  && step "eval fp32_g0 $v" $L/eval_fp32_g0_$v.log $PY phase6/tools/eval_variant.py --name fp32_g0 \
    --results phase6/runs/fp32_g0/$v --meta phase6/onnx/bee640_g0_meta.json --video $v --frames 600
done
$PY phase6/tools/summarize.py > /dev/null 2>&1
log "STAGE2 (resume) DONE"

# ---- Stage 3: optrace for a new best W8A8 ----
if [ -n "$BEST" ] && [ -f phase6/build/$BEST/best_O ] && ! ls phase6/build/$BEST/optrace_O*/*analysis_summary.json > /dev/null 2>&1; then
  n=$BEST; o=$(best_o $n); OD=phase6/build/$n/optrace_O$o
  push_inputs $V2
  step "optrace ctx $n O$o" $L/optctx_$n.log wslb /mnt/d/Bee/phase6/tools/optrace.sh ctx $n $o \
  && push_file $OD/${n}_O${o}_optrace.bin $RB/ctx/$n > $L/push_optrace_$n.log 2>&1 \
  && step "optrace run $n O$o" $L/optrun_$n.log SSH "K=/var/roothome/AI/dung/qnn243_kit; export LD_LIBRARY_PATH=\$K/lib ADSP_LIBRARY_PATH=\"\$K/dsp;/usr/lib/rfsa/adsp;/dsp/cdsp;/dsp\"; \
    cd $RB/runs/${n}_O${o}_lat && rm -rf opt && echo $RB/eval/$V2/img_0000.raw > one.txt && \
    \$K/bin/qnn-net-run --backend \$K/lib/libQnnHtp.so --retrieve_context $RB/ctx/$n/${n}_O${o}_optrace.bin --config_file rt.json \
      --input_list one.txt --output_dir opt --perf_profile burst --num_inferences 2 --profiling_level detailed --profiling_option optrace && ls -la opt" \
  && scp -q -o BatchMode=yes $DEV:$RB/runs/${n}_O${o}_lat/opt/qnn-profiling-data_0.log $OD/qnn-profiling-data_0.log \
  && step "qhas $n O$o" $L/qhas_$n.log wslb /mnt/d/Bee/phase6/tools/optrace.sh qhas $n $o /mnt/d/Bee/$OD/qnn-profiling-data_0.log
  SSH "rm -f $RB/ctx/$n/${n}_O${o}_optrace.bin; rm -rf $RB/eval/$V2"
fi
log "INFO  board free at end $(board_free_gb) GB"
$PY phase6/tools/summarize.py > /dev/null 2>&1
log "QUEUE DONE (resume) -> phase6/results/SUMMARY.md"
