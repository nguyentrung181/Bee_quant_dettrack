#!/usr/bin/env bash
# Re-run decode -> detection eval -> OC-SORT -> TrackEval for every result in the paper tables after the OCM fix
# (Yolov5_StrongSORT_OSNet/trackers/ocsort/association.py, 2026-11-10: the direction cost was multiplied by the class
# column = 0, so OCM was disabled). Host only, from the raw outputs already on disk. Old results are backed up first.
# Two lanes: bee (phase6/results) and vehicle (phase8/results + the VNTraffic analysis). SUMMARY.md after every eval.
cd /d/Bee || exit 1
PY=.venv/Scripts/python.exe
LOG=phase9/QUEUE_LOG.md; L=phase9/logs
log() { echo "- $(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG; }
B=phase9/backup_ocm_bug
if [ ! -d $B ]; then
  mkdir -p $B/phase6_results $B/phase8_results
  for t in fp32_g0 v1_g0_w8a16_O2_dev bee_v8_g12_w8a8_head10_O2_dev ptq_w8a8_tfe_head10_O2_dev v3_g12_w8a8_O2_dev fp32_320_g0 \
           b320_v1_g0_w8a16_O2_dev b320_v3_g12_w8a8_O2_dev b320_v8_g12_w8a8_head10_O2_dev; do cp -r phase6/results/$t $B/phase6_results/; done
  cp -r phase8/results/* $B/phase8_results/
  cp phase9/results/veh_track_analysis.* phase9/results/SUMMARY.md $B/
fi
log "QUEUE START retrack (OCM fix), old results in $B"
V=(2022-04-04-10-00 2022-04-05-08-00 2022-04-05-10-30 2022-04-06-10-30 2022-04-08-12-30)
M0=phase6/onnx/bee640_g0_meta.json; M12=phase6/onnx/bee640_g12_meta.json
M320_0=phase9/onnx/bee320_g0_meta.json; M320_12=phase9/onnx/bee320_g12_meta.json
E320=phase9/data/eval_320_f32/2022-04-05-08-00

bee() {  # bee <tag> <video> <meta> [eval dir]
  local t=$1 v=$2 m=$3 ev=${4:-}
  if $PY phase6/tools/eval_variant.py --name $t --results phase6/runs/$t/$v --meta $m --video $v --frames 600 ${ev:+--eval-dir $ev} \
       > $L/retrack_${t}_$v.log 2>&1; then
    log "OK    retrack $t $v $(grep -h '^SUMMARY' $L/retrack_${t}_$v.log | cut -c1-300)"
  else
    log "FAIL  retrack $t $v: $(tail -n 3 $L/retrack_${t}_$v.log | tr '\n' ' ' | cut -c1-300)"
  fi
  $PY phase9/tools/summary9.py > /dev/null 2>&1
}

bee_lane() {
  for v in "${V[@]}"; do
    bee fp32_g0 $v $M0
    bee v1_g0_w8a16_O2_dev $v $M0
    bee bee_v8_g12_w8a8_head10_O2_dev $v $M12
    bee ptq_w8a8_tfe_head10_O2_dev $v $M12
  done
  bee v3_g12_w8a8_O2_dev 2022-04-05-08-00 $M12
  bee fp32_320_g0 2022-04-05-08-00 $M320_0 $E320
  bee b320_v1_g0_w8a16_O2_dev 2022-04-05-08-00 $M320_0 $E320
  bee b320_v3_g12_w8a8_O2_dev 2022-04-05-08-00 $M320_12 $E320
  bee b320_v8_g12_w8a8_head10_O2_dev 2022-04-05-08-00 $M320_12 $E320
  log "INFO  retrack bee lane done"
}

veh_lane() {
  for spec in "fp32_g0 g0" "veh_v1_g0_w8a16_O2_dev g0" "veh_v2_g0_w8a8_O2_dev g0" "veh_v3_g2_w8a8_head10_O2_dev g2"; do
    set -- $spec
    if $PY phase8/tools/eval_vehicle.py --name $1 --results phase8/runs/$1 --meta phase8/onnx/veh640_$2_meta.json \
         > $L/retrack_veh_$1.log 2>&1; then
      log "OK    retrack VNTraffic $1 $(grep -h '^SUMMARY' $L/retrack_veh_$1.log | cut -c1-300)"
    else
      log "FAIL  retrack VNTraffic $1: $(tail -n 3 $L/retrack_veh_$1.log | tr '\n' ' ' | cut -c1-300)"
    fi
    $PY phase9/tools/summary9.py > /dev/null 2>&1
  done
  if $PY phase9/tools/veh_track_analysis.py > $L/retrack_veh_analysis.log 2>&1; then
    log "OK    retrack VNTraffic analysis (swap tests + OC-SORT sweep)"
  else
    log "FAIL  retrack VNTraffic analysis: $(tail -n 3 $L/retrack_veh_analysis.log | tr '\n' ' ' | cut -c1-300)"
  fi
  $PY phase9/tools/summary9.py > /dev/null 2>&1
  log "INFO  retrack vehicle lane done"
}

bee_lane &
veh_lane &
wait
$PY phase9/tools/summary9.py > /dev/null 2>&1
log "QUEUE DONE retrack (OCM fix) -> phase9/results/SUMMARY.md"
