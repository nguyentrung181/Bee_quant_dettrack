#!/usr/bin/env bash
# Re-evaluate VNTraffic on the 501 annotated frames (GT frames 0-500). Until 2026-11-10 the evaluation used 510 frames,
# so ~300 detections per model on the 9 unannotated frames were counted as false positives and TrackEval ran on 510 frames.
# Host only (raw outputs on disk). Old results -> phase9/backup_vnt510/. Then the swap tests + OC-SORT sweep, then summaries.
cd /d/Bee || exit 1
PY=.venv/Scripts/python.exe
LOG=phase9/QUEUE_LOG.md; L=phase9/logs
log() { echo "- $(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG; }
B=phase9/backup_vnt510
if [ ! -d $B ]; then
  mkdir -p $B && cp -r phase8/results $B/phase8_results && cp phase9/results/veh_track_analysis.* $B/
fi
log "QUEUE START VNTraffic re-eval on 501 annotated frames (old 510-frame results in $B)"
for spec in "fp32_g0 g0" "veh_v1_g0_w8a16_O2_dev g0" "veh_v2_g0_w8a8_O2_dev g0" "veh_v3_g2_w8a8_head10_O2_dev g2"; do
  set -- $spec
  rm -rf Track_Eval/data_phase8/$1
  if $PY phase8/tools/eval_vehicle.py --name $1 --results phase8/runs/$1 --meta phase8/onnx/veh640_$2_meta.json --frames 501 \
       > $L/reeval501_$1.log 2>&1; then
    log "OK    VNTraffic 501f $1 $(grep -h '^SUMMARY' $L/reeval501_$1.log | cut -c1-300)"
  else
    log "FAIL  VNTraffic 501f $1: $(tail -n 3 $L/reeval501_$1.log | tr '\n' ' ' | cut -c1-300)"
  fi
  $PY phase9/tools/summary9.py > /dev/null 2>&1
done
rm -rf Track_Eval/data_phase9_veh
if $PY phase9/tools/veh_track_analysis.py > $L/reeval501_analysis.log 2>&1; then
  log "OK    VNTraffic 501f analysis (swap tests + OC-SORT sweep)"
else
  log "FAIL  VNTraffic 501f analysis: $(tail -n 3 $L/reeval501_analysis.log | tr '\n' ' ' | cut -c1-300)"
fi
$PY phase9/tools/summary9.py > /dev/null 2>&1
$PY phase9/tools/make_tex_tables.py > /dev/null 2>&1
log "QUEUE DONE VNTraffic re-eval 501 frames"
