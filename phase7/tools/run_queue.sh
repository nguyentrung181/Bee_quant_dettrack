#!/usr/bin/env bash
# Server queue (~/sigM_ps/bee_qat): AIMET PTQ (handbook 07) -> QAT W8A8 (handbook 07 QAT), sequential, one GPU job at a time.
# Each step logs to work/logs/<step>.log and one line to work/QUEUE.md; a finished export writes <dir>/READY for the local device queue.
# Start: cd ~/sigM_ps/bee_qat/tools && setsid nohup bash run_queue.sh > ../work/logs/queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")" || exit 1
PY=../../detect_audit/venv_qat/bin/python
W=../work; mkdir -p $W/logs
Q=$W/QUEUE.md
log() { echo "- $(date '+%F %T') $*" | tee -a $Q; }
step() {  # step <label> <cmd...>
  local label=$1; shift; local t0=$(date +%s)
  log "START $label"
  if "$@" > $W/logs/$label.log 2>&1; then
    log "OK    $label ($(( ($(date +%s) - t0) / 60 )) min) $(grep -E 'DONE|exported|SMOKE' $W/logs/$label.log | tail -n 2 | tr '\n' ' ' | cut -c1-300)"
    return 0
  fi
  log "FAIL  $label ($(( ($(date +%s) - t0) / 60 )) min): $(grep -v -E 'ModelPreparer|Quant - INFO' $W/logs/$label.log | tail -n 3 | tr '\n' ' ' | cut -c1-400)"
  return 1
}
ready() { [ -f "$1/$2.onnx" ] && [ -f "$1/$2_fixed.encodings" ] && date '+%F %T' > "$1/READY"; }

log "QUEUE START (AIMET PTQ -> QAT W8A8)"
# 1. precision sweep (resumable: finished configs are skipped)
step sweep $PY -u aimet_bee.py sweep
S=$($PY pick.py scheme 2>/dev/null | tail -n 1); S=${S:-tfe}
log "INFO  W8A8 calibration scheme by calib agreement: $S"

# 2. pure W8A8 PTQ export (device check of sim<->device match) + sensitivity + mixed precision
step export_w8a8_$S $PY -u aimet_bee.py export --name ptq_w8a8_$S --scheme $S && ready $W/ptq/export/ptq_w8a8_$S ptq_w8a8_$S
step sens_$S $PY -u aimet_bee.py sens --scheme $S
step mp_$S $PY -u aimet_bee.py mp --scheme $S --ks 1,2,4,8,16,32
for k in 4 16; do
  f=$($PY pick.py mp-names $k $S | tail -n 1)
  step export_mp_${S}_k$k $PY -u aimet_bee.py export --name ptq_w8a8_${S}_a16k$k --scheme $S --a16 $f \
    && ready $W/ptq/export/ptq_w8a8_${S}_a16k$k ptq_w8a8_${S}_a16k$k
done

# 3. QAT W8A8 (init = calibrated range-learning sim, same as PTQ tfe/tf state)
I=qat_tfe; [ "$S" = tf ] && I=qat_tf
step qat_smoke $PY -u qat_bee.py --name smoke --init $I --smoke || { log "STOP  QAT smoke failed"; exit 1; }
step qat1_range $PY -u qat_bee.py --name qat1_range --init $I --epochs 10 --lr 2e-5 --weight-lr 0 \
  && ready $W/qat/qat1_range/export qat1_range
step qat2_w1e6 $PY -u qat_bee.py --name qat2_w1e6 --init $I --epochs 10 --lr 2e-5 --weight-lr 1e-6 \
  && ready $W/qat/qat2_w1e6/export qat2_w1e6
log "QUEUE DONE"
