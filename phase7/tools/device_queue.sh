#!/usr/bin/env bash
# Local device queue for phase 7 (Git Bash, from D:/Bee). Polls the training server for AIMET/QAT exports
# (<dir>/READY), pulls ONNX + QAIRT encodings, compiles with --quantization_overrides (build_variant.sh,
# OVERRIDES env), then on board .23: latency O3/O2 (keeps faster) + Video2 600 frames + eval (same chain as phase 6).
# After the server queue is done: QAT finalists + best PTQ on the other 4 videos.
# Waits for the phase-6 resume queue to finish first (one job on the board at a time).
# Start (PowerShell):
#   $cmd = 'cmd.exe /c start "bee7_dev" /min "C:\Program Files\Git\bin\bash.exe" -lc "cd /d/Bee && bash phase7/tools/device_queue.sh >> phase7/logs/device_stdout.log 2>&1"'
#   Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = 'D:\Bee' }
cd /d/Bee || exit 1
eval "$(sed -n '/^export MSYS_NO_PATHCONV/,/^log "QUEUE START/p' phase6/tools/overnight_queue.sh | sed '$d')"
LOG=phase7/QUEUE_LOG.md
L=phase7/logs; mkdir -p $L phase7/export
SRV=${GPU_SERVER:?set GPU_SERVER=<user>@<gpu-server>}; SR=sigM_ps/bee_qat/work
META=phase6/onnx/bee640_g12_meta.json      # G2 graph: same outputs/anchors, sigmoid_in_graph=true
have() { [ -f phase6/results/$1/$2/summary.json ]; }
ssrv() { ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 $SRV "$@"; }

log "QUEUE START phase7 device (board $DEV:$RB, server $SRV:$SR)"
for i in $(seq 1 240); do grep -q "QUEUE DONE (resume)" phase6/QUEUE_LOG.md && break; sleep 60; done
log "INFO  phase-6 resume queue finished; board free $(board_free_gb) GB"
SSH "mkdir -p $RB/ctx $RB/eval $RB/runs" && scp -q -o BatchMode=yes phase6/tools/board_run.sh $DEV:$RB/board_run.sh

device_one() {  # device_one <name> <server dir>
  local n=$1 sd=$2 ed=phase7/export/$1
  mkdir -p $ed
  step "pull export $n" $L/pullexp_$n.log scp -q -o BatchMode=yes "$SRV:$sd/$n.onnx" "$SRV:$sd/${n}_fixed.encodings" "$SRV:$sd/${n}_meta.json" $ed/ || return 1
  [ -f phase6/build/$n/${n}_O3.bin ] || step "build $n" $L/build_$n.log wsl.exe -d Ubuntu-22.04 -- env OVERRIDES=/mnt/d/Bee/$ed/${n}_fixed.encodings \
      bash /mnt/d/Bee/phase6/tools/build_variant.sh $n $ed/$n.onnx 8 || return 1
  push_inputs $V2 || return 1
  device_variant $n $META
}

# poll the server until its queue is done and every READY export has been run
for round in $(seq 1 600); do
  todo=$(ssrv "cd ~/$SR && ls -d ptq/export/*/READY qat/*/export/READY 2>/dev/null" | tr -d '\r')
  for r in $todo; do
    d=${r%/READY}
    if [[ $d == qat/*/export ]]; then n=${d#qat/}; n=${n%/export}; else n=${d#ptq/export/}; fi
    [ -f phase6/build/$n/best_O ] && continue
    [ -f $L/failed_$n ] && continue
    device_one $n "$SR/$d" || touch $L/failed_$n
    $PY phase6/tools/summarize.py > /dev/null 2>&1
  done
  ssrv "grep -q 'QUEUE DONE\|STOP' ~/$SR/QUEUE.md" && [ -z "$(ssrv "cd ~/$SR && ls -d ptq/export/*/READY qat/*/export/READY 2>/dev/null" | tr -d '\r' | while read r; do d=${r%/READY}; if [[ $d == qat/*/export ]]; then n=${d#qat/}; n=${n%/export}; else n=${d#ptq/export/}; fi; [ -f phase6/build/$n/best_O ] || [ -f $L/failed_$n ] || echo $n; done)" ] && break
  sleep 300
done
log "INFO  server queue done, all exports measured on Video2"

# other 4 videos for the deployable finalists (QAT runs + the best mixed-precision PTQ, if built)
FIN=$(ls -d phase6/build/qat*_* phase6/build/ptq_w8a8_*_head* phase6/build/ptq_w8a8_*_a16* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')
log "INFO  finalists on 4 more videos: $FIN"
SSH "rm -rf $RB/eval/$V2"
for v in $OTHERS; do
  todo=""
  for n in $FIN; do [ -f phase6/build/$n/best_O ] && ! have ${n}_O$(best_o $n)_dev $v && todo="$todo $n"; done
  [ -z "$todo" ] && continue
  push_inputs $v || continue
  for n in $todo; do
    SSH "[ -f $RB/ctx/$n/${n}_O$(best_o $n).bin ]" || push_dir phase6/build/$n $RB/ctx/$n ${n}_O$(best_o $n).bin > $L/repush_$n.log 2>&1
    device_acc $n $META $v
  done
  SSH "rm -rf $RB/eval/$v"
done
$PY phase6/tools/summarize.py > /dev/null 2>&1
log "INFO  board free at end $(board_free_gb) GB"
log "QUEUE DONE phase7 device -> phase6/results/SUMMARY.md"
