#!/usr/bin/env bash
# Phase 8 queue: YOLOv5x COCO (Ultralytics pretrained) on VNTraffic, QAIRT 2.43 context binaries, W8A16 and W8A8 (paper Table 4 setting).
#   fp32_g0                ORT on host (reference through the same decode/eval chain)
#   veh_v1_g0_w8a16        raw heads, QAIRT PTQ W8A16
#   veh_v2_g0_w8a8         raw heads, QAIRT PTQ W8A8
#   veh_v3_g2_w8a8_head10  + Sigmoid heads, pre-sigmoid head logits clamped to [-10,10] by a 3-tensor override (phase-7 finding)
#   bee_v8_g12_w8a8_head10 bee: same QAIRT-only head clamp on the phase-6 G1+G2 graph (does the fix need AIMET at all?) -> Video2
# Calibration: AICC22-Custom (200 frames, other dataset) for vehicle; phase-6 bee calib for bee.
# Waits for the phase-7 device queue (board + WSL builds) to finish first. Log: phase8/QUEUE_LOG.md, table: phase8/results/SUMMARY.md
# Start (PowerShell):
#   $cmd = 'cmd.exe /c start "bee8_veh" /min "C:\Program Files\Git\bin\bash.exe" -lc "cd /d/Bee && bash phase8/tools/vehicle_queue.sh >> phase8/logs/queue_stdout.log 2>&1"'
#   Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = 'D:\Bee' }
cd /d/Bee || exit 1
eval "$(sed -n '/^export MSYS_NO_PATHCONV/,/^log "QUEUE START/p' phase6/tools/overnight_queue.sh | sed '$d')"
LOG=phase8/QUEUE_LOG.md
L=phase8/logs; mkdir -p $L
VD=phase8/data/vntraffic_640_f32; VR=$RB/eval/VNTraffic; NV=510
WCAL=/mnt/d/Bee/phase8/data/calib_aicc22_640
OVR=/mnt/d/Bee/phase8/onnx/g2_head10_overrides.json
have8() { [ -f phase8/results/$1/VNTraffic/summary.json ]; }

push_vnt() {  # same as push_inputs_batches (15 gzipped frames per scp), for the 510 VNTraffic frames
  SSH "mkdir -p $VR"
  local have; have=$(SSH "cd $VR && ls -l | awk '\$5==4915200 {print \$NF}'" | tr -d '\r')
  local todo=() f i
  for f in $(cd $VD && ls img_*.raw); do grep -qx "$f" <<< "$have" || todo+=("$f"); done
  echo "to push: ${#todo[@]}"
  local T; T=$(mktemp -d)
  for ((i = 0; i < ${#todo[@]}; i += 15)); do
    tar -C $VD -cf - "${todo[@]:i:15}" | gzip -1 > $T/b_$i.tgz
    scp_retry $VR $T/b_$i.tgz && SSH "cd $VR && tar -xzf b_$i.tgz && rm -f b_$i.tgz" || { rm -rf $T; echo "batch $i failed"; return 1; }
    rm -f $T/b_$i.tgz
  done
  rm -rf $T
  local good; good=$(SSH "cd $VR && ls -l img_*.raw | awk '\$5==4915200' | wc -l" | tr -d '\r ')
  echo "verified $good/$NV"; [ "$good" = $NV ]
}

build8() {  # build8 <name> <onnx> <abw> <calib dir> [overrides]
  local n=$1 onnx=$2 abw=$3 cal=$4 ov=${5:-}
  if [ -f phase6/build/$n/${n}_O3.bin ] && [ -f phase6/build/$n/${n}_O2.bin ]; then log "SKIP  build $n (exists)"; return 0; fi
  step "build $n" $L/build_$n.log wsl.exe -d Ubuntu-22.04 -- env CALIB_DIR=$cal ${ov:+OVERRIDES=$ov} \
      bash /mnt/d/Bee/phase6/tools/build_variant.sh $n $onnx $abw \
    && grep -q BUILD_DONE $L/build_$n.log && [ -f phase6/build/$n/${n}_O3.bin ]
}

lat_pick() {  # lat_pick <name> <one input raw on board>: latency O3/O2, keep the faster context on the board
  local n=$1 raw=$2 o a2 a3 b=3
  need_space 2 || return 1
  step "push ctx $n" $L/pushctx_$n.log push_dir phase6/build/$n $RB/ctx/$n ${n}_O2.bin ${n}_O3.bin || return 1
  for o in 3 2; do
    step "latency $n O$o" $L/lat_${n}_O$o.log SSH "sh $RB/board_run.sh lat ${n}_O${o}_lat $RB/ctx/$n/${n}_O$o.bin $n $raw $LAT_N"
  done
  a2=$(accel_us $n 2); a3=$(accel_us $n 3)
  [ -n "$a2" ] && { [ -z "$a3" ] || [ "$a2" -lt "$a3" ]; } && b=2
  echo $b > phase6/build/$n/best_O
  log "INFO  $n faster context: O$b (accel O2=${a2:-?} us, O3=${a3:-?} us)"
  SSH "rm -f $RB/ctx/$n/${n}_O$((5 - b)).bin"
}

veh_variant() {  # veh_variant <name> <meta>
  local n=$1 meta=$2 o tag
  lat_pick $n $VR/img_0000.raw || return 1
  o=$(best_o $n); tag=${n}_O${o}_dev
  have8 $tag && return 0
  step "device acc $n O$o VNTraffic" $L/acc_$n.log SSH "sh $RB/board_run.sh acc ${tag}_VNTraffic $RB/ctx/$n/${n}_O$o.bin $n $VR" || return 1
  rm -rf phase8/runs/$tag
  step "pull $n" $L/pull_$n.log pull_dir $RB/runs/${tag}_VNTraffic/out phase8/runs/$tag || return 1
  SSH "rm -rf $RB/runs/${tag}_VNTraffic/out"
  step "eval $tag" $L/eval_$tag.log $PY phase8/tools/eval_vehicle.py --name $tag --results phase8/runs/$tag --meta $meta
}

log "QUEUE START phase8 vehicle (board $DEV:$RB)"
$PY phase8/tools/prep_vehicle.py > $L/prep.log 2>&1 || { log "FAIL  prep"; exit 1; }

# FP32 reference on the host (CPU only; runs while the board is still busy)
if ! have8 fp32_g0; then
  step "ort fp32_g0 VNTraffic" $L/ort_fp32_g0.log $PY phase6/tools/ort_run.py --onnx phase8/onnx/veh640_g0.onnx \
    --eval-dir $VD --out phase8/runs/fp32_g0 \
  && step "eval fp32_g0" $L/eval_fp32_g0.log $PY phase8/tools/eval_vehicle.py --name fp32_g0 --results phase8/runs/fp32_g0 \
    --meta phase8/onnx/veh640_g0_meta.json
fi

# board + WSL are shared with the phase-7 device queue: wait for it
for i in $(seq 1 720); do grep -q "QUEUE DONE phase7 device" phase7/QUEUE_LOG.md 2>/dev/null && break; sleep 60; done
log "INFO  phase-7 device queue finished (or 12 h wait over); board free $(board_free_gb) GB"
SSH "mkdir -p $RB/ctx $RB/eval $RB/runs" && scp -q -o BatchMode=yes phase6/tools/board_run.sh $DEV:$RB/board_run.sh

build8 veh_v1_g0_w8a16       phase8/onnx/veh640_g0.onnx 16 $WCAL
build8 veh_v2_g0_w8a8        phase8/onnx/veh640_g0.onnx 8  $WCAL
build8 veh_v3_g2_w8a8_head10 phase8/onnx/veh640_g2.onnx 8  $WCAL $OVR
need_space 4 && step "push inputs VNTraffic" $L/push_VNTraffic.log push_vnt
for n in veh_v1_g0_w8a16 veh_v2_g0_w8a8 veh_v3_g2_w8a8_head10; do
  [ -f phase6/build/$n/${n}_O3.bin ] || continue
  g=g0; [[ $n == *_g2_* ]] && g=g2
  veh_variant $n phase8/onnx/veh640_${g}_meta.json
  SSH "rm -rf $RB/ctx/$n"
done
SSH "rm -rf $VR"

# bee: QAIRT-only head clamp (no AIMET), phase-6 G1+G2 graph and calib -> Video2 like phase 6
if build8 bee_v8_g12_w8a8_head10 phase6/onnx/bee640_g12.onnx 8 /mnt/d/Bee/phase6/data/calib_640 $OVR; then
  L=phase6/logs push_inputs $V2 && L=phase6/logs device_variant bee_v8_g12_w8a8_head10 phase6/onnx/bee640_g12_meta.json
  SSH "rm -rf $RB/eval/$V2 $RB/ctx/bee_v8_g12_w8a8_head10"
  $PY phase6/tools/summarize.py > /dev/null 2>&1
fi
$PY phase8/tools/eval_vehicle.py --summarize > /dev/null 2>&1
log "INFO  board free at end $(board_free_gb) GB"
log "QUEUE DONE phase8 vehicle -> phase8/results/SUMMARY.md"
