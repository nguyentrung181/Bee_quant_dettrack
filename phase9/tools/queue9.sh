#!/usr/bin/env bash
# Phase 9 queue: fill the gaps for the paper revision (log phase9/QUEUE_LOG.md, table phase9/results/SUMMARY.md).
#  T1 Video2 @320: FP32 (ORT), W8A16, W8A8 quick PTQ (min-max), W8A8 head-fix (QAIRT-only clamp of the 3 head logits)
#     (the 640 rows already exist: fp32_g0, v1_g0_w8a16, v3_g12_w8a8, bee_v8_g12_w8a8_head10)
#  T2 5 videos @640: FP32 + W8A16 on Video5, W8A8 head-fix (bee_v8) on Video1/3/4/5
#  T4 board CPU latency of read/preprocess/postprocess/OC-SORT (bee 320, bee 640, vehicle 640) + qnn-net-run peak RSS
#     + battery-rail power idle vs. inference (indicative)
# VNTraffic analysis (reviewers' IDSW question) runs on the host separately: phase9/tools/veh_track_analysis.py
# Board .23 reboots under full-speed transfers: every transfer is capped (scp -l), as in phase8/tools/vehicle_queue.sh.
cd /d/Bee || exit 1
eval "$(sed -n '/^export MSYS_NO_PATHCONV/,/^log "QUEUE START/p' phase6/tools/overnight_queue.sh | sed '$d')"
LOG=phase9/QUEUE_LOG.md
L=phase9/logs; mkdir -p $L
SCP_LIMIT=${SCP_LIMIT:-16000}
wait_board() { local k; for k in $(seq 1 60); do SSH true 2>/dev/null && return 0; sleep 30; done; return 1; }
scp_retry() {
  local dst=$1; shift
  for a in 1 2 3 4 5 6 7 8; do
    wait_board || return 1
    timeout 180 scp -q -l $SCP_LIMIT -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=5 -o ServerAliveCountMax=6 "$@" $DEV:$dst/ 2>/dev/null && return 0
    sleep 5
  done
  return 1
}
pull_dir() {
  local t=/tmp/pull_$$.tar; mkdir -p "$2" || return 1
  SSH "cd $1 && tar -cf $t ." || return 1
  local want; want=$(SSH "md5sum $t" | cut -c1-32)
  for a in 1 2 3 4 5; do
    wait_board || return 1
    timeout 1800 scp -q -l $SCP_LIMIT -o BatchMode=yes -o ConnectTimeout=15 $DEV:$t "$2/.pull.tar" 2>/dev/null
    [ "$(md5sum "$2/.pull.tar" 2>/dev/null | cut -c1-32)" = "$want" ] && break
    sleep 20
  done
  SSH "rm -f $t"; tar -C "$2" -xf "$2/.pull.tar" && rm -f "$2/.pull.tar"
}
push_raw() {  # push_raw <local dir> <remote dir> <bytes per raw> [first N]: gz batches of 15, skip complete files, verify
  local src=$1 dst=$2 sz=$3 lim=${4:-100000}
  SSH "mkdir -p $dst"
  local have; have=$(SSH "cd $dst && ls -l | awk '\$5==$sz {print \$NF}'" | tr -d '\r')
  local all=() todo=() f i
  all=($(cd $src && ls img_*.raw | head -n $lim))
  for f in "${all[@]}"; do grep -qx "$f" <<< "$have" || todo+=("$f"); done
  echo "to push: ${#todo[@]} of ${#all[@]}"
  local T; T=$(mktemp -d)
  for ((i = 0; i < ${#todo[@]}; i += 15)); do
    tar -C $src -cf - "${todo[@]:i:15}" | gzip -1 > $T/b.tgz
    scp_retry $dst $T/b.tgz && SSH "cd $dst && tar -xzf b.tgz && rm -f b.tgz" || { rm -rf $T; echo "batch $i failed"; return 1; }
  done
  rm -rf $T
  local good; good=$(SSH "cd $dst && ls -l img_*.raw | awk '\$5==$sz' | wc -l" | tr -d '\r ')
  echo "verified $good/${#all[@]}"; [ "$good" = ${#all[@]} ]
}
push_frames() {  # push_frames <local frames dir> <remote dir> <first N>: JPEGs as one tar, rate-limited
  local T; T=$(mktemp -d)
  tar -C $1 -cf $T/f.tar $(cd $1 && ls frame_*.jpg | head -n $3) && SSH "rm -rf $2; mkdir -p $2" \
    && push_file $T/f.tar $2 && SSH "cd $2 && tar -xf f.tar && rm -f f.tar"
  local rc=$?; rm -rf $T; return $rc
}
push_ctx() {  # push_ctx <name>: the faster context only
  local n=$1 o; o=$(best_o $n)
  SSH "[ -f $RB/ctx/$n/${n}_O$o.bin ]" && return 0
  step "push ctx $n O$o" $L/pushctx_$n.log push_dir phase6/build/$n $RB/ctx/$n ${n}_O$o.bin
}
build9() {  # build9 <name> <onnx> <abw> <size> <calib dir> [overrides]
  local n=$1 onnx=$2 abw=$3 sz=$4 cal=$5 ov=${6:-}
  if [ -f phase6/build/$n/${n}_O3.bin ] && [ -f phase6/build/$n/${n}_O2.bin ]; then log "SKIP  build $n (exists)"; return 0; fi
  step "build $n" $L/build_$n.log wsl.exe -d Ubuntu-22.04 -- env SIZE=$sz CALIB_DIR=$cal ${ov:+OVERRIDES=$ov} \
      bash /mnt/d/Bee/phase6/tools/build_variant.sh $n $onnx $abw \
    && grep -q BUILD_DONE $L/build_$n.log && [ -f phase6/build/$n/${n}_O3.bin ] || return 1
  [ -n "$ov" ] && log "INFO  $n head encodings: $(tr -s ' ' < phase6/build/$n/logs/dlc_info.txt | grep -o -E 'output_s(8|16|32)_logits encoding : bitwidth [0-9]+, min [-0-9.]+, max [-0-9.]+' | paste -sd';')"
  return 0
}
lat_pick() {  # lat_pick <name> <one input raw on board>
  local n=$1 raw=$2 o a2 a3 b=3
  step "push ctx $n O2+O3" $L/pushctx_$n.log push_dir phase6/build/$n $RB/ctx/$n ${n}_O2.bin ${n}_O3.bin || return 1
  for o in 3 2; do
    step "latency $n O$o" $L/lat_${n}_O$o.log SSH "sh $RB/board_run.sh lat ${n}_O${o}_lat $RB/ctx/$n/${n}_O$o.bin $n $raw $LAT_N"
  done
  a2=$(accel_us $n 2); a3=$(accel_us $n 3)
  [ -n "$a2" ] && { [ -z "$a3" ] || [ "$a2" -lt "$a3" ]; } && b=2
  echo $b > phase6/build/$n/best_O
  log "INFO  $n faster context: O$b (accel O2=${a2:-?} us, O3=${a3:-?} us)"
  SSH "rm -f $RB/ctx/$n/${n}_O$((5 - b)).bin"
}
acc_eval() {  # acc_eval <name> <meta> <video> <remote input dir> <local eval dir> [keep]: run, pull, eval (phase6/results)
  local n=$1 meta=$2 v=$3 rin=$4 lev=$5 keep=${6:-} o; o=$(best_o $n)
  local tag=${n}_O${o}_dev
  [ -f phase6/results/$tag/$v/summary.json ] && [ -z "$keep" ] && { log "SKIP  $tag $v (done)"; return 0; }
  step "device acc $n O$o $v" $L/acc_${n}_$v.log SSH "sh $RB/board_run.sh acc ${tag}_$v $RB/ctx/$n/${n}_O$o.bin $n $rin" || return 1
  rm -rf phase6/runs/$tag/$v
  step "pull $n $v" $L/pull_${n}_$v.log pull_dir $RB/runs/${tag}_$v/out phase6/runs/$tag/$v || return 1
  [ -z "$keep" ] && SSH "rm -rf $RB/runs/${tag}_$v/out"
  step "eval $tag $v" $L/eval_${tag}_$v.log $PY phase6/tools/eval_variant.py --name $tag --results phase6/runs/$tag/$v \
    --meta $meta --video $v --frames 600 --eval-dir $lev
}
ort_eval() {  # ort_eval <name> <onnx> <meta> <video> <eval dir> <size>
  local n=$1 onnx=$2 meta=$3 v=$4 ev=$5 sz=$6
  [ -f phase6/results/$n/$v/summary.json ] && { log "SKIP  $n $v (done)"; return 0; }
  step "ort $n $v" $L/ort_${n}_$v.log $PY phase6/tools/ort_run.py --onnx $onnx --eval-dir $ev --out phase6/runs/$n/$v --size $sz \
  && step "eval $n $v" $L/eval_${n}_$v.log $PY phase6/tools/eval_variant.py --name $n --results phase6/runs/$n/$v \
    --meta $meta --video $v --frames 600 --eval-dir $ev
}

V1=2022-04-04-10-00; V3=2022-04-05-10-30; V4=2022-04-06-10-30; V5=2022-04-08-12-30
E640=phase6/data/eval_640_f32; E320=phase9/data/eval_320_f32
OVR=/mnt/d/Bee/phase8/onnx/g2_head10_overrides.json
M640G0=phase6/onnx/bee640_g0_meta.json; M640G12=phase6/onnx/bee640_g12_meta.json
M320G0=phase9/onnx/bee320_g0_meta.json; M320G12=phase9/onnx/bee320_g12_meta.json
S640=4915200; S320=1228800

log "QUEUE START phase9 (board $DEV:$RB)"
step "prep9 (320 onnx, calib, Video2 inputs)" $L/prep9.log $PY phase9/tools/prep9.py || exit 1

# ---- host FP32 references
ort_eval fp32_g0 phase6/onnx/bee640_g0.onnx $M640G0 $V5 $E640/$V5 640
ort_eval fp32_320_g0 phase9/onnx/bee320_g0.onnx $M320G0 $V2 $E320/$V2 320

# ---- 320 builds (WSL)
CAL320=/mnt/d/Bee/phase6/data/calib_320
build9 b320_v1_g0_w8a16          phase9/onnx/bee320_g0.onnx  16 320 $CAL320
build9 b320_v3_g12_w8a8          phase9/onnx/bee320_g12.onnx 8  320 $CAL320
build9 b320_v8_g12_w8a8_head10   phase9/onnx/bee320_g12.onnx 8  320 $CAL320 $OVR

# ---- board setup
wait_board || { log "FAIL  board not reachable"; exit 1; }
SSH "mkdir -p $RB/ctx $RB/eval $RB/runs $RB/p9"
step "push board bundle (scipy, filterpy, ocsort, bench)" $L/push_bundle.log push_file phase9/board_py.tgz $RB/p9 \
  && SSH "cd $RB/p9 && tar -xzf board_py.tgz && rm -f board_py.tgz && cp board_run.sh $RB/board_run.sh && PYTHONPATH=$RB/p9/py python3 -c 'import scipy.optimize, filterpy, ocsort.ocsort; print(\"py ok\")'" >> $L/push_bundle.log 2>&1
grep -q "py ok" $L/push_bundle.log && log "INFO  board python bundle ok" || log "FAIL  board python bundle (bench will be skipped)"

# ---- T1: 320 on Video2
need_space 3 && step "push 320 inputs $V2" $L/push_320_$V2.log push_raw $E320/$V2 $RB/eval/320_$V2 $S320
for n in b320_v1_g0_w8a16 b320_v3_g12_w8a8 b320_v8_g12_w8a8_head10; do
  [ -f phase6/build/$n/${n}_O3.bin ] || continue
  m=$M320G12; [[ $n == *_g0_* ]] && m=$M320G0
  keep=; [ $n = b320_v8_g12_w8a8_head10 ] && keep=1   # outputs stay on the board for the 320 bench
  lat_pick $n $RB/eval/320_$V2/img_0000.raw && acc_eval $n $m $V2 $RB/eval/320_$V2 $E320/$V2 $keep
  [ -z "$keep" ] && SSH "rm -rf $RB/ctx/$n"
done

# ---- T2: 640 on the other videos (bee_v8 = W8A8 head-fix; W8A16 on Video5)
push_ctx bee_v8_g12_w8a8_head10; push_ctx v1_g0_w8a16
for v in $V5 $V1 $V3 $V4; do
  wait_board; need_space 6 || continue
  step "push inputs $v" $L/push_$v.log push_raw $E640/$v $RB/eval/$v $S640 || continue
  acc_eval bee_v8_g12_w8a8_head10 $M640G12 $v $RB/eval/$v $E640/$v
  [ $v = $V5 ] && acc_eval v1_g0_w8a16 $M640G0 $v $RB/eval/$v $E640/$v
  SSH "rm -rf $RB/eval/$v"
done

# ---- T4: CPU stages, memory, power
if grep -q "py ok" $L/push_bundle.log; then
  BP="PYTHONPATH=$RB/p9/py python3 $RB/p9/board_bench.py"
  # bee 320 (outputs kept from the Video2 run above)
  step "push frames $V2" $L/push_frames_$V2.log push_frames $E640/$V2/frames $RB/p9/frames_$V2 300
  o=$(best_o b320_v8_g12_w8a8_head10)
  step "bench bee320" $L/bench_bee320.log SSH "$BP --tag bee320_w8a8_head10 --frames $RB/p9/frames_$V2 --outputs $RB/runs/b320_v8_g12_w8a8_head10_O${o}_dev_$V2/out --meta $RB/p9/m320.json --size 320 --n 300" \
    < /dev/null
  # bee 640: rerun bee_v8 on the first 300 frames of Video2
  step "push 640 inputs $V2 (300)" $L/push_640_$V2.log push_raw $E640/$V2 $RB/eval/b640_$V2 $S640 300
  step "acc bee640 bench outputs" $L/acc_bench640.log SSH "sh $RB/board_run.sh acc bench640 $RB/ctx/bee_v8_g12_w8a8_head10/bee_v8_g12_w8a8_head10_O$(best_o bee_v8_g12_w8a8_head10).bin bee_v8_g12_w8a8_head10 $RB/eval/b640_$V2"
  step "bench bee640" $L/bench_bee640.log SSH "$BP --tag bee640_w8a8_head10 --frames $RB/p9/frames_$V2 --outputs $RB/runs/bench640/out --meta $RB/p9/m640.json --size 640 --n 300"
  # vehicle 640: W8A8 on the first 150 VNTraffic frames
  push_ctx veh_v2_g0_w8a8
  step "push VNTraffic inputs (150)" $L/push_vnt150.log push_raw phase8/data/vntraffic_640_f32 $RB/eval/vnt150 $S640 150
  step "push VNTraffic frames (150)" $L/push_vnt_frames.log push_frames phase8/data/vntraffic_640_f32/frames $RB/p9/frames_vnt 150
  step "acc veh bench outputs" $L/acc_benchveh.log SSH "sh $RB/board_run.sh acc benchveh $RB/ctx/veh_v2_g0_w8a8/veh_v2_g0_w8a8_O$(best_o veh_v2_g0_w8a8).bin veh_v2_g0_w8a8 $RB/eval/vnt150"
  step "bench veh640" $L/bench_veh640.log SSH "$BP --tag veh640_w8a8 --frames $RB/p9/frames_vnt --outputs $RB/runs/benchveh/out --meta $RB/p9/mveh.json --size 640 --conf 0.25 --iou 0.3 --classes 2 3 5 7 --n 150"
fi
# memory + power per deployed model (one input frame, burst)
push_ctx veh_v1_g0_w8a16
for spec in "b320_v8_g12_w8a8_head10 $RB/eval/320_$V2/img_0000.raw" "bee_v8_g12_w8a8_head10 $RB/eval/b640_$V2/img_0000.raw" \
            "v1_g0_w8a16 $RB/eval/b640_$V2/img_0000.raw" "veh_v2_g0_w8a8 $RB/eval/vnt150/img_0000.raw" "veh_v1_g0_w8a16 $RB/eval/vnt150/img_0000.raw"; do
  set -- $spec; n=$1; o=$(best_o $n)
  SSH "[ -f $RB/ctx/$n/${n}_O$o.bin ]" || push_ctx $n || continue
  step "sys $n" $L/sys_$n.log SSH "sh $RB/p9/board_sys.sh $n $RB/ctx/$n/${n}_O$o.bin $n $2 600"
done

SSH "rm -rf $RB/eval/320_$V2 $RB/eval/b640_$V2 $RB/eval/vnt150 $RB/runs/bench640 $RB/runs/benchveh $RB/runs/b320_v8_g12_w8a8_head10_O*_dev_$V2 $RB/p9/frames_*"
$PY phase9/tools/summary9.py > /dev/null 2>&1
log "INFO  board free at end $(board_free_gb) GB"
log "QUEUE DONE phase9 -> phase9/results/SUMMARY.md"
