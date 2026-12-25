#!/usr/bin/env bash
# Phase 9b: CPU stages of the edge pipeline in Python and C++ on the QCS6490, pinned to one Cortex-A78 core (cpu6, 2.4 GHz).
#   python: phase9/tools/board_bench.py (Python 3.12 + NumPy + OpenCV, the evaluation pipeline)
#   c++   : phase9/cpp/bench.cpp (libjpeg-turbo decode, fixed-point letterbox, logit-gated decode + NMS, OC-SORT port)
# Each pipeline: bee 320 (b320_v8 head-fix), bee 640 (bee_v8 head-fix) on the first 300 frames of Video2, vehicle 640
# (veh_v2 W8A8) on the first 150 VNTraffic frames. VERIFY: the C++ detections/tracks are compared with the Python ones
# (Python NMS with a stable sort, since equal scores are common after quantization and np.argsort is not stable).
# Waits for phase9/tools/queue9.sh. Log: phase9/QUEUE_LOG.md, BENCH lines in phase9/logs/bench2_*.log
cd /d/Bee || exit 1
eval "$(sed -n '/^export MSYS_NO_PATHCONV/,/^log "QUEUE START/p' phase6/tools/overnight_queue.sh | sed '$d')"
eval "$(sed -n '/^SCP_LIMIT=/,/^V1=2022/p' phase9/tools/queue9.sh | sed '$d')"
LOG=phase9/QUEUE_LOG.md
L=phase9/logs
V2=2022-04-05-08-00
CPU=${CPU:-6}
for i in $(seq 1 720); do grep -q "QUEUE DONE phase9 " $LOG 2>/dev/null && break; sleep 60; done
log "QUEUE START phase9b (Python vs C++ CPU stages, cpu$CPU)"
wait_board || { log "FAIL  board not reachable"; exit 1; }
P=$RB/p9b
SSH "rm -rf $P; mkdir -p $P"
T=$(mktemp -d)
cp phase9/cpp/bench_aarch64 phase9/tools/board_bench.py $T/
cp phase9/onnx/bee320_g12_meta.json $T/m320.json; cp phase6/onnx/bee640_g12_meta.json $T/m640.json; cp phase8/onnx/veh640_g0_meta.json $T/mveh.json
step "push bench files" $L/b9_push.log scp_retry $P $T/bench_aarch64 $T/board_bench.py $T/m320.json $T/m640.json $T/mveh.json
rm -rf $T
SSH "chmod +x $P/bench_aarch64; [ -d $RB/p9/py ] || exit 1; rm -rf $P/pys && cp -r $RB/p9/py $P/pys && sed -i 's/np.argsort(-cls_dets\[:, 4\])/np.argsort(-cls_dets[:, 4], kind=\"stable\")/' $P/pys/bee_qnn_utils.py" \
  || { log "FAIL  board python bundle missing ($RB/p9/py)"; exit 1; }

# inputs + QNN outputs for the bench (the phase-9 queue removed its own)
step "push frames $V2 (300)" $L/b9_frames_v2.log push_frames phase6/data/eval_640_f32/$V2/frames $P/frames_v2 300
step "push VNTraffic frames (150)" $L/b9_frames_vnt.log push_frames phase8/data/vntraffic_640_f32/frames $P/frames_vnt 150
step "push 320 inputs (300)" $L/b9_in320.log push_raw phase9/data/eval_320_f32/$V2 $P/in320 $S320 300
step "push 640 inputs (300)" $L/b9_in640.log push_raw phase6/data/eval_640_f32/$V2 $P/in640 $S640 300
step "push VNTraffic inputs (150)" $L/b9_invnt.log push_raw phase8/data/vntraffic_640_f32 $P/invnt $S640 150
for spec in "b320_v8_g12_w8a8_head10 in320 o320" "bee_v8_g12_w8a8_head10 in640 o640" "veh_v2_g0_w8a8 invnt oveh"; do
  set -- $spec; n=$1; o=$(best_o $n)
  push_ctx $n || continue
  step "acc $n (bench outputs)" $L/b9_acc_$n.log SSH "sh $RB/board_run.sh acc b9_$3 $RB/ctx/$n/${n}_O$o.bin $n $P/$2"
done

run_pair() {  # run_pair <tag> <frames> <outputs> <meta> <size> <n> [extra args]
  local tag=$1 fr=$P/$2 out=$RB/runs/b9_$3/out meta=$P/$4 sz=$5 n=$6; shift 6
  local cls=""; [ $# -gt 0 ] && cls="--classes $*"
  local ccls=""; [ $# -gt 0 ] && ccls="--classes $(echo $* | tr ' ' ',')"
  local cf="--conf 0.5 --iou 0.5"; [ -n "$cls" ] && cf="--conf 0.25 --iou 0.3"
  step "bench python $tag" $L/bench2_py_$tag.log SSH "cd $P && PYTHONPATH=$RB/p9/py taskset -c $CPU python3 board_bench.py --tag py_$tag --frames $fr --outputs $out --meta $meta --size $sz --n $n $cf $cls --py $RB/p9/py"
  step "bench c++ $tag" $L/bench2_cpp_$tag.log SSH "cd $P && taskset -c $CPU ./bench_aarch64 --tag cpp_$tag --frames $fr --outputs $out --meta $meta --size $sz --n $n $cf $ccls --dump $P/cpp_$tag"
  SSH "cd $P && PYTHONPATH=$P/pys python3 board_bench.py --tag verify_$tag --frames $fr --outputs $out --meta $meta --size $sz --n $n $cf $cls --py $P/pys --dump $P/pys_$tag > /dev/null 2>&1; \
       for k in det trk; do cmp -s cpp_${tag}_\$k.txt pys_${tag}_\$k.txt && echo \"\$k identical (\$(wc -l < cpp_${tag}_\$k.txt) lines)\" || echo \"\$k DIFFERS\"; done" > $L/verify_$tag.log 2>&1
  log "INFO  verify c++ vs python $tag: $(tr '\n' ';' < $L/verify_$tag.log)"
}
run_pair bee320 frames_v2 o320 m320.json 320 300
run_pair bee640 frames_v2 o640 m640.json 640 300
run_pair veh640 frames_vnt oveh mveh.json 640 150 2 3 5 7

SSH "rm -rf $P $RB/runs/b9_o320 $RB/runs/b9_o640 $RB/runs/b9_oveh"
$PY phase9/tools/summary9.py > /dev/null 2>&1
log "QUEUE DONE phase9b -> phase9/results/SUMMARY.md (T4)"
