#!/usr/bin/env bash
# Phase 6 overnight queue (B1 -> B4), sequential, from Git Bash. Board: $BEE_BOARD:/AI/bee, QAIRT 2.43 kit.
# Every step writes one line to phase6/QUEUE_LOG.md; a failed step is logged and the queue continues.
#  Stage 1  per variant: build (WSL) -> push ctx -> latency O2/O3 on board -> Video2 600 frames on board -> pull -> eval
#  Stage 2  finalists (v1, v2, best W8A8) on the other 4 videos + FP32 ORT reference on host
#  Stage 3  B4: optrace contexts for v2 and best W8A8 -> board detailed+optrace -> QHAS on host
# Start: see phase6/README.md
cd /d/Bee || exit 1
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
LOG=phase6/QUEUE_LOG.md
L=phase6/logs; mkdir -p $L
DEV=${BEE_BOARD:?set BEE_BOARD=root@<board-ip>}; RB=/AI/bee
V2=2022-04-05-08-00
OTHERS="2022-04-04-10-00 2022-04-05-10-30 2022-04-06-10-30 2022-04-08-12-30"
LAT_N=${LAT_N:-200}

log() { echo "- $(date '+%F %T') $*" | tee -a $LOG; }
SSH() { ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 $DEV "$@"; }
wslb() { wsl.exe -d Ubuntu-22.04 -- bash "$@"; }

step() {  # step <label> <logfile> <cmd...>
  local label=$1 lf=$2; shift 2
  local t0=$(date +%s)
  log "START $label"
  if "$@" > "$lf" 2>&1; then
    log "OK    $label ($(( ($(date +%s) - t0) / 60 )) min) $(grep -hE '^(LAT|ACC|SUMMARY)|ctx O|quant OK|spill' "$lf" | tr '\n' ' ' | cut -c1-500)"
    return 0
  fi
  log "FAIL  $label ($(( ($(date +%s) - t0) / 60 )) min): $(tail -n 4 "$lf" | tr '\n' ' ' | cut -c1-400)"
  return 1
}

# Uploads to this board reset after a few seconds (~10-40 MB) per connection; downloads are fine.
# So uploads go in 8 MB chunks / small batches, each retried, and are verified (md5 / count + size).
scp_retry() {  # scp_retry <remote dir> <local files...>
  local dst=$1; shift
  # a stalled transfer can hang forever (seen 2026-11-06), so every attempt is capped at 60 s
  for a in 1 2 3 4 5 6 7 8; do
    timeout 60 scp -q -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 "$@" $DEV:$dst/ 2>/dev/null && return 0
    sleep 3
  done
  return 1
}
push_file() {  # push_file <local file> <remote dir>
  local f=$1 dst=$2 b; b=$(basename $f)
  local want; want=$(md5sum "$f" | cut -c1-32)
  for attempt in 1 2 3; do
    local T; T=$(mktemp -d)
    split -b 8m -d -a 3 "$f" $T/part_
    SSH "rm -rf $dst/.parts_$b; mkdir -p $dst/.parts_$b"
    local ok=1
    for p in $T/part_*; do scp_retry $dst/.parts_$b $p || { ok=0; break; }; done
    rm -rf $T
    if [ $ok = 1 ]; then
      local got; got=$(SSH "cat $dst/.parts_$b/part_* > $dst/$b && rm -rf $dst/.parts_$b && md5sum $dst/$b" | cut -c1-32)
      [ "$got" = "$want" ] && { echo "pushed $b md5 ok"; return 0; }
      echo "md5 mismatch $b (attempt $attempt)"
    fi
  done
  return 1
}
push_dir() {  # push_dir <local dir> <remote dir> <file names...>
  local src=$1 dst=$2; shift 2
  for f in "$@"; do push_file $src/$f $dst || return 1; done
}
pull_dir() { mkdir -p "$2" && SSH "cd $1 && tar -cf - ." | tar -C "$2" -xf -; }
board_free_gb() { SSH "df -k /AI | tail -n 1" | awk '{print int($4/1048576)}'; }
need_space() {  # need_space <GB>
  local f; f=$(board_free_gb)
  [ "${f:-0}" -ge "$1" ] || { log "FAIL  board disk: only ${f} GB free, need $1 GB"; return 1; }
}

push_inputs() {  # push_inputs <video>
  local v=$1
  SSH "[ -f $RB/eval/$v/img_0599.raw ]" && return 0
  need_space 6 || return 1
  step "push inputs $v" $L/push_$v.log push_inputs_batches $v
}
push_inputs_batches() {  # 3 files (~15 MB) per scp, skip files already complete on the board, then verify count + size
  local v=$1 src=phase6/data/eval_640_f32/$1 dst=$RB/eval/$1
  SSH "mkdir -p $dst"
  local have; have=$(SSH "cd $dst && ls -l | awk '\$5==4915200 {print \$NF}'" | tr -d '\r')
  local todo=() f
  for f in $(cd $src && ls img_*.raw); do grep -qx "$f" <<< "$have" || todo+=("$src/$f"); done
  echo "to push: ${#todo[@]}"
  local i
  for ((i = 0; i < ${#todo[@]}; i += 3)); do scp_retry $dst "${todo[@]:i:3}" || { echo "batch $i failed"; return 1; }; done
  local good; good=$(SSH "cd $dst && ls -l img_*.raw | awk '\$5==4915200' | wc -l" | tr -d '\r ')
  echo "verified $good/600 complete files"
  [ "$good" = 600 ]
}

build() {  # build <name> <onnx> <abw> [quantizer args]
  local n=$1
  if [ -f phase6/build/$n/${n}_O3.bin ] && [ -f phase6/build/$n/${n}_O2.bin ]; then log "SKIP  build $n (exists)"; return 0; fi
  step "build $n" $L/build_$n.log wslb /mnt/d/Bee/phase6/tools/build_variant.sh "$@" \
    && grep -q BUILD_DONE $L/build_$n.log && [ -f phase6/build/$n/${n}_O3.bin ]
}

accel_us() { sed -n 's/^LAT .* accel_us=\([0-9]*\).*/\1/p' $L/lat_${1}_O$2.log 2>/dev/null | head -n 1 | tr -d '\r'; }
best_o() { cat phase6/build/$1/best_O 2>/dev/null || echo 3; }

device_variant() {  # device_variant <name> <meta>   latency O2/O3, keep the faster context, Video2 accuracy on it
  local n=$1 meta=$2
  need_space 2 || return 1
  step "push ctx $n" $L/pushctx_$n.log push_dir phase6/build/$n $RB/ctx/$n ${n}_O2.bin ${n}_O3.bin || return 1
  for o in 3 2; do
    step "latency $n O$o" $L/lat_${n}_O$o.log SSH "sh $RB/board_run.sh lat ${n}_O${o}_lat $RB/ctx/$n/${n}_O$o.bin $n $RB/eval/$V2/img_0000.raw $LAT_N"
  done
  local a2 a3 b=3; a2=$(accel_us $n 2); a3=$(accel_us $n 3)
  [ -n "$a2" ] && { [ -z "$a3" ] || [ "$a2" -lt "$a3" ]; } && b=2
  echo $b > phase6/build/$n/best_O
  log "INFO  $n faster context: O$b (accel O2=${a2:-?} us, O3=${a3:-?} us)"
  SSH "rm -f $RB/ctx/$n/${n}_O$((5 - b)).bin"
  device_acc $n $meta $V2
}

device_acc() {  # device_acc <name> <meta> <video>   (faster context already on the board)
  local n=$1 meta=$2 v=$3 o; o=$(best_o $1)
  local tag=${1}_O${o}_dev
  step "device acc $n O$o $v" $L/acc_${n}_$v.log SSH "sh $RB/board_run.sh acc ${tag}_$v $RB/ctx/$n/${n}_O$o.bin $n $RB/eval/$v" || return 1
  rm -rf phase6/runs/$tag/$v
  step "pull $n $v" $L/pull_${n}_$v.log pull_dir $RB/runs/${tag}_$v/out phase6/runs/$tag/$v || return 1
  SSH "rm -rf $RB/runs/${tag}_$v/out"
  step "eval $tag $v" $L/eval_${tag}_$v.log $PY phase6/tools/eval_variant.py --name $tag --results phase6/runs/$tag/$v \
    --meta $meta --video $v --frames 600
  $PY phase6/tools/summarize.py > /dev/null 2>&1
}

variant() {  # variant <name> <onnx stem> <abw> [quantizer args]
  local n=$1 g=$2; shift 2
  build $n phase6/onnx/$g.onnx "$@" && device_variant $n phase6/onnx/${g}_meta.json
}

log "QUEUE START (board $DEV:$RB)"
SSH "mkdir -p $RB/ctx $RB/eval $RB/runs" && scp -q -o BatchMode=yes phase6/tools/board_run.sh $DEV:$RB/board_run.sh \
  || { log "FAIL  board not reachable, stopping"; exit 1; }
log "INFO  board free $(board_free_gb) GB; other qnn-net-run: $(SSH 'ps | grep qnn-net-run | grep -v grep | wc -l')"

# jobs started before the queue: B1 build in WSL, FP32 ORT/eval on Video2
for i in $(seq 1 120); do wsl.exe -d Ubuntu-22.04 -- pgrep -f build_variant.sh > /dev/null 2>&1 || break; sleep 60; done
push_inputs $V2
for i in $(seq 1 60); do [ -f phase6/results/fp32_g0/$V2/summary.json ] && break; sleep 60; done
if [ ! -f phase6/results/fp32_g0/$V2/summary.json ]; then
  step "ort fp32_g0 $V2" $L/ort_fp32_g0_$V2.log $PY phase6/tools/ort_run.py --onnx phase6/onnx/bee640_g0.onnx \
    --eval-dir phase6/data/eval_640_f32/$V2 --out phase6/runs/fp32_g0/$V2 \
  && step "eval fp32_g0 $V2" $L/eval_fp32_g0_$V2.log $PY phase6/tools/eval_variant.py --name fp32_g0 \
    --results phase6/runs/fp32_g0/$V2 --meta phase6/onnx/bee640_g0_meta.json --video $V2 --frames 600
fi

# ---- Stage 1 (priority order) ----
variant v1_g0_w8a16      bee640_g0  16                                    # B1: old graph, new toolchain + context
if [ -f phase6/build/v1_g0_w8a16/v1_g0_w8a16_quant.dlc ]; then                  # B1: online-prepared DLC (like the old .so path)
  push_file phase6/build/v1_g0_w8a16/v1_g0_w8a16_quant.dlc $RB/ctx/v1_g0_w8a16 > $L/push_v1_dlc.log 2>&1 \
    && step "latency v1 DLC online-prepare" $L/lat_v1_dlc.log SSH "sh $RB/board_run.sh dlclat v1_dlc_lat $RB/ctx/v1_g0_w8a16/v1_g0_w8a16_quant.dlc v1_g0_w8a16 $RB/eval/$V2/img_0000.raw 50"
  SSH "rm -f $RB/ctx/v1_g0_w8a16/v1_g0_w8a16_quant.dlc"
fi
variant v2_g12_w8a16     bee640_g12 16                                    # B2: Focus->Conv6x6 + Sigmoid heads
variant v3_g12_w8a8      bee640_g12 8                                     # B3: W8A8 min-max
variant v6_g0_w8a8       bee640_g0  8                                     # control: W8A8 on the old graph
variant v4_g12_w8a8_cle  bee640_g12 8 --apply_algorithms cle              # B3: + CLE
variant v5_g12_w8a8_pct  bee640_g12 8 --act_quantizer_calibration percentile --percentile_calibration_value 99.99
variant v7_g1_w8a16      bee640_g1  16                                    # attribution: G1 only
$PY phase6/tools/summarize.py > /dev/null 2>&1
log "STAGE1 DONE -> phase6/results/SUMMARY.md"

# ---- Stage 2: finalists on the other 4 videos ----
BEST=$($PY phase6/tools/summarize.py --best-a8 | sed -E 's/_O[23]_dev.*//' | tr -d '\r')
log "INFO  best W8A8 on Video2: ${BEST:-none}"
FIN="v1_g0_w8a16 v2_g12_w8a16 $BEST"
SSH "rm -rf $RB/eval/$V2"
for v in $OTHERS; do
  push_inputs $v || continue
  for n in $FIN; do
    [ -f phase6/build/$n/${n}_O3.bin ] || continue
    g=bee640_g12; [[ $n == *_g0_* ]] && g=bee640_g0; [[ $n == *_g1_* ]] && g=bee640_g1
    device_acc $n phase6/onnx/${g}_meta.json $v
  done
  SSH "rm -rf $RB/eval/$v"
  step "ort fp32_g0 $v" $L/ort_fp32_g0_$v.log $PY phase6/tools/ort_run.py --onnx phase6/onnx/bee640_g0.onnx \
    --eval-dir phase6/data/eval_640_f32/$v --out phase6/runs/fp32_g0/$v \
  && step "eval fp32_g0 $v" $L/eval_fp32_g0_$v.log $PY phase6/tools/eval_variant.py --name fp32_g0 \
    --results phase6/runs/fp32_g0/$v --meta phase6/onnx/bee640_g0_meta.json --video $v --frames 600
done
$PY phase6/tools/summarize.py > /dev/null 2>&1
log "STAGE2 DONE"

# ---- Stage 3: B4 optrace / QHAS ----
push_inputs $V2
for n in v2_g12_w8a16 $BEST; do
  [ -f phase6/build/$n/${n}_quant.dlc ] || continue
  o=$(best_o $n)
  step "optrace ctx $n O$o" $L/optctx_$n.log wslb /mnt/d/Bee/phase6/tools/optrace.sh ctx $n $o || continue
  OD=phase6/build/$n/optrace_O$o
  push_file $OD/${n}_O${o}_optrace.bin $RB/ctx/$n > $L/push_optrace_$n.log 2>&1 || { log "FAIL  push optrace ctx $n"; continue; }
  step "optrace run $n O$o" $L/optrun_$n.log SSH "K=/var/roothome/AI/dung/qnn243_kit; export LD_LIBRARY_PATH=\$K/lib ADSP_LIBRARY_PATH=\"\$K/dsp;/usr/lib/rfsa/adsp;/dsp/cdsp;/dsp\"; \
    cd $RB/runs/${n}_O${o}_lat && rm -rf opt && echo $RB/eval/$V2/img_0000.raw > one.txt && \
    \$K/bin/qnn-net-run --backend \$K/lib/libQnnHtp.so --retrieve_context $RB/ctx/$n/${n}_O${o}_optrace.bin --config_file rt.json \
      --input_list one.txt --output_dir opt --perf_profile burst --num_inferences 2 --profiling_level detailed --profiling_option optrace && ls -la opt" || continue
  scp -q -o BatchMode=yes $DEV:$RB/runs/${n}_O${o}_lat/opt/qnn-profiling-data_0.log $OD/qnn-profiling-data_0.log || continue
  step "qhas $n O$o" $L/qhas_$n.log wslb /mnt/d/Bee/phase6/tools/optrace.sh qhas $n $o /mnt/d/Bee/$OD/qnn-profiling-data_0.log
  SSH "rm -f $RB/ctx/$n/${n}_O${o}_optrace.bin"
done
SSH "rm -rf $RB/eval/$V2"
log "INFO  board free at end $(board_free_gb) GB"
$PY phase6/tools/summarize.py > /dev/null 2>&1
log "QUEUE DONE -> phase6/results/SUMMARY.md"
