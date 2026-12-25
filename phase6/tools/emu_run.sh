#!/usr/bin/env bash
# Run a built context binary on the x86 HTP emulator (QAIRT 2.43, libQnnHtp.so x86_64) over the float32 NHWC eval raws.
# Usage: bash emu_run.sh <name> <O level> <video> [limit]
# Output: /mnt/d/Bee/phase6/runs/<name>_O<O>_emu/<video>/Result_N/output_s*.raw (float32 NHWC)
set -uo pipefail
NAME=$1; OPT=$2; VIDEO=$3; LIMIT=${4:-0}
Q=/mnt/d/qairt/2.43.0.260128
W=~/bee6
source ~/venv-qairt-243/bin/activate
set +u; source $Q/bin/envsetup.sh >/dev/null 2>&1; set -u
LIBH=$QNN_SDK_ROOT/lib/x86_64-linux-clang
B=$W/build/$NAME
[ -f $B/${NAME}_O$OPT.bin ] || { echo "missing $B/${NAME}_O$OPT.bin"; exit 1; }
E=$W/eval_640_f32/$VIDEO
if [ ! -f $E/img_0000.raw ]; then mkdir -p $E && rsync -a --include='img_*.raw' --exclude='*' /mnt/d/Bee/phase6/data/eval_640_f32/$VIDEO/ $E/; fi
ls $E/img_*.raw | sort > $E/list_all.txt
if [ "$LIMIT" -gt 0 ]; then head -n $LIMIT $E/list_all.txt > $E/list.txt; else cp $E/list_all.txt $E/list.txt; fi
R=$W/emu/${NAME}_O$OPT/$VIDEO; rm -rf $R; mkdir -p $R
t0=$(date +%s)
# EMU_TIMEOUT (s): stop early but keep the finished Result_N (the last one may be partial, so it is dropped)
timeout ${EMU_TIMEOUT:-0} qnn-net-run --retrieve_context $B/${NAME}_O$OPT.bin --backend $LIBH/libQnnHtp.so --input_list $E/list.txt \
  --output_dir $R --config_file $B/ctx_O$OPT.json > $R.log 2>&1
rc=$?
n=$(ls -d $R/Result_* 2>/dev/null | wc -l)
if [ $rc -eq 124 ]; then
  [ $n -gt 0 ] && rm -rf $R/Result_$((n - 1)) && n=$((n - 1))
  echo "EMU_TIMEOUT after ${EMU_TIMEOUT}s, keeping $n complete results"
elif [ $rc -ne 0 ]; then
  echo EMU_FAIL rc=$rc; tail -n 8 $R.log; exit 1
fi
[ $n -gt 0 ] || { echo "EMU_FAIL no results"; exit 1; }
echo "emu $NAME O$OPT $VIDEO: $n results in $(( $(date +%s) - t0 ))s ($(( ($(date +%s) - t0) / n ))s/frame)"
echo "EMU_RESULTS=$n"
OUT=/mnt/d/Bee/phase6/runs/${NAME}_O${OPT}_emu/$VIDEO; rm -rf $OUT; mkdir -p $OUT
rsync -a $R/ $OUT/
echo EMU_DONE
