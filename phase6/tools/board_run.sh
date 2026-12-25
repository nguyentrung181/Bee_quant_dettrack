#!/bin/sh
# Runs ON the QCS6490 board (BusyBox sh). Kit: QAIRT 2.43 runtime (same revision as the host that built the contexts).
#   sh board_run.sh lat    <tag> <ctx.bin> <graph> <one input raw> [N=200]        latency, 1 frame x N, burst, profiling basic
#   sh board_run.sh dlclat <tag> <quant.dlc> <graph> <one input raw> [N=200]      same, online-prepared DLC (libQnnModelDlc)
#   sh board_run.sh acc    <tag> <ctx.bin> <graph> <input dir>                    every img_*.raw in order -> float outputs
# Results under /AI/bee/runs/<tag>/ ; prints "LAT <tag> ..." lines parsed by the host.
K=${KIT:-/var/roothome/AI/dung/qnn243_kit}
B=/AI/bee
export LD_LIBRARY_PATH=$K/lib ADSP_LIBRARY_PATH="$K/dsp;/usr/lib/rfsa/adsp;/dsp/cdsp;/dsp"
MODE=$1; TAG=$2; MODEL=$3; G=$4; IN=$5; N=${6:-200}
O=$B/runs/$TAG; rm -rf $O; mkdir -p $O
printf '{"graphs":[{"graph_names":["%s"]}],\n "devices":[{"dsp_arch":"v68","cores":[{"rpc_control_latency":100,"perf_profile":"burst"}]}]}\n' "$G" > $O/rt.conf
printf '{"backend_extensions":{"shared_library_path":"%s/lib/libQnnHtpNetRunExtensions.so","config_file_path":"%s/rt.conf"}}\n' "$K" "$O" > $O/rt.json
others() { ps | grep qnn-net-run | grep -v -e grep -e "$B/" | wc -l; }
echo "OTHER_QNN_BEFORE $(others)"
case $MODE in
  lat|dlclat)
    echo "$IN" > $O/one.txt
    if [ $MODE = lat ]; then M="--retrieve_context $MODEL"; else M="--model $K/lib/libQnnModelDlc.so --dlc_path $MODEL"; fi
    $K/bin/qnn-net-run --backend $K/lib/libQnnHtp.so $M --config_file $O/rt.json --input_list $O/one.txt \
      --output_dir $O/out --perf_profile burst --num_inferences $N --profiling_level basic > $O/run.log 2>&1
    rc=$?; [ $rc -eq 0 ] || { echo "LAT_FAIL $TAG rc=$rc"; tail -n 8 $O/run.log; exit 1; }
    $K/bin/qnn-profile-viewer --input_log $O/out/qnn-profiling-data_0.log > $O/profile.txt 2>&1
    rm -rf $O/out/Result_*
    avg=$(sed -n '/Execute Stats (Average)/,/Execute Stats (Min)/p' $O/profile.txt)
    v() { echo "$avg" | grep -m1 "$1" | sed 's/.*: *\([0-9]*\) *us.*/\1/'; }
    init=$(sed -n '/Init Stats/,/Finalize Stats/p' $O/profile.txt | grep -m1 'NetRun' | sed 's/.*: *\([0-9]*\) *us.*/\1/')
    echo "LAT $TAG netrun_us=$(v 'NetRun:') qnn_us=$(v 'QNN (execute) time') rpc_us=$(v 'RPC (execute) time') accel_us=$(v 'Accelerator (execute) time') accel_excl_wait_us=$(v 'execute excluding wait') init_us=$init n=$N"
    ;;
  acc)
    ls $IN/img_*.raw | sort > $O/list.txt
    $K/bin/qnn-net-run --backend $K/lib/libQnnHtp.so --retrieve_context $MODEL --config_file $O/rt.json --input_list $O/list.txt \
      --output_dir $O/out --perf_profile burst > $O/run.log 2>&1
    rc=$?; n=$(ls -d $O/out/Result_* 2>/dev/null | wc -l)
    echo "ACC $TAG rc=$rc results=$n/$(wc -l < $O/list.txt)"
    [ $rc -eq 0 ] || { tail -n 8 $O/run.log; exit 1; }
    ;;
  *) echo "unknown mode $MODE"; exit 2;;
esac
echo "OTHER_QNN_AFTER $(others)"
