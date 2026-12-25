#!/bin/sh
# Runs ON the board: peak memory of qnn-net-run and battery-rail power, idle vs. continuous inference.
#   sh board_sys.sh <tag> <ctx.bin> <graph> <one input raw> [N=600]
# Power: the dev kit reports a "Debug_Board" battery through qcom-battmgr; VOLTAGE_NOW * CURRENT_NOW is sampled every
# 0.25 s for 20 s idle and then during N burst inferences. This is the battery rail as the PMIC sees it, not a calibrated
# external meter, so report it as indicative only.
K=${KIT:-/var/roothome/AI/dung/qnn243_kit}
B=/AI/bee
export LD_LIBRARY_PATH=$K/lib ADSP_LIBRARY_PATH="$K/dsp;/usr/lib/rfsa/adsp;/dsp/cdsp;/dsp"
TAG=$1; CTX=$2; G=$3; IN=$4; N=${5:-600}
O=$B/runs/sys_$TAG; rm -rf $O; mkdir -p $O
PS=/sys/class/power_supply/qcom-battmgr-bat
printf '{"graphs":[{"graph_names":["%s"]}],\n "devices":[{"dsp_arch":"v68","cores":[{"rpc_control_latency":100,"perf_profile":"burst"}]}]}\n' "$G" > $O/rt.conf
printf '{"backend_extensions":{"shared_library_path":"%s/lib/libQnnHtpNetRunExtensions.so","config_file_path":"%s/rt.conf"}}\n' "$K" "$O" > $O/rt.json
echo "$IN" > $O/one.txt
sample() {  # sample <seconds> <file>: "uV uA" lines every 0.25 s
  end=$(( $(date +%s) + $1 ))
  while [ $(date +%s) -lt $end ]; do echo "$(cat $PS/voltage_now) $(cat $PS/current_now)" >> $2; sleep 0.25; done
}
avg_w() { awk '{p += ($1 / 1e6) * (-$2 / 1e6); n++} END {if (n) printf "%.3f", p / n; else printf "nan"}' $1; }
sample 20 $O/idle.txt
( $K/bin/qnn-net-run --backend $K/lib/libQnnHtp.so --retrieve_context $CTX --config_file $O/rt.json --input_list $O/one.txt \
    --output_dir $O/out --perf_profile burst --num_inferences $N > $O/run.log 2>&1; echo done > $O/finished ) &
sleep 3   # skip context load
while [ ! -f $O/finished ]; do echo "$(cat $PS/voltage_now) $(cat $PS/current_now)" >> $O/load.txt; sleep 0.25; done
wait
/usr/bin/time -v $K/bin/qnn-net-run --backend $K/lib/libQnnHtp.so --retrieve_context $CTX --config_file $O/rt.json \
    --input_list $O/one.txt --output_dir $O/out2 --perf_profile burst --num_inferences 50 > $O/mem.log 2>&1
rss=$(grep -i "Maximum resident" $O/mem.log | awk '{print $NF}')
echo "SYS $TAG idle_w=$(avg_w $O/idle.txt) load_w=$(avg_w $O/load.txt) idle_n=$(wc -l < $O/idle.txt) load_n=$(wc -l < $O/load.txt) qnn_maxrss_mb=$(( ${rss:-0} / 1024 )) ctx_mb=$(( $(stat -c %s $CTX) / 1048576 ))"
rm -rf $O/out $O/out2
