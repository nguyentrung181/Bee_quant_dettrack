#!/usr/bin/env bash
# Build one bee variant in WSL Ubuntu-22.04 with QAIRT 2.43 (handbook 06 + 10):
#   qairt-converter (input/outputs NCHW -> NHWC, no boundary Transpose) -> qairt-quantizer -> context v68 O2 + O3.
# Usage: bash build_variant.sh <name> <onnx (D:/Bee relative)> <act_bw 8|16> [extra qairt-quantizer args...]
# Env: OPTS="2 3" (context opt levels), VTCM_MB=2, SKIP_CTX=1
# Result copied to /mnt/d/Bee/phase6/build/<name>/ : <name>_quant.dlc, <name>_O*.bin, logs, dlc_info, encodings json.
set -uo pipefail
NAME=$1; ONNX_REL=$2; ONNX=/mnt/d/Bee/$2; ABW=$3; shift 3
Q=/mnt/d/qairt/2.43.0.260128
W=~/bee6
OUT=/mnt/d/Bee/phase6/build/$NAME
OPTS=${OPTS:-"2 3"}; VTCM_MB=${VTCM_MB:-2}
source ~/venv-qairt-243/bin/activate
set +u; source $Q/bin/envsetup.sh >/dev/null 2>&1; set -u
LIBH=$QNN_SDK_ROOT/lib/x86_64-linux-clang

# calib on the WSL filesystem (handbook 1.1: /mnt reads are slow); absolute list because quantizer resolves by cwd
if [ ! -f $W/calib_640/raw_calib_list.txt ]; then
  mkdir -p $W && rsync -a /mnt/d/Bee/phase6/data/calib_640/ $W/calib_640/
fi
sed "s|^|$W/calib_640/|" $W/calib_640/raw_calib_list.txt > $W/calib_640/list_abs.txt

D=$W/build/$NAME; rm -rf $D; mkdir -p $D/logs $D/fp; cd $D
echo "===== $NAME  onnx=$ONNX_REL  A$ABW  extra=[$*]  $(date +%H:%M:%S)"
LAYOUT=()
for o in output_s8 output_s16 output_s32; do LAYOUT+=(--source_model_output_layout $o NCHW --desired_output_layout $o NHWC); done
# graph name = dlc stem, so the float dlc is written as fp/<name>.dlc
qairt-converter --input_network $ONNX --source_model_input_shape images 1,3,640,640 \
  --source_model_input_layout images NCHW --desired_input_layout images NHWC "${LAYOUT[@]}" \
  --output_path fp/$NAME.dlc > logs/convert.log 2>&1 || { echo CONVERT_FAIL; tail -n 8 logs/convert.log; exit 1; }
qairt-quantizer --input_dlc fp/$NAME.dlc --output_dlc ${NAME}_quant.dlc --input_list $W/calib_640/list_abs.txt \
  --weights_bitwidth 8 --act_bitwidth $ABW --bias_bitwidth 32 --use_per_channel_quantization \
  --dump_encoding_json "$@" > logs/quant.log 2>&1 || { echo QUANT_FAIL; tail -n 8 logs/quant.log; exit 1; }
qairt-dlc-info -i ${NAME}_quant.dlc > logs/dlc_info.txt 2>&1
echo "quant OK ($(du -h ${NAME}_quant.dlc | cut -f1))"
grep -E "^\| *(images|output_s(8|16|32)) " logs/dlc_info.txt | cut -c1-220 || true

if [ "${SKIP_CTX:-0}" != 1 ]; then
  for O in $OPTS; do
    printf '{"graphs":[{"graph_names":["%s"],"vtcm_mb":%s,"O":%s}],\n "devices":[{"dsp_arch":"v68","soc_model":35,"pd_session":"unsigned"}]}\n' $NAME $VTCM_MB $O > htp_O$O.json
    printf '{"backend_extensions":{"shared_library_path":"%s/libQnnHtpNetRunExtensions.so","config_file_path":"%s/htp_O%s.json"}}\n' $LIBH $D $O > ctx_O$O.json
    t0=$(date +%s)
    qnn-context-binary-generator --backend $LIBH/libQnnHtp.so --model $LIBH/libQnnModelDlc.so --dlc_path ${NAME}_quant.dlc \
      --config_file ctx_O$O.json --binary_file ${NAME}_O$O --output_dir . > logs/ctxgen_O$O.log 2>&1 \
      || { echo "CTX O$O FAIL"; tail -n 8 logs/ctxgen_O$O.log; continue; }
    grep -q "Unknown Key" logs/ctxgen_O$O.log && echo "WARNING: ctxgen ignored config (Unknown Key) O$O"
    echo "ctx O$O $(du -h ${NAME}_O$O.bin | cut -f1) $(grep -oE 'spill_bytes=[0-9]+' logs/ctxgen_O$O.log | head -n 1) ($(( $(date +%s) - t0 ))s)"
  done
fi
mkdir -p $OUT && cp ${NAME}_quant.dlc *.json $OUT/ 2>/dev/null; cp -r logs $OUT/; cp ${NAME}_O*.bin $OUT/ 2>/dev/null
echo "BUILD_DONE $NAME -> $OUT"
