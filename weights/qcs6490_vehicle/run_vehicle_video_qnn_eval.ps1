param(
  [string]$Device = $env:BEE_BOARD,
  [string]$Deploy = "/trung/yolo_vehicle",
  [string]$QairtRootOnBoard = "/root/qairt/2.43.0.260128",
  [string]$ModelPrefix = "yolov5x_raw_qcs6490_w8a16",
  [string]$Video,
  [int]$Size = 640,
  [int]$Stride = 1,
  [int]$Limit = 600,
  [string]$InputDtype = "float32",
  [double]$Conf = 0.25,
  [double]$Iou = 0.45,
  [string]$Backend = "",
  [string]$OutDetTxt = "output\vehicle_qnn_detections.txt",
  [string]$OutTrackTxt = "output\vehicle_qnn_tracks.txt",
  [switch]$SkipPrepare,
  [switch]$SkipPush,
  [switch]$SkipRun,
  [switch]$SkipPull,
  [switch]$SkipTrack
)

$ErrorActionPreference = "Stop"
if ($Video -eq "") { throw "Please pass -Video" }
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$LocalEval = "weights\qcs6490_vehicle\video_inputs_letterbox"
$LocalOut = "weights\qcs6490_vehicle\qnn_video_output"
$DeviceEval = "$Deploy/data/video_inputs_letterbox"
$DeviceOut = "$Deploy/data/qnn_video_output"
$Meta = "weights\qcs6490_vehicle\yolov5x_raw_heads_640_meta.json"
$LocalQnnCpp = "weights\qcs6490_vehicle\yolov5x_raw_qcs6490_htp_v68_qnn_src\$ModelPrefix.cpp"

function Run-Cmd([string]$Cmd) {
  Write-Host ""
  Write-Host "==> $Cmd" -ForegroundColor Cyan
  cmd.exe /c $Cmd
  if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" }
}

Set-Location $Root
$PythonExe = if (Test-Path (Join-Path $Root ".venv\Scripts\python.exe")) { Join-Path $Root ".venv\Scripts\python.exe" } else { "python" }

if (-not $SkipPrepare) {
  if (Test-Path $LocalEval) { Remove-Item -LiteralPath $LocalEval -Recurse -Force }
  $prep = "`"$PythonExe`" support\prep_bee_video_inputs_letterbox.py --video `"$Video`" --out_dir $LocalEval --device_dir $DeviceEval --size $Size --stride $Stride --dtype $InputDtype"
  if ($Limit -gt 0) { $prep += " --limit $Limit" }
  Run-Cmd $prep
}
if (-not $SkipPush) {
  Run-Cmd "ssh $Device `"rm -rf $DeviceEval && mkdir -p $Deploy/data $DeviceEval`""
  Run-Cmd "scp weights\qcs6490_bee\qcs6490_htp_eval_model_device.sh ${Device}:$Deploy/"
  Run-Cmd "scp $LocalEval\img_*.raw ${Device}:$DeviceEval/"
  Run-Cmd "scp $LocalEval\input_list_device.txt ${Device}:$DeviceEval/"
}
if (-not $SkipRun) {
  $remote = "cd $Deploy && DEPLOY=$Deploy QAIRT_ROOT=$QairtRootOnBoard QAIRT_LIB_DIR=$Deploy/qnn_lib MODEL_PREFIX=$ModelPrefix INPUT_LIST=$DeviceEval/input_list_device.txt OUTPUT_DIR=$DeviceOut PERF_PROFILE=burst PROFILING_LEVEL=basic"
  if ($Backend -ne "") { $remote += " BACKEND=$Backend" }
  $remote += " sh qcs6490_htp_eval_model_device.sh"
  Run-Cmd "ssh $Device `"$remote`""
}
if (-not $SkipPull) {
  if (Test-Path $LocalOut) { Remove-Item -LiteralPath $LocalOut -Recurse -Force }
  Run-Cmd "scp -r ${Device}:$DeviceOut $LocalOut"
}
$trackArg = if ($SkipTrack) { "" } else { " --track" }
Run-Cmd "`"$PythonExe`" support\decode_yolov5_qnn_to_txt.py --qnn_output $LocalOut --eval_dir $LocalEval --meta $Meta --qnn_cpp $LocalQnnCpp --conf $Conf --iou $Iou --classes 2 3 5 7 --mot-class-id 1 --out_det `"$OutDetTxt`" --out_track `"$OutTrackTxt`"$trackArg --int-boxes"


