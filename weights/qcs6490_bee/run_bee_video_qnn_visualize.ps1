param(
  [string]$Device = $env:BEE_BOARD,
  [string]$Deploy = "/trung/yolo_bee",
  [string]$QairtRootOnBoard = "/root/qairt/2.46.0.260424",
  [string]$ModelPrefix = "best27_bee_raw_qcs6490_htp_v68_w8a8",
  [string]$Video = "D:\Bee\video_test\Anh_ong_OC-SORT\Mat_do_ong_thap\2022-04-05-08-00.mp4",
  [int]$Size = 640,
  [int]$Stride = 1,
  [int]$Limit = 600,
  [string]$InputDtype = "float32",
  [double]$Conf = 0.5,
  [double]$Iou = 0.5,
  [string]$PerfProfile = "burst",
  [string]$ProfilingLevel = "basic",
  [string]$LogLevel = "",
  [string]$Backend = "",
  [string]$PlatformOptions = "",
  [string]$ExtraArgs = "",
  [string]$Meta = "",
  [string]$PythonExe = "",
  [string]$OutVideo = "output\qcs6490_bee_detect.mp4",
  [string]$OutDetTxt = "output\qcs6490_bee_detections.txt",
  [string]$OutTrackTxt = "output\qcs6490_bee_ocsort_tracks.txt",
  [switch]$NoIntBoxes,
  [switch]$SkipTxt,
  [switch]$SkipRender,
  [switch]$SkipPrepare,
  [switch]$SkipPush,
  [switch]$SkipRun,
  [switch]$SkipPull
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$LocalEval = "weights\qcs6490_bee\video_inputs_letterbox"
$LocalOut = "weights\qcs6490_bee\qnn_htp_v68_video_output"
$DeviceEval = "$Deploy/data/video_inputs_letterbox"
$DeviceOut = "$Deploy/data/qnn_htp_v68_video_output"
$LocalQnnCpp = "weights\qcs6490_bee\best27_bee_raw_qcs6490_htp_v68_qnn_src\$ModelPrefix.cpp"
if ($Meta -eq "") {
  $Meta = if ($Size -eq 640) {
    "weights\qcs6490_bee\best27_bee_raw_heads_640_meta.json"
  } else {
    "weights\qcs6490_bee\best27_bee_raw_heads_meta.json"
  }
}

function Run-Cmd([string]$Cmd) {
  Write-Host ""
  Write-Host "==> $Cmd" -ForegroundColor Cyan
  cmd.exe /c $Cmd
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed with exit code $LASTEXITCODE"
  }
}

Set-Location $Root
if ($PythonExe -eq "") {
  $venvPython = Join-Path $Root ".venv\Scripts\python.exe"
  $PythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }
}

if (-not $SkipPrepare) {
  if (Test-Path $LocalEval) {
    Remove-Item -LiteralPath $LocalEval -Recurse -Force
  }
  $prep = "`"$PythonExe`" support\prep_bee_video_inputs_letterbox.py --video `"$Video`" --out_dir $LocalEval --device_dir $DeviceEval --size $Size --stride $Stride --dtype $InputDtype"
  if ($InputDtype -eq "uint8") {
    $prep += " --qnn_cpp $LocalQnnCpp"
  }
  if ($Limit -gt 0) {
    $prep += " --limit $Limit"
  }
  Run-Cmd $prep
}

if (-not $SkipPush) {
  Run-Cmd "ssh $Device `"rm -rf $DeviceEval && mkdir -p $Deploy/data $DeviceEval $Deploy/video`""
  Run-Cmd "scp `"$Video`" ${Device}:$Deploy/video/input_video.mp4"
  Run-Cmd "scp weights\qcs6490_bee\qcs6490_htp_eval_model_device.sh ${Device}:$Deploy/"
  Run-Cmd "scp $LocalEval\img_*.raw ${Device}:$DeviceEval/"
  Run-Cmd "scp $LocalEval\input_list_device.txt ${Device}:$DeviceEval/"
  Run-Cmd "ssh $Device `"ls -lh $DeviceEval/img_0000.raw $DeviceEval/input_list_device.txt`""
}

if (-not $SkipRun) {
  $remote = "cd $Deploy && DEPLOY=$Deploy QAIRT_ROOT=$QairtRootOnBoard QAIRT_LIB_DIR=$Deploy/qnn_lib MODEL_PREFIX=$ModelPrefix INPUT_LIST=$DeviceEval/input_list_device.txt OUTPUT_DIR=$DeviceOut PERF_PROFILE=$PerfProfile PROFILING_LEVEL=$ProfilingLevel"
  if ($LogLevel -ne "") {
    $remote += " LOG_LEVEL=$LogLevel"
  }
  if ($PlatformOptions -ne "") {
    $remote += " PLATFORM_OPTIONS='$PlatformOptions'"
  }
  if ($Backend -ne "") {
    $remote += " BACKEND=$Backend"
  }
  if ($ExtraArgs -ne "") {
    $remote += " EXTRA_ARGS='$ExtraArgs'"
  }
  $remote += " sh qcs6490_htp_eval_model_device.sh"
  Run-Cmd "ssh $Device `"$remote`""
}

if (-not $SkipPull) {
  if (Test-Path $LocalOut) {
    Remove-Item -LiteralPath $LocalOut -Recurse -Force
  }
  Run-Cmd "scp -r ${Device}:$DeviceOut $LocalOut"
}

if (-not $SkipTxt) {
  $decode = "`"$PythonExe`" support\decode_bee_qnn_to_txt.py --qnn_output $LocalOut --eval_dir $LocalEval --meta $Meta --qnn_cpp $LocalQnnCpp --conf $Conf --iou $Iou --out_det `"$OutDetTxt`" --out_track `"$OutTrackTxt`" --track"
  if (-not $NoIntBoxes) {
    $decode += " --int-boxes"
  }
  Run-Cmd $decode
}

if (-not $SkipRender) {
  Run-Cmd "`"$PythonExe`" support\render_bee_qnn_video_detections.py --qnn_output $LocalOut --eval_dir $LocalEval --meta $Meta --qnn_cpp $LocalQnnCpp --conf $Conf --iou $Iou --out `"$OutVideo`""
}
