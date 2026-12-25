param(
  [string]$Device = $env:BEE_BOARD,
  [string]$Deploy = "/trung/yolo_bee",
  [string]$ModelPrefix = "best27_bee_raw_qcs6490_htp_v68_w8a8",
  [string]$QairtRootOnBoard = "/root/qairt/2.46.0.260424",
  [string]$QairtRootLocal = "D:\qairt\2.46.0.260424",
  [switch]$SkipProbe
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$ModelSo = Join-Path $Root "weights\qcs6490_bee\best27_bee_raw_qcs6490_htp_v68_qnn_libs\aarch64-ubuntu-gcc9.4\lib$ModelPrefix.so"
$QnnBin = Join-Path $Root "weights\qcs6490_bee\best27_bee_raw_qcs6490_htp_v68_qnn_src\$ModelPrefix.bin"
$Meta = if ($ModelPrefix -match "640") { Join-Path $Root "weights\qcs6490_bee\best27_bee_raw_heads_640_meta.json" } else { Join-Path $Root "weights\qcs6490_bee\best27_bee_raw_heads_meta.json" }
$LocalHtpSkelDir = Join-Path $QairtRootLocal "lib\hexagon-v68\unsigned"
$LocalQairtTargetLibDir = Join-Path $QairtRootLocal "lib\aarch64-ubuntu-gcc9.4"
$RequiredTargetLibs = @(
  "libQnnHtp.so",
  "libQnnHtpPrepare.so",
  "libQnnHtpV68Stub.so",
  "libQnnHtpNetRunExtensions.so",
  "libQnnSystem.so",
  "libQnnCpu.so"
)

if (-not (Test-Path $ModelSo)) { throw "Model .so not found: $ModelSo" }
if (-not (Test-Path $Meta)) { throw "Meta not found: $Meta" }
if (-not (Test-Path $LocalHtpSkelDir)) { throw "HTP V68 skel dir not found: $LocalHtpSkelDir" }
if (-not (Test-Path $LocalQairtTargetLibDir)) { throw "QAIRT target lib dir not found: $LocalQairtTargetLibDir" }
foreach ($lib in $RequiredTargetLibs) {
  $path = Join-Path $LocalQairtTargetLibDir $lib
  if (-not (Test-Path $path)) { throw "Required QAIRT target lib not found: $path" }
}

Set-Location $Root

ssh $Device "mkdir -p $Deploy $Deploy/htp_lib $Deploy/qnn_lib"
scp $ModelSo "${Device}:$Deploy/"
if (Test-Path $QnnBin) {
  scp $QnnBin "${Device}:$Deploy/"
}
foreach ($lib in $RequiredTargetLibs) {
  scp (Join-Path $LocalQairtTargetLibDir $lib) "${Device}:$Deploy/qnn_lib/"
}
scp $Meta "${Device}:$Deploy/best27_bee_raw_heads_meta.json"
scp weights\qcs6490_bee\qcs6490_board_qnn_probe.sh "${Device}:$Deploy/"
scp weights\qcs6490_bee\qcs6490_htp_eval_model_device.sh "${Device}:$Deploy/"
scp weights\qcs6490_bee\qcs6490_htp_generate_context_device.sh "${Device}:$Deploy/"
scp -r "$LocalHtpSkelDir\*" "${Device}:$Deploy/htp_lib/"

ssh $Device "chmod -R a+rX $Deploy $Deploy/htp_lib $Deploy/qnn_lib && cd $Deploy && chmod +x qcs6490_*.sh"`nif (-not $SkipProbe) {`n  ssh $Device "cd $Deploy && DEPLOY=$Deploy QAIRT_ROOT=$QairtRootOnBoard QAIRT_LIB_DIR=$Deploy/qnn_lib QAIRT_DSP_DIR=$Deploy/htp_lib MODEL_PREFIX=$ModelPrefix sh qcs6490_board_qnn_probe.sh"`n}

Write-Host "Deployed bee QCS6490 model/scripts to ${Device}:$Deploy"






