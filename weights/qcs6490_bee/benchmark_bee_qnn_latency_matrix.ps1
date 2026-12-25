param(
  [string]$Device = $env:BEE_BOARD,
  [string]$Deploy = "/trung/yolo_bee_bench",
  [string]$QairtRootOnBoard = "/root/qairt/2.43.0.260128",
  [string]$Video = "D:\Bee\video_test\Anh_ong_OC-SORT\Mat_do_ong_thap\2022-04-05-08-00.mp4",
  [int]$Limit = 600,
  [string]$OutDir = "output\bee_latency_benchmark_matrix",
  [string]$Prefix320Int = "best27_bee_raw_qcs6490_htp_v68_w8a16",
  [string]$Prefix640Int = "best27_bee_raw_qcs6490_htp_v68_640_w8a16",
  [string]$Prefix320Fp32 = "best27_bee_raw_qcs6490_htp_v68_320_fp32",
  [string]$Prefix640Fp32 = "best27_bee_raw_qcs6490_htp_v68_640_fp32"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$LocalEval = "weights\qcs6490_bee\video_inputs_letterbox"
$DeviceEval = "$Deploy/data/video_inputs_letterbox"
$DeviceOutBase = "$Deploy/data/bench_outputs"
$EvalScript = "weights\qcs6490_bee\qcs6490_htp_eval_model_device.sh"
$Summary = Join-Path $OutDir "summary_latency.csv"
"case,size,model,backend,frames,seconds,wall_fps,status" | Set-Content -LiteralPath $Summary -Encoding UTF8

$PythonExe = if (Test-Path (Join-Path $Root ".venv\Scripts\python.exe")) { Join-Path $Root ".venv\Scripts\python.exe" } else { "python" }

function Run-Required([string]$Cmd) {
  Write-Host ""
  Write-Host "==> $Cmd" -ForegroundColor Cyan
  cmd.exe /c $Cmd
  if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" }
}

function Run-Optional([string]$Cmd, [string]$LogPath) {
  Write-Host ""
  Write-Host "==> $Cmd" -ForegroundColor Cyan
  $cmdLog = $LogPath -replace '/', '\'
  cmd.exe /c "$Cmd > `"$cmdLog`" 2>&1"
  $exitCode = $LASTEXITCODE
  if (Test-Path $LogPath) {
    Get-Content -LiteralPath $LogPath -Tail 80 | ForEach-Object { Write-Host $_ }
  }
  return [int]$exitCode
}

function Prepare-Inputs([int]$Size) {
  if (Test-Path $LocalEval) { Remove-Item -LiteralPath $LocalEval -Recurse -Force }
  Run-Required "`"$PythonExe`" support\prep_bee_video_inputs_letterbox.py --video `"$Video`" --out_dir $LocalEval --device_dir $DeviceEval --size $Size --stride 1 --dtype float32 --limit $Limit"
  Run-Required "ssh $Device `"rm -rf $DeviceEval && mkdir -p $Deploy/data $DeviceEval $DeviceOutBase`""
  Run-Required "scp $EvalScript ${Device}:$Deploy/"
  Run-Required "scp $LocalEval\img_*.raw ${Device}:$DeviceEval/"
  Run-Required "scp $LocalEval\input_list_device.txt ${Device}:$DeviceEval/"
  Run-Required "ssh $Device `"test -f $DeviceEval/input_list_device.txt && wc -l $DeviceEval/input_list_device.txt && ls -lh $DeviceEval/input_list_device.txt`""
}

function Add-Summary([string]$Name, [int]$Size, [string]$ModelPrefix, [string]$Backend, [double]$Seconds, [string]$Status) {
  $fps = if ($Seconds -gt 0) { $Limit / $Seconds } else { 0 }
  $secondsText = "{0:N3}" -f $Seconds
  $fpsText = "{0:N3}" -f $fps
  $safeStatus = ($Status -replace "`r|`n", " " -replace '"', "''")
  "$Name,$Size,$ModelPrefix,$Backend,$Limit,$secondsText,$fpsText,""$safeStatus""" | Add-Content -LiteralPath $Summary -Encoding UTF8
}

function Invoke-BenchCase([string]$Name, [int]$Size, [string]$ModelPrefix, [string]$Backend) {
  Prepare-Inputs -Size $Size
  $caseDir = Join-Path $OutDir $Name
  New-Item -ItemType Directory -Force -Path $caseDir | Out-Null
  $log = Join-Path $caseDir "run.log"
  $deviceOut = "$DeviceOutBase/$Name"
  $remote = "cd $Deploy && DEPLOY=$Deploy QAIRT_ROOT=$QairtRootOnBoard QAIRT_LIB_DIR=$Deploy/qnn_lib MODEL_PREFIX=$ModelPrefix INPUT_LIST=$DeviceEval/input_list_device.txt OUTPUT_DIR=$deviceOut PERF_PROFILE=burst PROFILING_LEVEL=basic"
  if ($Backend -ne "") { $remote += " BACKEND=$Backend" }
  $remote += " sh qcs6490_htp_eval_model_device.sh"
  $cmd = "ssh $Device `"$remote`""

  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $exitCode = Run-Optional -Cmd $cmd -LogPath $log
  $sw.Stop()
  $status = if ($exitCode -eq 0) { "ok" } else { "exit_$exitCode" }
  Add-Summary -Name $Name -Size $Size -ModelPrefix $ModelPrefix -Backend $Backend -Seconds $sw.Elapsed.TotalSeconds -Status $status
}

# Run NPU first by default. CPU cases can be run later because INT+CPU may fail at graph prepare.
if (-not $CpuOnly) {
  Invoke-BenchCase -Name "320_int_npu"  -Size 320 -ModelPrefix $Prefix320Int  -Backend ""
  Invoke-BenchCase -Name "640_int_npu"  -Size 640 -ModelPrefix $Prefix640Int  -Backend ""
}
if (-not $NpuOnly) {
  Invoke-BenchCase -Name "320_fp32_cpu" -Size 320 -ModelPrefix $Prefix320Fp32 -Backend "$Deploy/qnn_lib/libQnnCpu.so"
  Invoke-BenchCase -Name "320_int_cpu"  -Size 320 -ModelPrefix $Prefix320Int  -Backend "$Deploy/qnn_lib/libQnnCpu.so"
  Invoke-BenchCase -Name "640_fp32_cpu" -Size 640 -ModelPrefix $Prefix640Fp32 -Backend "$Deploy/qnn_lib/libQnnCpu.so"
  Invoke-BenchCase -Name "640_int_cpu"  -Size 640 -ModelPrefix $Prefix640Int  -Backend "$Deploy/qnn_lib/libQnnCpu.so"
}

Write-Host "Benchmark summary: $Summary"
Get-Content -LiteralPath $Summary



