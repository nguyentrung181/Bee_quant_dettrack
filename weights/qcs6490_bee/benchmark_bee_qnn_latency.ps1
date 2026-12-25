param(
  [string]$Device = $env:BEE_BOARD,
  [string]$Deploy = "/trung/yolo_bee_bench",
  [string]$QairtRootOnBoard = "/root/qairt/2.43.0.260128",
  [string]$Video = "D:\Bee\video_test\Anh_ong_OC-SORT\Mat_do_ong_thap\2022-04-05-08-00.mp4",
  [int]$Size = 640,
  [int]$Limit = 600,
  [string]$W8A16Prefix = "best27_bee_raw_qcs6490_htp_v68_640_w8a16",
  [string]$Fp32Prefix = "best27_bee_raw_qcs6490_htp_v68_640_fp32",
  [string]$OutDir = "output\bee_latency_benchmark"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$RunScript = "weights\qcs6490_bee\run_bee_video_qnn_visualize.ps1"
$Summary = Join-Path $OutDir "summary_latency.txt"
"case,model,backend,frames,seconds,wall_fps,status" | Set-Content -LiteralPath $Summary -Encoding UTF8

function Invoke-BenchCase([string]$Name, [string]$ModelPrefix, [string]$Backend, [switch]$Prepare) {
  $caseDir = Join-Path $OutDir $Name
  New-Item -ItemType Directory -Force -Path $caseDir | Out-Null
  $cmdArgs = @(
    "-ExecutionPolicy", "Bypass", "-File", $RunScript,
    "-Device", $Device,
    "-Deploy", $Deploy,
    "-QairtRootOnBoard", $QairtRootOnBoard,
    "-ModelPrefix", $ModelPrefix,
    "-Video", $Video,
    "-Size", "$Size",
    "-Limit", "$Limit",
    "-InputDtype", "float32",
    "-SkipTxt",
    "-SkipRender"
  )
  if (-not $Prepare) { $cmdArgs += @("-SkipPrepare", "-SkipPush") }
  if ($Backend -ne "") { $cmdArgs += @("-Backend", $Backend) }
  $log = Join-Path $caseDir "run.log"
  $status = "ok"
  $elapsed = [double]::NaN
  try {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & powershell @cmdArgs 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { throw "powershell exited with $LASTEXITCODE" }
    $sw.Stop()
    $elapsed = $sw.Elapsed.TotalSeconds
  } catch {
    $status = "fail: $($_.Exception.Message)"
    if ($sw) { $sw.Stop(); $elapsed = $sw.Elapsed.TotalSeconds }
  }
  $fps = if ($elapsed -gt 0) { $Limit / $elapsed } else { 0 }
  "$Name,$ModelPrefix,$Backend,$Limit,{0:N3},{1:N3},$status" -f $elapsed,$fps | Add-Content -LiteralPath $Summary -Encoding UTF8
}

Invoke-BenchCase -Name "w8a16_npu" -ModelPrefix $W8A16Prefix -Backend "" -Prepare
Invoke-BenchCase -Name "w8a16_cpu" -ModelPrefix $W8A16Prefix -Backend "$Deploy/qnn_lib/libQnnCpu.so"
Invoke-BenchCase -Name "fp32_cpu" -ModelPrefix $Fp32Prefix -Backend "$Deploy/qnn_lib/libQnnCpu.so"

Write-Host "Benchmark summary: $Summary"
Get-Content -LiteralPath $Summary



