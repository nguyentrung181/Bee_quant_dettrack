param(
  [Parameter(Mandatory=$true)] [string]$Video,
  [ValidateSet("det", "track")] [string]$Mode = "det",
  [string]$HostRoot = "output\phase5_fp32_640",
  [string]$EdgeRoot = "output\phase5_w8a16_640",
  [string]$OutRoot = "output\phase5_visual_compare",
  [string]$PythonExe = "",
  [double]$Iou = 0.5,
  [double]$GtIou = 0.5,
  [int]$Frames = 600,
  [int]$TopK = 80,
  [switch]$DrawMatched,
  [switch]$DrawGt
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

if ($PythonExe -eq "") {
  $venvPython = Join-Path $Root ".venv\Scripts\python.exe"
  $PythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }
}

$stem = [System.IO.Path]::GetFileNameWithoutExtension($Video)
if ($Mode -eq "det") {
  $hostTxt = Join-Path $HostRoot "$stem\${stem}_fp32_640_conf05_detections.txt"
  $edgeTxt = Join-Path $EdgeRoot "$stem\${stem}_qcs6490_w8a16_640_conf05_detections.txt"
} else {
  $hostTxt = Join-Path $HostRoot "$stem\${stem}_fp32_640_conf05_tracks.txt"
  $edgeTxt = Join-Path $EdgeRoot "$stem\${stem}_qcs6490_w8a16_640_conf05_tracks.txt"
}
$gtTxt = Join-Path $EdgeRoot "$stem\${stem}_gt_${Frames}f.txt"
$outDir = Join-Path $OutRoot "$stem\$Mode"

$argsList = @(
  "support\visualize_bee_host_edge_cases.py",
  "--video", $Video,
  "--host", $hostTxt,
  "--edge", $edgeTxt,
  "--out_dir", $outDir,
  "--iou", $Iou,
  "--gt-iou", $GtIou,
  "--frames", $Frames,
  "--topk", $TopK
)
if (Test-Path -LiteralPath $gtTxt) { $argsList += @("--gt", $gtTxt) }
if ($DrawMatched) { $argsList += "--draw-matched" }
if ($DrawGt) { $argsList += "--draw-gt" }

Write-Host "Video : $Video"
Write-Host "Mode  : $Mode"
Write-Host "Host  : $hostTxt"
Write-Host "Edge  : $edgeTxt"
Write-Host "GT    : $gtTxt"
Write-Host "Out   : $outDir"
& $PythonExe @argsList
if ($LASTEXITCODE -ne 0) { throw "visualize failed with exit code $LASTEXITCODE" }