param(
  [Parameter(Mandatory=$true)] [string]$Video,
  [string]$HostRoot = "output\phase5_fp32_640",
  [string]$EdgeRoot = "output\phase5_w8a16_640",
  [string]$OutRoot = "output\phase5_visual_compare",
  [string]$PythonExe = "",
  [double]$MatchIou = 0.5,
  [int]$MinOverlap = 3,
  [int]$MinLen = 3,
  [int]$TopK = 40
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

if ($PythonExe -eq "") {
  $venvPython = Join-Path $Root ".venv\Scripts\python.exe"
  $PythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }
}

$stem = [System.IO.Path]::GetFileNameWithoutExtension($Video)
$hostTxt = Join-Path $HostRoot "$stem\${stem}_fp32_640_conf05_tracks.txt"
$edgeTxt = Join-Path $EdgeRoot "$stem\${stem}_qcs6490_w8a16_640_conf05_tracks.txt"
$outDir = Join-Path $OutRoot "$stem\track_segments"

Write-Host "Video : $Video"
Write-Host "Host  : $hostTxt"
Write-Host "Edge  : $edgeTxt"
Write-Host "Out   : $outDir"

& $PythonExe support\visualize_bee_track_segments.py `
  --video $Video `
  --host $hostTxt `
  --edge $edgeTxt `
  --out_dir $outDir `
  --match-iou $MatchIou `
  --min-overlap $MinOverlap `
  --min-len $MinLen `
  --topk $TopK

if ($LASTEXITCODE -ne 0) { throw "visualize track segments failed with exit code $LASTEXITCODE" }
