param(
  [Parameter(Mandatory=$true)]
  [string]$Video,
  [string]$Device = $env:BEE_BOARD,
  [string]$Deploy = "/trung/yolo_bee_228_w8a16_640",
  [string]$QairtRootOnBoard = "/root/qairt/2.28.2.241116",
  [string]$ModelPrefix = "best27_bee_raw_qcs6490_htp_v68_640_w8a16",
  [string]$Gt = "",
  [string]$OutRoot = "output\phase5_w8a16_640",
  [string]$TrackEvalRoot = "Track_Eval\data_phase5_w8a16_640",
  [string]$PythonExe = "",
  [int]$Size = 640,
  [int]$Limit = 600,
  [int]$Stride = 1,
  [double]$Conf = 0.5,
  [double]$Iou = 0.5,
  [switch]$SkipRender,
  [switch]$SkipEval,
  [switch]$SkipTrackEval,
  [switch]$SkipProfileCsv,
  [switch]$NoIntBoxes,
  [switch]$SkipPrepare,
  [switch]$SkipPush,
  [switch]$SkipRun,
  [switch]$SkipPull
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
if ($PythonExe -eq "") {
  $venvPython = Join-Path $Root ".venv\Scripts\python.exe"
  $PythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }
}

function Run-Cmd([string]$Cmd) {
  Write-Host ""
  Write-Host "==> $Cmd" -ForegroundColor Cyan
  cmd.exe /c $Cmd
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed with exit code $LASTEXITCODE"
  }
}

function Write-Utf8NoBomLines([string]$Path, [string[]]$Lines) {
  $parent = Split-Path -Parent $Path
  if ($parent -and -not (Test-Path $parent)) {
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
  }
  [System.IO.File]::WriteAllLines((Resolve-Path -LiteralPath $parent).Path + "\" + (Split-Path -Leaf $Path), $Lines, [System.Text.UTF8Encoding]::new($false))
}

function Format-Num($Value, [int]$Digits = 3) {
  if ($null -eq $Value) { return "N/A" }
  return ([double]$Value).ToString("F$Digits", [System.Globalization.CultureInfo]::InvariantCulture)
}

function Format-Pct($Value) {
  if ($null -eq $Value) { return "N/A" }
  return (([double]$Value) * 100.0).ToString("F2", [System.Globalization.CultureInfo]::InvariantCulture) + "%"
}

function Read-JsonMetrics([string]$Path) {
  if (-not (Test-Path -LiteralPath $Path)) { return $null }
  return (Get-Content -Raw -Encoding UTF8 -LiteralPath $Path | ConvertFrom-Json)
}

function Read-TrackEvalSummary([string]$Path) {
  if (-not (Test-Path -LiteralPath $Path)) { return $null }
  $lines = Get-Content -Encoding UTF8 -LiteralPath $Path | Where-Object { $_.Trim() -ne "" }
  if ($lines.Count -lt 2) { return $null }
  $keys = $lines[0].Trim() -split '\s+'
  $vals = $lines[1].Trim() -split '\s+'
  $out = @{}
  for ($i = 0; $i -lt [Math]::Min($keys.Count, $vals.Count); $i++) {
    $num = 0.0
    if ([double]::TryParse($vals[$i], [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$num)) {
      $out[$keys[$i]] = $num
    } else {
      $out[$keys[$i]] = $vals[$i]
    }
  }
  return $out
}

function Get-ProfileAverageUs([string]$Path, [string]$TimingSource, [string]$EventIdentifier) {
  if (-not (Test-Path -LiteralPath $Path)) { return $null }
  $values = New-Object System.Collections.Generic.List[double]
  foreach ($line in Get-Content -Encoding UTF8 -LiteralPath $Path) {
    if ($line -notmatch ',EXECUTE,') { continue }
    $parts = $line.Split(',', 7) | ForEach-Object { $_.Trim() }
    if ($parts.Count -lt 7) { continue }
    if ($parts[1] -ne "EXECUTE") { continue }
    if ($parts[3] -ne "US") { continue }
    if ($parts[4] -ne $TimingSource) { continue }
    if ($EventIdentifier -eq "Graph" -and $parts[6] -notlike "Graph 0:*") { continue }
    if ($EventIdentifier -ne "Graph" -and $parts[6] -ne $EventIdentifier) { continue }
    $num = 0.0
    if ([double]::TryParse($parts[2], [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$num)) {
      $values.Add($num)
    }
  }
  if ($values.Count -eq 0) { return $null }
  return ($values | Measure-Object -Average).Average
}

function Get-ProfileCountAverage([string]$Path, [string]$EventIdentifier) {
  if (-not (Test-Path -LiteralPath $Path)) { return $null }
  $values = New-Object System.Collections.Generic.List[double]
  foreach ($line in Get-Content -Encoding UTF8 -LiteralPath $Path) {
    if ($line -notmatch ',EXECUTE,') { continue }
    $parts = $line.Split(',', 7) | ForEach-Object { $_.Trim() }
    if ($parts.Count -lt 7) { continue }
    if ($parts[1] -eq "EXECUTE" -and $parts[3] -eq "COUNT" -and $parts[6] -eq $EventIdentifier) {
      $num = 0.0
      if ([double]::TryParse($parts[2], [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$num)) {
        $values.Add($num)
      }
    }
  }
  if ($values.Count -eq 0) { return $null }
  return ($values | Measure-Object -Average).Average
}

function Fps-From-Us($ValueUs) {
  if ($null -eq $ValueUs -or [double]$ValueUs -le 0) { return $null }
  return 1000000.0 / [double]$ValueUs
}

function Write-Phase5Summary(
  [string]$Path,
  [string]$Stem,
  [string]$VideoPath,
  [string]$OutDet,
  [string]$OutTrack,
  [string]$OutVideo,
  [string]$DetEval05,
  [string]$DetEval03,
  [string]$TrackSummary,
  [string]$ProfileCsv,
  [int]$Size,
  [int]$Limit,
  [double]$Conf,
  [double]$Iou
) {
  $d05 = Read-JsonMetrics $DetEval05
  $d03 = Read-JsonMetrics $DetEval03
  $trk = Read-TrackEvalSummary $TrackSummary
  $netrunUs = Get-ProfileAverageUs $ProfileCsv "NETRUN" "Graph"
  $qnnUs = Get-ProfileAverageUs $ProfileCsv "BACKEND" "QNN (execute) time"
  $accelUs = Get-ProfileAverageUs $ProfileCsv "BACKEND" "QNN accelerator (execute) time"
  $hvx = Get-ProfileCountAverage $ProfileCsv "Number of HVX threads used"

  $lines = @()
  $lines += "Phase 5 Summary - $Stem"
  $lines += "Generated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
  $lines += ""
  $lines += "Config"
  $lines += "  Video      : $VideoPath"
  $lines += "  Model      : QCS6490 Bee W8A16 HTP v68"
  $lines += "  Input size : $Size"
  $lines += "  Frames     : $Limit"
  $lines += "  Conf / IoU : $Conf / $Iou"
  $lines += ""
  $lines += "Detection @ IoU 0.5"
  if ($null -ne $d05) {
    $lines += "  GT / Dets  : $($d05.gt) / $($d05.detections)"
    $lines += "  TP/FP/FN   : $($d05.tp) / $($d05.fp) / $($d05.fn)"
    $lines += "  Precision  : $(Format-Pct $d05.precision)"
    $lines += "  Recall     : $(Format-Pct $d05.recall)"
    $lines += "  F1         : $(Format-Pct $d05.f1)"
    $lines += "  AP         : $(Format-Pct $d05.ap)"
  } else {
    $lines += "  N/A"
  }
  $lines += ""
  $lines += "Detection @ IoU 0.3"
  if ($null -ne $d03) {
    $lines += "  Precision  : $(Format-Pct $d03.precision)"
    $lines += "  Recall     : $(Format-Pct $d03.recall)"
    $lines += "  F1         : $(Format-Pct $d03.f1)"
    $lines += "  AP         : $(Format-Pct $d03.ap)"
  } else {
    $lines += "  N/A"
  }
  $lines += ""
  $lines += "Tracking / TrackEval"
  if ($null -ne $trk) {
    $lines += "  HOTA       : $(Format-Num $trk['HOTA'])"
    $lines += "  DetA / AssA: $(Format-Num $trk['DetA']) / $(Format-Num $trk['AssA'])"
    $lines += "  MOTA / MOTP: $(Format-Num $trk['MOTA']) / $(Format-Num $trk['MOTP'])"
    $lines += "  IDF1       : $(Format-Num $trk['IDF1'])"
    $lines += "  CLR_Re/Pr  : $(Format-Num $trk['CLR_Re']) / $(Format-Num $trk['CLR_Pr'])"
    $lines += "  IDSW / Frag: $($trk['IDSW']) / $($trk['Frag'])"
    $lines += "  Dets/GT    : $($trk['Dets']) / $($trk['GT_Dets'])"
    $lines += "  IDs/GT_IDs : $($trk['IDs']) / $($trk['GT_IDs'])"
  } else {
    $lines += "  N/A"
  }
  $lines += ""
  $lines += "Profiling"
  $lines += "  NetRun avg execute         : $(Format-Num ($netrunUs / 1000.0)) ms, FPS $(Format-Num (Fps-From-Us $netrunUs))"
  $lines += "  QNN avg execute            : $(Format-Num ($qnnUs / 1000.0)) ms, FPS $(Format-Num (Fps-From-Us $qnnUs))"
  $lines += "  QNN accelerator avg execute: $(Format-Num ($accelUs / 1000.0)) ms, FPS $(Format-Num (Fps-From-Us $accelUs))"
  $lines += "  HVX threads                : $(Format-Num $hvx 0)"
  $lines += ""
  $lines += "Files"
  $lines += "  Detections : $OutDet"
  $lines += "  Tracks     : $OutTrack"
  $lines += "  Video      : $OutVideo"
  $lines += "  Profile CSV: $ProfileCsv"

  Write-Utf8NoBomLines -Path $Path -Lines ([string[]]$lines)
}

$videoPath = (Resolve-Path -LiteralPath $Video).Path
$stem = [System.IO.Path]::GetFileNameWithoutExtension($videoPath)
$outDir = Join-Path $OutRoot $stem
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$variantSuffix = if ($NoIntBoxes) { "_no_round" } else { "" }
$outVideo = Join-Path $outDir "${stem}_qcs6490_w8a16_640_conf05${variantSuffix}.mp4"
$outDet = Join-Path $outDir "${stem}_qcs6490_w8a16_640_conf05${variantSuffix}_detections.txt"
$outTrack = Join-Path $outDir "${stem}_qcs6490_w8a16_640_conf05${variantSuffix}_tracks.txt"
$detEval05 = Join-Path $outDir "${stem}${variantSuffix}_detect_eval_iou05.json"
$detEval03 = Join-Path $outDir "${stem}${variantSuffix}_detect_eval_iou03.json"
$gtLimited = Join-Path $outDir "${stem}_gt_${Limit}f.txt"
$profileCsv = Join-Path $outDir "${stem}${variantSuffix}_qnn_profile.csv"
$summaryTxt = Join-Path $outDir "${stem}${variantSuffix}_summary.txt"
$meta = "weights\qcs6490_bee\best27_bee_raw_heads_640_meta.json"
$trackerName = if ($NoIntBoxes) { "QCS6490_Bee_W8A16_640_OCSORT_NO_ROUND" } else { "QCS6490_Bee_W8A16_640_OCSORT" }
$seq = "${stem}_qcs6490_w8a16_640${variantSuffix}_${Limit}f"
$trackSummary = Join-Path $TrackEvalRoot "$stem\trackers\mot_challenge\MOT17-train\$trackerName\pedestrian_summary.txt"

if ($Gt -eq "") {
  $candidateGt = [System.IO.Path]::ChangeExtension($videoPath, ".txt")
  if (Test-Path -LiteralPath $candidateGt) {
    $Gt = $candidateGt
  }
}

$run = "powershell -ExecutionPolicy Bypass -File weights\qcs6490_bee\run_bee_video_qnn_visualize.ps1 -Device $Device -Deploy `"$Deploy`" -QairtRootOnBoard `"$QairtRootOnBoard`" -ModelPrefix $ModelPrefix -Video `"$videoPath`" -Size $Size -Stride $Stride -Limit $Limit -Conf $Conf -Iou $Iou -InputDtype float32 -Meta $meta -PythonExe `"$PythonExe`" -OutVideo `"$outVideo`" -OutDetTxt `"$outDet`" -OutTrackTxt `"$outTrack`""
if ($SkipRender) { $run += " -SkipRender" }
if ($NoIntBoxes) { $run += " -NoIntBoxes" }
if ($SkipPrepare) { $run += " -SkipPrepare" }
if ($SkipPush) { $run += " -SkipPush" }
if ($SkipRun) { $run += " -SkipRun" }
if ($SkipPull) { $run += " -SkipPull" }
Run-Cmd $run

if (-not $SkipEval) {
  if ($Gt -eq "" -or -not (Test-Path -LiteralPath $Gt)) {
    Write-Warning "GT not found. Skipping detection eval and TrackEval. Expected: $Gt"
  } else {
    $gtLines = Get-Content -Encoding UTF8 -LiteralPath $Gt |
      Where-Object {
        if ($_ -match '^\s*$') { $false } else {
          [double](($_ -replace '^\uFEFF','' -split '[,\s]+')[0]) -le $Limit
        }
      } |
      ForEach-Object { ($_ -replace '^\uFEFF','') -replace '\s+', ',' }
    Write-Utf8NoBomLines -Path $gtLimited -Lines ([string[]]$gtLines)

    Run-Cmd "`"$PythonExe`" support\eval_bee_detection_mot.py --gt `"$gtLimited`" --det `"$outDet`" --iou 0.5 --out_json `"$detEval05`""
    Run-Cmd "`"$PythonExe`" support\eval_bee_detection_mot.py --gt `"$gtLimited`" --det `"$outDet`" --iou 0.3 --out_json `"$detEval03`""

    if (-not $SkipTrackEval) {
      $dataRoot = Join-Path $TrackEvalRoot $stem
      Run-Cmd "`"$PythonExe`" support\prepare_bee_trackeval_dataset.py --gt `"$gtLimited`" --tracker `"$outTrack`" --video `"$videoPath`" --data_root `"$dataRoot`" --seq `"$seq`" --tracker_name $trackerName --seq_length $Limit"
      $trackEvalPython = if ([System.IO.Path]::IsPathRooted($PythonExe)) { $PythonExe } else { Join-Path $Root $PythonExe }
      Run-Cmd "powershell -NoProfile -ExecutionPolicy Bypass -Command `"`$env:PYTHONUTF8='1'; `$env:PYTHONIOENCODING='utf-8'; Push-Location Track_Eval; & `"$trackEvalPython`" scripts\run_mot_challenge.py --GT_FOLDER `"$($dataRoot.Replace('Track_Eval\', ''))\gt\mot_challenge`" --TRACKERS_FOLDER `"$($dataRoot.Replace('Track_Eval\', ''))\trackers\mot_challenge`" --BENCHMARK MOT17 --SPLIT_TO_EVAL train --TRACKERS_TO_EVAL $trackerName --DO_PREPROC False --METRICS CLEAR Identity HOTA --PLOT_CURVES False; Pop-Location`""
    }
  }
}

if (-not $SkipProfileCsv) {
  $viewer = "D:\camera_demo_q5\Qualcomm\AIStack\QAIRT\2.28.2.241116\bin\x86_64-windows-msvc\qnn-profile-viewer.exe"
  $profileLog = "weights\qcs6490_bee\qnn_htp_v68_video_output\qnn-profiling-data.log"
  if ((Test-Path -LiteralPath $viewer) -and (Test-Path -LiteralPath $profileLog)) {
    Run-Cmd "`"$viewer`" --input_log `"$profileLog`" --output `"$profileCsv`""
  } else {
    Write-Warning "qnn-profile-viewer or profiling log not found. Skipping profile CSV."
  }
}

Write-Phase5Summary `
  -Path $summaryTxt `
  -Stem $stem `
  -VideoPath $videoPath `
  -OutDet $outDet `
  -OutTrack $outTrack `
  -OutVideo $outVideo `
  -DetEval05 $detEval05 `
  -DetEval03 $detEval03 `
  -TrackSummary $trackSummary `
  -ProfileCsv $profileCsv `
  -Size $Size `
  -Limit $Limit `
  -Conf $Conf `
  -Iou $Iou

Write-Host ""
Write-Host "Phase 5 video done: $stem" -ForegroundColor Green
Write-Host "Output dir : $outDir"
Write-Host "Detections : $outDet"
Write-Host "Tracks     : $outTrack"
Write-Host "Video      : $outVideo"
Write-Host "Summary    : $summaryTxt"
