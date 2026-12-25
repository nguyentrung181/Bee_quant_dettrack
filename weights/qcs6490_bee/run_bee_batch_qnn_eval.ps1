param(
  [string]$Device = $env:BEE_BOARD,
  [string]$Deploy = "/trung/yolo_bee",
  [string]$QairtRootOnBoard = "/root/qairt/2.46.0.260424",
  [string]$ModelPrefix = "best27_bee_raw_qcs6490_htp_v68_w8a8",
  [string]$VideoDir = "D:\Bee\video_test\Anh_ong_OC-SORT\Mat_do_ong_thap",
  [string]$GtDir = "",
  [int]$Size = 640,
  [int]$Stride = 1,
  [int]$Limit = 600,
  [string]$InputDtype = "uint8",
  [double]$Conf = 0.5,
  [double]$Iou = 0.5,
  [string]$OutRoot = "output\qcs6490_bee_batch",
  [string]$TrackEvalRoot = "Track_Eval\data_qcs6490_bee",
  [switch]$SkipRender,
  [switch]$SkipTrackEvalPrep
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function Run-Cmd([string]$Cmd) {
  Write-Host ""
  Write-Host "==> $Cmd" -ForegroundColor Cyan
  cmd.exe /c $Cmd
  if ($LASTEXITCODE -ne 0) {
    throw "Command failed with exit code $LASTEXITCODE"
  }
}

Set-Location $Root

if ($GtDir -eq "") {
  $GtDir = $VideoDir
}

$videos = Get-ChildItem -LiteralPath $VideoDir -File |
  Where-Object { $_.Extension.ToLowerInvariant() -in @(".mp4", ".avi", ".mov", ".mkv", ".m4v") } |
  Sort-Object Name

if ($videos.Count -eq 0) {
  throw "No videos found in $VideoDir"
}

foreach ($video in $videos) {
  $stem = [System.IO.Path]::GetFileNameWithoutExtension($video.Name)
  $outDir = Join-Path $OutRoot $stem
  $outVideo = Join-Path $outDir "${stem}_qcs6490_bee_detect.mp4"
  $outDet = Join-Path $outDir "${stem}_detections.txt"
  $outTrack = Join-Path $outDir "${stem}_ocsort_tracks.txt"
  $metrics = Join-Path $outDir "${stem}_detect_metrics.json"
  New-Item -ItemType Directory -Force -Path $outDir | Out-Null

  $run = "powershell -ExecutionPolicy Bypass -File weights\qcs6490_bee\run_bee_video_qnn_visualize.ps1 -Device $Device -Deploy `"$Deploy`" -QairtRootOnBoard `"$QairtRootOnBoard`" -ModelPrefix $ModelPrefix -Video `"$($video.FullName)`" -Size $Size -Stride $Stride -Limit $Limit -InputDtype $InputDtype -Conf $Conf -Iou $Iou -OutVideo `"$outVideo`" -OutDetTxt `"$outDet`" -OutTrackTxt `"$outTrack`""
  if ($SkipRender) {
    $run += " -SkipRender"
  }
  Run-Cmd $run

  $gt = Join-Path $GtDir "$stem.txt"
  if (Test-Path $gt) {
    Run-Cmd "python support\eval_bee_detection_mot.py --gt `"$gt`" --det `"$outDet`" --iou 0.5 --out_json `"$metrics`""
    if (-not $SkipTrackEvalPrep) {
      $seq = $stem
      $dataRoot = Join-Path $TrackEvalRoot $stem
      Run-Cmd "python support\prepare_bee_trackeval_dataset.py --gt `"$gt`" --tracker `"$outTrack`" --video `"$($video.FullName)`" --data_root `"$dataRoot`" --seq `"$seq`" --tracker_name QCS6490_Bee_OCSORT"
    }
  } else {
    Write-Warning "GT not found for ${stem}: $gt"
  }
}

Write-Host "Batch done: $OutRoot"
