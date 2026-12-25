param(
  [string]$Videos = "2022-04-08-12-30,2022-04-06-10-30,2022-04-05-10-30,2022-04-05-08-00,2022-04-04-10-00",
  [string]$DetRoot = "output\phase5_w8a16_640",
  [string]$OutRoot = "output\phase5_w8a16_640\tracker_sweep_existing_dets",
  [string]$TrackEvalRoot = "Track_Eval\data_phase5_tracker_sweep_existing_dets",
  [string]$PythonExe = "",
  [string]$OcsortIous = "0.10,0.15,0.20,0.25",
  [string]$OcsortDetThreshes = "0.45,0.50",
  [string]$MaxAges = "30,45,60",
  [int]$Frames = 600,
  [switch]$Force
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

if ($PythonExe -eq "") {
  $venvPython = Join-Path $Root ".venv\Scripts\python.exe"
  $PythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }
}

function Split-List([string]$Text) {
  return @($Text.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
}

function Run-Cmd([string]$Cmd) {
  $script:CmdCounter += 1
  $logPath = Join-Path $script:LogDir ("cmd_{0:D5}.log" -f $script:CmdCounter)
  Write-Host ("==> [{0:D5}] {1}" -f $script:CmdCounter, $Cmd) -ForegroundColor Cyan
  cmd.exe /c "$Cmd > `"$logPath`" 2>&1"
  if ($LASTEXITCODE -ne 0) {
    if (Test-Path -LiteralPath $logPath) {
      Write-Host "---- command log tail: $logPath ----" -ForegroundColor Yellow
      Get-Content -LiteralPath $logPath -Tail 80
    }
    throw "Command failed with exit code $LASTEXITCODE"
  }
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

function Write-Utf8NoBomLines([string]$Path, [string[]]$Lines) {
  $parent = Split-Path -Parent $Path
  if ($parent -and -not (Test-Path $parent)) {
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
  }
  [System.IO.File]::WriteAllLines((Resolve-Path -LiteralPath $parent).Path + "\" + (Split-Path -Leaf $Path), $Lines, [System.Text.UTF8Encoding]::new($false))
}

function Format-Cell($Value, [int]$Digits = 3) {
  if ($null -eq $Value) { return "" }
  return ([double]$Value).ToString("F$Digits", [System.Globalization.CultureInfo]::InvariantCulture)
}

$videoList = Split-List $Videos
$iouList = Split-List $OcsortIous
$detThreshList = Split-List $OcsortDetThreshes
$maxAgeList = Split-List $MaxAges

New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null
$script:LogDir = Join-Path $OutRoot "logs"
New-Item -ItemType Directory -Force -Path $script:LogDir | Out-Null
$script:CmdCounter = 0
$rows = New-Object System.Collections.Generic.List[object]

foreach ($stem in $videoList) {
  $videoPath = "video_test\Anh_ong_OC-SORT\Mat_do_ong_thap\$stem.mp4"
  $gt = Join-Path $DetRoot "$stem\${stem}_gt_${Frames}f.txt"
  $det = Join-Path $DetRoot "$stem\${stem}_qcs6490_w8a16_640_conf05_detections.txt"
  if (-not (Test-Path -LiteralPath $gt)) { throw "GT not found: $gt" }
  if (-not (Test-Path -LiteralPath $det)) { throw "Detection TXT not found: $det" }

  foreach ($assocIou in $iouList) {
    foreach ($detThresh in $detThreshList) {
      foreach ($maxAge in $maxAgeList) {
        $tag = "iou$($assocIou.Replace('.','p'))_det$($detThresh.Replace('.','p'))_age$maxAge"
        $cfgOut = Join-Path $OutRoot "$stem\$tag"
        New-Item -ItemType Directory -Force -Path $cfgOut | Out-Null
        $track = Join-Path $cfgOut "${stem}_${tag}_tracks.txt"
        $dataRoot = Join-Path $TrackEvalRoot "$stem\$tag"
        $trackerName = "QNN_W8A16_640_$tag"
        $trackSummary = Join-Path $dataRoot "trackers\mot_challenge\MOT17-train\$trackerName\pedestrian_summary.txt"

        if ($Force -or -not (Test-Path -LiteralPath $trackSummary)) {
          Run-Cmd "`"$PythonExe`" support\track_bee_detections_txt.py --det `"$det`" --out_track `"$track`" --frames $Frames --ocsort-det-thresh $detThresh --ocsort-iou $assocIou --ocsort-max-age $maxAge --int-boxes"
          Run-Cmd "`"$PythonExe`" support\prepare_bee_trackeval_dataset.py --gt `"$gt`" --tracker `"$track`" --video `"$videoPath`" --data_root `"$dataRoot`" --seq `"$stem`" --tracker_name $trackerName --seq_length $Frames"
          $trackEvalPython = if ([System.IO.Path]::IsPathRooted($PythonExe)) { $PythonExe } else { Join-Path $Root $PythonExe }
          Run-Cmd "powershell -NoProfile -ExecutionPolicy Bypass -Command `"`$env:PYTHONUTF8='1'; `$env:PYTHONIOENCODING='utf-8'; Push-Location Track_Eval; & `"$trackEvalPython`" scripts\run_mot_challenge.py --GT_FOLDER `"$($dataRoot.Replace('Track_Eval\', ''))\gt\mot_challenge`" --TRACKERS_FOLDER `"$($dataRoot.Replace('Track_Eval\', ''))\trackers\mot_challenge`" --BENCHMARK MOT17 --SPLIT_TO_EVAL train --TRACKERS_TO_EVAL $trackerName --DO_PREPROC False --METRICS CLEAR Identity HOTA --PLOT_CURVES False --PRINT_RESULTS False --PRINT_CONFIG False --TIME_PROGRESS False; Pop-Location`""
        }

        $trk = Read-TrackEvalSummary $trackSummary
        if ($null -eq $trk) {
          Write-Warning "Missing TrackEval summary: $trackSummary"
          continue
        }

        $rows.Add([pscustomobject]@{
          Video = $stem
          OcsortIou = [double]$assocIou
          OcsortDetThresh = [double]$detThresh
          MaxAge = [int]$maxAge
          HOTA = [double]$trk["HOTA"]
          DetA = [double]$trk["DetA"]
          AssA = [double]$trk["AssA"]
          LocA = [double]$trk["LocA"]
          MOTA = [double]$trk["MOTA"]
          MOTP = [double]$trk["MOTP"]
          IDF1 = [double]$trk["IDF1"]
          IDR = [double]$trk["IDR"]
          IDP = [double]$trk["IDP"]
          IDSW = [int]$trk["IDSW"]
          Frag = [int]$trk["Frag"]
          Dets = [int]$trk["Dets"]
          IDs = [int]$trk["IDs"]
          TrackFile = $track
          SummaryFile = $trackSummary
        })
      }
    }
  }
}

$csvPath = Join-Path $OutRoot "tracker_sweep_results.csv"
$rows | Sort-Object Video, OcsortIou, OcsortDetThresh, MaxAge | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $csvPath

$summaryLines = @()
$summaryLines += "# Tracker Sweep - Existing QNN Detection TXT"
$summaryLines += ""
$summaryLines += "Inputs: existing QNN W8A16 640 detection TXT at `conf=0.5`, 600 frames."
$summaryLines += ""
$summaryLines += "Important: because detections were already filtered at `conf=0.5`, `ocsort_det_thresh <= 0.5` has little/no effect except strict threshold boundary cases."
$summaryLines += ""
$summaryLines += 'CSV: `tracker_sweep_results.csv`'
$summaryLines += ""

$summaryLines += "## Best Per Video By HOTA"
$summaryLines += ""
$summaryLines += "| Video | iou_threshold | det_thresh | max_age | HOTA | MOTA | IDF1 | MOTP | IDSW | Frag |"
$summaryLines += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
foreach ($stem in $videoList) {
  $best = $rows | Where-Object { $_.Video -eq $stem } | Sort-Object @{Expression="HOTA";Descending=$true}, @{Expression="IDF1";Descending=$true}, @{Expression="MOTA";Descending=$true} | Select-Object -First 1
  $summaryLines += "| ``$stem`` | $(Format-Cell $best.OcsortIou 2) | $(Format-Cell $best.OcsortDetThresh 2) | $($best.MaxAge) | $(Format-Cell $best.HOTA) | $(Format-Cell $best.MOTA) | $(Format-Cell $best.IDF1) | $(Format-Cell $best.MOTP) | $($best.IDSW) | $($best.Frag) |"
}

$summaryLines += ""
$summaryLines += "## Best Global Config By Average HOTA"
$summaryLines += ""
$summaryLines += "| iou_threshold | det_thresh | max_age | Avg HOTA | Avg MOTA | Avg IDF1 | Avg MOTP | Sum IDSW | Sum Frag |"
$summaryLines += "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
$groups = $rows | Group-Object OcsortIou, OcsortDetThresh, MaxAge
$globalRows = @()
foreach ($g in $groups) {
  $items = @($g.Group)
  $globalRows += [pscustomobject]@{
    OcsortIou = $items[0].OcsortIou
    OcsortDetThresh = $items[0].OcsortDetThresh
    MaxAge = $items[0].MaxAge
    AvgHOTA = ($items | Measure-Object HOTA -Average).Average
    AvgMOTA = ($items | Measure-Object MOTA -Average).Average
    AvgIDF1 = ($items | Measure-Object IDF1 -Average).Average
    AvgMOTP = ($items | Measure-Object MOTP -Average).Average
    SumIDSW = ($items | Measure-Object IDSW -Sum).Sum
    SumFrag = ($items | Measure-Object Frag -Sum).Sum
  }
}
foreach ($row in ($globalRows | Sort-Object @{Expression="AvgHOTA";Descending=$true}, @{Expression="AvgIDF1";Descending=$true} | Select-Object -First 10)) {
  $summaryLines += "| $(Format-Cell $row.OcsortIou 2) | $(Format-Cell $row.OcsortDetThresh 2) | $($row.MaxAge) | $(Format-Cell $row.AvgHOTA) | $(Format-Cell $row.AvgMOTA) | $(Format-Cell $row.AvgIDF1) | $(Format-Cell $row.AvgMOTP) | $($row.SumIDSW) | $($row.SumFrag) |"
}

$summaryPath = Join-Path $OutRoot "tracker_sweep_summary.md"
Write-Utf8NoBomLines -Path $summaryPath -Lines ([string[]]$summaryLines)

Write-Host ""
Write-Host "Sweep done."
Write-Host "CSV    : $csvPath"
Write-Host "Summary: $summaryPath"
