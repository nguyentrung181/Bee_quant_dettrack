# Bee_quant_dettrack

Code for the paper *Towards Multi-Object Tracking on Edge Devices: An Evaluation of Quantized Object Detection*.

The study deploys YOLOv5x detectors on the Qualcomm QCS6490 HTP v68 NPU with QAIRT, then tracks the on-device detections with OC-SORT on the CPU. It measures how quantization (W8A16, W8A8, and W8A8 with a head-range fix) changes detection and tracking quality relative to FP32. There are two workloads:

- **VnBeeTracking:** a 1-class bee detector (`best27.pt`) evaluated on 5 videos.
- **VNTraffic:** a COCO YOLOv5x evaluated on vehicle classes.

## Repository layout

| Path | Contents |
|---|---|
| `support/` | Host-side pipeline. It exports raw-head ONNX, letterboxes inputs, decodes QNN outputs, runs NMS, runs OC-SORT, computes detection metrics and box quality, and builds TrackEval datasets. |
| `weights/qcs6490_bee/` | Bee deployment flow from the first round (QAIRT 2.28). It holds the convert/quantize and `.so` build scripts, deploy/run/benchmark scripts for the board, and the head meta files. The step-by-step commands are in its `README.md`. |
| `weights/qcs6490_vehicle/` | The same flow for COCO YOLOv5x on VNTraffic. |
| `phase6/` | QAIRT 2.43 re-quantization. Covers graph variants (G1 Focus→Conv, G2 sigmoid heads), calibration prep, the build, the emulator and board runs, optrace/QHAS, and the evaluation summary. |
| `phase7/` | AIMET PTQ and QAT for W8A8 on a GPU server, with a device queue that compiles and evaluates the exports. |
| `phase8/` | VNTraffic re-run with QAIRT 2.43, including the W8A8 head-range fix (a `--quantization_overrides` clamp of the 3 pre-sigmoid head tensors). |
| `phase9/` | Paper revision. Includes 320-input runs, CPU-stage latency on the board in Python and C++ (`cpp/bench.cpp`), memory and power, the OC-SORT re-tracking after the OCM fix, the VNTraffic tracking analysis, LaTeX tables, qualitative figures, and result videos. |
| `patches/` | Patch for the vendored OC-SORT (see below). |
| `data/bee_gt/` | MOT ground truth for the 5 bee videos. |
| `results/bee/` | On-device detections and tracks for the two deployed bee models (see below). |

The bee videos are Video1–5: `2022-04-04-10-00`, `2022-04-05-08-00`, `2022-04-05-10-30`, `2022-04-06-10-30` and `2022-04-08-12-30`.

## Not included

- **Model weights and generated models.** This covers `best27.pt`, the raw-head ONNX files, the QNN `.cpp/.bin/.so` files, and the context binaries. GitHub limits files to 100 MB, and every one of these can be regenerated from the `.pt` with the scripts here.
- **Videos and calibration/evaluation `.raw` tensors.** The prep scripts regenerate the tensors from the videos.
- **Third-party repositories.** Clone them into the repository root:
  - `yolov5/`: [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5). It is used for export and for the FP32 baseline.
  - `Yolov5_StrongSORT_OSNet/`: [mikel-brostrom/Yolov5_StrongSORT_OSNet](https://github.com/mikel-brostrom/Yolov5_StrongSORT_OSNet), which supplies `trackers/ocsort`. The pinned commit was not recorded, so use a revision that still contains `trackers/ocsort/association.py`.
  - `Track_Eval/`: [TrackEval](https://github.com/JonathonLuiten/TrackEval).

### OC-SORT OCM fix

All tracking results in the paper were produced with `patches/ocsort_ocm_score_fix.patch` applied. In this fork, `associate()` scales the OCM direction cost by `detections[:,-1]`. Because the fork passes `[x1,y1,x2,y2,score,cls]`, that column is the class, which is always 0 here, so OCM was silently disabled. The patch uses the score column `[:,4]` instead. Apply it with:

```bash
cd Yolov5_StrongSORT_OSNet && git apply ../patches/ocsort_ocm_score_fix.patch
```

## Environment

- **Windows host:** Python 3.13 venv at `.venv`. Install it with `pip install -r requirements.txt` plus `torch` and `onnxruntime`. The PowerShell and Git Bash orchestration scripts run from here.
- **QAIRT conversion and quantization:** run in WSL Ubuntu 22.04. Rounds 6–9 used QAIRT 2.43.0.260128; the first round used 2.28.
- **AArch64 `.so` builds:** use WSL Ubuntu 20.04.
- **AIMET and QAT (phase 7):** run on a Linux GPU server with aimet-torch 2.28. The AIMET config is `phase7/tools/htp_quantsim_config_v68.json`.
- **Board:** a QCS6490 reached over ssh. Set the target first:
  - Git Bash: `export BEE_BOARD=root@<board-ip>`
  - PowerShell: `$env:BEE_BOARD = "root@<board-ip>"`
  - PowerShell scripts also accept `-Device`.
  - Phase 7 additionally needs `GPU_SERVER=<user>@<gpu-server>`.

**Paths:** the scripts assume the repository is checked out at `D:\Bee`, which is `/mnt/d/Bee` in WSL and `/d/Bee` in Git Bash. To use another location, change those prefixes.

## Evaluation setting used in the paper

| Setting | Bee | VNTraffic |
|---|---|---|
| Input | 640 | 640 |
| Frames | first 600 | 501 annotated |
| conf / NMS IoU | 0.5 / 0.5 | 0.25 / 0.30 |
| Detection match | IoU 0.5 | IoU 0.5 |
| Classes | 1 | COCO car, motorcycle, bus and truck, mapped to one class |

Tracking on both workloads uses OC-SORT with `det_thresh=0.45`, `iou=0.2` and `max_age=30`. It is scored with TrackEval in MOT17 layout using CLEAR, Identity and HOTA.

Calibration never uses evaluation frames:

- **Bee:** 200 frames taken from frame 1200 onward in the 5 videos.
- **VNTraffic:** 200 frames from AICC22-Custom.

## Typical commands

```powershell
# FP32 baseline detections
python support/detect_bee_pt_to_txt.py --size 640 --limit 600 --conf 0.5 --iou 0.5 ...
# Detection metrics
python support/eval_bee_detection_mot.py --gt data/bee_gt/2022-04-05-08-00.txt --det <det.txt> --iou 0.5 --out_json <out.json>
# Re-track a detection file with OC-SORT
python support/track_bee_detections_txt.py ...
# TrackEval
python support/prepare_bee_trackeval_dataset.py ...
cd Track_Eval; python scripts/run_mot_challenge.py --GT_FOLDER ... --TRACKERS_FOLDER ... --BENCHMARK MOT17 `
  --SPLIT_TO_EVAL train --TRACKERS_TO_EVAL <name> --DO_PREPROC False --METRICS CLEAR Identity HOTA
```

- **Full bee flow (export → calibration → convert → build → deploy → run → decode → evaluate):** `weights/qcs6490_bee/README.md`.
- **QAIRT 2.43 variant builds and queues:** `phase6/README.md`, `phase7/README.md` and `phase8/README.md`.

## Result files

`results/bee/W8A16/` and `results/bee/W8A8_headfix/` contain `VideoN_detections.txt` and `VideoN_tracks.txt`. These are the on-device results behind the paper's bee numbers:

- QAIRT 2.43
- O2 context binary
- first 600 frames
- OCM-fixed OC-SORT

The format is MOT: `frame,id,x,y,w,h,conf,1,1`. Frames are 1-based and coordinates are pixels in the original 1080×720 frame. Detections use `id=-1`. The ground truth in `data/bee_gt/` uses the same format.
