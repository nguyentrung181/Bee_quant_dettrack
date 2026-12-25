# Bee YOLOv5x QCS6490 HTP/V68 QAIRT Flow

This folder contains the QCS6490 deployment flow for `D:\Bee\weight_detect_bee\best27.pt`.

Model facts:

```text
classes      : 1 (bee)
strides      : [8, 16, 32]
raw channels : 18 per head
default size : 640
raw heads    : output_s8, output_s16, output_s32
```

Board defaults:

```text
Deploy dir : /trung/yolo_bee
QAIRT SDK  : /root/qairt/2.46.0.260424
Backend    : libQnnHtp.so
Skel dir   : lib/hexagon-v68/unsigned
```

## 1. Export `.pt` To Raw-Head ONNX

Run on Windows/PyTorch env:

```powershell
python support\export_bee_raw_heads.py `
  --weights weight_detect_bee\best27.pt `
  --out weights\qcs6490_bee\best27_bee_raw_heads.onnx `
  --meta weights\qcs6490_bee\best27_bee_raw_heads_meta.json `
  --img-size 640
```

For a faster 320 experiment, use `--img-size 320` and keep the same size in calibration/video prep.

## 2. Prepare Calibration Inputs

Example using the low-density bee videos:

```powershell
python support\prep_bee_calib_inputs_letterbox.py `
  --data video_test\Anh_ong_OC-SORT\Mat_do_ong_thap `
  --out_dir weights\qcs6490_bee\calib_inputs_letterbox `
  --device_dir /trung/yolo_bee/calib_inputs_letterbox `
  --size 640 `
  --video-stride 30 `
  --shuffle `
  --seed 42 `
  --limit 1000
```

## 3. Convert/Quantize On WSL Ubuntu 22.04

```bash
cd /mnt/d/Bee
source /mnt/d/qairt/2.46.0.260424/bin/envsetup.sh

CLEAN=1 ACT_BITWIDTH=8 WEIGHTS_BITWIDTH=8 \
  bash weights/qcs6490_bee/qairt228_bee_raw_convert_qcs6490.sh
```

## 4. Build AArch64 `.so` On WSL Ubuntu 20.04

```bash
cd /mnt/d/Bee
source /mnt/d/qairt/2.46.0.260424/bin/envsetup.sh

ACT_BITWIDTH=8 WEIGHTS_BITWIDTH=8 \
  QNN_AARCH64_UBUNTU_GCC_94=/ \
  bash weights/qcs6490_bee/qairt228_bee_raw_build_so_ubuntu20_qcs6490.sh
```

## 5. Deploy To Board

```powershell
powershell -ExecutionPolicy Bypass -File weights\qcs6490_bee\deploy_bee_qcs6490_model_to_board.ps1 `
  -Device root@<board-ip> `
  -Deploy "/trung/yolo_bee" `
  -QairtRootOnBoard "/root/qairt/2.46.0.260424"
```

## 6. Run A Video And Render Detections

```powershell
powershell -ExecutionPolicy Bypass -File weights\qcs6490_bee\run_bee_video_qnn_visualize.ps1 `
  -Device root@<board-ip> `
  -Deploy "/trung/yolo_bee" `
  -QairtRootOnBoard "/root/qairt/2.46.0.260424" `
  -Video "D:\Bee\video_test\Anh_ong_OC-SORT\Mat_do_ong_thap\2022-04-05-08-00.mp4" `
  -Size 640 `
  -Limit 600 `
  -Conf 0.5 `
  -Iou 0.5 `
  -OutVideo "output\qcs6490_bee_detect.mp4"
```

Output:

```text
weights/qcs6490_bee/qnn_htp_v68_video_output/
output/qcs6490_bee_detect.mp4
output/qcs6490_bee_detections.txt
output/qcs6490_bee_ocsort_tracks.txt
```

Detection TXT format:

```text
frame,-1,x,y,w,h,conf,1,1
```

Tracking TXT format for TrackEval:

```text
frame,track_id,x,y,w,h,conf,1,1
```

## 7. Detection Metrics Against MOT GT

```powershell
python support\eval_bee_detection_mot.py `
  --gt "video_test\Anh_ong_OC-SORT\Mat_do_ong_thap\2022-04-05-08-00.txt" `
  --det "output\qcs6490_bee_detections.txt" `
  --iou 0.5 `
  --out_json "output\qcs6490_bee_detect_metrics.json"
```

## 8. Prepare TrackEval Dataset

```powershell
python support\prepare_bee_trackeval_dataset.py `
  --gt "video_test\Anh_ong_OC-SORT\Mat_do_ong_thap\2022-04-05-08-00.txt" `
  --tracker "output\qcs6490_bee_ocsort_tracks.txt" `
  --video "video_test\Anh_ong_OC-SORT\Mat_do_ong_thap\2022-04-05-08-00.mp4" `
  --data_root "Track_Eval\data_qcs6490_bee\2022-04-05-08-00" `
  --seq "2022-04-05-08-00" `
  --tracker_name QCS6490_Bee_OCSORT
```

Then from `Track_Eval`:

```powershell
python scripts\run_mot_challenge.py `
  --GT_FOLDER "data_qcs6490_bee\2022-04-05-08-00\gt\mot_challenge" `
  --TRACKERS_FOLDER "data_qcs6490_bee\2022-04-05-08-00\trackers\mot_challenge" `
  --BENCHMARK MOT17 `
  --SPLIT_TO_EVAL train `
  --TRACKERS_TO_EVAL QCS6490_Bee_OCSORT `
  --DO_PREPROC False `
  --METRICS CLEAR Identity HOTA
```

## 9. Batch Video Folder

```powershell
powershell -ExecutionPolicy Bypass -File weights\qcs6490_bee\run_bee_batch_qnn_eval.ps1 `
  -Device root@<board-ip> `
  -VideoDir "D:\Bee\video_test\Anh_ong_OC-SORT\Mat_do_ong_thap" `
  -Size 640 `
  -Limit 600
```
