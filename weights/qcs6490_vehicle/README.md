# QCS6490 Vehicle YOLOv5x Pipeline

Dataset: `D:\Bee\Vehicle_Tracking`.

The pretrained YOLOv5x COCO detector is multi-class. For MOT-style vehicle evaluation, keep COCO class ids `2 3 5 7` (`car`, `motorcycle`, `bus`, `truck`) and write one vehicle class id in the output TXT.

## 1. Export raw-head ONNX

```powershell
cd D:\Bee
python support\export_yolov5_raw_heads.py `
  --weights D:\Bee\weights\qcs6490_vehicle\yolov5x.pt `
  --out weights\qcs6490_vehicle\yolov5x_raw_heads_640.onnx `
  --meta weights\qcs6490_vehicle\yolov5x_raw_heads_640_meta.json `
  --img-size 640
```

## 2. Prepare calibration frames

```powershell
python support\prep_bee_calib_inputs_letterbox.py `
  --data D:\Bee\Vehicle_Tracking\AICC22-Custom\AICC22-Custom_Original-video.mp4 D:\Bee\Vehicle_Tracking\VNTraffic\VNTraffic_Original-video.mp4 `
  --out_dir weights\qcs6490_vehicle\calib_inputs_letterbox_640 `
  --size 640 `
  --limit 1000 `
  --shuffle
```

## 3. Convert and build W8A16

```bash
cd /mnt/d/Bee
source /mnt/d/qairt/2.43.0.260128/bin/envsetup.sh
CLEAN=1 ACT_BITWIDTH=16 WEIGHTS_BITWIDTH=8 \
  bash weights/qcs6490_vehicle/qairt228_yolov5x_raw_convert_qcs6490.sh
MODEL_PREFIX=yolov5x_raw_qcs6490_w8a16 \
  bash weights/qcs6490_vehicle/qairt228_yolov5x_raw_build_so_ubuntu20_qcs6490.sh
```

## 4. Deploy and run one video

```powershell
powershell -ExecutionPolicy Bypass -File weights\qcs6490_vehicle\deploy_vehicle_qcs6490_model_to_board.ps1 `
  -Device root@<board-ip> `
  -Deploy /trung/yolo_vehicle `
  -QairtRootOnBoard /root/qairt/2.43.0.260128 `
  -QairtRootLocal D:\qairt\2.43.0.260128 `
  -ModelPrefix yolov5x_raw_qcs6490_w8a16

powershell -ExecutionPolicy Bypass -File weights\qcs6490_vehicle\run_vehicle_video_qnn_eval.ps1 `
  -Device root@<board-ip> `
  -Deploy /trung/yolo_vehicle `
  -QairtRootOnBoard /root/qairt/2.43.0.260128 `
  -ModelPrefix yolov5x_raw_qcs6490_w8a16 `
  -Video D:\Bee\Vehicle_Tracking\AICC22-Custom\AICC22-Custom_Original-video.mp4 `
  -Size 640 `
  -Limit 600 `
  -Conf 0.25 `
  -Iou 0.45 `
  -OutDetTxt output\vehicle\AICC22-Custom\qnn_w8a16_640_detections.txt `
  -OutTrackTxt output\vehicle\AICC22-Custom\qnn_w8a16_640_tracks.txt
```

## 5. FP32 host baseline detection TXT

```powershell
python support\detect_yolov5_pt_to_txt.py `
  --weights D:\Bee\weights\qcs6490_vehicle\yolov5x.pt `
  --video D:\Bee\Vehicle_Tracking\AICC22-Custom\AICC22-Custom_Original-video.mp4 `
  --size 640 `
  --conf 0.25 `
  --iou 0.45 `
  --classes 2 3 5 7 `
  --mot-class-id 1 `
  --limit 600 `
  --out output\vehicle\AICC22-Custom\fp32_640_detections.txt
```


