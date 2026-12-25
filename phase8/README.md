# Phase 8: YOLOv5x COCO on VNTraffic with QAIRT 2.43 (W8A16, W8A8)

This phase reruns the vehicle experiment from the paper (Table 4) and from the "Vehicle Tracking" section of `report.md`. It uses the phase-6 toolchain: QAIRT 2.43, context binaries at O2/O3 keeping the faster one, and board .23.

## Settings

The settings match the earlier run:

- **Detection:** conf 0.25, NMS 0.30, COCO classes 2/3/5/7 mapped to MOT class 1, float boxes.
- **Detection eval:** IoU 0.5 against `VNTraffic_GroundTruth.txt`, with a GT frame offset of +1 and all GT classes kept.
- **Tracking:** OC-SORT with defaults (det_thresh 0.45, iou 0.2, max_age 30).
- **TrackEval:** MOT17 layout, sequence `MOT-02-DPM`, 510 frames at 1920×1080, duplicate GT id/frame removed with `largest`.

Calibration uses the 200 frames of AICC22-Custom, a different camera and dataset. The earlier run calibrated on the VNTraffic eval video itself.

## Variants

| Name | Graph | Quant |
|---|---|---|
| fp32_g0 | raw heads | ORT FP32 on the host (reference through the same chain) |
| veh_v1_g0_w8a16 | raw heads | QAIRT PTQ W8A16 |
| veh_v2_g0_w8a8 | raw heads | QAIRT PTQ W8A8 |
| veh_v3_g2_w8a8_head10 | + Sigmoid heads | W8A8, with the 3 pre-sigmoid head tensors clamped to [-10,10] through a 3-entry `--quantization_overrides` file (`onnx/g2_head10_overrides.json`). This is the phase-7 fix. |
| bee_v8_g12_w8a8_head10 | bee G1+G2 | The same QAIRT-only clamp on the bee model, evaluated on Video2 (results in phase6/results). It tests whether the bee fix needs AIMET at all. |

## Files

- Queue: `tools/vehicle_queue.sh`, logging to `QUEUE_LOG.md`.
- Results table: `results/SUMMARY.md`. It also includes the old report/paper rows for comparison.
- The queue waits for the phase-7 device queue to finish, because the board and WSL are shared. The FP32 ORT reference runs immediately.
