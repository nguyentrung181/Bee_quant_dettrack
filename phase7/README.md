# Phase 7: AIMET PTQ, then QAT W8A8 (handbook stage 07)

Goal: make W8A8 usable. On the board, W8A8 runs at about 46 ms versus about 105 ms for W8A16, but its Video2 F1 is only 45–57 (W8A16 gets 88.5). The phase-6 attempts did not fix this: sigmoid on the heads (G2), CLE and percentile calibration all failed.

## Where things run

| Part | Where | Environment |
|---|---|---|
| AIMET PTQ, QAT (GPU) | GPU server `$GPU_SERVER:~/sigM_ps/bee_qat` (RTX 4070 12 GB) | `../detect_audit/venv_qat`: Python 3.13, torch 2.11 cu128, aimet-torch 2.28. Missing yolov5 imports (IPython, seaborn) are stubbed in `tools/_stubs`. |
| Compile (QAIRT 2.43, `--quantization_overrides`) | Local WSL Ubuntu-22.04 | `phase6/tools/build_variant.sh` with env `OVERRIDES=<*_fixed.encodings>` |
| Latency, Video2 and 5-video accuracy | Board `$BEE_BOARD:/AI/bee` | Same chain as phase 6: results land in `phase6/results/` and `SUMMARY.md` |

Server layout:
- `yolov5/`: copy of D:/Bee/yolov5.
- `weights/best27.pt`.
- `data/video/*.mp4|txt`: md5 checked.
- `data/calib_640/`: the exact phase-6 calibration set.
- `data/train_set/`: the training dataset (dates 03-26/27, disjoint from the eval videos 04-04…04-08).
- `tools/`: mirror of `phase7/tools`.
- `work/`: outputs.

## Graph and conventions

- **Graph:** G2, which is raw heads plus Sigmoid, so outputs lie in [0,1]. This is the same graph as v3/v4/v5. Conv and BN are fused. `aimet_torch.model_preparer` turns the residual adds and concats into modules, so they get quantizers, as they do on the device. This gives 315 quantized modules.
- **AIMET config:** `tools/htp_quantsim_config_v68.json`, the same one used for fire/smoke, with signed encodings.
- **Choices are made without the eval GT:**
  - "agree" is the F1 of sim detections against FP32 detections on 32 calibration frames (taken from frames ≥ 1200).
  - "val" is F1 at conf 0.5 on the 120 val images of the training set.
  - Video2 GT metrics are reported only. They are never used to choose.

## Sim vs device check (Video2, 600 frames)

| | sim F1 | device F1 |
|---|---|---|
| FP32 | 88.41 | 88.50 (ORT) |
| W8A16 | 88.48 | 88.46 |
| W8A8 tf_enhanced | 47.41 | 44.98 (v3) |
| W8A8 tf | 46.28 | – |

The sim reproduces the device collapse, so sim results can be used for diagnosis and for QAT.

## Server queue (`tools/run_queue.sh`, log `work/QUEUE.md`)

1. **`sweep`:** W8A16, W8A8 with tfe/tf/pct calibration, weights-only (`w8_only`), activations-only (`a8_only`), and W16A8. Results in `work/ptq/sweep/sweep.json`.
2. **Pick the scheme:** the W8A8 calibration scheme is chosen by agree F1 (`pick.py scheme`). Then export `ptq_w8a8_<S>` to check that sim and device match.
3. **`sens`:** QuantAnalyzer-style sensitivity with two passes. `only_on`: one activation at INT8, all others float. `to16`: one activation raised to INT16. Results in `work/ptq/sens/`.
4. **`mp`:** W8A8 with the k most damaging activations at INT16, k = 1, 2, 4, 8, 16, 32. Export k = 4 and k = 16 for latency on the device.
5. **QAT smoke test, then two QAT runs:**
   - `qat1_range`: range learning only, lr 2e-5, batch 4×4, 10 epochs.
   - `qat2_w1e6`: adds weight-lr 1e-6, batch 2×8.
   - Both initialise from the calibrated PTQ state and train on 650 train images.
   - Loss: YOLOv5 target assignment plus CIoU/obj BCE, computed on the fake-quantized post-sigmoid heads.
   - Epoch selection: val F1 + agree F1, with epoch 0 included.
6. **Handoff:** each finished export writes `READY`.

Peak GPU memory is about 10.4 GB at batch 4. Batch 8 runs out of memory.

## Device queue (`tools/device_queue.sh`, log `phase7/QUEUE_LOG.md`)

1. Wait for the phase-6 resume queue to finish.
2. Poll the server for `READY` exports. For each one, pull the ONNX and encodings, compile with overrides, measure latency at O3/O2 and keep the faster, then run Video2.
3. When the server queue is done, run the QAT runs and the mixed-precision PTQ on the 4 other videos.

To restart either queue, see the header of each script. Both are resumable: finished steps and exports are skipped.
