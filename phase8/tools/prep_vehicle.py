"""Phase 8 (VNTraffic, YOLOv5x COCO) host preparation.

- calib: every frame of AICC22-Custom (200 frames, other camera/dataset, so calibration stays outside the VNTraffic eval set),
  float32 NHWC RGB /255 letterbox 640 (same as support/bee_qnn_utils), raw_calib_list.txt + manifest.json
- ONNX: veh640_g0 (raw heads, copy of weights/qcs6490_vehicle) and veh640_g2 (+ Sigmoid on the 3 heads, phase-6 adapt_onnx)
- overrides: veh640_g2_head<L>.json = QAIRT encodings for the 3 pre-sigmoid head tensors only, clamped to [-L, L]
  (phase-7 finding: INT8 on the raw head logits is what breaks W8A8); same file for the bee G2 graph.

python phase8/tools/prep_vehicle.py
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "support"))
from bee_qnn_utils import letterbox_bgr_to_rgb_float  # noqa: E402

P8 = ROOT / "phase8"
VEH = ROOT / "weights/qcs6490_vehicle"


def calib():
    out = P8 / "data/calib_aicc22_640"
    if (out / "raw_calib_list.txt").is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / "Vehicle_Tracking/AICC22-Custom/AICC22-Custom_Original-video.mp4"))
    names, items = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        arr, _ = letterbox_bgr_to_rgb_float(f, 640)
        data = np.ascontiguousarray(arr, dtype=np.float32)
        n = f"{len(names):03d}.raw"
        data.tofile(out / n)
        names.append(n)
        items.append({"file": n, "video": "AICC22-Custom", "frame": len(names) - 1, "sha1": hashlib.sha1(data.tobytes()).hexdigest()})
    (out / "raw_calib_list.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"size": 640, "layout": "NHWC", "dtype": "float32", "items": items}, indent=1), encoding="utf-8")
    print(f"calib {len(names)} frames -> {out}")


def onnx_variants():
    od = P8 / "onnx"
    od.mkdir(parents=True, exist_ok=True)
    g0, m0 = od / "veh640_g0.onnx", od / "veh640_g0_meta.json"
    if not g0.is_file():
        shutil.copy(VEH / "yolov5x_raw_heads_640.onnx", g0)
        meta = json.loads((VEH / "yolov5x_raw_heads_640_meta.json").read_text(encoding="utf-8"))
        meta.update({"sigmoid_in_graph": False, "adaptations": []})
        m0.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    g2 = od / "veh640_g2.onnx"
    if not g2.is_file():
        subprocess.run([sys.executable, str(ROOT / "phase6/tools/adapt_onnx.py"), "--inp", str(g0), "--meta", str(m0),
                        "--out", str(g2), "--sigmoid"], check=True)
    for L in (10,):
        enc = {"activation_encodings": {f"output_s{s}_logits": [{"bitwidth": 8, "min": -float(L), "max": float(L),
                                                                "dtype": "int", "is_symmetric": "False"}] for s in (8, 16, 32)},
               "param_encodings": {}}
        (od / f"g2_head{L}_overrides.json").write_text(json.dumps(enc, indent=1), encoding="utf-8")
    print("onnx ->", sorted(p.name for p in od.iterdir()))


if __name__ == "__main__":
    calib()
    onnx_variants()
