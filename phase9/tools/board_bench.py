"""Runs ON THE BOARD (python3 + numpy + cv2, scipy/filterpy unpacked under --py): per-stage CPU latency of the host-side
pipeline around the NPU, on real frames and real QNN outputs of the same frames:
  read   cv2.imread of the JPEG frame (stands in for camera/video decode)
  pre    letterbox + BGR->RGB + /255 float32 (support/bee_qnn_utils.letterbox_bgr_to_rgb_float, same as the eval inputs)
  post   anchor decode + NMS + class filter + scale back (bee_qnn_utils decode_head/nms/scale_boxes_back), outputs preloaded
  track  OC-SORT update (Yolov5_StrongSORT_OSNet/trackers/ocsort, det_thresh 0.45, iou 0.2, max_age 30)
Prints one "BENCH ..." line (mean / p50 / p95 ms per stage, dets and tracks per frame, peak RSS).
python3 board_bench.py --tag bee640 --frames <dir of frame_*.jpg> --outputs <dir of Result_*> --meta meta.json --size 640 \
    --conf 0.5 --iou 0.5 [--classes 2 3 5 7] --n 300
"""
import argparse
import json
import os
import resource
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--frames", required=True)
p.add_argument("--outputs", required=True)
p.add_argument("--meta", required=True)
p.add_argument("--size", type=int, required=True)
p.add_argument("--conf", type=float, default=0.5)
p.add_argument("--iou", type=float, default=0.5)
p.add_argument("--classes", type=int, nargs="*", default=None)
p.add_argument("--n", type=int, default=300)
p.add_argument("--warmup", type=int, default=5)
p.add_argument("--py", default=os.path.dirname(os.path.abspath(__file__)) + "/py")
a = p.parse_args()
sys.path.insert(0, a.py)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from bee_qnn_utils import decode_head, letterbox_bgr_to_rgb_float, nms, output_hwc_shapes, scale_boxes_back  # noqa: E402
from ocsort.ocsort import OCSort  # noqa: E402

cv2.setNumThreads(1)  # one CPU core, like a single-threaded app loop


class T(np.ndarray):  # OCSort.update calls .numpy() on torch tensors; give numpy arrays the same method
    def numpy(self):
        return np.asarray(self)


meta = json.load(open(a.meta))
shapes = output_hwc_shapes(meta)
sig = not meta.get("sigmoid_in_graph", False)
jpgs = sorted(f for f in os.listdir(a.frames) if f.endswith(".jpg"))[: a.n]
res = sorted((d for d in os.listdir(a.outputs) if d.startswith("Result_")), key=lambda d: int(d.split("_")[1]))[: a.n]
n = min(len(jpgs), len(res))
tracker = OCSort(det_thresh=0.45, iou_threshold=0.2, max_age=30, use_byte=False)
st = {k: [] for k in ("read", "pre", "post", "track")}
nd = nt = 0
for i in range(n):
    t0 = time.perf_counter()
    img = cv2.imread(os.path.join(a.frames, jpgs[i]))
    t1 = time.perf_counter()
    arr, lb = letterbox_bgr_to_rgb_float(img, a.size)
    arr = np.ascontiguousarray(arr)
    t2 = time.perf_counter()
    raws = [np.fromfile(os.path.join(a.outputs, res[i], f"{nm}.raw"), dtype=np.float32).reshape(shapes[nm])
            for nm in meta["output_names"]]
    t3 = time.perf_counter()
    dets = np.concatenate([decode_head(r, meta["anchors"][k], meta["strides"][k], a.conf, sig) for k, r in enumerate(raws)], 0)
    dets = nms(dets, a.iou, 1000)
    if a.classes is not None and len(dets):
        dets = dets[np.isin(dets[:, 5].astype(int), a.classes)]
    dets = scale_boxes_back(dets, lb)
    t4 = time.perf_counter()
    d = np.zeros((len(dets), 6), np.float32)
    if len(dets):
        d[:, :5] = dets[:, :5]
    trks = tracker.update(d.view(T), None)
    t5 = time.perf_counter()
    if i >= a.warmup:
        st["read"].append(t1 - t0); st["pre"].append(t2 - t1); st["post"].append(t4 - t3); st["track"].append(t5 - t4)
        nd += len(dets); nt += len(trks)
m = max(n - a.warmup, 1)
out = [f"BENCH {a.tag} n={m}"]
for k, v in st.items():
    v = np.asarray(v) * 1000
    out.append(f"{k}_ms={v.mean():.2f}/{np.median(v):.2f}/{np.percentile(v, 95):.2f}")
out.append(f"dets_per_frame={nd / m:.1f} tracks_per_frame={nt / m:.1f} maxrss_mb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}")
print(" ".join(out), flush=True)
