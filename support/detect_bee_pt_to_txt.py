import argparse
import os
import pathlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from bee_qnn_utils import box_iou_one_to_many, letterbox_bgr_to_rgb_float, scale_boxes_back


ROOT = Path(__file__).resolve().parents[1]
YOLOV5 = ROOT / "yolov5"
sys.path.insert(0, str(YOLOV5))


if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath


def xywh_to_xyxy(x):
    y = x.copy()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms_numpy(dets, iou_thres=0.5, max_det=1000):
    if len(dets) == 0:
        return dets
    dets = dets[np.argsort(-dets[:, 4])]
    keep = []
    while len(dets) and len(keep) < max_det:
        best = dets[0]
        keep.append(best)
        if len(dets) == 1:
            break
        ious = box_iou_one_to_many(best[:4], dets[1:, :4])
        dets = dets[1:][ious <= iou_thres]
    return np.stack(keep).astype(np.float32) if keep else np.empty((0, 6), dtype=np.float32)


def postprocess(pred, conf_thres, iou_thres, max_det):
    pred = pred.detach().cpu().numpy()
    if pred.ndim == 3:
        pred = pred[0]
    scores = pred[:, 4:5] * pred[:, 5:]
    cls_ids = np.argmax(scores, axis=1)
    conf = np.max(scores, axis=1)
    keep = conf >= conf_thres
    if not np.any(keep):
        return np.empty((0, 6), dtype=np.float32)
    boxes = xywh_to_xyxy(pred[keep, :4])
    dets = np.concatenate(
        (boxes, conf[keep, None], cls_ids[keep, None].astype(np.float32)),
        axis=1,
    ).astype(np.float32)
    return nms_numpy(dets, iou_thres, max_det)


def xyxy_to_ltwh(det):
    x1, y1, x2, y2 = det[:4]
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "weight_detect_bee" / "best27.pt"))
    p.add_argument("--video", required=True)
    p.add_argument("--out_det", default=str(ROOT / "output" / "bee_pt_detections.txt"))
    p.add_argument("--out", dest="out_det", help="Alias for --out_det")
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--limit", type=int, default=600)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--max_det", type=int, default=1000)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    p.add_argument("--progress", type=int, default=25, help="Print progress every N kept frames; 0 disables")
    p.add_argument("--int-boxes", action="store_true")
    p.add_argument("--classes", type=int, nargs="*", default=None, help="Optional COCO/model class ids to keep.")
    p.add_argument("--mot-class-id", type=int, default=None, help="Force this class id in MOT output.")
    return p.parse_args()


def fmt_box(values, as_int):
    if as_int:
        return [str(int(round(v))) for v in values]
    return [f"{float(v):.3f}" for v in values]


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")
    print(f"Video : {args.video}")
    print(f"Size  : {args.size}, limit={args.limit}, conf={args.conf}, iou={args.iou}", flush=True)

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    model = (ckpt.get("model") or ckpt.get("ema")).float().eval().to(device)
    detect = model.model[-1]
    if hasattr(detect, "dynamic"):
        detect.dynamic = True
    if isinstance(getattr(detect, "grid", None), list):
        detect.grid = [torch.empty(0) for _ in detect.grid]
    if not isinstance(getattr(detect, "anchor_grid", None), list):
        detect._buffers.pop("anchor_grid", None)
        detect.anchor_grid = [torch.empty(0) for _ in range(detect.nl)]

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")

    lines = []
    total = 0
    kept = 0
    frame_idx = -1
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % args.stride:
                continue
            if args.limit > 0 and kept >= args.limit:
                break

            arr, shape_meta = letterbox_bgr_to_rgb_float(frame, args.size)
            x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
            pred = model(x)[0]
            dets = postprocess(pred, args.conf, args.iou, args.max_det)
            if args.classes is not None and len(dets):
                keep_classes = np.asarray(args.classes, dtype=np.float32)
                dets = dets[np.isin(dets[:, 5], keep_classes)]
            dets = scale_boxes_back(dets, shape_meta)
            total += len(dets)
            frame_no = kept + 1
            for det in dets:
                x0, y0, w, h = xyxy_to_ltwh(det)
                box = fmt_box([x0, y0, w, h], args.int_boxes)
                cls_id = int(args.mot_class_id if args.mot_class_id is not None else det[5])
                lines.append(f"{frame_no},-1,{box[0]},{box[1]},{box[2]},{box[3]},{float(det[4]):.6f},{cls_id},1")
            kept += 1
            if args.progress and kept % args.progress == 0:
                print(f"Processed {kept} frames, detections={total}", flush=True)

    cap.release()
    out = Path(args.out_det)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Frames: {kept}")
    print(f"Detections: {total} -> {out}")


if __name__ == "__main__":
    main()

