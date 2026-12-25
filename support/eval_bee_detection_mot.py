import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_mot_boxes(path, is_gt, frame_offset=0, gt_class=1):
    by_frame = defaultdict(list)
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"File not found: {path}")
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        vals = [float(x) for x in line.replace(" ", ",").split(",") if x != ""]
        if len(vals) < 6:
            continue
        frame = int(vals[0]) + int(frame_offset)
        obj_id = int(vals[1])
        x, y, w, h = vals[2:6]
        score = vals[6] if len(vals) > 6 else 1.0
        cls = int(vals[7]) if len(vals) > 7 else 1
        if is_gt:
            mark = int(vals[6]) if len(vals) > 6 else 1
            if mark == 0:
                continue
            if gt_class >= 0 and cls != gt_class:
                continue
        by_frame[frame].append((obj_id, np.array([x, y, x + w, y + h], dtype=np.float32), float(score)))
    return by_frame


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = np.maximum(0, a[:, 2] - a[:, 0]) * np.maximum(0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0, b[:, 2] - b[:, 0]) * np.maximum(0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def greedy_match(gt_boxes, det_boxes, iou_thres):
    if not gt_boxes or not det_boxes:
        return 0
    mat = iou_matrix(gt_boxes, det_boxes)
    matches = 0
    used_gt = set()
    used_det = set()
    while mat.size:
        gi, di = np.unravel_index(np.argmax(mat), mat.shape)
        if mat[gi, di] < iou_thres:
            break
        if gi not in used_gt and di not in used_det:
            matches += 1
            used_gt.add(gi)
            used_det.add(di)
        mat[gi, :] = -1
        mat[:, di] = -1
    return matches


def average_precision(gt_by_frame, det_by_frame, iou_thres):
    total_gt = sum(len(v) for v in gt_by_frame.values())
    detections = []
    for frame, dets in det_by_frame.items():
        for _, box, score in dets:
            detections.append((float(score), frame, box))
    detections.sort(key=lambda x: -x[0])
    used = defaultdict(set)
    tp = []
    fp = []
    for _, frame, box in detections:
        gts = gt_by_frame.get(frame, [])
        gt_boxes = [x[1] for x in gts]
        if not gt_boxes:
            tp.append(0)
            fp.append(1)
            continue
        ious = iou_matrix([box], gt_boxes)[0]
        best = int(np.argmax(ious))
        if ious[best] >= iou_thres and best not in used[frame]:
            used[frame].add(best)
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    if total_gt == 0:
        return 0.0
    tp = np.cumsum(tp)
    fp = np.cumsum(fp)
    recall = tp / max(total_gt, 1)
    precision = tp / np.maximum(tp + fp, 1)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--det", required=True)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--out_json", default="")
    p.add_argument("--gt-frame-offset", type=int, default=0, help="Add this offset to GT frame ids, e.g. 1 for 0-based GT vs 1-based detections")
    p.add_argument("--det-frame-offset", type=int, default=0, help="Add this offset to detection frame ids")
    p.add_argument("--gt-class", type=int, default=1, help="GT class id to keep; -1 keeps all classes")
    return p.parse_args()


def main():
    args = parse_args()
    gt = load_mot_boxes(args.gt, is_gt=True, frame_offset=args.gt_frame_offset, gt_class=args.gt_class)
    det = load_mot_boxes(args.det, is_gt=False, frame_offset=args.det_frame_offset)
    frames = sorted(set(gt) | set(det))
    tp = fp = fn = 0
    for frame in frames:
        gt_boxes = [x[1] for x in gt.get(frame, [])]
        det_boxes = [x[1] for x in det.get(frame, [])]
        matched = greedy_match(gt_boxes, det_boxes, args.iou)
        tp += matched
        fp += len(det_boxes) - matched
        fn += len(gt_boxes) - matched
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    metrics = {
        "iou": args.iou,
        "gt": sum(len(v) for v in gt.values()),
        "detections": sum(len(v) for v in det.values()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ap": average_precision(gt, det, args.iou),
    }
    print(json.dumps(metrics, indent=2))
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

