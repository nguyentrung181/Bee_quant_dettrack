import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from eval_bee_detection_mot import iou_matrix, load_mot_boxes


def greedy_pairs(gt_boxes, det_boxes, iou_thres=0.5):
    if not gt_boxes or not det_boxes:
        return []
    mat = iou_matrix(gt_boxes, det_boxes)
    pairs = []
    while mat.size:
        gi, di = np.unravel_index(np.argmax(mat), mat.shape)
        best = float(mat[gi, di])
        if best < iou_thres:
            break
        pairs.append((gi, di, best))
        mat[gi, :] = -1
        mat[:, di] = -1
    return pairs


def pct(values, q):
    if len(values) == 0:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def mean(values):
    if len(values) == 0:
        return None
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def median(values):
    return pct(values, 50)


def summarize_matches(gt_by_frame, det_by_frame, match_iou=0.5):
    frames = sorted(set(gt_by_frame) | set(det_by_frame))
    ious = []
    center_err = []
    center_err_norm = []
    abs_dx = []
    abs_dy = []
    w_ratio = []
    h_ratio = []
    area_ratio = []
    confs = []
    tp = fp = fn = 0
    frame_rows = []

    for frame in frames:
        gts = gt_by_frame.get(frame, [])
        dets = det_by_frame.get(frame, [])
        gt_boxes = [x[1] for x in gts]
        det_boxes = [x[1] for x in dets]
        pairs = greedy_pairs(gt_boxes, det_boxes, match_iou)
        used_g = {p[0] for p in pairs}
        used_d = {p[1] for p in pairs}
        tp += len(pairs)
        fp += len(det_boxes) - len(used_d)
        fn += len(gt_boxes) - len(used_g)
        frame_ious = []

        for gi, di, iou in pairs:
            g = gt_boxes[gi].astype(np.float64)
            d = det_boxes[di].astype(np.float64)
            gw = max(g[2] - g[0], 1e-6)
            gh = max(g[3] - g[1], 1e-6)
            dw = max(d[2] - d[0], 1e-6)
            dh = max(d[3] - d[1], 1e-6)
            gcx, gcy = (g[0] + g[2]) / 2.0, (g[1] + g[3]) / 2.0
            dcx, dcy = (d[0] + d[2]) / 2.0, (d[1] + d[3]) / 2.0
            dx, dy = dcx - gcx, dcy - gcy
            diag = max((gw * gw + gh * gh) ** 0.5, 1e-6)
            err = (dx * dx + dy * dy) ** 0.5

            ious.append(iou)
            frame_ious.append(iou)
            center_err.append(err)
            center_err_norm.append(err / diag)
            abs_dx.append(abs(dx))
            abs_dy.append(abs(dy))
            w_ratio.append(dw / gw)
            h_ratio.append(dh / gh)
            area_ratio.append((dw * dh) / max(gw * gh, 1e-6))
            confs.append(float(dets[di][2]))

        frame_rows.append(
            {
                "frame": frame,
                "gt": len(gt_boxes),
                "det": len(det_boxes),
                "tp": len(pairs),
                "fp": len(det_boxes) - len(used_d),
                "fn": len(gt_boxes) - len(used_g),
                "mean_iou": mean(frame_ious),
            }
        )

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "match_iou": match_iou,
        "frames": len(frames),
        "gt": sum(len(v) for v in gt_by_frame.values()),
        "detections": sum(len(v) for v in det_by_frame.values()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched_iou_mean": mean(ious),
        "matched_iou_median": median(ious),
        "matched_iou_p10": pct(ious, 10),
        "matched_iou_p25": pct(ious, 25),
        "matched_iou_p75": pct(ious, 75),
        "matched_iou_p90": pct(ious, 90),
        "center_error_px_mean": mean(center_err),
        "center_error_px_median": median(center_err),
        "center_error_px_p90": pct(center_err, 90),
        "center_error_norm_mean": mean(center_err_norm),
        "abs_dx_px_mean": mean(abs_dx),
        "abs_dy_px_mean": mean(abs_dy),
        "width_ratio_mean": mean(w_ratio),
        "width_ratio_median": median(w_ratio),
        "height_ratio_mean": mean(h_ratio),
        "height_ratio_median": median(h_ratio),
        "area_ratio_mean": mean(area_ratio),
        "area_ratio_median": median(area_ratio),
        "matched_conf_mean": mean(confs),
        "frame_rows": frame_rows,
    }


def threshold_curve(gt_by_frame, det_by_frame, thresholds):
    out = []
    for th in thresholds:
        s = summarize_matches(gt_by_frame, det_by_frame, th)
        out.append(
            {
                "iou": th,
                "tp": s["tp"],
                "fp": s["fp"],
                "fn": s["fn"],
                "precision": s["precision"],
                "recall": s["recall"],
                "f1": s["f1"],
                "matched_iou_mean": s["matched_iou_mean"],
            }
        )
    return out


def parse_trackeval_summary(path):
    path = Path(path)
    if not path.exists():
        return {}
    lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) < 2:
        return {}
    keys = lines[0].split()
    vals = lines[1].split()
    out = {}
    for k, v in zip(keys, vals):
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def write_frame_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "gt", "det", "tp", "fp", "fn", "mean_iou"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--det", required=True)
    p.add_argument("--trackeval_summary", default="")
    p.add_argument("--match_iou", type=float, default=0.5)
    p.add_argument("--out_json", required=True)
    p.add_argument("--out_frame_csv", default="")
    return p.parse_args()


def main():
    args = parse_args()
    gt = load_mot_boxes(args.gt, is_gt=True)
    det = load_mot_boxes(args.det, is_gt=False)
    metrics = summarize_matches(gt, det, args.match_iou)
    curve = threshold_curve(gt, det, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    metrics["iou_threshold_curve"] = curve
    if args.trackeval_summary:
        te = parse_trackeval_summary(args.trackeval_summary)
        metrics["trackeval"] = {
            k: te.get(k)
            for k in ["HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1", "CLR_Re", "CLR_Pr", "IDSW", "Frag", "Dets", "GT_Dets", "IDs", "GT_IDs"]
            if k in te
        }
    frame_rows = metrics.pop("frame_rows")
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.out_frame_csv:
        write_frame_csv(args.out_frame_csv, frame_rows)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
