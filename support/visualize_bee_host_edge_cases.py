import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


COLOR_MATCHED = (40, 190, 80)
COLOR_HOST_ONLY = (255, 80, 40)
COLOR_EDGE_ONLY = (20, 210, 255)
COLOR_GT = (190, 190, 190)


def load_mot(path):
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
        frame = int(vals[0])
        obj_id = int(vals[1])
        x, y, w, h = vals[2:6]
        score = float(vals[6]) if len(vals) > 6 else 1.0
        cls_id = int(vals[7]) if len(vals) > 7 else 1
        if len(vals) > 6 and obj_id >= 0:
            # Tracker TXT score is confidence. Keep as-is.
            pass
        box = np.asarray([x, y, x + w, y + h], dtype=np.float32)
        by_frame[frame].append({"id": obj_id, "box": box, "score": score, "cls": cls_id})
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


def greedy_pairs(left, right, iou_thres):
    if not left or not right:
        return [], set(), set()
    mat = iou_matrix([x["box"] for x in left], [x["box"] for x in right])
    pairs = []
    used_l = set()
    used_r = set()
    while mat.size:
        li, ri = np.unravel_index(np.argmax(mat), mat.shape)
        best = float(mat[li, ri])
        if best < iou_thres:
            break
        if li not in used_l and ri not in used_r:
            pairs.append((li, ri, best))
            used_l.add(li)
            used_r.add(ri)
        mat[li, :] = -1
        mat[:, ri] = -1
    return pairs, used_l, used_r


def count_gt_tp(items, gt_items, iou_thres):
    if not items or not gt_items:
        return 0
    pairs, used_items, _ = greedy_pairs(items, gt_items, iou_thres)
    return len(used_items)


def draw_box(img, item, color, label=None, thickness=2):
    x1, y1, x2, y2 = item["box"]
    p1 = (int(round(x1)), int(round(y1)))
    p2 = (int(round(x2)), int(round(y2)))
    cv2.rectangle(img, p1, p2, color, thickness)
    tag_map = {"gt": "GT", "edge": "E", "host": "H", "match": "M"}
    tag = tag_map.get(str(label).lower(), "") if label else ""
    if tag:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        text_thickness = 1
        (tw, th), _ = cv2.getTextSize(tag, font, font_scale, text_thickness)
        tx1, ty1 = p1[0], max(0, p1[1] - th - 6)
        tx2, ty2 = tx1 + tw + 6, ty1 + th + 6
        cv2.rectangle(img, (tx1, ty1), (tx2, ty2), color, -1)
        cv2.putText(img, tag, (tx1 + 3, ty2 - 4), font, font_scale, (0, 0, 0), text_thickness, cv2.LINE_AA)

def draw_legend(img):
    return


def parse_args():
    p = argparse.ArgumentParser(description="Visualize host-only and edge-only MOT detection/tracking cases.")
    p.add_argument("--video", required=True)
    p.add_argument("--host", required=True, help="Host/FP32 MOT TXT")
    p.add_argument("--edge", required=True, help="Edge/QNN MOT TXT")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--gt", default="", help="Optional GT MOT TXT to count likely true-only cases")
    p.add_argument("--iou", type=float, default=0.5, help="IoU threshold to match host vs edge boxes")
    p.add_argument("--gt-iou", type=float, default=0.5, help="IoU threshold to mark host-only/edge-only as GT true positive")
    p.add_argument("--frames", type=int, default=0, help="Limit number of frames, 0 means until video ends/TXT max")
    p.add_argument("--topk", type=int, default=80, help="Maximum discrepancy frames to save")
    p.add_argument("--min-only", type=int, default=1, help="Save frames with at least this many host-only+edge-only boxes")
    p.add_argument("--draw-matched", action="store_true", help="Also draw matched boxes")
    p.add_argument("--draw-gt", action="store_true", help="Draw GT boxes if --gt is provided")
    return p.parse_args()


def main():
    args = parse_args()
    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")
    host = load_mot(args.host)
    edge = load_mot(args.edge)
    gt = load_mot(args.gt) if args.gt else {}
    max_txt_frame = max([0] + list(host.keys()) + list(edge.keys()) + list(gt.keys()))
    frames = args.frames or max_txt_frame

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "frames"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for frame_no in range(1, frames + 1):
        h_items = host.get(frame_no, [])
        e_items = edge.get(frame_no, [])
        g_items = gt.get(frame_no, [])
        pairs, used_h, used_e = greedy_pairs(h_items, e_items, args.iou)
        host_only = [x for i, x in enumerate(h_items) if i not in used_h]
        edge_only = [x for i, x in enumerate(e_items) if i not in used_e]
        only_count = len(host_only) + len(edge_only)
        rows.append({
            "frame": frame_no,
            "host_count": len(h_items),
            "edge_count": len(e_items),
            "matched": len(pairs),
            "host_only": len(host_only),
            "edge_only": len(edge_only),
            "host_only_gt_tp": count_gt_tp(host_only, g_items, args.gt_iou),
            "edge_only_gt_tp": count_gt_tp(edge_only, g_items, args.gt_iou),
            "max_pair_iou": max([p[2] for p in pairs], default=0.0),
            "mean_pair_iou": float(np.mean([p[2] for p in pairs])) if pairs else 0.0,
        })

    candidates = [r for r in rows if r["host_only"] + r["edge_only"] >= args.min_only]
    candidates.sort(key=lambda r: (r["host_only_gt_tp"] + r["edge_only_gt_tp"], r["host_only"] + r["edge_only"], r["frame"]), reverse=True)
    candidates = candidates[: args.topk]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")

    saved = 0
    for r in candidates:
        frame_no = int(r["frame"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no - 1)
        ok, img = cap.read()
        if not ok:
            continue
        h_items = host.get(frame_no, [])
        e_items = edge.get(frame_no, [])
        g_items = gt.get(frame_no, [])
        pairs, used_h, used_e = greedy_pairs(h_items, e_items, args.iou)
        if args.draw_gt:
            for item in g_items:
                draw_box(img, item, COLOR_GT, "gt", 1)
        if args.draw_matched:
            for hi, ei, iou in pairs:
                item = h_items[hi].copy()
                item["score"] = iou
                draw_box(img, item, COLOR_MATCHED, "match", 1)
        for i, item in enumerate(h_items):
            if i not in used_h:
                draw_box(img, item, COLOR_HOST_ONLY, "host")
        for i, item in enumerate(e_items):
            if i not in used_e:
                draw_box(img, item, COLOR_EDGE_ONLY, "edge")
        out_img = img_dir / f"frame_{frame_no:06d}_hostonly_{r['host_only']}_edgeonly_{r['edge_only']}.jpg"
        cv2.imwrite(str(out_img), img)
        r["image"] = str(out_img)
        saved += 1
    cap.release()

    csv_path = out_dir / "case_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["frame", "host_count", "edge_count", "matched", "host_only", "edge_only", "host_only_gt_tp", "edge_only_gt_tp", "max_pair_iou", "mean_pair_iou", "image"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            if "image" not in r:
                r["image"] = ""
            writer.writerow(r)

    host_only_total = sum(r["host_only"] for r in rows)
    edge_only_total = sum(r["edge_only"] for r in rows)
    matched_total = sum(r["matched"] for r in rows)
    md = out_dir / "case_summary.md"
    md.write_text(
        "\n".join([
            "# Host vs Edge Case Visualization",
            "",
            f"Video: `{video}`",
            f"Host TXT: `{args.host}`",
            f"Edge TXT: `{args.edge}`",
            f"Match IoU: `{args.iou}`",
            f"Frames analyzed: `{frames}`",
            "",
            f"Matched boxes: `{matched_total}`",
            f"Host-only boxes: `{host_only_total}`",
            f"Edge-only boxes: `{edge_only_total}`",
            f"Saved images: `{saved}` in `frames/`",
            "",
            "Color legend: matched=green, host-only=blue/H, edge-only=yellow/E, gt=gray/GT.",
        ]) + "\n",
        encoding="utf-8",
    )

    print(f"Frames analyzed: {frames}")
    print(f"Matched boxes : {matched_total}")
    print(f"Host-only     : {host_only_total}")
    print(f"Edge-only     : {edge_only_total}")
    print(f"Saved images  : {saved} -> {img_dir}")
    print(f"CSV           : {csv_path}")
    print(f"Summary       : {md}")


if __name__ == "__main__":
    main()



