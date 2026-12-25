import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


COLOR_HOST = (255, 80, 40)
COLOR_EDGE = (20, 210, 255)
COLOR_OTHER = (150, 150, 150)


def load_tracks(path):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"File not found: {path}")
    by_id = defaultdict(list)
    by_frame = defaultdict(list)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        vals = [float(x) for x in line.replace(" ", ",").split(",") if x != ""]
        if len(vals) < 6:
            continue
        frame = int(vals[0])
        tid = int(vals[1])
        x, y, w, h = vals[2:6]
        score = float(vals[6]) if len(vals) > 6 else 1.0
        item = {
            "frame": frame,
            "id": tid,
            "box": np.asarray([x, y, x + w, y + h], dtype=np.float32),
            "score": score,
        }
        by_id[tid].append(item)
        by_frame[frame].append(item)
    for tid in by_id:
        by_id[tid].sort(key=lambda x: x["frame"])
    return dict(by_id), by_frame


def iou(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    den = area_a + area_b - inter
    return inter / den if den > 1e-6 else 0.0


def as_frame_map(items):
    return {x["frame"]: x for x in items}


def match_tracks(src_tracks, dst_tracks, min_iou, min_overlap):
    matches = {}
    used_dst = set()
    dst_maps = {tid: as_frame_map(items) for tid, items in dst_tracks.items()}
    for sid, sitems in sorted(src_tracks.items()):
        smap = as_frame_map(sitems)
        best = None
        for did, dmap in dst_maps.items():
            if did in used_dst:
                continue
            common = sorted(set(smap).intersection(dmap))
            if len(common) < min_overlap:
                continue
            vals = [iou(smap[f]["box"], dmap[f]["box"]) for f in common]
            mean_iou = float(np.mean(vals)) if vals else 0.0
            if mean_iou < min_iou:
                continue
            cand = (did, len(common), mean_iou, float(np.max(vals)))
            if best is None or (cand[2], cand[1], cand[3]) > (best[2], best[1], best[3]):
                best = cand
        if best is not None:
            did, overlap, mean_iou, max_iou = best
            matches[sid] = {"id": did, "overlap": overlap, "mean_iou": mean_iou, "max_iou": max_iou}
            used_dst.add(did)
    return matches


def consecutive_segments(frames):
    frames = sorted(set(frames))
    if not frames:
        return []
    segs = []
    start = prev = frames[0]
    for f in frames[1:]:
        if f == prev + 1:
            prev = f
            continue
        segs.append((start, prev))
        start = prev = f
    segs.append((start, prev))
    return segs


def side_only_segments(side, src_tracks, dst_tracks, matches, min_len):
    rows = []
    dst_maps = {tid: as_frame_map(items) for tid, items in dst_tracks.items()}
    for sid, sitems in sorted(src_tracks.items()):
        smap = as_frame_map(sitems)
        if sid in matches:
            did = matches[sid]["id"]
            dst_frames = set(dst_maps.get(did, {}))
            missing = [f for f in smap if f not in dst_frames]
            mean_iou = matches[sid]["mean_iou"]
            overlap = matches[sid]["overlap"]
        else:
            did = -1
            missing = list(smap.keys())
            mean_iou = 0.0
            overlap = 0
        for start, end in consecutive_segments(missing):
            length = end - start + 1
            if length < min_len:
                continue
            rows.append({
                "side": side,
                "track_id": sid,
                "matched_track_id": did,
                "start_frame": start,
                "end_frame": end,
                "length": length,
                "matched_overlap": overlap,
                "matched_mean_iou": mean_iou,
                "sample_frame": (start + end) // 2,
            })
    rows.sort(key=lambda r: (r["length"], r["matched_mean_iou"] == 0.0, r["start_frame"]), reverse=True)
    return rows


def draw_box(img, item, color, label=None, thickness=2, font_scale=0.42):
    x1, y1, x2, y2 = item["box"]
    p1 = (int(round(x1)), int(round(y1)))
    p2 = (int(round(x2)), int(round(y2)))
    cv2.rectangle(img, p1, p2, color, thickness)
    tag_map = {"edge": "E", "host": "H"}
    tag = tag_map.get(str(label).lower(), "") if label else ""
    if tag:
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_thickness = 1
        (tw, th), _ = cv2.getTextSize(tag, font, font_scale, text_thickness)
        tx1, ty1 = p1[0], max(0, p1[1] - th - 6)
        tx2, ty2 = tx1 + tw + 6, ty1 + th + 6
        cv2.rectangle(img, (tx1, ty1), (tx2, ty2), color, -1)
        cv2.putText(img, tag, (tx1 + 3, ty2 - 4), font, font_scale, (0, 0, 0), text_thickness, cv2.LINE_AA)

def draw_panel(img, items, focus_id, color, label):
    for item in items:
        if item["id"] != focus_id:
            draw_box(img, item, COLOR_OTHER, label, thickness=1, font_scale=0.34)
    for item in items:
        if item["id"] == focus_id:
            draw_box(img, item, color, label, thickness=3, font_scale=0.42)
    return img



def find_item(items, item_id):
    for item in items:
        if item["id"] == item_id:
            return item
    return None


def crop_bounds_for_item(shape, item, crop_fraction=0.5):
    h, w = shape[:2]
    crop_w = max(1, int(round(w * crop_fraction)))
    crop_h = max(1, int(round(h * crop_fraction)))
    x1, y1, x2, y2 = item["box"]
    cx = int(round((float(x1) + float(x2)) / 2.0))
    cy = int(round((float(y1) + float(y2)) / 2.0))
    left = max(0, min(w - crop_w, cx - crop_w // 2))
    top = max(0, min(h - crop_h, cy - crop_h // 2))
    return left, top, left + crop_w, top + crop_h


def crop_pair(edge_img, host_img, bounds):
    x1, y1, x2, y2 = bounds
    return edge_img[y1:y2, x1:x2].copy(), host_img[y1:y2, x1:x2].copy()


def render_segment(cap, row, host_tracks, edge_tracks, host_by_frame, edge_by_frame, out_path):
    frames = np.linspace(row["start_frame"], row["end_frame"], num=min(6, row["length"]), dtype=int).tolist()
    frames = sorted(set(frames))
    host_focus = row["track_id"] if row["side"] == "host-only" else row["matched_track_id"]
    edge_focus = row["track_id"] if row["side"] == "edge-only" else row["matched_track_id"]
    edge_tiles = []
    host_tiles = []
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ok, img = cap.read()
        if not ok:
            continue
        host_items = host_by_frame.get(f, [])
        edge_items = edge_by_frame.get(f, [])
        host_img = img.copy()
        edge_img = img.copy()
        draw_panel(edge_img, edge_items, edge_focus, COLOR_EDGE, "edge")
        draw_panel(host_img, host_items, host_focus, COLOR_HOST, "host")

        if row["side"] == "host-only":
            focus_item = find_item(host_items, row["track_id"])
        else:
            focus_item = find_item(edge_items, row["track_id"])
        if focus_item is None:
            focus_item = find_item(host_items, host_focus) or find_item(edge_items, edge_focus)
        if focus_item is not None:
            edge_img, host_img = crop_pair(edge_img, host_img, crop_bounds_for_item(img.shape, focus_item, crop_fraction=0.5))

        scale = 240.0 / max(edge_img.shape[:2])
        size = (int(edge_img.shape[1] * scale), int(edge_img.shape[0] * scale))
        edge_tiles.append(cv2.resize(edge_img, size))
        host_tiles.append(cv2.resize(host_img, size))
    if not edge_tiles or not host_tiles:
        return False

    tile_h = max(max(t.shape[0] for t in edge_tiles), max(t.shape[0] for t in host_tiles))
    tile_w = max(max(t.shape[1] for t in edge_tiles), max(t.shape[1] for t in host_tiles))

    def pad_tile(tile):
        bottom = tile_h - tile.shape[0]
        right = tile_w - tile.shape[1]
        if bottom <= 0 and right <= 0:
            return tile
        return cv2.copyMakeBorder(tile, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    spacer_col = np.full((tile_h, 8, 3), 255, dtype=np.uint8)
    edge_row = []
    host_row = []
    for e, h in zip(edge_tiles, host_tiles):
        edge_row.extend([pad_tile(e), spacer_col])
        host_row.extend([pad_tile(h), spacer_col])
    edge_row = np.hstack(edge_row[:-1])
    host_row = np.hstack(host_row[:-1])
    row_w = edge_row.shape[1]

    spacer_row = np.full((12, row_w, 3), 255, dtype=np.uint8)
    sheet = np.vstack([edge_row, spacer_row, host_row])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(out_path), sheet)

def parse_args():
    p = argparse.ArgumentParser(description="Visualize host-only and edge-only track segments.")
    p.add_argument("--video", required=True)
    p.add_argument("--host", required=True, help="Host/FP32 tracking MOT TXT")
    p.add_argument("--edge", required=True, help="Edge/QNN tracking MOT TXT")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--min-overlap", type=int, default=3)
    p.add_argument("--min-len", type=int, default=3)
    p.add_argument("--topk", type=int, default=40)
    return p.parse_args()


def main():
    args = parse_args()
    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")
    host_tracks, host_by_frame = load_tracks(args.host)
    edge_tracks, edge_by_frame = load_tracks(args.edge)
    host_to_edge = match_tracks(host_tracks, edge_tracks, args.match_iou, args.min_overlap)
    edge_to_host = match_tracks(edge_tracks, host_tracks, args.match_iou, args.min_overlap)

    rows = []
    rows.extend(side_only_segments("host-only", host_tracks, edge_tracks, host_to_edge, args.min_len))
    rows.extend(side_only_segments("edge-only", edge_tracks, host_tracks, edge_to_host, args.min_len))
    rows.sort(key=lambda r: (r["length"], r["matched_mean_iou"] == 0.0, r["start_frame"]), reverse=True)
    rows = rows[: args.topk]

    out_dir = Path(args.out_dir)
    seg_dir = out_dir / "segments"
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    for old_img in seg_dir.glob("*.jpg"):
        old_img.unlink()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    for idx, row in enumerate(rows, 1):
        name = f"{idx:03d}_{row['side']}_track{row['track_id']}_match{row['matched_track_id']}_f{row['start_frame']}-{row['end_frame']}_len{row['length']}.jpg"
        out_img = seg_dir / name
        if render_segment(cap, row, host_tracks, edge_tracks, host_by_frame, edge_by_frame, out_img):
            row["image"] = str(out_img)
        else:
            row["image"] = ""
    cap.release()

    csv_path = out_dir / "track_segment_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["side", "track_id", "matched_track_id", "start_frame", "end_frame", "length", "matched_overlap", "matched_mean_iou", "sample_frame", "image"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    host_only = sum(r["length"] for r in rows if r["side"] == "host-only")
    edge_only = sum(r["length"] for r in rows if r["side"] == "edge-only")
    md_path = out_dir / "track_segment_summary.md"
    md_path.write_text("\n".join([
        "# Host vs Edge Track Segment Visualization",
        "",
        f"Video: `{video}`",
        f"Host tracks: `{args.host}`",
        f"Edge tracks: `{args.edge}`",
        f"Track match IoU: `{args.match_iou}`",
        f"Minimum overlap: `{args.min_overlap}` frames",
        f"Minimum segment length: `{args.min_len}` frames",
        "",
        f"Saved segments: `{len(rows)}`",
        f"Host-only segment frames in top-K: `{host_only}`",
        f"Edge-only segment frames in top-K: `{edge_only}`",
        "",
        "Each image shows cropped frames around the focus object: EDGE / DEVICE on the top row and HOST / FP32 on the bottom row.",
        "The focus track is drawn thick; other tracks are gray. Short labels indicate host boxes with H and edge boxes with E.",
    ]) + "\n", encoding="utf-8")

    print(f"Saved segments: {len(rows)} -> {seg_dir}")
    print(f"CSV          : {csv_path}")
    print(f"Summary      : {md_path}")


if __name__ == "__main__":
    main()






