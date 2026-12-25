import argparse
import contextlib
import io
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
TRACK_ROOT = ROOT / "Yolov5_StrongSORT_OSNet"
sys.path.insert(0, str(TRACK_ROOT))
sys.path.insert(0, str(TRACK_ROOT / "yolov5"))


def load_ocsort():
    from trackers.ocsort.ocsort import OCSort

    return OCSort


def xyxy_to_ltwh(row):
    x1, y1, x2, y2 = row[:4]
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def fmt_box(values, as_int):
    if as_int:
        return [str(int(round(v))) for v in values]
    return [f"{float(v):.3f}" for v in values]


def load_detections(path):
    by_frame = defaultdict(list)
    max_frame = 0
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        vals = [float(x) for x in line.replace(" ", ",").split(",") if x != ""]
        if len(vals) < 7:
            continue
        frame = int(vals[0])
        x, y, w, h, score = vals[2:7]
        by_frame[frame].append([x, y, x + w, y + h, score, 0.0])
        max_frame = max(max_frame, frame)
    return by_frame, max_frame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--det", required=True)
    p.add_argument("--out_track", required=True)
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--ocsort-det-thresh", type=float, default=0.45)
    p.add_argument("--ocsort-iou", type=float, default=0.2)
    p.add_argument("--ocsort-max-age", type=int, default=30)
    p.add_argument("--mot-class-id", type=int, default=1)
    p.add_argument("--int-boxes", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    dets_by_frame, max_frame = load_detections(args.det)
    frames = args.frames or max_frame
    OCSort = load_ocsort()
    tracker = OCSort(
        det_thresh=args.ocsort_det_thresh,
        iou_threshold=args.ocsort_iou,
        max_age=args.ocsort_max_age,
        use_byte=False,
    )
    lines = []
    total_tracks = 0
    for frame_no in range(1, frames + 1):
        frame_dets = np.asarray(dets_by_frame.get(frame_no, []), dtype=np.float32)
        det_tensor = torch.from_numpy(frame_dets) if len(frame_dets) else torch.empty((0, 6), dtype=torch.float32)
        with contextlib.redirect_stdout(io.StringIO()):
            tracks = tracker.update(det_tensor, None)
        total_tracks += len(tracks)
        for trk in tracks:
            x, y, w, h = xyxy_to_ltwh(trk)
            box = fmt_box([x, y, w, h], args.int_boxes)
            score = float(trk[6]) if len(trk) > 6 else 1.0
            track_id = int(trk[4])
            lines.append(
                f"{frame_no},{track_id},{box[0]},{box[1]},{box[2]},{box[3]},{score:.6f},{args.mot_class_id},1"
            )
    out = Path(args.out_track)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Frames: {frames}")
    print(f"Tracks: {total_tracks} -> {out}")


if __name__ == "__main__":
    main()
