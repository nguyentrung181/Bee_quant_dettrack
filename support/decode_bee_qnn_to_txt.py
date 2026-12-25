import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

from bee_qnn_utils import decode_qnn_result, load_meta, read_shapes, scale_boxes_back


ROOT = Path(__file__).resolve().parents[1]
TRACK_ROOT = ROOT / "Yolov5_StrongSORT_OSNet"
sys.path.insert(0, str(TRACK_ROOT))
sys.path.insert(0, str(TRACK_ROOT / "yolov5"))


def load_ocsort():
    from trackers.ocsort.ocsort import OCSort

    return OCSort


def xyxy_to_ltwh(det):
    x1, y1, x2, y2 = det[:4]
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def result_index(result_dir):
    return int(result_dir.name.split("_")[-1])


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--qnn_output", default=str(ROOT / "weights" / "qcs6490_bee" / "qnn_htp_v68_video_output"))
    p.add_argument("--eval_dir", default=str(ROOT / "weights" / "qcs6490_bee" / "video_inputs_letterbox"))
    p.add_argument("--meta", default=str(ROOT / "weights" / "qcs6490_bee" / "best27_bee_raw_heads_meta.json"))
    p.add_argument("--qnn_cpp", default=str(ROOT / "weights" / "qcs6490_bee" / "best27_bee_raw_qcs6490_htp_v68_qnn_src" / "best27_bee_raw_qcs6490_htp_v68_w8a8.cpp"))
    p.add_argument("--out_det", default=str(ROOT / "output" / "qcs6490_bee_detections.txt"))
    p.add_argument("--out_track", default=str(ROOT / "output" / "qcs6490_bee_ocsort_tracks.txt"))
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--max_det", type=int, default=1000)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--track", action="store_true", help="Also run OC-SORT and write MOT tracking txt.")
    p.add_argument("--ocsort-det-thresh", type=float, default=0.45)
    p.add_argument("--ocsort-iou", type=float, default=0.2)
    p.add_argument("--ocsort-max-age", type=int, default=30)
    p.add_argument("--mot-class-id", type=int, default=1)
    p.add_argument("--classes", type=int, nargs="*", default=None, help="Optional model class ids to keep.")
    p.add_argument("--int-boxes", action="store_true", help="Round x/y/w/h like the original notebook output.")
    return p.parse_args()


def fmt_box(values, as_int):
    if as_int:
        return [str(int(round(v))) for v in values]
    return [f"{float(v):.3f}" for v in values]


def main():
    args = parse_args()
    qnn_output = Path(args.qnn_output)
    meta = load_meta(args.meta)
    shapes = read_shapes(Path(args.eval_dir) / "shapes.txt")
    result_dirs = sorted(qnn_output.glob("Result_*"), key=result_index)
    if args.limit > 0:
        result_dirs = result_dirs[: args.limit]
    if not result_dirs:
        raise SystemExit(f"No Result_* directories found in {qnn_output}")

    out_det = Path(args.out_det)
    out_det.parent.mkdir(parents=True, exist_ok=True)
    det_lines = []
    track_lines = []

    total_dets = 0
    for result_dir in result_dirs:
        idx = result_index(result_dir)
        frame_no = idx + 1
        if idx not in shapes:
            continue
        dets = decode_qnn_result(result_dir, meta, args.qnn_cpp, args.conf, args.iou, args.max_det)
        if args.classes is not None and len(dets):
            keep_classes = np.asarray(args.classes, dtype=np.float32)
            dets = dets[np.isin(dets[:, 5], keep_classes)]
        dets = scale_boxes_back(dets, shapes[idx])
        total_dets += len(dets)

        for det in dets:
            x, y, w, h = xyxy_to_ltwh(det)
            box = fmt_box([x, y, w, h], args.int_boxes)
            det_lines.append(
                f"{frame_no},-1,{box[0]},{box[1]},{box[2]},{box[3]},{float(det[4]):.6f},{args.mot_class_id},1"
            )

    out_det.write_text("\n".join(det_lines) + ("\n" if det_lines else ""), encoding="utf-8")
    print(f"Detections: {total_dets} -> {out_det}")

    if args.track:
        try:
            import torch
        except ModuleNotFoundError as exc:
            out_track = Path(args.out_track)
            out_track.parent.mkdir(parents=True, exist_ok=True)
            out_track.write_text("", encoding="utf-8")
            print(
                "WARNING: PyTorch is required for OC-SORT tracking. "
                "Detection TXT was written; tracking skipped.",
                file=sys.stderr,
            )
            return

        out_track = Path(args.out_track)
        out_track.parent.mkdir(parents=True, exist_ok=True)
        try:
            OCSort = load_ocsort()
        except ModuleNotFoundError as exc:
            missing = exc.name or str(exc)
            out_track.write_text("", encoding="utf-8")
            print(
                f"WARNING: OC-SORT dependency missing: {missing}. "
                "Detection TXT was written; tracking skipped.",
                file=sys.stderr,
            )
            return

        tracker = OCSort(
            det_thresh=args.ocsort_det_thresh,
            iou_threshold=args.ocsort_iou,
            max_age=args.ocsort_max_age,
            use_byte=False,
        )
        dets_by_frame = {}
        for line in det_lines:
            parts = line.split(",")
            frame_no = int(parts[0])
            x, y, w, h = map(float, parts[2:6])
            conf = float(parts[6])
            dets_by_frame.setdefault(frame_no, []).append([x, y, x + w, y + h, conf, 0.0])

        total_tracks = 0
        for result_dir in result_dirs:
            frame_no = result_index(result_dir) + 1
            frame_dets = np.asarray(dets_by_frame.get(frame_no, []), dtype=np.float32)
            det_tensor = torch.from_numpy(frame_dets) if len(frame_dets) else torch.empty((0, 6), dtype=torch.float32)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    tracks = tracker.update(det_tensor, None)
            except ModuleNotFoundError as exc:
                missing = exc.name or str(exc)
                print(
                    f"WARNING: OC-SORT dependency missing: {missing}. "
                    "Tracking skipped. Install with: pip install filterpy",
                    file=sys.stderr,
                )
                break
            total_tracks += len(tracks)
            for trk in tracks:
                x, y, w, h = xyxy_to_ltwh(trk)
                box = fmt_box([x, y, w, h], args.int_boxes)
                score = float(trk[6]) if len(trk) > 6 else 1.0
                track_id = int(trk[4])
                track_lines.append(
                    f"{frame_no},{track_id},{box[0]},{box[1]},{box[2]},{box[3]},{score:.6f},{args.mot_class_id},1"
                )

        out_track.write_text("\n".join(track_lines) + ("\n" if track_lines else ""), encoding="utf-8")
        print(f"Tracks: {total_tracks} -> {out_track}")


if __name__ == "__main__":
    main()

