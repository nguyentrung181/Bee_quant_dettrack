import argparse
import json
from pathlib import Path

import cv2

from bee_qnn_utils import decode_qnn_result, load_meta, read_shapes, scale_boxes_back


ROOT = Path(__file__).resolve().parents[1]


def draw_dets(frame, dets, names):
    color = (20, 210, 255)
    for x1, y1, x2, y2, conf, cls_id in dets:
        cls_i = int(cls_id)
        label_name = names[cls_i] if cls_i < len(names) and names[cls_i] else "bee"
        label = f"{label_name} {conf:.2f}"
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(frame, p1, p2, color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text = max(0, p1[1] - th - 6)
        cv2.rectangle(frame, (p1[0], y_text), (p1[0] + tw + 6, y_text + th + 6), color, -1)
        cv2.putText(frame, label, (p1[0] + 3, y_text + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return frame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--qnn_output", default=str(ROOT / "weights" / "qcs6490_bee" / "qnn_htp_v68_video_output"))
    p.add_argument("--eval_dir", default=str(ROOT / "weights" / "qcs6490_bee" / "video_inputs_letterbox"))
    p.add_argument("--meta", default=str(ROOT / "weights" / "qcs6490_bee" / "best27_bee_raw_heads_meta.json"))
    p.add_argument("--qnn_cpp", default=str(ROOT / "weights" / "qcs6490_bee" / "best27_bee_raw_qcs6490_htp_v68_qnn_src" / "best27_bee_raw_qcs6490_htp_v68_w8a8.cpp"))
    p.add_argument("--out", default=str(ROOT / "output" / "qcs6490_bee_detect.mp4"))
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--max_det", type=int, default=1000)
    p.add_argument("--fps", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    qnn_output = Path(args.qnn_output)
    eval_dir = Path(args.eval_dir)
    meta = load_meta(args.meta)
    names = meta.get("names") or ["bee"]
    shapes = read_shapes(eval_dir / "shapes.txt")
    video_meta_path = eval_dir / "video_meta.json"
    video_meta = json.loads(video_meta_path.read_text(encoding="utf-8")) if video_meta_path.exists() else {}

    sources = {}
    for line in (eval_dir / "sources.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            idx, src = line.split("\t", 1)
            sources[int(idx)] = Path(src)

    result_dirs = sorted(qnn_output.glob("Result_*"), key=lambda p: int(p.name.split("_")[-1]))
    if args.limit > 0:
        result_dirs = result_dirs[: args.limit]
    if not result_dirs:
        raise SystemExit(f"No Result_* directories found in {qnn_output}")

    first_idx = int(result_dirs[0].name.split("_")[-1])
    first_frame = cv2.imread(str(sources[first_idx]))
    if first_frame is None:
        raise SystemExit(f"Cannot read frame image: {sources[first_idx]}")
    out_h, out_w = first_frame.shape[:2]
    fps = args.fps or float(video_meta.get("fps", 0.0) or 0.0)
    stride = int(video_meta.get("stride", 1) or 1)
    fps = fps / max(stride, 1) if fps > 0 else 15.0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise SystemExit(f"Cannot open output video writer: {out_path}")

    total_dets = 0
    for result_dir in result_dirs:
        idx = int(result_dir.name.split("_")[-1])
        if idx not in shapes or idx not in sources:
            continue
        frame = cv2.imread(str(sources[idx]))
        if frame is None:
            continue
        dets = decode_qnn_result(result_dir, meta, args.qnn_cpp, args.conf, args.iou, args.max_det)
        dets = scale_boxes_back(dets, shapes[idx])
        total_dets += len(dets)
        writer.write(draw_dets(frame, dets, names))

    writer.release()
    print(f"Rendered: {out_path}")
    print(f"Frames: {len(result_dirs)} fps={fps:.3f} detections={total_dets}")


if __name__ == "__main__":
    main()
