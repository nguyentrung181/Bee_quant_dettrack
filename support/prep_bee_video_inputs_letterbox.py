import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from bee_qnn_utils import letterbox_bgr_to_rgb_float, parse_tensor_scale_offset


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out_dir", default=str(ROOT / "weights" / "qcs6490_bee" / "video_inputs_letterbox"))
    p.add_argument("--device_dir", default="/trung/yolo_bee/data/video_inputs_letterbox")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--jpg-quality", type=int, default=90)
    p.add_argument("--dtype", choices=("float32", "uint8"), default="uint8")
    p.add_argument("--qnn_cpp", default="")
    p.add_argument("--input-scale", type=float, default=0.0)
    p.add_argument("--input-offset", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"Video not found: {video}")
    if args.stride < 1:
        raise SystemExit("--stride must be >= 1")

    out_dir = Path(args.out_dir)
    frames_dir = out_dir / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    input_scale = args.input_scale
    input_offset = args.input_offset
    if args.dtype == "uint8" and input_scale <= 0:
        if not args.qnn_cpp:
            raise SystemExit("--qnn_cpp or --input-scale is required when --dtype uint8")
        input_scale, input_offset = parse_tensor_scale_offset(args.qnn_cpp, "images")

    host_lines = []
    device_lines = []
    index_lines = []
    shape_lines = []
    source_lines = []
    kept = 0
    frame_idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % args.stride:
            continue
        if args.limit > 0 and kept >= args.limit:
            break

        arr, meta = letterbox_bgr_to_rgb_float(frame, args.size)
        raw_path = out_dir / f"img_{kept:04d}.raw"
        if args.dtype == "float32":
            np.asarray(arr, dtype=np.float32).tofile(str(raw_path))
        else:
            q = np.rint(arr / input_scale - input_offset)
            np.clip(q, 0, 255).astype(np.uint8).tofile(str(raw_path))

        stem = f"frame_{kept:06d}"
        frame_path = frames_dir / f"{stem}.jpg"
        cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpg_quality)])

        host_lines.append(f"images:={str(raw_path).replace(chr(92), '/')}")
        device_lines.append(f"images:={args.device_dir}/img_{kept:04d}.raw")
        index_lines.append(f"{kept:04d}\t{stem}")
        shape_lines.append(
            f"{kept:04d}\t{stem}\t{meta['orig_w']}\t{meta['orig_h']}\t"
            f"{meta['ratio']:.10f}\t{meta['pad_w']:.10f}\t{meta['pad_h']:.10f}"
        )
        source_lines.append(f"{kept:04d}\t{frame_path.as_posix()}")
        kept += 1

    cap.release()
    if kept == 0:
        raise SystemExit("No frames extracted")

    (out_dir / "input_list.txt").write_text("\n".join(host_lines) + "\n", encoding="utf-8")
    (out_dir / "input_list_device.txt").write_text("\n".join(device_lines) + "\n", encoding="utf-8")
    (out_dir / "img_index.txt").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    (out_dir / "shapes.txt").write_text("\n".join(shape_lines) + "\n", encoding="utf-8")
    (out_dir / "sources.txt").write_text("\n".join(source_lines) + "\n", encoding="utf-8")
    (out_dir / "video_meta.json").write_text(
        json.dumps(
            {
                "video": str(video),
                "fps": fps,
                "width": width,
                "height": height,
                "frame_count": frame_count,
                "stride": args.stride,
                "frames_prepared": kept,
                "img_size": args.size,
                "input_dtype": args.dtype,
                "input_scale": input_scale if args.dtype == "uint8" else None,
                "input_offset": input_offset if args.dtype == "uint8" else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Prepared {kept} frames from {video}")
    print(f"Original: {width}x{height} fps={fps:.3f} frames={frame_count}")
    expected = args.size * args.size * 3 * (4 if args.dtype == "float32" else 1)
    actual = (out_dir / "img_0000.raw").stat().st_size
    print(f"Input dtype: {args.dtype}")
    if args.dtype == "uint8":
        print(f"Input encoding: scale={input_scale} offset={input_offset}")
    print(f"Raw size: {actual} bytes (expect {expected})")
    print(f"Out dir: {out_dir}")


if __name__ == "__main__":
    main()
