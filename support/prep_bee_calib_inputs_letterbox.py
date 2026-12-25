import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from bee_qnn_utils import letterbox_bgr_to_rgb_float


ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


def collect_images(paths):
    out = []
    for path in paths:
        path = Path(path)
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            out.append(path)
        elif path.is_dir():
            for ext in IMG_EXTS:
                out.extend(path.rglob(f"*{ext}"))
    return sorted(set(out))


def collect_videos(paths):
    out = []
    for path in paths:
        path = Path(path)
        if path.is_file() and path.suffix.lower() in VID_EXTS:
            out.append(path)
        elif path.is_dir():
            for ext in VID_EXTS:
                out.extend(path.rglob(f"*{ext}"))
    return sorted(set(out))


def frame_samples_from_videos(videos, stride, max_samples=0):
    total = 0
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"WARN: cannot open video: {video}")
            continue
        frame_idx = -1
        kept = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % stride:
                continue
            yield video, frame_idx, frame
            kept += 1
            total += 1
            if max_samples > 0 and total >= max_samples:
                cap.release()
                print(f"Scanned {video}: kept {kept} frames with stride {stride}")
                return
        cap.release()
        print(f"Scanned {video}: kept {kept} frames with stride {stride}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        "--source",
        nargs="+",
        default=[str(ROOT / "video_test" / "Anh_ong_OC-SORT" / "Mat_do_ong_thap")],
    )
    p.add_argument("--out_dir", default=str(ROOT / "weights" / "qcs6490_bee" / "calib_inputs_letterbox"))
    p.add_argument("--device_dir", default="/trung/yolo_bee/calib_inputs_letterbox")
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--video-stride", type=int, default=30)
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--shuffle", "--random", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_paths = [Path(x) for x in args.data]
    images = collect_images(data_paths)
    videos = collect_videos(data_paths)
    samples = []

    for img in images:
        samples.append(("image", img, 0))
    if not args.shuffle and args.limit > 0 and len(samples) >= args.limit:
        pass
    else:
        max_video_samples = 0 if args.shuffle or args.limit <= 0 else max(args.limit - len(samples), 0)
        for video, frame_idx, _ in frame_samples_from_videos(videos, args.video_stride, max_video_samples):
            samples.append(("video", video, frame_idx))

    if args.shuffle:
        random.seed(args.seed)
        random.shuffle(samples)
    if args.limit > 0:
        samples = samples[: args.limit]
    if not samples:
        raise SystemExit("No images or videos found")

    raw_lines = []
    device_lines = []
    index_lines = []
    shape_lines = []
    source_lines = []

    video_caps = {}
    try:
        for i, (kind, path, frame_idx) in enumerate(samples):
            if kind == "image":
                frame = cv2.imread(str(path))
                if frame is None:
                    print(f"WARN: cannot read image: {path}")
                    continue
                stem = path.stem
            else:
                cap = video_caps.get(path)
                if cap is None:
                    cap = cv2.VideoCapture(str(path))
                    video_caps[path] = cap
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok:
                    print(f"WARN: cannot read frame {frame_idx} from {path}")
                    continue
                stem = f"{path.stem}_f{frame_idx:06d}"

            arr, meta = letterbox_bgr_to_rgb_float(frame, args.size)
            raw_path = out_dir / f"img_{len(raw_lines):04d}.raw"
            np.asarray(arr, dtype=np.float32).tofile(str(raw_path))

            idx = len(raw_lines)
            raw_lines.append(f"images:={str(raw_path).replace(chr(92), '/')}")
            device_lines.append(f"images:={args.device_dir}/img_{idx:04d}.raw")
            index_lines.append(f"{idx:04d}\t{stem}")
            shape_lines.append(
                f"{idx:04d}\t{stem}\t{meta['orig_w']}\t{meta['orig_h']}\t"
                f"{meta['ratio']:.10f}\t{meta['pad_w']:.10f}\t{meta['pad_h']:.10f}"
            )
            source_lines.append(f"{idx:04d}\t{path.as_posix()}\t{frame_idx}")
    finally:
        for cap in video_caps.values():
            cap.release()

    (out_dir / "input_list.txt").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    (out_dir / "input_list_device.txt").write_text("\n".join(device_lines) + "\n", encoding="utf-8")
    (out_dir / "img_index.txt").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    (out_dir / "shapes.txt").write_text("\n".join(shape_lines) + "\n", encoding="utf-8")
    (out_dir / "sources.txt").write_text("\n".join(source_lines) + "\n", encoding="utf-8")

    expected = args.size * args.size * 3 * 4
    actual = (out_dir / "img_0000.raw").stat().st_size
    print(f"Prepared {len(raw_lines)} calibration inputs -> {out_dir}")
    print(f"Raw size: {actual} bytes (expect {expected})")


if __name__ == "__main__":
    main()
