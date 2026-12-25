"""Calibration raw set (handbook 05): frames OUTSIDE the annotated range (GT = first 600 frames) of the 5 bee videos.

Float32 NHWC [1,S,S,3], RGB /255, same letterbox as support/bee_qnn_utils. Writes manifest.json (source, frame index, sha1).

python phase6/tools/prep_calib.py --out phase6/data/calib_640 --per-video 40 --min-frame 1200 --seed 42
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "support"))
from bee_qnn_utils import letterbox_bgr_to_rgb_float  # noqa: E402

VIDEOS = ["2022-04-04-10-00", "2022-04-05-08-00", "2022-04-05-10-30", "2022-04-06-10-30", "2022-04-08-12-30"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--per-video", type=int, default=40)
    p.add_argument("--min-frame", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    manifest, lines = [], []
    for v in VIDEOS:
        cap = cv2.VideoCapture(str(ROOT / "video_test/Anh_ong_OC-SORT/Mat_do_ong_thap" / f"{v}.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.sort(rng.choice(np.arange(a.min_frame, n), a.per_video, replace=False))
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if not ok:
                raise SystemExit(f"cannot read {v}:{idx}")
            arr, _ = letterbox_bgr_to_rgb_float(f, a.size)
            name = f"{len(lines):03d}.raw"
            data = np.ascontiguousarray(arr, dtype=np.float32)
            data.tofile(out / name)
            lines.append(name)
            manifest.append({"file": name, "video": v, "frame": int(idx), "sha1": hashlib.sha1(data.tobytes()).hexdigest()})
        cap.release()
    (out / "raw_calib_list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({"size": a.size, "layout": "NHWC", "dtype": "float32", "seed": a.seed,
                                                   "min_frame": a.min_frame, "items": manifest}, indent=2), encoding="utf-8")
    print(f"{len(lines)} calib raws -> {out}")


if __name__ == "__main__":
    main()
