"""Render the on-device detection and tracking results of the two deployed bee models as videos.

Models (QCS6490 HTP v68, QAIRT 2.43, 640x640, conf 0.5, NMS 0.5, OC-SORT tau_det 0.45 / IoU 0.2 / max_age 30, OCM fixed):
  W8A16          phase6/results/v1_g0_w8a16_O2_dev
  W8A8_headfix   phase6/results/bee_v8_g12_w8a8_head10_O2_dev   (W8A8 + head-range override, W8A8+ in the paper)
For each of the 5 VnBeeTracking videos (first 600 frames, frames taken from phase6/data/eval_640_f32):
  <VideoN>_detect.mp4  detections with confidence
  <VideoN>_track.mp4   OC-SORT tracks, one color per ID, with a short trail
Output: output/bee_result_videos/<model>/
python phase9/tools/render_bee_result_videos.py
"""
from collections import defaultdict, deque
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "phase6/data/eval_640_f32"
R = ROOT / "phase6/results"
SRC = ROOT / "video_test/Anh_ong_OC-SORT/Mat_do_ong_thap"
OUT = ROOT / "output/bee_result_videos"
VIDEOS = {"Video1": "2022-04-04-10-00", "Video2": "2022-04-05-08-00", "Video3": "2022-04-05-10-30",
          "Video4": "2022-04-06-10-30", "Video5": "2022-04-08-12-30"}
MODELS = {"W8A16": ("v1_g0_w8a16_O2_dev", "W8A16"),
          "W8A8_headfix": ("bee_v8_g12_w8a8_head10_O2_dev", "W8A8 + head-range fix")}
NF, TRAIL = 600, 20


def load(path):
    d = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        v = line.split(",")
        if len(v) >= 7:
            d[int(float(v[0]))].append((int(float(v[1])), *map(float, v[2:7])))  # id x y w h conf
    return d


def color(i):
    h = (i * 47) % 180
    hsv = cv2.cvtColor(__import__("numpy").uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(c) for c in hsv)


def label(img, x, y, text, col, fs=0.5):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    y = max(y, th + 6)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 4, y), col, -1)
    cv2.putText(img, text, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)


def header(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)


def writer(path, fps, size):
    for cc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*cc), fps, size)
        if w.isOpened():
            return w, cc
    raise RuntimeError(f"cannot open writer for {path}")


def render(tag, rdir, mlabel, name, vid):
    fps = cv2.VideoCapture(str(SRC / f"{vid}.mp4")).get(cv2.CAP_PROP_FPS) or 30.0
    det, trk = load(R / rdir / vid / "detections.txt"), load(R / rdir / vid / "tracks.txt")
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    first = cv2.imread(str(FR / vid / "frames" / "frame_000000.jpg"))
    size = (first.shape[1], first.shape[0])
    wd, cc = writer(out / f"{name}_detect.mp4", fps, size)
    wt, _ = writer(out / f"{name}_track.mp4", fps, size)
    trails = defaultdict(lambda: deque(maxlen=TRAIL))
    ids = set()
    for f in range(1, NF + 1):  # result files are 1-based, frame files 0-based
        img = cv2.imread(str(FR / vid / "frames" / f"frame_{f - 1:06d}.jpg"))
        di, ti = img.copy(), img
        for _, x, y, w, h, c in det.get(f, []):
            x, y, w, h = map(int, (x, y, w, h))
            cv2.rectangle(di, (x, y), (x + w, y + h), (0, 200, 255), 2)
            label(di, x, y, f"bee {c:.2f}", (0, 200, 255))
        header(di, f"{name} | {mlabel} on QCS6490 | detection | frame {f}/{NF} | {len(det.get(f, []))} bees")
        wd.write(di)
        for tid, x, y, w, h, _ in trk.get(f, []):
            ids.add(tid)
            col = color(tid)
            trails[tid].append((int(x + w / 2), int(y + h / 2)))
            pts = list(trails[tid])
            for a, b in zip(pts, pts[1:]):
                cv2.line(ti, a, b, col, 2, cv2.LINE_AA)
            x, y, w, h = map(int, (x, y, w, h))
            cv2.rectangle(ti, (x, y), (x + w, y + h), col, 2)
            label(ti, x, y, f"ID {tid}", col)
        header(ti, f"{name} | {mlabel} on QCS6490 | OC-SORT tracking | frame {f}/{NF} | {len(trk.get(f, []))} tracks")
        wt.write(ti)
    wd.release(); wt.release()
    return fps, cc, len(ids)


def main():
    lines = ["# VnBeeTracking result videos (QCS6490, 640x640, first 600 frames, conf 0.5, NMS 0.5, OC-SORT)", "",
             "| Model | Video | Source | fps | Detection video | Tracking video | Track IDs |", "|---|---|---|---|---|---|---:|"]
    for tag, (rdir, mlabel) in MODELS.items():
        for name, vid in VIDEOS.items():
            fps, cc, nid = render(tag, rdir, mlabel, name, vid)
            lines.append(f"| {mlabel} | {name} | {vid} | {fps:.2f} | `{tag}/{name}_detect.mp4` | `{tag}/{name}_track.mp4` | {nid} |")
            print(tag, name, f"{fps:.2f} fps", cc, nid, "ids")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
