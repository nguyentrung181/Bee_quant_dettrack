"""Qualitative VNTraffic figures for the revised paper, from the latest results (OCM-fixed OC-SORT, 501 annotated frames):
edge = W8A8 with the head-range fix on the QCS6490 (veh_v3), host = FP32 (ONNX Runtime). Same colours as the old figures:
gray = ground truth, yellow (E) = edge, blue (H) = host FP32.

1) Figures/detect_visualize_v2.jpg  - one full frame where the two detectors differ most (unmatched boxes against GT).
2) Figures/tracking_visualize_v2.png - two examples, each a GT object over 4 frames: top row edge track, bottom row FP32 track,
   cropped around the object, track IDs printed. Examples are chosen where the edge track of the object changes ID while the
   FP32 track keeps one ID over the same window (an identity switch caused by the quantized detections).
python phase9/tools/make_qual_figs.py
"""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "phase8/data/vntraffic_640_f32/frames"
GT = ROOT / "Vehicle_Tracking/VNTraffic/VNTraffic_GroundTruth.txt"
R = ROOT / "phase8/results"
EDGE, HOST = "veh_v3_g2_w8a8_head10_O2_dev", "fp32_g0"
NF = 501
GRAY, YEL, BLUE = (170, 170, 170), (0, 200, 255), (255, 80, 0)


def load(path, off=0):
    d = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        v = line.split(",")
        if len(v) >= 6:
            f = int(float(v[0])) + off
            if 1 <= f <= NF:
                d[f].append([float(x) for x in v[1:6]])  # id x y w h
    return {f: np.array(r) for f, r in d.items()}


def iou(a, b):
    ax2, ay2, bx2, by2 = a[:, 1] + a[:, 3], a[:, 2] + a[:, 4], b[:, 1] + b[:, 3], b[:, 2] + b[:, 4]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, 1:2], b[:, 1]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, 2:3], b[:, 2]), 0, None)
    inter = iw * ih
    return inter / (a[:, 3:4] * a[:, 4:5] + b[:, 3] * b[:, 4] - inter + 1e-9)


def match(g, d, thr=0.5):
    if len(g) == 0 or len(d) == 0:
        return {}
    m = iou(g, d)
    r, c = linear_sum_assignment(-m)
    return {int(g[i, 0]): j for i, j in zip(r, c) if m[i, j] >= thr}


def frame(f):
    return cv2.imread(str(FR / f"frame_{f - 1:06d}.jpg"))


def box(img, b, col, label=None, th=3, fs=0.8):
    x, y, w, h = [int(round(v)) for v in b]
    cv2.rectangle(img, (x, y), (x + w, y + h), col, th)
    if label:
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.rectangle(img, (x, y - tht - 6), (x + tw + 4, y), col, -1)
        cv2.putText(img, label, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 2, cv2.LINE_AA)


def detection_figure(gt, de, dh):
    best, bf = -1, 1
    for f in range(30, NF - 30):
        g = gt.get(f, np.zeros((0, 5)))
        me, mh = match(g, de.get(f, np.zeros((0, 5)))), match(g, dh.get(f, np.zeros((0, 5))))
        diff = len(set(me) ^ set(mh)) + abs(len(de.get(f, [])) - len(me) - (len(dh.get(f, [])) - len(mh)))
        if diff > best:
            best, bf = diff, f
    img = frame(bf)
    for r in gt.get(bf, []):
        box(img, r[1:5], GRAY, "GT", 2, 0.6)
    for r in dh.get(bf, []):
        box(img, r[1:5], BLUE, "H", 3, 0.6)
    for r in de.get(bf, []):
        box(img, r[1:5], YEL, "E", 3, 0.6)
    out = ROOT / "Figures/detect_visualize_v2.jpg"
    cv2.imwrite(str(out), cv2.resize(img, (1600, 900), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("detection figure: frame", bf, "difference score", best, "->", out)


def tracking_examples(gt, te, th):
    """GT ids whose edge track changes ID within a short window while the FP32 track keeps one ID."""
    seq_e, seq_h, sizes = defaultdict(dict), defaultdict(dict), defaultdict(list)
    for f in range(1, NF + 1):
        g = gt.get(f, np.zeros((0, 5)))
        for gid, j in match(g, te.get(f, np.zeros((0, 5)))).items():
            seq_e[gid][f] = te[f][j]
        for gid, j in match(g, th.get(f, np.zeros((0, 5)))).items():
            seq_h[gid][f] = th[f][j]
        for r in g:
            sizes[int(r[0])].append(r[3] * r[4])
    cands = []
    for gid, se in seq_e.items():
        fs = sorted(se)
        for a, b in zip(fs, fs[1:]):
            if b - a <= 3 and se[a][0] != se[b][0]:
                win = [f for f in range(a - 12, b + 13) if f in se and f in seq_h[gid]]
                if len(win) >= 20 and len({int(seq_h[gid][f][0]) for f in win}) == 1:
                    cands.append((np.median(sizes[gid]), gid, a, b))
                break
    cands.sort(reverse=True)
    return cands, seq_e, seq_h, gt


def crop_row(gid, frames, seq, col, gt):
    tiles = []
    for f in frames:
        img = frame(f)
        g = [r for r in gt.get(f, []) if int(r[0]) == gid]
        cx, cy = (g[0][1] + g[0][3] / 2, g[0][2] + g[0][4] / 2) if g else (960, 540)
        x0 = int(np.clip(cx - 320, 0, 1920 - 640)); y0 = int(np.clip(cy - 180, 0, 1080 - 360))
        if g:
            box(img, g[0][1:5], GRAY, None, 2)
        if f in seq[gid]:
            r = seq[gid][f]
            box(img, r[1:5], col, f"ID {int(r[0])}", 3, 0.9)
        t = img[y0:y0 + 360, x0:x0 + 640].copy()
        cv2.putText(t, f"#{f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    gap = np.full((360, 6, 3), 255, np.uint8)
    row = tiles[0]
    for t in tiles[1:]:
        row = np.hstack([row, gap, t])
    return row


def tracking_figure(gt, te, th):
    cands, seq_e, seq_h, gt = tracking_examples(gt, te, th)
    picks, used = [], set()
    for size, gid, a, b in cands:
        if gid not in used and all(abs(a - p[2]) > 30 for p in picks):
            picks.append((size, gid, a, b)); used.add(gid)
        if len(picks) == 2:
            break
    rows = []
    for k, (_, gid, a, b) in enumerate(picks):
        frames = [a - 8, a, b, b + 8]
        top, bot = crop_row(gid, frames, seq_e, YEL, gt), crop_row(gid, frames, seq_h, BLUE, gt)
        band = np.full((44, top.shape[1], 3), 255, np.uint8)
        cv2.putText(band, f"({k + 1}) top: edge W8A8 (head-range fix), bottom: host FP32", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
        rows += [band, top, np.full((6, top.shape[1], 3), 255, np.uint8), bot, np.full((14, top.shape[1], 3), 255, np.uint8)]
        print(f"tracking example {k + 1}: GT id {gid}, edge ID switch between frames {a} and {b}, frames {frames}")
    img = np.vstack(rows)
    out = ROOT / "Figures/tracking_visualize_v2.png"
    cv2.imwrite(str(out), cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA))
    print("tracking figure ->", out, img.shape)


def main():
    gt = load(GT, off=1)
    de, dh = load(R / EDGE / "VNTraffic/detections.txt"), load(R / HOST / "VNTraffic/detections.txt")
    te, th = load(R / EDGE / "VNTraffic/tracks.txt"), load(R / HOST / "VNTraffic/tracks.txt")
    detection_figure(gt, de, dh)
    tracking_figure(gt, te, th)


if __name__ == "__main__":
    main()
