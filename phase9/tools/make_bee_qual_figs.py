"""Qualitative VnBeeTracking figures, same style as the VNTraffic figures of the paper (make_qual_figs.py):
gray = ground truth, yellow (E) = edge quantized model on the QCS6490, blue (H) = host FP32 (ONNX Runtime).
Latest results: QAIRT 2.43, OCM-fixed OC-SORT, 640x640, first 600 frames, conf 0.5, NMS 0.5, tau_det 0.45.

For every video and every edge model:
  detect_<video>_<model>.jpg    full frame where edge and FP32 detections disagree most (only unmatched boxes drawn, IoU < 0.5)
  tracking_<video>_<model>.png  up to two GT bees whose edge track switches ID while the FP32 track keeps one ID,
                                4 frames each (top: edge, bottom: FP32), cropped around the bee
Plain W8A8 exists only for Video2. Output: Figures/bee_qualitative/ (+ index.md).
python phase9/tools/make_bee_qual_figs.py
"""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
FR = ROOT / "phase6/data/eval_640_f32"
R = ROOT / "phase6/results"
OUT = ROOT / "Figures/bee_qualitative"
HOST = "fp32_g0"
VIDEOS = {"Video1": "2022-04-04-10-00", "Video2": "2022-04-05-08-00", "Video3": "2022-04-05-10-30",
          "Video4": "2022-04-06-10-30", "Video5": "2022-04-08-12-30"}
MODELS = {  # tag: (result dir, label, videos)
    "w8a8fix": ("bee_v8_g12_w8a8_head10_O2_dev", "edge W8A8 (head-range fix)", list(VIDEOS)),
    "w8a16": ("v1_g0_w8a16_O2_dev", "edge W8A16", list(VIDEOS)),
    "w8a8plain": ("v3_g12_w8a8_O2_dev", "edge W8A8 (plain)", ["Video2"]),
}
NF = 600
W, H = 1080, 720
CW, CH, SC = 270, 180, 2  # crop size around the bee and upscale factor of the tiles
GRAY, YEL, BLUE = (170, 170, 170), (0, 200, 255), (255, 80, 0)
EMPTY = np.zeros((0, 5))


def load(path):
    d = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        v = line.split(",")
        if len(v) >= 6:
            f = int(float(v[0]))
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


def frame(vid, f):
    return cv2.imread(str(FR / vid / "frames" / f"frame_{f - 1:06d}.jpg"))


def box(img, b, col, label=None, th=2, fs=0.5):
    x, y, w, h = [int(round(v)) for v in b]
    cv2.rectangle(img, (x, y), (x + w, y + h), col, th)
    if label:
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        cv2.rectangle(img, (x, y - tht - 6), (x + tw + 4, y), col, -1)
        cv2.putText(img, label, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)


def disagreements(de_f, dh_f, thr=0.5):
    if len(de_f) == 0 or len(dh_f) == 0:
        return list(range(len(de_f))), list(range(len(dh_f)))
    m = iou(de_f, dh_f)
    return [i for i in range(len(de_f)) if m[i].max() < thr], [j for j in range(len(dh_f)) if m[:, j].max() < thr]


def detection_figure(name, vid, tag, label, gt, de, dh):
    best, bf = -1, 1
    for f in range(30, NF - 30):
        e, h = disagreements(de.get(f, EMPTY), dh.get(f, EMPTY))
        if len(e) + len(h) > best:
            best, bf = len(e) + len(h), f
    img = frame(vid, bf)
    for r in gt.get(bf, []):
        box(img, r[1:5], GRAY, "GT", 1, 0.4)
    e, h = disagreements(de.get(bf, EMPTY), dh.get(bf, EMPTY))
    for j in h:
        box(img, dh[bf][j][1:5], BLUE, "H", 2, 0.5)
    for i in e:
        box(img, de[bf][i][1:5], YEL, "E", 2, 0.5)
    cv2.putText(img, f"{name} #{bf}  E: {label} only, H: host FP32 only", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    out = OUT / f"detect_{name}_{tag}.jpg"
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return bf, len(e), len(h), out.name


def tracking_examples(gt, te, th):
    seq_e, seq_h, sizes = defaultdict(dict), defaultdict(dict), defaultdict(list)
    for f in range(1, NF + 1):
        g = gt.get(f, EMPTY)
        for gid, j in match(g, te.get(f, EMPTY)).items():
            seq_e[gid][f] = te[f][j]
        for gid, j in match(g, th.get(f, EMPTY)).items():
            seq_h[gid][f] = th[f][j]
        for r in g:
            sizes[int(r[0])].append(r[3] * r[4])
    cands = []
    for gid, se in seq_e.items():
        fs = sorted(se)
        for a, b in zip(fs, fs[1:]):
            if b - a <= 8 and se[a][0] != se[b][0]:
                win = [f for f in range(a - 12, b + 13) if f in se and f in seq_h[gid]]
                if len(win) >= 15 and len({int(seq_h[gid][f][0]) for f in win}) == 1:
                    cands.append((np.median(sizes[gid]), gid, a, b))
                break
    cands.sort(reverse=True)
    return cands, seq_e, seq_h


def crop_row(vid, gid, frames, seq, col, gt):
    tiles = []
    for f in frames:
        img = frame(vid, f)
        g = [r for r in gt.get(f, []) if int(r[0]) == gid]
        cx, cy = (g[0][1] + g[0][3] / 2, g[0][2] + g[0][4] / 2) if g else (W / 2, H / 2)
        x0 = int(np.clip(cx - CW / 2, 0, W - CW)); y0 = int(np.clip(cy - CH / 2, 0, H - CH))
        if g:
            box(img, g[0][1:5], GRAY, None, 1)
        if f in seq[gid]:
            r = seq[gid][f]
            box(img, r[1:5], col, f"ID {int(r[0])}", 2, 0.45)
        t = cv2.resize(img[y0:y0 + CH, x0:x0 + CW], (CW * SC, CH * SC), interpolation=cv2.INTER_CUBIC)
        cv2.putText(t, f"#{f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    gap = np.full((CH * SC, 6, 3), 255, np.uint8)
    row = tiles[0]
    for t in tiles[1:]:
        row = np.hstack([row, gap, t])
    return row


def tracking_figure(name, vid, tag, label, gt, te, th):
    cands, seq_e, seq_h = tracking_examples(gt, te, th)
    picks, used = [], set()
    for size, gid, a, b in cands:
        if gid not in used and a - 8 >= 1 and b + 8 <= NF and all(abs(a - p[2]) > 30 for p in picks):
            picks.append((size, gid, a, b)); used.add(gid)
        if len(picks) == 2:
            break
    if not picks:
        return None, len(cands)
    rows, info = [], []
    for k, (_, gid, a, b) in enumerate(picks):
        frames = [a - 8, a, b, b + 8]
        top, bot = crop_row(vid, gid, frames, seq_e, YEL, gt), crop_row(vid, gid, frames, seq_h, BLUE, gt)
        band = np.full((44, top.shape[1], 3), 255, np.uint8)
        cv2.putText(band, f"({k + 1}) {name}, GT bee {gid} - top: {label}, bottom: host FP32", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        rows += [band, top, np.full((6, top.shape[1], 3), 255, np.uint8), bot, np.full((14, top.shape[1], 3), 255, np.uint8)]
        info.append(f"GT {gid}, frames {frames}")
    img = np.vstack(rows)
    out = OUT / f"tracking_{name}_{tag}.png"
    cv2.imwrite(str(out), cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA))
    return (out.name, info), len(cands)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# VnBeeTracking qualitative figures", "",
             "Generated by `phase9/tools/make_bee_qual_figs.py` (640x640, first 600 frames, conf 0.5, NMS 0.5, OC-SORT tau_det 0.45, OCM fixed).",
             "Gray: ground truth. Yellow (E): edge model on the QCS6490. Blue (H): host FP32 (ONNX Runtime).",
             "Detection figures draw only the boxes without a match in the other pipeline (IoU < 0.5).",
             "Tracking figures show GT bees whose edge track switches ID while the FP32 track keeps one ID.", "",
             "| Video | Model | Detection figure (frame, E-only, H-only) | Tracking figure (examples) | ID-switch candidates |",
             "|---|---|---|---|---:|"]
    for name, vid in VIDEOS.items():
        gt = load(R / HOST / vid / "gt_600f.txt")
        dh, th = load(R / HOST / vid / "detections.txt"), load(R / HOST / vid / "tracks.txt")
        for tag, (rdir, label, vids) in MODELS.items():
            if name not in vids:
                continue
            de, te = load(R / rdir / vid / "detections.txt"), load(R / rdir / vid / "tracks.txt")
            bf, ne, nh, dname = detection_figure(name, vid, tag, label, gt, de, dh)
            tr, nc = tracking_figure(name, vid, tag, label, gt, te, th)
            tcell = f"`{tr[0]}` ({'; '.join(tr[1])})" if tr else "none found"
            lines.append(f"| {name} | {label} | `{dname}` (#{bf}, {ne}, {nh}) | {tcell} | {nc} |")
            print(name, tag, "det frame", bf, ne, nh, "| tracking", tcell, "| cands", nc)
    (OUT / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("->", OUT)


if __name__ == "__main__":
    main()
