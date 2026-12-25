"""VNTraffic: why does W8A8 lose ~5 HOTA / more ID switches with almost the same detection F1? (reviewer 1 + 2)
Host only, uses the phase-8 detections (same decode/eval chain as phase8/tools/eval_vehicle.py).

1. Localisation vs GT (IoU >= 0.5 Hungarian per frame): mean IoU, centre error, log-size error, and temporal jitter
   (frame-to-frame centre displacement of the detection minus that of its GT box, same GT id in consecutive frames).
2. Swap tests on the W8A8 detections, each re-tracked with OC-SORT defaults and scored with TrackEval:
   - loc_swap:   W8A8 detections matched to an FP32 detection (IoU >= 0.5) take the FP32 box, keep the W8A8 score
   - score_swap: same matches, keep the W8A8 box, take the FP32 score
   If loc_swap recovers FP32 tracking, box precision is the cause; if score_swap does, the score threshold of the tracker is.
3. OC-SORT threshold sweep (det_thresh x association IoU) for FP32, W8A16 and W8A8.
Writes phase9/results/veh_track_analysis.{json,md}.
python phase9/tools/veh_track_analysis.py [--no-sweep]
"""
import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
GT = ROOT / "Vehicle_Tracking/VNTraffic/VNTraffic_GroundTruth.txt"
VIDEO = ROOT / "Vehicle_Tracking/VNTraffic/VNTraffic_Original-video.mp4"
P8 = ROOT / "phase8/results"
OUT = ROOT / "phase9/results/veh_analysis"
NF = 510
VARIANTS = {"FP32": "fp32_g0", "W8A16": "veh_v1_g0_w8a16_O2_dev", "W8A8": "veh_v2_g0_w8a8_O2_dev"}


def run(cmd, cwd=ROOT):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def load_mot(path, offset=0):
    by = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        v = line.strip().split(",")
        if len(v) < 7:
            continue
        f = int(float(v[0])) + offset
        if 1 <= f <= NF:
            by[f].append([float(x) for x in v[1:7]])  # id, x, y, w, h, score
    return {f: np.asarray(r, np.float64) for f, r in by.items()}


def iou_mat(a, b):
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(ax1[:, None], bx1), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(ay1[:, None], by1), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:3] * a[:, 3:4] + (b[:, 2] * b[:, 3])[None] - inter + 1e-9)


def match(a, b, thr=0.5):
    if len(a) == 0 or len(b) == 0:
        return []
    m = iou_mat(a[:, 1:5], b[:, 1:5])
    r, c = linear_sum_assignment(-m)
    return [(i, j, m[i, j]) for i, j in zip(r, c) if m[i, j] >= thr]


def localisation(dets, gt):
    ious, cerr, serr, prev, jit = [], [], [], {}, []
    for f in range(1, NF + 1):
        g, d = gt.get(f, np.zeros((0, 6))), dets.get(f, np.zeros((0, 6)))
        cur = {}
        for i, j, v in match(g, d):
            gb, db = g[i, 1:5], d[j, 1:5]
            gc, dc = gb[:2] + gb[2:] / 2, db[:2] + db[2:] / 2
            ious.append(v)
            cerr.append(np.linalg.norm(dc - gc) / np.sqrt(gb[2] * gb[3]))  # normalised by GT box size
            serr.append(np.abs(np.log(db[2:] / gb[2:])).mean())
            gid = int(g[i, 0])
            cur[gid] = (gc, dc)
            if gid in prev:
                (pgc, pdc) = prev[gid]
                jit.append(np.linalg.norm((dc - pdc) - (gc - pgc)))
        prev = cur
    q = lambda x: float(np.mean(x)) if x else float("nan")
    return {"matched": len(ious), "mean_iou": q(ious), "iou_lt_0.7_pct": 100 * float(np.mean(np.asarray(ious) < 0.7)),
            "centre_err_rel": q(cerr), "log_size_err": q(serr), "jitter_px_mean": q(jit),
            "jitter_px_p95": float(np.percentile(jit, 95)) if jit else float("nan")}


def write_mot(dets, path):
    lines = []
    for f in sorted(dets):
        for r in dets[f]:
            lines.append(f"{f},-1,{r[1]:.3f},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f},{r[5]:.6f},1,1")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def track_eval(name, det, det_thresh=0.45, iou=0.2):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    trk = d / "tracks.txt"
    run([PY, "support/track_bee_detections_txt.py", "--det", det, "--out_track", trk, "--frames", NF,
         "--ocsort-det-thresh", det_thresh, "--ocsort-iou", iou])
    data_root = ROOT / "Track_Eval/data_phase9_veh" / name
    tname = "P9_" + name
    run([PY, "support/prepare_bee_trackeval_dataset.py", "--gt", GT, "--tracker", trk, "--video", VIDEO,
         "--data_root", data_root, "--seq", "MOT-02-DPM", "--tracker_name", tname, "--seq_length", NF,
         "--width", 1920, "--height", 1080, "--fps", 30, "--gt-frame-offset", 1, "--dedupe-gt-ids", "largest"])
    rel = data_root.relative_to(ROOT / "Track_Eval")
    run([PY, "scripts/run_mot_challenge.py", "--GT_FOLDER", rel / "gt/mot_challenge", "--TRACKERS_FOLDER",
         rel / "trackers/mot_challenge", "--BENCHMARK", "MOT17", "--SPLIT_TO_EVAL", "train", "--TRACKERS_TO_EVAL", tname,
         "--DO_PREPROC", "False", "--METRICS", "CLEAR", "Identity", "HOTA", "--PLOT_CURVES", "False", "--USE_PARALLEL", "False"],
        cwd=ROOT / "Track_Eval")
    te = next((data_root / "trackers/mot_challenge").rglob("pedestrian_summary.txt"))
    head, vals = te.read_text(encoding="utf-8").splitlines()[:2]
    t = dict(zip(head.split(), map(float, vals.split())))
    r = {k: t[k] for k in ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW", "Frag")}
    print(name, r, flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sweep", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gt = load_mot(GT, offset=1)
    dets = {k: load_mot(P8 / v / "VNTraffic/detections.txt") for k, v in VARIANTS.items()}
    res = {"localisation": {k: localisation(d, gt) for k, d in dets.items()}}
    print(json.dumps(res["localisation"], indent=1), flush=True)

    # swap tests on W8A8
    loc, sco = {}, {}
    for f in range(1, NF + 1):
        q, fp = dets["W8A8"].get(f, np.zeros((0, 6))).copy(), dets["FP32"].get(f, np.zeros((0, 6)))
        l, s = q.copy(), q.copy()
        for i, j, _ in match(q, fp):
            l[i, 1:5] = fp[j, 1:5]
            s[i, 5] = fp[j, 5]
        if len(q):
            loc[f], sco[f] = l, s
    write_mot(loc, OUT / "w8a8_loc_swap_det.txt")
    write_mot(sco, OUT / "w8a8_score_swap_det.txt")
    res["swap"] = {
        "FP32": track_eval("fp32", P8 / VARIANTS["FP32"] / "VNTraffic/detections.txt"),
        "W8A8": track_eval("w8a8", P8 / VARIANTS["W8A8"] / "VNTraffic/detections.txt"),
        "W8A8 + FP32 boxes": track_eval("w8a8_loc_swap", OUT / "w8a8_loc_swap_det.txt"),
        "W8A8 + FP32 scores": track_eval("w8a8_score_swap", OUT / "w8a8_score_swap_det.txt"),
    }
    if not a.no_sweep:
        res["sweep"] = {}
        for k in ("FP32", "W8A16", "W8A8"):
            for dt in (0.25, 0.35, 0.45, 0.55):
                for iou in (0.1, 0.2, 0.3, 0.4):
                    res["sweep"][f"{k} det_thresh={dt} iou={iou}"] = track_eval(
                        f"sweep_{k}_{dt}_{iou}".lower(), P8 / VARIANTS[k] / "VNTraffic/detections.txt", dt, iou)
    (ROOT / "phase9/results/veh_track_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = ["# VNTraffic tracking degradation analysis (auto-generated by phase9/tools/veh_track_analysis.py)", "",
          "## Localisation vs GT (IoU >= 0.5 matches)", "",
          "| variant | matched | mean IoU | IoU<0.7 % | centre err / sqrt(area) | log size err | jitter px mean | jitter px p95 |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in res["localisation"].items():
        md.append(f"| {k} | {v['matched']} | {v['mean_iou']:.4f} | {v['iou_lt_0.7_pct']:.2f} | {v['centre_err_rel']:.4f} | "
                  f"{v['log_size_err']:.4f} | {v['jitter_px_mean']:.2f} | {v['jitter_px_p95']:.2f} |")
    md += ["", "## Swap tests (OC-SORT defaults)", "", "| detections | HOTA | DetA | AssA | MOTA | MOTP | IDF1 | IDSW | Frag |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["swap"].items():
        md.append(f"| {k} | " + " | ".join(f"{v[m]:.3f}" if m not in ("IDSW", "Frag") else str(int(v[m]))
                                           for m in ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW", "Frag")) + " |")
    if "sweep" in res:
        md += ["", "## OC-SORT threshold sweep (HOTA / IDF1 / IDSW)", "", "| variant | det_thresh | iou 0.1 | iou 0.2 | iou 0.3 | iou 0.4 |",
               "|---|---|---|---|---|---|"]
        for k in ("FP32", "W8A16", "W8A8"):
            for dt in (0.25, 0.35, 0.45, 0.55):
                cells = [res["sweep"][f"{k} det_thresh={dt} iou={iou}"] for iou in (0.1, 0.2, 0.3, 0.4)]
                md.append(f"| {k} | {dt} | " + " | ".join(f"{c['HOTA']:.2f} / {c['IDF1']:.2f} / {int(c['IDSW'])}" for c in cells) + " |")
    (ROOT / "phase9/results/veh_track_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
