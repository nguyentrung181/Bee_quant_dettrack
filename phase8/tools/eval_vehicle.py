"""Evaluate one variant on VNTraffic with the settings of the earlier vehicle run (report.md "Vehicle Tracking", paper Table 4):
decode conf 0.25, NMS IoU 0.30, COCO classes 2 3 5 7 -> MOT class 1, float boxes; detection eval IoU 0.5 vs the original GT
(GT frames are 0-based -> offset +1, every GT class kept); OC-SORT defaults (det_thresh 0.45, iou 0.2, max_age 30);
TrackEval MOT17 layout, seq MOT-02-DPM, 510 frames 1920x1080, duplicate GT id/frame deduped (largest).

python phase8/tools/eval_vehicle.py --name veh_v1_g0_w8a16_O2_dev --results <dir with Result_*> --meta phase8/onnx/veh640_g0_meta.json
Outputs: phase8/results/<name>/VNTraffic/{detections,tracks}.txt, det_eval_*.json, summary.json
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
GT = ROOT / "Vehicle_Tracking/VNTraffic/VNTraffic_GroundTruth.txt"
VIDEO = ROOT / "Vehicle_Tracking/VNTraffic/VNTraffic_Original-video.mp4"
EVAL_DIR = ROOT / "phase8/data/vntraffic_640_f32"


def run(cmd, cwd=ROOT):
    print(">>", " ".join(str(c) for c in cmd), flush=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True, env=env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--frames", type=int, default=510)
    a = p.parse_args()
    out = ROOT / "phase8/results" / a.name / "VNTraffic"
    out.mkdir(parents=True, exist_ok=True)
    det, trk = out / "detections.txt", out / "tracks.txt"
    run([PY, "support/decode_yolov5_qnn_to_txt.py", "--qnn_output", a.results, "--eval_dir", EVAL_DIR, "--meta", a.meta,
         "--qnn_cpp", "", "--conf", 0.25, "--iou", 0.3, "--classes", 2, 3, 5, 7, "--mot-class-id", 1,
         "--out_det", det, "--out_track", trk, "--limit", a.frames, "--track"])
    for iou in ("0.5", "0.3"):
        run([PY, "support/eval_bee_detection_mot.py", "--gt", GT, "--det", det, "--iou", iou, "--gt-frame-offset", 1,
             "--gt-class", -1, "--out_json", out / f"det_eval_iou{iou.replace('.', '')}.json"])
    summary = {"name": a.name, "video": "VNTraffic", "frames": a.frames,
               "det@0.5": json.loads((out / "det_eval_iou05.json").read_text(encoding="utf-8"))}
    data_root = ROOT / "Track_Eval/data_phase8" / a.name
    tname = "P8_" + a.name
    run([PY, "support/prepare_bee_trackeval_dataset.py", "--gt", GT, "--tracker", trk, "--video", VIDEO,
         "--data_root", data_root, "--seq", "MOT-02-DPM", "--tracker_name", tname, "--seq_length", a.frames,
         "--width", 1920, "--height", 1080, "--fps", 30, "--gt-frame-offset", 1, "--dedupe-gt-ids", "largest"])
    rel = data_root.relative_to(ROOT / "Track_Eval")
    run([PY, "scripts/run_mot_challenge.py", "--GT_FOLDER", rel / "gt/mot_challenge", "--TRACKERS_FOLDER",
         rel / "trackers/mot_challenge", "--BENCHMARK", "MOT17", "--SPLIT_TO_EVAL", "train", "--TRACKERS_TO_EVAL", tname,
         "--DO_PREPROC", "False", "--METRICS", "CLEAR", "Identity", "HOTA", "--PLOT_CURVES", "False",
         "--USE_PARALLEL", "False"], cwd=ROOT / "Track_Eval")
    te = next((data_root / "trackers/mot_challenge").rglob("pedestrian_summary.txt"))
    head, vals = te.read_text(encoding="utf-8").splitlines()[:2]
    summary["trackeval"] = dict(zip(head.split(), map(float, vals.split())))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    d, t = summary["det@0.5"], summary["trackeval"]
    print("SUMMARY", a.name, {k: d.get(k) for k in ("precision", "recall", "f1", "ap", "tp", "fp", "fn")},
          {k: t.get(k) for k in ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW", "Frag")})
    summarize()


def summarize():
    """phase8/results/SUMMARY.md: all VNTraffic variants + the earlier report/paper rows for reference."""
    rows = []
    for s in sorted((ROOT / "phase8/results").glob("*/VNTraffic/summary.json")):
        j = json.loads(s.read_text(encoding="utf-8"))
        d, t = j["det@0.5"], j.get("trackeval", {})
        base = j["name"].split("_O")[0]
        lat = {}
        for o in (2, 3):
            lf = ROOT / "phase8/logs" / f"lat_{base}_O{o}.log"
            if lf.is_file():
                for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("LAT "):
                        kv = dict(x.split("=") for x in line.split()[2:] if "=" in x)
                        lat[o] = (int(kv["accel_us"]) / 1000, int(kv["qnn_us"]) / 1000)
        rows.append([j["name"], f"{100*d['precision']:.2f}", f"{100*d['recall']:.2f}", f"{100*d['f1']:.2f}", f"{100*d['ap']:.2f}",
                     d["tp"], d["fp"], d["fn"]] + [f"{t.get(k, float('nan')):.3f}" if k not in ("IDSW", "Frag") else int(t.get(k, -1))
                                                   for k in ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW", "Frag")]
                    + [f"{lat[o][0]:.1f}" if o in lat else "-" for o in (2, 3)] + [f"{lat[o][1]:.1f}" if o in lat else "-" for o in (2,)])
    hdr = ["name", "P", "R", "F1", "AP", "TP", "FP", "FN", "HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW", "Frag",
           "accel_O2_ms", "accel_O3_ms", "qnn_O2_ms"]
    old = [["report/paper FP32", "88.36", "94.90", "91.51", "92.23", 15218, 2005, 818, "68.736", "64.982", "72.762", "66.384", "95.341", "74.097", 29, 237, "-", "-", "-"],
           ["report/paper QNN W8A8 (AIMET, calib=eval)", "84.30", "95.36", "89.49", "91.82", 15292, 2849, 744, "64.120", "61.622", "66.757", "64.594", "92.563", "71.702", 62, 245, "68.6", "-", "111.0"],
           ["report/paper QNN W8A16 (AIMET, calib=eval)", "86.13", "96.86", "91.18", "93.53", 15532, 2502, 504, "64.257", "62.423", "66.233", "64.525", "93.949", "70.127", 67, 250, "132.1", "-", "202.6"]]
    md = ["# Phase 8 VNTraffic summary (auto-generated)", "",
          "Detection @IoU 0.5 vs original GT (offset +1, all GT classes), conf 0.25, NMS 0.30, classes 2/3/5/7; OC-SORT defaults; "
          "TrackEval MOT-02-DPM, 510 frames, GT deduped. Latency: board .23, 1 frame x 200, burst. "
          "The `report/paper` rows are copied from report.md (older AIMET flow, board .43/.35, calibrated on the eval video itself).", "",
          "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    md += ["| " + " | ".join(map(str, r)) + " |" for r in old + rows]
    (ROOT / "phase8/results/SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--summarize"]:
        summarize()
    else:
        main()
