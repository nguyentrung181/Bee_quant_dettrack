"""Evaluate one variant's qnn-net-run outputs on one video with the phase-5 chain:
decode (support/decode_bee_qnn_to_txt.py, float boxes) -> detection eval @0.5/@0.3 -> bbox quality -> OC-SORT -> TrackEval.

python phase6/tools/eval_variant.py --name v1_g0_w8a16 --results <dir with Result_*> \
    --meta phase6/onnx/bee640_g0_meta.json --video 2022-04-05-08-00 --frames 600 [--skip-trackeval]
Outputs go to phase6/results/<name>/<video>/ ; summary.json holds the headline numbers.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def run(cmd, cwd=ROOT):
    print(">>", " ".join(str(c) for c in cmd), flush=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True, env=env)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--frames", type=int, default=600)
    p.add_argument("--eval-dir", default="")
    p.add_argument("--skip-trackeval", action="store_true")
    a = p.parse_args()

    vid_dir = ROOT / "video_test/Anh_ong_OC-SORT/Mat_do_ong_thap"
    eval_dir = Path(a.eval_dir) if a.eval_dir else ROOT / "phase6/data/eval_640_f32" / a.video
    out = ROOT / "phase6/results" / a.name / a.video
    out.mkdir(parents=True, exist_ok=True)
    det, trk = out / "detections.txt", out / "tracks.txt"

    gt_lines = [l for l in (vid_dir / f"{a.video}.txt").read_text(encoding="utf-8").splitlines()
                if l.strip() and int(float(l.split(",")[0])) <= a.frames]
    gt = out / f"gt_{a.frames}f.txt"
    gt.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    run([PY, "support/decode_bee_qnn_to_txt.py", "--qnn_output", a.results, "--eval_dir", eval_dir, "--meta", a.meta,
         "--qnn_cpp", "", "--out_det", det, "--out_track", trk, "--limit", a.frames, "--conf", 0.5, "--iou", 0.5, "--track"])
    for iou in ("0.5", "0.3"):
        run([PY, "support/eval_bee_detection_mot.py", "--gt", gt, "--det", det, "--iou", iou,
             "--out_json", out / f"det_eval_iou{iou.replace('.', '')}.json"])

    summary = {"name": a.name, "video": a.video, "frames": a.frames}
    summary["det@0.5"] = json.loads((out / "det_eval_iou05.json").read_text(encoding="utf-8"))
    te_summary = ""
    if not a.skip_trackeval:
        data_root = ROOT / "Track_Eval/data_phase6" / a.name / a.video
        tname = "P6_" + a.name
        run([PY, "support/prepare_bee_trackeval_dataset.py", "--gt", gt, "--tracker", trk, "--video", vid_dir / f"{a.video}.mp4",
             "--data_root", data_root, "--seq", a.video, "--tracker_name", tname, "--seq_length", a.frames])
        rel = data_root.relative_to(ROOT / "Track_Eval")
        run([PY, "scripts/run_mot_challenge.py", "--GT_FOLDER", rel / "gt/mot_challenge", "--TRACKERS_FOLDER",
             rel / "trackers/mot_challenge", "--BENCHMARK", "MOT17", "--SPLIT_TO_EVAL", "train", "--TRACKERS_TO_EVAL", tname,
             "--DO_PREPROC", "False", "--METRICS", "CLEAR", "Identity", "HOTA", "--PLOT_CURVES", "False",
             "--USE_PARALLEL", "False"], cwd=ROOT / "Track_Eval")
        te = next((data_root / "trackers/mot_challenge").rglob("pedestrian_summary.txt"))
        head, vals = te.read_text(encoding="utf-8").splitlines()[:2]
        summary["trackeval"] = dict(zip(head.split(), map(float, vals.split())))
        te_summary = str(te)
    bq = ["--trackeval_summary", te_summary] if te_summary else []
    run([PY, "support/analyze_bee_bbox_quality.py", "--gt", gt, "--det", det, "--out_json", out / "bbox_quality.json", *bq])
    summary["bbox"] = json.loads((out / "bbox_quality.json").read_text(encoding="utf-8"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    d = summary["det@0.5"]
    print("SUMMARY", a.name, a.video, {k: d.get(k) for k in ("precision", "recall", "f1", "ap", "tp", "fp", "fn")},
          {k: summary.get("trackeval", {}).get(k) for k in ("HOTA", "MOTA", "MOTP", "IDF1", "IDSW")})


if __name__ == "__main__":
    main()
