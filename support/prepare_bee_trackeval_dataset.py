import argparse
import shutil
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]


def video_info(video):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = int(round(float(cap.get(cv2.CAP_PROP_FPS) or 30)))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, width, height, frames


def write_mot_with_frame_offset(src, dst, frame_offset=0, dedupe_ids="none"):
    src = Path(src)
    dst = Path(dst)
    out = []
    seen = {}
    for line in src.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        sep = "," if "," in line else " "
        vals = [x for x in line.replace(" ", ",").split(",") if x != ""]
        if len(vals) < 6:
            continue
        vals[0] = str(int(float(vals[0])) + int(frame_offset))
        key = (int(float(vals[0])), int(float(vals[1])))
        if dedupe_ids != "none" and key in seen:
            prev_i = seen[key]
            if dedupe_ids == "largest":
                prev = out[prev_i].split(",")
                prev_area = float(prev[4]) * float(prev[5])
                area = float(vals[4]) * float(vals[5])
                if area > prev_area:
                    out[prev_i] = ",".join(vals)
            elif dedupe_ids == "first":
                pass
            else:
                raise ValueError(f"Unsupported dedupe_ids: {dedupe_ids}")
            continue
        seen[key] = len(out)
        out.append(",".join(vals))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + ("\n" if out else ""), encoding="utf-8")


def max_frame_in_mot(path):
    max_frame = 0
    path = Path(path)
    if not path.exists():
        return 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line:
            max_frame = max(max_frame, int(float(line.split(",")[0].split()[0])))
    return max_frame


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gt", required=True)
    p.add_argument("--tracker", required=True)
    p.add_argument("--video", default="")
    p.add_argument("--data_root", default=str(ROOT / "Track_Eval" / "data_qcs6490_bee"))
    p.add_argument("--seq", default="")
    p.add_argument("--tracker_name", default="QCS6490_Bee_OCSORT")
    p.add_argument("--benchmark", default="MOT17")
    p.add_argument("--split", default="train")
    p.add_argument("--seq_length", type=int, default=0)
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--gt-frame-offset", type=int, default=0)
    p.add_argument("--tracker-frame-offset", type=int, default=0)
    p.add_argument("--dedupe-gt-ids", choices=["none", "first", "largest"], default="none")
    return p.parse_args()


def main():
    args = parse_args()
    gt = Path(args.gt)
    tracker = Path(args.tracker)
    if not gt.exists():
        raise SystemExit(f"GT not found: {gt}")
    if not tracker.exists():
        raise SystemExit(f"Tracker result not found: {tracker}")

    seq = args.seq or gt.stem
    split_name = f"{args.benchmark}-{args.split}"
    data_root = Path(args.data_root)
    gt_seq = data_root / "gt" / "mot_challenge" / split_name / seq
    tracker_data = data_root / "trackers" / "mot_challenge" / split_name / args.tracker_name / "data"
    seqmaps = data_root / "gt" / "mot_challenge" / "seqmaps"
    gt_seq.mkdir(parents=True, exist_ok=True)
    (gt_seq / "gt").mkdir(parents=True, exist_ok=True)
    tracker_data.mkdir(parents=True, exist_ok=True)
    seqmaps.mkdir(parents=True, exist_ok=True)

    fps, width, height, frames = args.fps, args.width, args.height, args.seq_length
    if args.video:
        fps, width, height, frames = video_info(args.video)
    frames = args.seq_length or frames or max(max_frame_in_mot(gt), max_frame_in_mot(tracker))
    width = width or 1920
    height = height or 1080

    write_mot_with_frame_offset(gt, gt_seq / "gt" / "gt.txt", args.gt_frame_offset, args.dedupe_gt_ids)
    write_mot_with_frame_offset(tracker, tracker_data / f"{seq}.txt", args.tracker_frame_offset)
    (seqmaps / f"{split_name}.txt").write_text(f"name\n{seq}\n", encoding="utf-8")
    (gt_seq / "seqinfo.ini").write_text(
        "\n".join(
            [
                "[Sequence]",
                f"name={seq}",
                "imDir=img1",
                f"frameRate={fps}",
                f"seqLength={frames}",
                f"imWidth={width}",
                f"imHeight={height}",
                "imExt=.jpg",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"TrackEval dataset ready: {data_root}")
    print(f"Seq: {seq}")
    print(f"Tracker: {args.tracker_name}")
    print("Run:")
    print(
        "python scripts/run_mot_challenge.py "
        f"--GT_FOLDER \"{data_root / 'gt' / 'mot_challenge'}\" "
        f"--TRACKERS_FOLDER \"{data_root / 'trackers' / 'mot_challenge'}\" "
        f"--BENCHMARK {args.benchmark} --SPLIT_TO_EVAL {args.split} "
        f"--TRACKERS_TO_EVAL {args.tracker_name} --DO_PREPROC False --METRICS CLEAR Identity HOTA"
    )


if __name__ == "__main__":
    main()


