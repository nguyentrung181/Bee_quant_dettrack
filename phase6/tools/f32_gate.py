"""F32 gate (handbook 04): reference ONNX vs adapted ONNX on real frames, both on ONNX Runtime.

Reports per output global cosine / SQNR / max abs diff (reference passed through sigmoid when the adapted graph
has sigmoid_in_graph), plus decoded detections (conf 0.5, NMS 0.5) matched one-to-one.

python phase6/tools/f32_gate.py --ref weights/qcs6490_bee/best27_bee_raw_heads_640.onnx \
    --ref-meta weights/qcs6490_bee/best27_bee_raw_heads_640_meta.json --test phase6/onnx/g12.onnx --out phase6/results/gate_g12.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "support"))
from bee_qnn_utils import box_iou_one_to_many, decode_head, letterbox_bgr_to_rgb_float, nms, sigmoid  # noqa: E402

VIDEOS = ["2022-04-04-10-00", "2022-04-05-08-00", "2022-04-05-10-30", "2022-04-06-10-30", "2022-04-08-12-30"]


def frames(per_video, size):
    for v in VIDEOS:
        cap = cv2.VideoCapture(str(ROOT / "video_test/Anh_ong_OC-SORT/Mat_do_ong_thap" / f"{v}.mp4"))
        for idx in np.linspace(0, 599, per_video).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if not ok:
                raise SystemExit(f"cannot read {v} frame {idx}")
            arr, _ = letterbox_bgr_to_rgb_float(f, size)
            yield f"{v}:{idx}", arr.transpose(2, 0, 1)[None].astype(np.float32)
        cap.release()


def decode(outs, meta, apply_sig):
    dets = [decode_head(o[0].transpose(1, 2, 0), meta["anchors"][i], meta["strides"][i], 0.5, apply_sig)
            for i, o in enumerate(outs)]
    return nms(np.concatenate(dets), 0.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--ref-meta", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--test-meta", default="")
    p.add_argument("--per-video", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    ref_meta = json.loads(Path(a.ref_meta).read_text(encoding="utf-8"))
    tmeta_path = Path(a.test_meta) if a.test_meta else Path(a.test).with_name(Path(a.test).stem + "_meta.json")
    test_meta = json.loads(tmeta_path.read_text(encoding="utf-8"))
    test_sig = test_meta.get("sigmoid_in_graph", False)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # compare graphs, not ORT fusions
    s_ref = ort.InferenceSession(a.ref, so, providers=["CPUExecutionProvider"])
    s_test = ort.InferenceSession(a.test, so, providers=["CPUExecutionProvider"])
    names = ref_meta["output_names"]

    acc = {n: [0.0, 0.0, 0.0, 0.0] for n in names}  # dot, |r|^2, |t|^2, |r-t|^2
    maxabs = {n: 0.0 for n in names}
    det = {"ref": 0, "test": 0, "matched": 0, "max_box_diff_px": 0.0, "max_conf_diff": 0.0, "frames_count_mismatch": 0}
    n_frames = 0
    for _key, x in frames(a.per_video, ref_meta["img_size"]):
        r = s_ref.run(names, {"images": x})
        t = s_test.run(names, {"images": x})
        r_cmp = [sigmoid(o) for o in r] if test_sig else r
        for n, rv, tv in zip(names, r_cmp, t):
            rv, tv = rv.astype(np.float64).ravel(), tv.astype(np.float64).ravel()
            s = acc[n]
            s[0] += rv @ tv; s[1] += rv @ rv; s[2] += tv @ tv; s[3] += ((rv - tv) ** 2).sum()
            maxabs[n] = max(maxabs[n], float(np.abs(rv - tv).max()))
        dr, dt = decode(r, ref_meta, True), decode(t, test_meta, not test_sig)
        det["ref"] += len(dr); det["test"] += len(dt)
        det["frames_count_mismatch"] += int(len(dr) != len(dt))
        for b in dr:
            if len(dt) == 0:
                break
            j = int(np.argmax(box_iou_one_to_many(b[:4], dt[:, :4])))
            if box_iou_one_to_many(b[:4], dt[j:j + 1, :4])[0] > 0.9:
                det["matched"] += 1
                det["max_box_diff_px"] = max(det["max_box_diff_px"], float(np.abs(b[:4] - dt[j, :4]).max()))
                det["max_conf_diff"] = max(det["max_conf_diff"], float(abs(b[4] - dt[j, 4])))
        n_frames += 1

    report = {"ref": a.ref, "test": a.test, "frames": n_frames, "compare_space": "sigmoid" if test_sig else "logits",
              "outputs": {}, "detections": det}
    for n in names:
        dot, rr, tt, ee = acc[n]
        report["outputs"][n] = {"cosine": dot / np.sqrt(rr * tt), "sqnr_db": float(10 * np.log10(rr / max(ee, 1e-30))),
                                "max_abs": maxabs[n]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
