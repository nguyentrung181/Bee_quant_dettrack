"""Phase 9 host preparation (bee, input 320, same toolchain as phase 6/8 at 640).
- onnx: phase9/onnx/bee320_g0 (copy of weights/qcs6490_bee/best27_bee_raw_heads.onnx, 320 export of best27.pt) and
  bee320_g12 (Focus->Conv6x6 + Sigmoid heads, phase-6 adapt_onnx), metas.
- calib: phase6/tools/prep_calib.py --size 320 with the phase-6 defaults (same frames as calib_640, 40 per video, frame >= 1200).
- eval: Video2 first 600 frames, float32 NHWC letterbox 320 (support/prep_bee_video_inputs_letterbox.py).
python phase9/tools/prep9.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
V2 = "2022-04-05-08-00"
VID = ROOT / "video_test/Anh_ong_OC-SORT/Mat_do_ong_thap"


def run(cmd):
    print(">>", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def main():
    od = ROOT / "phase9/onnx"
    od.mkdir(parents=True, exist_ok=True)
    g0, m0 = od / "bee320_g0.onnx", od / "bee320_g0_meta.json"
    if not g0.is_file():
        shutil.copy(ROOT / "weights/qcs6490_bee/best27_bee_raw_heads.onnx", g0)
        meta = json.loads((ROOT / "weights/qcs6490_bee/best27_bee_raw_heads_meta.json").read_text(encoding="utf-8"))
        assert meta["img_size"] == 320, meta["img_size"]
        meta.update({"sigmoid_in_graph": False, "adaptations": []})
        m0.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    if not (od / "bee320_g12.onnx").is_file():
        run([PY, "phase6/tools/adapt_onnx.py", "--inp", g0, "--meta", m0, "--out", od / "bee320_g12.onnx", "--focus-conv", "--sigmoid"])
    if not (ROOT / "phase6/data/calib_320/raw_calib_list.txt").is_file():
        run([PY, "phase6/tools/prep_calib.py", "--out", "phase6/data/calib_320", "--size", 320])
    ev = ROOT / "phase9/data/eval_320_f32" / V2
    if not (ev / "shapes.txt").is_file():
        run([PY, "support/prep_bee_video_inputs_letterbox.py", "--video", VID / f"{V2}.mp4", "--out_dir", ev,
             "--size", 320, "--limit", 600, "--dtype", "float32"])
    print("prep9 done:", sorted(p.name for p in od.iterdir()))


if __name__ == "__main__":
    main()
