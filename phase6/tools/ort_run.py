"""Run a raw-head ONNX on ONNX Runtime over a qnn-net-run style input list and write Result_N/<output>.raw
(float32 NHWC), so FP32 goes through exactly the same decode/eval chain as device outputs.

python phase6/tools/ort_run.py --onnx phase6/onnx/bee640_g0.onnx --eval-dir phase6/data/eval_640_f32/2022-04-05-08-00 \
    --out phase6/runs/fp32_g0/2022-04-05-08-00 [--limit 600]
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    files = sorted(Path(a.eval_dir).glob("img_*.raw"))
    if a.limit:
        files = files[: a.limit]
    out = Path(a.out)
    for i, f in enumerate(files):
        x = np.fromfile(f, dtype=np.float32).reshape(1, a.size, a.size, 3).transpose(0, 3, 1, 2)
        res = sess.run(names, {"images": np.ascontiguousarray(x)})
        d = out / f"Result_{i}"
        d.mkdir(parents=True, exist_ok=True)
        for n, r in zip(names, res):
            np.ascontiguousarray(r[0].transpose(1, 2, 0), dtype=np.float32).tofile(d / f"{n}.raw")
        if i % 100 == 0:
            print(f"{i}/{len(files)}", flush=True)
    print("done", len(files))


if __name__ == "__main__":
    main()
