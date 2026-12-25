import argparse
import json
import os
import pathlib
import sys
from pathlib import Path

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
YOLOV5 = ROOT / "yolov5"
sys.path.insert(0, str(YOLOV5))

from models.yolo import Detect  # noqa: E402


if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath


class RawHeadWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layers = model.model
        self.save = model.save
        self.detect = self.layers[-1]
        assert isinstance(self.detect, Detect), "Last model layer must be YOLOv5 Detect"

    def forward(self, x):
        saved = []
        for m in self.layers[:-1]:
            if m.f != -1:
                x = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
            x = m(x)
            saved.append(x if m.i in self.save else None)

        m = self.detect
        det_in = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
        return tuple(m.m[i](det_in[i]) for i in range(m.nl))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(ROOT / "weight_detect_bee" / "best27.pt"))
    p.add_argument("--out", default=str(ROOT / "weights" / "qcs6490_bee" / "best27_bee_raw_heads.onnx"))
    p.add_argument("--meta", default=str(ROOT / "weights" / "qcs6490_bee" / "best27_bee_raw_heads_meta.json"))
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--opset", type=int, default=12)
    return p.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights)
    out_onnx = Path(args.out)
    meta_path = Path(args.meta)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    model = (ckpt.get("model") or ckpt.get("ema")).float().eval()
    wrapper = RawHeadWrapper(model).eval()
    x = torch.zeros(1, 3, args.img_size, args.img_size)

    with torch.no_grad():
        outs = wrapper(x)
    strides = [float(s) for s in wrapper.detect.stride.cpu().tolist()]
    output_names = [f"output_s{int(s)}" for s in strides]
    print("Raw head shapes:", dict(zip(output_names, [tuple(o.shape) for o in outs])))

    torch.onnx.export(
        wrapper,
        x,
        out_onnx,
        opset_version=args.opset,
        input_names=["images"],
        output_names=output_names,
        do_constant_folding=True,
        verbose=False,
        dynamo=False,
    )

    det = wrapper.detect
    names = getattr(model, "names", None) or ["bee"]
    if not names or not str(names[0]).strip():
        names = ["bee"]
    meta = {
        "model": str(weights),
        "img_size": int(args.img_size),
        "nc": int(det.nc),
        "no": int(det.no),
        "na": int(det.na),
        "strides": strides,
        "anchors": det.anchors.detach().cpu().tolist(),
        "names": list(names),
        "output_names": output_names,
        "output_shapes": [list(o.shape) for o in outs],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    import onnx

    m = onnx.load(str(out_onnx))
    onnx.checker.check_model(m)
    print("ONNX OK:", out_onnx)
    print("Meta:", meta_path)


if __name__ == "__main__":
    main()
