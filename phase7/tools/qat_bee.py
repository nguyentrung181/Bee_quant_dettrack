#!/usr/bin/env python3
"""AIMET-Torch QAT (range learning, optional weight fine-tune) for the bee YOLOv5x, W8A8, G2 graph.

Init: QuantSim training_range_learning_with_{tf_enhanced|tf}_init, calibrated on the phase-6 calib set
(= the AIMET PTQ W8A8 state). Train on data/train_set/train (650 imgs, dates 03-26/27, disjoint from
the eval videos), loss = YOLOv5 ComputeLoss target assignment + CIoU/obj BCE computed on the
fake-quantized *post-sigmoid* heads (the tensors QNN runs).

Epoch selection (fixed before running): score = val F1@conf0.5 + agree F1 (sim vs FP32 on 32 calib frames);
epoch 0 (calibrated, no training) included. Video2 GT metrics are logged per epoch but never used to choose.

  python qat_bee.py --name qat1 --epochs 10 --lr 2e-5 --weight-lr 0
  python qat_bee.py --name qat2 --epochs 10 --lr 2e-5 --weight-lr 1e-6
  python qat_bee.py --name smoke --smoke     # 3 steps: memory / speed / gradient check
Outputs: work/qat/<name>/{history.json, best_state.pt, export/<name>.onnx, <name>_fixed.encodings, meta}
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import bee_common as bc
from aimet_bee import Agree, build_sim, calibrate, export_sim, log

DEV = "cuda"
QTOK = (".input_quantizers.", ".output_quantizers.", ".param_quantizers.")


class HeadLoss:
    """YOLOv5 loss on sigmoid outputs: box = CIoU of (2s-0.5, (2s)^2*anchor), obj = BCE(prob, iou)."""

    def __init__(self, model):
        from utils.loss import ComputeLoss

        self.cl = ComputeLoss(model)
        self.hyp = model.hyp

    def __call__(self, outs, targets):
        from utils.metrics import bbox_iou

        cl = self.cl
        p = [o.view(o.shape[0], cl.na, cl.nc + 5, o.shape[2], o.shape[3]).permute(0, 1, 3, 4, 2).contiguous() for o in outs]
        tcls, tbox, indices, anchors = cl.build_targets(p, targets)
        lbox = torch.zeros(1, device=DEV)
        lobj = torch.zeros(1, device=DEV)
        for i, pi in enumerate(p):
            b, a, gj, gi = indices[i]
            tobj = torch.zeros(pi.shape[:4], dtype=pi.dtype, device=DEV)
            if b.shape[0]:
                ps = pi[b, a, gj, gi]
                pxy = ps[:, :2] * 2 - 0.5
                pwh = (ps[:, 2:4] * 2) ** 2 * anchors[i]
                iou = bbox_iou(torch.cat((pxy, pwh), 1), tbox[i], CIoU=True).squeeze()
                lbox = lbox + (1.0 - iou).mean()
                tobj[b, a, gj, gi] = iou.detach().clamp(0).type(tobj.dtype)
            prob = pi[..., 4].clamp(1e-6, 1 - 1e-6)
            lobj = lobj + F.binary_cross_entropy(prob, tobj) * cl.balance[i]
        lbox = lbox * self.hyp["box"]
        lobj = lobj * self.hyp["obj"]
        bs = outs[0].shape[0]
        return (lbox + lobj) * bs, torch.cat((lbox, lobj)).detach()


def get_hyp(model):
    h = getattr(model, "hyp", None)
    if not isinstance(h, dict) or "box" not in h:
        h = yaml.safe_load((bc.ROOT / "yolov5/data/hyps/hyp.scratch-low.yaml").read_text())
    return h


def cpu_state(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def evaluate(sim_model, wrapper, meta, agree, with_v2=True):
    r = {"val": bc.eval_images(sim_model, meta, "val"), "agree": agree(sim_model)}
    if with_v2:
        r[bc.V2] = bc.eval_video(sim_model, meta, bc.V2, 600, ref=wrapper)
    r["score"] = r["val"]["f1"] + r["agree"]["agree_f1"]
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--init", default="qat_tfe", choices=["qat_tfe", "qat_tf"])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5, help="quantizer range LR")
    p.add_argument("--weight-lr", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--hflip", action="store_true", help="random horizontal flip on train images")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-v2", action="store_true", help="skip per-epoch Video2 report")
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = bc.ROOT / "work/qat" / a.name
    out.mkdir(parents=True, exist_ok=True)
    bc.write_json(out / "args.json", vars(a))

    wrapper, model, meta = bc.build_float(sigmoid=True, device=DEV)
    model.hyp = get_hyp(model)
    loss_fn = HeadLoss(model)
    calib = bc.calib_arrays(200)
    agree = Agree(wrapper, meta, calib, 32)

    sim = build_sim(wrapper, 8, 8, a.init)
    calibrate(sim, calib)
    qparams, wparams = [], []
    for n, prm in sim.model.named_parameters():
        if any(t in n for t in QTOK):
            prm.requires_grad_(True)
            qparams.append(prm)
        else:
            prm.requires_grad_(a.weight_lr > 0)
            if a.weight_lr > 0:
                wparams.append(prm)
    groups = [{"params": qparams, "lr": a.lr, "weight_decay": 0.0}]
    if wparams:
        groups.append({"params": wparams, "lr": a.weight_lr, "weight_decay": 1e-5})
    opt = torch.optim.AdamW(groups)
    log(f"quantizer params {len(qparams)}, weight params {len(wparams)}, hyp box={model.hyp['box']} obj={model.hyp['obj']}")

    ds = bc.YoloImages("train", augment=a.hflip)
    g = torch.Generator()
    g.manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                                     collate_fn=bc.collate, generator=g, drop_last=True, persistent_workers=a.workers > 0)
    hist = []
    if not a.smoke:
        r0 = evaluate(sim.model, wrapper, meta, agree, not a.no_v2)
        r0["epoch"] = 0
        hist.append(r0)
        best = (r0["score"], 0)
        torch.save({"state": cpu_state(sim.model), "epoch": 0}, out / "best_state.pt")
        log("epoch 0", json.dumps({k: r0[k] for k in ("score",)}), r0["val"]["f1"], r0["agree"], r0.get(bc.V2, {}).get("f1"))
        bc.write_json(out / "history.json", hist)

    step = 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        sim.model.train()
        opt.zero_grad(set_to_none=True)
        for bi, (imgs, tg, _, _) in enumerate(dl):
            x = imgs.to(DEV, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            outs = sim.model(x)
            loss, items = loss_fn(outs, tg.to(DEV))
            (loss / a.accum).backward()
            if (bi + 1) % a.accum == 0:
                if a.clip > 0:
                    torch.nn.utils.clip_grad_norm_(qparams + wparams, a.clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % 20 == 0 or a.smoke:
                mem = torch.cuda.max_memory_allocated() / 2**30
                gq = sum(float(q.grad.abs().sum()) for q in qparams if q.grad is not None)
                log(f"ep {ep} step {step} loss {float(loss):.4f} box {float(items[0]):.4f} obj {float(items[1]):.4f} "
                    f"{step / (time.time() - t0):.2f} it/s maxmem {mem:.1f}G qgrad {gq:.3g}")
            if a.smoke and step >= 3:
                log("SMOKE OK")
                return
        r = evaluate(sim.model, wrapper, meta, agree, not a.no_v2)
        r["epoch"] = ep
        r["seconds"] = time.time() - t0
        hist.append(r)
        if r["score"] > best[0]:
            best = (r["score"], ep)
            torch.save({"state": cpu_state(sim.model), "epoch": ep}, out / "best_state.pt")
        bc.write_json(out / "history.json", hist)
        log(f"epoch {ep}: score {r['score']:.4f} valF1 {r['val']['f1']:.4f} agree {r['agree']['agree_f1']:.4f} "
            f"V2 F1 {r.get(bc.V2, {}).get('f1')} FP {r.get(bc.V2, {}).get('fp')} | best epoch {best[1]}")

    sd = torch.load(out / "best_state.pt", map_location="cpu")
    sim.model.load_state_dict(sd["state"])
    sim.model.to(DEV).eval()
    final = evaluate(sim.model, wrapper, meta, agree, True)
    onnx_p, enc = export_sim(sim, out / "export", a.name)
    bc.write_json(out / "export" / f"{a.name}_meta.json", dict(meta, onnx=str(onnx_p), encodings=str(enc), best_epoch=sd["epoch"]))
    bc.write_json(out / "final.json", {"best_epoch": sd["epoch"], "final": final, "args": vars(a)})
    log(f"DONE best epoch {sd['epoch']}: V2 F1 {final[bc.V2]['f1']:.4f} P {final[bc.V2]['precision']:.4f} "
        f"R {final[bc.V2]['recall']:.4f} AP {final[bc.V2]['ap']:.4f}; export {onnx_p}")


if __name__ == "__main__":
    main()
