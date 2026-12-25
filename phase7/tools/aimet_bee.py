#!/usr/bin/env python3
"""AIMET-Torch PTQ for the bee YOLOv5x raw-head model (handbook stage 07), on GPU.

Graph = G2 (raw heads + Sigmoid, outputs in [0,1]); same as phase-6 v3/v4/v5 on device.
Calibration = the exact 200 phase-6 calib frames (frames >= 1200, outside GT).
Selection signals never use the eval GT: "agree" = F1 of sim detections vs FP32 detections
(conf 0.5, IoU 0.5) on calib frames. Video2 GT metrics are reported, not used to choose.

  python aimet_bee.py sweep            # precision sweep: W8A16 / W8A8 schemes / weight-only / act-only
  python aimet_bee.py sens             # per-activation-quantizer sensitivity (QuantAnalyzer-style)
  python aimet_bee.py mp --ks 1,2,4,8,16,32   # W8A8 + top-k sensitive activations at INT16
  python aimet_bee.py export --name w8a8_tfe [--a16 list.json]   # ONNX + QAIRT encodings
Outputs: work/ptq/<step>/*.json, work/ptq/export/<name>/
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

import bee_common as bc

OUT = bc.ROOT / "work/ptq"
CONFIG = bc.TOOLS / "htp_quantsim_config_v68.json"
DEV = "cuda"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- sim helpers
def scheme_of(name):
    from aimet_torch.common.defs import QuantScheme

    return {"tf": QuantScheme.post_training_tf, "tfe": QuantScheme.post_training_tf_enhanced,
            "pct": QuantScheme.post_training_percentile,
            "qat_tfe": QuantScheme.training_range_learning_with_tf_enhanced_init,
            "qat_tf": QuantScheme.training_range_learning_with_tf_init}[name]


def build_sim(wrapper, w_bw=8, a_bw=8, scheme="tfe", percentile=99.99):
    from aimet_torch.model_preparer import prepare_model
    from aimet_torch.quantsim import QuantizationSimModel

    pm = prepare_model(copy.deepcopy(wrapper).eval())
    dummy = torch.zeros(1, 3, 640, 640, device=DEV)
    sim = QuantizationSimModel(pm, dummy_input=dummy, quant_scheme=scheme_of(scheme),
                               default_param_bw=w_bw, default_output_bw=a_bw, config_file=str(CONFIG))
    if scheme == "pct":
        sim.set_percentile_value(percentile)
    return sim


def calib_batches(calib, bs=8):
    for s in range(0, len(calib), bs):
        yield torch.cat(calib[s:s + bs]).to(DEV)


def calibrate(sim, calib):
    def cb(model, *_):
        model.eval()
        with torch.no_grad():
            for x in calib_batches(calib):
                model(x)

    sim.compute_encodings(cb)


def act_quantizers(sim):
    """[(name, module, list_attr, index)] for every activation quantizer (inputs + outputs)."""
    res = []
    for n, m in sim.model.named_modules():
        for attr in ("input_quantizers", "output_quantizers"):
            qs = getattr(m, attr, None)
            if qs is None:
                continue
            for i, q in enumerate(qs):
                if q is not None:
                    res.append((f"{n}.{attr[:-11]}{i}", m, attr, i))
    return res


def param_quantizers(sim):
    res = []
    for n, m in sim.model.named_modules():
        pq = getattr(m, "param_quantizers", None)
        if pq is None:
            continue
        for k, q in pq.items():
            if q is not None:
                res.append((f"{n}.{k}", m, k))
    return res


def set_bw(q, bw):
    """Change a calibrated affine quantizer's bitwidth, keeping its float range (finer grid, same clipping)."""
    mn, mx = q.get_min().detach().clone(), q.get_max().detach().clone()
    q.bitwidth = bw
    q.set_range(mn, mx)


# ----------------------------------------------------------------------------- metrics
class Agree:
    """F1 of model detections vs FP32 detections on calib frames (no GT, not the eval set)."""

    def __init__(self, ref, meta, calib, n=32):
        self.meta = meta
        self.x = calib[:n]
        with torch.no_grad():
            self.ref_d = [d for x in calib_batches(self.x) for d in bc.decode_batch(ref(x), meta)]
        self.ref = ref

    @torch.no_grad()
    def __call__(self, model):
        model.eval()
        got, sq = [], bc.SQNR()
        for x in calib_batches(self.x):
            o = model(x)
            r = self.ref(x)
            for k in range(3):  # objectness channels only: 4, 10, 16
                sq.add(r[k][:, 4::6], o[k][:, 4::6])
            got += bc.decode_batch(o, self.meta)
        gt = {i + 1: [(-1, b[:4], 1.0) for b in d] for i, d in enumerate(self.ref_d)}
        m = bc.det_metrics(gt, got, 0.5)
        return {"agree_f1": m["f1"], "agree_p": m["precision"], "agree_r": m["recall"], "obj_sqnr": sq.db()}


def full_eval(model, ref, meta, agree, videos=(bc.V2,)):
    r = {"agree": agree(model), "val": bc.eval_images(model, meta, "val")}
    for v in videos:
        r[v] = bc.eval_video(model, meta, v, 600, ref=ref)
    return r


def short(r):
    v = r.get(bc.V2, {})
    return (f"agreeF1={r['agree']['agree_f1']:.4f} objSQNR={r['agree']['obj_sqnr']:.1f} | val F1={r['val']['f1']:.4f} | "
            f"V2 P={v.get('precision', 0):.4f} R={v.get('recall', 0):.4f} F1={v.get('f1', 0):.4f} AP={v.get('ap', 0):.4f} "
            f"FP={v.get('fp')} sqnr={v.get('sqnr_db')}")


# ----------------------------------------------------------------------------- steps
def step_sweep(a, wrapper, meta, calib, agree):
    out = OUT / "sweep"
    res = json.loads((out / "sweep.json").read_text()) if (out / "sweep.json").is_file() else {}
    if "fp32" not in res:
        res["fp32"] = full_eval(wrapper, None, meta, agree)
        log("fp32", short(res["fp32"]))
    cfgs = [  # name, w_bw, a_bw, scheme, disable
        ("w8a16_tfe", 8, 16, "tfe", None),
        ("w8a8_tfe", 8, 8, "tfe", None),
        ("w8a8_tf", 8, 8, "tf", None),
        ("w8a8_pct9999", 8, 8, "pct", None),
        ("w8_only", 8, 8, "tfe", "act"),     # activations float -> weight error alone
        ("a8_only", 8, 8, "tfe", "param"),   # weights float -> activation error alone
        ("w16a8_tfe", 16, 8, "tfe", None),
    ]
    for name, wb, ab, sc, dis in cfgs:
        if name in res:
            continue
        t = time.time()
        try:
            sim = build_sim(wrapper, wb, ab, sc)
            calibrate(sim, calib)
            if dis == "act":
                for _, m, attr, i in act_quantizers(sim):
                    getattr(m, attr)[i] = None
            if dis == "param":
                for _, m, k in param_quantizers(sim):
                    m.param_quantizers[k] = None
            res[name] = full_eval(sim.model, wrapper, meta, agree)
            res[name]["seconds"] = time.time() - t
            log(name, short(res[name]))
        except Exception as e:  # keep the sweep going
            res[name] = {"error": f"{type(e).__name__}: {e}"}
            log(name, "ERROR", res[name]["error"])
        bc.write_json(out / "sweep.json", res)
        del sim
        torch.cuda.empty_cache()


def step_sens(a, wrapper, meta, calib, agree):
    """Two QuantAnalyzer-style passes on the calibrated W8A8 sim:
    only_on : only this activation quantizer at INT8, every other activation float (weights INT8 kept)
    to16    : everything INT8, this activation quantizer raised to INT16 (same range)
    """
    out = OUT / "sens"
    path = out / f"sens_{a.scheme}.json"
    res = json.loads(path.read_text()) if path.is_file() else {"only_on": {}, "to16": {}}
    sim = build_sim(wrapper, 8, 8, a.scheme)
    calibrate(sim, calib)
    qs = act_quantizers(sim)
    log(f"{len(qs)} activation quantizers")
    saved = {nm: getattr(m, attr)[i] for nm, m, attr, i in qs}
    res["base_w8a8"] = agree(sim.model)
    # pass 1: only_on
    for nm, m, attr, i in qs:
        getattr(m, attr)[i] = None
    res["weights_only"] = agree(sim.model)
    for k, (nm, m, attr, i) in enumerate(qs):
        if nm in res["only_on"]:
            continue
        getattr(m, attr)[i] = saved[nm]
        res["only_on"][nm] = agree(sim.model)
        getattr(m, attr)[i] = None
        if k % 20 == 0:
            log("only_on", k, nm, res["only_on"][nm])
            bc.write_json(path, res)
    for nm, m, attr, i in qs:
        getattr(m, attr)[i] = saved[nm]
    bc.write_json(path, res)
    # pass 2: to16
    for k, (nm, m, attr, i) in enumerate(qs):
        if nm in res["to16"]:
            continue
        q = saved[nm]
        mn, mx = q.get_min().detach().clone(), q.get_max().detach().clone()
        set_bw(q, 16)
        res["to16"][nm] = agree(sim.model)
        q.bitwidth = 8
        q.set_range(mn, mx)
        if k % 20 == 0:
            log("to16", k, nm, res["to16"][nm])
            bc.write_json(path, res)
    bc.write_json(path, res)
    rank = sorted(res["only_on"], key=lambda n: res["only_on"][n]["obj_sqnr"])
    log("worst only_on (obj SQNR):", [(n, round(res["only_on"][n]["obj_sqnr"], 1), round(res["only_on"][n]["agree_f1"], 3)) for n in rank[:15]])
    rank16 = sorted(res["to16"], key=lambda n: -res["to16"][n]["agree_f1"])
    log("best to16 (agree F1):", [(n, round(res["to16"][n]["agree_f1"], 3)) for n in rank16[:15]])


def ranking(a):
    res = json.loads((OUT / "sens" / f"sens_{a.scheme}.json").read_text())
    return sorted(res["only_on"], key=lambda n: res["only_on"][n]["obj_sqnr"])  # most damaging first


def apply_a16(sim, names):
    found = 0
    for nm, m, attr, i in act_quantizers(sim):
        if nm in names:
            set_bw(getattr(m, attr)[i], 16)
            found += 1
    if found != len(names):
        raise KeyError(f"A16 tensors found {found}/{len(names)}")


def step_mp(a, wrapper, meta, calib, agree):
    out = OUT / "mp"
    path = out / f"mp_{a.scheme}.json"
    res = json.loads(path.read_text()) if path.is_file() else {}
    rank = ranking(a)
    for k in [int(v) for v in a.ks.split(",")]:
        key = f"k{k}"
        if key in res:
            continue
        sim = build_sim(wrapper, 8, 8, a.scheme)
        calibrate(sim, calib)
        names = rank[:k]
        apply_a16(sim, names)
        res[key] = full_eval(sim.model, wrapper, meta, agree)
        res[key]["a16"] = names
        log(key, short(res[key]))
        bc.write_json(path, res)
        del sim
        torch.cuda.empty_cache()


def repair_encodings(src: Path, dst: Path):
    """INT16 zero-offset entries must be flagged symmetric for qairt-converter (fire/smoke lesson)."""
    p = json.loads(src.read_text())
    for key in ("activation_encodings", "param_encodings"):
        vals = p.get(key, {})
        entries = vals.values() if isinstance(vals, dict) else vals
        for item in entries:
            for e in (item if isinstance(item, list) else [item]):
                if not isinstance(e, dict):
                    continue
                bw = e.get("bitwidth", e.get("bw"))
                off = e.get("offset", [])
                off = off if isinstance(off, list) else [off]
                if bw == 16 and off and all(v in (0, 0.0, None) for v in off):
                    e["is_sym"] = True
                    e["is_symmetric"] = True
    dst.write_text(json.dumps(p, indent=1))


def export_sim(sim, out_dir: Path, prefix: str):
    from aimet_torch.onnx_utils import OnnxExportApiArgs

    out_dir.mkdir(parents=True, exist_ok=True)
    args = OnnxExportApiArgs(opset_version=17, input_names=["images"], output_names=bc.OUTPUT_NAMES)
    sim.model.cpu()
    sim.export(path=str(out_dir), filename_prefix=prefix, dummy_input=torch.zeros(1, 3, 640, 640),
               onnx_export_args=args)
    sim.model.to(DEV)
    repair_encodings(out_dir / f"{prefix}.encodings", out_dir / f"{prefix}_fixed.encodings")
    return out_dir / f"{prefix}.onnx", out_dir / f"{prefix}_fixed.encodings"


def step_export(a, wrapper, meta, calib, agree):
    names = json.loads(Path(a.a16).read_text()) if a.a16 else []
    sim = build_sim(wrapper, 8, a.abw, a.scheme)
    calibrate(sim, calib)
    if names:
        apply_a16(sim, names)
    r = full_eval(sim.model, wrapper, meta, agree)
    log(a.name, short(r))
    od = OUT / "export" / a.name
    onnx_p, enc = export_sim(sim, od, a.name)
    meta2 = dict(meta, onnx=str(onnx_p), encodings=str(enc), a16=names, scheme=a.scheme)
    bc.write_json(od / f"{a.name}_meta.json", meta2)
    bc.write_json(od / "sim_eval.json", r)
    log("exported", onnx_p, enc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["sweep", "sens", "mp", "export"])
    p.add_argument("--scheme", default="tfe", choices=["tf", "tfe", "pct"])
    p.add_argument("--ks", default="1,2,4,8,16,32")
    p.add_argument("--name", default="w8a8_tfe")
    p.add_argument("--abw", type=int, default=8)
    p.add_argument("--a16", default="", help="json list of activation quantizer names to raise to INT16")
    p.add_argument("--agree-n", type=int, default=32)
    a = p.parse_args()
    torch.manual_seed(0)
    wrapper, _, meta = bc.build_float(sigmoid=True, device=DEV)
    calib = bc.calib_arrays(200)
    agree = bc_agree = Agree(wrapper, meta, calib, a.agree_n)
    log(f"step {a.step}: calib {len(calib)}, agree on {a.agree_n} calib frames")
    {"sweep": step_sweep, "sens": step_sens, "mp": step_mp, "export": step_export}[a.step](a, wrapper, meta, calib, bc_agree)
    log("done", a.step)


if __name__ == "__main__":
    main()
