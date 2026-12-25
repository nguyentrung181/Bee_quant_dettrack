"""Collect phase-6 results into phase6/results/SUMMARY.md (accuracy from summary.json, build facts from build logs).

python phase6/tools/summarize.py [--best-a8]   (--best-a8 prints the W8A8 variant name with the best screening F1)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "phase6/results"
BUILD = ROOT / "phase6/build"


def latency(base):
    facts = {}
    for o in (2, 3):
        log = ROOT / "phase6/logs" / f"lat_{base}_O{o}.log"
        m = re.search(r"^LAT \S+ (.*)$", log.read_text(errors="ignore"), re.M) if log.exists() else None
        if m:
            kv = dict(x.split("=") for x in m.group(1).split() if "=" in x)
            for k, col in (("accel_us", f"accel_O{o}_ms"), ("qnn_us", f"qnn_O{o}_ms")):
                try:
                    facts[col] = round(int(kv[k]) / 1000, 2)
                except (KeyError, ValueError):
                    facts[col] = None
    return facts


def build_facts(name):
    base = re.sub(r"_O\d_(emu|dev)(_f\d+)?$", "", name)
    d = BUILD / base / "logs"
    facts = latency(base)
    for o in (2, 3):
        log = d / f"ctxgen_O{o}.log"
        if log.exists():
            m = re.search(r"spill_bytes=(\d+)", log.read_text(errors="ignore"))
            facts[f"spill_O{o}_MB"] = round(int(m.group(1)) / 2**20, 1) if m else None
            b = BUILD / base / f"{base}_O{o}.bin"
            facts[f"ctx_O{o}_MB"] = round(b.stat().st_size / 2**20, 1) if b.exists() else None
    return facts


def rows():
    out = []
    for s in sorted(RES.glob("*/*/summary.json")):
        j = json.loads(s.read_text(encoding="utf-8"))
        d, t, b = j.get("det@0.5", {}), j.get("trackeval", {}), j.get("bbox", {})
        curve = b.get("iou_threshold_curve") or []
        items = curve.items() if isinstance(curve, dict) else [(c.get("iou", c.get("match_iou")), c) for c in curve]
        f1_08 = next((c.get("f1") for k, c in items if k is not None and abs(float(k) - 0.8) < 1e-6), None)
        out.append({
            "name": j["name"], "video": j["video"], "frames": j["frames"],
            "P": d.get("precision"), "R": d.get("recall"), "F1": d.get("f1"), "AP": d.get("ap"),
            "TP": d.get("tp"), "FP": d.get("fp"), "FN": d.get("fn"),
            "HOTA": t.get("HOTA"), "MOTA": t.get("MOTA"), "MOTP": t.get("MOTP"), "IDF1": t.get("IDF1"), "IDSW": t.get("IDSW"),
            "meanIoU": b.get("matched_iou_mean"), "F1@0.8": f1_08, **build_facts(j["name"]),
        })
    return out


def fmt(v, pct=False):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v * 100:.2f}" if pct and v <= 1.0 else f"{v:.3f}" if v < 10 else f"{v:.2f}"
    return str(v)


def main():
    rs = rows()
    if "--best-a8" in sys.argv:
        a8 = [r for r in rs if "w8a8" in r["name"] and r["name"].endswith("_dev") and r["F1"] is not None
              and r["video"] == "2022-04-05-08-00" and r["frames"] == 600]
        print(max(a8, key=lambda r: r["F1"])["name"] if a8 else "")
        return
    cols = ["name", "video", "frames", "P", "R", "F1", "AP", "TP", "FP", "FN", "HOTA", "MOTA", "MOTP", "IDF1", "IDSW",
            "meanIoU", "F1@0.8", "accel_O3_ms", "accel_O2_ms", "qnn_O3_ms", "spill_O2_MB", "spill_O3_MB", "ctx_O3_MB"]
    lines = ["# Phase 6 summary (auto-generated)", "", "P/R/F1/AP in %, detection @IoU 0.5, conf 0.5, NMS 0.5. "
             "Rows with the same frames count are comparable. `*_emu` = x86 HTP emulator of the exact context binary.", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in sorted(rs, key=lambda r: (r["video"], r["frames"], r["name"])):
        lines.append("| " + " | ".join(fmt(r.get(c), c in ("P", "R", "F1", "AP", "F1@0.8")) for c in cols) + " |")
    (RES / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
