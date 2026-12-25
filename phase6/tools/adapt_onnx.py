"""Graph surgery on the validated bee raw-head ONNX (no re-export from .pt).

G1 --focus-conv : replace YOLOv5 Focus (6 Slice + Concat + Conv3x3 s1 on 12 ch) with one
                  equivalent Conv6x6 s2 p2 on the 3-ch input. Exact: W6[o,c,2ky+dy,2kx+dx] = W[o,g*3+c,ky,kx],
                  g over Concat order (dy,dx) = (0,0),(1,0),(0,1),(1,1).
G2 --sigmoid    : append Sigmoid to every raw head so outputs live in [0,1] (YOLOv5 decode applies
                  sigmoid to all channels). Writes "sigmoid_in_graph": true into the meta copy.

python phase6/tools/adapt_onnx.py --inp weights/qcs6490_bee/best27_bee_raw_heads_640.onnx \
    --meta weights/qcs6490_bee/best27_bee_raw_heads_640_meta.json --out phase6/onnx/g12.onnx --focus-conv --sigmoid
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh

FOCUS_ORDER = [(0, 0), (1, 0), (0, 1), (1, 1)]  # verified against Slice params of best27 ONNX


def const_value(model, name):
    for n in model.graph.node:
        if n.op_type == "Constant" and n.output[0] == name:
            return nh.to_array(n.attribute[0].t)
    for i in model.graph.initializer:
        if i.name == name:
            return nh.to_array(i)
    raise KeyError(name)


def check_focus_slices(model, slices):
    # each Focus branch is Slice(axis2) -> Slice(axis3), start in {0,1}, step 2
    by_out = {n.output[0]: n for n in slices}
    concat = next(n for n in model.graph.node if n.name == "/layers.0/Concat")
    for g, src in enumerate(concat.input):
        s3 = by_out[src]
        s2 = by_out[s3.input[0]]
        assert s2.input[0] == "images", s2.name
        ax2, st2, step2 = (int(const_value(model, s2.input[k])[0]) for k in (3, 1, 4))
        ax3, st3, step3 = (int(const_value(model, s3.input[k])[0]) for k in (3, 1, 4))
        assert (ax2, ax3, step2, step3) == (2, 3, 2, 2), (s2.name, s3.name)
        assert (st2, st3) == FOCUS_ORDER[g], (g, st2, st3)


def focus_to_conv(model):
    g = model.graph
    slices = [n for n in g.node if n.name.startswith("/layers.0/Slice")]
    concat = next(n for n in g.node if n.name == "/layers.0/Concat")
    conv = next(n for n in g.node if n.op_type == "Conv" and n.input[0] == concat.output[0])
    check_focus_slices(model, slices)
    attrs = {a.name: helper.get_attribute_value(a) for a in conv.attribute}
    assert list(attrs["kernel_shape"]) == [3, 3] and list(attrs["strides"]) == [1, 1]
    assert list(attrs["pads"]) == [1, 1, 1, 1] and attrs.get("group", 1) == 1

    w_init = next(i for i in g.initializer if i.name == conv.input[1])
    w = nh.to_array(w_init)  # [O, 12, 3, 3]
    o, cin12, _, _ = w.shape
    assert cin12 == 12
    w6 = np.zeros((o, 3, 6, 6), dtype=w.dtype)
    for gi, (dy, dx) in enumerate(FOCUS_ORDER):
        for ky in range(3):
            for kx in range(3):
                w6[:, :, 2 * ky + dy, 2 * kx + dx] = w[:, gi * 3:(gi + 1) * 3, ky, kx]
    new_w = nh.from_array(w6, conv.input[1] + "_focus6x6")
    g.initializer.append(new_w)

    new_conv = helper.make_node(
        "Conv", ["images", new_w.name, conv.input[2]], list(conv.output), name="/layers.0/conv/conv/Conv_s2d",
        kernel_shape=[6, 6], strides=[2, 2], pads=[2, 2, 2, 2], dilations=[1, 1], group=1)
    drop = {n.name for n in slices} | {concat.name, conv.name}
    nodes = [n for n in g.node if n.name not in drop]
    idx = next(i for i, n in enumerate(nodes) if conv.output[0] in n.input)
    nodes.insert(idx, new_conv)
    del g.node[:]
    g.node.extend(nodes)
    g.initializer.remove(w_init)
    prune_dead(model)


def prune_dead(model):
    g = model.graph
    while True:
        used = {i for n in g.node for i in n.input} | {o.name for o in g.output}
        dead = [n for n in g.node if not any(o in used for o in n.output)]
        if not dead:
            break
        for n in dead:
            g.node.remove(n)
    used = {i for n in g.node for i in n.input}
    for init in [i for i in g.initializer if i.name not in used]:
        g.initializer.remove(init)


def add_sigmoid(model):
    g = model.graph
    for out in g.output:
        prod = next(n for n in g.node if out.name in n.output)
        logits = out.name + "_logits"
        prod.output[list(prod.output).index(out.name)] = logits
        g.node.append(helper.make_node("Sigmoid", [logits], [out.name], name=f"/{out.name}/Sigmoid"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inp", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--focus-conv", action="store_true")
    p.add_argument("--sigmoid", action="store_true")
    a = p.parse_args()

    model = onnx.load(a.inp)
    if a.focus_conv:
        focus_to_conv(model)
    if a.sigmoid:
        add_sigmoid(model)
    onnx.checker.check_model(model)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))

    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    meta["source_onnx"] = str(a.inp)
    meta["adaptations"] = [k for k, v in (("focus_conv6x6_s2", a.focus_conv), ("sigmoid_heads", a.sigmoid)) if v]
    meta["sigmoid_in_graph"] = bool(a.sigmoid)
    out.with_name(out.stem + "_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    from collections import Counter
    print(out, dict(Counter(n.op_type for n in model.graph.node)))


if __name__ == "__main__":
    main()
