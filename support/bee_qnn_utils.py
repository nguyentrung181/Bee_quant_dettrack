import json
import math
import re
from pathlib import Path

import cv2
import numpy as np


def sigmoid(x):
    x = np.clip(x, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-x))


def load_meta(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def output_hwc_shapes(meta):
    shapes = {}
    for name, shape in zip(meta["output_names"], meta["output_shapes"]):
        if len(shape) != 4:
            raise ValueError(f"Unsupported output shape for {name}: {shape}")
        _, c, h, w = shape
        shapes[name] = (int(h), int(w), int(c))
    return shapes


def letterbox_bgr_to_rgb_float(frame_bgr, size=640, color=114):
    h0, w0 = frame_bgr.shape[:2]
    r = min(size / h0, size / w0)
    new_w, new_h = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (size - new_w) / 2, (size - new_h) / 2

    if (new_w, new_h) != (w0, h0):
        frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        frame_bgr,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(color, color, color),
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    meta = {
        "orig_w": int(w0),
        "orig_h": int(h0),
        "ratio": float(r),
        "pad_w": float(dw),
        "pad_h": float(dh),
    }
    return arr, meta


def parse_scale_offsets(cpp_path):
    text = Path(cpp_path).read_text(encoding="utf-8", errors="ignore")
    encodings = {}
    for name in re.findall(r'\.name=\s*"(output_[^"]+)"', text):
        if name in encodings:
            continue
        m = re.search(
            rf'\.name=\s*"{re.escape(name)}".*?scaleOffsetEncoding=\s*'
            r'\{\.scale=\s*([0-9eE+\-.]+)f,\s*\.offset=\s*(-?\d+)\}',
            text,
            flags=re.S,
        )
        if m:
            encodings[name] = (float(m.group(1)), int(m.group(2)))
    return encodings


def parse_tensor_scale_offset(cpp_path, tensor_name):
    text = Path(cpp_path).read_text(encoding="utf-8", errors="ignore")
    m = re.search(
        rf'\.name=\s*"{re.escape(tensor_name)}".*?scaleOffsetEncoding=\s*'
        r'\{\.scale=\s*([0-9eE+\-.]+)f,\s*\.offset=\s*(-?\d+)\}',
        text,
        flags=re.S,
    )
    if not m:
        raise ValueError(f"Could not find QNN scale/offset for tensor {tensor_name} in {cpp_path}")
    return float(m.group(1)), int(m.group(2))


def read_qnn_output(path, shape_hwc, scale=None, offset=0):
    path = Path(path)
    expected = math.prod(shape_hwc)
    byte_size = path.stat().st_size
    if byte_size == expected:
        arr = np.fromfile(path, dtype=np.uint8).astype(np.float32)
        if scale is None:
            raise ValueError(f"{path} is uint8 but no QNN scale/offset was provided")
        arr = (arr + offset) * scale
    elif byte_size == expected * 4:
        arr = np.fromfile(path, dtype=np.float32)
    else:
        raise ValueError(f"{path} is {byte_size} bytes, expected {expected} or {expected * 4}")
    return arr.reshape(shape_hwc).astype(np.float32)


def decode_head(raw_hwc, anchors, stride, conf_thres, apply_sigmoid=True):
    """apply_sigmoid=False when the graph already ends in Sigmoid (meta "sigmoid_in_graph")."""
    h, w, channels = raw_hwc.shape
    anchors = np.asarray(anchors, dtype=np.float32)
    na = len(anchors)
    no = channels // na
    pred = raw_hwc.reshape(h, w, na, no)
    act = sigmoid if apply_sigmoid else (lambda v: v)

    box = act(pred[..., 0:4])
    obj = act(pred[..., 4])
    cls = act(pred[..., 5:])

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    grid = np.stack((xx, yy), axis=-1)[:, :, None, :]
    anchors_px = anchors[None, None, :, :] * float(stride)

    xy = (box[..., 0:2] * 2.0 - 0.5 + grid) * float(stride)
    wh = (box[..., 2:4] * 2.0) ** 2 * anchors_px
    xyxy = np.concatenate((xy - wh / 2.0, xy + wh / 2.0), axis=-1)

    if cls.shape[-1] == 0:
        scores = obj[..., None]
    else:
        scores = obj[..., None] * cls
    cls_ids = np.argmax(scores, axis=-1)
    conf = np.max(scores, axis=-1)
    keep = conf >= conf_thres
    if not np.any(keep):
        return np.empty((0, 6), dtype=np.float32)
    return np.concatenate(
        (xyxy[keep], conf[keep, None], cls_ids[keep, None].astype(np.float32)),
        axis=1,
    ).astype(np.float32)


def box_iou_one_to_many(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = np.maximum(0, box[2] - box[0]) * np.maximum(0, box[3] - box[1])
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-6)


def nms(dets, iou_thres=0.5, max_det=1000):
    if len(dets) == 0:
        return dets
    out = []
    for cls_id in np.unique(dets[:, 5]):
        cls_dets = dets[dets[:, 5] == cls_id]
        cls_dets = cls_dets[np.argsort(-cls_dets[:, 4])]
        while len(cls_dets) and len(out) < max_det:
            best = cls_dets[0]
            out.append(best)
            if len(cls_dets) == 1:
                break
            keep = box_iou_one_to_many(best[:4], cls_dets[1:, :4]) <= iou_thres
            cls_dets = cls_dets[1:][keep]
    return np.stack(out).astype(np.float32) if out else np.empty((0, 6), dtype=np.float32)


def scale_boxes_back(dets, shape_meta):
    if len(dets) == 0:
        return dets
    out = dets.copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - shape_meta["pad_w"]) / shape_meta["ratio"]
    out[:, [1, 3]] = (out[:, [1, 3]] - shape_meta["pad_h"]) / shape_meta["ratio"]
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, shape_meta["orig_w"])
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, shape_meta["orig_h"])
    return out


def read_shapes(path):
    mapping = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        idx, stem, ow, oh, ratio, pad_w, pad_h = line.split("\t")
        mapping[int(idx)] = {
            "stem": stem,
            "orig_w": int(ow),
            "orig_h": int(oh),
            "ratio": float(ratio),
            "pad_w": float(pad_w),
            "pad_h": float(pad_h),
        }
    return mapping


def decode_qnn_result(result_dir, meta, qnn_cpp, conf=0.5, iou=0.5, max_det=1000):
    shapes = output_hwc_shapes(meta)
    enc = parse_scale_offsets(qnn_cpp) if qnn_cpp else {}
    apply_sigmoid = not meta.get("sigmoid_in_graph", False)
    dets_all = []
    for i, name in enumerate(meta["output_names"]):
        scale, offset = enc.get(name, (None, 0))
        raw = read_qnn_output(Path(result_dir) / f"{name}.raw", shapes[name], scale, offset)
        dets_all.append(decode_head(raw, meta["anchors"][i], meta["strides"][i], conf, apply_sigmoid))
    dets = np.concatenate(dets_all, axis=0) if dets_all else np.empty((0, 6), dtype=np.float32)
    return nms(dets, iou, max_det)
