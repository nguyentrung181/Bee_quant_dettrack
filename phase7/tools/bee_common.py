"""Shared pieces for the bee AIMET PTQ / QAT flow (server: ~/sigM_ps/bee_qat).

Layout (ROOT = parent of tools/):
  yolov5/                vendored Ultralytics YOLOv5 (same as D:/Bee/yolov5)
  weights/best27.pt      FP32 bee detector
  data/video/<v>.mp4|txt eval videos + MOT GT (first 600 frames are annotated)
  data/calib_640/*.raw   the exact 200 calib frames used by phase 6 (float32 NHWC, frames >= 1200)
  data/train_set/{train,val,test}/{images,labels}   YOLO training set (dates 03-26/27, disjoint from eval videos)

Metrics reuse support/bee_qnn_utils.py (letterbox, decode, NMS, scale back) and
support/eval_bee_detection_mot.py (greedy match P/R/F1, AP), so sim numbers are on the
same scale as the device numbers in phase6/results.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "yolov5"))
sys.path.insert(0, str(TOOLS))

import bee_qnn_utils as bq  # noqa: E402
import eval_bee_detection_mot as ev  # noqa: E402

VIDEOS = ["2022-04-04-10-00", "2022-04-05-08-00", "2022-04-05-10-30", "2022-04-06-10-30", "2022-04-08-12-30"]
V2 = "2022-04-05-08-00"
OUTPUT_NAMES = ["output_s8", "output_s16", "output_s32"]


# ----------------------------------------------------------------------------- model
def load_yolov5(weights: Path | str = ROOT / "weights/best27.pt") -> nn.Module:
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath
    ckpt = torch.load(str(weights), map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    return model


def fuse_conv_bn(model: nn.Module) -> nn.Module:
    """Fold every Conv+BN of YOLOv5 into the conv (BN -> Identity), keeping the normal forward."""
    from utils.torch_utils import fuse_conv_and_bn

    n = 0
    for m in model.modules():
        if hasattr(m, "conv") and isinstance(getattr(m, "bn", None), nn.BatchNorm2d):
            m.conv = fuse_conv_and_bn(m.conv, m.bn)
            m.bn = nn.Identity()
            n += 1
    # C3/BottleneckCSP-style modules with a standalone BN over a concat are left as is (none in best27 C3 graph)
    return model


class BeeHeads(nn.Module):
    """YOLOv5 body + the three Detect convs; optional Sigmoid per head (G2: outputs in [0,1]).

    Output: tuple of 3 NCHW tensors [B, na*(5+nc), H, W] for strides 8/16/32.
    """

    def __init__(self, model: nn.Module, sigmoid: bool = True):
        super().__init__()
        self.layers = model.model
        self.save = list(model.save)
        self.detect = self.layers[-1]
        self.nl = int(self.detect.nl)
        self.sigmoid = sigmoid
        self.heads_act = nn.ModuleList([nn.Sigmoid() for _ in range(self.nl)]) if sigmoid else None

    def forward(self, x):
        saved = []
        for m in self.layers[:-1]:
            if m.f != -1:
                x = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
            x = m(x)
            saved.append(x if m.i in self.save else None)
        m = self.detect
        det_in = [x if j == -1 else saved[j] for j in m.f]
        outs = [m.m[i](det_in[i]) for i in range(self.nl)]
        if self.sigmoid:
            outs = [self.heads_act[i](o) for i, o in enumerate(outs)]
        return tuple(outs)


def build_float(weights=ROOT / "weights/best27.pt", sigmoid=True, device="cuda"):
    model = fuse_conv_bn(load_yolov5(weights))
    det = model.model[-1]
    meta = {
        "img_size": 640, "nc": int(det.nc), "no": int(det.no), "na": int(det.na),
        "strides": [float(s) for s in det.stride.tolist()],
        "anchors": det.anchors.detach().cpu().tolist(),  # in grid units (same as phase 6 meta)
        "output_names": OUTPUT_NAMES, "sigmoid_in_graph": bool(sigmoid),
    }
    wrapper = BeeHeads(model, sigmoid=sigmoid).to(device).eval()
    for p in wrapper.parameters():
        p.requires_grad_(False)
    return wrapper, model, meta


# ----------------------------------------------------------------------------- data
def letterbox_u8(frame_bgr, size=640):
    arr, meta = bq.letterbox_bgr_to_rgb_float(frame_bgr, size)
    return np.rint(arr * 255.0).astype(np.uint8), meta  # exact: arr = k/255


def video_frames(video: str, n: int = 600, size: int = 640, cache_dir: Path = ROOT / "work/cache"):
    """First n frames of a video, letterboxed, uint8 HWC RGB (cached as .npy)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp, mp = cache_dir / f"{video}_{size}_{n}.npy", cache_dir / f"{video}_{size}_{n}_meta.json"
    if cp.is_file() and mp.is_file():
        return np.load(cp, mmap_mode="r"), json.loads(mp.read_text())
    cap = cv2.VideoCapture(str(ROOT / "data/video" / f"{video}.mp4"))
    frames, metas = [], []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        a, m = letterbox_u8(f, size)
        frames.append(a)
        metas.append(m)
    cap.release()
    if len(frames) != n:
        raise RuntimeError(f"{video}: decoded {len(frames)}/{n} frames")
    arr = np.stack(frames)
    np.save(cp, arr)
    mp.write_text(json.dumps(metas))
    return arr, metas


def calib_arrays(count=200, size=640):
    """Phase-6 calib set (float32 NHWC raw) -> float32 NCHW tensors list (1,3,S,S)."""
    d = ROOT / "data/calib_640"
    files = sorted(d.glob("*.raw"))[:count]
    if not files:
        raise FileNotFoundError(d)
    return [torch.from_numpy(np.fromfile(f, np.float32).reshape(1, size, size, 3).transpose(0, 3, 1, 2).copy()) for f in files]


def to_tensor(u8_nhwc, device):
    t = torch.from_numpy(np.ascontiguousarray(u8_nhwc)).to(device)
    return t.permute(0, 3, 1, 2).float().div_(255.0)


def load_gt(video: str, frames: int = 600):
    lines = [l for l in (ROOT / "data/video" / f"{video}.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and int(float(l.split(",")[0])) <= frames]
    tmp = ROOT / "work/cache" / f"gt_{video}_{frames}f.txt"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ev.load_mot_boxes(tmp, is_gt=True, gt_class=1)


# ----------------------------------------------------------------------------- decode / metrics
def decode_batch(outs, meta, conf=0.5, iou=0.5, shape_metas=None):
    """outs: tuple of 3 tensors [B,C,H,W] -> list of dets (N,6) xyxy conf cls (orig coords if shape_metas)."""
    heads = [o.detach().float().cpu().numpy() for o in outs]
    apply_sig = not meta.get("sigmoid_in_graph", False)
    res = []
    for b in range(heads[0].shape[0]):
        parts = [bq.decode_head(h[b].transpose(1, 2, 0), meta["anchors"][i], meta["strides"][i], conf, apply_sig)
                 for i, h in enumerate(heads)]
        d = bq.nms(np.concatenate(parts, 0), iou, 1000)
        if shape_metas is not None:
            d = bq.scale_boxes_back(d, shape_metas[b])
        res.append(d)
    return res


def det_metrics(gt_by_frame, det_list, iou=0.5, first_frame=1):
    """det_list[i] = dets of frame first_frame+i. Same counting as eval_bee_detection_mot.py."""
    det_by_frame = defaultdict(list)
    for i, d in enumerate(det_list):
        for row in d:
            det_by_frame[first_frame + i].append((-1, np.asarray(row[:4], np.float32), float(row[4])))
    frames = sorted(set(gt_by_frame) | set(det_by_frame))
    tp = fp = fn = 0
    for f in frames:
        g = [x[1] for x in gt_by_frame.get(f, [])]
        d = [x[1] for x in det_by_frame.get(f, [])]
        m = ev.greedy_match(g, d, iou)
        tp, fp, fn = tp + m, fp + len(d) - m, fn + len(g) - m
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12),
            "ap": ev.average_precision(gt_by_frame, det_by_frame, iou), "tp": tp, "fp": fp, "fn": fn}


class SQNR:
    def __init__(self):
        self.s = 0.0
        self.e = 0.0

    def add(self, ref, got):
        ref = ref.detach().double()
        got = got.detach().double()
        self.s += float((ref * ref).sum())
        self.e += float(((ref - got) ** 2).sum())

    def db(self):
        return 10 * math.log10(self.s / self.e) if self.e > 0 else float("inf")


@torch.no_grad()
def eval_video(model, meta, video=V2, frames=600, batch=8, device="cuda", ref=None, conf=0.5):
    """Detection metrics of `model` on the first `frames` frames of `video` (+ head SQNR vs `ref`)."""
    arr, metas = video_frames(video, frames)
    gt = load_gt(video, frames)
    dets, sq = [], [SQNR() for _ in range(3)]
    model.eval()
    for s in range(0, frames, batch):
        x = to_tensor(arr[s:s + batch], device)
        outs = model(x)
        if ref is not None:
            r = ref(x)
            for k in range(3):
                sq[k].add(r[k], outs[k])
        dets += decode_batch(outs, meta, conf=conf, shape_metas=metas[s:s + batch])
    res = det_metrics(gt, dets, 0.5)
    res["iou03"] = det_metrics(gt, dets, 0.3)["f1"]
    if ref is not None:
        res["sqnr_db"] = [round(q.db(), 2) for q in sq]
    res.update({"video": video, "frames": frames})
    return res


# ----------------------------------------------------------------------------- YOLO image set (train/val)
def yolo_split(split: str):
    d = ROOT / "data/train_set" / split
    imgs = sorted((d / "images").glob("*.jpg"))
    return [(p, d / "labels" / (p.stem + ".txt")) for p in imgs]


def read_yolo_labels(path: Path, w0: int, h0: int):
    """YOLO normalized cxcywh -> xyxy pixels of the original image."""
    if not path.is_file():
        return np.zeros((0, 4), np.float32)
    rows = [list(map(float, l.split()))[1:5] for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32)
    a = np.asarray(rows, np.float32)
    cx, cy, w, h = a[:, 0] * w0, a[:, 1] * h0, a[:, 2] * w0, a[:, 3] * h0
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


class YoloImages(torch.utils.data.Dataset):
    """Letterboxed 640 RGB images + targets in YOLOv5 ComputeLoss format (img_idx, cls, cx, cy, w, h normalized to 640)."""

    def __init__(self, split: str, size=640, augment=False):
        self.items = yolo_split(split)
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, lp = self.items[i]
        f = cv2.imread(str(ip))
        h0, w0 = f.shape[:2]
        if self.augment and np.random.rand() < 0.5:
            f = f[:, ::-1].copy()
            flip = True
        else:
            flip = False
        a, m = letterbox_u8(f, self.size)
        boxes = read_yolo_labels(lp, w0, h0)
        if flip and len(boxes):
            boxes[:, [0, 2]] = w0 - boxes[:, [2, 0]]
        b = boxes * m["ratio"]
        b[:, [0, 2]] += m["pad_w"]
        b[:, [1, 3]] += m["pad_h"]
        t = np.zeros((len(b), 6), np.float32)
        if len(b):
            t[:, 2] = (b[:, 0] + b[:, 2]) / 2 / self.size
            t[:, 3] = (b[:, 1] + b[:, 3]) / 2 / self.size
            t[:, 4] = (b[:, 2] - b[:, 0]) / self.size
            t[:, 5] = (b[:, 3] - b[:, 1]) / self.size
        return torch.from_numpy(a), torch.from_numpy(t), boxes, m


def collate(batch):
    imgs, tg, boxes, metas = zip(*batch)
    t = []
    for k, x in enumerate(tg):
        if len(x):
            x = x.clone()
            x[:, 0] = k
            t.append(x)
    return torch.stack(imgs), (torch.cat(t) if t else torch.zeros((0, 6))), list(boxes), list(metas)


@torch.no_grad()
def eval_images(model, meta, split="val", batch=8, device="cuda", conf=0.5):
    """P/R/F1/AP@0.5 on a YOLO image split (original-image coords), same counting as the video eval."""
    ds = YoloImages(split)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2, collate_fn=collate)
    gt, dets = defaultdict(list), []
    k = 0
    model.eval()
    for imgs, _, boxes, metas in dl:
        outs = model(imgs.to(device).permute(0, 3, 1, 2).float().div_(255.0))
        dets += decode_batch(outs, meta, conf=conf, shape_metas=metas)
        for bx in boxes:
            k += 1
            gt[k] = [(-1, b, 1.0) for b in bx]
    res = det_metrics(gt, dets, 0.5)
    res.update({"split": split, "images": len(ds)})
    return res


def write_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
