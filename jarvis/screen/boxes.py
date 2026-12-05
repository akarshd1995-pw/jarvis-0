"""Box maths shared by the detector's trainer and its runtime (NumPy only, no PyTorch).

The detector predicts, on a grid 4x coarser than the image: per class, how likely each cell is the centre of an
element (a heat map), and for each cell the element's width and height (log, in cells) and the centre's offset
inside the cell. decode() turns that back into boxes.
"""
from __future__ import annotations

import math

import numpy as np

STRIDE = 4
CLASSES = ["button", "input", "checkbox", "toggle", "link", "tab", "dropdown", "menu_item", "dialog", "alert",
           "icon_close", "icon_minimize", "icon_maximize", "icon_search", "icon_menu", "icon_back", "icon_more",
           "icon_settings", "icon_plus", "icon_refresh"]


def targets(items: list[dict], H: int, W: int, classes: list[str] = CLASSES, stride: int = STRIDE):
    """Training targets: heat (C, h, w) with an elliptical bump at each centre; wh (2, h, w); off (2, h, w);
    mask (h, w) = 1 where a centre is."""
    h, w = H // stride, W // stride
    heat = np.zeros((len(classes), h, w), np.float32)
    wh = np.zeros((2, h, w), np.float32)
    off = np.zeros((2, h, w), np.float32)
    mask = np.zeros((h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    for it in items:
        if it["cls"] not in classes:
            continue
        k = classes.index(it["cls"])
        x0, y0, x1, y1 = it["box"]
        bw, bh = (x1 - x0) / stride, (y1 - y0) / stride
        if bw < 0.5 or bh < 0.5:
            continue
        cx, cy = (x0 + x1) / 2 / stride, (y0 + y1) / 2 / stride
        ix, iy = min(w - 1, int(cx)), min(h - 1, int(cy))
        sx, sy = max(0.6, bw / 6), max(0.6, bh / 6)
        g = np.exp(-((xs - ix) ** 2 / (2 * sx * sx) + (ys - iy) ** 2 / (2 * sy * sy)))
        np.maximum(heat[k], g, out=heat[k])
        heat[k, iy, ix] = 1.0
        wh[:, iy, ix] = (math.log(bw), math.log(bh))
        off[:, iy, ix] = (cx - ix, cy - iy)
        mask[iy, ix] = 1.0
    return heat, wh, off, mask


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def peaks(heat: np.ndarray) -> np.ndarray:
    """True where a cell is the largest in its 3x3 neighbourhood (per class)."""
    p = np.pad(heat, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    m = heat.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            np.maximum(m, p[:, dy:dy + heat.shape[1], dx:dx + heat.shape[2]], out=m)
    return heat >= m


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def decode(heat_logits: np.ndarray, wh: np.ndarray, off: np.ndarray, thr: float = 0.3, scale: float = 1.0,
           classes: list[str] = CLASSES, stride: int = STRIDE, top: int = 300) -> list[tuple[str, float, tuple]]:
    """Model outputs for one image (C,h,w), (2,h,w), (2,h,w) -> [(class, score, (x0, y0, x1, y1))] in the
    original image's pixels (scale = original / model input). Overlapping boxes of different classes: the surer
    one stays, except a dialog, which holds other elements."""
    heat = _sigmoid(heat_logits.astype(np.float32))
    keep = peaks(heat) & (heat > thr)
    ks, ys, xs = np.nonzero(keep)
    scores = heat[ks, ys, xs]
    order = np.argsort(-scores)[:top]
    out = []
    for i in order:
        k, y, x, s = int(ks[i]), int(ys[i]), int(xs[i]), float(scores[i])
        bw, bh = math.exp(float(wh[0, y, x])), math.exp(float(wh[1, y, x]))
        cx, cy = x + float(off[0, y, x]), y + float(off[1, y, x])
        box = ((cx - bw / 2) * stride * scale, (cy - bh / 2) * stride * scale,
               (cx + bw / 2) * stride * scale, (cy + bh / 2) * stride * scale)
        out.append((classes[k], s, tuple(round(v, 1) for v in box)))
    kept: list[tuple[str, float, tuple]] = []
    for c, s, b in out:                                   # sorted surest first
        if any(c != "dialog" and k[0] != "dialog" and iou(b, k[2]) > 0.6 for k in kept):
            continue
        if any(c == k[0] and iou(b, k[2]) > 0.5 for k in kept):
            continue
        kept.append((c, s, b))
    return kept


def match(pred: list[tuple[str, float, tuple]], gold: list[dict], at: float = 0.5) -> dict[str, list[int]]:
    """Per class: [true positives, predictions, gold boxes] (a prediction counts once, same class, IoU >= at)."""
    stats: dict[str, list[int]] = {}
    used = set()
    for c, _s, b in pred:
        st = stats.setdefault(c, [0, 0, 0])
        st[1] += 1
        best, bi = 0.0, None
        for j, g in enumerate(gold):
            if j in used or g["cls"] != c:
                continue
            v = iou(b, g["box"])
            if v > best:
                best, bi = v, j
        if bi is not None and best >= at:
            used.add(bi)
            st[0] += 1
    for g in gold:
        stats.setdefault(g["cls"], [0, 0, 0])[2] += 1
    return stats
