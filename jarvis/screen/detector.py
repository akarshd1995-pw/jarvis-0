"""The UI element detector at run time: ONNX on the CPU, no PyTorch.

    det = Detector.load(checkpoints)          # None until train_screen.bat has trained one that passed its grade
    for cls, score, box in det.detect(rgb):   # rgb: H x W x 3 uint8 screenshot
        ...
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

import numpy as np

from .boxes import CLASSES, STRIDE, decode

log = logging.getLogger(__name__)
MAX_SIDE = 1280            # screenshots are scaled down to this before detecting (buttons stay ~20 px high)


def prepare(rgb: np.ndarray, max_side: int = MAX_SIDE) -> tuple[np.ndarray, float]:
    """(1,3,H,W) float32 in 0..1 padded to multiples of 32, and the factor back to the screenshot's pixels."""
    from PIL import Image
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        rgb = np.asarray(Image.fromarray(rgb).resize((max(32, int(w * s)), max(32, int(h * s))), Image.BILINEAR))
    hh, ww = rgb.shape[:2]
    ph, pw = (-hh) % 32, (-ww) % 32
    x = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge").astype(np.float32) / 255.0
    return x.transpose(2, 0, 1)[None], (w / ww)


class Detector:
    def __init__(self, sess, meta: dict):
        self.sess, self.meta = sess, meta
        self.classes = meta.get("classes", CLASSES)
        self.thr = float(meta.get("threshold", 0.35))

    @classmethod
    def load(cls, folder: Path, require_ready: bool = True) -> "Detector | None":
        folder = Path(folder)
        meta_p, onnx_p = folder / "screen.json", folder / "screen_detector.onnx"
        if not (meta_p.exists() and onnx_p.exists()):
            return None
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if require_ready and not meta.get("ready"):
            return None
        from ..onnxutil import session
        return cls(session(onnx_p, threads=2, int8=False, name="UI element detector"), meta)

    def detect(self, rgb: np.ndarray, thr: float | None = None) -> list[tuple[str, float, tuple]]:
        x, scale = prepare(rgb, int(self.meta.get("max_side", MAX_SIDE)))
        heat, wh, off = self.sess.run(["heat", "wh", "off"], {"image": x})
        h, w = rgb.shape[:2]
        found = decode(heat[0], wh[0], off[0], self.thr if thr is None else thr, scale, self.classes, STRIDE)
        return [(c, s, (max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3]))) for c, s, b in found]


_DET: dict = {}
_LOCK = threading.Lock()


def get_detector(folder: Path) -> Detector | None:
    key = str(folder)
    with _LOCK:
        if key not in _DET:
            try:
                _DET[key] = Detector.load(folder)
            except Exception as e:
                log.warning("couldn't load the UI element detector: %s", e)
                _DET[key] = None
        return _DET[key]
