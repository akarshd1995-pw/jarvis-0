"""The UI element detector (~1.3M parameters), trained from scratch.

A small encoder-decoder over the colour image (colour matters: blue links, red errors, filled buttons). The
encoder goes down to 1/32 so a cell can see a whole dialog; the decoder comes back up to 1/4 with skip
connections, where three heads predict per class where element centres are, each element's size and the
centre's offset (see jarvis/screen/boxes.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jarvis.screen.boxes import CLASSES, STRIDE


def cbr(cin: int, cout: int, k: int = 3, s: int = 1, d: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UIDetector(nn.Module):
    STRIDE = STRIDE

    def __init__(self, w: int = 24, n_classes: int = len(CLASSES)):
        super().__init__()
        self.e1 = nn.Sequential(cbr(3, w, s=2), cbr(w, w))                           # 1/2
        self.e2 = nn.Sequential(cbr(w, 2 * w, s=2), cbr(2 * w, 2 * w))                # 1/4
        self.e3 = nn.Sequential(cbr(2 * w, 3 * w, s=2), cbr(3 * w, 3 * w))            # 1/8
        self.e4 = nn.Sequential(cbr(3 * w, 4 * w, s=2), cbr(4 * w, 4 * w, d=2))       # 1/16
        self.e5 = nn.Sequential(cbr(4 * w, 6 * w, s=2), cbr(6 * w, 6 * w, d=2), cbr(6 * w, 6 * w, d=4))   # 1/32
        self.d4 = cbr(6 * w + 4 * w, 4 * w)
        self.d3 = cbr(4 * w + 3 * w, 3 * w)
        self.d2 = cbr(3 * w + 2 * w, 3 * w)
        self.heat = nn.Sequential(cbr(3 * w, 2 * w), nn.Conv2d(2 * w, n_classes, 1))
        self.box = nn.Sequential(cbr(3 * w, 2 * w), nn.Conv2d(2 * w, 4, 1))
        nn.init.constant_(self.heat[-1].bias, -2.19)                                  # start unsure: p = 0.1

    def forward(self, x: torch.Tensor):
        """x: (N,3,H,W) in 0..1, H and W multiples of 32 -> heat logits (N,C,H/4,W/4), wh (N,2,..), off (N,2,..)."""
        x = x - 0.5
        f1 = self.e1(x)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        f4 = self.e4(f3)
        f5 = self.e5(f4)
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="nearest")      # noqa: E731
        u4 = self.d4(torch.cat([up(f5, f4), f4], 1))
        u3 = self.d3(torch.cat([up(u4, f3), f3], 1))
        u2 = self.d2(torch.cat([up(u3, f2), f2], 1))
        b = self.box(u2)
        return self.heat(u2), b[:, :2], torch.sigmoid(b[:, 2:])


def losses(out, heat_t, wh_t, off_t, mask):
    """CenterNet-style focal loss on the heat map; L1 on size and offset at the centres."""
    heat, wh, off = out
    p = torch.sigmoid(heat.float()).clamp(1e-4, 1 - 1e-4)
    pos = heat_t.eq(1).float()
    neg = 1 - pos
    pos_l = (torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_l = (torch.log(1 - p) * p ** 2 * (1 - heat_t) ** 4 * neg).sum()
    n = pos.sum().clamp(min=1)
    focal = -(pos_l + neg_l) / n
    m = mask.unsqueeze(1)
    nm = mask.sum().clamp(min=1)
    size = (F.l1_loss(wh.float() * m, wh_t * m, reduction="sum")) / nm
    offset = (F.l1_loss(off.float() * m, off_t * m, reduction="sum")) / nm
    return focal + 0.5 * size + offset, {"heat": focal.item(), "size": size.item(), "off": offset.item()}
