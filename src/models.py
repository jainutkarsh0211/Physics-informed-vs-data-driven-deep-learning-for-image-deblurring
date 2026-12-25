"""Compact residual U-Net shared by Model A and Model B.

Both models are *blind*: the only input is y. The PSF enters Model B through the
training loss, never through the network input, so A and B have identical
architecture, parameter count and inference cost.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net without normalisation layers, predicting the correction x_hat - y.

    `shuffle` > 1 rearranges the input into shuffle^2 sub-images (pixel
    unshuffle, as in ESPCN/FFDNet). No information is lost, the receptive field
    doubles and the most expensive full-resolution layers disappear.

    Batch normalisation is omitted because it mixes statistics of images with
    different blur and noise levels, which is known to hurt restoration.
    """

    def __init__(self, widths: Sequence[int] = (48, 96, 192), residual: bool = True, shuffle: int = 2):
        super().__init__()
        self.residual, self.shuffle = residual, shuffle
        self.factor = shuffle * 2 ** (len(widths) - 1)
        c = shuffle**2
        self.stem = _block(c, widths[0])
        self.down = nn.ModuleList(nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths[:-1], widths[1:]))
        self.enc = nn.ModuleList(_block(b, b) for b in widths[1:])
        rev = list(widths[::-1])
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2) for a, b in zip(rev[:-1], rev[1:]))
        self.dec = nn.ModuleList(_block(2 * b, b) for b in rev[1:])
        self.head = nn.Conv2d(widths[0], c, 3, padding=1)
        nn.init.zeros_(self.head.weight)  # start from the identity mapping
        nn.init.zeros_(self.head.bias)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        h, w = y.shape[-2:]
        ph, pw = -h % self.factor, -w % self.factor
        inp = F.pad(y, (0, pw, 0, ph), mode="replicate") if ph or pw else y
        z = self.stem(F.pixel_unshuffle(inp, self.shuffle))
        skips = []
        for down, enc in zip(self.down, self.enc):
            skips.append(z)
            z = enc(down(z))
        for up, dec in zip(self.up, self.dec):
            z = dec(torch.cat([up(z), skips.pop()], dim=1))
        out = F.pixel_shuffle(self.head(z), self.shuffle)[..., :h, :w]
        return y + out if self.residual else out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
