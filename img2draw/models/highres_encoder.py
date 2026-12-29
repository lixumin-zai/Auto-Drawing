"""High-Resolution Local Ink Feature Encoder (V3 Stride-2 FPN + CoordConv) for 2px-exact box grounding,
12x12 2D RoI Cross-Attention, and in-loop `grid_sample` visual snapping inside Flow Matching.

Backbone-agnostic: stays identical regardless of whether the VLM skeleton is Qwen3.5, Qwen2.5-VL, or PaddleOCR-VL!
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8 if (ch % 8 == 0 and ch >= 8) else (4 if ch % 4 == 0 else 1)
    return nn.GroupNorm(groups, ch)


class _ResConvBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            _gn(ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False),
            _gn(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class HighResInkEncoder(nn.Module):
    """V3 Stride-2 FPN CoordConv multi-scale CNN encoder `(B, C_in, H, W) -> (B, out_dim, H/2, W/2)`.

    Fuses fine 2px ink edges (`s2`), mid-scale stroke structure (`s4`), and wide glyph context (`s8`)
    top-down back to `stride=2` (`64 x 320` for `128 x 640` input), enriched with explicit `(x, y)`
    CoordConv channels so both `HighResBoxCrossAttn` and `StrokeFlowMatchingDiT` see sharp 2px stroke details!
    """

    def __init__(self, in_channels: int = 3, out_dim: int = 128) -> None:
        super().__init__()
        mid = max(32, out_dim // 2)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(mid),
            nn.SiLU(inplace=True),
            _ResConvBlock(mid),
            _ResConvBlock(mid),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(mid, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(out_dim),
            nn.SiLU(inplace=True),
            _ResConvBlock(out_dim),
            _ResConvBlock(out_dim),
        )
        self.context = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(out_dim),
            nn.SiLU(inplace=True),
            _ResConvBlock(out_dim),
            _ResConvBlock(out_dim),
        )
        self.lat4 = _ResConvBlock(out_dim)
        # Top-down fuse to stride=2: s2 (mid) + up(p4) (out_dim) + 2 CoordConv channels (x_norm, y_norm)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid + out_dim + 2, out_dim, kernel_size=1, bias=False),
            _gn(out_dim),
            nn.SiLU(inplace=True),
            _ResConvBlock(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s2 = self.stem(x)       # (B, mid, H/2, W/2)
        s4 = self.stage2(s2)    # (B, out_dim, H/4, W/4)
        s8 = self.context(s4)   # (B, out_dim, H/8, W/8)

        p4 = self.lat4(s4 + F.interpolate(s8, size=s4.shape[-2:], mode="bilinear", align_corners=False))
        p4_up = F.interpolate(p4, size=s2.shape[-2:], mode="bilinear", align_corners=False)

        B, _, Hf, Wf = s2.shape
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, Hf, device=s2.device, dtype=s2.dtype),
            torch.linspace(0.0, 1.0, Wf, device=s2.device, dtype=s2.dtype),
            indexing="ij",
        )
        coords = torch.stack([xx, yy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
        return self.fuse(torch.cat([s2, p4_up, coords], dim=1))
