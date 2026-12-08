"""DBNetRepLK: MobileNetV3-Large + RepLKFPN + Deep Supervision DBHead.

Upgrades DBNetMobileV3 with reparameterizable 7x7 depthwise convolutions
(`RepLKBlock`) for wider horizontal receptive fields on Bangla text lines,
plus auxiliary P2/P3/P4 supervision heads during training (stripped on export).
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


class RepLKConv(nn.Module):
    """Reparameterizable 7x7 + 3x3 + identity depthwise convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.fused_conv: nn.Conv2d | None = None

        self.dw_7x7 = nn.Conv2d(
            channels, channels, kernel_size=7, padding=3, groups=channels, bias=False
        )
        self.bn_7x7 = nn.BatchNorm2d(channels)

        self.dw_3x3 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.bn_3x3 = nn.BatchNorm2d(channels)

        self.bn_id = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_conv is not None:
            return self.fused_conv(x)
        return self.bn_7x7(self.dw_7x7(x)) + self.bn_3x3(self.dw_3x3(x)) + self.bn_id(x)

    @staticmethod
    def _fuse_bn(conv_weight: torch.Tensor, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight / std
        fused_w = conv_weight * scale.reshape(-1, 1, 1, 1)
        fused_b = bn.bias - bn.running_mean * scale
        return fused_w, fused_b

    @torch.no_grad()
    def fuse_reparam(self) -> None:
        """Fuse 7x7, 3x3, and identity branches into a single 7x7 depthwise conv."""
        if self.fused_conv is not None:
            return
        w7, b7 = self._fuse_bn(self.dw_7x7.weight, self.bn_7x7)
        w3, b3 = self._fuse_bn(self.dw_3x3.weight, self.bn_3x3)
        w3_pad = F.pad(w3, [2, 2, 2, 2])

        id_w = torch.zeros_like(w7)
        id_w[:, 0, 3, 3] = 1.0
        wi, bi = self._fuse_bn(id_w, self.bn_id)

        fused = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=7,
            padding=3,
            groups=self.channels,
            bias=True,
        ).to(w7.device, dtype=w7.dtype)
        fused.weight.copy_(w7 + w3_pad + wi)
        fused.bias.copy_(b7 + b3 + bi)
        self.fused_conv = fused

        del self.dw_7x7, self.bn_7x7, self.dw_3x3, self.bn_3x3, self.bn_id


class RepLKBlock(nn.Module):
    """RepLKConv + 1x1 projection."""

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.dw = RepLKConv(in_c)
        self.pw = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class DBNetRepLK(nn.Module):
    """DBNet with MobileNetV3-Large backbone, RepLKFPN neck, and auxiliary deep supervision."""

    def __init__(self, inner_c: int = 96, pretrained_backbone: bool = True, deep_supervision: bool = True):
        super().__init__()
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
        backbone = mobilenet_v3_large(weights=weights).features
        self.s1 = nn.Sequential(*backbone[:4])    # stride 4, 24ch
        self.s2 = nn.Sequential(*backbone[4:7])   # stride 8, 40ch
        self.s3 = nn.Sequential(*backbone[7:13])  # stride 16, 112ch
        self.s4 = nn.Sequential(*backbone[13:])   # stride 32, 960ch

        self.in2 = nn.Conv2d(24, inner_c, 1, bias=False)
        self.in3 = nn.Conv2d(40, inner_c, 1, bias=False)
        self.in4 = nn.Conv2d(112, inner_c, 1, bias=False)
        self.in5 = nn.Conv2d(960, inner_c, 1, bias=False)

        branch_c = inner_c // 4
        self.out2 = RepLKBlock(inner_c, branch_c)
        self.out3 = RepLKBlock(inner_c, branch_c)
        self.out4 = RepLKBlock(inner_c, branch_c)
        self.out5 = RepLKBlock(inner_c, branch_c)

        self.head = nn.Sequential(
            nn.Conv2d(inner_c, branch_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(branch_c, branch_c, 2, stride=2, bias=False),
            nn.BatchNorm2d(branch_c),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(branch_c, 1, 2, stride=2),
            nn.Sigmoid(),
        )

        self.aux_heads: nn.ModuleList | None = (
            nn.ModuleList(
                [
                    nn.Sequential(nn.Conv2d(branch_c, 1, 1), nn.Sigmoid())
                    for _ in range(3)  # P2 (4x), P3 (8x), P4 (16x)
                ]
            )
            if deep_supervision
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        c2 = self.s1(x)
        c3 = self.s2(c2)
        c4 = self.s3(c3)
        c5 = self.s4(c4)

        p5 = self.in5(c5)
        p4 = self.in4(c4) + F.interpolate(p5, scale_factor=2.0, mode="bilinear", align_corners=False)
        p3 = self.in3(c3) + F.interpolate(p4, scale_factor=2.0, mode="bilinear", align_corners=False)
        p2 = self.in2(c2) + F.interpolate(p3, scale_factor=2.0, mode="bilinear", align_corners=False)

        b2 = self.out2(p2)
        b3 = self.out3(p3)
        b4 = self.out4(p4)
        b5 = self.out5(p5)

        f5 = F.interpolate(b5, scale_factor=8.0, mode="bilinear", align_corners=False)
        f4 = F.interpolate(b4, scale_factor=4.0, mode="bilinear", align_corners=False)
        f3 = F.interpolate(b3, scale_factor=2.0, mode="bilinear", align_corners=False)
        fuse = torch.cat([f5, f4, f3, b2], dim=1)
        prob_map = self.head(fuse)

        if return_aux and self.aux_heads is not None:
            h, w = x.shape[2], x.shape[3]
            aux_maps = [
                F.interpolate(head(feat), size=(h, w), mode="bilinear", align_corners=False)
                for head, feat in zip(self.aux_heads, (b2, b3, b4))
            ]
            return prob_map, aux_maps
        return prob_map

    def prepare_for_export(self) -> DBNetRepLK:
        """Return a deep-copied eval model with fused RepLKConv and stripped aux heads."""
        exported = copy.deepcopy(self).cpu().eval()
        for mod in exported.modules():
            if isinstance(mod, RepLKConv):
                mod.fuse_reparam()
        exported.aux_heads = None
        return exported
