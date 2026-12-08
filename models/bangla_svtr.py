"""BanglaSVTR: PPLCNetV4-style MetaFormer + LightSVTR + Dual-Head (CTC + NRTR).

Designed for Bangla + English + STEM line recognition at input height 48 px
(or 64 px) with 4x horizontal stride (`[B, W // 4, num_classes]`).
During training, an auxiliary NRTR attention decoder head sharpens feature
representations; during ONNX export (`prepare_for_export()`), `RepDWConv`
branches are algebraically fused and the NRTR head is stripped for zero extra
inference latency on Android.
"""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class RepDWConv(nn.Module):
    """Reparameterizable 3x3 + 1x1 + identity depthwise convolution."""

    def __init__(self, channels: int, stride: tuple[int, int] = (1, 1)):
        super().__init__()
        self.channels = channels
        self.stride = stride
        self.fused_conv: nn.Conv2d | None = None

        self.dw_3x3 = nn.Conv2d(
            channels, channels, kernel_size=3, stride=stride, padding=1, groups=channels, bias=False
        )
        self.bn_3x3 = nn.BatchNorm2d(channels)

        self.dw_1x1 = nn.Conv2d(
            channels, channels, kernel_size=1, stride=stride, padding=0, groups=channels, bias=False
        )
        self.bn_1x1 = nn.BatchNorm2d(channels)

        self.bn_id = nn.BatchNorm2d(channels) if stride == (1, 1) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_conv is not None:
            return self.fused_conv(x)
        out = self.bn_3x3(self.dw_3x3(x)) + self.bn_1x1(self.dw_1x1(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return out

    @staticmethod
    def _fuse_bn(conv_weight: torch.Tensor, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = bn.weight / std
        fused_w = conv_weight * scale.reshape(-1, 1, 1, 1)
        fused_b = bn.bias - bn.running_mean * scale
        return fused_w, fused_b

    @torch.no_grad()
    def fuse_reparam(self) -> None:
        """Fuse 3x3, 1x1, and identity branches into a single 3x3 depthwise conv."""
        if self.fused_conv is not None:
            return
        w3, b3 = self._fuse_bn(self.dw_3x3.weight, self.bn_3x3)
        w1, b1 = self._fuse_bn(self.dw_1x1.weight, self.bn_1x1)
        w1_pad = F.pad(w1, [1, 1, 1, 1])

        total_w = w3 + w1_pad
        total_b = b3 + b1

        if self.bn_id is not None:
            id_w = torch.zeros_like(total_w)
            id_w[:, 0, 1, 1] = 1.0
            wi, bi = self._fuse_bn(id_w, self.bn_id)
            total_w = total_w + wi
            total_b = total_b + bi

        fused = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            groups=self.channels,
            bias=True,
        ).to(total_w.device, dtype=total_w.dtype)
        fused.weight.copy_(total_w)
        fused.bias.copy_(total_b)
        self.fused_conv = fused

        # Free training branches so they are not exported to ONNX.
        del self.dw_3x3, self.bn_3x3, self.dw_1x1, self.bn_1x1
        if self.bn_id is not None:
            del self.bn_id
        self.bn_id = None


class MetaFormerBlock(nn.Module):
    """PPLCNetV4-style block: RepDWConv + pointwise projection + GELU ChannelMixer."""

    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int] = (1, 1), mlp_ratio: float = 2.0):
        super().__init__()
        self.token_mixer = RepDWConv(in_c, stride=stride)
        self.proj = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if (in_c != out_c or stride != (1, 1))
            else nn.Identity()
        )
        self.use_res = in_c == out_c and stride == (1, 1)

        hidden_c = int(out_c * mlp_ratio)
        self.channel_mixer = nn.Sequential(
            nn.Conv2d(out_c, hidden_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_c),
            nn.GELU(),
            nn.Conv2d(hidden_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(self.token_mixer(x))
        if self.use_res:
            y = y + x
        return y + self.channel_mixer(y)


class OnnxSafeAttentionBlock(nn.Module):
    """Pre-norm Transformer encoder layer with explicit QKV attention for dynamic-width ONNX."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        xn = self.norm1(x)
        q, k, v = self.qkv(xn).chunk(3, dim=-1)
        q = q.reshape(b, t, self.nhead, self.head_dim).transpose(1, 2)
        k = k.reshape(b, t, self.nhead, self.head_dim).transpose(1, 2)
        v = v.reshape(b, t, self.nhead, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, self.d_model)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.mlp(self.norm2(x))
        return x


class EncoderWithLightSVTR(nn.Module):
    """Local 1x7 depthwise mixing + lightweight Transformer self-attention layers."""

    def __init__(self, d_model: int = 384, nhead: int = 6, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=7, padding=3, groups=d_model, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [OnnxSafeAttentionBlock(d_model, nhead, d_model * 2, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        local = self.local_conv(x.transpose(1, 2)).transpose(1, 2)
        h = x + local
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


class AuxiliaryNRTRHead(nn.Module):
    """Training-only attention decoder head (stripped before ONNX export)."""

    def __init__(self, num_classes: int, d_model: int = 384, nhead: int = 6, num_layers: int = 2):
        super().__init__()
        # Extra tokens: pad=num_classes, sos=num_classes+1, eos=num_classes+2
        self.pad_id = num_classes
        self.sos_id = num_classes + 1
        self.eos_id = num_classes + 2
        self.vocab_size = num_classes + 3

        self.embed = nn.Embedding(self.vocab_size, d_model, padding_idx=self.pad_id)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, self.vocab_size)

    def forward(self, memory: torch.Tensor, tgt_tokens: torch.Tensor) -> torch.Tensor:
        # memory: [B, T, C], tgt_tokens: [B, L]
        l = tgt_tokens.size(1)
        causal_mask = torch.triu(
            torch.ones(l, l, device=tgt_tokens.device, dtype=torch.bool), diagonal=1
        )
        pad_mask = tgt_tokens.eq(self.pad_id)
        tgt_emb = self.embed(tgt_tokens)
        out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=pad_mask,
        )
        return self.fc(out)


class BanglaSVTR(nn.Module):
    """BanglaSVTR recognition model with optional auxiliary NRTR training head."""

    def __init__(
        self,
        num_classes: int,
        input_height: int = 48,
        d_model: int = 384,
        svtr_layers: int = 2,
        nhead: int = 6,
        use_nrtr: bool = True,
    ):
        super().__init__()
        if input_height not in (48, 64):
            raise ValueError(f"Unsupported input_height={input_height}; expected 48 or 64")
        self.input_height = input_height
        self.num_classes = num_classes
        self.d_model = d_model

        # Stem: H -> H/2, W -> W/2
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        # Stage 1: H/2 -> H/4, W/2 -> W/4 (total horizontal stride = 4x)
        # Stage 2: H/4 -> H/8, W/4 preserved
        # Stage 3: H/8 -> H/16, W/4 preserved (H=48 -> 3, H=64 -> 4)
        h_collapse = 3 if input_height == 48 else 4
        self.stages = nn.Sequential(
            MetaFormerBlock(64, 128, stride=(2, 2)),
            MetaFormerBlock(128, 128, stride=(1, 1)),
            MetaFormerBlock(128, 256, stride=(2, 1)),
            MetaFormerBlock(256, 256, stride=(1, 1)),
            MetaFormerBlock(256, d_model, stride=(2, 1)),
            MetaFormerBlock(d_model, d_model, stride=(1, 1)),
            nn.Conv2d(
                d_model,
                d_model,
                kernel_size=(h_collapse, 1),
                stride=(h_collapse, 1),
                groups=d_model,
                bias=False,
            ),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )

        self.neck = EncoderWithLightSVTR(d_model=d_model, nhead=nhead, num_layers=svtr_layers)
        self.ctc_head = nn.Linear(d_model, num_classes)
        self.nrtr_head: AuxiliaryNRTRHead | None = (
            AuxiliaryNRTRHead(num_classes=num_classes, d_model=d_model, nhead=nhead)
            if use_nrtr
            else None
        )

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stages(self.stem(x))  # [B, C, 1, W/4]
        seq = feat.squeeze(2).transpose(1, 2)  # [B, W/4, C]
        return self.neck(seq)

    def forward(
        self,
        x: torch.Tensor,
        nrtr_targets: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        seq = self.encode_features(x)
        ctc_logits = self.ctc_head(seq)
        if nrtr_targets is not None and self.nrtr_head is not None:
            nrtr_logits = self.nrtr_head(seq, nrtr_targets)
            return ctc_logits, nrtr_logits
        return ctc_logits

    def prepare_for_export(self) -> BanglaSVTR:
        """Return a deep-copied eval model with fused RepDWConv and stripped NRTR head."""
        exported = copy.deepcopy(self).cpu().eval()
        for mod in exported.modules():
            if isinstance(mod, RepDWConv):
                mod.fuse_reparam()
        exported.nrtr_head = None
        return exported
