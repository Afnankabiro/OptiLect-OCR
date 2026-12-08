"""Detection losses: OHEM BCE + Dice and Deep Supervision wrapper."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OhemBceDiceLoss(nn.Module):
    """Combines Online Hard Example Mining BCE with soft Dice loss."""

    def __init__(self, ohem_ratio: float = 3.0, bce_weight: float = 1.0, dice_weight: float = 1.0):
        super().__init__()
        self.ohem_ratio = ohem_ratio
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float().clamp(1e-6, 1.0 - 1e-6)
        tgt_f = target.float()

        bce = F.binary_cross_entropy(pred_f, tgt_f, reduction="none")
        pos_mask = tgt_f > 0.5
        neg_mask = ~pos_mask

        pos_count = int(pos_mask.sum().item())
        neg_count = int(neg_mask.sum().item())
        if pos_count > 0 and neg_count > 0:
            keep_neg = min(neg_count, max(1, int(pos_count * self.ohem_ratio)))
            neg_loss, _ = torch.topk(bce[neg_mask], keep_neg)
            ohem_bce = (bce[pos_mask].sum() + neg_loss.sum()) / (pos_count + keep_neg)
        else:
            ohem_bce = bce.mean()

        inter = (pred_f * tgt_f).sum(dim=(1, 2, 3))
        union = pred_f.sum(dim=(1, 2, 3)) + tgt_f.sum(dim=(1, 2, 3)) + 1e-6
        dice = (1.0 - (2.0 * inter + 1e-6) / union).mean()

        return self.bce_weight * ohem_bce + self.dice_weight * dice


class DeepSupervisionDetLoss(nn.Module):
    """Applies OhemBceDiceLoss to primary prob_map + auxiliary P2/P3/P4 maps."""

    def __init__(self, aux_weights: tuple[float, float, float] = (0.4, 0.3, 0.2)):
        super().__init__()
        self.base = OhemBceDiceLoss()
        self.aux_weights = aux_weights

    def forward(
        self,
        outputs: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
        target: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(outputs, tuple):
            prob_map, aux_maps = outputs
            loss = self.base(prob_map, target)
            for w, aux in zip(self.aux_weights, aux_maps):
                loss = loss + w * self.base(aux, target)
            return loss
        return self.base(outputs, target)
