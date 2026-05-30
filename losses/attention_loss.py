"""
losses/attention_loss.py
------------------------
Consistent Attention Mapping (CAM) loss — Eq. 2 from the paper.

    L_ATT = Σ_{z∈S} ‖ P^ADV_z / ‖P^ADV_z‖₂  −  P^CLEAN_z / ‖P^CLEAN_z‖₂ ‖²

where P^CLEAN_z and P^ADV_z are the vectorized z-th layer attention maps
of the clean image (from Anchor) and its adversarial counterpart (from TargetNet).

The loss encourages TargetNet to maintain the same spatial attention focus
as the frozen Anchor model even when processing adversarial images — preventing
the model from attending to adversarial noise instead of semantically relevant regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLoss(nn.Module):
    """
    Computes the CAM attention alignment loss between clean and adversarial
    attention maps at multiple feature levels.

    Usage:
        att_loss_fn = AttentionLoss()
        loss = att_loss_fn(clean_maps_list, adv_maps_list)
    """

    def __init__(self, eps=1e-8):
        """
        Args:
            eps : small constant for numerical stability in L2 normalization
        """
        super().__init__()
        self.eps = eps

    def _normalize_map(self, feat_map):
        """
        Vectorize and L2-normalize a single feature map.

        Args:
            feat_map : (B, C, H, W)

        Returns:
            normalized : (B, C*H*W)
        """
        B = feat_map.size(0)
        vec = feat_map.view(B, -1)                          # (B, C*H*W)
        norm = vec.norm(dim=1, keepdim=True).clamp(min=self.eps)
        return vec / norm                                   # (B, C*H*W)

    def forward(self, clean_maps, adv_maps):
        """
        Args:
            clean_maps : list of tensors (B, C_z, H_z, W_z) — from Anchor model
            adv_maps   : list of tensors (B, C_z, H_z, W_z) — from TargetNet

        Both lists must have the same length (same set of feature levels).

        Returns:
            loss : scalar attention alignment loss
        """
        assert len(clean_maps) == len(adv_maps), (
            f"clean_maps ({len(clean_maps)}) and adv_maps ({len(adv_maps)}) "
            f"must have the same number of levels."
        )

        total_loss = torch.tensor(0.0, device=clean_maps[0].device)

        for clean_map, adv_map in zip(clean_maps, adv_maps):
            # Ensure spatial sizes match (interpolate if needed)
            if clean_map.shape != adv_map.shape:
                adv_map = F.interpolate(
                    adv_map,
                    size=clean_map.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )

            p_clean = self._normalize_map(clean_map)   # (B, D)
            p_adv   = self._normalize_map(adv_map)     # (B, D)

            # Squared L2 distance between normalized maps (Eq. 2)
            level_loss = (p_adv - p_clean).pow(2).sum(dim=1).mean()
            total_loss = total_loss + level_loss

        return total_loss / len(clean_maps)             # average over levels