"""
losses/uda_loss.py
------------------
Unsupervised Adversarial Consistency Loss (L_UDA) — Eq. 7 from the paper.

    L_UDA = CE(G_t(x_s), y_s)  +  κ * E[ -p_t · log(p̂_t) ]

Term 1: Cross-entropy loss on labeled SOURCE data (keeps task performance).
Term 2: Consistency regularization — forces predictions on CLEAN target images
        (p_t) to stay aligned with predictions on ADVERSARIAL target images (p̂_t).
        This is computed as KL divergence: KL(p_t ‖ p̂_t).

The warm-up coefficient κ is defined as:
    κ_k = κ_0 * min(1, (k + 1) / a)
where k is the current iteration and a is the warm-up constant.
This prevents pseudo-labels from over-influencing early training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UDALoss(nn.Module):
    """
    Computes L_UDA for the second SGD step.
    """

    def __init__(self, warmup_a=5000, kappa_0=1.0):
        """
        Args:
            warmup_a  : number of iterations until κ reaches its maximum (κ₀)
            kappa_0   : maximum value of warm-up coefficient κ
        """
        super().__init__()
        self.warmup_a  = warmup_a
        self.kappa_0   = kappa_0
        self.ce_loss   = nn.CrossEntropyLoss()

    def get_kappa(self, current_iter):
        """
        Warm-up schedule for κ (Eq. 7).
        κ_k = κ₀ · min(1, (k+1) / a)
        """
        return self.kappa_0 * min(1.0, (current_iter + 1) / self.warmup_a)

    def forward(self, src_logits, src_labels,
                clean_tgt_logits, adv_tgt_logits,
                current_iter):
        """
        Args:
            src_logits        : (B, C) — predictions on source images
            src_labels        : (B,)   — ground-truth source labels
            clean_tgt_logits  : (B, C) — predictions on clean target images (p_t)
            adv_tgt_logits    : (B, C) — predictions on adversarial target images (p̂_t)
            current_iter      : int    — current training iteration (for κ warm-up)

        Returns:
            uda_loss          : scalar
            kappa             : current κ value (for logging)
        """
        # Term 1: Supervised cross-entropy on source
        ce_src = self.ce_loss(src_logits, src_labels)

        # Term 2: KL divergence consistency (clean vs adversarial target predictions)
        # p_t = softmax(clean logits)
        # p̂_t = softmax(adv logits)
        p_clean = F.softmax(clean_tgt_logits, dim=1)     # (B, C)
        p_adv   = F.log_softmax(adv_tgt_logits, dim=1)   # (B, C) — log for KL

        # KL(p_clean ‖ p_adv) = Σ p_clean * (log p_clean - log p_adv)
        # Using F.kl_div which expects (log_input, target):
        #   F.kl_div(p_adv, p_clean) = mean Σ p_clean * (log p_clean - log p_adv)
        consistency = F.kl_div(p_adv, p_clean, reduction="batchmean")

        kappa = self.get_kappa(current_iter)
        uda_loss = ce_src + kappa * consistency

        return uda_loss, kappa