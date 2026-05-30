"""
losses/ssl_loss.py
------------------
Semi-Supervised Loss for pseudo-label refinement (L_SSL) — Eq. 8.

    L_SSL = ΔCE · CE(p̂_t, ŷ_t)

where:
  ΔCE = CE_before - CE_moving_avg

  CE_before  = cross-entropy on source data computed BEFORE the first SGD step.
  CE_after   = cross-entropy on source data computed AFTER  the first SGD step.
  ΔCE        = CE_before − (exponential moving average of CE_before over time)

  CE(p̂_t, ŷ_t) = cross-entropy on target pseudo-labels using soft predictions
                   from the UPDATED model M'.

Intuition:
  If the first SGD step improved the model (ΔCE > 0), the pseudo-labels are
  reinforced — L_SSL has a positive scaling and further refines the pseudo-labels.
  If the step worsened things (ΔCE < 0), the pseudo-label signal is discounted.
  This feedback mechanism progressively improves pseudo-label quality without
  relying on any external model.

  The moving average subtraction reduces variance in the SSL signal, making
  training more stable.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSLLoss(nn.Module):
    """
    Computes L_SSL for the second SGD step.

    Maintains an exponential moving average of the source CE loss
    to stabilize the feedback signal (ΔCE).
    """

    def __init__(self, ema_momentum=0.9):
        """
        Args:
            ema_momentum : momentum for the EMA of source CE loss
                           (higher = slower adaptation of the baseline)
        """
        super().__init__()
        self.ema_momentum = ema_momentum
        self.ce_loss      = nn.CrossEntropyLoss()

        # Running moving average of source CE (initialized lazily)
        self._ce_ema = None

    def update_ema(self, ce_value):
        """Update the exponential moving average of source CE."""
        if self._ce_ema is None:
            self._ce_ema = ce_value.item()
        else:
            self._ce_ema = (self.ema_momentum * self._ce_ema +
                            (1 - self.ema_momentum) * ce_value.item())

    def forward(self,
                src_logits_before, src_logits_after, src_labels,
                adv_tgt_logits_after, pseudo_labels):
        """
        Args:
            src_logits_before   : (B, C) — source logits from model M  (before step 1)
            src_logits_after    : (B, C) — source logits from model M' (after  step 1)
            src_labels          : (B,)   — ground-truth source labels
            adv_tgt_logits_after: (B, C) — adversarial target logits from M'
            pseudo_labels       : (B,)   — hard pseudo-labels for target data

        Returns:
            ssl_loss            : scalar
            delta_ce            : ΔCE value (for logging)
        """
        # CE on source before and after first SGD step
        ce_before = self.ce_loss(src_logits_before, src_labels)
        ce_after  = self.ce_loss(src_logits_after,  src_labels)

        # Update moving average using the BEFORE value (Eq. 8 paper notation)
        self.update_ema(ce_before)

        # ΔCE = current CE_before − moving average of CE_before
        delta_ce = ce_before - self._ce_ema

        # CE on pseudo-labeled adversarial target data
        ce_pseudo = self.ce_loss(adv_tgt_logits_after, pseudo_labels)

        # L_SSL = ΔCE * CE(predictions, pseudo-labels)
        ssl_loss = delta_ce * ce_pseudo

        return ssl_loss, delta_ce.item()