"""
models/dann.py
--------------
Domain-Adversarial Neural Network (DANN) — Stage 1 pre-training.

Implements Eq. 1 from the paper:
    min  L_CE(F_s(x_s), y_s) + ω * L_dd(x_s, x_t)

Gradient Reversal Layer (GRL) allows end-to-end training of the
domain discriminator with a sign-flipped gradient, encouraging the
feature extractor to learn domain-invariant representations.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from torch.autograd import Function
from models.backbone import FeatureExtractor, DomainClassifier, LabelClassifier


# ── Gradient Reversal Layer ───────────────────────────────────────────────────

class GradientReversalFn(Function):
    """Reverses the gradient during backprop (multiplies by -λ)."""

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


class GradientReversal(nn.Module):
    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFn.apply(x, self.lambda_)

    def set_lambda(self, lambda_):
        self.lambda_ = lambda_


# ── DANN Model ────────────────────────────────────────────────────────────────

class DANN(nn.Module):
    """
    Full DANN model combining:
      - ResNet-50 feature extractor
      - Label classifier (task head)
      - Domain discriminator with gradient reversal
    """

    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        self.feature_extractor  = FeatureExtractor(pretrained=pretrained)
        self.label_classifier   = LabelClassifier(self.feature_extractor.feature_dim,
                                                   num_classes)
        self.grl                = GradientReversal(lambda_=1.0)
        self.domain_classifier  = DomainClassifier(self.feature_extractor.feature_dim)

        self.num_classes = num_classes

    def forward(self, x, alpha=1.0, return_maps=False):
        """
        Args:
            x           : input images (B, 3, H, W)
            alpha       : GRL lambda (schedule during DANN training)
            return_maps : whether to return intermediate attention maps

        Returns:
            class_logits  : (B, num_classes)
            domain_logits : (B, 1)
            maps          : dict of activation maps (only if return_maps=True)
        """
        self.grl.set_lambda(alpha)

        if return_maps:
            features, maps = self.feature_extractor(x, return_maps=True)
        else:
            features = self.feature_extractor(x, return_maps=False)

        class_logits  = self.label_classifier(features)
        domain_logits = self.domain_classifier(self.grl(features))

        if return_maps:
            return class_logits, domain_logits, maps
        return class_logits, domain_logits

    def predict(self, x):
        """Inference — returns class logits only."""
        features     = self.feature_extractor(x, return_maps=False)
        class_logits = self.label_classifier(features)
        return class_logits

    def get_features_and_maps(self, x):
        """Used by CAM+SPLR to extract attention maps."""
        features, maps = self.feature_extractor(x, return_maps=True)
        class_logits   = self.label_classifier(features)
        return class_logits, maps


# ── DANN Lambda Scheduler ─────────────────────────────────────────────────────

def get_dann_alpha(current_iter, total_iters, gamma=10.0):
    """
    Progressive schedule for GRL lambda (Ganin et al. 2016):
        alpha = 2 / (1 + exp(-gamma * p)) - 1
    where p = current_iter / total_iters ∈ [0, 1].
    Starts near 0 and increases to ~1.
    """
    p = current_iter / total_iters
    alpha = 2.0 / (1.0 + torch.exp(torch.tensor(-gamma * p)).item()) - 1.0
    return alpha


# ── DANN Loss ─────────────────────────────────────────────────────────────────

class DANNLoss(nn.Module):
    """
    Computes combined DANN loss (Eq. 1):
        L = L_CE(source_logits, source_labels) + ω * L_domain
    where L_domain uses BCEWithLogits on source (label=0) and target (label=1).
    """

    def __init__(self, omega=0.1):
        super().__init__()
        self.omega    = omega
        self.ce_loss  = nn.CrossEntropyLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, src_class_logits, src_labels,
                src_domain_logits, tgt_domain_logits):
        """
        Args:
            src_class_logits  : (B, C) — label predictions for source
            src_labels        : (B,)   — ground-truth source labels
            src_domain_logits : (B, 1) — domain predictions for source
            tgt_domain_logits : (B, 1) — domain predictions for target

        Returns:
            total_loss, ce_loss, domain_loss (all scalars)
        """
        # Task classification loss on labeled source data
        ce_loss = self.ce_loss(src_class_logits, src_labels)

        # Domain confusion loss
        # Source domain = 0, Target domain = 1
        src_domain_labels = torch.zeros_like(src_domain_logits)
        tgt_domain_labels = torch.ones_like(tgt_domain_logits)

        domain_loss = self.bce_loss(src_domain_logits, src_domain_labels) + \
                      self.bce_loss(tgt_domain_logits, tgt_domain_labels)

        total_loss = ce_loss + self.omega * domain_loss
        return total_loss, ce_loss, domain_loss