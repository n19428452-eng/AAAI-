"""
utils/pseudo_labels.py
----------------------
Confidence-thresholded pseudo-label generation for the target domain.

generate_pseudo_labels accepts either:
  - a nn.Module  (calls model(images) internally)
  - a plain callable / function  (also calls it as fn(images))
No model.eval() / model.train() here — caller controls model state.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F


def generate_pseudo_labels(model_or_fn, images, threshold=0.9):
    """
    Generate hard pseudo-labels for target domain images.
    Only images with confidence >= threshold are included.

    Args:
        model_or_fn : nn.Module OR callable — returns logits (B, C)
        images      : (B, 3, H, W) clean target images
        threshold   : float — minimum confidence score τ

    Returns:
        pseudo_labels : (B,) LongTensor  — 0-based class indices; -1 = low confidence
        confidence    : (B,) FloatTensor — max softmax probability per sample
        mask          : (B,) BoolTensor  — True where confidence >= threshold
    """
    with torch.no_grad():
        logits = model_or_fn(images)        # works for both Module and function
        probs  = F.softmax(logits, dim=1)
        confidence, pseudo_labels = probs.max(dim=1)

    mask = confidence >= threshold

    pseudo_labels_filtered = pseudo_labels.clone()
    pseudo_labels_filtered[~mask] = -1

    return pseudo_labels_filtered, confidence, mask


def apply_confidence_mask(loss_tensor, mask):
    if mask.sum() == 0:
        return torch.tensor(0.0, device=loss_tensor.device)
    return loss_tensor[mask].mean()


def pseudo_label_accuracy(pseudo_labels, true_labels, mask):
    if mask.sum() == 0:
        return 0.0
    correct = (pseudo_labels[mask] == true_labels[mask]).float().sum()
    return (correct / mask.sum()).item()