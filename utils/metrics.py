"""
utils/metrics.py
----------------
Evaluation utilities for measuring:
  - Clean accuracy  : standard classification accuracy on unperturbed test images
  - PGD robustness  : accuracy under PGD-20 adversarial attack
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from utils.pgd import generate_eval_adversarial


def _get_logits(model, images):
    """
    Safely call model and extract class logits.
    Handles three cases:
      1. model.predict(x)  exists  → use it (cleanest, returns logits only)
      2. model(x) returns a tuple  → take first element (class logits)
      3. model(x) returns a tensor → use directly
    """
    if hasattr(model, "predict"):
        return model.predict(images)
    out = model(images)
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


@torch.no_grad()
def evaluate_clean_accuracy(model, loader, device):
    """
    Evaluate standard (clean) accuracy on a DataLoader.

    Args:
        model  : nn.Module with .predict() or callable returning logits
        loader : DataLoader yielding (images, labels)
        device : torch.device

    Returns:
        accuracy : float (%)
    """
    if isinstance(model, nn.Module):
        model.eval()

    correct = 0
    total   = 0

    for images, labels in tqdm(loader, desc="Clean eval", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        logits  = _get_logits(model, images)
        preds   = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return 100.0 * correct / total if total > 0 else 0.0


def evaluate_robustness(model, loader, device, epsilon, pgd_steps=20):
    """
    Evaluate adversarial robustness using PGD attack.

    Args:
        model     : nn.Module with .predict() or callable returning logits
        loader    : DataLoader yielding (images, labels)
        device    : torch.device
        epsilon   : float — L∞ perturbation budget
        pgd_steps : int   — number of PGD steps

    Returns:
        robustness : float (%) — accuracy on adversarial examples
    """
    if isinstance(model, nn.Module):
        model.eval()

    correct = 0
    total   = 0

    def model_fn(x):
        return _get_logits(model, x)

    for images, labels in tqdm(loader, desc=f"PGD-{pgd_steps} eval", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        adv_images = generate_eval_adversarial(
            model_fn, images, labels, epsilon, pgd_steps
        )

        with torch.no_grad():
            logits = _get_logits(model, adv_images)
            preds  = logits.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return 100.0 * correct / total if total > 0 else 0.0


def evaluate_all(model, loader, device, epsilon, pgd_steps=20):
    """
    Compute both clean accuracy and PGD robustness in one call.

    Returns:
        clean_acc  : float (%)
        robust_acc : float (%)
    """
    clean_acc  = evaluate_clean_accuracy(model, loader, device)
    robust_acc = evaluate_robustness(model, loader, device, epsilon, pgd_steps)
    return clean_acc, robust_acc


class AverageMeter:
    """Tracks a running average of a scalar value (e.g. loss)."""

    def __init__(self, name=""):
        self.name  = name
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.sum   = 0.0
        self.count = 0
        self.avg   = 0.0

    def update(self, val, n=1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"