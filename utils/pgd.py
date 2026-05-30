"""
utils/pgd.py
------------
Projected Gradient Descent (PGD) adversarial attack.

Madry et al. (2017) — "Towards Deep Learning Models Resistant to Adversarial Attacks"

Used in two modes:
  1. Training  : 10-step PGD with ε = 2/255, α = ε/5 (generates training adversarial examples)
  2. Evaluation: 20-step PGD with ε = 2/255, α = ε/5 (assesses model robustness)

The attack maximizes the cross-entropy loss using pseudo-labels (target domain)
or true labels (source domain) under an L∞ perturbation constraint.
"""

import torch
import torch.nn.functional as F


def pgd_attack(model,
               images,
               labels,
               epsilon,
               alpha,
               num_steps,
               random_start=True,
               clip_min=0.0,
               clip_max=1.0):
    """
    Standard PGD attack (L∞ norm).

    Args:
        model        : callable — takes images (B, 3, H, W), returns logits (B, C)
        images       : clean input images (B, 3, H, W) — on device, in [0, 1]
        labels       : (B,) LongTensor — true or pseudo-labels used to compute loss
        epsilon      : float — L∞ perturbation budget (e.g. 2/255 ≈ 0.00784)
        alpha        : float — step size per PGD iteration (e.g. epsilon / 5)
        num_steps    : int   — number of PGD iterations
        random_start : bool  — if True, initialize δ uniformly in [-ε, ε]
        clip_min     : float — minimum pixel value after perturbation
        clip_max     : float — maximum pixel value after perturbation

    Returns:
        adv_images   : adversarial examples (B, 3, H, W), detached, on same device
    """
    images = images.detach()

    if random_start:
        # Uniform random initialization within the ε-ball
        delta = torch.empty_like(images).uniform_(-epsilon, epsilon)
        adv_images = torch.clamp(images + delta, clip_min, clip_max)
    else:
        adv_images = images.clone()

    for _ in range(num_steps):
        adv_images.requires_grad_(True)

        logits = model(adv_images)
        loss   = F.cross_entropy(logits, labels)

        # Compute gradient w.r.t. adversarial images
        grad = torch.autograd.grad(loss, adv_images)[0]

        # FGSM step: move in the direction that increases loss
        adv_images = adv_images.detach() + alpha * grad.sign()

        # Project back into the L∞ ε-ball around the original image
        delta      = torch.clamp(adv_images - images, -epsilon, epsilon)
        adv_images = torch.clamp(images + delta, clip_min, clip_max).detach()

    return adv_images


def pgd_attack_with_maps(model_fn,
                         images,
                         labels,
                         epsilon,
                         alpha,
                         num_steps,
                         random_start=True,
                         clip_min=0.0,
                         clip_max=1.0):
    """
    PGD attack variant for models that return (logits, maps).
    model_fn should accept images and return (logits, anything_else).

    Args:
        model_fn : callable returning (logits, ...) — only logits are used for attack
        (other args same as pgd_attack)

    Returns:
        adv_images : adversarial examples, detached
    """

    # Wrap model_fn to return only logits for the pgd_attack
    def logit_fn(x):
        out = model_fn(x)
        return out[0] if isinstance(out, (tuple, list)) else out

    return pgd_attack(
        model=logit_fn,
        images=images,
        labels=labels,
        epsilon=epsilon,
        alpha=alpha,
        num_steps=num_steps,
        random_start=random_start,
        clip_min=clip_min,
        clip_max=clip_max,
    )


# ── Convenience wrappers matching paper settings ─────────────────────────────

def generate_training_adversarial(model_fn, images, labels, epsilon, pgd_steps=10):
    """
    Generate adversarial examples for training (10-step PGD).
    α = ε / 5  (common heuristic from the literature).
    """
    alpha = epsilon / 5.0
    return pgd_attack_with_maps(
        model_fn, images, labels, epsilon, alpha, pgd_steps
    )


def generate_eval_adversarial(model_fn, images, labels, epsilon, pgd_steps=20):
    """
    Generate adversarial examples for evaluation (20-step PGD).
    """
    alpha = epsilon / 5.0
    return pgd_attack_with_maps(
        model_fn, images, labels, epsilon, alpha, pgd_steps
    )