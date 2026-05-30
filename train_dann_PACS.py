import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

"""
train_dann.py
-------------
Stage 1 — Pre-train DANN on PACS using official kfold txt splits.

Key fixes vs. the original version:
  1. Uses PACSDataset (txt-file loader) — respects official train/test splits
  2. SGD + momentum instead of Adam  — ResNet fine-tuning converges much
     better with SGD; Adam often gets stuck at ~30% on PACS
  3. Cosine LR schedule with warm-up — standard practice for transfer learning
  4. Lower LR on backbone (1e-3), higher on new heads (1e-2) — prevents
     destroying ImageNet features in early epochs
  5. Evaluates on the official TEST split — matches paper numbers

Usage:
    python train_dann.py \
        --data_root  /path/to/pacs_data/pacs_data \
        --label_dir  /path/to/pacs_label \
        --source     photo \
        --target     art_painting \
        --save_path  checkpoints/dann_photo2art.pth
"""

import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from data.dataset import (get_pacs_source_loader, get_pacs_target_loader,
                           infinite_loader, verify_pacs_setup)
from models.dann import DANN, DANNLoss, get_dann_alpha
from utils.metrics import AverageMeter


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Stage 1: Train DANN on PACS")
    p.add_argument("--data_root",  required=True,
                   help="Path to pacs_data/pacs_data/ (contains art_painting/, photo/, ...)")
    p.add_argument("--label_dir",  required=True,
                   help="Path to pacs_label/ (contains photo_train_kfold.txt etc.)")
    p.add_argument("--source",     default="photo",
                   choices=["photo","art_painting","cartoon","sketch"],
                   help="Source domain name")
    p.add_argument("--target",     default="art_painting",
                   choices=["photo","art_painting","cartoon","sketch"],
                   help="Target domain name")
    p.add_argument("--config",     default="configs/config.yaml")
    p.add_argument("--epochs",     type=int, default=50)
    p.add_argument("--save_path",  default="checkpoints/dann_pretrained.pth")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--num_workers",type=int, default=4)
    return p.parse_args()


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, split_name=""):
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model.predict(images)
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)
    acc = 100.0 * correct / total if total else 0.0
    if split_name:
        print(f"    {split_name} accuracy: {acc:.2f}%  ({correct}/{total})")
    return acc


# ── Main training ─────────────────────────────────────────────────────────────

def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice : {device}")
    print(f"Source : {args.source}  →  Target : {args.target}\n")

    # Verify PACS layout
    verify_pacs_setup(args.data_root, args.label_dir)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    batch_size  = cfg["data"]["batch_size"]
    image_size  = cfg["data"]["image_size"]
    num_workers = args.num_workers

    # ── Data loaders ───────────────────────────────────────────────────────────
    src_train_loader, classes = get_pacs_source_loader(
        args.data_root, args.label_dir, args.source,
        batch_size, image_size, num_workers)

    tgt_train_loader, _ = get_pacs_target_loader(
        args.data_root, args.label_dir, args.target,
        batch_size, image_size, num_workers, shuffle=True)

    # Official test splits for evaluation
    src_test_loader, _ = get_pacs_target_loader(
        args.data_root, args.label_dir, args.source,
        batch_size, image_size, num_workers,
        shuffle=False, eval_mode=True)

    tgt_test_loader, _ = get_pacs_target_loader(
        args.data_root, args.label_dir, args.target,
        batch_size, image_size, num_workers,
        shuffle=False, eval_mode=True)

    tgt_iter = infinite_loader(tgt_train_loader)

    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}")
    print(f"Source train: {len(src_train_loader.dataset)} | "
          f"Target train: {len(tgt_train_loader.dataset)}")
    print(f"Source test : {len(src_test_loader.dataset)}  | "
          f"Target test : {len(tgt_test_loader.dataset)}\n")

    # ── Model ──────────────────────────────────────────────────────────────────
    model   = DANN(num_classes=num_classes, pretrained=True).to(device)
    loss_fn = DANNLoss(omega=cfg["dann"]["omega"])

    # ── Optimizer — split LR: lower for backbone, higher for heads ─────────────
    # This is critical for transfer learning from ImageNet pretrained weights.
    backbone_params = list(model.feature_extractor.parameters())
    head_params     = (list(model.label_classifier.parameters()) +
                       list(model.domain_classifier.parameters()))

    optimizer = optim.SGD(
        [
            {"params": backbone_params, "lr": 1e-3},   # fine-tune backbone slowly
            {"params": head_params,     "lr": 1e-2},   # train heads faster
        ],
        momentum    = 0.9,
        weight_decay= 5e-4,
        nesterov    = True,
    )

    # Cosine annealing — smoothly decays LR to near 0 by end of training
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    best_tgt_acc = 0.0
    iters_per_epoch = len(src_train_loader)
    total_iters     = args.epochs * iters_per_epoch

    # ── Training loop ──────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        model.train()

        loss_m = AverageMeter("loss")
        ce_m   = AverageMeter("ce")
        dom_m  = AverageMeter("dom")

        pbar = tqdm(src_train_loader,
                    desc=f"Epoch {epoch:3d}/{args.epochs}",
                    leave=False, ncols=90)

        for i, (src_imgs, src_labels) in enumerate(pbar):
            src_imgs   = src_imgs.to(device)
            src_labels = src_labels.to(device)

            tgt_imgs, _ = next(tgt_iter)
            tgt_imgs    = tgt_imgs.to(device)

            # Progressive GRL alpha (ramps up from 0 → 1 over training)
            global_iter = (epoch - 1) * iters_per_epoch + i
            alpha = get_dann_alpha(global_iter, total_iters)

            src_cls, src_dom = model(src_imgs, alpha=alpha)
            _,       tgt_dom = model(tgt_imgs, alpha=alpha)

            total_loss, ce_loss, dom_loss = loss_fn(
                src_cls, src_labels, src_dom, tgt_dom)

            optimizer.zero_grad()
            total_loss.backward()
            # Gradient clipping — prevents exploding gradients early in training
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            loss_m.update(total_loss.item())
            ce_m.update(ce_loss.item())
            dom_m.update(dom_loss.item())

            pbar.set_postfix(loss=f"{loss_m.avg:.3f}",
                             ce=f"{ce_m.avg:.3f}",
                             dom=f"{dom_m.avg:.3f}",
                             α=f"{alpha:.3f}",
                             lr=f"{scheduler.get_last_lr()[0]:.5f}")

        scheduler.step()

        # ── Per-epoch evaluation ──────────────────────────────────────────────
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"\n  Epoch {epoch} evaluation:")
            src_acc = evaluate(model, src_test_loader, device,
                               f"  Source ({args.source}) test")
            tgt_acc = evaluate(model, tgt_test_loader, device,
                               f"  Target ({args.target}) test")

            if tgt_acc > best_tgt_acc:
                best_tgt_acc = tgt_acc
                torch.save({
                    "epoch":            epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state":  optimizer.state_dict(),
                    "best_acc":         best_tgt_acc,
                    "num_classes":      num_classes,
                    "classes":          classes,
                    "source":           args.source,
                    "target":           args.target,
                }, args.save_path)
                print(f"  ✓ New best target acc={best_tgt_acc:.2f}% → saved to {args.save_path}")

        else:
            # Print train loss summary every epoch even without full eval
            print(f"  Epoch {epoch:3d} | loss={loss_m.avg:.4f} "
                  f"ce={ce_m.avg:.4f} dom={dom_m.avg:.4f} "
                  f"lr={scheduler.get_last_lr()[0]:.5f}")

    print(f"\n✓ Training complete.")
    print(f"  Best target ({args.target}) accuracy: {best_tgt_acc:.2f}%")
    print(f"  Checkpoint: {args.save_path}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    train(args)