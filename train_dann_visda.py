import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

"""
train_dann_visda.py
-------------------
Stage 1 — Pre-train DANN on VisDA: Synthetic → Real.

VisDA is MUCH larger than PACS/OfficeHome:
  - Synthetic (source): ~152,409 images
  - Real (target):       ~55,400 images

Training tips:
  - Use --epochs 30 (one epoch = ~4,763 iterations at batch_size=32)
  - Source is class-balanced synthetic renderings — very clean
  - Target is real photos — much harder distribution
  - Expected DANN baseline: ~67% on Real (matches paper Table 3)

Usage:
    python train_dann_visda.py \
        --visda_root /path/to/VisDA \
        --epochs     30 \
        --save_path  checkpoints/dann_visda_syn2real.pth

    # Fast debug run (2000 images per class):
    python train_dann_visda.py \
        --visda_root /path/to/VisDA \
        --epochs     5 \
        --max_per_class 500 \
        --save_path  checkpoints/dann_visda_debug.pth
"""

import argparse
import yaml
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from data.visda_dataset import (
    get_visda_source_loader,
    get_visda_target_loader,
    infinite_loader,
    verify_visda_setup,
    VISDA_CLASSES,
)
from models.dann import DANN, DANNLoss, get_dann_alpha
from utils.metrics import AverageMeter


def parse_args():
    p = argparse.ArgumentParser(description="DANN pre-training on VisDA")
    p.add_argument("--visda_root",    required=True,
                   help="Path to VisDA/ folder (contains train/ and validation/)")
    p.add_argument("--config",        default="configs/config.yaml")
    p.add_argument("--epochs",        type=int, default=30,
                   help="30 epochs is plenty given the large dataset size")
    p.add_argument("--save_path",     default="checkpoints/dann_visda_syn2real.pth")
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--num_workers",   type=int, default=4)
    p.add_argument("--max_per_class", type=int, default=None,
                   help="Cap images per class in source (None=all). "
                        "Use e.g. 500 for a fast debug run.")
    p.add_argument("--eval_every",    type=int, default=5,
                   help="Run full target evaluation every N epochs")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, name=""):
    """Per-class and overall accuracy on target domain."""
    model.eval()
    num_classes = len(VISDA_CLASSES)
    class_correct = [0] * num_classes
    class_total   = [0] * num_classes

    for imgs, labels in tqdm(loader, desc=f"  Eval {name}", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model.predict(imgs).argmax(1)
        for c in range(num_classes):
            mask = labels == c
            class_correct[c] += (preds[mask] == c).sum().item()
            class_total[c]   += mask.sum().item()

    # Per-class accuracy
    per_class = []
    for c in range(num_classes):
        acc = 100.0 * class_correct[c] / class_total[c] \
              if class_total[c] > 0 else 0.0
        per_class.append(acc)

    mean_acc = sum(per_class) / len(per_class)   # mean class accuracy (paper metric)
    overall  = 100.0 * sum(class_correct) / max(sum(class_total), 1)

    print(f"\n  {name}:")
    print(f"    Mean class accuracy (paper metric): {mean_acc:.2f}%")
    print(f"    Overall accuracy                  : {overall:.2f}%")
    for c, acc in enumerate(per_class):
        print(f"      {VISDA_CLASSES[c]:12s}: {acc:.1f}%")
    return mean_acc


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice     : {device}")
    print(f"Task       : Synthetic → Real (VisDA)\n")

    verify_visda_setup(args.visda_root)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    batch_size  = cfg["data"]["batch_size"]
    image_size  = cfg["data"]["image_size"]
    num_workers = args.num_workers
    num_classes = len(VISDA_CLASSES)   # 12

    # ── Data loaders ───────────────────────────────────────────────────────────
    print("Loading datasets...")
    src_loader = get_visda_source_loader(
        args.visda_root, batch_size, image_size,
        num_workers, args.max_per_class)

    tgt_train_loader = get_visda_target_loader(
        args.visda_root, batch_size, image_size,
        num_workers, eval_mode=False)

    tgt_eval_loader = get_visda_target_loader(
        args.visda_root, batch_size, image_size,
        num_workers, eval_mode=True)

    tgt_iter = infinite_loader(tgt_train_loader)

    iters_per_epoch = len(src_loader)
    total_iters     = args.epochs * iters_per_epoch
    print(f"\nBatch size      : {batch_size}")
    print(f"Iters per epoch : {iters_per_epoch}")
    print(f"Total iters     : {total_iters}\n")

    # ── Model ──────────────────────────────────────────────────────────────────
    model   = DANN(num_classes=num_classes, pretrained=True).to(device)
    loss_fn = DANNLoss(omega=cfg["dann"]["omega"])

    # Split LR groups
    backbone_params = list(model.feature_extractor.parameters())
    head_params     = (list(model.label_classifier.parameters()) +
                       list(model.domain_classifier.parameters()))

    optimizer = optim.SGD(
        [
            {"params": backbone_params, "lr": 1e-3},
            {"params": head_params,     "lr": 1e-2},
        ],
        momentum     = 0.9,
        weight_decay = 5e-4,
        nesterov     = True,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    best_acc = 0.0

    # ── Training loop ──────────────────────────────────────────────────────────
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_m = AverageMeter("loss")
        ce_m   = AverageMeter("ce")
        dom_m  = AverageMeter("dom")

        pbar = tqdm(src_loader,
                    desc=f"Epoch {epoch:3d}/{args.epochs}",
                    leave=False, ncols=95)

        for i, (src_imgs, src_labels) in enumerate(pbar):
            src_imgs   = src_imgs.to(device)
            src_labels = src_labels.to(device)

            tgt_imgs, _ = next(tgt_iter)
            tgt_imgs    = tgt_imgs.to(device)

            global_iter = (epoch - 1) * iters_per_epoch + i
            alpha       = get_dann_alpha(global_iter, total_iters)

            src_cls, src_dom = model(src_imgs, alpha=alpha)
            _,       tgt_dom = model(tgt_imgs, alpha=alpha)

            total_loss, ce_loss, dom_loss = loss_fn(
                src_cls, src_labels, src_dom, tgt_dom)

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            loss_m.update(total_loss.item())
            ce_m.update(ce_loss.item())
            dom_m.update(dom_loss.item())

            pbar.set_postfix(
                loss=f"{loss_m.avg:.3f}",
                ce=f"{ce_m.avg:.3f}",
                dom=f"{dom_m.avg:.3f}",
                α=f"{alpha:.3f}",
            )

        scheduler.step()
        print(f"  Epoch {epoch:3d} | loss={loss_m.avg:.4f}  "
              f"ce={ce_m.avg:.4f}  dom={dom_m.avg:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.5f}")

        # ── Evaluation ─────────────────────────────────────────────────────────
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            tgt_acc = evaluate(model, tgt_eval_loader, device,
                               "Target (Real validation)")
            if tgt_acc > best_acc:
                best_acc = tgt_acc
                torch.save({
                    "epoch":            epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state":  optimizer.state_dict(),
                    "best_acc":         best_acc,
                    "num_classes":      num_classes,
                    "classes":          VISDA_CLASSES,
                    "source":           "synthetic",
                    "target":           "real",
                }, args.save_path)
                print(f"  ✓ Saved best  mean_acc={best_acc:.2f}%  →  {args.save_path}")

    print(f"\n✓ Done.  Best mean class accuracy: {best_acc:.2f}%")
    print(f"  Checkpoint: {args.save_path}")
    print(f"\n  Paper DANN baseline on VisDA Syn→Real: ~67.5%")
    print(f"  Your result: {best_acc:.2f}%")


if __name__ == "__main__":
    args = parse_args()
    train(args)