import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

"""
train_dann_officehome.py
------------------------
Stage 1 — Pre-train DANN on OfficeHome (e.g. Clipart → Real World).

Usage:
    python train_dann_officehome.py \
        --data_root /path/to/OfficeHomeDataset_10072016 \
        --source    Clipart \
        --target    "Real World" \
        --epochs    50 \
        --save_path checkpoints/dann_clipart2realworld.pth

All 4 domains: Art, Clipart, Product, Real World
All 65 classes are auto-detected from the folder structure.
"""

import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from data.officehome_dataset import (
    get_officehome_classes,
    get_officehome_source_loader,
    get_officehome_target_loader,
    infinite_loader,
    verify_officehome_setup,
)
from models.dann import DANN, DANNLoss, get_dann_alpha
from utils.metrics import AverageMeter


def parse_args():
    p = argparse.ArgumentParser(description="DANN pre-training on OfficeHome")
    p.add_argument("--data_root",   required=True,
                   help="Path to OfficeHomeDataset_10072016/")
    p.add_argument("--source",      default="Clipart",
                   help="Source domain. One of: Art, Clipart, Product, 'Real World'")
    p.add_argument("--target",      default="Real World",
                   help="Target domain. One of: Art, Clipart, Product, 'Real World'")
    p.add_argument("--config",      default="configs/config.yaml")
    p.add_argument("--epochs",      type=int, default=50)
    p.add_argument("--save_path",   default="checkpoints/dann_officehome.pth")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, name=""):
    model.eval()
    correct, total = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model.predict(imgs).argmax(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    acc = 100.0 * correct / total if total else 0.0
    if name:
        print(f"    {name}: {acc:.2f}%  ({correct}/{total})")
    return acc


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice : {device}")
    print(f"Source : {args.source}  →  Target : {args.target}\n")

    verify_officehome_setup(args.data_root)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    batch_size  = cfg["data"]["batch_size"]
    image_size  = cfg["data"]["image_size"]
    num_workers = args.num_workers

    # ── Auto-detect 65 classes ─────────────────────────────────────────────────
    classes     = get_officehome_classes(args.data_root)
    num_classes = len(classes)
    print(f"Detected {num_classes} classes: {classes[:5]} ... {classes[-3:]}\n")

    # ── Data loaders ───────────────────────────────────────────────────────────
    src_train_loader, src_val_loader = get_officehome_source_loader(
        args.data_root, args.source, classes,
        batch_size, image_size, num_workers)

    tgt_train_loader = get_officehome_target_loader(
        args.data_root, args.target, classes,
        batch_size, image_size, num_workers, eval_mode=False)

    tgt_eval_loader = get_officehome_target_loader(
        args.data_root, args.target, classes,
        batch_size, image_size, num_workers, eval_mode=True)

    tgt_iter = infinite_loader(tgt_train_loader)

    print(f"Source train : {len(src_train_loader.dataset)} images")
    print(f"Source val   : {len(src_val_loader.dataset)}   images")
    print(f"Target train : {len(tgt_train_loader.dataset)} images")
    print(f"Target eval  : {len(tgt_eval_loader.dataset)}  images\n")

    # ── Model ──────────────────────────────────────────────────────────────────
    model   = DANN(num_classes=num_classes, pretrained=True).to(device)
    loss_fn = DANNLoss(omega=cfg["dann"]["omega"])

    # Split LR: backbone fine-tunes slowly, heads train faster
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

    best_tgt_acc    = 0.0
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

        # ── Evaluation ─────────────────────────────────────────────────────────
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"\n  Epoch {epoch} results:")
            src_acc = evaluate(model, src_val_loader,  device,
                               f"  Source val  ({args.source})")
            tgt_acc = evaluate(model, tgt_eval_loader, device,
                               f"  Target eval ({args.target})")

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
                print(f"  ✓ Saved best model  target acc={best_tgt_acc:.2f}%"
                      f"  →  {args.save_path}")
        else:
            print(f"  Epoch {epoch:3d} | loss={loss_m.avg:.4f}  "
                  f"ce={ce_m.avg:.4f}  dom={dom_m.avg:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.5f}")

    print(f"\n✓ Done.  Best target ({args.target}) accuracy: {best_tgt_acc:.2f}%")
    print(f"  Checkpoint: {args.save_path}")


if __name__ == "__main__":
    args = parse_args()
    train(args)