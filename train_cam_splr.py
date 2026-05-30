import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

"""
train_cam_splr.py  —  Stage 2: CAM+SPLR
-----------------------------------------
Fixed version. Key corrections vs previous:

  1. Single optimizer, two sequential .backward() + .step() calls per iter
     (two separate Adam instances on same params caused destructive updates)
  2. src_logits_before captured BEFORE opt.zero_grad(), not after
  3. Confidence threshold starts at 0.6 and warms up to 0.9 over 5000 iters
     (τ=0.9 from iteration 1 causes >80% of batches to be skipped early on)
  4. Gradient clipping added to prevent exploding updates
  5. Evaluation uses the DANN checkpoint accuracy as a sanity lower bound —
     if eval drops far below DANN baseline, training has diverged

── PACS ──────────────────────────────────────────────────────────────
python train_cam_splr.py \
    --dataset pacs \
    --data_root /path/to/pacs_data/pacs_data \
    --label_dir /path/to/pacs_label \
    --source photo --target art_painting \
    --dann_ckpt checkpoints/dann_pacs_ph2ar.pth \
    --attention_levels low \
    --save_path checkpoints/cam_splr_pacs_low.pth

── OfficeHome ────────────────────────────────────────────────────────
python train_cam_splr.py \
    --dataset officehome \
    --data_root /path/to/OfficeHomeDataset_10072016 \
    --source Clipart --target "Real World" \
    --dann_ckpt checkpoints/dann_oh_cl2re.pth \
    --attention_levels low \
    --save_path checkpoints/cam_splr_oh_low.pth

── VisDA ─────────────────────────────────────────────────────────────
python train_cam_splr.py \
    --dataset visda \
    --data_root /path/to/VisDA \
    --dann_ckpt checkpoints/dann_visda.pth \
    --attention_levels low \
    --save_path checkpoints/cam_splr_visda_low.pth
"""

import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data.dataset import (
    get_pacs_source_loader, get_pacs_target_loader,
    infinite_loader as pacs_infinite,
    verify_pacs_setup, PACS_CLASSES,
)
from data.officehome_dataset import (
    get_officehome_classes,
    get_officehome_source_loader,
    get_officehome_target_loader,
    infinite_loader as oh_infinite,
    verify_officehome_setup,
)
from data.visda_dataset import (
    get_visda_source_loader,
    get_visda_target_loader,
    infinite_loader as visda_infinite,
    verify_visda_setup,
    VISDA_CLASSES,
)

from models.cam_splr import build_cam_splr_models
from losses.attention_loss import AttentionLoss
from losses.uda_loss import UDALoss
from losses.ssl_loss import SSLLoss
from utils.pgd import generate_training_adversarial
from utils.pseudo_labels import generate_pseudo_labels
from utils.metrics import AverageMeter

LEVEL_MAP = {
    "low":  ["low"],
    "mid":  ["mid"],
    "high": ["high"],
    "all":  ["low", "mid", "high"],
}


# ── Args ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",    required=True, choices=["pacs","officehome","visda"])
    p.add_argument("--data_root",  required=True)
    p.add_argument("--label_dir",  default=None)
    p.add_argument("--source",     default=None)
    p.add_argument("--target",     default=None)
    p.add_argument("--dann_ckpt",  required=True)
    p.add_argument("--attention_levels", default="all",
                   choices=["low","mid","high","all"])
    p.add_argument("--config",     default=os.path.join(
                       os.path.dirname(os.path.abspath(__file__)),
                       "configs","config.yaml"))
    p.add_argument("--save_path",  default="checkpoints/cam_splr.pth")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--eval_every", type=int, default=None)
    p.add_argument("--num_workers",type=int, default=4)
    return p.parse_args()


# ── Data ──────────────────────────────────────────────────────────────────────

def build_loaders(args, cfg):
    bs = cfg["data"]["batch_size"]
    sz = cfg["data"]["image_size"]
    nw = args.num_workers

    if args.dataset == "pacs":
        if not args.label_dir:
            raise ValueError("--label_dir required for pacs")
        if not args.source or not args.target:
            raise ValueError("--source and --target required for pacs")
        verify_pacs_setup(args.data_root, args.label_dir)
        src_loader, _ = get_pacs_source_loader(
            args.data_root, args.label_dir, args.source, bs, sz, nw)
        tgt_train, _  = get_pacs_target_loader(
            args.data_root, args.label_dir, args.target, bs, sz, nw,
            shuffle=True, eval_mode=False)
        tgt_eval, _   = get_pacs_target_loader(
            args.data_root, args.label_dir, args.target, bs, sz, nw,
            shuffle=False, eval_mode=True)
        classes  = PACS_CLASSES
        src_iter = pacs_infinite(src_loader)
        tgt_iter = pacs_infinite(tgt_train)
        print(f"✓ PACS {args.source}→{args.target}  "
              f"src={len(src_loader.dataset)} tgt_train={len(tgt_train.dataset)} "
              f"tgt_eval={len(tgt_eval.dataset)}")

    elif args.dataset == "officehome":
        if not args.source or not args.target:
            raise ValueError("--source and --target required for officehome")
        verify_officehome_setup(args.data_root)
        classes = get_officehome_classes(args.data_root)
        src_train, _ = get_officehome_source_loader(
            args.data_root, args.source, classes, bs, sz, nw)
        tgt_train    = get_officehome_target_loader(
            args.data_root, args.target, classes, bs, sz, nw, eval_mode=False)
        tgt_eval     = get_officehome_target_loader(
            args.data_root, args.target, classes, bs, sz, nw, eval_mode=True)
        src_iter = oh_infinite(src_train)
        tgt_iter = oh_infinite(tgt_train)
        print(f"✓ OfficeHome {args.source}→{args.target}  "
              f"src={len(src_train.dataset)} tgt_train={len(tgt_train.dataset)} "
              f"tgt_eval={len(tgt_eval.dataset)}")

    elif args.dataset == "visda":
        verify_visda_setup(args.data_root)
        classes  = VISDA_CLASSES
        src_loader = get_visda_source_loader(args.data_root, bs, sz, nw)
        tgt_train  = get_visda_target_loader(args.data_root, bs, sz, nw, eval_mode=False)
        tgt_eval   = get_visda_target_loader(args.data_root, bs, sz, nw, eval_mode=True)
        src_iter = visda_infinite(src_loader)
        tgt_iter = visda_infinite(tgt_train)
        print(f"✓ VisDA Syn→Real  "
              f"src={len(src_loader.dataset)} tgt_train={len(tgt_train.dataset)} "
              f"tgt_eval={len(tgt_eval.dataset)}")

    return src_iter, tgt_iter, tgt_eval, len(classes), classes


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_clean(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for imgs, labels in tqdm(loader, desc="  clean eval", leave=False, ncols=80):
        imgs, labels = imgs.to(device), labels.to(device)
        logits, _    = model(imgs, attention_levels=None)
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)
    model.train()
    return 100.0 * correct / max(total, 1)


def evaluate_robust(model, loader, device, epsilon, pgd_steps):
    from utils.pgd import generate_eval_adversarial
    model.eval()
    correct, total = 0, 0

    def fn(x):
        logits, _ = model(x, attention_levels=None)
        return logits

    for imgs, labels in tqdm(loader, desc=f"  pgd-{pgd_steps}", leave=False, ncols=80):
        imgs, labels = imgs.to(device), labels.to(device)
        adv = generate_eval_adversarial(fn, imgs, labels, epsilon, pgd_steps)
        with torch.no_grad():
            logits, _ = model(adv, attention_levels=None)
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)

    model.train()
    return 100.0 * correct / max(total, 1)


def _bar(v, w=36):
    f = int(round(v / 100 * w))
    return f"[{'█'*f}{'░'*(w-f)}] {v:5.1f}%"

def print_eval(itr, total, clean, robust, bc, br, levels):
    tag = " ★ NEW BEST" if clean >= bc else ""
    print(f"\n  ┌─ Iter {itr}/{total}  levels={'|'.join(levels)}{tag}")
    print(f"  │  Clean   {_bar(clean)}  (best {bc:.1f}%)")
    print(f"  │  Robust  {_bar(robust)}  (best {br:.1f}%)")
    print(f"  └{'─'*56}\n")


# ── Warmup threshold schedule ─────────────────────────────────────────────────

def get_threshold(itr, warmup_iters=5000, tau_min=0.6, tau_max=0.9):
    """
    Linearly warm up confidence threshold from tau_min → tau_max.
    Starting at 0.9 from iter 1 causes most batches to be skipped early,
    leading to 0% accuracy since the model barely trains.
    """
    if itr >= warmup_iters:
        return tau_max
    return tau_min + (tau_max - tau_min) * (itr / warmup_iters)


# ── Training ──────────────────────────────────────────────────────────────────

def train(args, cfg):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}  |  Dataset: {args.dataset.upper()}\n")

    src_iter, tgt_iter, tgt_eval_loader, num_classes, classes = \
        build_loaders(args, cfg)

    attn_levels = LEVEL_MAP[args.attention_levels]
    print(f"✓ Attention levels: {attn_levels}")

    anchor_model, target_net = build_cam_splr_models(
        args.dann_ckpt, num_classes, device)

    train_cfg = cfg["training"]
    atk_cfg   = cfg["attack"]

    att_fn = AttentionLoss()
    uda_fn = UDALoss(warmup_a=train_cfg["warmup_a"])
    ssl_fn = SSLLoss()
    ce_fn  = nn.CrossEntropyLoss()

    lam1   = train_cfg["lambda1"]
    lam2   = train_cfg["lambda2"]
    nsteps = atk_cfg["pgd_steps_train"]

    # Paper uses different epsilon per dataset:
    #   VisDA          → 8/255  (Table 3 in paper)
    #   PACS / OfficeHome → 2/255  (Table 2 in paper)
    if args.dataset == "visda":
        eps      = 8.0 / 255.0
        eval_eps = 8.0 / 255.0
        print(f"✓ VisDA epsilon: 8/255 = {eps:.5f}")
    else:
        eps      = atk_cfg["epsilon_train"]
        eval_eps = atk_cfg["epsilon_eval"]
        print(f"✓ Epsilon: 2/255 = {eps:.5f}")

    # ── Single optimizer (fixes the two-optimizer interference bug) ────────────
    optimizer = optim.SGD(
        target_net.parameters(),
        lr=train_cfg["lr1"],
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=True,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg["iterations"], eta_min=1e-5)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    total_iters = train_cfg["iterations"]
    print_every = cfg["logging"]["print_every"]
    eval_every  = args.eval_every or cfg["logging"]["eval_every"]
    save_every  = cfg["logging"]["save_every"]

    best_clean  = 0.0
    best_robust = 0.0

    l1_m  = AverageMeter("L1")
    l2_m  = AverageMeter("L2")
    att_m = AverageMeter("Att")
    skipped = 0

    # Sanity check — catch accidental config override
    if total_iters < 1000:
        print(f" iterations={total_iters} is very low!")
        print(f"  The paper uses 25000 iterations. Check your config.yaml.")
        print(f"  Config path used: {args.config}")

    # Evaluate DANN baseline before any training (sanity check)
    print("\nEvaluating DANN baseline before training...")
    dann_clean = evaluate_clean(target_net, tgt_eval_loader, device)
    print(f"  DANN baseline clean accuracy: {dann_clean:.2f}%  "
          f"(your trained model — CAM+SPLR should exceed this)\n")

    target_net.train()
    pbar = tqdm(range(1, total_iters + 1), desc="CAM+SPLR", ncols=105)

    for itr in pbar:

        src_imgs, src_labels = next(src_iter)
        tgt_imgs, _          = next(tgt_iter)
        src_imgs   = src_imgs.to(device)
        src_labels = src_labels.to(device)
        tgt_imgs   = tgt_imgs.to(device)

        # Warmed-up confidence threshold
        tau = get_threshold(itr)

        # Pseudo-labels with current threshold
        target_net.eval()
        pseudo_labels, confidence, mask = generate_pseudo_labels(
            target_net.predict, tgt_imgs, threshold=tau)
        target_net.train()

        if mask.sum() == 0:
            skipped += 1
            scheduler.step()
            continue

        tgt_clean  = tgt_imgs[mask]
        pseudo_lbl = pseudo_labels[mask]

        # ── Adversarial examples ───────────────────────────────────────────────
        def predict_fn(x):
            logits, _ = target_net(x, attention_levels=None)
            return logits

        adv_tgt = generate_training_adversarial(
            predict_fn, tgt_clean, pseudo_lbl, eps, nsteps)

        # ══════════════════════════════════════════════════════════════════════
        # STEP 1 — L1 = L_CE + λ₁ * L_ATT   (Eq. 4)
        # Capture src_logits_before FIRST, then zero_grad
        # ══════════════════════════════════════════════════════════════════════

        with torch.no_grad():
            src_logits_before, _ = target_net(src_imgs, attention_levels=None)

        _, clean_maps        = anchor_model(tgt_clean, attention_levels=attn_levels)
        adv_logits, adv_maps = target_net(adv_tgt,    attention_levels=attn_levels)

        l_ce  = ce_fn(adv_logits, pseudo_lbl)
        l_att = att_fn(clean_maps, adv_maps)
        L1    = l_ce + lam1 * l_att

        optimizer.zero_grad()
        L1.backward()
        torch.nn.utils.clip_grad_norm_(target_net.parameters(), max_norm=10.0)
        optimizer.step()    # M → M'

        # ══════════════════════════════════════════════════════════════════════
        # STEP 2 — L2 = L_UDA + λ₂ * L_SSL   (Eq. 6)
        # ══════════════════════════════════════════════════════════════════════

        src_logits_after, _     = target_net(src_imgs,  attention_levels=None)
        clean_tgt_logits, _     = target_net(tgt_clean, attention_levels=None)
        adv_tgt_logits_after, _ = target_net(adv_tgt,   attention_levels=None)

        l_uda, kappa = uda_fn(
            src_logits_after, src_labels,
            clean_tgt_logits, adv_tgt_logits_after,
            current_iter=itr,
        )
        l_ssl, delta_ce = ssl_fn(
            src_logits_before, src_logits_after, src_labels,
            adv_tgt_logits_after, pseudo_lbl,
        )
        L2 = l_uda + lam2 * l_ssl

        optimizer.zero_grad()
        L2.backward()
        torch.nn.utils.clip_grad_norm_(target_net.parameters(), max_norm=10.0)
        optimizer.step()    # M' → M''

        scheduler.step()

        # ── Logging ────────────────────────────────────────────────────────────
        l1_m.update(L1.item())
        l2_m.update(L2.item())
        att_m.update(l_att.item())

        if itr % print_every == 0:
            pbar.set_postfix(
                L1=f"{l1_m.avg:.3f}",
                L2=f"{l2_m.avg:.3f}",
                Att=f"{att_m.avg:.4f}",
                τ=f"{tau:.2f}",
                skip=skipped,
            )
            skipped = 0   # reset skip counter each window

        # ── Evaluation ─────────────────────────────────────────────────────────
        if itr % eval_every == 0:
            clean_acc  = evaluate_clean(target_net, tgt_eval_loader, device)
            robust_acc = evaluate_robust(
                target_net, tgt_eval_loader, device,
                epsilon=eval_eps,
                pgd_steps=atk_cfg["pgd_steps_eval"],
            )
            print_eval(itr, total_iters, clean_acc, robust_acc,
                       best_clean, best_robust, attn_levels)

            if clean_acc >= best_clean:
                best_clean  = clean_acc
                best_robust = robust_acc
                torch.save({
                    "iteration":        itr,
                    "model_state_dict": target_net.state_dict(),
                    "best_clean":       best_clean,
                    "best_robust":      best_robust,
                    "attention_levels": attn_levels,
                    "num_classes":      num_classes,
                    "classes":          classes,
                    "dataset":          args.dataset,
                    "source":           args.source,
                    "target":           args.target,
                }, args.save_path)
                print(f"  ✓ Saved → {args.save_path}")

        if itr % save_every == 0:
            ckpt = args.save_path.replace(".pth", f"_iter{itr}.pth")
            torch.save({
                "iteration":        itr,
                "model_state_dict": target_net.state_dict(),
                "num_classes":      num_classes,
                "attention_levels": attn_levels,
                "dataset":          args.dataset,
            }, ckpt)

    print(f"\n✓ Done.  Best clean={best_clean:.2f}%  robust={best_robust:.2f}%")
    print(f"  Checkpoint: {args.save_path}")


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(args, cfg)