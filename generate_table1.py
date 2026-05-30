import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

"""
generate_table1.py
------------------
Reproduces Table 1 from the paper after all checkpoints are ready.

Evaluates:
  - DANN baseline (clean + PGD robustness)
  - CAM+SPLR with Low / Mid / High / All attention levels

On three domain pairs:
  - Syn→Re   (VisDA)
  - Cl→Re    (OfficeHome: Clipart → Real World)
  - Ph→Ar    (PACS: Photo → Art Painting)

Prerequisites — run these first:
  1. python train_dann_visda.py      --visda_root ...   --save_path checkpoints/dann_visda.pth
  2. python train_dann_officehome.py --data_root  ...   --source Clipart --target "Real World"
                                     --save_path checkpoints/dann_oh_cl2re.pth
  3. python train_dann.py            --data_root  ...   --source photo   --target art_painting
                                     --save_path checkpoints/dann_pacs_ph2ar.pth

  4. python train_cam_splr.py --dataset visda      ... --attention_levels low  --save_path checkpoints/cam_splr_visda_low.pth
  5. python train_cam_splr.py --dataset visda      ... --attention_levels mid  --save_path checkpoints/cam_splr_visda_mid.pth
  6. python train_cam_splr.py --dataset visda      ... --attention_levels high --save_path checkpoints/cam_splr_visda_high.pth
  7. python train_cam_splr.py --dataset visda      ... --attention_levels all  --save_path checkpoints/cam_splr_visda_all.pth
  (repeat steps 4-7 for officehome and pacs)

Usage:
    python generate_table1.py \
        --visda_root   /path/to/VisDA \
        --oh_root      /path/to/OfficeHomeDataset_10072016 \
        --pacs_root    /path/to/pacs_data/pacs_data \
        --pacs_labels  /path/to/pacs_label \
        --ckpt_dir     /kaggle/working/checkpoints \
        --output       table1_results.txt
"""

import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.dann import DANN
from models.cam_splr import build_cam_splr_models
from utils.pgd import generate_eval_adversarial

# Dataset loaders
from data.visda_dataset   import get_visda_target_loader,       VISDA_CLASSES
from data.officehome_dataset import (get_officehome_classes,
                                     get_officehome_target_loader)
from data.dataset         import get_pacs_target_loader,         PACS_CLASSES


# ── Evaluation helpers ────────────────────────────────────────────────────────

@torch.no_grad()
def eval_clean(predict_fn, loader, device):
    correct, total = 0, 0
    for imgs, labels in tqdm(loader, desc="  clean", leave=False, ncols=70):
        imgs, labels = imgs.to(device), labels.to(device)
        preds = predict_fn(imgs).argmax(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total if total else 0.0


def eval_pgd(predict_fn, loader, device, epsilon, pgd_steps=20):
    correct, total = 0, 0
    for imgs, labels in tqdm(loader, desc=f"  pgd{pgd_steps}", leave=False, ncols=70):
        imgs, labels = imgs.to(device), labels.to(device)
        adv = generate_eval_adversarial(predict_fn, imgs, labels,
                                        epsilon, pgd_steps)
        with torch.no_grad():
            preds = predict_fn(adv).argmax(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total if total else 0.0


def get_predict_fn(model, is_targetnet=False):
    """Wrap model into a simple logit-returning callable."""
    if is_targetnet:
        def fn(x):
            logits, _ = model(x, attention_levels=None)
            return logits
    else:
        def fn(x):
            return model.predict(x)
    return fn


# ── Checkpoint loading ────────────────────────────────────────────────────────

def load_dann(ckpt_path, num_classes, device):
    model = DANN(num_classes=num_classes, pretrained=False).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    print(f"    Loaded DANN  ← {os.path.basename(ckpt_path)}")
    return model


def load_cam_splr(ckpt_path, num_classes, device):
    """Load a CAM+SPLR TargetNet from checkpoint."""
    # We need a dummy dann checkpoint to call build_cam_splr_models.
    # Instead, manually reconstruct TargetNet.
    from models.cam_splr import TargetNet
    from models.dann import DANN as _DANN

    dann = _DANN(num_classes=num_classes, pretrained=False).to(device)
    target_net = TargetNet(dann).to(device)

    state = torch.load(ckpt_path, map_location=device)
    target_net.load_state_dict(state["model_state_dict"])
    target_net.eval()
    print(f"    Loaded CAM+SPLR ← {os.path.basename(ckpt_path)}")
    return target_net


# ── Build eval loaders ────────────────────────────────────────────────────────

def build_eval_loaders(args, device):
    """Returns dict: pair_key → (eval_loader, num_classes, epsilon)"""
    loaders = {}

    # Syn→Re  (VisDA, ε=8/255 per paper Table 1)
    if args.visda_root:
        loader = get_visda_target_loader(
            args.visda_root, batch_size=64, image_size=224,
            num_workers=4, eval_mode=True)
        loaders["Syn→Re"] = (loader, len(VISDA_CLASSES), 8/255)
        print(f"  ✓ VisDA  Real eval: {len(loader.dataset)} images")

    # Cl→Re  (OfficeHome Clipart→Real World, ε=2/255)
    if args.oh_root:
        classes = get_officehome_classes(args.oh_root)
        loader  = get_officehome_target_loader(
            args.oh_root, "Real World", classes,
            batch_size=64, image_size=224, num_workers=4, eval_mode=True)
        loaders["Cl→Re"] = (loader, len(classes), 2/255)
        print(f"  ✓ OfficeHome  Real World eval: {len(loader.dataset)} images")

    # Ph→Ar  (PACS Photo→Art Painting, ε=2/255)
    if args.pacs_root and args.pacs_labels:
        loader, _ = get_pacs_target_loader(
            args.pacs_root, args.pacs_labels, "art_painting",
            batch_size=64, image_size=224, num_workers=4,
            shuffle=False, eval_mode=True)
        loaders["Ph→Ar"] = (loader, len(PACS_CLASSES), 2/255)
        print(f"  ✓ PACS  Art Painting eval: {len(loader.dataset)} images")

    return loaders


# ── Table rendering ───────────────────────────────────────────────────────────

def render_table(results):
    """
    results: dict
      {
        "DANN":              {"Syn→Re": (clean, pgd), "Cl→Re": ..., "Ph→Ar": ...},
        "CAM+SPLR (L-AT)":  {...},
        ...
      }
    """
    pairs   = ["Syn→Re", "Cl→Re", "Ph→Ar"]
    methods = ["DANN",
               "CAM+SPLR (L-AT)",
               "CAM+SPLR (M-AT)",
               "CAM+SPLR (H-AT)",
               "CAM+SPLR (A-AT)"]

    col_w  = 10
    name_w = 22

    # Header
    header1 = f"{'S → T':<{name_w}}" + "".join(
        f"{'':>{col_w}}  {p:<{col_w}}" for p in pairs)
    header2 = f"{'Method':<{name_w}}" + "".join(
        f"{'Clean':>{col_w}}  {'PGD':<{col_w}}" for _ in pairs)
    sep = "─" * (name_w + len(pairs) * (col_w * 2 + 4))

    lines = [sep, header1, header2, sep]

    for method in methods:
        row = f"{method:<{name_w}}"
        for pair in pairs:
            if pair in results.get(method, {}):
                clean, pgd = results[method][pair]
                clean_s = f"{clean:.1f}" if clean is not None else "—"
                pgd_s   = f"{pgd:.1f}"   if pgd   is not None else "—"
            else:
                clean_s = pgd_s = "—"
            row += f"{clean_s:>{col_w}}  {pgd_s:<{col_w}}"
        lines.append(row)

    lines.append(sep)

    # Paper reference row
    paper = {
        "DANN":             {"Syn→Re": (67.5, 0.3),  "Cl→Re": (68.0, 0.0), "Ph→Ar": (89.0, 0.0)},
        "CAM+SPLR (L-AT)":  {"Syn→Re": (64.9, 52.8), "Cl→Re": (59.2, 53.8),"Ph→Ar": (74.5, 67.5)},
        "CAM+SPLR (M-AT)":  {"Syn→Re": (66.1, 54.7), "Cl→Re": (61.1, 54.5),"Ph→Ar": (79.2, 69.9)},
        "CAM+SPLR (H-AT)":  {"Syn→Re": (67.4, 56.2), "Cl→Re": (63.3, 56.4),"Ph→Ar": (81.5, 72.6)},
        "CAM+SPLR (A-AT)":  {"Syn→Re": (69.5, 57.8), "Cl→Re": (65.8, 57.5),"Ph→Ar": (83.6, 74.5)},
    }
    lines.append("\n  (Paper reference values)")
    lines.append(sep)
    for method in methods:
        row = f"{method:<{name_w}}"
        for pair in pairs:
            clean, pgd = paper[method][pair]
            row += f"{clean:>{col_w}.1f}  {pgd:<{col_w}.1f}"
        lines.append(row)
    lines.append(sep)

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Generate Table 1")
    p.add_argument("--visda_root",  default=None)
    p.add_argument("--oh_root",     default=None,
                   help="Path to OfficeHomeDataset_10072016/")
    p.add_argument("--pacs_root",   default=None,
                   help="Path to pacs_data/pacs_data/")
    p.add_argument("--pacs_labels", default=None,
                   help="Path to pacs_label/")
    p.add_argument("--ckpt_dir",    default="checkpoints",
                   help="Folder containing all .pth checkpoint files")
    p.add_argument("--output",      default="table1_results.txt")
    p.add_argument("--pgd_steps",   type=int, default=20)
    return p.parse_args()


# Expected checkpoint filenames inside --ckpt_dir
CKPT_NAMES = {
    # DANN baselines
    "dann_visda":   "dann_visda.pth",
    "dann_oh":      "dann_oh_cl2re.pth",
    "dann_pacs":    "dann_pacs_ph2ar.pth",
    # CAM+SPLR variants
    "visda_low":    "cam_splr_visda_low.pth",
    "visda_mid":    "cam_splr_visda_mid.pth",
    "visda_high":   "cam_splr_visda_high.pth",
    "visda_all":    "cam_splr_visda_all.pth",
    "oh_low":       "cam_splr_oh_low.pth",
    "oh_mid":       "cam_splr_oh_mid.pth",
    "oh_high":      "cam_splr_oh_high.pth",
    "oh_all":       "cam_splr_oh_all.pth",
    "pacs_low":     "cam_splr_pacs_low.pth",
    "pacs_mid":     "cam_splr_pacs_mid.pth",
    "pacs_high":    "cam_splr_pacs_high.pth",
    "pacs_all":     "cam_splr_pacs_all.pth",
}


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    def ckpt(key):
        return os.path.join(args.ckpt_dir, CKPT_NAMES[key])

    def exists(key):
        path = ckpt(key)
        if not os.path.exists(path):
            print(f"  ⚠  Missing: {path} — will show '—' for this entry")
            return False
        return True

    print("\n── Building eval loaders ─────────────────────────────────")
    loaders = build_eval_loaders(args, device)

    if not loaders:
        print("No datasets configured. Pass at least one of "
              "--visda_root / --oh_root / --pacs_root")
        return

    # Map pair name → (dataset_key, num_classes, epsilon)
    pair_to_dataset = {
        "Syn→Re": ("visda", len(VISDA_CLASSES)),
        "Cl→Re":  ("oh",    None),           # num_classes resolved below
        "Ph→Ar":  ("pacs",  len(PACS_CLASSES)),
    }
    if args.oh_root:
        pair_to_dataset["Cl→Re"] = ("oh", len(get_officehome_classes(args.oh_root)))

    results = {m: {} for m in
               ["DANN","CAM+SPLR (L-AT)","CAM+SPLR (M-AT)",
                "CAM+SPLR (H-AT)","CAM+SPLR (A-AT)"]}

    # ── Evaluate each pair ─────────────────────────────────────────────────────
    for pair, (loader, num_classes, epsilon) in loaders.items():
        ds_key = pair_to_dataset[pair][0]
        print(f"\n{'═'*60}")
        print(f"  Pair: {pair}   ε={epsilon:.5f}   classes={num_classes}")
        print(f"{'═'*60}")

        # ── DANN baseline ──────────────────────────────────────────────────────
        dann_key = f"dann_{ds_key}"
        if exists(dann_key):
            print(f"\n  [DANN]")
            model   = load_dann(ckpt(dann_key), num_classes, device)
            fn      = get_predict_fn(model, is_targetnet=False)
            clean   = eval_clean(fn, loader, device)
            pgd     = eval_pgd(fn, loader, device, epsilon, args.pgd_steps)
            results["DANN"][pair] = (clean, pgd)
            print(f"    Clean={clean:.1f}%  PGD={pgd:.1f}%")
            del model

        # ── CAM+SPLR variants ──────────────────────────────────────────────────
        for level_key, method_name in [
            ("low",  "CAM+SPLR (L-AT)"),
            ("mid",  "CAM+SPLR (M-AT)"),
            ("high", "CAM+SPLR (H-AT)"),
            ("all",  "CAM+SPLR (A-AT)"),
        ]:
            ckpt_key = f"{ds_key}_{level_key}"
            if exists(ckpt_key):
                print(f"\n  [{method_name}]")
                model  = load_cam_splr(ckpt(ckpt_key), num_classes, device)
                fn     = get_predict_fn(model, is_targetnet=True)
                clean  = eval_clean(fn, loader, device)
                pgd    = eval_pgd(fn, loader, device, epsilon, args.pgd_steps)
                results[method_name][pair] = (clean, pgd)
                print(f"    Clean={clean:.1f}%  PGD={pgd:.1f}%")
                del model

    # ── Render and save table ──────────────────────────────────────────────────
    table = render_table(results)
    print(f"\n\n{'═'*70}")
    print("  TABLE 1 — Attention Map Ablation (Clean % / PGD-20 %)")
    print(f"{'═'*70}")
    print(table)

    with open(args.output, "w") as f:
        f.write("TABLE 1 — CAM+SPLR Attention Map Ablation\n")
        f.write("(reproduces Table 1 from the paper)\n\n")
        f.write(table)
    print(f"\n✓ Saved → {args.output}")


if __name__ == "__main__":
    main()