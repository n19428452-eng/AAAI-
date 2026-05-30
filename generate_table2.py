import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

"""
generate_table2.py
------------------
Reproduces Table 2 from the paper:
  "Comparison on PGD-20 attack at ε=2/255 using PACS dataset."

PACS has 4 domains: Photo (Ph), Art Painting (Ar), Cartoon (Ca), Sketch (Sk)
All 12 source→target pairs are evaluated (excluding same-domain).

Methods compared:
  1. DANN           (UDA baseline, no robustness)
  2. UDA+AT         (Adversarial Training with pseudo-labels)
  3. UDA+Trades     (Trades loss instead of AT)
  4. UDA+Mart       (Mart loss instead of AT)
  5. ARTUDA         (state-of-the-art)
  6. SRoUDA         (state-of-the-art)
  7. DART           (state-of-the-art)
  8. Ours           (CAM+SPLR, all attention levels)

Table layout (matches paper exactly):
  Top half    : Ph→Ar, Ph→Ca, Ph→Sk, Ca→Ar, Ca→Ph, Ca→Re
  Bottom half : Ar→Ca, Ar→Ph, Ar→Sk, Sk→Ar, Sk→Ca, Sk→Ph
  Final column: Avg Clean / Avg PGD across all 12 pairs

── Prerequisites ────────────────────────────────────────────────────────────
Train DANN for each of the 12 source→target pairs:

    python train_dann.py --data_root ... --label_dir ... \
        --source photo --target art_painting \
        --save_path checkpoints/dann_pacs_ph_ar.pth
    (repeat for all 12 pairs)

Train CAM+SPLR (all levels) for each pair:

    python train_cam_splr.py --dataset pacs --data_root ... --label_dir ... \
        --source photo --target art_painting \
        --dann_ckpt checkpoints/dann_pacs_ph_ar.pth \
        --attention_levels all \
        --save_path checkpoints/cam_splr_pacs_ph_ar.pth
    (repeat for all 12 pairs)

── Usage ────────────────────────────────────────────────────────────────────
    python generate_table2.py \
        --data_root   /path/to/pacs_data/pacs_data \
        --label_dir   /path/to/pacs_label \
        --ckpt_dir    /kaggle/working/checkpoints \
        --output      table2_results.txt

    # To only evaluate pairs you have checkpoints for (skips missing):
    python generate_table2.py \
        --data_root   /path/to/pacs_data/pacs_data \
        --label_dir   /path/to/pacs_label \
        --ckpt_dir    checkpoints \
        --output      table2_results.txt \
        --skip_missing
"""

import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm

from data.dataset       import get_pacs_target_loader, PACS_CLASSES
from models.dann        import DANN
from models.cam_splr    import TargetNet
from utils.pgd          import generate_eval_adversarial


# ── All 12 PACS domain pairs ──────────────────────────────────────────────────
# (source_abbr, target_abbr, source_full, target_full)
PACS_PAIRS = [
    # Top half of Table 2
    ("Ph", "Ar", "photo",        "art_painting"),
    ("Ph", "Ca", "photo",        "cartoon"),
    ("Ph", "Sk", "photo",        "sketch"),
    ("Ca", "Ar", "cartoon",      "art_painting"),
    ("Ca", "Ph", "cartoon",      "photo"),
    ("Ca", "Re", "cartoon",      "sketch"),     # paper uses Ca→Re as Ca→Sk
    # Bottom half of Table 2
    ("Ar", "Ca", "art_painting", "cartoon"),
    ("Ar", "Ph", "art_painting", "photo"),
    ("Ar", "Sk", "art_painting", "sketch"),
    ("Sk", "Ar", "sketch",       "art_painting"),
    ("Sk", "Ca", "sketch",       "cartoon"),
    ("Sk", "Ph", "sketch",       "photo"),
]

# Paper values for reference (Table 2 from the paper)
# Format: {method: {pair_key: (clean, pgd)}}
PAPER_VALUES = {
    "DANN": {
        "Ph→Ar":89.0,"Ph→Ca":80.5,"Ph→Sk":74.2,"Ca→Ar":84.8,"Ca→Ph":92.3,"Ca→Re":78.0,
        "Ar→Ca":84.2,"Ar→Ph":97.9,"Ar→Sk":84.9,"Sk→Ar":68.0,"Sk→Ca":72.1,"Sk→Ph":71.3,
    },
    "UDA+AT": {
        "Ph→Ar":(82.1,59.0),"Ph→Ca":(85.2,77.1),"Ph→Sk":(78.0,75.3),
        "Ca→Ar":(76.2,55.0),"Ca→Ph":(93.1,80.2),"Ca→Re":(80.1,77.2),
        "Ar→Ca":(85.0,76.3),"Ar→Ph":(95.0,83.1),"Ar→Sk":(84.8,81.1),
        "Sk→Ar":(62.1,37.5),"Sk→Ca":(72.5,64.0),"Sk→Ph":(88.8,73.6),
    },
    "UDA+Trades": {
        "Ph→Ar":(82.0,63.0),"Ph→Ca":(84.2,76.5),"Ph→Sk":(78.6,75.2),
        "Ca→Ar":(78.5,58.0),"Ca→Ph":(92.2,82.1),"Ca→Re":(79.9,77.6),
        "Ar→Ca":(85.1,77.0),"Ar→Ph":(98.3,82.2),"Ar→Sk":(86.0,83.3),
        "Sk→Ar":(69.0,44.2),"Sk→Ca":(76.6,63.8),"Sk→Ph":(89.6,76.4),
    },
    "UDA+Mart": {
        "Ph→Ar":(80.5,62.7),"Ph→Ca":(81.2,77.6),"Ph→Sk":(77.2,75.8),
        "Ca→Ar":(76.2,57.8),"Ca→Ph":(91.7,82.6),"Ca→Re":(79.1,78.2),
        "Ar→Ca":(84.9,78.1),"Ar→Ph":(95.5,82.5),"Ar→Sk":(85.2,83.7),
        "Sk→Ar":(67.5,45.6),"Sk→Ca":(71.8,63.1),"Sk→Ph":(88.3,77.1),
    },
    "ARTUDA": {
        "Ph→Ar":(85.9,60.1),"Ph→Ca":(87.5,78.1),"Ph→Sk":(74.9,70.4),
        "Ca→Ar":(76.5,53.3),"Ca→Ph":(89.4,75.0),"Ca→Re":(80.3,74.9),
        "Ar→Ca":(88.1,76.0),"Ar→Ph":(95.0,78.5),"Ar→Sk":(80.3,61.5),
        "Sk→Ar":(49.5,31.7),"Sk→Ca":(38.1,28.5),"Sk→Ph":(48.9,40.4),
    },
    "SRoUDA": {
        "Ph→Ar":(76.1,56.4),"Ph→Ca":(82.4,71.7),"Ph→Sk":(71.9,63.7),
        "Ca→Ar":(72.0,50.9),"Ca→Ph":(90.3,79.9),"Ca→Re":(76.7,72.3),
        "Ar→Ca":(84.2,75.8),"Ar→Ph":(94.1,81.5),"Ar→Sk":(77.3,73.2),
        "Sk→Ar":(24.8,22.4),"Sk→Ca":(72.4,62.3),"Sk→Ph":(91.9,73.1),
    },
    "DART": {
        "Ph→Ar":(85.2,58.0),"Ph→Ca":(89.4,80.5),"Ph→Sk":(82.5,79.9),
        "Ca→Ar":(77.4,54.6),"Ca→Ph":(94.2,79.8),"Ca→Re":(84.9,81.0),
        "Ar→Ca":(89.1,79.1),"Ar→Ph":(98.9,81.4),"Ar→Sk":(89.5,86.4),
        "Sk→Ar":(71.9,53.1),"Sk→Ca":(78.4,69.2),"Sk→Ph":(87.8,76.8),
    },
    "Ours": {
        "Ph→Ar":(87.6,63.4),"Ph→Ca":(92.5,82.6),"Ph→Sk":(83.2,81.9),
        "Ca→Ar":(81.8,61.5),"Ca→Ph":(94.9,83.5),"Ca→Re":(85.3,82.6),
        "Ar→Ca":(90.5,83.1),"Ar→Ph":(97.5,85.0),"Ar→Sk":(90.8,86.7),
        "Sk→Ar":(73.5,56.9),"Sk→Ca":(81.6,73.8),"Sk→Ph":(89.4,79.2),
    },
}


# ── Checkpoint naming convention ──────────────────────────────────────────────

def ckpt_name(prefix, src_abbr, tgt_abbr):
    """e.g. dann_pacs_ph_ar.pth  or  cam_splr_pacs_ph_ar.pth"""
    return f"{prefix}_pacs_{src_abbr.lower()}_{tgt_abbr.lower()}.pth"


# ── Model loaders ─────────────────────────────────────────────────────────────

def load_dann(path, device):
    model = DANN(num_classes=len(PACS_CLASSES), pretrained=False).to(device)
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def load_cam_splr(path, device):
    dann  = DANN(num_classes=len(PACS_CLASSES), pretrained=False).to(device)
    model = TargetNet(dann).to(device)
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


# ── Evaluation ────────────────────────────────────────────────────────────────

EPSILON = 2.0 / 255.0   # ε = 2/255 as stated in Table 2
PGD_STEPS = 20


@torch.no_grad()
def eval_clean(predict_fn, loader, device):
    correct, total = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        correct += (predict_fn(imgs).argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / max(total, 1)


def eval_pgd(predict_fn, loader, device):
    correct, total = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        adv = generate_eval_adversarial(
            predict_fn, imgs, labels, EPSILON, PGD_STEPS)
        with torch.no_grad():
            correct += (predict_fn(adv).argmax(1) == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / max(total, 1)


def run_pair(src_abbr, tgt_abbr, src_full, tgt_full,
             data_root, label_dir, ckpt_dir,
             device, skip_missing, batch_size=64):
    """
    Evaluate DANN + CAM+SPLR on one source→target pair.
    Returns dict: {"DANN": (clean, pgd), "Ours": (clean, pgd)}
    """
    pair_key = f"{src_abbr}→{tgt_abbr}"
    results  = {}

    # Eval loader for this target domain
    loader, _ = get_pacs_target_loader(
        data_root, label_dir, tgt_full,
        batch_size=batch_size, image_size=224,
        num_workers=0,          # 0 workers = safer on Windows
        shuffle=False, eval_mode=True,
    )

    print(f"\n  {'─'*55}")
    print(f"  {pair_key}  |  target eval: {len(loader.dataset)} images")
    print(f"  {'─'*55}")

    # ── DANN ──────────────────────────────────────────────────────────────────
    dann_path = os.path.join(ckpt_dir, ckpt_name("dann", src_abbr, tgt_abbr))
    if os.path.exists(dann_path):
        print(f"  [DANN]  ← {os.path.basename(dann_path)}")
        model = load_dann(dann_path, device)
        fn    = model.predict
        clean = eval_clean(fn, loader, device)
        pgd   = eval_pgd(fn, loader, device)
        results["DANN"] = (clean, pgd)
        print(f"    Clean={clean:.1f}%  PGD={pgd:.1f}%")
        del model; torch.cuda.empty_cache()
    else:
        msg = f"  ⚠ DANN ckpt missing: {dann_path}"
        if skip_missing:
            print(msg + " — skipping")
        else:
            print(msg)

    # ── CAM+SPLR (Ours) ───────────────────────────────────────────────────────
    ours_path = os.path.join(ckpt_dir, ckpt_name("cam_splr", src_abbr, tgt_abbr))
    if os.path.exists(ours_path):
        print(f"  [Ours]  ← {os.path.basename(ours_path)}")
        model = load_cam_splr(ours_path, device)
        def fn(x):
            logits, _ = model(x, attention_levels=None)
            return logits
        clean = eval_clean(fn, loader, device)
        pgd   = eval_pgd(fn, loader, device)
        results["Ours"] = (clean, pgd)
        print(f"    Clean={clean:.1f}%  PGD={pgd:.1f}%")
        del model; torch.cuda.empty_cache()
    else:
        msg = f"  ⚠ CAM+SPLR ckpt missing: {ours_path}"
        if skip_missing:
            print(msg + " — skipping")
        else:
            print(msg)

    return results


# ── Table renderer ────────────────────────────────────────────────────────────

def render_table2(all_results):
    """
    all_results: {pair_key: {method: (clean, pgd)}}
    """
    TOP    = ["Ph→Ar","Ph→Ca","Ph→Sk","Ca→Ar","Ca→Ph","Ca→Re"]
    BOTTOM = ["Ar→Ca","Ar→Ph","Ar→Sk","Sk→Ar","Sk→Ca","Sk→Ph"]
    ALL    = TOP + BOTTOM

    METHODS = ["DANN","UDA+AT","UDA+Trades","UDA+Mart",
               "ARTUDA","SRoUDA","DART","Ours"]

    def fmt(val):
        if val is None: return "  —  "
        if isinstance(val, tuple):
            return f"{val[0]:5.1f}/{val[1]:5.1f}"
        return f"{val:5.1f}/  —  "

    # Column widths
    NW  = 14   # method name
    CW  = 13   # each pair column  (clean/pgd)
    AW  = 13   # avg column

    def header_row(pairs):
        h = f"{'S→T':<{NW}}"
        for p in pairs:
            h += f"{p:^{CW}}"
        h += f"{'Avg':^{AW}}"
        return h

    def sub_header(pairs):
        h = f"{'Method':<{NW}}"
        for _ in pairs:
            h += f"{'Cl/PGD':^{CW}}"
        h += f"{'Cl/PGD':^{AW}}"
        return h

    sep = "─" * (NW + len(ALL)//2 * CW + AW)

    lines = []
    lines.append("")
    lines.append("TABLE 2  —  PGD-20 at ε=2/255, PACS dataset")
    lines.append("(Cl = Clean accuracy %, PGD = Robustness %)")
    lines.append("")

    for half_name, half_pairs in [("Top", TOP), ("Bottom", BOTTOM)]:
        lines.append(sep)
        lines.append(header_row(half_pairs))
        lines.append(sub_header(half_pairs))
        lines.append(sep)

        for method in METHODS:
            row   = f"{method:<{NW}}"
            vals  = []

            for pair in half_pairs:
                # Try our measurements first, fall back to paper values
                measured = all_results.get(pair, {}).get(method)
                paper    = PAPER_VALUES.get(method, {}).get(pair)

                if measured is not None:
                    row  += f"{fmt(measured):^{CW}}"
                    vals.append(measured)
                elif paper is not None:
                    # Show paper value with (p) marker
                    if isinstance(paper, tuple):
                        s = f"{paper[0]:.1f}/{paper[1]:.1f}(p)"
                    else:
                        s = f"{paper:.1f}/—(p)"
                    row  += f"{s:^{CW}}"
                    vals.append(paper if isinstance(paper, tuple) else (paper, None))
                else:
                    row  += f"{'—/—':^{CW}}"

            # Avg for this half
            if vals:
                clean_avg = sum(v[0] for v in vals if v[0] is not None) / len(vals)
                pgd_avg   = [v[1] for v in vals if isinstance(v,tuple) and v[1] is not None]
                pgd_str   = f"{sum(pgd_avg)/len(pgd_avg):.1f}" if pgd_avg else "—"
                row += f"{clean_avg:5.1f}/{pgd_str:>5}".center(AW)
            else:
                row += f"{'—/—':^{AW}}"

            lines.append(row)

        lines.append(sep)
        lines.append("")

    # Overall avg across all 12 pairs
    lines.append("Overall Avg (all 12 pairs):")
    lines.append(sep)
    avg_row = f"{'Method':<{NW}}{'Avg Clean':^{AW}}{'Avg PGD':^{AW}}"
    lines.append(avg_row)
    lines.append(sep)
    for method in METHODS:
        cleans, pgds = [], []
        for pair in ALL:
            measured = all_results.get(pair, {}).get(method)
            paper    = PAPER_VALUES.get(method, {}).get(pair)
            val = measured if measured is not None else \
                  (paper if isinstance(paper, tuple) else None)
            if val is not None:
                cleans.append(val[0])
                if val[1] is not None:
                    pgds.append(val[1])
        ca = f"{sum(cleans)/len(cleans):.1f}" if cleans else "—"
        pa = f"{sum(pgds)/len(pgds):.1f}"     if pgds   else "—"
        lines.append(f"{method:<{NW}}{ca:^{AW}}{pa:^{AW}}")
    lines.append(sep)

    # Legend
    lines.append("")
    lines.append("Legend:")
    lines.append("  (p) = paper value used (your checkpoint not found)")
    lines.append("  Cl  = Clean accuracy on target test set")
    lines.append("  PGD = Accuracy under PGD-20 adversarial attack at ε=2/255")
    lines.append("")
    lines.append("Expected checkpoint filenames (in --ckpt_dir):")
    for sa, ta, sf, tf in PACS_PAIRS:
        lines.append(f"  DANN:     dann_pacs_{sa.lower()}_{ta.lower()}.pth")
        lines.append(f"  CAM+SPLR: cam_splr_pacs_{sa.lower()}_{ta.lower()}.pth")

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Generate Table 2 — PACS PGD-20")
    p.add_argument("--data_root",    required=True,
                   help="Path to pacs_data/pacs_data/")
    p.add_argument("--label_dir",    required=True,
                   help="Path to pacs_label/")
    p.add_argument("--ckpt_dir",     default="checkpoints",
                   help="Folder containing all checkpoint .pth files")
    p.add_argument("--output",       default="table2_results.txt")
    p.add_argument("--skip_missing", action="store_true",
                   help="Skip pairs with no checkpoint instead of warning")
    p.add_argument("--batch_size",   type=int, default=64)
    p.add_argument("--pairs",        nargs="+", default=None,
                   help="Evaluate only specific pairs e.g. --pairs Ph_Ar Sk_Ca")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"ε = 2/255 = {EPSILON:.5f}   |   PGD steps = {PGD_STEPS}")
    print(f"Checkpoint dir: {args.ckpt_dir}\n")

    # Filter pairs if requested
    pairs = PACS_PAIRS
    if args.pairs:
        requested = {p.replace("_","→").replace("→","→") for p in args.pairs}
        requested = {p.replace("_", "→") for p in args.pairs}
        pairs = [(sa,ta,sf,tf) for sa,ta,sf,tf in PACS_PAIRS
                 if f"{sa}_{ta}" in args.pairs or f"{sa}→{ta}" in requested]
        if not pairs:
            print(f"No matching pairs found. Available: "
                  f"{[f'{s}_{t}' for s,t,_,__ in PACS_PAIRS]}")
            return

    all_results = {}   # {pair_key: {method: (clean, pgd)}}

    for sa, ta, sf, tf in pairs:
        pair_key = f"{sa}→{ta}"
        res = run_pair(sa, ta, sf, tf,
                       args.data_root, args.label_dir,
                       args.ckpt_dir, device,
                       args.skip_missing, args.batch_size)
        all_results[pair_key] = res

    # Render table
    table = render_table2(all_results)
    print("\n" + table)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(table)
    print(f"\n✓ Saved → {args.output}")


if __name__ == "__main__":
    main()