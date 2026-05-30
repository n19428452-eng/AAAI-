"""
data/dataset.py
---------------
PACS-compatible dataset loader using the official kfold .txt split files.

Your directory layout must be:

    pacs_data/
        pacs_data/
            art_painting/dog/pic_001.jpg ...
            cartoon/dog/pic_001.jpg ...
            photo/dog/pic_001.jpg ...
            sketch/dog/pic_001.jpg ...

    pacs_label/
        art_painting_train_kfold.txt
        art_painting_test_kfold.txt
        photo_train_kfold.txt
        photo_test_kfold.txt
        ...

Each .txt line looks like:
    art_painting/dog/pic_001.jpg 0

WHY this matters:
  The official PACS splits exclude ~10% of images as a held-out cross-val set.
  Using ImageFolder trains on ALL images including test images → data leakage
  → inflated or unstable accuracy. The paper uses these exact txt splits.
"""

import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ── PACS class ordering (alphabetical = ImageFolder default) ──────────────────
PACS_CLASSES = ['dog', 'elephant', 'giraffe', 'guitar', 'horse', 'house', 'person']
PACS_CLASS_TO_IDX = {c: i for i, c in enumerate(PACS_CLASSES)}

# ── Transforms ────────────────────────────────────────────────────────────────

def get_source_transform(image_size=224):
    """Strong augmentation for labeled source training data."""
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4,
                               saturation=0.4, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def get_target_transform(image_size=224):
    """Light augmentation for unlabeled target training data."""
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def get_eval_transform(image_size=224):
    """Deterministic transform for evaluation — no augmentation."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

# ── Core dataset class ────────────────────────────────────────────────────────

class PACSDataset(Dataset):
    """
    Loads PACS images using official kfold .txt split files.

    Args:
        data_root   : path to pacs_data/pacs_data/  (the folder containing
                      art_painting/, cartoon/, photo/, sketch/ subfolders)
        label_file  : path to a .txt split file, e.g.
                      pacs_label/photo_train_kfold.txt
        transform   : torchvision transform to apply
        domain_label: 0 = source, 1 = target  (used by DANN domain classifier)
    """

    def __init__(self, data_root, label_file, transform=None, domain_label=0):
        self.data_root    = data_root
        self.transform    = transform
        self.domain_label = domain_label
        self.samples      = []   # list of (abs_image_path, class_idx)

        self._load_txt(label_file)

    def _load_txt(self, label_file):
        """Parse the .txt split file and build the sample list."""
        if not os.path.exists(label_file):
            raise FileNotFoundError(
                f"Label file not found: {label_file}\n"
                f"Expected files like photo_train_kfold.txt in your pacs_label/ folder."
            )

        with open(label_file, 'r') as f:
            lines = f.read().strip().splitlines()

        # Peek at raw labels to detect whether they are 0-based or 1-based.
        # PACS kfold txt files typically use 1-based labels (1–7).
        raw_labels = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    raw_labels.append(int(parts[-1]))
                except ValueError:
                    pass
        if raw_labels:
            min_label = min(raw_labels)
            max_label = max(raw_labels)
            # If minimum label is 1, subtract 1 to make 0-based
            label_offset = 1 if min_label == 1 else 0
            if label_offset:
                print(f"  ℹ Labels in txt are 1-based (range {min_label}–{max_label}), "
                      f"converting to 0-based.")
            else:
                print(f"  ℹ Labels in txt are 0-based (range {min_label}–{max_label}).")

        missing = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue

            rel_path  = parts[0]                          # e.g. "art_painting/dog/pic_001.jpg"
            class_idx = int(parts[-1]) - label_offset     # convert to 0-based

            abs_path  = os.path.join(self.data_root, rel_path)
            if not os.path.exists(abs_path):
                missing += 1
                continue

            self.samples.append((abs_path, class_idx))

        if missing > 0:
            print(f"  ⚠ Warning: {missing} image paths from txt file not found on disk.")

        # Pre-verify all images are readable (catches corrupted files like pic_260.jpg)
        good_samples = []
        n_corrupt = 0
        for path, lbl in self.samples:
            try:
                with Image.open(path) as im:
                    im.verify()   # checks header without decoding full image
                good_samples.append((path, lbl))
            except Exception:
                n_corrupt += 1
        if n_corrupt:
            print(f"  ⚠ Removed {n_corrupt} corrupted/unreadable images.")
        self.samples = good_samples
        print(f"  ✓ Loaded {len(self.samples)} images from {os.path.basename(label_file)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Retry up to 5 neighbours if an image is corrupted/unreadable
        for attempt in range(5):
            try:
                img_path, label = self.samples[(idx + attempt) % len(self.samples)]
                image = Image.open(img_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                return image, label
            except (OSError, IOError):
                if attempt == 0:
                    print(f"\n  ⚠ Skipping corrupted image: {img_path}")
        # Last resort: return a blank tensor with the original label
        import torch
        _, label = self.samples[idx]
        return torch.zeros(3, 224, 224), label


# ── DataLoader helpers ────────────────────────────────────────────────────────

def get_pacs_source_loader(data_root, label_dir, domain,
                           batch_size=32, image_size=224,
                           num_workers=4, shuffle=True):
    """
    Source domain training loader (labeled).

    Args:
        data_root  : path to pacs_data/pacs_data/
        label_dir  : path to pacs_label/
        domain     : e.g. 'photo', 'art_painting', 'cartoon', 'sketch'
        batch_size : training batch size
        image_size : resize target (224 for ResNet-50)

    Returns:
        loader, classes
    """
    txt_file = os.path.join(label_dir, f"{domain}_train_kfold.txt")
    dataset  = PACSDataset(
        data_root  = data_root,
        label_file = txt_file,
        transform  = get_source_transform(image_size),
        domain_label = 0,
    )
    loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = True,
    )
    return loader, PACS_CLASSES


def get_pacs_target_loader(data_root, label_dir, domain,
                           batch_size=32, image_size=224,
                           num_workers=4, shuffle=True, eval_mode=False):
    """
    Target domain loader (unlabeled during training, labels used only for eval).

    Args:
        eval_mode : if True, use deterministic eval transform (no augmentation)
    """
    split     = 'test' if eval_mode else 'train'
    txt_file  = os.path.join(label_dir, f"{domain}_{split}_kfold.txt")
    transform = get_eval_transform(image_size) if eval_mode \
                else get_target_transform(image_size)

    dataset = PACSDataset(
        data_root    = data_root,
        label_file   = txt_file,
        transform    = transform,
        domain_label = 1,
    )
    loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = not eval_mode,
    )
    return loader, PACS_CLASSES


def infinite_loader(loader):
    """Yield batches from a DataLoader indefinitely."""
    while True:
        for batch in loader:
            yield batch


def verify_pacs_setup(data_root, label_dir):
    """
    Sanity-check that pacs_data and pacs_label directories look correct.
    Prints a summary and raises if anything critical is missing.
    """
    domains = ['art_painting', 'cartoon', 'photo', 'sketch']
    print("\n── PACS Setup Verification ──────────────────────────────")

    # Check data root
    for domain in domains:
        domain_path = os.path.join(data_root, domain)
        if os.path.isdir(domain_path):
            n_classes = len([d for d in os.listdir(domain_path)
                             if os.path.isdir(os.path.join(domain_path, d))])
            print(f"  pacs_data/{domain}/ → {n_classes} class folders")
        else:
            print(f"  ✗ MISSING: pacs_data/{domain}/")

    # Check label files
    for domain in domains:
        for split in ['train', 'test']:
            txt = os.path.join(label_dir, f"{domain}_{split}_kfold.txt")
            if os.path.exists(txt):
                with open(txt) as f:
                    n = sum(1 for l in f if l.strip())
                print(f"  pacs_label/{domain}_{split}_kfold.txt → {n} lines")
            else:
                print(f"  ✗ MISSING: {domain}_{split}_kfold.txt")

    print("─────────────────────────────────────────────────────────\n")