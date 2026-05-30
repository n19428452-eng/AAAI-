"""
data/visda_dataset.py
---------------------
VisDA-2017 dataset loader for DANN pre-training.

Directory layout (as downloaded):
    VisDA/
        train/                   ← Synthetic source (~152,409 images, 12 classes)
            aeroplane/
            bicycle/
            bus/
            car/
            horse/
            knife/
            motorcycle/
            person/
            plant/
            skateboard/
            train/
            truck/
        validation/              ← Real target (~55,400 images, 12 classes)
            aeroplane/
            ...

Paper experiment: Synthetic (train/) → Real (validation/)
  - Source is labeled (synthetic renderings)
  - Target is unlabeled during training, labeled only for evaluation
"""

import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ── VisDA 12 classes (alphabetical = ImageFolder ordering) ────────────────────
VISDA_CLASSES = [
    'aeroplane', 'bicycle', 'bus', 'car', 'horse', 'knife',
    'motorcycle', 'person', 'plant', 'skateboard', 'train', 'truck'
]
VISDA_CLASS_TO_IDX = {c: i for i, c in enumerate(VISDA_CLASSES)}

VISDA_DOMAINS = {
    "synthetic": "train",       # folder name on disk
    "real":      "validation",  # folder name on disk
}


# ── Transforms ────────────────────────────────────────────────────────────────

def get_source_transform(image_size=224):
    """Augmented transform for synthetic source data."""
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
    """Light augmentation for real target training data."""
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def get_eval_transform(image_size=224):
    """Deterministic transform for evaluation."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ── Dataset class ─────────────────────────────────────────────────────────────

class VisDaDataset(Dataset):
    """
    Loads VisDA images from one domain folder using ImageFolder-style scanning.

    Args:
        domain_path  : absolute path to the domain folder
                       e.g. /path/to/VisDA/train   or   /path/to/VisDA/validation
        transform    : torchvision transform
        max_per_class: optional int — cap images per class (useful for fast
                       debugging with the huge synthetic domain). None = use all.
    """

    def __init__(self, domain_path, transform=None, max_per_class=None):
        self.domain_path  = domain_path
        self.transform    = transform
        self.samples      = []   # (abs_path, class_idx)
        self.classes      = VISDA_CLASSES
        self.class_to_idx = VISDA_CLASS_TO_IDX

        if not os.path.isdir(domain_path):
            raise FileNotFoundError(
                f"VisDA domain folder not found: '{domain_path}'\n"
                f"Expected 'train' or 'validation' inside your VisDA root."
            )
        self._scan(max_per_class)

    def _scan(self, max_per_class):
        IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        total = 0

        for cls_name in sorted(os.listdir(self.domain_path)):
            cls_path = os.path.join(self.domain_path, cls_name)
            if not os.path.isdir(cls_path):
                continue
            if cls_name not in self.class_to_idx:
                print(f"  ⚠ Unknown class folder '{cls_name}' — skipping")
                continue

            label   = self.class_to_idx[cls_name]
            fnames  = sorted([
                f for f in os.listdir(cls_path)
                if os.path.splitext(f)[1].lower() in IMG_EXTS
            ])
            if max_per_class:
                fnames = fnames[:max_per_class]

            for fname in fnames:
                self.samples.append(
                    (os.path.join(cls_path, fname), label)
                )
            total += len(fnames)

        domain_name = os.path.basename(self.domain_path)
        print(f"  ✓ VisDA '{domain_name}': {total} images, "
              f"{len(VISDA_CLASSES)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Retry up to 5 neighbours on corrupted images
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
        import torch
        _, label = self.samples[idx]
        return torch.zeros(3, 224, 224), label


# ── DataLoader helpers ────────────────────────────────────────────────────────

def get_visda_source_loader(visda_root, batch_size=32, image_size=224,
                             num_workers=4, max_per_class=None):
    """
    Synthetic source domain (train/ folder) — labeled.
    max_per_class: set e.g. 2000 for faster debugging runs.
    """
    domain_path = os.path.join(visda_root, "train")
    dataset = VisDaDataset(domain_path,
                           transform=get_source_transform(image_size),
                           max_per_class=max_per_class)
    loader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = True,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = True,
    )
    return loader


def get_visda_target_loader(visda_root, batch_size=32, image_size=224,
                             num_workers=4, eval_mode=False):
    """
    Real target domain (validation/ folder).
    eval_mode=True → deterministic eval transform, keep all images.
    """
    domain_path = os.path.join(visda_root, "validation")
    transform   = get_eval_transform(image_size) if eval_mode \
                  else get_target_transform(image_size)

    dataset = VisDaDataset(domain_path, transform=transform)
    loader  = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = not eval_mode,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = not eval_mode,
    )
    return loader


def infinite_loader(loader):
    """Yield batches from a DataLoader indefinitely."""
    while True:
        for batch in loader:
            yield batch


def verify_visda_setup(visda_root):
    """Print a summary of the VisDA directory."""
    print("\n── VisDA Setup Verification ─────────────────────────────")
    for domain_key, folder in VISDA_DOMAINS.items():
        domain_path = os.path.join(visda_root, folder)
        if not os.path.isdir(domain_path):
            print(f"  ✗ MISSING: '{folder}/'  (expected at {domain_path})")
            continue
        class_dirs = [d for d in os.listdir(domain_path)
                      if os.path.isdir(os.path.join(domain_path, d))]
        n_imgs = 0
        for c in class_dirs:
            n_imgs += len(os.listdir(os.path.join(domain_path, c)))
        print(f"  {domain_key:10s} ({folder:12s}) → "
              f"{len(class_dirs):2d} classes, ~{n_imgs:,} images")
    print("─────────────────────────────────────────────────────────\n")