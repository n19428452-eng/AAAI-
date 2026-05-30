"""
data/officehome_dataset.py
--------------------------
OfficeHome dataset loader for DANN pre-training.

Directory layout (use exactly as downloaded):
    OfficeHomeDataset_10072016/
        Art/
            Alarm_Clock/00001.jpg ...
            Backpack/...
            ...
        Clipart/
            Alarm_Clock/...
            ...
        Product/
            ...
        Real World/          ← space in folder name is handled automatically
            ...

Domains: Art, Clipart, Product, Real World
Classes: 65 categories

For Clipart → Real World:
    source = "Clipart"
    target = "Real World"
"""

import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

# ── OfficeHome domain names (exact folder names) ──────────────────────────────
OFFICEHOME_DOMAINS = ["Art", "Clipart", "Product", "Real World"]

def get_officehome_classes(data_root):
    """
    Auto-detect class names from the first available domain folder.
    Returns sorted list of class names (consistent across domains).
    """
    for domain in OFFICEHOME_DOMAINS:
        domain_path = os.path.join(data_root, domain)
        if os.path.isdir(domain_path):
            classes = sorted([
                d for d in os.listdir(domain_path)
                if os.path.isdir(os.path.join(domain_path, d))
            ])
            if classes:
                return classes
    raise RuntimeError(f"No valid domain folder found in {data_root}")


# ── Transforms ────────────────────────────────────────────────────────────────

def get_source_transform(image_size=224):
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
    return transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def get_eval_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ── Dataset class ─────────────────────────────────────────────────────────────

class OfficeHomeDataset(Dataset):
    """
    Loads all images from one OfficeHome domain folder.

    Args:
        data_root    : path to OfficeHomeDataset_10072016/
        domain       : one of "Art", "Clipart", "Product", "Real World"
        classes      : list of class names (pass the same list to all domains
                       so label indices are consistent)
        transform    : torchvision transform
        domain_label : 0 = source, 1 = target
    """

    def __init__(self, data_root, domain, classes,
                 transform=None, domain_label=0):
        self.transform    = transform
        self.domain_label = domain_label
        self.classes      = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples      = []

        domain_path = os.path.join(data_root, domain)
        if not os.path.isdir(domain_path):
            raise FileNotFoundError(
                f"Domain folder not found: '{domain_path}'\n"
                f"Check that '{domain}' exists inside '{data_root}'.\n"
                f"Available: {os.listdir(data_root)}"
            )

        self._scan(domain_path)

    def _scan(self, domain_path):
        IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        loaded = 0
        skipped_class = 0

        for cls_name in sorted(os.listdir(domain_path)):
            cls_path = os.path.join(domain_path, cls_name)
            if not os.path.isdir(cls_path):
                continue
            if cls_name not in self.class_to_idx:
                skipped_class += 1
                continue
            label = self.class_to_idx[cls_name]
            for fname in sorted(os.listdir(cls_path)):
                if os.path.splitext(fname)[1].lower() in IMG_EXTS:
                    self.samples.append(
                        (os.path.join(cls_path, fname), label)
                    )
                    loaded += 1

        if skipped_class:
            print(f"  ⚠  {skipped_class} class folder(s) skipped "
                  f"(not in reference class list)")
        print(f"  ✓  Scanned {loaded} images across "
              f"{len(self.classes)} classes from '{os.path.basename(domain_path)}'")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


# ── DataLoader helpers ────────────────────────────────────────────────────────

def get_officehome_source_loader(data_root, domain, classes,
                                  batch_size=32, image_size=224,
                                  num_workers=4, train_split=0.9):
    """
    Source domain: splits into train (90%) / val (10%) internally.
    Returns train_loader, val_loader, classes.
    """
    full_dataset = OfficeHomeDataset(
        data_root, domain, classes,
        transform=get_source_transform(image_size),
        domain_label=0,
    )
    n_train = int(len(full_dataset) * train_split)
    n_val   = len(full_dataset) - n_train
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val])

    # Val uses eval transform — monkey-patch the split dataset
    val_ds.dataset = OfficeHomeDataset(
        data_root, domain, classes,
        transform=get_eval_transform(image_size),
        domain_label=0,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader


def get_officehome_target_loader(data_root, domain, classes,
                                  batch_size=32, image_size=224,
                                  num_workers=4, eval_mode=False):
    """
    Target domain loader.
    eval_mode=False → training (with augmentation, drop_last=True)
    eval_mode=True  → evaluation (deterministic, keep all samples)
    """
    transform = get_eval_transform(image_size) if eval_mode \
                else get_target_transform(image_size)

    dataset = OfficeHomeDataset(
        data_root, domain, classes,
        transform=transform,
        domain_label=1,
    )
    loader = DataLoader(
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


def verify_officehome_setup(data_root):
    """Print a summary of what's found in the OfficeHome directory."""
    print("\n── OfficeHome Setup Verification ────────────────────────")
    if not os.path.isdir(data_root):
        print(f"  ✗ data_root not found: {data_root}")
        return

    for domain in OFFICEHOME_DOMAINS:
        domain_path = os.path.join(data_root, domain)
        if os.path.isdir(domain_path):
            class_dirs = [d for d in os.listdir(domain_path)
                          if os.path.isdir(os.path.join(domain_path, d))]
            # Count total images
            n_imgs = sum(
                len(os.listdir(os.path.join(domain_path, c)))
                for c in class_dirs
            )
            print(f"  {domain:12s} → {len(class_dirs):2d} classes, "
                  f"~{n_imgs} images")
        else:
            print(f"  ✗ MISSING: '{domain}'")
    print("─────────────────────────────────────────────────────────\n")