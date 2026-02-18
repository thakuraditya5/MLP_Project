"""
Phase 2 — Data Loading & Preprocessing
========================================
This module handles downloading MNIST, applying transforms, and creating DataLoaders.

Key decisions:
  • Normalize with mean=0.1307, std=0.3081 (MNIST global stats)
  • Flatten 28×28 images to 784-d vectors since we use a fully-connected MLP
  • Shuffle training data each epoch; keep test data ordered for reproducibility

Common problems addressed here:
  ► Forgetting to normalize → network trains much slower or not at all
  ► Wrong tensor shape  → RuntimeError in the first linear layer
  ► Data leakage        → we never touch the test set during training
"""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_transforms():
    """
    Build the preprocessing pipeline.

    Returns:
        torchvision.transforms.Compose
    """
    return transforms.Compose([
        transforms.ToTensor(),                          # PIL → [0,1] float tensor
        transforms.Normalize((0.1307,), (0.3081,)),     # channel-wise z-score
    ])


def load_data(batch_size: int = 64, data_dir: str = "./data"):
    """
    Download MNIST and return train / test DataLoaders.

    Args:
        batch_size: Mini-batch size (default 64).
        data_dir:   Where to cache the dataset on disk.

    Returns:
        train_loader, test_loader, train_dataset, test_dataset
    """
    transform = get_transforms()

    # ------------------------------------------------------------------
    # Download & wrap datasets
    # ------------------------------------------------------------------
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    # ------------------------------------------------------------------
    # Create DataLoaders
    # ------------------------------------------------------------------
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,       # ← shuffle every epoch for SGD
        num_workers=0,      # 0 = main-process loading (safe on Windows)
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,      # ← keep order for reproducible evaluation
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader, train_dataset, test_dataset


def print_dataset_info(train_dataset, test_dataset):
    """Print basic statistics so the user can sanity-check the data."""
    print("=" * 55)
    print("  MNIST Dataset Summary")
    print("=" * 55)
    print(f"  Training samples : {len(train_dataset):,}")
    print(f"  Test samples     : {len(test_dataset):,}")

    # Grab one sample to show shape
    sample_image, sample_label = train_dataset[0]
    print(f"  Image shape      : {sample_image.shape}")  # (1, 28, 28)
    print(f"  Pixel range      : [{sample_image.min():.4f}, {sample_image.max():.4f}]")
    print(f"  Number of classes: 10  (digits 0-9)")

    # Class distribution
    if hasattr(train_dataset, "targets"):
        targets = torch.tensor(train_dataset.targets)
    else:
        targets = train_dataset.train_labels  # older torchvision
    counts = torch.bincount(targets)
    print("\n  Class distribution (training set):")
    for digit, count in enumerate(counts):
        bar = "█" * (count.item() // 200)
        print(f"    {digit}: {count.item():>5}  {bar}")
    print("=" * 55)
