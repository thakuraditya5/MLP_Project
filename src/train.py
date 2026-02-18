"""
Phase 4 — Training Loop
========================
Handles the core train / validate cycle with proper logging.

Key concepts demonstrated:
  • model.train() vs model.eval()  — controls dropout/batchnorm behaviour
  • optimizer.zero_grad()  — must be called BEFORE loss.backward()
  • loss.backward()        — computes gradients via backpropagation
  • optimizer.step()       — updates weights using computed gradients
  • torch.no_grad()        — disables gradient tracking during validation

Common problems:
  ► Forgetting optimizer.zero_grad()  → gradients accumulate across batches
  ► LR too high   → loss explodes (NaN / Inf)
  ► LR too low    → loss barely decreases over many epochs
  ► Overfitting   → train accuracy ≫ test accuracy (need regularization)
  ► Wrong device  → model on GPU, data on CPU → RuntimeError
"""

import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader


def train_one_epoch(model: nn.Module, loader: DataLoader,
                    criterion: nn.Module, optimizer, device: torch.device):
    """
    Train for a single epoch.

    Returns:
        average_loss (float)
    """
    model.train()          # ← enable training mode (dropout, batchnorm, etc.)
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        # ------ Move data to device ------
        images, labels = images.to(device), labels.to(device)

        # ------ Forward pass ------
        outputs = model(images)          # logits (B, 10)
        loss = criterion(outputs, labels)

        # ------ Backward pass ------
        optimizer.zero_grad()   # ⚠ MUST clear old gradients first
        loss.backward()         #   compute ∂loss/∂weights
        optimizer.step()        #   w = w - lr * grad

        # ------ Metrics ------
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()                       # ← disables autograd = faster + less memory
def validate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module, device: torch.device):
    """
    Evaluate the model on a validation/test set.

    Returns:
        average_loss, accuracy (%)
    """
    model.eval()           # ← disable dropout / batchnorm running stats
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train_model(model: nn.Module, train_loader: DataLoader,
                test_loader: DataLoader, device: torch.device,
                epochs: int = 10, lr: float = 1e-3, weight_decay: float = 1e-5):
    """
    Full training loop with logging.

    Args:
        model:        The MLP model.
        train_loader: Training DataLoader.
        test_loader:  Validation/test DataLoader.
        device:       torch.device ('cpu' or 'cuda').
        epochs:       Number of training epochs.
        lr:           Learning rate for Adam optimizer.
        weight_decay: L2 regularisation strength.

    Returns:
        history dict with keys:
          'train_loss', 'train_acc', 'val_loss', 'val_acc'
    """
    # ------------------------------------------------------------------
    # Set up loss function and optimizer
    # ------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss()   # combines LogSoftmax + NLLLoss
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [],   "val_acc": [],
    }

    print("\n" + "=" * 70)
    print(f"  Training for {epochs} epochs  |  LR={lr}  |  Device={device}")
    print("=" * 70)

    for epoch in range(1, epochs + 1):
        start = time.time()

        # --- Train ---
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # --- Validate ---
        val_loss, val_acc = validate(model, test_loader, criterion, device)

        elapsed = time.time() - start

        # --- Log ---
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"  Epoch {epoch:>2}/{epochs}  │  "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:6.2f}%  │  "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:6.2f}%  │  "
            f"{elapsed:.1f}s"
        )

    print("=" * 70)
    print(f"  Best validation accuracy: {max(history['val_acc']):.2f}%")
    print("=" * 70 + "\n")

    return history
