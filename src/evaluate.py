"""
Phase 5 — Evaluation & Metrics
================================
Computes detailed classification metrics and confusion matrix.

Key concepts:
  • model.eval() + torch.no_grad() — MUST be used during evaluation
  • Classification report — precision, recall, F1 per class
  • Confusion matrix — shows which digits get confused with each other

Common problems:
  ► Evaluating in train mode   → dropout randomly zeroes neurons → inconsistent results
  ► Forgetting torch.no_grad() → wastes GPU memory on gradient buffers
  ► Softmax before argmax      → unnecessary; argmax on logits gives the same result
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)


@torch.no_grad()
def get_predictions(model: nn.Module, loader: DataLoader, device: torch.device):
    """
    Run the model on an entire DataLoader and collect predictions.

    Returns:
        all_labels (np.ndarray), all_preds (np.ndarray), all_probs (np.ndarray)
    """
    model.eval()   # ⚠ critical — disables dropout / batchnorm training behaviour

    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)                      # logits
        probs = torch.softmax(outputs, dim=1)        # probabilities for analysis
        _, predicted = torch.max(outputs, dim=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device):
    """
    Full evaluation: accuracy, per-class report, and confusion matrix.

    Returns:
        results dict with keys:
          'accuracy', 'report_str', 'confusion_matrix',
          'all_labels', 'all_preds', 'all_probs'
    """
    all_labels, all_preds, all_probs = get_predictions(model, test_loader, device)

    accuracy = accuracy_score(all_labels, all_preds) * 100

    class_names = [str(i) for i in range(10)]
    report_str = classification_report(
        all_labels, all_preds, target_names=class_names, digits=4
    )
    cm = confusion_matrix(all_labels, all_preds)

    # ---- Pretty print ----
    print("\n" + "=" * 55)
    print("  Evaluation Results")
    print("=" * 55)
    print(f"\n  Overall Accuracy: {accuracy:.2f}%\n")
    print("  Per-Class Classification Report:")
    print("  " + "-" * 50)
    for line in report_str.split("\n"):
        print(f"  {line}")
    print("=" * 55)

    return {
        "accuracy": accuracy,
        "report_str": report_str,
        "confusion_matrix": cm,
        "all_labels": all_labels,
        "all_preds": all_preds,
        "all_probs": all_probs,
    }
