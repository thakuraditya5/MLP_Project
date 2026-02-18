"""
Phase 6 — Visualization
========================
Plotting helpers for training curves, sample predictions, and confusion matrix.

All figures are saved to the `outputs/` directory so they can be reviewed later.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # ← non-interactive backend (works without GUI / on servers)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


OUTPUT_DIR = "outputs"


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------------
# 1. Training curves
# ------------------------------------------------------------------
def plot_training_curves(history: dict, save: bool = True):
    """
    Plot loss and accuracy curves for train & validation sets.

    Args:
        history: dict with 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save:    if True, save the figure to outputs/
    """
    _ensure_output_dir()
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Loss ---
    ax1.plot(epochs, history["train_loss"], "o-", label="Train Loss", color="#2196F3")
    ax1.plot(epochs, history["val_loss"],   "s-", label="Val Loss",   color="#FF5722")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Accuracy ---
    ax2.plot(epochs, history["train_acc"], "o-", label="Train Acc", color="#4CAF50")
    ax2.plot(epochs, history["val_acc"],   "s-", label="Val Acc",   color="#9C27B0")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Training & Validation Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "training_curves.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  📊 Training curves saved to {path}")
    plt.close(fig)


# ------------------------------------------------------------------
# 2. Confusion matrix heatmap
# ------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, save: bool = True):
    """
    Render a confusion matrix as a colour-coded heatmap.

    Args:
        cm:   Confusion matrix (10×10 for MNIST).
        save: if True, save the figure to outputs/
    """
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = [str(i) for i in range(10)]
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(classes)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(classes)

    # Annotate each cell
    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            colour = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center", color=colour, fontsize=9)

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()

    if save:
        path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  📊 Confusion matrix saved to {path}")
    plt.close(fig)


# ------------------------------------------------------------------
# 3. Sample predictions
# ------------------------------------------------------------------
def plot_sample_predictions(dataset, all_labels, all_preds, num_samples: int = 25,
                            save: bool = True):
    """
    Display a grid of sample images with their true and predicted labels.
    Incorrect predictions are highlighted in red.

    Args:
        dataset:      The MNIST test dataset (for original images).
        all_labels:   Ground-truth labels (np.ndarray).
        all_preds:    Predicted labels (np.ndarray).
        num_samples:  How many samples to display.
        save:         if True, save the figure to outputs/
    """
    _ensure_output_dir()
    cols = 5
    rows = (num_samples + cols - 1) // cols

    fig = plt.figure(figsize=(cols * 2.5, rows * 3))
    gs = gridspec.GridSpec(rows, cols, hspace=0.5, wspace=0.3)

    for idx in range(num_samples):
        ax = fig.add_subplot(gs[idx])
        image, _ = dataset[idx]
        image_np = image.squeeze().numpy()    # (28, 28)

        ax.imshow(image_np, cmap="gray")
        ax.axis("off")

        true_label = all_labels[idx]
        pred_label = all_preds[idx]
        correct = true_label == pred_label
        colour = "green" if correct else "red"
        symbol = "✓" if correct else "✗"

        ax.set_title(
            f"True: {true_label}  Pred: {pred_label} {symbol}",
            fontsize=9, color=colour, fontweight="bold",
        )

    if save:
        path = os.path.join(OUTPUT_DIR, "sample_predictions.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  📊 Sample predictions saved to {path}")
    plt.close(fig)
