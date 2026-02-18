"""
main.py — Entry Point
======================
Orchestrates all phases of the MLP MNIST classification project:

  Phase 1: Environment check
  Phase 2: Data loading & preprocessing
  Phase 3: Model creation
  Phase 4: Training
  Phase 5: Evaluation
  Phase 6: Visualization

Run:
    python main.py
    python main.py --epochs 5 --lr 0.001 --batch_size 128
"""

import argparse
import random
import sys
import os

import numpy as np
import torch

# ---- Add project root to path so `src` is importable ----
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data import load_data, print_dataset_info
from src.model import MLP, print_model_summary
from src.train import train_model
from src.evaluate import evaluate_model
from src.visualize import (
    plot_training_curves,
    plot_confusion_matrix,
    plot_sample_predictions,
)


# =====================================================================
# Reproducibility — seed everything
# =====================================================================
def set_seed(seed: int = 42):
    """
    Fix random seeds for reproducibility.

    Why every source matters:
      • random   — Python's built-in RNG (used by some data augmentation)
      • numpy    — used inside torchvision transforms & sklearn
      • torch    — weight init, dropout masks, data shuffling
      • CUDA     — GPU-side random ops (cuDNN, cuBLAS)

    ⚠ `torch.backends.cudnn.deterministic = True` can slow training
       by ~10-20 % but guarantees bitwise-identical results.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# =====================================================================
# Argument parser
# =====================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an MLP on MNIST from scratch (PyTorch)"
    )
    parser.add_argument("--epochs",     type=int,   default=10,    help="Number of training epochs")
    parser.add_argument("--lr",         type=float, default=1e-3,  help="Learning rate for Adam")
    parser.add_argument("--batch_size", type=int,   default=64,    help="Mini-batch size")
    parser.add_argument("--seed",       type=int,   default=42,    help="Random seed")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="L2 regularization")
    return parser.parse_args()


# =====================================================================
# Main
# =====================================================================
def main():
    args = parse_args()

    # ---- Phase 1: Environment ----
    print("\n" + "▓" * 55)
    print("  PHASE 1 — Environment Check")
    print("▓" * 55)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Python   : {sys.version.split()[0]}")
    print(f"  PyTorch  : {torch.__version__}")
    print(f"  Device   : {device}")
    if device.type == "cuda":
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
    print()

    # ---- Phase 2: Data ----
    print("▓" * 55)
    print("  PHASE 2 — Data Loading & Preprocessing")
    print("▓" * 55)
    train_loader, test_loader, train_dataset, test_dataset = load_data(
        batch_size=args.batch_size
    )
    print_dataset_info(train_dataset, test_dataset)

    # ---- Phase 3: Model ----
    print("\n" + "▓" * 55)
    print("  PHASE 3 — Building MLP Model")
    print("▓" * 55)
    model = MLP().to(device)
    print_model_summary(model)

    # ---- Phase 4: Training ----
    print("\n" + "▓" * 55)
    print("  PHASE 4 — Training")
    print("▓" * 55)
    history = train_model(
        model, train_loader, test_loader, device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
    )

    # ---- Phase 5: Evaluation ----
    print("\n" + "▓" * 55)
    print("  PHASE 5 — Evaluation")
    print("▓" * 55)
    results = evaluate_model(model, test_loader, device)

    # ---- Phase 6: Visualization ----
    print("\n" + "▓" * 55)
    print("  PHASE 6 — Visualization")
    print("▓" * 55)
    plot_training_curves(history)
    plot_confusion_matrix(results["confusion_matrix"])
    plot_sample_predictions(
        test_dataset, results["all_labels"], results["all_preds"]
    )

    # ---- Save model checkpoint ----
    os.makedirs("outputs", exist_ok=True)
    checkpoint_path = os.path.join("outputs", "mlp_mnist.pth")
    torch.save({
        "model_state_dict": model.state_dict(),
        "accuracy": results["accuracy"],
        "epochs": args.epochs,
    }, checkpoint_path)
    print(f"\n  💾 Model checkpoint saved to {checkpoint_path}")

    print("\n" + "▓" * 55)
    print("  ✅ ALL PHASES COMPLETE")
    print(f"  Final Test Accuracy: {results['accuracy']:.2f}%")
    print("▓" * 55 + "\n")


if __name__ == "__main__":
    main()
