"""
Phase 3 — MLP Architecture
============================
A simple 3-layer fully-connected network for MNIST classification.

Architecture:
  Input (784) → Linear(256) → ReLU → Linear(128) → ReLU → Linear(10)

Design choices:
  • We flatten 28×28 inside `forward()` so the caller can pass raw images.
  • ReLU is used because it avoids the vanishing-gradient problem that
    plagues Sigmoid/Tanh in deeper networks.
  • Kaiming (He) initialization is applied because it is mathematically
    matched to ReLU activations and prevents signal collapse.
  • No Softmax at the end — `nn.CrossEntropyLoss` expects raw logits
    and applies LogSoftmax internally (common source of bugs!).

Common problems:
  ► Mismatched layer dimensions  →  prints a shape error on the first batch
  ► Forgetting to flatten        →  RuntimeError: mat1 and mat2 shapes
  ► Adding Softmax + CrossEntropy →  double-softmax = terrible accuracy
  ► Bad initialization           →  all neurons output near-zero or NaN
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Multi-Layer Perceptron for MNIST digit classification."""

    def __init__(self, input_size: int = 784, hidden1: int = 256,
                 hidden2: int = 128, num_classes: int = 10):
        """
        Args:
            input_size:  Flattened image size (28*28 = 784).
            hidden1:     Neurons in the first hidden layer.
            hidden2:     Neurons in the second hidden layer.
            num_classes: Number of output classes (10 for digits).
        """
        super(MLP, self).__init__()

        # ---- Build layers ----
        self.flatten = nn.Flatten()   # (B, 1, 28, 28) → (B, 784)

        self.network = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, num_classes),
            # ⚠ NO Softmax here — CrossEntropyLoss does it internally
        )

        # ---- Initialize weights ----
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Apply Kaiming He initialization to all Linear layers.

        Why Kaiming?
          Standard Xavier init assumes linear activations. ReLU zeroes out
          half the outputs, effectively halving the variance. Kaiming
          compensates by scaling weights by √(2/fan_in).
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, 1, 28, 28) or (batch, 784).

        Returns:
            Logits of shape (batch, 10).
        """
        x = self.flatten(x)   # handles both (B,1,28,28) and (B,784) gracefully
        return self.network(x)


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(model: MLP):
    """Pretty-print the model architecture and parameter count."""
    print("=" * 55)
    print("  MLP Model Summary")
    print("=" * 55)
    print(model)
    print(f"\n  Total trainable parameters: {count_parameters(model):,}")
    print("=" * 55)
