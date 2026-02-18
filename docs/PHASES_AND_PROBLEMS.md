# 📘 MLP Project — Phases & Problems Guide

A complete reference documenting **every phase** of building an MLP from scratch,
along with **every common problem** you may encounter and how to fix it.

---

## Table of Contents

1. [Phase 1 — Environment Setup](#phase-1--environment-setup)
2. [Phase 2 — Data Loading & Preprocessing](#phase-2--data-loading--preprocessing)
3. [Phase 3 — Model Architecture](#phase-3--model-architecture)
4. [Phase 4 — Training Loop](#phase-4--training-loop)
5. [Phase 5 — Evaluation & Metrics](#phase-5--evaluation--metrics)
6. [Phase 6 — Visualization](#phase-6--visualization)
7. [General / Cross-Phase Problems](#general--cross-phase-problems)

---

## Phase 1 — Environment Setup

### What Happens
- Install Python dependencies (`torch`, `torchvision`, `matplotlib`, `numpy`, `scikit-learn`)
- Detect whether a GPU (CUDA) is available
- Set random seeds for reproducibility

### Key Code
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Seed everything for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
```

### ⚠️ Problems in This Phase

| # | Problem | Symptom | Solution |
|---|---------|---------|----------|
| 1 | **PyTorch not installed** | `ModuleNotFoundError: No module named 'torch'` | `pip install torch torchvision` |
| 2 | **Wrong PyTorch version** (CPU vs CUDA) | Model runs on CPU even though you have a GPU | Install the CUDA-specific wheel from [pytorch.org](https://pytorch.org/get-started/locally/) |
| 3 | **CUDA version mismatch** | `RuntimeError: CUDA error: no kernel image is available` | Match PyTorch CUDA version with your driver's CUDA version (`nvidia-smi` to check) |
| 4 | **Dependency conflicts** | pip errors about incompatible versions | Use a virtual environment: `python -m venv venv` |
| 5 | **Non-reproducible results** | Different accuracy each run | Seed ALL sources: `random`, `numpy`, `torch`, `torch.cuda`, and set `cudnn.deterministic = True` |

---

## Phase 2 — Data Loading & Preprocessing

### What Happens
- Download the MNIST dataset (60,000 train + 10,000 test images)
- Apply transforms: convert to tensor, normalize pixel values
- Create `DataLoader` objects for batching and shuffling

### Key Concepts

**Why Normalize?**
Raw pixel values are 0-255. Neural networks train faster and more stably
when inputs are centred around 0 with unit variance. MNIST global stats:
- Mean = 0.1307
- Std  = 0.3081

**Why Flatten?**
An MLP expects a 1D vector. We flatten `(1, 28, 28)` → `(784,)` either
in the transform pipeline or inside the model's `forward()`.

### ⚠️ Problems in This Phase

| # | Problem | Symptom | Solution |
|---|---------|---------|----------|
| 1 | **Forgetting to normalize** | Training converges very slowly or gets stuck at ~90% | Add `transforms.Normalize((0.1307,), (0.3081,))` |
| 2 | **Wrong tensor shape** | `RuntimeError: mat1 and mat2 shapes cannot be multiplied` | Ensure images are flattened to `(batch, 784)` before the first `Linear` layer |
| 3 | **Data leakage** | Suspiciously high accuracy (~100%) | Never use test data during training; don't fit normalisation on test set |
| 4 | **DataLoader `num_workers > 0` on Windows** | `BrokenPipeError` or hangs on Windows | Set `num_workers=0` on Windows (we do this by default) |
| 5 | **Download fails** (corporate proxy / firewall) | `urllib.error.URLError` | Manually download from [yann.lecun.com](http://yann.lecun.com/exdb/mnist/) and place in `./data/MNIST/raw/` |
| 6 | **Not shuffling training data** | Model memorises the ordering, converges slowly | Always `shuffle=True` in the training DataLoader |

---

## Phase 3 — Model Architecture

### What Happens
- Define a 3-layer MLP: `784 → 256 → 128 → 10`
- Apply ReLU activation between hidden layers
- Initialize weights with Kaiming He initialization
- **No Softmax** at the end (CrossEntropyLoss handles it)

### Architecture Diagram
```
Input Image (28×28)
       │
   [Flatten]  →  784 features
       │
 ┌─────┴──────┐
 │ Linear(784→256)
 │   ReLU()
 │ Linear(256→128)
 │   ReLU()
 │ Linear(128→10)
 └─────┬──────┘
       │
   Raw Logits (10 values)
```

### Why These Design Choices?

| Choice | Reason |
|--------|--------|
| **ReLU** (not Sigmoid/Tanh) | Avoids vanishing gradient problem; cheap to compute |
| **Kaiming He init** | Mathematically correct for ReLU; prevents signal collapse |
| **No Softmax at output** | `CrossEntropyLoss` = `LogSoftmax` + `NLLLoss` internally |
| **256 → 128 neurons** | Good balance: enough capacity for MNIST, not so large that it overfits |

### ⚠️ Problems in This Phase

| # | Problem | Symptom | Solution |
|---|---------|---------|----------|
| 1 | **Mismatched layer dimensions** | `RuntimeError: mat1 and mat2 shapes cannot be multiplied (64x784 and 256x128)` | Ensure each layer's `in_features` matches the previous layer's `out_features` |
| 2 | **Forgetting to flatten** | Shape error on the first Linear layer | Add `nn.Flatten()` or `x.view(x.size(0), -1)` at the start of `forward()` |
| 3 | **Adding Softmax + CrossEntropyLoss** | Accuracy plateaus at ~80-90% (double softmax problem) | Remove the Softmax layer; `CrossEntropyLoss` already applies it |
| 4 | **Vanishing gradients (Sigmoid/Tanh)** | Loss decreases extremely slowly, almost no learning | Switch to ReLU activation |
| 5 | **Bad weight initialization** | NaN loss from the first batch, or extremely slow convergence | Use `nn.init.kaiming_normal_()` for ReLU networks |
| 6 | **Forgetting `super().__init__()`** | `AttributeError: cannot assign module before Module.__init__() call` | Always call `super().__init__()` first in your `__init__` |
| 7 | **Too many parameters (overfitting)** | Train acc 99%, test acc 92% | Reduce hidden layer sizes, add Dropout, or add weight decay |
| 8 | **Too few parameters (underfitting)** | Both train and test accuracy stuck at ~85% | Increase hidden layer sizes or add more layers |

---

## Phase 4 — Training Loop

### What Happens
Each epoch repeats this cycle:
1. **Forward pass**: compute predictions from inputs
2. **Loss calculation**: compare predictions to true labels
3. **Backward pass**: compute gradients via backpropagation
4. **Optimizer step**: update weights using gradients
5. **Logging**: record loss and accuracy for monitoring

### Critical Code Pattern
```python
for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)

    outputs = model(images)           # forward pass
    loss = criterion(outputs, labels) # compute loss

    optimizer.zero_grad()             # ⚠ MUST clear gradients first
    loss.backward()                   # compute gradients
    optimizer.step()                  # update weights
```

### Order Matters!
```
zero_grad() → forward() → loss() → backward() → step()
     1            2          3          4           5
```
If you swap the order, gradients either accumulate incorrectly or are zeroed
out after the update.

### ⚠️ Problems in This Phase

| # | Problem | Symptom | Solution |
|---|---------|---------|----------|
| 1 | **Forgetting `optimizer.zero_grad()`** | Loss decreases at first, then oscillates wildly | Gradients accumulate across batches — must zero them each iteration |
| 2 | **Learning rate too high** | Loss is `NaN` or `Inf` after a few batches | Reduce LR (try 1e-3 → 1e-4) or use a scheduler |
| 3 | **Learning rate too low** | Loss barely decreases over 50+ epochs | Increase LR or use adaptive optimizer (Adam) |
| 4 | **Exploding gradients** | Loss suddenly jumps to NaN | Add gradient clipping: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` |
| 5 | **Overfitting** | Train accuracy 99.5%, test accuracy 95% | Add regularization: Dropout, weight decay, data augmentation, or early stopping |
| 6 | **Wrong loss function** | Accuracy stuck at ~10% (random chance) | Use `CrossEntropyLoss` for multi-class; ensure labels are integers, not one-hot |
| 7 | **Labels are one-hot encoded** | `CrossEntropyLoss` throws an error | PyTorch's `CrossEntropyLoss` expects class indices (integers), not one-hot vectors |
| 8 | **Not calling `model.train()`** | Slightly lower accuracy than expected | `model.train()` enables dropout/batchnorm; must be set before the training loop |
| 9 | **Device mismatch** | `RuntimeError: Expected all tensors to be on the same device` | Move both model AND data to the same device with `.to(device)` |
| 10 | **Out of memory (GPU)** | `CUDA out of memory` | Reduce batch size, reduce model size, or use gradient accumulation |

### Hyperparameter Quick Guide

| Hyperparameter | Too Low | Sweet Spot | Too High |
|----------------|---------|------------|----------|
| **Learning Rate** | No convergence | 1e-3 to 1e-2 (Adam) | Loss explodes to NaN |
| **Batch Size** | Noisy gradients, slow | 32 - 128 | Smooth but may generalise poorly |
| **Epochs** | Underfitting | Stop when val loss plateaus | Overfitting (train ≫ val) |
| **Weight Decay** | No effect | 1e-5 to 1e-4 | Underfitting (too much regularisation) |

---

## Phase 5 — Evaluation & Metrics

### What Happens
- Switch model to `.eval()` mode
- Run the test set through the model (no gradient computation)
- Compute: accuracy, precision, recall, F1-score, confusion matrix

### Key Metrics Explained

| Metric | What It Measures | Formula |
|--------|-----------------|---------|
| **Accuracy** | Overall correct predictions | correct / total |
| **Precision** | Of predicted class X, how many are truly X? | TP / (TP + FP) |
| **Recall** | Of actual class X, how many did we find? | TP / (TP + FN) |
| **F1-Score** | Harmonic mean of precision & recall | 2 × (P × R) / (P + R) |

### Confusion Matrix
A 10×10 grid where:
- **Row** = true label
- **Column** = predicted label
- **Diagonal** = correct predictions
- **Off-diagonal** = misclassifications

Common confusions in MNIST: `4↔9`, `3↔8`, `7↔1`

### ⚠️ Problems in This Phase

| # | Problem | Symptom | Solution |
|---|---------|---------|----------|
| 1 | **Evaluating in `train()` mode** | Accuracy varies between runs; usually lower | Always call `model.eval()` before evaluation |
| 2 | **Forgetting `torch.no_grad()`** | Runs correctly but wastes GPU memory / slower | Wrap evaluation in `with torch.no_grad():` or use the `@torch.no_grad()` decorator |
| 3 | **Applying Softmax before argmax** | No bug, but unnecessary computation | `argmax` on logits produces the same result as `argmax` on probabilities |
| 4 | **Class imbalance bias** | High overall accuracy but poor on rare classes | Check per-class precision/recall; use weighted metrics or stratified sampling |
| 5 | **Using training data for evaluation** | Overly optimistic results (data leakage) | Always evaluate on a held-out test set |

---

## Phase 6 — Visualization

### What Happens
- Plot training loss & accuracy curves over epochs
- Render a confusion matrix heatmap
- Display sample predictions (with correct = green, wrong = red)

### What to Look For in the Plots

#### Loss Curve
```
Good:                     Bad (Overfitting):        Bad (LR too high):
 │╲                        │╲   train                 │
 │  ╲  both decrease       │  ╲____                   │ ╱╲ ╱╲
 │    ╲___                 │      val ╱──             │╱  ╲╱
 └──────────              └──────────               └──────────
```

#### Accuracy Curve
- **Gap between train & val**: indicates overfitting
- **Both low**: indicates underfitting
- **Both high & close**: good fit!

### ⚠️ Problems in This Phase

| # | Problem | Symptom | Solution |
|---|---------|---------|----------|
| 1 | **`matplotlib` GUI error on server** | `_tkinter.TclError: no display name` | Set `matplotlib.use("Agg")` before importing pyplot |
| 2 | **Plots not saving** | Files not found in `outputs/` | Ensure `os.makedirs("outputs", exist_ok=True)` is called |
| 3 | **Loss curve goes up** | Overfitting or LR too high | Reduce LR, add regularization, or use early stopping |
| 4 | **Accuracy plateaus early** | Model is under-powered | Increase hidden layer sizes or add layers |

---

## General / Cross-Phase Problems

These issues can appear at any point in the project.

### 🔧 Device Mismatch (CPU ↔ GPU)

**Symptom**: `RuntimeError: Expected all tensors to be on the same device`

**Cause**: Model is on GPU but input data is on CPU (or vice versa).

**Solution**:
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# In the training loop:
images, labels = images.to(device), labels.to(device)
```

---

### 🔧 Reproducibility Issues

**Symptom**: Different results on every run.

**Solution**: Seed **all** random number generators:
```python
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

> **Warning**: `deterministic = True` slows GPU training by 10-20%.

---

### 🔧 Memory Issues

| Problem | Solution |
|---------|----------|
| `CUDA out of memory` | Reduce batch size, use `del` + `torch.cuda.empty_cache()` |
| RAM overflow with large dataset | Use `DataLoader` with `num_workers > 0` (not on Windows) |
| Gradients consuming memory during eval | Use `torch.no_grad()` during evaluation |

---

### 🔧 Common Import / Runtime Errors

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `ModuleNotFoundError: No module named 'torch'` | PyTorch not installed | `pip install torch` |
| `AttributeError: 'Tensor' object has no attribute 'numpy'` | Tensor is on GPU | Call `.cpu()` before `.numpy()` |
| `RuntimeError: expected scalar type Long but found Float` | Labels should be `LongTensor` | `labels = labels.long()` or use integer labels |
| `ValueError: Target size must be the same as input size` | Using `MSELoss` for classification | Switch to `CrossEntropyLoss` |

---

### 🔧 Performance Checklist

If your model isn't performing well, run through this checklist:

- [ ] **Data normalized?** (mean ≈ 0, std ≈ 1)
- [ ] **Correct loss function?** (`CrossEntropyLoss` for classification)
- [ ] **No Softmax before loss?** (CrossEntropyLoss includes it)
- [ ] **Reasonable learning rate?** (start with 1e-3 for Adam)
- [ ] **Enough epochs?** (try 10-20 for MNIST)
- [ ] **Proper weight initialization?** (Kaiming for ReLU)
- [ ] **Training mode during training?** (`model.train()`)
- [ ] **Eval mode during evaluation?** (`model.eval()`)
- [ ] **Gradients zeroed each batch?** (`optimizer.zero_grad()`)
- [ ] **Data on correct device?** (same as model)

---

## 📚 Summary Table: All Problems at a Glance

| Phase | Problem | Impact | Difficulty to Debug |
|-------|---------|--------|---------------------|
| Setup | Wrong CUDA version | Model runs on CPU | ⭐⭐ |
| Setup | Missing seeds | Non-reproducible | ⭐ |
| Data | No normalization | Slow convergence | ⭐⭐ |
| Data | Wrong shape | Crash on first batch | ⭐ |
| Data | Data leakage | False high accuracy | ⭐⭐⭐ |
| Model | Dim mismatch | Crash on first batch | ⭐ |
| Model | Double Softmax | ~80% accuracy ceiling | ⭐⭐⭐ |
| Model | Bad init | NaN or very slow training | ⭐⭐ |
| Train | No zero_grad | Oscillating loss | ⭐⭐ |
| Train | LR too high/low | NaN / no progress | ⭐⭐ |
| Train | Overfitting | Train ≫ Val accuracy | ⭐⭐ |
| Train | Device mismatch | Runtime crash | ⭐ |
| Eval | Train mode during eval | Lower accuracy | ⭐⭐⭐ |
| Eval | No `no_grad()` | Memory waste | ⭐ |
| Vis | No display backend | TclError on servers | ⭐ |
