# 🧠 MLP from Scratch — MNIST Digit Classification

A fully-documented Multi-Layer Perceptron (MLP) built **from scratch** using PyTorch to classify handwritten digits (0-9) from the MNIST dataset.

> This project is designed as a **learning exercise** — every file contains detailed inline comments explaining *what*, *why*, and *what can go wrong*.

---

## 📁 Project Structure

```
Deep_Learning_Project/
├── main.py                    # Entry-point: runs all 6 phases
├── requirements.txt           # Python dependencies
├── docs/
│   └── PHASES_AND_PROBLEMS.md # Detailed phase docs + troubleshooting
├── src/
│   ├── data.py                # Phase 2: Data loading & preprocessing
│   ├── model.py               # Phase 3: MLP architecture
│   ├── train.py               # Phase 4: Training loop
│   ├── evaluate.py            # Phase 5: Evaluation & metrics
│   └── visualize.py           # Phase 6: Visualization
└── outputs/                   # Generated after training
    ├── training_curves.png
    ├── confusion_matrix.png
    ├── sample_predictions.png
    └── mlp_mnist.pth          # Saved model checkpoint
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Training (default: 10 epochs)

```bash
python main.py
```

### 3. Custom Configuration

```bash
python main.py --epochs 20 --lr 0.0005 --batch_size 128 --seed 123
```

| Argument         | Default  | Description                    |
|------------------|----------|--------------------------------|
| `--epochs`       | 10       | Number of training epochs      |
| `--lr`           | 0.001    | Learning rate (Adam optimizer) |
| `--batch_size`   | 64       | Mini-batch size                |
| `--seed`         | 42       | Random seed for reproducibility|
| `--weight_decay` | 0.00001  | L2 regularization strength     |

---

## 🏗 Model Architecture

```
Input (784) → Linear(256) → ReLU → Linear(128) → ReLU → Linear(10) → Logits
```

- **Input**: 28×28 grayscale images flattened to 784 dimensions
- **Hidden layers**: 256 and 128 neurons with ReLU activation
- **Output**: 10 raw logits (one per digit class)
- **Parameters**: ~235,000 trainable weights

---

## 📊 Expected Results

| Metric              | Value       |
|---------------------|-------------|
| Test Accuracy       | **~97-98%** |
| Training Time (CPU) | ~2-5 min    |
| Training Time (GPU) | ~30-60 sec  |

---

## 📖 Documentation

See **[docs/PHASES_AND_PROBLEMS.md](docs/PHASES_AND_PROBLEMS.md)** for:
- Detailed explanation of every phase
- Common problems and how to fix them
- Deep learning concepts explained

---

## 🛠 Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision, matplotlib, numpy, scikit-learn
