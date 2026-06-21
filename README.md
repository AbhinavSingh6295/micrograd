# Micrograd

A minimal automatic differentiation engine and neural network library built from scratch in Python. Designed for learning — the entire core is ~90 lines of pure Python that make backpropagation and gradient-based learning transparent.

Inspired by [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd).

---

## Project Structure

```
micrograd/
├── src/
│   ├── engine.py       # Value class — scalar autodiff engine
│   └── nn.py           # Neuron, Layer, MLP classes
└── notebooks/
    ├── demo.ipynb                  # Binary classification demo (two-moons)
    └── micrograd_from_scratch.ipynb  # Step-by-step walkthrough
```

---

## Core Concepts

### `Value` — the autodiff engine (`src/engine.py`)

Every scalar is wrapped in a `Value` object that records the computation graph as operations are applied. Calling `.backward()` traverses the graph in reverse topological order and accumulates gradients via the chain rule.

```python
from src.engine import Value

x = Value(2.0)
y = Value(3.0)
z = x * y + x   # builds the graph
z.backward()     # fills .grad for every node

print(x.grad)    # 4.0  (dz/dx = y + 1)
print(y.grad)    # 2.0  (dz/dy = x)
```

Supported operations: `+`, `-`, `*`, `/`, `**`, `relu()`, and their reverse variants for interop with plain Python numbers.

### Neural network layers (`src/nn.py`)

| Class | Description |
|-------|-------------|
| `Neuron(nin, nonlin=True)` | Single neuron: `relu(w·x + b)` if `nonlin=True`, else linear |
| `Layer(nin, nout)` | Fully-connected layer of `nout` neurons |
| `MLP(nin, nouts)` | Stack of layers; ReLU on all hidden layers, linear output |

All classes inherit from `Module`, which provides `parameters()` and `zero_grad()`.

---

## Installation

Python 3.x is required. No external dependencies for the core library. The demo notebooks additionally need:

```bash
pip install numpy matplotlib scikit-learn
```

---

## Quick Start

```python
from src.engine import Value
from src.nn import MLP

# 2 inputs → 16 hidden → 16 hidden → 1 output
model = MLP(2, [16, 16, 1])

# Forward pass
x = [Value(1.5), Value(-0.5)]
out = model(x)
print(out)  # Value(data=..., grad=0)

# Backward pass
out.backward()

# Gradient descent step (lr = 0.01)
for p in model.parameters():
    p.data -= 0.01 * p.grad

# Reset gradients before next step
model.zero_grad()
```

---

## Demo Notebook

`notebooks/demo.ipynb` trains the MLP on the **two-moons** classification problem:

- **Dataset**: 100 samples, 2D, two interleaving crescent shapes (labels ±1)
- **Loss**: SVM hinge loss + L2 regularization
- **Training**: 100 iterations with decaying learning rate
- **Result**: reaches ~100% training accuracy by step 40

The notebook plots the learned decision boundary over the dataset.

---

## How Backpropagation Works

1. Each `Value` operation stores a `_backward` closure that applies the local chain rule.
2. `.backward()` builds a topological sort of the computation graph.
3. Gradients are accumulated by calling `_backward()` on every node in reverse order, starting with `self.grad = 1`.

This is equivalent to what PyTorch does internally — micrograd just makes it readable.
