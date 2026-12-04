# Autograd from Scratch

A compact automatic differentiation engine built from the ground up in Python. The project starts with scalar values, extends the same ideas to NumPy tensors with broadcasting, and uses the engine to train a small neural network. It also provides a basis for comparing the implementation with PyTorch.

> Work in progress

## Project goals

- [ ] Track scalar operations with `Value` nodes.
- [ ] Visualize computation graphs with Graphviz.
- [ ] Implement automatic backpropagation with a topological ordering.
- [ ] Support arithmetic, powers, `exp`, `log`, `tanh`, and `relu`, with gradients checked against PyTorch.
- [ ] Build a small neural network library with `Neuron`, `Layer`, `MLP`, and `SGD`.
- [ ] Train on the two moons dataset.
- [ ] Extend automatic differentiation to NumPy arrays with broadcasting.
- [ ] Compare scalar, tensor, and PyTorch implementations.

## Results

| Implementation | Two moons accuracy | Time per 100 steps |
|---|---:|---:|
| `Value` (scalars) | — | — |
| `Tensor` (NumPy) | — | — |
| PyTorch | — | — |

## Getting started

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Repository layout

```text
src/minigrad/   Core library: scalar values, tensors, neural networks, and optimizers
tests/          Unit tests, organized by implementation milestone
examples/       Training and benchmark scripts
notebooks/      Exploratory notebooks
results/        Generated plots and metrics
```
