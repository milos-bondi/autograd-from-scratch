"""Milestone 6: neurons, layers, multilayer perceptrons, and SGD."""
import random

from minigrad.nn import MLP, Layer, Neuron
from minigrad.optim import SGD
from minigrad.value import Value


def test_neuron():
    random.seed(0)
    n = Neuron(3)
    assert len(n.w) == 3 and all(isinstance(w, Value) for w in n.w)
    assert all(-1 <= w.data <= 1 for w in n.w)
    assert len(n.parameters()) == 4
    out = n([1.0, 2.0, 3.0])
    assert isinstance(out, Value) and out.data >= 0  # ReLU


def test_linear_neuron_can_be_negative():
    n = Neuron(1, nonlin=False)
    n.w[0].data = -2.0
    assert n([1.0]).data == -2.0


def test_layer():
    layer = Layer(3, 4)
    assert len(layer.neurons) == 4
    assert len(layer.parameters()) == 16
    assert len(layer([1.0, 2.0, 3.0])) == 4
    assert isinstance(Layer(3, 1)([1.0, 2.0, 3.0]), Value)


def test_mlp():
    model = MLP(3, [4, 4, 1])
    assert len(model.parameters()) == 16 + 20 + 5
    assert isinstance(model([1.0, 2.0, 3.0]), Value)
    assert all(n.nonlin for n in model.layers[0].neurons)
    assert not model.layers[-1].neurons[0].nonlin


def test_zero_grad():
    model = MLP(2, [3, 1])
    model([1.0, -1.0]).backward()
    assert any(p.grad != 0 for p in model.parameters())
    model.zero_grad()
    assert all(p.grad == 0 for p in model.parameters())


def test_sgd():
    p = Value(1.0)
    p.grad = 2.0
    opt = SGD([p], lr=0.1)
    opt.step()
    assert abs(p.data - 0.8) < 1e-12
    opt.zero_grad()
    assert p.grad == 0.0
