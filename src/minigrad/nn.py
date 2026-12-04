"""Small neural network building blocks based on scalar ``Value`` objects."""

import random

from minigrad.value import Value


class Module:
    """Base class for modules that expose trainable parameters."""

    def parameters(self) -> list[Value]:
        return []

    def zero_grad(self):
        """Clear gradients before a new backward pass."""
        for parameter in self.parameters():
            parameter.grad = 0.0


class Neuron(Module):
    def __init__(self, nin: int, nonlin: bool = True):
        self.w = [Value(random.uniform(-1.0, 1.0)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: list) -> Value:
        activation = sum((weight * value for weight, value in zip(self.w, x)), self.b)
        return activation.relu() if self.nonlin else activation

    def parameters(self) -> list[Value]:
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, nin: int, nout: int, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x: list):
        """Return one value for a single-neuron layer, otherwise a list."""
        outputs = [neuron(x) for neuron in self.neurons]
        return outputs[0] if len(outputs) == 1 else outputs

    def parameters(self) -> list[Value]:
        return [parameter for neuron in self.neurons for parameter in neuron.parameters()]


class MLP(Module):
    def __init__(self, nin: int, nouts: list):
        """Create an MLP; the final layer is linear, while hidden layers use ReLU."""
        sizes = [nin] + nouts
        self.layers = [
            Layer(sizes[index], sizes[index + 1], nonlin=index != len(nouts) - 1)
            for index in range(len(nouts))
        ]

    def __call__(self, x: list):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Value]:
        return [parameter for layer in self.layers for parameter in layer.parameters()]
