"""Optimization algorithms for trainable parameters."""


class SGD:
    def __init__(self, params: list, lr: float = 0.01):
        self.params = list(params)
        self.lr = lr

    def step(self):
        """Apply one gradient descent update to every parameter."""
        for p in self.params:
            p.data -= self.lr * p.grad

    def zero_grad(self):
        """Clear accumulated gradients before the next backward pass."""
        for p in self.params:
            p.grad = 0.0
