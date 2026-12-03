"""Ottimizzatori."""


class SGD:
    def __init__(self, params: list, lr: float = 0.01):
        self.params = list(params)
        self.lr = lr

    def step(self):
        """Aggiorna ogni parametro: data -= lr * grad"""
        for p in self.params:
            p.data -= self.lr * p.grad

    def zero_grad(self):
        """Azzera il gradiente di tutti i parametri."""
        for p in self.params:
            p.grad = 0.0
