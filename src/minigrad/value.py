"""Value: un numero scalare che ricorda come è stato calcolato.

Ogni Value conosce:
- data:      il suo valore numerico
- grad:      dL/d(questo valore), riempito da backward()
- _prev:     i Value da cui è stato calcolato (i "figli" nel grafo)
- _op:       l'operazione che lo ha prodotto ("+", "*", "tanh", ...)
- _backward: una funzione che propaga self.grad verso i figli
"""
class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label
    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        if not isinstance(other, Value):
            other = Value(data=other)
        out = Value(data=self.data+other.data, _children=(self, other), _op = "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out
    
    def __mul__(self, other):
        if not isinstance(other, Value):
            other = Value(data=other)
        out = Value(data=self.data*other.data, _children = (self, other), _op = "*")

        def _backward():
            self.grad += out.grad*other.data
            other.grad += out.grad*self.data

        out._backward = _backward
        return out

    
    def __radd__(self, other):
        return self + other
    def __rmul__(self, other):
        return self*other

    def backward(self):
            topo = []
            visited = set()

            def build_topo(v):
                if v not in visited:
                    visited.add(v)
                    for child in v._prev:
                        build_topo(child)
                    topo.append(v)

            build_topo(self)

            self.grad = 1.0
            for v in reversed(topo):
                v._backward()


