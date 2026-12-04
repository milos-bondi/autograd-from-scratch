"""Milestone 4: automatic backpropagation using a topological ordering."""
from minigrad.value import Value


def test_simple_expression():
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    L = a * b + c
    L.backward()
    assert L.grad == 1.0
    assert (a.grad, b.grad, c.grad) == (-3.0, 2.0, 1.0)


def test_same_value_twice():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert a.grad == 2.0


def test_reused_intermediate():
    """The gradients from both uses of the shared intermediate must accumulate."""
    a, b = Value(-2.0), Value(3.0)
    d = a * b
    e = a + b
    f = d * e
    f.backward()
    # For f = (a*b)*(a+b), the product rule gives df/da = -3 and df/db = -8.
    assert a.grad == -3.0
    assert b.grad == -8.0


def test_order_matters():
    """A node must receive its full upstream gradient before propagating it."""
    x = Value(2.0)
    y = x * 3
    z = y * y + y  # dz/dx = (2y + 1) * 3 = 39.
    z.backward()
    assert x.grad == 39.0


