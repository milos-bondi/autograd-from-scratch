"""Milestone 3: call the local backward functions for addition and multiplication."""
from minigrad.value import Value


def test_add_local_backward():
    a, b = Value(2.0), Value(3.0)
    c = a + b
    c.grad = 1.0
    c._backward()
    assert a.grad == 1.0 and b.grad == 1.0


def test_mul_local_backward():
    a, b = Value(2.0), Value(3.0)
    c = a * b
    c.grad = 1.0
    c._backward()
    assert a.grad == 3.0 and b.grad == 2.0


def test_upstream_gradient_is_used():
    """The chain rule multiplies each local derivative by the upstream gradient."""
    a, b = Value(2.0), Value(3.0)
    c = a * b
    c.grad = 5.0
    c._backward()
    assert a.grad == 15.0 and b.grad == 10.0


def test_gradients_accumulate():
    """When an input appears twice, both contributions add: d(a²)/da = 2a = 6."""
    a = Value(3.0)
    c = a * a
    c.grad = 1.0
    c._backward()
    assert a.grad == 6.0


def test_with_plain_number():
    a = Value(2.0)
    c = a * 4
    c.grad = 1.0
    c._backward()
    assert a.grad == 4.0


def test_manual_chain():
    """Propagate manually, node by node, for L = (a * b) + c."""
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    d = a * b
    L = d + c
    L.grad = 1.0
    L._backward()  # Populate d.grad and c.grad.
    d._backward()  # Populate a.grad and b.grad.
    assert (a.grad, b.grad, c.grad, d.grad) == (-3.0, 2.0, 1.0, 1.0)
