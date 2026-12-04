"""Milestone 5: scalar operations and gradients checked against PyTorch."""
import math

import pytest

from minigrad.value import Value


def test_forward_values():
    a = Value(2.0)
    assert (a ** 3).data == 8.0
    assert math.isclose(a.exp().data, math.exp(2.0))
    assert math.isclose(a.log().data, math.log(2.0))
    assert math.isclose(a.tanh().data, math.tanh(2.0))
    assert a.relu().data == 2.0 and Value(-1.0).relu().data == 0.0
    assert (-a).data == -2.0
    assert (a - 5).data == -3.0 and (5 - a).data == 3.0
    assert (a / 4).data == 0.5 and (4 / a).data == 2.0


@pytest.mark.parametrize("op, x, expected", [
    (lambda v: v ** 3, 2.0, 12.0),
    (lambda v: v.exp(), 1.0, math.e),
    (lambda v: v.log(), 4.0, 0.25),
    (lambda v: v.tanh(), 0.5, 1 - math.tanh(0.5) ** 2),
    (lambda v: v.relu(), 3.0, 1.0),
    (lambda v: v.relu(), -3.0, 0.0),
    (lambda v: -v, 2.0, -1.0),
    (lambda v: 1 / v, 2.0, -0.25),
])
def test_single_op_gradients(op, x, expected):
    a = Value(x)
    op(a).backward()
    assert math.isclose(a.grad, expected, rel_tol=1e-9)


def test_against_pytorch():
    torch = pytest.importorskip("torch")

    def f(a, b):
        c = a * b + b ** 3
        d = (c / 2 - a).tanh() + (a * a).exp() * 0.1
        e = (d * d + 1).log() + (c - 4).relu() + 2 / (b + 3)
        return e

    a, b = Value(-1.5), Value(2.0)
    out = f(a, b)
    out.backward()

    ta = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    tout = f(ta, tb)
    tout.backward()

    assert math.isclose(out.data, tout.item(), rel_tol=1e-9)
    assert math.isclose(a.grad, ta.grad.item(), rel_tol=1e-9)
    assert math.isclose(b.grad, tb.grad.item(), rel_tol=1e-9)
