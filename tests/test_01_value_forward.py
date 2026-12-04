"""Milestone 1: forward evaluation for addition, multiplication, and scalars."""
from minigrad.value import Value


def test_add():
    c = Value(2.0) + Value(3.0)
    assert isinstance(c, Value)
    assert c.data == 5.0


def test_mul():
    c = Value(2.0) * Value(-3.0)
    assert c.data == -6.0


def test_with_plain_numbers():
    a = Value(2.0)
    assert (a + 1).data == 3.0
    assert (a * 4).data == 8.0
    assert (1 + a).data == 3.0
    assert (4 * a).data == 8.0


def test_builtin_sum():
    """Built-in sum starts at zero, so scalar values need reflected addition."""
    vals = [Value(1.0), Value(2.0), Value(3.0)]
    assert sum(vals).data == 6.0


def test_graph_is_recorded():
    a, b = Value(2.0), Value(3.0)
    c = a + b
    d = c * a
    assert c._prev == {a, b} and c._op == "+"
    assert d._prev == {c, a} and d._op == "*"


def test_inputs_not_modified():
    a, b = Value(2.0), Value(3.0)
    _ = a * b + a
    assert a.data == 2.0 and b.data == 3.0
