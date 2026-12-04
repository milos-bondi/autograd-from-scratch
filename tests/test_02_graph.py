"""Milestone 2: collect and visualize computation graphs."""
from minigrad.value import Value
from minigrad.viz import collect, to_dot


def build():
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")
    d = a * b
    d.label = "d"
    e = d + c
    e.label = "e"
    return a, b, c, d, e


def test_collect():
    a, b, c, d, e = build()
    nodes, edges = collect(e)
    assert nodes == {a, b, c, d, e}
    assert edges == {(a, d), (b, d), (d, e), (c, e)}


def test_collect_shared_node():
    a = Value(1.0)
    b = a * a
    nodes, edges = collect(b)
    assert nodes == {a, b}
    assert edges == {(a, b)}


def test_to_dot():
    *_, e = build()
    dot = to_dot(e)
    assert dot.strip().startswith("digraph")
    assert "data 4.0000" in dot  # e = 2 * -3 + 10
    assert "data -6.0000" in dot  # d
    assert "grad 0.0000" in dot
    # Two operation nodes create two operation-to-value and four input edges.
    assert dot.count("->") == 6
