"""Verifica che l'ambiente sia installato correttamente. Deve essere verde subito."""


def test_numpy():
    import numpy as np
    assert np.ones(3).sum() == 3


def test_torch():
    import torch
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    (x ** 2).sum().backward()
    assert x.grad.tolist() == [2.0, 4.0]


def test_sklearn():
    from sklearn.datasets import make_moons
    X, y = make_moons(n_samples=10, random_state=0)
    assert X.shape == (10, 2)


def test_package_importable():
    import minigrad.value  # noqa: F401
