import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from minigrad.nn import MLP

steps = 100

def main():
    X, y = make_moons(n_samples=100, noise=0.5, random_state=0)
    y[y == 0] = -1

    model = MLP(nin=2, nouts=[16, 16, 1])

    for step in range(steps):
        # 1. Forward su tutti i 100 esempi
        scores = [model(list(x)) for x in X]

        # 2. Hinge loss + regolarizzazione L2
        losses = [(1 + -int(yi) * scorei).relu() for yi, scorei in zip(y, scores)]
        data_loss = sum(losses) * (1.0 / len(losses))
        alpha = 1e-4
        reg_loss = alpha * sum((p * p for p in model.parameters()))
        total_loss = data_loss + reg_loss

        # 3. Calcolo accuratezza
        accuracy = [(yi > 0) == (scorei.data > 0) for yi, scorei in zip(y, scores)]
        acc = sum(accuracy) / len(accuracy)

        # 4. Backward e step con learning rate decrescente
        model.zero_grad()
        total_loss.backward()

        lr = 1.0 - 0.9 * step / steps
        for p in model.parameters():
            p.data -= lr * p.grad

        # 5. Log ogni 10 passi
        if step % 10 == 0 or step == steps - 1:
            print(f"step {step:3d} | loss {total_loss.data:.4f} | accuracy {acc * 100:.1f}%")

    # 6. Plot e salvataggio del decision boundary
    h = 0.25
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Xmesh = np.c_[xx.ravel(), yy.ravel()]
    scores_mesh = [model(list(x)) for x in Xmesh]
    Z = np.array([s.data > 0 for s in scores_mesh]).reshape(xx.shape)

    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, Z, cmap=plt.cm.Spectral, alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral, edgecolors="k")
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title(f"Decision Boundary (acc = {acc * 100:.1f}%)")
    plt.savefig("results/moons_scalar.png", dpi=150, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    main()