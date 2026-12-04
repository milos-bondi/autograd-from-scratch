"""Train the scalar MLP on the two moons classification dataset."""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from minigrad.nn import MLP

STEPS = 100

def main():
    X, y = make_moons(n_samples=100, noise=0.5, random_state=0)
    y[y == 0] = -1

    model = MLP(nin=2, nouts=[16, 16, 1])

    for step in range(STEPS):
        # Evaluate every training example and build the scalar computation graphs.
        scores = [model(list(x)) for x in X]

        # Combine the classification objective with a small L2 weight penalty.
        losses = [(1 + -int(yi) * scorei).relu() for yi, scorei in zip(y, scores)]
        data_loss = sum(losses) * (1.0 / len(losses))
        alpha = 1e-4
        reg_loss = alpha * sum((p * p for p in model.parameters()))
        total_loss = data_loss + reg_loss

        # Measure accuracy from the sign of each model score.
        accuracy = [(yi > 0) == (scorei.data > 0) for yi, scorei in zip(y, scores)]
        acc = sum(accuracy) / len(accuracy)

        # Backpropagate once, then update parameters with a decaying learning rate.
        model.zero_grad()
        total_loss.backward()

        lr = 1.0 - 0.9 * step / STEPS
        for p in model.parameters():
            p.data -= lr * p.grad

        # Report progress periodically, including the final step.
        if step % 10 == 0 or step == STEPS - 1:
            print(f"step {step:3d} | loss {total_loss.data:.4f} | accuracy {acc * 100:.1f}%")

    # Sample the model over a grid to visualize its decision boundary.
    h = 0.25
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    mesh_scores = [model(list(point)) for point in mesh_points]
    decision_region = np.array([score.data > 0 for score in mesh_scores]).reshape(xx.shape)

    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, decision_region, cmap=plt.cm.Spectral, alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.Spectral, edgecolors="k")
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title(f"Decision Boundary (acc = {acc * 100:.1f}%)")
    plt.savefig("results/moons_scalar.png", dpi=150, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    main()
