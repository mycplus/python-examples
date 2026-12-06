"""Train an MLP on two moons and compare it with logistic regression."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0
WIDTHS = (1, 2, 4, 8, 16, 32, 64)
DEPTHS = (1, 2, 3)
HIDDEN = 16
EPOCHS = 300
WIDTH_EPOCHS = 200


class MLP(torch.nn.Module):
    def __init__(self, layers: list[int]) -> None:
        super().__init__()
        modules: list[torch.nn.Module] = []
        for index in range(len(layers) - 1):
            modules.append(torch.nn.Linear(layers[index], layers[index + 1]))
            if index < len(layers) - 2:
                modules.append(torch.nn.ReLU())
        self.network = torch.nn.Sequential(*modules)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def data():
    features, labels = make_moons(n_samples=1000, noise=0.2, random_state=SEED)
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.3, random_state=SEED, stratify=labels
    )
    scaler = StandardScaler().fit(train_x)
    return (
        torch.tensor(scaler.transform(train_x), dtype=torch.float32),
        torch.tensor(scaler.transform(test_x), dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32),
        torch.tensor(test_y, dtype=torch.float32),
        scaler,
    )


def fit_mlp(train_x, train_y, hidden: int, depth: int, seed: int, epochs: int = EPOCHS):
    torch.manual_seed(seed)
    layers = [2] + [hidden] * depth + [1]
    model = MLP(layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = torch.nn.BCEWithLogitsLoss()
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(train_x)
        loss = loss_function(logits, train_y)
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))
    return model, history


def accuracy(model, features, labels) -> float:
    with torch.no_grad():
        predictions = (model(features) >= 0).float()
    return float((predictions == labels).float().mean().item())


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_x, test_x, train_y, test_y, _scaler = data()

    baseline = LogisticRegression(max_iter=1000).fit(train_x.numpy(), train_y.numpy())
    baseline_accuracy = accuracy_score(test_y.numpy(), baseline.predict(test_x.numpy()))
    print(f"data              {len(train_x)} training, {len(test_x)} test rows, two moons noise 0.2")
    print(f"logistic baseline {baseline_accuracy:.4f}")

    model, history = fit_mlp(train_x, train_y, HIDDEN, 2, SEED)
    mlp_accuracy = accuracy(model, test_x, test_y)
    print(f"mlp 2-{HIDDEN}-{HIDDEN}-1  {mlp_accuracy:.4f} after {EPOCHS} epochs, final loss {history[-1]:.4f}")

    width_rows = []
    for width in WIDTHS:
        scores = []
        for seed in range(5):
            candidate, _ = fit_mlp(train_x, train_y, width, 1, seed, epochs=WIDTH_EPOCHS)
            scores.append(accuracy(candidate, test_x, test_y))
        width_rows.append({"width": width, "mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1))})
    print("\nhidden width, one hidden layer, 5 seeds")
    for row in width_rows:
        print(f"  width {row['width']:>2}  accuracy {row['mean']:.4f} sd {row['sd']:.4f}")

    depth_rows = []
    for depth in DEPTHS:
        scores = [accuracy(fit_mlp(train_x, train_y, 32, depth, seed, epochs=WIDTH_EPOCHS)[0], test_x, test_y) for seed in range(5)]
        depth_rows.append({"depth": depth, "mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1))})
    print("\nhidden depth, width 32, 5 seeds")
    for row in depth_rows:
        print(f"  depth {row['depth']}  accuracy {row['mean']:.4f} sd {row['sd']:.4f}")

    grid = np.linspace(-3.0, 3.0, 160)
    grid_x, grid_y = np.meshgrid(grid, grid)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float32)
    with torch.no_grad():
        mlp_surface = torch.sigmoid(model(torch.tensor(points))).numpy().reshape(grid_x.shape)
    logistic_surface = baseline.predict_proba(points)[:, 1].reshape(grid_x.shape)

    payload = {
        "baseline_accuracy": float(baseline_accuracy),
        "mlp_accuracy": float(mlp_accuracy),
        "final_loss": float(history[-1]),
        "history": history,
        "widths": width_rows,
        "depths": depth_rows,
        "points": {
            "x": test_x.numpy().tolist(),
            "y": test_y.numpy().astype(int).tolist(),
        },
        "grid": {
            "min": -3.0,
            "max": 3.0,
            "size": 160,
            "mlp": mlp_surface[::2, ::2].tolist(),
            "logistic": logistic_surface[::2, ::2].tolist(),
        },
    }
    (RESULTS / "training.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("\nwrote training.json")


if __name__ == "__main__":
    main()
