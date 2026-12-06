"""Train a small CNN on 8x8 digits and compare it with an MLP and logistic regression."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0
EPOCHS = 60


class CNN(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = torch.nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = torch.nn.MaxPool2d(2)
        self.classifier = torch.nn.Linear(16 * 2 * 2, 10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.pool(torch.relu(self.conv1(images)))
        features = self.pool(torch.relu(self.conv2(features)))
        return self.classifier(features.flatten(1))


class MLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)



def augmented_data(train_x, train_y):
    images = [train_x]
    labels = [train_y]
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            moved = torch.zeros_like(train_x)
            source_rows = slice(max(0, dx), train_x.shape[2] + min(0, dx))
            target_rows = slice(max(0, -dx), train_x.shape[2] + min(0, -dx))
            source_cols = slice(max(0, dy), train_x.shape[3] + min(0, dy))
            target_cols = slice(max(0, -dy), train_x.shape[3] + min(0, -dy))
            moved[:, :, target_rows, target_cols] = train_x[:, :, source_rows, source_cols]
            images.append(moved)
            labels.append(train_y)
    return torch.cat(images), torch.cat(labels)

def build(model_class):
    torch.manual_seed(SEED)
    return model_class()


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def digits_data():
    bunch = load_digits()
    images = bunch.images / 16.0
    labels = bunch.target
    train_x, test_x, train_y, test_y = train_test_split(
        images, labels, test_size=0.3, random_state=SEED, stratify=labels
    )
    return (
        torch.tensor(train_x, dtype=torch.float32).unsqueeze(1),
        torch.tensor(test_x, dtype=torch.float32).unsqueeze(1),
        torch.tensor(train_y, dtype=torch.long),
        torch.tensor(test_y, dtype=torch.long),
        train_x,
        test_x,
        train_y,
        test_y,
    )


def train_model(model, train_x, train_y, epochs=EPOCHS, learning_rate=0.01):
    torch.manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = torch.nn.CrossEntropyLoss()
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_function(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))
    return history


def evaluate(model, features, labels) -> float:
    with torch.no_grad():
        predictions = model(features).argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def shifted(images: torch.Tensor, shift: int = 1) -> torch.Tensor:
    moved = torch.zeros_like(images)
    moved[:, :, :, shift:] = images[:, :, :, :-shift]
    return moved


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_x, test_x, train_y, test_y, raw_train, raw_test, raw_labels, raw_test_labels = digits_data()

    cnn = build(CNN)
    cnn_history = train_model(cnn, train_x, train_y)
    cnn_accuracy = evaluate(cnn, test_x, test_y)

    mlp = build(MLP)
    mlp_history = train_model(mlp, train_x, train_y)
    mlp_accuracy = evaluate(mlp, test_x, test_y)

    baseline = LogisticRegression(max_iter=2000).fit(raw_train.reshape(len(raw_train), -1), raw_labels)
    baseline_accuracy = accuracy_score(raw_test_labels, baseline.predict(raw_test.reshape(len(raw_test), -1)))

    print(f"data              {len(train_x)} training, {len(test_x)} test images, 8x8, 10 classes")
    print(f"cnn               {cnn_accuracy:.4f}, {count_parameters(cnn)} parameters")
    print(f"mlp               {mlp_accuracy:.4f}, {count_parameters(mlp)} parameters")
    print(f"logistic          {baseline_accuracy:.4f}, {64 * 10 + 10} parameters")

    cnn_shifted = evaluate(cnn, shifted(test_x), test_y)
    mlp_shifted = evaluate(mlp, shifted(test_x), test_y)
    print(f"shifted by 1 px   cnn {cnn_shifted:.4f}, mlp {mlp_shifted:.4f}")

    augmented_x, augmented_y = augmented_data(train_x, train_y)
    augmented_cnn = build(CNN)
    train_model(augmented_cnn, augmented_x, augmented_y, epochs=100)
    augmented_mlp = build(MLP)
    train_model(augmented_mlp, augmented_x, augmented_y, epochs=100)
    augmented = {
        "cnn_clean": evaluate(augmented_cnn, test_x, test_y),
        "cnn_shifted": evaluate(augmented_cnn, shifted(test_x), test_y),
        "mlp_clean": evaluate(augmented_mlp, test_x, test_y),
        "mlp_shifted": evaluate(augmented_mlp, shifted(test_x), test_y),
        "rows": len(augmented_x),
    }
    print("\naugmented with shifts, 100 epochs")
    print(f"  cnn clean {augmented['cnn_clean']:.4f}  shifted {augmented['cnn_shifted']:.4f}")
    print(f"  mlp clean {augmented['mlp_clean']:.4f}  shifted {augmented['mlp_shifted']:.4f}")

    subset_rows = []
    indices = np.arange(len(train_x))
    from sklearn.model_selection import train_test_split as split
    for size in (100, 200, 400):
        chosen, _ = split(indices, train_size=size, stratify=train_y.numpy(), random_state=1)
        small_cnn = build(CNN)
        train_model(small_cnn, train_x[chosen], train_y[chosen])
        small_mlp = build(MLP)
        train_model(small_mlp, train_x[chosen], train_y[chosen])
        small_logistic = LogisticRegression(max_iter=2000).fit(
            raw_train[chosen].reshape(len(chosen), -1), raw_labels[chosen]
        )
        subset_rows.append(
            {
                "rows": size,
                "cnn": evaluate(small_cnn, test_x, test_y),
                "mlp": evaluate(small_mlp, test_x, test_y),
                "logistic": float(
                    (
                        small_logistic.predict(raw_test.reshape(len(raw_test), -1))
                        == raw_test_labels
                    ).mean()
                ),
            }
        )
    print("\nreduced training sets")
    for row in subset_rows:
        print(f"  {row['rows']:>3} rows  cnn {row['cnn']:.4f}  mlp {row['mlp']:.4f}  logistic {row['logistic']:.4f}")

    with torch.no_grad():
        filters = cnn.conv1.weight.detach().numpy()[:, 0]
        sample = test_x[0:1]
        feature_maps = torch.relu(cnn.conv1(sample)).detach().numpy()[0]
        pooled = cnn.pool(torch.relu(cnn.conv1(sample))).detach().numpy()[0]

    payload = {
        "cnn_accuracy": cnn_accuracy,
        "mlp_accuracy": mlp_accuracy,
        "logistic_accuracy": float(baseline_accuracy),
        "cnn_parameters": count_parameters(cnn),
        "mlp_parameters": count_parameters(mlp),
        "logistic_parameters": 64 * 10 + 10,
        "cnn_history": cnn_history,
        "mlp_history": mlp_history,
        "cnn_shifted": cnn_shifted,
        "mlp_shifted": mlp_shifted,
        "filters": filters.tolist(),
        "feature_maps": feature_maps.tolist(),
        "pooled": pooled.tolist(),
        "sample_image": sample.numpy()[0, 0].tolist(),
        "sample_label": int(test_y[0].item()),
        "augmented": augmented,
        "subset_rows": subset_rows,
        "train_rows": len(train_x),
        "test_rows": len(test_x),
    }
    (RESULTS / "digits.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("\nwrote digits.json")


if __name__ == "__main__":
    main()
