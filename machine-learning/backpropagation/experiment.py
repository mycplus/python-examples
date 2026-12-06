"""Compare manual gradients with finite differences and autograd, then train."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import backprop

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0
EPOCHS = 500
LEARNING_RATE = 0.1


def torch_loss_and_gradients(params: dict[str, np.ndarray], features, labels):
    tensors = {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in params.items()
    }
    depth = len(tensors) // 2
    current = torch.tensor(features, dtype=torch.float64)
    for index in range(1, depth + 1):
        linear = current @ tensors[f"w{index}"] + tensors[f"b{index}"]
        current = torch.relu(linear) if index < depth else linear
    logits = current[:, 0]
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.tensor(labels, dtype=torch.float64), reduction="mean"
    )
    loss.backward()
    grads = {name: tensor.grad.detach().numpy().copy() for name, tensor in tensors.items()}
    return float(loss.item()), grads, tensors


def moons_data():
    features, labels = make_moons(n_samples=1000, noise=0.2, random_state=SEED)
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.3, random_state=SEED, stratify=labels
    )
    scaler = StandardScaler().fit(train_x)
    return (
        scaler.transform(train_x),
        scaler.transform(test_x),
        train_y.astype(float),
        test_y.astype(float),
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {}

    tiny_params = {name: value.copy() for name, value in backprop.TINY.items()}
    tiny_loss, tiny_grads = backprop.loss_and_gradients(
        tiny_params, backprop.TINY_X, backprop.TINY_Y
    )
    tiny_hidden = np.maximum(backprop.TINY_X @ tiny_params["w1"] + tiny_params["b1"], 0.0)
    tiny_probability = float(backprop.sigmoid(tiny_hidden @ tiny_params["w2"] + tiny_params["b2"])[0, 0])
    print(f"tiny loss {tiny_loss:.12f}, output {tiny_probability:.12f}")
    for name, value in tiny_grads.items():
        print(f"  {name} gradient {value.ravel()}")

    tiny_errors = backprop.gradient_check(tiny_params, backprop.TINY_X, backprop.TINY_Y)
    print("\ntiny gradient check, analytic against central differences")
    for name, error in tiny_errors.items():
        print(f"  {name:<3} {error:.3e}")

    torch_tiny_loss, torch_tiny_grads, _ = torch_loss_and_gradients(
        tiny_params, backprop.TINY_X, backprop.TINY_Y
    )
    autograd_errors = {
        name: float(np.max(np.abs(tiny_grads[name] - torch_tiny_grads[name])))
        for name in tiny_grads
    }
    print(f"\ntiny autograd loss {torch_tiny_loss:.12f}")
    print(f"  exact match on all four parameters: {all(error == 0.0 for error in autograd_errors.values())}")

    rng = np.random.default_rng(3)
    deep_features = rng.normal(size=(8, 2))
    deep_labels = (rng.random(8) < 0.5).astype(float)
    deep_layers = backprop.initialise([2, 4, 4, 1], seed=7)
    deep_params = backprop.flatten(deep_layers)
    deep_loss, _ = backprop.loss_and_gradients(deep_params, deep_features, deep_labels)
    deep_errors = backprop.gradient_check(deep_params, deep_features, deep_labels)
    print(f"\ndeep network loss {deep_loss:.6f}")
    for name, error in deep_errors.items():
        print(f"  {name:<3} {error:.3e}")
    payload["deep"] = {"loss": deep_loss, "errors": deep_errors}

    train_x, test_x, train_y, test_y = moons_data()
    layers = backprop.initialise([2, 16, 16, 1], seed=11)
    manual_params = backprop.flatten(layers)
    history = backprop.train(manual_params, train_x, train_y, LEARNING_RATE, EPOCHS)
    manual_accuracy = backprop.accuracy(manual_params, test_x, test_y)
    print(f"\nmanual training: accuracy {manual_accuracy:.4f}, final loss {history[-1]:.4f}")

    flipped_layers = backprop.initialise([2, 16, 16, 1], seed=11)
    flipped_params = backprop.flatten(flipped_layers)
    flipped_history = backprop.train(
        flipped_params, train_x, train_y, LEARNING_RATE, EPOCHS, flip_first_layer=True
    )
    flipped_accuracy = backprop.accuracy(flipped_params, test_x, test_y)
    print(f"sign-flipped w1: accuracy {flipped_accuracy:.4f}, final loss {flipped_history[-1]:.4f}")

    torch_params = {name: value.copy() for name, value in manual_params.items()}
    torch_loss, torch_grads, tensors = torch_loss_and_gradients(torch_params, train_x, train_y)
    manual_loss, manual_grads = backprop.loss_and_gradients(torch_params, train_x, train_y)
    training_errors = {
        name: float(np.max(np.abs(manual_grads[name] - torch_grads[name]))) for name in manual_grads
    }
    print(f"\nfull training set: loss manual {manual_loss:.6f}, torch {torch_loss:.6f}")
    print(f"  largest manual against autograd difference below 1e-15: {max(training_errors.values()) < 1e-15}")

    torch_layers = backprop.initialise([2, 16, 16, 1], seed=11)
    torch_start = backprop.flatten(torch_layers)
    tensors = {
        name: torch.tensor(value.copy(), dtype=torch.float64, requires_grad=True)
        for name, value in torch_start.items()
    }
    optimizer = torch.optim.SGD(tensors.values(), lr=LEARNING_RATE)
    x_tensor = torch.tensor(train_x, dtype=torch.float64)
    y_tensor = torch.tensor(train_y, dtype=torch.float64)
    torch_history = []
    depth = len(tensors) // 2
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        current = x_tensor
        for index in range(1, depth + 1):
            linear = current @ tensors[f"w{index}"] + tensors[f"b{index}"]
            current = torch.relu(linear) if index < depth else linear
        loss = torch.nn.functional.binary_cross_entropy_with_logits(current[:, 0], y_tensor)
        loss.backward()
        optimizer.step()
        torch_history.append(float(loss.item()))
    with torch.no_grad():
        current = torch.tensor(test_x, dtype=torch.float64)
        for index in range(1, depth + 1):
            linear = current @ tensors[f"w{index}"] + tensors[f"b{index}"]
            current = torch.relu(linear) if index < depth else linear
        torch_accuracy = float(((current[:, 0] >= 0) == torch.tensor(test_y, dtype=torch.bool)).float().mean())
    print(f"torch training: accuracy {torch_accuracy:.4f}, final loss {torch_history[-1]:.4f}")

    payload.update(
        {
            "tiny": {
                "loss": tiny_loss,
                "output": tiny_probability,
                "gradients": {name: value.tolist() for name, value in tiny_grads.items()},
                "finite_difference_errors": tiny_errors,
                "autograd_errors": autograd_errors,
                "torch_loss": torch_tiny_loss,
            },
            "moons": {
                "manual_accuracy": manual_accuracy,
                "manual_final_loss": history[-1],
                "manual_history": history,
                "flipped_accuracy": flipped_accuracy,
                "flipped_final_loss": flipped_history[-1],
                "flipped_history": flipped_history,
                "torch_accuracy": torch_accuracy,
                "torch_final_loss": torch_history[-1],
                "torch_history": torch_history,
                "gradient_errors": training_errors,
                "manual_loss": manual_loss,
                "torch_loss": torch_loss,
            },
        }
    )
    (RESULTS / "backprop.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\nwrote backprop.json")


if __name__ == "__main__":
    main()
