"""A multilayer perceptron with a hand-written backward pass."""

from __future__ import annotations

import numpy as np

TINY = {
    "w1": np.array([[0.5, -0.3], [0.8, 0.2]]),
    "b1": np.array([0.1, -0.2]),
    "w2": np.array([[1.2], [-0.7]]),
    "b2": np.array([0.05]),
}
TINY_X = np.array([[1.0, 0.5]])
TINY_Y = np.array([1.0])


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def initialise(sizes: list[int], seed: int = 0, scale: float = 1.0) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    layers = []
    for index in range(len(sizes) - 1):
        fan_in = sizes[index]
        layers.append(
            {
                "w": rng.normal(0.0, scale / np.sqrt(fan_in), (sizes[index], sizes[index + 1])),
                "b": np.zeros(sizes[index + 1]),
            }
        )
    return layers


def flatten(layers: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    params = {}
    for index, layer in enumerate(layers):
        params[f"w{index + 1}"] = layer["w"]
        params[f"b{index + 1}"] = layer["b"]
    return params


def loss_and_gradients(
    params: dict[str, np.ndarray], features: np.ndarray, labels: np.ndarray
) -> tuple[float, dict[str, np.ndarray]]:
    depth = len(params) // 2
    cache: dict[str, np.ndarray] = {"a0": features}
    current = features
    for index in range(1, depth + 1):
        linear = current @ params[f"w{index}"] + params[f"b{index}"]
        cache[f"z{index}"] = linear
        current = np.maximum(linear, 0.0) if index < depth else linear
        cache[f"a{index}"] = current
    logits = current[:, 0]
    loss = float(np.mean(np.logaddexp(0.0, logits) - labels * logits))
    probability = sigmoid(logits)
    delta = ((probability - labels) / len(labels))[:, None]
    grads: dict[str, np.ndarray] = {}
    for index in range(depth, 0, -1):
        grads[f"w{index}"] = cache[f"a{index - 1}"].T @ delta
        grads[f"b{index}"] = delta.sum(axis=0)
        if index > 1:
            hidden_delta = delta @ params[f"w{index}"].T
            delta = hidden_delta * (cache[f"z{index - 1}"] > 0.0)
    return loss, grads


def gradient_check(
    params: dict[str, np.ndarray], features: np.ndarray, labels: np.ndarray, epsilon: float = 1e-6
) -> dict[str, float]:
    _, analytic = loss_and_gradients(params, features, labels)
    errors = {}
    for name, value in params.items():
        numeric = np.zeros_like(value)
        for position in np.ndindex(value.shape):
            original = value[position]
            value[position] = original + epsilon
            plus, _ = loss_and_gradients(params, features, labels)
            value[position] = original - epsilon
            minus, _ = loss_and_gradients(params, features, labels)
            value[position] = original
            numeric[position] = (plus - minus) / (2 * epsilon)
        errors[name] = float(np.max(np.abs(numeric - analytic[name])))
    return errors


def train(
    params: dict[str, np.ndarray],
    features: np.ndarray,
    labels: np.ndarray,
    learning_rate: float = 0.1,
    epochs: int = 500,
    flip_first_layer: bool = False,
) -> list[float]:
    history = []
    for _ in range(epochs):
        loss, grads = loss_and_gradients(params, features, labels)
        history.append(loss)
        for name, value in params.items():
            if flip_first_layer and name == "w1":
                params[name] = value + learning_rate * grads[name]
            else:
                params[name] = value - learning_rate * grads[name]
    return history


def accuracy(params: dict[str, np.ndarray], features: np.ndarray, labels: np.ndarray) -> float:
    depth = len(params) // 2
    current = features
    for index in range(1, depth + 1):
        linear = current @ params[f"w{index}"] + params[f"b{index}"]
        current = np.maximum(linear, 0.0) if index < depth else linear
    predictions = (current[:, 0] >= 0.0).astype(float)
    return float(np.mean(predictions == labels))
