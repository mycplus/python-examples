"""A single recurrent cell by hand, in NumPy, and its gradients through time."""

from __future__ import annotations

import numpy as np
import torch

TINY = {
    "wx": np.array([[0.5, -0.2], [0.3, 0.4]]),
    "wh": np.array([[0.6, 0.1], [-0.2, 0.5]]),
    "b": np.array([0.1, -0.1]),
    "wy": np.array([[0.8], [-0.6]]),
    "by": np.array([0.05]),
}
TINY_INPUT = np.array([[1.0, 0.5], [0.2, -0.3], [0.7, 0.1]])
TINY_TARGET = np.array([0.4])


def forward(
    params: dict[str, np.ndarray],
    inputs: np.ndarray,
    target: np.ndarray = TINY_TARGET,
) -> tuple[float, dict[str, np.ndarray]]:
    steps = inputs.shape[0]
    hiddens = [np.zeros(params["wh"].shape[0])]
    for step in range(steps):
        hiddens.append(
            np.tanh(inputs[step] @ params["wx"] + hiddens[-1] @ params["wh"] + params["b"])
        )
    prediction = hiddens[-1] @ params["wy"] + params["by"]
    loss = float(np.mean((prediction - target) ** 2))
    cache = {"hidden": np.array(hiddens), "prediction": prediction}
    return loss, cache


def gradients(params: dict[str, np.ndarray], inputs: np.ndarray, target: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    loss, cache = forward(params, inputs, target)
    hidden = cache["hidden"]
    prediction = cache["prediction"]
    delta = (2.0 / len(target)) * (prediction - target)
    grads = {
        "wy": hidden[-1][:, None] @ delta[None, :],
        "by": delta.copy(),
        "wx": np.zeros_like(params["wx"]),
        "wh": np.zeros_like(params["wh"]),
        "b": np.zeros_like(params["b"]),
    }
    carry = delta @ params["wy"].T
    for step in range(len(inputs) - 1, -1, -1):
        raw = carry * (1.0 - hidden[step + 1] ** 2)
        grads["wx"] += inputs[step][:, None] @ raw[None, :]
        grads["wh"] += hidden[step][:, None] @ raw[None, :]
        grads["b"] += raw
        carry = raw @ params["wh"].T
    return loss, grads


def torch_gradients(params: dict[str, np.ndarray], inputs: np.ndarray, target: np.ndarray):
    tensors = {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=True)
        for name, value in params.items()
    }
    hidden = torch.zeros(params["wh"].shape[0], dtype=torch.float64)
    for step in range(inputs.shape[0]):
        hidden = torch.tanh(
            torch.tensor(inputs[step], dtype=torch.float64) @ tensors["wx"]
            + hidden @ tensors["wh"]
            + tensors["b"]
        )
    prediction = hidden @ tensors["wy"] + tensors["by"]
    loss = ((prediction - torch.tensor(target, dtype=torch.float64)) ** 2).mean()
    loss.backward()
    return float(loss.item()), {name: tensor.grad.numpy().copy() for name, tensor in tensors.items()}


def finite_difference(params, inputs, target, epsilon: float = 1e-6) -> dict[str, np.ndarray]:
    _, _analytic = gradients(params, inputs, target)
    numeric = {}
    for name, value in params.items():
        out = np.zeros_like(value)
        for position in np.ndindex(value.shape):
            original = value[position]
            value[position] = original + epsilon
            plus, _ = forward(params, inputs, target)
            value[position] = original - epsilon
            minus, _ = forward(params, inputs, target)
            value[position] = original
            out[position] = (plus - minus) / (2 * epsilon)
        numeric[name] = out
    return numeric


def linear_chain(weight: float, steps: int) -> float:
    """The derivative factor of a linear recurrence after the given number of steps."""
    return float(weight**steps)


def scalar_gradient(weight: float, steps: int, drive: float = 1.0, target: float = 1.0) -> float:
    """Gradient of a squared error at the end of a scalar tanh recurrence, back to h_0."""
    hidden = [0.0]
    for _ in range(steps):
        hidden.append(float(np.tanh(weight * hidden[-1] + drive)))
    carry = 2.0 * (hidden[-1] - target)
    for step in range(steps, 0, -1):
        carry *= weight * (1.0 - hidden[step] ** 2)
    return carry


def first_step_gradient_norm(steps: int, hidden: int = 8, seed: int = 0, replicates: int = 50) -> float:
    """Norm of the gradient reaching the input weight at step 0, averaged over random sequences."""
    rng = np.random.default_rng(seed)
    norms = []
    for _ in range(replicates):
        params = {
            "wx": rng.normal(0.0, 1.0, (2, hidden)),
            "wh": rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, hidden)),
            "b": np.zeros(hidden),
            "wy": rng.normal(0.0, 1.0, (hidden, 1)),
            "by": np.zeros(1),
        }
        inputs = rng.uniform(0.0, 1.0, (steps, 2))
        target = np.array([0.5])
        _, grads = gradients(params, inputs, target)
        norms.append(float(np.linalg.norm(grads["wx"][0])))
    return float(np.mean(norms))
