"""Optimizers used in the F09 experiments: gradient descent, momentum, Adam, SGD."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler

W_LRS = [0.001, 0.01, 0.1, 0.5, 0.9, 1.0, 1.1]
W_STEPS = 25
W_TARGET = 0.01
W_MAX_STEPS = 10_000
QUADRATIC_STEPS = 200
QUADRATIC_TARGET = 0.01
BATCH_LRS = [0.1, 0.2, 0.24, 0.3]
MINIBATCH_LRS = [0.005, 0.01, 0.02, 0.05, 0.1]
SGD_LRS = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
EPOCHS = 200
MINIBATCH_SIZE = 32
TARGET_RMSE = 54.0


def w2_trajectory(lr: float, steps: int = W_STEPS) -> list[dict]:
    """f(w) = w^2, start w = 1; update w <- w - lr * 2w."""
    rows = []
    w = 1.0
    for step in range(1, steps + 1):
        w = w - lr * 2 * w
        rows.append({"step": step, "w": float(w), "loss": float(w * w)})
    return rows


def w2_steps_to_target(lr: float, target: float = W_TARGET, max_steps: int = W_MAX_STEPS):
    w = 1.0
    for step in range(1, max_steps + 1):
        w = w - lr * 2 * w
        if w * w < target:
            return step
    return None


def quadratic_loss(w: np.ndarray) -> float:
    return float(w[0] ** 2 + 100 * w[1] ** 2)


def run_quadratic(method: str, lr: float, steps: int = QUADRATIC_STEPS, beta: float = 0.9) -> dict:
    """f(w) = w1^2 + 100 w2^2, start (1, 1); returns steps to loss < 0.01 and final loss."""
    w = np.array([1.0, 1.0])
    velocity = np.zeros(2)
    m = np.zeros(2)
    v = np.zeros(2)
    reached = None
    for step in range(1, steps + 1):
        grad = np.array([2 * w[0], 200 * w[1]])
        if method == "gd":
            w = w - lr * grad
        elif method == "momentum":
            velocity = beta * velocity + grad
            w = w - lr * velocity
        elif method == "adam":
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            m_hat = m / (1 - 0.9**step)
            v_hat = v / (1 - 0.999**step)
            w = w - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        else:
            raise ValueError(method)
        if reached is None and quadratic_loss(w) < QUADRATIC_TARGET:
            reached = step
    return {"steps": reached, "loss": quadratic_loss(w)}


def diabetes_data():
    data = load_diabetes()
    x = StandardScaler().fit_transform(data.data)
    y = data.target
    design = np.column_stack([np.ones(len(x)), x])
    w_star, *_ = np.linalg.lstsq(design, y, rcond=None)
    optimal_rmse = float(np.sqrt(np.mean((design @ w_star - y) ** 2)))
    return design, y, w_star, optimal_rmse


def rmse(design: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.mean((design @ w - y) ** 2)))


def batch_curve(design: np.ndarray, y: np.ndarray, lr: float, epochs: int = EPOCHS) -> tuple[list[float], int]:
    w = np.zeros(design.shape[1])
    curve: list[float] = []
    for _ in range(epochs):
        grad = 2 / len(y) * design.T @ (design @ w - y)
        w = w - lr * grad
        curve.append(rmse(design, y, w))
    return curve, 1


def sgd_curve(design: np.ndarray, y: np.ndarray, lr: float, epochs: int = EPOCHS, seed: int = 0) -> tuple[list[float], int]:
    w = np.zeros(design.shape[1])
    rng = np.random.default_rng(seed)
    curve: list[float] = []
    for _ in range(epochs):
        for index in rng.permutation(len(y)):
            row = design[index]
            w = w - lr * 2 * row * (row @ w - y[index])
        curve.append(rmse(design, y, w))
    return curve, len(y)


def minibatch_curve(
    design: np.ndarray, y: np.ndarray, lr: float, epochs: int = EPOCHS, size: int = MINIBATCH_SIZE, seed: int = 1
) -> tuple[list[float], int]:
    w = np.zeros(design.shape[1])
    rng = np.random.default_rng(seed)
    curve: list[float] = []
    updates = 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), size):
            batch = order[start:start + size]
            rows = design[batch]
            w = w - lr * 2 / len(batch) * rows.T @ (rows @ w - y[batch])
            updates += 1
        curve.append(rmse(design, y, w))
    return curve, updates // epochs


def first_below(curve: list[float], target: float = TARGET_RMSE):
    for epoch, value in enumerate(curve, start=1):
        if value < target:
            return epoch
    return None
