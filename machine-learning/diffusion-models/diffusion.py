"""The forward noising process, a reverse step, and the 2D denoiser."""

from __future__ import annotations

import numpy as np
import torch

STEPS = 200
BETA_START = 1e-4
BETA_END = 0.02
BETAS = torch.linspace(BETA_START, BETA_END, STEPS, dtype=torch.float64)
ALPHAS = 1.0 - BETAS
ALPHA_BARS = torch.cumprod(ALPHAS, dim=0)

TINY_X0 = np.array([0.5, -0.3])
TINY_EPS = np.array([0.2, -0.1])
TINY_T = 50


def alpha_bar(step: int) -> float:
    return float(ALPHA_BARS[step])


def forward_sample(x0: np.ndarray, step: int, epsilon: np.ndarray) -> np.ndarray:
    bar = alpha_bar(step)
    return np.sqrt(bar) * x0 + np.sqrt(1.0 - bar) * epsilon


def reverse_mean(xt: np.ndarray, step: int, epsilon: np.ndarray) -> np.ndarray:
    beta = float(BETAS[step])
    alpha = float(ALPHAS[step])
    bar = alpha_bar(step)
    return (xt - beta / np.sqrt(1.0 - bar) * epsilon) / np.sqrt(alpha)


def posterior_mean(x0: np.ndarray, xt: np.ndarray, step: int) -> np.ndarray:
    """Closed-form mean of q(x_{t-1} | x_t, x_0)."""
    beta = float(BETAS[step])
    alpha = float(ALPHAS[step])
    bar = alpha_bar(step)
    previous = alpha_bar(step - 1) if step > 0 else 1.0
    first = np.sqrt(previous) * beta / (1.0 - bar)
    second = np.sqrt(alpha) * (1.0 - previous) / (1.0 - bar)
    return first * x0 + second * xt


def torch_forward_sample(x0: torch.Tensor, step: int, epsilon: torch.Tensor) -> torch.Tensor:
    bar = ALPHA_BARS[step]
    return torch.sqrt(bar) * x0 + torch.sqrt(1.0 - bar) * epsilon


class Denoiser(torch.nn.Module):
    """Predicts the noise in x_t, given x_t and the time step."""

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(10, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        fraction = step.float().unsqueeze(-1) / STEPS
        frequencies = torch.tensor([1.0, 2.0, 4.0, 8.0]) * 2 * np.pi
        angles = fraction * frequencies
        features = torch.cat([x, torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.network(features)


def make_data(rows: int, seed: int):
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, np.pi, rows // 2)
    first = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    second = np.stack([1 - np.cos(angles), 0.5 - np.sin(angles)], axis=1)
    points = np.concatenate([first, second])
    points += rng.normal(0.0, 0.05, points.shape)
    return torch.tensor(points, dtype=torch.float32)


def train_denoiser(points: torch.Tensor, steps: int = 3000, batch: int = 256, seed: int = 0):
    torch.manual_seed(seed)
    model = Denoiser()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed + 1)
    losses = []
    for _ in range(steps):
        index = torch.randint(0, points.shape[0], (batch,), generator=generator)
        x0 = points[index]
        time = torch.randint(0, STEPS, (batch,), generator=generator)
        noise = torch.randn(x0.shape, generator=generator)
        bar = ALPHA_BARS[time].float().unsqueeze(-1)
        xt = torch.sqrt(bar) * x0 + torch.sqrt(1.0 - bar) * noise
        prediction = model(xt, time)
        loss = torch.nn.functional.mse_loss(prediction, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return model, losses


@torch.no_grad()
def sample(model: Denoiser, rows: int, steps: int = STEPS, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, 2, generator=generator)
    schedule = np.linspace(STEPS - 1, 0, steps).astype(int)
    for position, step in enumerate(schedule):
        time = torch.full((rows,), int(step), dtype=torch.long)
        predicted = model(x, time)
        beta = BETAS[step].float()
        alpha = ALPHAS[step].float()
        bar = ALPHA_BARS[step].float()
        x = (x - beta / torch.sqrt(1.0 - bar) * predicted) / torch.sqrt(alpha)
        if position < len(schedule) - 1:
            x = x + torch.sqrt(beta) * torch.randn(x.shape, generator=generator)
    return x
