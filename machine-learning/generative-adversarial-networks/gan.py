"""An eight-Gaussian GAN: data, networks, training loop and coverage."""

from __future__ import annotations

import math

import torch

CENTRES = torch.tensor(
    [
        [math.cos(2 * math.pi * index / 8) * 2.0, math.sin(2 * math.pi * index / 8) * 2.0]
        for index in range(8)
    ],
    dtype=torch.float32,
)
NOISE = 8
HIDDEN = 64


def make_data(rows: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 8, (rows,), generator=generator)
    noise = torch.randn(rows, 2, generator=generator) * 0.10
    return CENTRES[labels] + noise


def make_noise(rows: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(rows, NOISE, generator=generator)


class Generator(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(NOISE, HIDDEN),
            torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN, HIDDEN),
            torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN, 2),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        return self.network(noise)


class Discriminator(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(2, HIDDEN),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(HIDDEN, HIDDEN),
            torch.nn.LeakyReLU(0.2),
            torch.nn.Linear(HIDDEN, 1),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.network(points).squeeze(-1)


def coverage(samples: torch.Tensor, threshold: float = 0.6) -> dict:
    distances = torch.cdist(samples, CENTRES)
    nearest = distances.argmin(dim=1)
    close = distances.min(dim=1).values < threshold
    counts = torch.bincount(nearest[close], minlength=8).float()
    share = counts / max(1.0, float(close.sum()))
    covered = int((share > 0.02).sum().item())
    return {
        "covered_modes": covered,
        "share": share.tolist(),
        "close_share": float(close.float().mean().item()),
    }


def train(seed: int = 0, steps: int = 4000, batch: int = 256, lr: float = 2e-4):
    torch.manual_seed(seed)
    generator = Generator()
    discriminator = Discriminator()
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    loss = torch.nn.BCEWithLogitsLoss()
    rng = torch.Generator().manual_seed(seed + 1)
    real = make_data(4096, seed + 2)
    history = []
    for step in range(steps):
        index = torch.randint(0, real.shape[0], (batch,), generator=rng)
        real_batch = real[index]
        fake = generator(make_noise(batch, rng)).detach()

        discriminator_optimizer.zero_grad()
        real_logits = discriminator(real_batch)
        fake_logits = discriminator(fake)
        d_loss = loss(real_logits, torch.ones_like(real_logits)) + loss(
            fake_logits, torch.zeros_like(fake_logits)
        )
        d_loss.backward()
        discriminator_optimizer.step()

        generator_optimizer.zero_grad()
        output = discriminator(generator(make_noise(batch, rng)))
        g_loss = loss(output, torch.ones_like(output))
        g_loss.backward()
        generator_optimizer.step()

        if (step + 1) % 50 == 0:
            with torch.no_grad():
                probe = generator(make_noise(512, rng))
                stats = coverage(probe)
            history.append(
                {
                    "step": step + 1,
                    "d_loss": float(d_loss.item()),
                    "g_loss": float(g_loss.item()),
                    "covered": stats["covered_modes"],
                    "close_share": stats["close_share"],
                }
            )
    return generator, discriminator, history
