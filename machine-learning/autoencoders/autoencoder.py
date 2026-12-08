"""Linear and nonlinear autoencoders on 8x8 digits, with PCA and denoising."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

SEED = 0
LATENT = 8
HIDDEN = 32


def load_split():
    digits = load_digits()
    images = digits.images.reshape(-1, 64).astype(np.float32) / 16.0
    labels = digits.target
    generator = torch.Generator().manual_seed(SEED)
    order = torch.randperm(images.shape[0], generator=generator)
    train = order[:1257]
    test = order[1257:]
    return (
        torch.tensor(images[train]),
        torch.tensor(images[test]),
        torch.tensor(labels[train]),
        torch.tensor(labels[test]),
        images,
        labels,
    )


class Autoencoder(torch.nn.Module):
    def __init__(self, latent: int = LATENT, hidden: int = HIDDEN, linear: bool = False) -> None:
        super().__init__()
        if linear:
            self.encoder = torch.nn.Linear(64, latent)
            self.decoder = torch.nn.Linear(latent, 64)
        else:
            self.encoder = torch.nn.Sequential(
                torch.nn.Linear(64, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, latent),
            )
            self.decoder = torch.nn.Sequential(
                torch.nn.Linear(latent, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, 64),
                torch.nn.Sigmoid(),
            )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(images))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)


def train(model, train_x, epochs: int = 200, batch: int = 128, lr: float = 1e-3, noise: float = 0.0):
    torch.manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(SEED + 1)
    history = []
    for _ in range(epochs):
        index = torch.randint(0, train_x.shape[0], (batch,), generator=generator)
        clean = train_x[index]
        inputs = clean
        if noise > 0:
            inputs = torch.clamp(clean + noise * torch.randn(clean.shape, generator=generator), 0.0, 1.0)
        reconstruction = model(inputs)
        loss = torch.nn.functional.mse_loss(reconstruction, clean)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))
    return history


def evaluate(model, test_x) -> float:
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(test_x), test_x).item())


def pca_error(train_x, test_x, components: int) -> float:
    pca = PCA(n_components=components, random_state=SEED)
    pca.fit(train_x.numpy())
    projected = pca.transform(test_x.numpy())
    rebuilt = pca.inverse_transform(projected)
    return float(np.mean((test_x.numpy() - rebuilt) ** 2))


def add_noise(images: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.clamp(images + sigma * torch.randn(images.shape, generator=generator), 0.0, 1.0)
