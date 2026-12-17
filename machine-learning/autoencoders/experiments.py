"""Reconstruction by latent size, denoising and latent codes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import autoencoder

RESULTS = Path(__file__).resolve().parent / "results"
LATENTS = (2, 4, 8, 16, 32)
EPOCHS = 600
LONG_EPOCHS = 6000
LONG_LATENTS = (8, 32)
LR = 2e-3


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_x, test_x, _train_y, test_y, _images, _labels = autoencoder.load_split()

    rows = []
    models = {}
    for latent in LATENTS:
        torch.manual_seed(0)
        linear = autoencoder.Autoencoder(latent=latent, linear=True)
        autoencoder.train(linear, train_x, epochs=EPOCHS, lr=LR)
        torch.manual_seed(0)
        nonlinear = autoencoder.Autoencoder(latent=latent, linear=False)
        autoencoder.train(nonlinear, train_x, epochs=EPOCHS, lr=LR)
        rows.append(
            {
                "latent": latent,
                "linear": autoencoder.evaluate(linear, test_x),
                "nonlinear": autoencoder.evaluate(nonlinear, test_x),
                "pca": autoencoder.pca_error(train_x, test_x, latent),
            }
        )
        models[latent] = nonlinear
        print(
            f"latent {latent:>2}  linear {rows[-1]['linear']:.6f}  "
            f"nonlinear {rows[-1]['nonlinear']:.6f}  pca {rows[-1]['pca']:.6f}"
        )

    long_rows = []
    for latent in LONG_LATENTS:
        torch.manual_seed(0)
        linear = autoencoder.Autoencoder(latent=latent, linear=True)
        autoencoder.train(linear, train_x, epochs=LONG_EPOCHS, lr=LR)
        torch.manual_seed(0)
        nonlinear = autoencoder.Autoencoder(latent=latent, linear=False)
        autoencoder.train(nonlinear, train_x, epochs=LONG_EPOCHS, lr=LR)
        long_rows.append(
            {
                "latent": latent,
                "steps": LONG_EPOCHS,
                "linear": autoencoder.evaluate(linear, test_x),
                "nonlinear": autoencoder.evaluate(nonlinear, test_x),
                "pca": autoencoder.pca_error(train_x, test_x, latent),
            }
        )
        print(
            f"long latent {latent:>2}  steps {LONG_EPOCHS}  linear {long_rows[-1]['linear']:.6f}  "
            f"nonlinear {long_rows[-1]['nonlinear']:.6f}  pca {long_rows[-1]['pca']:.6f}"
        )

    noisy_test = autoencoder.add_noise(test_x, 0.30, 11)
    denoiser = autoencoder.Autoencoder(latent=8, linear=False)
    autoencoder.train(denoiser, train_x, epochs=EPOCHS, lr=LR, noise=0.30)
    with torch.no_grad():
        cleaned = denoiser(noisy_test)
    denoise = {
        "sigma": 0.30,
        "noisy_baseline": float(torch.nn.functional.mse_loss(noisy_test, test_x).item()),
        "denoised": float(torch.nn.functional.mse_loss(cleaned, test_x).item()),
        "clean_input": autoencoder.evaluate(denoiser, test_x),
    }
    print("denoise", denoise)
    print(f"noisy {denoise['noisy_baseline']:.6f} denoised {denoise['denoised']:.6f} clean {denoise['clean_input']:.6f}")

    torch.manual_seed(0)
    two = autoencoder.Autoencoder(latent=2, linear=False)
    autoencoder.train(two, train_x, epochs=EPOCHS, lr=LR)
    with torch.no_grad():
        codes = two.encode(test_x).numpy()
    code_points = [
        {"x": float(code[0]), "y": float(code[1]), "label": int(label)}
        for code, label in zip(codes, test_y)
    ]

    with torch.no_grad():
        sample = test_x[:8]
        rebuilt = models[8](sample).numpy()
        reconstructed = models[8](test_x).numpy()

    payload = {
        "rows": rows,
        "long_rows": long_rows,
        "denoise": denoise,
        "codes": code_points,
        "originals": sample.numpy().tolist(),
        "reconstructed_sample": rebuilt.tolist(),
        "reconstruction_mse": float(np.mean((test_x.numpy() - reconstructed) ** 2)),
    }
    (RESULTS / "autoencoders.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote autoencoders.json")


if __name__ == "__main__":
    main()
