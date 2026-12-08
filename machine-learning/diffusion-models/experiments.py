"""Train a 2D denoiser, sample from it, and measure the result."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

import diffusion

RESULTS = Path(__file__).resolve().parent / "results"
TRAIN_ROWS = 4000
TEST_ROWS = 500
TRAIN_STEPS = 20000
SAMPLES = 1000


def nearest_distance(samples: torch.Tensor, reference: torch.Tensor) -> float:
    distances = torch.cdist(samples, reference)
    return float(distances.min(dim=1).values.mean().item())


def denoise_error(model, test_points: torch.Tensor, seed: int = 0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(test_points.shape, generator=generator)
    buckets = [(0, 50), (50, 100), (100, 150), (150, 200)]
    out = {}
    for low, high in buckets:
        time = torch.randint(low, high, (test_points.shape[0],), generator=generator)
        bar = diffusion.ALPHA_BARS[time].float().unsqueeze(-1)
        xt = torch.sqrt(bar) * test_points + torch.sqrt(1.0 - bar) * noise
        with torch.no_grad():
            predicted = model(xt, time)
        out[f"{low}-{high}"] = float(torch.nn.functional.mse_loss(predicted, noise).item())
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_points = diffusion.make_data(TRAIN_ROWS, 1)
    test_points = diffusion.make_data(TEST_ROWS, 2)

    started = time.perf_counter()
    model, losses = diffusion.train_denoiser(train_points, steps=TRAIN_STEPS)
    training_seconds = time.perf_counter() - started

    started = time.perf_counter()
    samples = diffusion.sample(model, SAMPLES, steps=200, seed=10)
    full_seconds = time.perf_counter() - started
    started = time.perf_counter()
    fast_samples = diffusion.sample(model, SAMPLES, steps=50, seed=10)
    fast_seconds = time.perf_counter() - started

    metrics = {
        "training_seconds": training_seconds,
        "full_steps": 200,
        "full_seconds": full_seconds,
        "fast_steps": 50,
        "fast_seconds": fast_seconds,
        "final_loss": losses[-1],
        "first_loss": losses[0],
        "sample_nn_distance": nearest_distance(samples, train_points),
        "fast_nn_distance": nearest_distance(fast_samples, train_points),
        "real_nn_distance": nearest_distance(test_points, train_points),
        "denoise_error": denoise_error(model, test_points),
    }
    print(json.dumps(metrics, indent=1))
    print("learning rate 0.001")
    print(f"training {metrics['training_seconds']:.1f} s, sample {metrics['sample_nn_distance']:.6f}, "
          f"fast {metrics['fast_nn_distance']:.6f}, real {metrics['real_nn_distance']:.6f}")
    print("denoise rounded", {key: round(value, 4) for key, value in metrics['denoise_error'].items()})

    payload = {
        "metrics": metrics,
        "train_points": train_points[:800].tolist(),
        "samples": samples[:800].tolist(),
        "fast_samples": fast_samples[:400].tolist(),
        "losses": losses[::100],
    }
    (RESULTS / "diffusion.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote diffusion.json")


if __name__ == "__main__":
    main()
