"""Train the GAN across seeds and capture a successful and a collapsed run."""

from __future__ import annotations

import json
from pathlib import Path

import torch

import gan

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (0, 1, 2, 3, 4)
STEPS = 2000
SAMPLES = 1000


def evaluate(generator, real: torch.Tensor) -> dict:
    with torch.no_grad():
        samples = generator(gan.make_noise(SAMPLES, torch.Generator().manual_seed(99)))
    stats = gan.coverage(samples)
    distances = torch.cdist(samples, real).min(dim=1).values.mean()
    return {
        "covered_modes": stats["covered_modes"],
        "share": stats["share"],
        "close_share": stats["close_share"],
        "nn_distance": float(distances.item()),
        "samples": samples.tolist(),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("learning rate 0.0002, batch 256, betas 0.5 and 0.999")
    real = gan.make_data(4000, 7)
    runs = []
    for seed in SEEDS:
        generator, _, history = gan.train(seed, steps=STEPS)
        result = evaluate(generator, real)
        result["seed"] = seed
        result["history"] = history
        runs.append(result)
        print(
            f"seed {seed}: modes {result['covered_modes']}, "
            f"close {result['close_share']:.3f}, nn {result['nn_distance']:.4f}"
        )

    best = max(runs, key=lambda run: (run["covered_modes"], run["close_share"]))
    worst = min(runs, key=lambda run: (run["covered_modes"], -run["close_share"]))
    real_distance = float(torch.cdist(real[:500], real[500:]).min(dim=1).values.mean().item())

    payload = {
        "steps": STEPS,
        "seeds": SEEDS,
        "runs": [
            {key: value for key, value in run.items() if key != "samples"} for run in runs
        ],
        "best": {"seed": best["seed"], "samples": best["samples"], "history": best["history"]},
        "worst": {"seed": worst["seed"], "samples": worst["samples"], "history": worst["history"]},
        "real_nn_distance": real_distance,
        "centres": gan.CENTRES.tolist(),
        "real_sample": real[:800].tolist(),
    }
    (RESULTS / "gan.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"best seed {best['seed']} modes {best['covered_modes']}")
    print(f"worst seed {worst['seed']} modes {worst['covered_modes']}")
    print(f"real nearest-neighbour distance {real_distance:.6f}")
    print("wrote gan.json")


if __name__ == "__main__":
    main()
