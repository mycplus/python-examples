"""Print the forward step, the exact reverse step, and the marginal statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import diffusion

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    xt = diffusion.forward_sample(diffusion.TINY_X0, diffusion.TINY_T, diffusion.TINY_EPS)
    recovered = diffusion.reverse_mean(xt, diffusion.TINY_T, diffusion.TINY_EPS)
    print(f"beta range {diffusion.BETA_START:.4f} {diffusion.BETA_END:.2f}")
    print("alpha bar at step 50", f"{diffusion.alpha_bar(diffusion.TINY_T):.12f}")
    print("x_t", xt)
    posterior = diffusion.posterior_mean(diffusion.TINY_X0, xt, diffusion.TINY_T)
    print("posterior mean", posterior)
    print("recovered mean", recovered)
    print(f"posterior difference {float(np.max(np.abs(recovered - posterior))):.3e}")

    torch_xt = diffusion.torch_forward_sample(
        torch.tensor(diffusion.TINY_X0, dtype=torch.float64),
        diffusion.TINY_T,
        torch.tensor(diffusion.TINY_EPS, dtype=torch.float64),
    ).numpy()
    print("numpy and torch forward difference", float(np.max(np.abs(xt - torch_xt))))

    rng = np.random.default_rng(0)
    samples = rng.normal(size=(20000, 2)) * np.sqrt(1.0 - diffusion.alpha_bar(diffusion.TINY_T))
    samples = samples + np.sqrt(diffusion.alpha_bar(diffusion.TINY_T)) * diffusion.TINY_X0
    print("empirical mean", samples.mean(axis=0))
    print("expected mean", np.sqrt(diffusion.alpha_bar(diffusion.TINY_T)) * diffusion.TINY_X0)
    print("empirical variance", samples.var(axis=0))
    print("expected variance", 1.0 - diffusion.alpha_bar(diffusion.TINY_T))

    payload = {
        "alpha_bar": diffusion.alpha_bar(diffusion.TINY_T),
        "xt": xt.tolist(),
        "posterior": posterior.tolist(),
        "recovered": recovered.tolist(),
        "posterior_difference": float(np.max(np.abs(recovered - posterior))),
        "forward_difference": float(np.max(np.abs(xt - torch_xt))),
        "empirical_mean": samples.mean(axis=0).tolist(),
        "expected_mean": (np.sqrt(diffusion.alpha_bar(diffusion.TINY_T)) * diffusion.TINY_X0).tolist(),
        "empirical_variance": samples.var(axis=0).tolist(),
        "expected_variance": 1.0 - diffusion.alpha_bar(diffusion.TINY_T),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
