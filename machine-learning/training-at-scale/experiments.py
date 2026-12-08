"""Measure accumulation, schedules, batch scaling and clipping on one task."""

from __future__ import annotations

import json
from pathlib import Path

import torch

import training
import transformer

RESULTS = Path(__file__).resolve().parent / "results"
LENGTH = 40
STEPS = 300
BATCH = 64
TRAIN_X, TRAIN_Y = training.make_data(LENGTH, 512, 1)
TEST_X, TEST_Y = training.make_data(LENGTH, 256, 2)


def evaluate(model) -> float:
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(TEST_X), TEST_Y).item())


def fit(**options) -> tuple[dict, float]:
    torch.manual_seed(0)
    model = transformer.TransformerRecall()
    result = training.train(model, TRAIN_X, TRAIN_Y, **options)
    return result, evaluate(model)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    model = transformer.TransformerRecall()
    indices = torch.arange(256)
    full = training.batch_gradients(model, TRAIN_X[indices], TRAIN_Y[indices])
    accumulated = training.accumulated_gradients(model, TRAIN_X[indices], TRAIN_Y[indices], 4)
    differences = {
        name: float(torch.max(torch.abs(full[name] - accumulated[name]))) for name in full
    }
    gradient_difference = max(differences.values())
    print(f"accumulation gradient difference {gradient_difference:.3e}")

    full_result, full_test = fit(steps=STEPS, batch_size=256, learning_rate_value=0.01)
    accum_result, accum_test = fit(
        steps=STEPS, batch_size=256, accumulation=4, learning_rate_value=0.01
    )
    print(f"full batch final {full_result['losses'][-1]:.6f} test {full_test:.6f}")
    print(f"accumulated final {accum_result['losses'][-1]:.6f} test {accum_test:.6f}")

    schedules = []
    for rate in (0.03, 0.05, 0.08):
        for schedule in ("constant", "warmup_cosine"):
            result, test = fit(learning_rate_value=rate, schedule=schedule)
            schedules.append(
                {
                    "rate": rate,
                    "schedule": schedule,
                    "final": result["losses"][-1],
                    "max": max(result["losses"]),
                    "test": test,
                }
            )
            print(
                f"rate {rate} {schedule:<13} final {result['losses'][-1]:.6f} "
                f"max {max(result['losses']):.6f} test {test:.6f}"
            )

    batches = []
    for batch_size, rate in ((64, 0.01), (512, 0.01), (512, 0.08)):
        result, test = fit(batch_size=batch_size, learning_rate_value=rate)
        batches.append(
            {
                "batch": batch_size,
                "rate": rate,
                "final": result["losses"][-1],
                "max": max(result["losses"]),
                "test": test,
            }
        )
        print(
            f"batch {batch_size} rate {rate} final {result['losses'][-1]:.6f} "
            f"max {max(result['losses']):.6f} test {test:.6f}"
        )

    clipping = []
    for clip in (None, 1.0, 0.1):
        result, test = fit(learning_rate_value=0.05, clip=clip)
        clipping.append(
            {
                "clip": clip,
                "final": result["losses"][-1],
                "max": max(result["losses"]),
                "test": test,
            }
        )
        print(
            f"clip {clip} final {result['losses'][-1]:.6f} "
            f"max {max(result['losses']):.6f} test {test:.6f}"
        )

    constant_result, _ = fit(learning_rate_value=0.05, schedule="constant")
    warm_result, _ = fit(learning_rate_value=0.05, schedule="warmup_cosine")

    payload = {
        "length": LENGTH,
        "steps": STEPS,
        "batch": BATCH,
        "accumulation": {
            "gradient_difference": gradient_difference,
            "full_final": full_result["losses"][-1],
            "full_test": full_test,
            "accumulated_final": accum_result["losses"][-1],
            "accumulated_test": accum_test,
        },
        "schedules": schedules,
        "batches": batches,
        "clipping": clipping,
        "curves": {
            "constant": constant_result["losses"],
            "warmup_cosine": warm_result["losses"],
        },
    }
    (RESULTS / "training.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("\nwrote training.json")


if __name__ == "__main__":
    main()
