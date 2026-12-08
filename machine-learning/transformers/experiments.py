"""Ablate the transformer block parts on delayed recall at length 80."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

import transformer

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0
LENGTH = 160
TRAIN_ROWS = 512
TEST_ROWS = 256
EPOCHS = 300

VARIANTS = {
    "full": {},
    "one_head": {"heads": 1},
    "no_ffn": {"use_ffn": False},
    "no_residual": {"residual": False},
    "no_norm": {"norm": False},
    "no_attention": {"use_attention": False},
}


def make_data(length: int, rows: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    sequences = torch.rand(rows, length, 1, generator=generator)
    return sequences, sequences[:, 0, 0]


def train_model(model, train_x, train_y, epochs: int = EPOCHS) -> tuple[list[float], float]:
    torch.manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = torch.nn.MSELoss()
    history = []
    started = time.perf_counter()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_function(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))
    return history, time.perf_counter() - started


def evaluate(model, features, targets) -> float:
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(features), targets).item())


def count_parameters(model) -> int:
    used = [model.embed, model.norm1, model.head]
    if model.use_attention:
        used.append(model.attention)
    if model.use_ffn:
        used.extend([model.norm2, model.feed_forward])
    return model.position.numel() + sum(
        parameter.numel() for module in used for parameter in module.parameters()
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    train_x, train_y = make_data(LENGTH, TRAIN_ROWS, 1)
    test_x, test_y = make_data(LENGTH, TEST_ROWS, 2)

    rows = []
    for name, options in VARIANTS.items():
        torch.manual_seed(SEED)
        model = transformer.TransformerRecall(**options)
        history, seconds = train_model(model, train_x, train_y)
        rows.append(
            {
                "variant": name,
                "test_mse": evaluate(model, test_x, test_y),
                "train_mse": history[-1],
                "seconds": seconds,
                "parameters": count_parameters(model),
                "history": history,
            }
        )
        print(
            f"{name:<12} test {rows[-1]['test_mse']:.6f}  train {rows[-1]['train_mse']:.6f}  "
            f"{seconds:.1f}s  {rows[-1]['parameters']} params"
        )

    heads = {}
    for name, options in (("full", {}), ("one_head", {"heads": 1})):
        torch.manual_seed(SEED)
        model = transformer.TransformerRecall(**options)
        train_model(model, train_x, train_y)
        with torch.no_grad():
            weights = model.attention_weights(test_x[:64])
        heads[name] = weights[:, :, 0, 0].mean(dim=0).tolist()
    print("\nweight on position 0 by head", heads)
    print("rounded full heads", [round(value, 3) for value in heads["full"]])
    print("rounded one head", round(heads["one_head"][0], 3))

    payload = {"length": LENGTH, "epochs": EPOCHS, "variants": rows, "heads": heads}
    (RESULTS / "ablations.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("\nwrote ablations.json")


if __name__ == "__main__":
    main()
