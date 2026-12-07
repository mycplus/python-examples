"""Attention against a plain RNN on delayed recall, with the attention weights measured."""

from __future__ import annotations

import json
from pathlib import Path

import torch

import attention

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0
LENGTHS = (20, 40, 80)
TRAIN_ROWS = 512
TEST_ROWS = 256
EPOCHS = 700
HIDDEN = 32


class Recurrent(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn = torch.nn.RNN(input_size=1, hidden_size=HIDDEN, batch_first=True)
        self.head = torch.nn.Linear(HIDDEN, 1)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(sequences)
        return self.head(output[:, -1, :]).squeeze(-1)


def make_data(length: int, rows: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    sequences = torch.rand(rows, length, 1, generator=generator)
    return sequences, sequences[:, 0, 0]


def train_model(model, train_x, train_y, epochs: int = EPOCHS) -> list[float]:
    torch.manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = torch.nn.MSELoss()
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_function(model(train_x), train_y)
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))
    return history


def evaluate(model, features, targets) -> float:
    with torch.no_grad():
        return float(torch.nn.functional.mse_loss(model(features), targets).item())


def count_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def attention_weights(model, sequences: torch.Tensor, samples: int = 64) -> list[float]:
    with torch.no_grad():
        _, weights = model(sequences[:samples], return_weights=True)
    return weights.mean(dim=0).squeeze(0).tolist()


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    models = {}
    for length in LENGTHS:
        train_x, train_y = make_data(length, TRAIN_ROWS, 1)
        test_x, test_y = make_data(length, TEST_ROWS, 2)

        torch.manual_seed(SEED)
        recurrent = Recurrent()
        rnn_history = train_model(recurrent, train_x, train_y)

        torch.manual_seed(SEED)
        attended = attention.AttentionRecall(hidden=HIDDEN)
        attention_history = train_model(attended, train_x, train_y)

        weights = attention_weights(attended, test_x)
        rows.append(
            {
                "length": length,
                "rnn": evaluate(recurrent, test_x, test_y),
                "attention": evaluate(attended, test_x, test_y),
                "rnn_history": rnn_history,
                "attention_history": attention_history,
                "weight_on_first": weights[0],
                "attention_weights": weights,
            }
        )
        models[length] = (recurrent, attended, test_x)
        print(
            f"length {length:>2}  rnn {rows[-1]['rnn']:.6f}  attention {rows[-1]['attention']:.6f}  "
            f"weight on first {weights[0]:.6f} max other {max(weights[1:]):.3e} attention {rows[-1]['attention']:.3e}"
        )

    recurrent40, attended40, _ = models[40]
    payload = {
        "lengths": rows,
        "parameters": {
            "rnn": count_parameters(recurrent40),
            "attention": count_parameters(attended40),
        },
    }
    (RESULTS / "attention.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("\nparameters", payload["parameters"])
    print("wrote attention.json")


if __name__ == "__main__":
    main()
