"""Delayed recall: predict the first value of a sequence after reading all of it."""

from __future__ import annotations

import json
from pathlib import Path

import torch

import rnn

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0
LENGTHS = (5, 10, 20, 40)
TRAIN_ROWS = 512
TEST_ROWS = 256
EPOCHS = 300
HIDDEN = 32


class Recurrent(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn = torch.nn.RNN(input_size=1, hidden_size=HIDDEN, batch_first=True)
        self.head = torch.nn.Linear(HIDDEN, 1)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(sequences)
        return self.head(output[:, -1, :]).squeeze(-1)


class DenseFlat(torch.nn.Module):
    def __init__(self, length: int) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(length, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        return self.network(sequences).squeeze(-1)


class DenseCausal(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = torch.nn.Sequential(
            torch.nn.Linear(1, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        return self.network(sequences[:, -1, :]).squeeze(-1)


def make_data(length: int, rows: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    sequences = torch.rand(rows, length, 1, generator=generator)
    targets = sequences[:, 0, 0]
    return sequences, targets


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


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for length in LENGTHS:
        train_x, train_y = make_data(length, TRAIN_ROWS, 1)
        test_x, test_y = make_data(length, TEST_ROWS, 2)

        torch.manual_seed(SEED)
        recurrent = Recurrent()
        recurrent_history = train_model(recurrent, train_x, train_y)

        torch.manual_seed(SEED)
        flat = DenseFlat(length)
        flat_history = train_model(flat, train_x, train_y)

        torch.manual_seed(SEED)
        causal = DenseCausal()
        causal_history = train_model(causal, train_x, train_y)

        rows.append(
            {
                "length": length,
                "rnn": evaluate(recurrent, test_x, test_y),
                "dense_flat": evaluate(flat, test_x, test_y),
                "dense_causal": evaluate(causal, test_x, test_y),
                "rnn_history": recurrent_history,
                "flat_history": flat_history,
                "causal_history": causal_history,
            }
        )
        print(
            f"length {length:>2}  rnn {rows[-1]['rnn']:.6f}  "
            f"dense flat {rows[-1]['dense_flat']:.6f}  causal {rows[-1]['dense_causal']:.6f}"
        )

    decay = {}
    for weight in (0.5, 0.9, 1.1, 1.5):
        decay[str(weight)] = {
            str(steps): abs(rnn.linear_chain(weight, steps)) for steps in (5, 10, 20, 40, 80)
        }
    print("\nlinearised derivative factor")
    for weight, values in decay.items():
        print(f"  weight {weight}: " + ", ".join(f"{steps}:{value:.3e}" for steps, value in values.items()))

    payload = {"lengths": rows, "decay": decay}
    (RESULTS / "recall.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("\nwrote recall.json")


if __name__ == "__main__":
    main()
