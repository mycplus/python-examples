"""LSTM against a plain RNN on delayed recall, with gates and gradients measured."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import lstm

RESULTS = Path(__file__).resolve().parent / "results"
SEED = 0
LENGTHS = (5, 10, 20, 40)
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


class LongShortTerm(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn = torch.nn.LSTM(input_size=1, hidden_size=HIDDEN, batch_first=True)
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


def gate_trace(model, sequences: torch.Tensor, samples: int = 64) -> dict[str, list[float]]:
    params = {
        "weight_ih": model.rnn.weight_ih_l0.detach(),
        "weight_hh": model.rnn.weight_hh_l0.detach(),
        "bias_ih": model.rnn.bias_ih_l0.detach(),
        "bias_hh": model.rnn.bias_hh_l0.detach(),
    }
    traces = []
    for index in range(samples):
        traces.append(lstm.gates_from_weights(params, sequences[index, :, 0].numpy()))
    out = {}
    for name in ("input_mean", "forget_mean", "forget_max", "forget_high", "output_mean"):
        out[name] = np.mean([trace[name] for trace in traces], axis=0).tolist()
    return out


def first_step_gradient(model, sequences, targets) -> float:
    inputs = sequences.clone().requires_grad_(True)
    loss = torch.nn.functional.mse_loss(model(inputs), targets)
    loss.backward()
    return float(inputs.grad[:, 0, :].norm(dim=1).mean().item())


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
        gated = LongShortTerm()
        lstm_history = train_model(gated, train_x, train_y)

        rows.append(
            {
                "length": length,
                "rnn": evaluate(recurrent, test_x, test_y),
                "lstm": evaluate(gated, test_x, test_y),
                "rnn_history": rnn_history,
                "lstm_history": lstm_history,
                "rnn_first_gradient": first_step_gradient(recurrent, test_x, test_y),
                "lstm_first_gradient": first_step_gradient(gated, test_x, test_y),
            }
        )
        models[length] = (recurrent, gated, test_x, test_y)
        print(
            f"length {length:>2}  rnn {rows[-1]['rnn']:.6f}  lstm {rows[-1]['lstm']:.6f}  "
            f"first-step gradient rnn {rows[-1]['rnn_first_gradient']:.3e} "
            f"lstm {rows[-1]['lstm_first_gradient']:.3e}"
        )

    recurrent40, gated40, test40, _ = models[40]
    trace = gate_trace(gated40, test40)
    print("\nforget gate on length 40, mean across units, maximum, and share above 0.9")
    for index in (0, 9, 19, 39):
        print(
            f"  step {index:>2}: mean {trace['forget_mean'][index]:.6f} "
            f"max {trace['forget_max'][index]:.6f} share {trace['forget_high'][index]:.6f}"
        )

    payload = {
        "lengths": rows,
        "parameters": {
            "rnn": count_parameters(recurrent40),
            "lstm": count_parameters(gated40),
        },
        "gate_trace": trace,
    }
    (RESULTS / "lstm.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("\nwrote lstm.json")


if __name__ == "__main__":
    main()
