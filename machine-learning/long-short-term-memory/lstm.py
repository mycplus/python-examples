"""One LSTM step by hand, and the manual gate loop used on trained weights."""

from __future__ import annotations

import numpy as np
import torch

# Input size 2, hidden size 2. Gate order in PyTorch is input, forget, cell, output.
W_IH = np.array(
    [
        [0.5, -0.2], [0.1, 0.3],     # input gate, two units
        [0.3, 0.4], [-0.1, 0.2],     # forget gate
        [-0.4, 0.6], [0.2, -0.3],    # candidate
        [0.2, -0.5], [0.4, 0.1],     # output gate
    ]
)
W_HH = np.array(
    [
        [0.1, 0.2], [-0.1, 0.1],
        [0.3, -0.1], [0.0, 0.2],
        [0.2, 0.4], [-0.3, 0.1],
        [-0.2, 0.1], [0.1, -0.2],
    ]
)
B_IH = np.array([0.1, 0.05, 0.2, 0.1, -0.1, 0.0, 0.05, -0.05])
B_HH = np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0, -0.05, 0.0])
INPUT = np.array([1.0, 0.5])
STATE = np.zeros(2)


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def step(weights: dict[str, np.ndarray], x: np.ndarray, h: np.ndarray, c: np.ndarray):
    """One LSTM step, gates computed from the concatenated input and state."""
    size = weights["w_hh"].shape[1]
    gates = weights["w_ih"] @ x + weights["b_ih"] + weights["w_hh"] @ h + weights["b_hh"]
    input_gate = sigmoid(gates[0:size])
    forget_gate = sigmoid(gates[size:2 * size])
    candidate = np.tanh(gates[2 * size:3 * size])
    output_gate = sigmoid(gates[3 * size:4 * size])
    cell = forget_gate * c + input_gate * candidate
    hidden = output_gate * np.tanh(cell)
    return {
        "input": input_gate,
        "forget": forget_gate,
        "candidate": candidate,
        "output": output_gate,
        "cell": cell,
        "hidden": hidden,
    }


TINY = {"w_ih": W_IH, "w_hh": W_HH, "b_ih": B_IH, "b_hh": B_HH}


def torch_step(weights: dict[str, np.ndarray], x: np.ndarray, h: np.ndarray, c: np.ndarray):
    cell = torch.nn.LSTMCell(2, 2).double()
    with torch.no_grad():
        cell.weight_ih.copy_(torch.tensor(weights["w_ih"], dtype=torch.float64))
        cell.weight_hh.copy_(torch.tensor(weights["w_hh"], dtype=torch.float64))
        cell.bias_ih.copy_(torch.tensor(weights["b_ih"], dtype=torch.float64))
        cell.bias_hh.copy_(torch.tensor(weights["b_hh"], dtype=torch.float64))
        hidden, cell_state = cell(
            torch.tensor(x, dtype=torch.float64).reshape(1, 2),
            (torch.tensor(h, dtype=torch.float64).reshape(1, 2),
             torch.tensor(c, dtype=torch.float64).reshape(1, 2)),
        )
    return hidden.numpy()[0], cell_state.numpy()[0]


def gates_from_weights(params: dict[str, torch.Tensor], inputs: np.ndarray) -> dict[str, np.ndarray]:
    """Run the manual gate loop over a sequence using trained PyTorch weights."""
    size = params["weight_hh"].shape[1]
    hidden = np.zeros(size)
    cell = np.zeros(size)
    history = {
        "input_mean": [],
        "forget_mean": [],
        "forget_max": [],
        "forget_high": [],
        "output_mean": [],
    }
    for step_index in range(inputs.shape[0]):
        result = step(
            {
                "w_ih": params["weight_ih"].numpy(),
                "w_hh": params["weight_hh"].numpy(),
                "b_ih": (params["bias_ih"] + params["bias_hh"]).numpy(),
                "b_hh": np.zeros(4 * size),
            },
            np.atleast_1d(inputs[step_index]),
            hidden,
            cell,
        )
        hidden = result["hidden"]
        cell = result["cell"]
        history["input_mean"].append(float(result["input"].mean()))
        history["forget_mean"].append(float(result["forget"].mean()))
        history["forget_max"].append(float(result["forget"].max()))
        history["forget_high"].append(float((result["forget"] > 0.9).mean()))
        history["output_mean"].append(float(result["output"].mean()))
    return {name: values for name, values in history.items()}
