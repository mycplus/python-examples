"""Scaled dot-product attention by hand and in PyTorch, plus a small attention model."""

from __future__ import annotations

import numpy as np
import torch

QUERY = np.array([[1.0, 0.0], [0.0, 1.0]])
KEY = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
VALUE = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def attention(query: np.ndarray, key: np.ndarray, value: np.ndarray, scale: bool = True) -> dict[str, np.ndarray]:
    dimension = query.shape[-1]
    scores = query @ key.T
    if scale:
        scores = scores / np.sqrt(dimension)
    weights = softmax(scores)
    return {"scores": scores, "weights": weights, "output": weights @ value}


def torch_attention(query: np.ndarray, key: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = torch.tensor(query, dtype=torch.float64)
    k = torch.tensor(key, dtype=torch.float64)
    v = torch.tensor(value, dtype=torch.float64)
    scores = q @ k.T / np.sqrt(q.shape[-1])
    weights = torch.softmax(scores, dim=-1)
    return weights.numpy(), (weights @ v).numpy()


class AttentionRecall(torch.nn.Module):
    """One attention head reading the whole sequence from the last position."""

    def __init__(self, hidden: int = 32, max_length: int = 128) -> None:
        super().__init__()
        self.embed = torch.nn.Linear(1, hidden)
        self.position = torch.nn.Parameter(torch.zeros(1, max_length, hidden))
        self.query = torch.nn.Linear(hidden, hidden)
        self.key = torch.nn.Linear(hidden, hidden)
        self.value = torch.nn.Linear(hidden, hidden)
        self.head = torch.nn.Linear(hidden, 1)
        self.hidden = hidden

    def forward(self, sequences: torch.Tensor, return_weights: bool = False):
        length = sequences.shape[1]
        hidden = self.embed(sequences) + self.position[:, :length, :]
        query = self.query(hidden[:, -1, :]).unsqueeze(1)
        keys = self.key(hidden)
        values = self.value(hidden)
        scores = torch.bmm(query, keys.transpose(1, 2)) / np.sqrt(self.hidden)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights, values).squeeze(1)
        prediction = self.head(context).squeeze(-1)
        if return_weights:
            return prediction, weights
        return prediction
