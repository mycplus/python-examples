"""A pre-norm transformer block, its ablations, and a hand layer-normalisation check."""

from __future__ import annotations

import numpy as np
import torch

LAYER_INPUT = np.array([1.0, 2.0, 3.0, 4.0])


def layer_norm(values: np.ndarray, gain: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = values.mean()
    variance = values.var()
    return gain * (values - mean) / np.sqrt(variance + eps) + bias


def torch_layer_norm(values: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    layer = torch.nn.LayerNorm(values.shape[-1], eps=eps).double()
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.zero_()
        return layer(torch.tensor(values, dtype=torch.float64)).numpy()


class TransformerRecall(torch.nn.Module):
    """One pre-norm transformer block reading the sequence from the last position."""

    def __init__(
        self,
        hidden: int = 32,
        heads: int = 4,
        feed_forward: int = 64,
        residual: bool = True,
        norm: bool = True,
        use_ffn: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.embed = torch.nn.Linear(1, hidden)
        self.position = torch.nn.Parameter(torch.zeros(1, 320, hidden))
        self.norm1 = torch.nn.LayerNorm(hidden)
        self.norm2 = torch.nn.LayerNorm(hidden)
        self.attention = torch.nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.feed_forward = torch.nn.Sequential(
            torch.nn.Linear(hidden, feed_forward),
            torch.nn.ReLU(),
            torch.nn.Linear(feed_forward, hidden),
        )
        self.head = torch.nn.Linear(hidden, 1)
        self.residual = residual
        self.norm = norm
        self.use_ffn = use_ffn
        self.use_attention = use_attention
        self.hidden = hidden

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        length = sequences.shape[1]
        hidden = self.embed(sequences) + self.position[:, :length, :]
        query = hidden[:, -1:, :]
        source = self.norm1(hidden) if self.norm else hidden
        if self.use_attention:
            context, _ = self.attention(query, source, source)
        else:
            context = source.mean(dim=1, keepdim=True).expand(-1, 1, -1)
        hidden = query + context if self.residual else context
        if self.use_ffn:
            source = self.norm2(hidden) if self.norm else hidden
            transformed = self.feed_forward(source)
            hidden = hidden + transformed if self.residual else transformed
        return self.head(hidden).squeeze(-1).squeeze(-1)

    def attention_weights(self, sequences: torch.Tensor) -> torch.Tensor:
        """Per-head attention weights of the last-position query, shape (batch, heads, 1, length)."""
        length = sequences.shape[1]
        hidden = self.embed(sequences) + self.position[:, :length, :]
        query = hidden[:, -1:, :]
        source = self.norm1(hidden) if self.norm else hidden
        _, weights = self.attention(
            query, source, source, need_weights=True, average_attn_weights=False
        )
        return weights
