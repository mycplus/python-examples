"""Training-loop mechanics: accumulation, schedules, batch scaling and clipping."""

from __future__ import annotations

import math

import torch


def make_data(length: int, rows: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    sequences = torch.rand(rows, length, 1, generator=generator)
    return sequences, sequences[:, 0, 0]


def learning_rate(step: int, base: float, schedule: str, total: int, warmup: int) -> float:
    if schedule == "constant":
        return base
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def batch_gradients(model, sequences, targets):
    model.zero_grad()
    loss = torch.nn.functional.mse_loss(model(sequences), targets)
    loss.backward()
    return {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}


def accumulated_gradients(model, sequences, targets, micro_batches: int):
    model.zero_grad()
    size = sequences.shape[0] // micro_batches
    for index in range(micro_batches):
        piece = slice(index * size, (index + 1) * size)
        loss = torch.nn.functional.mse_loss(model(sequences[piece]), targets[piece])
        loss.backward()
    for parameter in model.parameters():
        parameter.grad /= micro_batches
    return {name: parameter.grad.detach().clone() for name, parameter in model.named_parameters()}


def train(
    model,
    train_x,
    train_y,
    steps: int = 300,
    batch_size: int = 64,
    learning_rate_value: float = 0.01,
    schedule: str = "constant",
    warmup: int = 50,
    accumulation: int = 1,
    clip: float | None = None,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate_value)
    generator = torch.Generator().manual_seed(seed + 1)
    losses = []
    gradient_norms = []
    micro = batch_size // accumulation
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, learning_rate_value, schedule, steps, warmup)
        indices = torch.randperm(train_x.shape[0], generator=generator)[:batch_size]
        optimizer.zero_grad()
        total = 0.0
        for piece in range(accumulation):
            batch = indices[piece * micro:(piece + 1) * micro]
            loss = torch.nn.functional.mse_loss(model(train_x[batch]), train_y[batch])
            loss.backward()
            total += float(loss.item())
        if accumulation > 1:
            for parameter in model.parameters():
                parameter.grad /= accumulation
        if clip is not None:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            gradient_norms.append(float(norm))
        optimizer.step()
        losses.append(total / accumulation)
    return {"losses": losses, "norms": gradient_norms}
