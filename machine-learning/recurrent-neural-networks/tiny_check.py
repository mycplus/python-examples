"""Print the tiny recurrent cell values and its three gradient checks."""

from __future__ import annotations

import numpy as np

import rnn

loss, analytic = rnn.gradients(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
print(f"loss {loss:.12f}")
for name, value in analytic.items():
    print(f"  {name} gradient {value.ravel()}")

torch_loss, torch_grads = rnn.torch_gradients(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
print(f"torch loss {torch_loss:.12f}")
for name in analytic:
    print(f"  {name:<3} manual against autograd {np.max(np.abs(analytic[name] - torch_grads[name])):.3e}")

numeric = rnn.finite_difference(rnn.TINY, rnn.TINY_INPUT, rnn.TINY_TARGET)
for name in analytic:
    print(f"  {name:<3} analytic against central differences {np.max(np.abs(analytic[name] - numeric[name])):.3e}")

for steps in (2, 4, 8, 16, 32, 64):
    print(f"first step gradient norm, {steps:>2} steps: {rnn.first_step_gradient_norm(steps):.6f}")
