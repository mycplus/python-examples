"""REINFORCE with a baseline: a small policy network learns to balance a pole. Needs PyTorch only."""

import math
import random

import torch
from torch import nn

SCALE = torch.tensor([2.4, 3.0, 0.21, 3.0])              # brings the four numbers to a similar size

def step(state, action):
    """The world: a cart with a pole on it. Returns the new state and whether the pole fell."""
    x, speed, angle, spin = state
    push = ((10 if action else -10) + 0.05 * spin**2 * math.sin(angle)) / 1.1
    turn = (9.8 * math.sin(angle) - math.cos(angle) * push) / (0.5 * (4 / 3 - 0.1 * math.cos(angle) ** 2 / 1.1))
    pull = push - 0.05 * turn * math.cos(angle) / 1.1
    state = (x + 0.02 * speed, speed + 0.02 * pull, angle + 0.02 * spin, spin + 0.02 * turn)
    return state, abs(state[0]) > 2.4 or abs(state[2]) > math.radians(12)

def trip(policy):
    """Play until the pole falls or 500 steps have passed. Actions are drawn from the policy."""
    states, actions, fell = [], [], False
    state = tuple(random.uniform(-0.05, 0.05) for _ in range(4))
    while not fell and len(states) < 500:
        with torch.no_grad():
            chances = policy(torch.tensor(state) / SCALE).softmax(dim=0).tolist()
        action = random.choices((0, 1), weights=chances)[0]
        states.append(state)
        actions.append(action)
        state, fell = step(state, action)
    return states, actions

random.seed(0)
torch.manual_seed(0)
policy = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
adam = torch.optim.Adam(policy.parameters(), lr=0.003)

for update in range(1, 101):
    states, actions, gains, lengths = [], [], [], []
    for _ in range(10):                                  # ten trips with the current policy
        s, a = trip(policy)
        later, total = [], 0
        for _ in s:                                      # every step earns 1 point; add up from the end
            total = 1 + 0.99 * total
            later.append(total)
        states += s
        actions += a
        gains += reversed(later)
        lengths.append(len(s))

    gains = torch.tensor(gains)
    better = gains - gains.mean()                        # better or worse than usual?
    log_chance = policy(torch.tensor(states) / SCALE).log_softmax(dim=1)
    chosen = log_chance[torch.arange(len(actions)), torch.tensor(actions)]
    loss = -(chosen * better).mean()
    adam.zero_grad()
    loss.backward()
    adam.step()
    if update % 10 == 0:
        print(f"after {update:3} updates: {sum(lengths) / 10:4.0f} steps")
