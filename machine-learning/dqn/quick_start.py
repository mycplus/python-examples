"""A complete deep Q-network that learns to balance a pole. Needs PyTorch only."""

import copy
import math
import random
from collections import deque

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

def start():
    return tuple(random.uniform(-0.05, 0.05) for _ in range(4))

def best_action(net, state):
    with torch.no_grad():
        return net(torch.tensor(state) / SCALE).argmax().item()

def test(net, trips=20):
    total = 0
    for _ in range(trips):
        state, fell, steps = start(), False, 0
        while not fell and steps < 500:
            state, fell = step(state, best_action(net, state))
            steps += 1
        total += steps
    return total / trips

random.seed(3)
torch.manual_seed(3)
net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
target_net = copy.deepcopy(net)
adam = torch.optim.Adam(net.parameters(), lr=0.001)
memory = deque(maxlen=20_000)
best_net, best_score = copy.deepcopy(net), 0
state, steps = start(), 0

for t in range(1, 15_001):
    explore = max(0.05, 1 - t / 5_000)
    action = random.randrange(2) if random.random() < explore else best_action(net, state)
    after, fell = step(state, action)
    memory.append((state, action, after, fell))
    steps += 1
    state = after
    if fell or steps == 500:
        state, steps = start(), 0

    if t >= 1_000:
        s, a, s2, end = zip(*random.sample(memory, 64))
        with torch.no_grad():
            ahead = target_net(torch.tensor(s2) / SCALE).max(dim=1).values
            target = 1 + 0.99 * ahead * (1 - torch.tensor(end, dtype=torch.float32))
        guess = net(torch.tensor(s) / SCALE)[torch.arange(64), torch.tensor(a)]
        loss = nn.functional.smooth_l1_loss(guess, target)
        adam.zero_grad()
        loss.backward()
        adam.step()
    if t % 500 == 0:
        target_net.load_state_dict(net.state_dict())
    if t % 1_000 == 0:
        score = test(net)
        print(f"after {t:6} steps: {score:5.0f}")
        if score > best_score:
            best_net, best_score = copy.deepcopy(net), score

print(f"last network: {test(net, 100):.0f}, best network kept: {test(best_net, 100):.0f}")
