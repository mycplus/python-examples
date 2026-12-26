"""An actor-critic agent learns to balance a pole. Needs PyTorch only."""

import math
import random

import torch
from torch import nn

SCALE = torch.tensor([2.4, 3.0, 0.21, 3.0])              # brings the four numbers to a similar size

def start():
    return tuple(random.uniform(-0.05, 0.05) for _ in range(4))

def step(state, action):
    """The world: a cart with a pole on it. Returns the new state and whether the pole fell."""
    x, speed, angle, spin = state
    push = ((10 if action else -10) + 0.05 * spin**2 * math.sin(angle)) / 1.1
    turn = (9.8 * math.sin(angle) - math.cos(angle) * push) / (0.5 * (4 / 3 - 0.1 * math.cos(angle) ** 2 / 1.1))
    pull = push - 0.05 * turn * math.cos(angle) / 1.1
    state = (x + 0.02 * speed, speed + 0.02 * pull, angle + 0.02 * spin, spin + 0.02 * turn)
    return state, abs(state[0]) > 2.4 or abs(state[2]) > math.radians(12)

def network(outputs):
    return nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, outputs))

def value(states):
    return 100 * critic(states / SCALE)[..., 0]          # 100 is the largest possible value here

random.seed(0)
torch.manual_seed(0)
actor, critic = network(2), network(1)
adam_actor = torch.optim.Adam(actor.parameters(), lr=0.003)
adam_critic = torch.optim.Adam(critic.parameters(), lr=0.003)
worlds, ages, finished = [start() for _ in range(10)], [0] * 10, []

for update in range(1, 313):                             # 312 updates x 32 steps x 10 worlds = 100,000 steps
    before, after, actions, fell, ended = [], [], [], [], []
    for _ in range(32):
        states = torch.tensor(worlds)
        with torch.no_grad():
            chosen = torch.multinomial(actor(states / SCALE).softmax(dim=1), 1)[:, 0]
        results = [step(s, a) for s, a in zip(worlds, chosen.tolist())]
        ages = [age + 1 for age in ages]
        stop = [down or age == 500 for (_, down), age in zip(results, ages)]
        before.append(states)
        after.append(torch.tensor([s for s, _ in results]))
        actions.append(chosen)
        fell.append(torch.tensor([float(down) for _, down in results]))
        ended.append(torch.tensor([float(s) for s in stop]))
        finished += [age for age, s in zip(ages, stop) if s]
        worlds = [start() if s else r[0] for r, s in zip(results, stop)]
        ages = [0 if s else age for age, s in zip(ages, stop)]

    before, after, actions = torch.stack(before), torch.stack(after), torch.stack(actions)
    with torch.no_grad():
        now = value(before)
        surprise = 1 + 0.99 * value(after) * (1 - torch.stack(fell)) - now
    better, total = [], 0
    for s, e in zip(reversed(surprise), reversed(ended)):
        total = s + 0.99 * 0.95 * (1 - e) * total        # this surprise plus a share of the later ones
        better.insert(0, total)
    better = torch.stack(better)
    goal = now + better                                  # what the critic should have said

    push = (better - better.mean()) / better.std()
    log_chance = actor(before / SCALE).log_softmax(dim=2).gather(2, actions[..., None])[..., 0]
    adam_actor.zero_grad()
    (-(log_chance * push).mean()).backward()
    adam_actor.step()
    for _ in range(5):
        adam_critic.zero_grad()
        (((value(before) - goal) / 100) ** 2).mean().backward()
        adam_critic.step()
    if update % 39 == 0:
        print(f"after {update * 320:6} steps: last 20 trips {sum(finished[-20:]) / 20:4.0f} steps")
