"""Actor-critic on the pole: how far to look ahead, how good the critic must be, and how often a batch can be reused."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

RESULTS = Path(__file__).resolve().parent / "results"
LIMIT, AGENTS, WORLDS, BUDGET, CHECK, GAMMA = 500, 20, 10, 100_000, 5_000, 0.99
SCALE = np.array([2.4, 3.0, 0.2095, 3.0])


def start(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(-0.05, 0.05, (n, 4))


def move(state: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cart and pole of Barto, Sutton and Anderson (1983), pushed with 10 newtons."""
    x, speed, angle, spin = state.T
    cos, sin = np.cos(angle), np.sin(angle)
    push = (np.where(right, 10.0, -10.0) + 0.05 * spin**2 * sin) / 1.1
    turn = (9.8 * sin - cos * push) / (0.5 * (4 / 3 - 0.1 * cos**2 / 1.1))
    pull = push - 0.05 * turn * cos / 1.1
    after = np.stack([x + 0.02 * speed, speed + 0.02 * pull, angle + 0.02 * spin, spin + 0.02 * turn], axis=1)
    return after, (np.abs(after[:, 0]) > 2.4) | (np.abs(after[:, 2]) > np.deg2rad(12))


def networks(agents: int, seed: int, outputs: int, hidden: int = 64) -> list[torch.Tensor]:
    """One small network per agent, stored in shared tensors."""
    g, out = torch.Generator().manual_seed(seed), []
    for a, b in ((4, hidden), (hidden, hidden), (hidden, outputs)):
        out += [(torch.rand(agents, a, b, generator=g) * 2 - 1) / a**0.5, (torch.rand(agents, 1, b, generator=g) * 2 - 1) / a**0.5]
    return [p.requires_grad_() for p in out]


def forward(net: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    x = torch.relu(torch.baddbmm(net[1], x, net[0]))
    x = torch.relu(torch.baddbmm(net[3], x, net[2]))
    return torch.baddbmm(net[5], x, net[4])


def look(state: np.ndarray, agents: int) -> torch.Tensor:
    return torch.tensor(state / SCALE, dtype=torch.float32).view(agents, -1, 4)


def test(actor: list[torch.Tensor], agents: int, seed: int, trips: int) -> np.ndarray:
    """Average steps per agent when the most likely action is taken."""
    state = start(np.random.default_rng(1_000_000 + seed), agents * trips)
    up, length = np.ones(len(state), bool), np.zeros(len(state))
    for _ in range(LIMIT):
        with torch.no_grad():
            right = forward(actor, look(state, agents)).argmax(2).numpy().ravel() == 1
        length += up
        state, fell = move(state, right)
        up &= ~fell
        if not up.any():
            break
    return length.reshape(agents, trips).mean(axis=1)


def advantages(delta: torch.Tensor, ended: torch.Tensor, trust: float) -> torch.Tensor:
    """Generalised advantage estimation. trust=0 uses one step and the critic, trust=1 uses all rewards that were seen."""
    out, running = torch.zeros_like(delta), torch.zeros_like(delta[..., 0])
    for t in range(delta.shape[-1] - 1, -1, -1):
        running = delta[..., t] + GAMMA * trust * (1 - ended[..., t]) * running
        out[..., t] = running
    return out


def actor_critic(trust: float = 0.95, steps: int = 32, passes: int = 1, limit: float | None = None, critic_passes: int = 5, agents: int = AGENTS, worlds: int = WORLDS, budget: int = BUDGET, seed: int = 0) -> dict:
    """Each agent plays in ten worlds at once, for `steps` steps, then updates both networks."""
    rng = np.random.default_rng(seed)
    actor, critic = networks(agents, seed, 2), networks(agents, seed + 1, 1)
    adam_a, adam_c = torch.optim.Adam(actor, lr=3e-3), torch.optim.Adam(critic, lr=3e-3)
    state, length = start(rng, agents * worlds), np.zeros(agents * worlds)
    scores, used, due = [], 0, CHECK

    def value(x: torch.Tensor) -> torch.Tensor:
        return 100 * forward(critic, x)[..., 0]

    while used < budget:
        seen, after_seen, actions, falls, ends, chances = [], [], [], [], [], []
        for _ in range(steps):
            x = look(state, agents)
            with torch.no_grad():
                log_p = torch.log_softmax(forward(actor, x), 2).numpy().reshape(-1, 2)
            right = rng.random(len(state)) < np.exp(log_p[:, 1])
            after, fell = move(state, right)
            length += 1
            end = fell | (length >= LIMIT)
            seen.append(x)
            after_seen.append(look(after, agents))
            actions.append(right)
            falls.append(fell)
            ends.append(end)
            chances.append(log_p[np.arange(len(state)), right.astype(int)])
            state = np.where(end[:, None], start(rng, len(state)), after)
            length[end] = 0
        used += steps * worlds

        def shape(rows: list[np.ndarray]) -> torch.Tensor:
            return torch.tensor(np.array(rows), dtype=torch.float32).view(steps, agents, worlds).permute(1, 2, 0)

        x, x_after = (torch.stack(m, 2).view(agents, -1, 4) for m in (seen, after_seen))
        with torch.no_grad():
            now, later = value(x).view(agents, worlds, steps), value(x_after).view(agents, worlds, steps)
        delta = 1 + GAMMA * later * (1 - shape(falls)) - now
        better = advantages(delta, shape(ends), trust)
        goal = (better + now).view(agents, -1)
        better = better.reshape(agents, -1)
        better = (better - better.mean(1, keepdim=True)) / (better.std(1, keepdim=True) + 1e-6)
        act, before = shape(actions).long().reshape(agents, -1, 1), shape(chances).reshape(agents, -1)
        for _ in range(passes):
            log_p = torch.log_softmax(forward(actor, x), 2).gather(2, act)[..., 0]
            if limit is None:
                gain = log_p * better
            else:
                ratio = (log_p - before).exp()
                gain = torch.minimum(ratio * better, ratio.clamp(1 - limit, 1 + limit) * better)
            adam_a.zero_grad()
            (-gain.mean(1).sum()).backward()
            adam_a.step()
        for _ in range(critic_passes):
            adam_c.zero_grad()
            (((value(x) - goal) / 100) ** 2).mean(1).sum().backward()
            adam_c.step()
        while used >= due and due <= budget:
            scores.append(test(actor, agents, due, 20))
            due += CHECK
    lean, spin = np.meshgrid(np.linspace(-0.2, 0.2, 40), np.linspace(-2, 2, 23))
    grid = np.stack([0 * lean, 0 * lean, lean, spin], axis=2).reshape(-1, 4)
    with torch.no_grad():
        worth = value(look(np.tile(grid, (agents, 1)), agents))[0].view(23, 40)
    return {"scores": np.array(scores), "last": test(actor, agents, 10_000_000, 100), "worth": [[round(float(v), 1) for v in row] for row in worth]}


def reinforce(agents: int = AGENTS, trips: int = 10, budget: int = BUDGET, seed: int = 0) -> dict:
    """The method of the policy gradient article: whole trips, later rewards, their average as baseline. No critic."""
    rng = np.random.default_rng(seed)
    actor = networks(agents, seed, 2)
    adam = torch.optim.Adam(actor, lr=3e-3)
    used, due = np.zeros(agents), np.full(agents, CHECK)
    scores = np.zeros((budget // CHECK, agents))
    number = 0
    while used.min() < budget:
        state, up = start(rng, agents * trips), np.ones(agents * trips, bool)
        seen, actions, alive = [], [], []
        for _ in range(LIMIT):
            x = look(state, agents)
            with torch.no_grad():
                right = rng.random(len(state)) < torch.softmax(forward(actor, x), 2)[..., 1].numpy().ravel()
            seen.append(x)
            actions.append(right)
            alive.append(up.astype(float))
            state, fell = move(state, right)
            up = up & ~fell
            if not up.any():
                break
        total, later = np.zeros(agents * trips), []
        for m in reversed(alive):
            total = m * (1 + GAMMA * total)
            later.append(total)

        def flat(rows: list[np.ndarray]) -> torch.Tensor:
            return torch.tensor(np.array(rows), dtype=torch.float32).view(-1, agents, trips).permute(1, 2, 0).reshape(agents, -1)

        gain, live = flat(later[::-1]), flat(alive)
        n = live.sum(1, keepdim=True)
        gain = gain - (gain * live).sum(1, keepdim=True) / n
        log_p = torch.log_softmax(forward(actor, torch.stack(seen, 2).view(agents, -1, 4)), 2).gather(2, flat(actions).long()[..., None])[..., 0]
        adam.zero_grad()
        (-((log_p * gain * live).sum(1) / n[:, 0]).sum()).backward()
        adam.step()
        number += 1
        used += n[:, 0].numpy()
        if (used >= due).any():
            score = test(actor, agents, number, 20)
            for a in range(agents):
                while used[a] >= due[a] and due[a] <= budget:
                    scores[int(due[a]) // CHECK - 1, a] = score[a]
                    due[a] += CHECK
    return {"scores": scores, "last": scores[-1]}


def summary(run: dict) -> dict:
    mean = run["scores"].mean(axis=1)
    out = {"mean at the end": round(float(run["last"].mean())), "agents at 475 or more": int((run["last"] >= 475).sum()), "sorted": sorted(round(float(v)) for v in run["last"]),
           "first check with a mean of 475 or more": next((CHECK * (i + 1) for i, v in enumerate(mean) if v >= 475), None),
           "mean score every 5,000 steps": [round(float(v)) for v in mean]}
    if "worth" in run:
        out["critic map of agent 0"] = run["worth"]
    return out


JOBS = {
    "no critic (REINFORCE)": lambda: reinforce(),
    "trust 0, one step": lambda: actor_critic(trust=0.0),
    "trust 0.5": lambda: actor_critic(trust=0.5),
    "trust 0.95": lambda: actor_critic(),
    "trust 1": lambda: actor_critic(trust=1.0),
    "critic trained once per batch": lambda: actor_critic(critic_passes=1),
    "128 steps, one pass": lambda: actor_critic(steps=128, critic_passes=10),
    "128 steps, ten passes": lambda: actor_critic(steps=128, critic_passes=10, passes=10),
    "128 steps, ten passes, limited (PPO)": lambda: actor_critic(steps=128, critic_passes=10, passes=10, limit=0.2),
}


def main() -> None:
    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)
    out = {}
    for name, job in JOBS.items():
        began = time.perf_counter()
        out[name] = summary(job())
        print("==", name)
        for key, value in out[name].items():
            if "map" not in key:
                print(f"  {key}: {value}")
        print(f"  ({time.perf_counter() - began:.0f} seconds)", flush=True)
    (RESULTS / "two_networks.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
