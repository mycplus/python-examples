"""DQN on the pole-balancing task: 20 agents side by side, with one part of the method removed at a time."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

RESULTS = Path(__file__).resolve().parent / "results"
LIMIT = 500                                              # a trip ends after 500 steps
SCALE = np.array([2.4, 3.0, 0.2095, 3.0])                # brings the four numbers to a similar size
AGENTS, STEPS, CHECK = 20, 30_000, 1_500
GAMMA = 0.99


def start(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(-0.05, 0.05, (n, 4))


def move(state: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cart and pole of Barto, Sutton and Anderson (1983). True where the pole fell or the cart left the track."""
    x, speed, angle, spin = state.T
    force = np.where(action == 1, 10.0, -10.0)
    cos, sin = np.cos(angle), np.sin(angle)
    push = (force + 0.05 * spin**2 * sin) / 1.1
    turn = (9.8 * sin - cos * push) / (0.5 * (4 / 3 - 0.1 * cos**2 / 1.1))
    pull = push - 0.05 * turn * cos / 1.1
    after = np.stack([x + 0.02 * speed, speed + 0.02 * pull, angle + 0.02 * spin, spin + 0.02 * turn], axis=1)
    return after, (np.abs(after[:, 0]) > 2.4) | (np.abs(after[:, 2]) > np.deg2rad(12))


def networks(agents: int, seed: int, hidden: int = 64) -> list[torch.Tensor]:
    """One small network per agent, 4 inputs, two hidden layers, 2 outputs, stored in shared tensors."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for a, b in ((4, hidden), (hidden, hidden), (hidden, 2)):
        out += [(torch.rand(agents, a, b, generator=g) * 2 - 1) / a**0.5, (torch.rand(agents, 1, b, generator=g) * 2 - 1) / a**0.5]
    return [p.requires_grad_() for p in out]


def values(net: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    x = torch.relu(torch.baddbmm(net[1], x, net[0]))
    x = torch.relu(torch.baddbmm(net[3], x, net[2]))
    return torch.baddbmm(net[5], x, net[4])


def test(choose, agents: int, seed: int, trips: int) -> np.ndarray:
    """Average number of steps the pole stays up without random moves, for each agent."""
    state = start(np.random.default_rng(1_000_000 + seed), agents * trips)
    up, length = np.ones(len(state), bool), np.zeros(len(state))
    for _ in range(LIMIT):
        length += up
        state, fell = move(state, choose(state))
        up &= ~fell
        if not up.any():
            break
    return length.reshape(agents, trips).mean(axis=1)


def network_policy(net: list[torch.Tensor], agents: int):
    def choose(state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return values(net, torch.tensor(state / SCALE, dtype=torch.float32).view(agents, -1, 4)).argmax(2).numpy().ravel()
    return choose


def dqn(replay: bool = True, target_net: bool = True, double: bool = False, agents: int = AGENTS, steps: int = STEPS, seed: int = 0, warmup: int = 1_000, check: int = CHECK) -> dict:
    rng = np.random.default_rng(seed)
    net = networks(agents, seed)
    frozen = [p.detach().clone() for p in net]
    kept, record = [p.detach().clone() for p in net], np.zeros(agents)
    adam = torch.optim.Adam(net, lr=1e-3)
    size, row = 20_000, np.arange(agents)[None]
    seen, after_seen = np.zeros((size, agents, 4), np.float32), np.zeros((size, agents, 4), np.float32)
    actions, over = np.zeros((size, agents), np.int64), np.zeros((size, agents), np.float32)
    state, length = start(rng, agents), np.zeros(agents)
    scores, believed = [], []
    policy = network_policy(net, agents)
    for t in range(steps):
        explore = max(0.05, 1 - 0.95 * t / 5_000)
        action = np.where(rng.random(agents) < explore, rng.integers(0, 2, agents), policy(state))
        after, fell = move(state, action)
        length += 1
        slot = t % size
        seen[slot], after_seen[slot], actions[slot], over[slot] = state / SCALE, after / SCALE, action, fell
        again = fell | (length >= LIMIT)
        state = np.where(again[:, None], start(rng, agents), after)
        length[again] = 0
        if t >= warmup:
            pick = rng.integers(0, min(t + 1, size), (64, agents)) if replay else np.full((1, agents), slot)
            x, x_after = (torch.from_numpy(m[pick, row].transpose(1, 0, 2).copy()) for m in (seen, after_seen))
            a, end = torch.from_numpy(actions[pick, row].T.copy()), torch.from_numpy(over[pick, row].T.copy())
            with torch.no_grad():
                ahead = values(frozen if target_net else net, x_after)
                best = ahead.gather(2, values(net, x_after).argmax(2, keepdim=True)).squeeze(2) if double else ahead.max(2).values
                goal = 1 + GAMMA * (1 - end) * best
            guess = values(net, x).gather(2, a[..., None]).squeeze(2)
            loss = smooth_l1_loss(guess, goal, reduction="none").mean(1).sum()
            adam.zero_grad()
            loss.backward()
            adam.step()
            if t % 500 == 0:
                with torch.no_grad():
                    for old, new in zip(frozen, net):
                        old.copy_(new)
        if (t + 1) % check == 0:
            score = test(policy, agents, t, 20)
            scores.append(score)
            with torch.no_grad():
                believed.append(values(net, torch.from_numpy(seen[max(0, slot - 200):slot + 1].transpose(1, 0, 2).copy())).max(2).values.mean(1).numpy())
                better = torch.from_numpy(score > record)
                for old, new in zip(kept, net):
                    old[better] = new[better]
            record = np.maximum(record, score)
    state, path = start(np.random.default_rng(5), agents), []
    with torch.no_grad():
        for _ in range(LIMIT):
            state, _ = move(state, network_policy(kept, agents)(state))
            path.append([round(float(state[0, 0]), 3), round(float(state[0, 2]), 4)])
    return {"path": path, "scores": np.array(scores), "believed": np.array(believed), "last": test(policy, agents, 10_000_000, 100), "kept": test(network_policy(kept, agents), agents, 10_000_000, 100)}


def table(bins: tuple[int, ...], steps: int, agents: int = AGENTS, seed: int = 0) -> dict:
    """Q-learning with the four numbers rounded into bins."""
    rng = np.random.default_rng(seed)
    edge, count = np.array([2.4, 2.0, 0.2095, 2.0]), np.array(bins)
    weight = np.cumprod(np.r_[1, count[:-1]])

    def cell(state: np.ndarray) -> np.ndarray:
        return (np.clip(((state + edge) / (2 * edge) * count).astype(int), 0, count - 1) * weight).sum(axis=1)

    q, who = np.zeros((agents, count.prod(), 2)), np.arange(agents)
    state, length = start(rng, agents), np.zeros(agents)
    for t in range(steps):
        explore = max(0.05, 1 - 0.95 * t / 5_000)
        s = cell(state)
        action = np.where(rng.random(agents) < explore, rng.integers(0, 2, agents), q[who, s].argmax(axis=1))
        after, fell = move(state, action)
        length += 1
        q[who, s, action] += 0.1 * (1 + GAMMA * np.where(fell, 0, q[who, cell(after)].max(axis=1)) - q[who, s, action])
        again = fell | (length >= LIMIT)
        state = np.where(again[:, None], start(rng, agents), after)
        length[again] = 0
    owner = np.repeat(who, 100)
    return {"last": test(lambda state: q[owner, cell(state)].argmax(axis=1), agents, 10_000_000, 100)}


def summary(run: dict) -> dict:
    out = {}
    for name in ("last", "kept"):
        if name in run:
            out[name] = {"mean": round(float(run[name].mean())), "agents at 475 or more": int((run[name] >= 475).sum()), "sorted": sorted(round(float(v)) for v in run[name])}
    if "scores" in run:
        out["mean score at each check"] = [round(float(v)) for v in run["scores"].mean(axis=1)]
        out["agents that reached 475 at some check"] = int((run["scores"].max(axis=0) >= 475).sum())
        out["mean value the network believes at each check"] = [float(f"{v:.3g}") for v in run["believed"].mean(axis=1)]
        out["cart and pole of agent 0"] = run["path"]
        out["each agent"] = [[round(float(v)) for v in agent] for agent in run["scores"].T]
    return out


def main() -> None:
    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)
    out = {"random moves": round(float(test(lambda s: np.random.default_rng(int(abs(s[0, 0]) * 1e9)).integers(0, 2, len(s)), 1, 0, 2_000)[0]), 1)}
    jobs = {"dqn": lambda: dqn(), "no replay": lambda: dqn(replay=False), "no target network": lambda: dqn(target_net=False), "double dqn": lambda: dqn(double=True),
            "table, 36 cells, 30,000 steps": lambda: table((1, 1, 6, 6), 30_000), "table, 36 cells, 300,000 steps": lambda: table((1, 1, 6, 6), 300_000),
            "table, 576 cells, 300,000 steps": lambda: table((3, 3, 8, 8), 300_000)}
    for name, job in jobs.items():
        began = time.perf_counter()
        out[name] = summary(job())
        print("==", name)
        for key, value in out[name].items():
            if key not in ("each agent", "cart and pole of agent 0"):
                print(f"  {key}: {value}")
        print(f"  ({time.perf_counter() - began:.0f} seconds)", flush=True)
    print("random moves:", out["random moves"])
    (RESULTS / "cartpole_study.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
