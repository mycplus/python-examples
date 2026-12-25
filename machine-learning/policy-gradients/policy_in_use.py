"""REINFORCE in use: a corridor where randomness is needed, a pole to balance, and a push of any strength."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

RESULTS = Path(__file__).resolve().parent / "results"
LIMIT, AGENTS, TRIPS, UPDATES, CHECK = 500, 20, 10, 100, 5
SCALE = np.array([2.4, 3.0, 0.2095, 3.0])


# The corridor: three squares that look the same, and in the middle one left and right are swapped.

def corridor_moves(p: float) -> float:
    """Exact average number of moves to the exit when the agent goes right with probability p."""
    return 2 * (2 - p) / (p * (1 - p))


def corridor(agents: int = 500, updates: int = 600, batch: int = 10, rate: float = 0.001, first: float = 0.05, limit: int = 1_000, seed: int = 0) -> np.ndarray:
    """One logit per agent, starting at a chance of 5 percent for right. Each update uses ten trips and their average as baseline."""
    rng = np.random.default_rng(seed)
    logit, history = np.full(agents, np.log(first / (1 - first))), []
    for _ in range(updates):
        p = (1 / (1 + np.exp(-logit)))[:, None]
        square = np.zeros((agents, batch), int)
        moves, rights = np.zeros((agents, batch)), np.zeros((agents, batch))
        for _ in range(limit):
            going = square < 3
            if not going.any():
                break
            right = rng.random((agents, batch)) < p
            forward = right != (square == 1)
            square = np.where(going, np.maximum(square + np.where(forward, 1, -1), 0), square)
            moves += going
            rights += going & right
        better = moves.mean(axis=1, keepdims=True) - moves
        logit += rate * (better * (rights - moves * p)).mean(axis=1)
        history.append(1 / (1 + np.exp(-logit)))
    return np.array(history)


# The pole.

def start(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.uniform(-0.05, 0.05, (n, 4))


def move(state: np.ndarray, force: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cart and pole of Barto, Sutton and Anderson (1983), pushed with any force in newtons."""
    x, speed, angle, spin = state.T
    cos, sin = np.cos(angle), np.sin(angle)
    push = (force + 0.05 * spin**2 * sin) / 1.1
    turn = (9.8 * sin - cos * push) / (0.5 * (4 / 3 - 0.1 * cos**2 / 1.1))
    pull = push - 0.05 * turn * cos / 1.1
    after = np.stack([x + 0.02 * speed, speed + 0.02 * pull, angle + 0.02 * spin, spin + 0.02 * turn], axis=1)
    return after, (np.abs(after[:, 0]) > 2.4) | (np.abs(after[:, 2]) > np.deg2rad(12))


def networks(agents: int, seed: int, outputs: int, hidden: int = 64) -> list[torch.Tensor]:
    """One small network per agent, stored in shared tensors."""
    g, out = torch.Generator().manual_seed(seed), []
    for a, b in ((4, hidden), (hidden, hidden), (hidden, outputs)):
        out += [(torch.rand(agents, a, b, generator=g) * 2 - 1) / a**0.5, (torch.rand(agents, 1, b, generator=g) * 2 - 1) / a**0.5]
    return out


def forward(net: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    x = torch.relu(torch.baddbmm(net[1], x, net[0]))
    x = torch.relu(torch.baddbmm(net[3], x, net[2]))
    return torch.baddbmm(net[5], x, net[4])


def look(state: np.ndarray, agents: int) -> torch.Tensor:
    return torch.tensor(state / SCALE, dtype=torch.float32).view(agents, -1, 4)


def test(net: list[torch.Tensor], agents: int, seed: int, trips: int, any_force: bool, sampled: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Average steps and average force per agent. By default the most likely action is taken."""
    rng = np.random.default_rng(1_000_000 + seed)
    state = start(rng, agents * trips)
    up, length, used = np.ones(len(state), bool), np.zeros(len(state)), np.zeros(len(state))
    for _ in range(LIMIT):
        with torch.no_grad():
            y = forward(net, look(state, agents))
        if any_force:
            force = np.clip(10 * y[..., 0].numpy().ravel(), -10, 10)
        elif sampled:
            force = np.where(rng.random(len(state)) < torch.softmax(y, 2)[..., 1].numpy().ravel(), 10.0, -10.0)
        else:
            force = np.where(y.argmax(2).numpy().ravel() == 1, 10.0, -10.0)
        length += up
        used += up * np.abs(force)
        state, fell = move(state, force)
        up &= ~fell
        if not up.any():
            break
    return length.reshape(agents, trips).mean(axis=1), (used.reshape(agents, trips).sum(axis=1) / length.reshape(agents, trips).sum(axis=1))


def pushes(net: list[torch.Tensor], agents: int, any_force: bool, count: int = 150) -> list[list[float]]:
    """Force, lean and tipping speed of agent 0 on one trip that starts with the pole leaning 3 degrees."""
    state, out = np.tile([0.0, 0.0, np.deg2rad(3), 0.0], (agents, 1)), []
    for _ in range(count):
        with torch.no_grad():
            y = forward(net, look(state, agents))
        force = np.clip(10 * y[..., 0].numpy().ravel(), -10, 10) if any_force else np.where(y.argmax(2).numpy().ravel() == 1, 10.0, -10.0)
        out.append([round(float(v), 4) for v in (force[0], state[0, 2], state[0, 3])])
        state, _ = move(state, force)
    return out


def chance_map(net: list[torch.Tensor], agents: int) -> list[list[float]]:
    """Agent 0's chance of pushing right for 25 leans (columns) and 15 tipping speeds (rows), cart at rest in the middle."""
    lean, spin = np.meshgrid(np.linspace(-0.2, 0.2, 25), np.linspace(-2, 2, 15))
    state = np.stack([0 * lean, 0 * lean, lean, spin], axis=2).reshape(-1, 4)
    with torch.no_grad():
        y = torch.softmax(forward(net, look(np.tile(state, (agents, 1)), agents)), 2)[0, :, 1]
    return [[round(float(v), 3) for v in row] for row in y.view(15, 25)]


def noise(baseline: float) -> float:
    """Exact variance of one gradient estimate: action A (chance 0.6) pays 1 four times out of five, action B pays nothing."""
    cases = [(0.48, 0.4 * (1 - baseline)), (0.12, 0.4 * (0 - baseline)), (0.40, -0.6 * (0 - baseline))]
    mean = sum(p * g for p, g in cases)
    return sum(p * g * g for p, g in cases) - mean**2


def reinforce(credit: str = "later rewards", baseline: bool = True, rate: float = 3e-3, any_force: bool = False, agents: int = AGENTS, trips: int = TRIPS, updates: int = UPDATES, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    net = networks(agents, seed, 1 if any_force else 2)
    spread = torch.full((agents, 1, 1), -1.0)                       # log of the standard deviation, in units of 10 newtons
    parts = [p.requires_grad_() for p in ([*net, spread] if any_force else net)]
    adam = torch.optim.Adam(parts, lr=rate)
    scores, steps = [], np.zeros(agents)
    for update in range(updates):
        state, up = start(rng, agents * trips), np.ones(agents * trips, bool)
        seen, actions, rewards, alive = [], [], [], []
        for _ in range(LIMIT):
            x = look(state, agents)
            with torch.no_grad():
                y = forward(net, x)
            if any_force:
                action = y[..., 0].numpy().ravel() + rng.normal(size=len(state)) * np.repeat(np.exp(spread.detach().numpy().ravel()), trips)
                force = np.clip(10 * action, -10, 10)
            else:
                action = (rng.random(len(state)) < torch.softmax(y, 2)[..., 1].numpy().ravel()).astype(float)
                force = np.where(action == 1, 10.0, -10.0)
            seen.append(x)
            actions.append(action)
            alive.append(up.astype(float))
            rewards.append(up.astype(float))
            state, fell = move(state, force)
            up = up & ~fell
            if not up.any():
                break
        total, later = np.zeros(agents * trips), []
        for reward in reversed(rewards):
            total = reward + 0.99 * total
            later.append(total)
        gains, mask = np.array(later[::-1]), np.array(alive)
        if credit == "whole trip":
            gains = np.repeat(gains[:1], len(gains), axis=0)

        def flat(m: np.ndarray) -> torch.Tensor:
            return torch.tensor(np.asarray(m), dtype=torch.float32).view(-1, agents, trips).permute(1, 2, 0).reshape(agents, -1)

        gain, live, act = flat(gains), flat(mask), flat(np.array(actions))
        x = torch.stack(seen, 2).view(agents, -1, 4)
        n = live.sum(1, keepdim=True)
        if baseline:
            gain = gain - (gain * live).sum(1, keepdim=True) / n
        y = forward(net, x)
        if any_force:
            log_chance = -0.5 * ((act - y[..., 0]) / spread[..., 0].exp()) ** 2 - spread[..., 0]
        else:
            log_chance = torch.log_softmax(y, 2).gather(2, act.long()[..., None])[..., 0]
        loss = -((log_chance * gain * live).sum(1) / n[:, 0]).sum()
        adam.zero_grad()
        loss.backward()
        adam.step()
        steps += n[:, 0].numpy()
        if (update + 1) % CHECK == 0:
            scores.append(test(net, agents, update, 20, any_force)[0])
    last, force = test(net, agents, 10_000_000, 100, any_force)
    out = {"scores": np.array(scores), "last": last, "force": force, "steps": steps, "pushes": pushes(net, agents, any_force)}
    if not any_force:
        out["map"] = chance_map(net, agents)
        out["sampled"] = test(net, agents, 10_000_000, 100, False, sampled=True)[0]
    return out


def summary(run: dict) -> dict:
    out = {"last network, mean": round(float(run["last"].mean())), "agents at 475 or more": int((run["last"] >= 475).sum()), "sorted": sorted(round(float(v)) for v in run["last"]),
           "practice steps per agent": round(float(run["steps"].mean()), -3), "average force": round(float(run["force"].mean()), 1)}
    if "sampled" in run:
        out["with random choices left on, mean"] = round(float(run["sampled"].mean()))
    out["mean score every 5 updates"] = [round(float(v)) for v in run["scores"].mean(axis=1)]
    out["pushes of agent 0"] = run["pushes"]
    if "map" in run:
        out["chance map of agent 0"] = run["map"]
    out["each agent"] = [[round(float(v)) for v in agent] for agent in run["scores"].T]
    return out


SETTINGS = {
    "whole trip, no baseline": {"credit": "whole trip", "baseline": False},
    "later rewards, no baseline": {"baseline": False},
    "later rewards, baseline": {},
    "step size 0.001": {"rate": 1e-3},
    "step size 0.01": {"rate": 1e-2},
    "step size 0.03": {"rate": 3e-2},
    "any force": {"any_force": True},
}


def main() -> None:
    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)
    history = corridor()
    grid = np.arange(1, 1_000) / 1_000
    best = float(grid[np.argmin([corridor_moves(p) for p in grid])])
    marks = {str(t): round(float(np.mean([corridor_moves(p) for p in history[t - 1]])), 1) for t in (1, 50, 100, 200, 600)}
    out = {"corridor": {"best chance of going right": best, "moves at best": round(corridor_moves(best), 1), "always right except 5 percent": round(corridor_moves(0.95), 1), "always left except 5 percent": round(corridor_moves(0.05), 1), "half and half": corridor_moves(0.5),
                        "learned chance, mean": round(float(history[-1].mean()), 2), "learned chance, 5th to 95th percentile": [round(float(v), 2) for v in np.percentile(history[-1], (5, 95))], "exact mean moves after updates": marks}}
    print("== corridor\n  " + "\n  ".join(f"{k}: {v}" for k, v in out["corridor"].items()))
    out["noise"] = {str(b): round(noise(b), 6) for b in (0.0, 0.32, 0.48, 0.8)}
    print("== variance of the gradient estimate by baseline\n ", out["noise"])
    for name, settings in SETTINGS.items():
        began = time.perf_counter()
        out[name] = summary(reinforce(**settings))
        print("==", name)
        for key, value in out[name].items():
            if "agent 0" not in key and key != "each agent":
                print(f"  {key}: {value}")
        print(f"  ({time.perf_counter() - began:.0f} seconds)", flush=True)
    (RESULTS / "policy_in_use.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
