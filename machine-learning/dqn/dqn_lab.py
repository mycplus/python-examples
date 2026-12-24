"""RL04 DQN lab: neural Q-function, replay, target network and ablations on RL02's 5x5 floor."""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

import rl_core as core

N_STATES, N_ACTIONS = 25, 4
EPISODES = 800
FULL_SEEDS = tuple(range(10))
NO_REPLAY_SEEDS = tuple(range(5))
NO_TARGET_SEEDS = tuple(range(3))
TABULAR_SEEDS = tuple(range(10))
CHECKPOINTS = (200, 400, 600, 800)
HIDDEN = 64
BATCH = 64
CAPACITY = 5000
WARMUP = 200
TARGET_EVERY = 100
LEARNING_RATE = 1e-3
GAMMA = 0.9
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 500
MAX_STEPS = 100


class QNet(nn.Module):
    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_STATES, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, x):
        return self.net(x)


def step_env(env, state: int, action: int, rng: np.random.Generator):
    outcomes = env.outcomes(state, action)
    next_states = list(outcomes)
    probs = np.array([outcomes[nxt] for nxt in next_states])
    nxt = int(rng.choice(next_states, p=probs))
    return nxt, env.transition_reward(nxt)


def q_matrix(policy: QNet) -> np.ndarray:
    policy.eval()
    with torch.no_grad():
        return policy(torch.eye(N_STATES)).numpy()[None, :, :]


def describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": round(float(array.mean()), 4),
        "sd": round(float(array.std(ddof=1)), 4),
        "median": round(float(np.median(array)), 4),
        "min": round(float(array.min()), 4),
        "max": round(float(array.max()), 4),
    }


def train_dqn(seed: int, replay: bool = True, use_target: bool = True, track_progress: bool = True, include_q: bool = False) -> dict[str, object]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = core.floor_spec()["env"]
    policy = QNet()
    target_net = QNet()
    target_net.load_state_dict(policy.state_dict())
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.SmoothL1Loss()
    buffer = deque(maxlen=CAPACITY if replay else 1)
    grad_steps = 0
    env_steps = 0
    episodes_goal = 0
    episode_ends: list[int] = []
    episode_returns: list[float] = []
    episode_steps: list[int] = []
    progress: dict[str, dict] = {}
    for episode in range(EPISODES):
        epsilon = max(EPS_END, EPS_START - (EPS_START - EPS_END) * episode / EPS_DECAY)
        state = env.idx(env.start)
        total_return = 0.0
        steps = 0
        for _ in range(MAX_STEPS):
            if rng.random() < epsilon:
                action = int(rng.integers(0, N_ACTIONS))
            else:
                policy.eval()
                with torch.no_grad():
                    q_values = policy(torch.eye(N_STATES)[state].unsqueeze(0))[0].numpy()
                best = np.flatnonzero(q_values == q_values.max())
                action = int(rng.choice(best))
            next_state, reward = step_env(env, state, action, rng)
            done = next_state in env.terminal
            buffer.append((state, action, reward, next_state, done))
            state = next_state
            total_return += reward
            steps += 1
            env_steps += 1
            ready = (len(buffer) >= BATCH) if replay else (env_steps >= WARMUP)
            if ready:
                if replay:
                    picks = rng.choice(len(buffer), size=BATCH, replace=False)
                    rows = [buffer[int(index)] for index in picks]
                else:
                    rows = [buffer[-1]]
                states = torch.tensor([row[0] for row in rows], dtype=torch.long)
                actions = torch.tensor([row[1] for row in rows], dtype=torch.long)
                rewards = torch.tensor([row[2] for row in rows], dtype=torch.float32)
                next_states = torch.tensor([row[3] for row in rows], dtype=torch.long)
                dones = torch.tensor([row[4] for row in rows], dtype=torch.float32)
                q_sa = policy(torch.nn.functional.one_hot(states, N_STATES).float()).gather(1, actions.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_encoder = torch.nn.functional.one_hot(next_states, N_STATES).float()
                    bootstrap_net = target_net if use_target else policy
                    next_q = bootstrap_net(next_encoder).max(dim=1).values
                    td_target = rewards + GAMMA * next_q * (1 - dones)
                loss = loss_fn(q_sa, td_target)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
                optimizer.step()
                grad_steps += 1
                if use_target and grad_steps % TARGET_EVERY == 0:
                    target_net.load_state_dict(policy.state_dict())
            if done:
                break
        episode_ends.append(state)
        episode_returns.append(total_return)
        episode_steps.append(steps)
        if state == env.goal_id:
            episodes_goal += 1
        if track_progress and episode + 1 in CHECKPOINTS:
            summary = core.summarize_floor(core.floor_spec(), q_matrix(policy))
            progress[str(episode + 1)] = {"value": summary["value"], "reaches_goal": summary["reaches_goal"], "median_moves": summary["median_moves"], "best_actions": summary["best_actions"]}
    final = core.summarize_floor(core.floor_spec(), q_matrix(policy))
    tail = 200
    traps = np.isin(np.array(episode_ends[-tail:]), [7, 12])
    result = {
        "seed": seed,
        "value": final["value"],
        "reaches_goal": final["reaches_goal"],
        "median_moves": final["median_moves"],
        "best_actions": final["best_actions"],
        "believed_start_value": final["believed_start_value"],
        "late_goal": round(float(np.mean([state == 24 for state in episode_ends[-tail:]])), 4),
        "late_trap": round(float(traps.mean()), 4),
        "late_steps": round(float(np.mean(episode_steps[-tail:])), 4),
        "late_return": round(float(np.mean(episode_returns[-tail:])), 4),
        "train_goal": round(episodes_goal / EPISODES, 4),
        "grad_steps": grad_steps,
        "env_steps": env_steps,
        "progress": progress,
    }
    if include_q:
        result["q"] = q_matrix(policy).round(5).tolist()
    return result


def train_tabular(seed: int, include_q: bool = False) -> dict[str, object]:
    floor = core.floor_spec()
    run = core.train(floor, "q_learning", agents=1, episodes=EPISODES, alpha=0.1, gamma=0.9, epsilon=(1.0, 0.05, 500), seed=seed, max_steps=MAX_STEPS, checkpoints=CHECKPOINTS)
    final = core.summarize_floor(floor, run["q"])
    progress = {}
    for checkpoint in CHECKPOINTS:
        summary = core.summarize_floor(floor, run["snapshots"][checkpoint])
        progress[str(checkpoint)] = {"value": summary["value"], "reaches_goal": summary["reaches_goal"], "median_moves": summary["median_moves"], "best_actions": summary["best_actions"]}
    training = run["training"]
    result = {
        "seed": seed,
        "value": final["value"],
        "reaches_goal": final["reaches_goal"],
        "median_moves": final["median_moves"],
        "best_actions": final["best_actions"],
        "believed_start_value": final["believed_start_value"],
        "late_goal": training["goal_rate_last_200"],
        "late_trap": training["trap_rate_last_200"],
        "late_steps": training["mean_steps_last_200"],
        "late_return": training["mean_return_last_200"],
        "train_goal": None,
        "grad_steps": None,
        "env_steps": None,
        "progress": progress,
    }
    if include_q:
        result["q"] = np.asarray(run["q"]).round(5).tolist()
    return result


def summarize_variant(rows: list[dict[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for metric in ("value", "reaches_goal", "median_moves", "best_actions", "late_goal", "late_trap", "late_steps", "late_return"):
        out[metric] = describe([float(row[metric]) for row in rows])
    out["above_95"] = int(sum(float(row["reaches_goal"]) > 0.95 for row in rows))
    out["all_seeds"] = len(rows)
    return out


def paired_rows(left: list[dict[str, object]], right: list[dict[str, object]]) -> dict[str, object]:
    out = {}
    for metric in ("value", "reaches_goal", "best_actions", "late_goal", "late_return"):
        a = np.array([float(row[metric]) for row in left], dtype=float)
        b = np.array([float(row[metric]) for row in right], dtype=float)
        diff = a - b
        out[metric] = {
            "mean_diff": round(float(diff.mean()), 4),
            "sd_diff": round(float(diff.std(ddof=1)), 4) if len(diff) > 1 else 0.0,
            "left_wins": int((diff > 0).sum()),
            "right_wins": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/dqn.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    full = [train_dqn(seed) for seed in FULL_SEEDS]
    no_replay = [train_dqn(seed, replay=False) for seed in NO_REPLAY_SEEDS]
    no_target = [train_dqn(seed, use_target=False) for seed in NO_TARGET_SEEDS]
    tabular = [train_tabular(seed) for seed in TABULAR_SEEDS]
    floor = core.floor_spec()
    _, exact_q = floor["env"].optimal()
    exact = core.summarize_floor(floor, exact_q[None])
    payload = {
        "settings": {
            "floor": "RL02 5x5: start (0,0), goal (4,4), traps (1,2),(2,2), step -0.04, slip 0.2, gamma 0.9",
            "episodes": EPISODES, "max_steps": MAX_STEPS, "hidden": HIDDEN, "batch": BATCH, "capacity": CAPACITY, "warmup": WARMUP,
            "target_every": TARGET_EVERY, "learning_rate": LEARNING_RATE, "gamma": GAMMA, "epsilon": [EPS_START, EPS_END, EPS_DECAY],
            "full_seeds": list(FULL_SEEDS), "no_replay_seeds": list(NO_REPLAY_SEEDS), "no_target_seeds": list(NO_TARGET_SEEDS), "tabular_seeds": list(TABULAR_SEEDS),
            "tabular_alpha": 0.1, "tabular_gamma": 0.9, "tabular_epsilon": [1.0, 0.05, 500], "checkpoints": list(CHECKPOINTS),
            "note": "no_target bootstraps from the online network; no_replay trains on the latest transition only",
        },
        "exact": exact,
        "full": full,
        "no_replay": no_replay,
        "no_target": no_target,
        "tabular": tabular,
        "summary": {
            "dqn_full": summarize_variant(full), "dqn_no_replay": summarize_variant(no_replay),
            "dqn_no_target": summarize_variant(no_target), "tabular": summarize_variant(tabular),
        },
        "paired": {
            "dqn_full_minus_tabular": paired_rows(full, tabular),
            "dqn_full_minus_no_replay": paired_rows(full[: len(no_replay)], no_replay),
            "dqn_full_minus_no_target": paired_rows(full[: len(no_target)], no_target),
        },
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for name, summary in payload["summary"].items():
        print(name, "value", summary["value"]["mean"], "goal", summary["reaches_goal"]["mean"], "moves", summary["median_moves"]["mean"], "actions", summary["best_actions"]["mean"], "late_goal", summary["late_goal"]["mean"], "late_return", summary["late_return"]["mean"], "above95", summary["above_95"], "/", summary["all_seeds"])
    for name, paired in payload["paired"].items():
        print("paired", name, {k: (v["mean_diff"], v["left_wins"], v["right_wins"], v["ties"]) for k, v in paired.items()})


if __name__ == "__main__":
    main()
