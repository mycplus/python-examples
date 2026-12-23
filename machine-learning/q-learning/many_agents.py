"""RL02 follow-up: hundreds of Q-learning agents trained side by side, and what their policies do.

Each agent has its own Q-table and its own random draws. All agents take one step at a time together, which lets NumPy
train 500 of them together. Policies are scored exactly from the grid's transition model, which the agents never see.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qlearning import ACTIONS, GridWorld

RESULTS = Path(__file__).resolve().parent / "results"
AGENTS = 500
CHECKPOINTS = (50, 100, 250, 500, 1000, 2000, 5000)


def next_states(env: GridWorld) -> np.ndarray:
    """table[s, a, k]: where action a leads from s if it works (k=0) or slips to either side (k=1, 2)."""
    table = np.zeros((env.n, 4, 3), dtype=int)
    for s in range(env.n):
        for a in range(4):
            for k, move in enumerate((a, (a + 1) % 4, (a + 3) % 4)):
                r, c = env.cell(s)
                r, c = r + ACTIONS[move][0], c + ACTIONS[move][1]
                table[s, a, k] = env.idx((r, c)) if 0 <= r < env.rows and 0 <= c < env.cols else s
    return table


def score(env: GridWorld, tables: np.ndarray) -> dict:
    """Exact value, chance of reaching the goal and share of best actions for each greedy policy."""
    policies = tables.argmax(axis=2)
    states = np.arange(env.n)
    step = env.P[policies, states]                      # agents x states x states
    reward = env.R[policies, states]
    start = env.idx(env.start)
    value = np.linalg.solve(np.eye(env.n) - env.gamma * step, reward[..., None])[:, start, 0]
    live = np.array([s for s in states if s not in env.terminal])
    inside = step[:, live][:, :, live]
    # The factor just below 1 keeps policies that never finish solvable; they count as not reaching the goal.
    reach = np.linalg.solve(np.eye(len(live)) - (1 - 1e-9) * inside, step[:, live][:, :, [env.goal_id]])[:, 0, 0]
    moves = np.linalg.solve(np.eye(len(live)) - (1 - 1e-9) * inside, np.ones((len(tables), len(live), 1)))[:, 0, 0]
    _, best = env.optimal()
    chosen = best[live, policies[:, live]]
    return {"value": value, "goal": reach, "moves": moves, "best_actions": (chosen >= best[live].max(axis=1) - 1e-8).mean(axis=1)}


def train(env: GridWorld, episodes: int, alpha=0.1, epsilon=(1.0, 0.05, 500), agents: int = AGENTS, seed: int = 0,
          checkpoints: tuple = (), max_steps: int = 100) -> dict:
    """alpha is a number, or "decay" for 1 / visits ** 0.7. epsilon is (start, end, episodes to get there)."""
    rng = np.random.default_rng(seed)
    table = next_states(env)
    ends = np.zeros(env.n, dtype=bool)
    ends[list(env.terminal)] = True
    pay = np.array([env.transition_reward(s) for s in range(env.n)])
    q = np.zeros((agents, env.n, 4))
    visits = np.zeros((agents, env.n, 4), dtype=int)
    state = np.full(agents, env.idx(env.start))
    episode, moves = np.zeros(agents, dtype=int), np.zeros(agents, dtype=int)
    goals_late, total_moves = np.zeros(agents), np.zeros(agents)
    snapshots = {c: np.zeros_like(q) for c in checkpoints}
    active = np.arange(agents)
    first, last, span = epsilon
    while len(active):
        s = state[active]
        eps = np.maximum(last, first - (first - last) * episode[active] / span) if span else np.full(len(active), first)
        row = q[active, s]
        ties = np.where(row == row.max(axis=1, keepdims=True), rng.random(row.shape), -1.0)
        a = np.where(rng.random(len(active)) < eps, rng.integers(0, 4, len(active)), ties.argmax(axis=1))
        u = rng.random(len(active))
        k = np.where(u < 1 - env.slip, 0, np.where(u < 1 - env.slip / 2, 1, 2))
        after = table[s, a, k]
        visits[active, s, a] += 1
        rate = visits[active, s, a] ** -0.7 if alpha == "decay" else alpha
        target = pay[after] + env.gamma * np.where(ends[after], 0.0, q[active, after].max(axis=1))
        q[active, s, a] += rate * (target - q[active, s, a])
        moves[active] += 1
        total_moves[active] += 1
        state[active] = after
        done = ends[after] | (moves[active] >= max_steps)
        finished = active[done]
        goals_late[finished] += (state[finished] == env.goal_id) & (episode[finished] >= episodes - 200)
        episode[finished] += 1
        state[finished], moves[finished] = env.idx(env.start), 0
        for mark, saved in snapshots.items():
            hit = finished[episode[finished] == mark]
            saved[hit] = q[hit]
        active = active[episode[active] < episodes]
    return {"q": q, "visits": visits, "snapshots": snapshots, "goals_late": goals_late / min(200, episodes), "moves": total_moves}


def summary(env: GridWorld, tables: np.ndarray) -> dict:
    result = score(env, tables)
    start = env.idx(env.start)
    return {
        "value": round(float(result["value"].mean()), 4),
        "reaches_goal": round(float(result["goal"].mean()), 4),
        "median_moves": round(float(np.median(result["moves"])), 2),
        "worst_agent_reaches_goal": round(float(result["goal"].min()), 4),
        "agents_above_95_percent": round(float((result["goal"] > 0.95).mean()), 4),
        "best_actions": round(float(result["best_actions"].mean()), 4),
        "believed_start_value": round(float(tables[:, start].max(axis=1).mean()), 4),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    env = GridWorld()
    exact_v, exact_q = env.optimal()
    payload: dict = {"agents": AGENTS, "exact": {**summary(env, exact_q[None]), "value": round(float(exact_v[0]), 4)}}

    long_run = train(env, 5000, checkpoints=CHECKPOINTS)
    payload["progress"] = {str(c): summary(env, long_run["snapshots"][c]) for c in CHECKPOINTS}

    schedules = {"no random moves": (0.0, 0.0, 0), "5 percent": (0.05, 0.05, 0), "30 percent": (0.3, 0.3, 0),
                 "falling from 100 to 5 percent": (1.0, 0.05, 500), "always random": (1.0, 1.0, 0)}
    payload["exploration"] = {}
    for name, epsilon in schedules.items():
        run = train(env, 2000, epsilon=epsilon)
        if epsilon == (1.0, 0.05, 500):
            standard = run
        payload["exploration"][name] = {**summary(env, run["q"]), "goal_while_training": round(float(run["goals_late"].mean()), 4)}

    payload["moves_in_2000_episodes"] = round(float(standard["moves"].mean()))

    payload["learning_rate"] = {}
    for alpha in (0.01, 0.1, 0.5, 1.0, "decay"):
        run = standard if alpha == 0.1 else train(env, 2000, alpha=alpha)
        payload["learning_rate"][str(alpha)] = summary(env, run["q"])

    live = np.array([s for s in range(env.n) if s not in env.terminal])
    payload["table_error_after_20000_random_episodes"] = {}
    for alpha in (0.1, "decay"):
        run = train(env, 20_000, alpha=alpha, epsilon=(1.0, 1.0, 0), agents=200)
        gap = run["q"][:, live] - exact_q[live]
        payload["table_error_after_20000_random_episodes"][str(alpha)] = {
            "mean_absolute": round(float(np.abs(gap).mean()), 4), "mean_signed": round(float(gap.mean()), 4), **summary(env, run["q"])}

    q, visits = standard["q"][:, live], standard["visits"][:, live]
    error = np.abs(q - exact_q[live])
    bands = ((0, 10), (10, 30), (30, 100), (100, 10**9))
    payload["error_by_visits"] = {f"{low} to {high - 1}" if high < 10**9 else f"{low} or more": {
        "entries": int(((visits >= low) & (visits < high)).sum()),
        "mean_error": round(float(error[(visits >= low) & (visits < high)].mean()), 4)} for low, high in bands}

    # From the second square of the top row the best move is right, over the top of the hole. Few agents know that side.
    payload["second_square_picks"] = {arrow: round(float((standard["q"][:, 1].argmax(axis=1) == a).mean()), 4)
                                      for a, arrow in enumerate(("up", "right", "down", "left"))}

    for part, section in payload.items():
        for name, row in (section.items() if isinstance(section, dict) else [("", section)]):
            print(part, name, row)
    (RESULTS / "many_agents.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print("wrote many_agents.json")


if __name__ == "__main__":
    main()
