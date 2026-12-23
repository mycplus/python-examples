# Q-learning: Bellman target and a tabular agent on a 5x5 grid

Companion code for [Q-Learning: The Bellman Equation and a Tabular Python Agent](https://www.mycplus.com/computer-science/ai/q-learning-the-bellman-equation-and-a-tabular-python-agent/) on MYCPLUS. A two-state risky-or-safe hand check, then a tabular epsilon-greedy Q-learning agent on the 5x5 stochastic gridworld, with 20-seed learning curves, Q-value error analysis and alpha, gamma and exploration ablations.

| File | What it is |
| --- | --- |
| `qlearning.py` | Gridworld sampler, epsilon-greedy selection, Q-learning training, exact value iteration reference and policy evaluation |
| `hand_check.py` | Risky-or-safe MDP: Q* = 1.8182 and the first three alpha-0.5 updates |
| `experiments.py` | 20-seed main run, checkpoints, learning curve, seed-0 Q error and visits, 10-seed alpha, gamma and exploration rows |
| `many_agents.py` | 500 agents trained side by side: exact chance of reaching the goal, five exploration schedules, five learning rates, table error by number of visits |
| `tests/` | 16 tests for the hand check, transitions, reference, epsilon-greedy, the seed-0 run, and the side-by-side trainer |
| `results/` | Captured output and JSON, with the CI run in `ci-runner.txt` |

## Data

No external data. The 5x5 gridworld is generated in code: start (0, 0), goal (4, 4), traps (1, 2) and (2, 2), step cost -0.04, goal +1, trap -1, slip 0.2, gamma 0.9. The agent sees sampled transitions only; the model is used solely to compute exact reference values for evaluation.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python many_agents.py
python -m unittest discover -s tests -v
```

The test suite runs in a few seconds. `many_agents.py` takes about two minutes. `experiments.py` takes roughly one to two minutes because it runs the 20-seed main experiment and ten 10-seed ablations.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5.
- `ruff check` is clean.
- The 16 tests pass.
- The JSON is checked against bounds: hand Q values and updates, exact reference, 20-seed summary and checkpoints, seed-0 stale entry and visits, path counts, learning-curve endpoints and the alpha, gamma and exploration rows.
