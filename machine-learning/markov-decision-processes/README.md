# Markov decision processes: values, policy iteration and a 5x5 gridworld

Companion code for [Markov Decision Processes (MDPs): States, Actions, Rewards, and Policies](https://www.mycplus.com/computer-science/ai/markov-decision-processes-mdps-states-actions-rewards-and-policies/) on MYCPLUS. A two-state hand MDP solved exactly, then a stochastic 5x5 gridworld solved with value iteration and policy iteration, with slip and discount sensitivity and tied-policy checks.

| File | What it is |
| --- | --- |
| `mdp.py` | Gridworld transition tensor and rewards, exact policy evaluation, value iteration, policy iteration and greedy paths |
| `hand_check.py` | Two-state MDP: policy values, Q values, improvement trace and the 270/19 and 300/19 solution |
| `experiments.py` | Main gridworld solution, slip rows, gamma rows, convergence deltas and tied-action gap checks |
| `mdp_studies.py` | What the optimal policy does: exact chances of reaching the goal or a trap, expected moves, a plan that ignores slip, seven step rewards, a simulation, and sweeps for tasks that end and do not end |
| `tests/` | 16 tests for the hand check, transition rows, solutions, slip and gamma rows, convergence, policy outcomes, reward design and the simulation |
| `results/` | Captured output and JSON, with the CI run in `ci-runner.txt` |

## Data

No external data. The 5x5 gridworld is generated in code: start (0, 0), goal (4, 4), traps (1, 2) and (2, 2), step cost -0.04, goal +1, trap -1, slip 0.2 and gamma 0.9 in the main run.

## Run

```sh
python -m pip install -r requirements.txt
python hand_check.py
python experiments.py
python mdp_studies.py
python -m unittest discover -s tests -v
```

The test suite runs in under a second.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with NumPy 2.5.5.
- `ruff check` is clean.
- The 16 tests pass.
- The JSON is checked against bounds: hand values and Q values, transition rows and rewards, the main value grid and policy, the slip and gamma rows, the tied-action gap, convergence lengths and the value-iteration tolerance.
