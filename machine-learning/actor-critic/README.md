# Actor-critic: one-step, four-step and Monte Carlo advantages

Companion code for [Actor-Critic Methods: Combining Value and Policy Learning](https://www.mycplus.com/computer-science/ai/actor-critic-methods-combining-value-and-policy-learning/) on MYCPLUS. A tabular softmax actor and a state-value critic on RL02's 5x5 floor, with one-step, four-step and full-return targets, a Q-learning reference and a hand TD update.

| File | What it is |
| --- | --- |
| `ac_lab.py` | Softmax actor, state-value critic, one-step / four-step / Monte Carlo targets, checkpoints, critic-error scoring, Q-learning reference |
| `rl_core.py` | RL02 5x5 floor and exact evaluation |
| `derived.py` | Checkpoint means, critic averages and spans from `results/ac.json` |
| `hand_check.py` | One-step nonterminal and terminal advantage, critic update and actor logit updates |
| `quick_start.py` | The program from the article: an actor and a critic learn to balance a pole, one agent, about half a minute |
| `two_networks.py` | 20 agents on the pole: how far to look ahead, how often to train the critic, reusing a batch with and without a limit (PPO), and REINFORCE without a critic. About three minutes |
| `tests/test_two_networks.py` | 5 tests for the advantage calculation, small runs and the stored results |
| `tests/test_ac.py` | 10 tests for hand updates, evaluation, deterministic small runs, captures and derived aggregates |
| `summarize_results.py` | Compares Windows and Ubuntu captures; writes `summary.json` |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, experiment, derived, summary |
| `results/` | Captures, hand values, derived aggregates, tests and versions for Windows and Ubuntu |

## Reproduce

```sh
python ac_lab.py --out results/ac.json
python hand_check.py
python derived.py
python quick_start.py
python two_networks.py
python -m pytest -q
python summarize_results.py
```

The full experiment takes about a minute and a half. It uses NumPy 2.4.2, PyTorch 2.15.0 (for `quick_start.py` and `two_networks.py`) and pytest 9.0.2. On Windows, `.\run_all.ps1` runs everything; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

2,000 episodes, seeds 0-9. Greedy value: one-step 0.0991, four-step 0.0992, Monte Carlo 0.0987, Q-learning 0.0975 (exact 0.102). Greedy success: 0.9874, 0.9875, 0.9911, 0.9995. Best-action share: 0.9, 0.8545, 0.8091, 0.8318. Critic MAE against the exact stochastic policy: 0.0712, 0.069, 0.0954. At 500 episodes, greedy value is 0.0988 (one-step), 0.0745 (four-step) and -0.0649 (Monte Carlo). Hand: target 0.14, advantage 0.04, V(s) 0.104, chosen logit +0.0008; terminal target -0.04, advantage -0.14, V(s) 0.086, chosen logit -0.0028. Windows and Ubuntu captures are identical.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 15 tests pass.
- Bounds check floor summaries, critic values and MAE, checkpoints, paired comparisons, spans, Q reference and hand values.
