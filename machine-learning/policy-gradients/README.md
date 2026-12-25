# Policy gradients: REINFORCE, baselines and gradient noise

Companion code for [Policy Gradient Methods: Learning Policies Directly](https://www.mycplus.com/computer-science/ai/policy-gradient-methods-learning-policies-directly/) on MYCPLUS. A tabular softmax REINFORCE agent with three baselines on RL02's 5x5 floor, a tabular Q-learning reference, and a two-context bandit that measures gradient-estimator variance.

| File | What it is |
| --- | --- |
| `pg_lab.py` | Softmax policy, REINFORCE training with no / constant / state baseline, checkpoint evaluation, Q-learning reference, two-context bandit variance check |
| `rl_core.py` | RL02 5x5 floor and exact greedy evaluation |
| `derived.py` | Checkpoint means and paired baseline differences from `results/pg.json` |
| `hand_check.py` | One-context bandit: exact gradient, estimator means, second moments and variances |
| `quick_start.py` | The program from the article: a policy network learns to balance a pole, one agent, about half a minute |
| `policy_in_use.py` | A corridor where randomness is needed, 20 agents on the pole for each way of giving credit and each step size, and a push of any strength. About two minutes |
| `tests/test_policy_in_use.py` | 6 tests for the corridor, the noise of a baseline, small runs and the stored results |
| `tests/test_pg.py` | 10 tests for softmax, hand values, bandit, deterministic small runs, captures and structure |
| `summarize_results.py` | Compares Windows and Ubuntu captures; writes `summary.json` |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, experiment, derived, summary |
| `results/` | Captures, hand values, derived aggregates, tests and versions for Windows and Ubuntu |

## Reproduce

```sh
python pg_lab.py --out results/pg.json
python hand_check.py
python derived.py
python quick_start.py
python policy_in_use.py
python -m pytest -q
python summarize_results.py
```

The full experiment takes about a minute and a half. It uses NumPy 2.4.2, PyTorch 2.15.0 (for `quick_start.py` and `policy_in_use.py`) and pytest 9.0.2. On Windows, `.\run_all.ps1` runs everything; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

2,000 episodes, seeds 0-9. Greedy value: no baseline 0.0984 (SD 0.0009), constant 0.0982 (0.0019), state 0.0979 (0.0027), Q-learning 0.0975 (0.0007); exact 0.102. Greedy success: 0.9899, 0.9872, 0.988, 0.9995. Entropy: 0.8003, 0.8098, 0.8157; late training return 0.0205, 0.0198, 0.0166. Bandit gradient MSE: none 0.038335, constant 0.027532, state 0.027776; both baselines cut MSE by about 28 percent. Hand gradient 0.192; no-baseline variance 0.039936, baseline 0.48 variance 0.021504 (46.15 percent lower). Windows and Ubuntu captures are identical.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 16 tests pass.
- Bounds check floor summaries, checkpoints, Q-learning reference, bandit MSE/bias, paired aggregates and hand values, including full Windows/Ubuntu equality.
