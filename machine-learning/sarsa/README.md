# SARSA: on-policy TD on the 5x5 floor and a cliff

Companion code for [SARSA: On-Policy Temporal-Difference Learning](https://www.mycplus.com/computer-science/ai/sarsa-on-policy-temporal-difference-learning/) on MYCPLUS. A vectorised 500-agent comparison of SARSA and Q-learning on RL02's 5x5 floor and a 4x12 cliff.

| File | What it is |
| --- | --- |
| `sarsa_lab.py` | RL02's 5x5 floor, 4x12 cliff, vectorised SARSA and Q-learning trainers for 500 agents, exact floor scoring, greedy cliff rollouts, checkpoints and timing-free experiment |
| `quick_start.py` | The program from the article: Q-learning, SARSA and expected SARSA in plain Python |
| `cliff_study.py` | The exact best route for each level of exploration, and 500 agents for each of eight settings, including expected SARSA. About a minute |
| `tests/test_cliff_study.py` | 6 tests for the exact routes, the trainers and the stored results |
| `tests/test_sarsa.py` | 10 tests for the environments, hand updates, on-policy versus max target, deterministic training, greedy paths and loop/fall counts |
| `hand_check.py` | SARSA up/down and Q-learning updates, terminal update and first floor step |
| `summarize_results.py` | Compares Windows and Ubuntu captures and writes `summary.json` |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, experiment and summary |
| `results/` | SARSA captures, hand values, tests and Python versions for Windows and Ubuntu |

## Reproduce

```sh
python sarsa_lab.py --out results/sarsa.json
python hand_check.py
python quick_start.py
python cliff_study.py
python -m pytest -q
python summarize_results.py
```

The full experiment takes about two minutes. It uses NumPy 2.4.2 and pytest 9.0.2. On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check, experiment and summary; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

500 agents, seed 0, max 100 steps. Floor: 2,000 episodes, alpha 0.1, gamma 0.9, epsilon 1.0 to 0.05 over 500. Cliff: 500 episodes, alpha 0.5, gamma 1.0, epsilon 0.1 fixed.

Floor: exact value 0.102. SARSA value 0.0967, goal 0.9953, median 10.86 moves, worst agent 0.9023. Q-learning 0.0974, 0.9993, 10.88, 0.975. Cliff: SARSA greedy goal 0.82, 90 timeouts/loops, median 17 moves; Q-learning 1.0, 13 moves. Training last 200: SARSA cliff-episode rate 0.0454, falls 0.0489, return -27.1433; Q-learning 0.2505, 0.3343, -50.0418. Windows and Ubuntu captures are identical.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 16 tests pass.
- Bounds check the floor and cliff final values, training metrics, greedy failure counts, paths and hand updates.
