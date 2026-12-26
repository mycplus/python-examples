# Evaluating RL agents across multiple seeds

Companion code for [Evaluating Reinforcement Learning Agents Across Multiple Seeds](https://www.mycplus.com/computer-science/ai/evaluating-reinforcement-learning-agents-across-multiple-seeds/) on MYCPLUS. How far can a result from a few training runs be trusted? The main study draws small groups from 400 finished runs per method and counts the wrong conclusions.

| File | What it is |
| --- | --- |
| `quick_start.py` | The program from the article: compares two algorithms from one score per run, no libraries |
| `how_many_seeds.py` | Wrong winners, false alarms, missed differences and interval coverage for 1 to 50 runs, plus the cliff checks. About two minutes |
| `pole_scores.py` | Trains the 400 runs per method with `../actor-critic/two_networks.py`. Needs PyTorch, about 20 minutes. The scores are stored in `results/pole-scores.json` |
| `tests/test_how_many_seeds.py` | 9 tests for the two scripts above and the stored results |
| `rl_core.py` | RL02/RL03 floor and cliff, vectorised SARSA/Q-learning trainers and greedy evaluation |
| `seeds_lab.py` | One agent per seed for 50 seeds, bootstrap intervals, subset error by seed count and paired differences |
| `tests/test_seeds.py` | 10 tests for the design, hand values, intervals, subset error, pairing and single-seed reproduction |
| `hand_check.py` | First three SARSA seed returns, mean, SD, deviations, variance and greedy counts |
| `summarize_results.py` | Compares Windows and Ubuntu captures and writes `summary.json` |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, experiment and summary |
| `results/` | Seed captures, hand values, tests and Python versions for Windows and Ubuntu |

## Reproduce

```sh
python quick_start.py
python how_many_seeds.py
python seeds_lab.py --out results/seeds.json
python hand_check.py
python -m pytest -q
python summarize_results.py
```

`seeds_lab.py` takes about three minutes. It uses NumPy 2.4.2 and pytest 9.0.2. On Windows, `.\run_all.ps1` runs environment, tests, ruff, hand check, experiment and summary; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

Cliff, 50 seeds: SARSA greedy success 46/50 = 0.92, greedy return -23.8 (SD 22.7048), training return -26.5276 (SD 3.6951), cliff falls 0.0486; Q-learning 50/50, -13.0 (SD 0), -49.4125 (SD 4.7973), 0.3283. Paired: SARSA wins training return on all 50 seeds; Q-learning wins greedy return on all 50. Floor Q-learning, 50 seeds: value 0.0975 (SD 0.0007), best-action share 0.8336 (SD 0.05). Seed error at 3/10/20 seeds, SARSA training return: 1.7054/0.8606/0.5075; greedy return: 10.2485/5.262/3.3425. Windows and Ubuntu captures are identical.

SARSA's 46 of 50 is a lucky draw. With 2,000 agents the success rate is 0.844, and 40 batches of 50 range from 0.72 to 0.92. A batch of agents trained from one seed varies as much as separate seeds do (standard deviation 0.050 measured, 0.051 expected for independent runs). Using the same seed for SARSA and Q-learning hardly links their results (correlation 0.15).

The subset error in `seeds_lab.py` is measured against the 50 runs that the subsets come from, so it understates the real error for larger subsets.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 19 tests pass.
- Bounds check counts, distributions, bootstrap intervals, seed-count errors, paired wins and hand values.
