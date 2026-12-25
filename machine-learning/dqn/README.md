# DQN: Deep Q-Networks on the 5x5 floor

Companion code for [Deep Q-Networks (DQN): Combining Q-Learning and Neural Networks](https://www.mycplus.com/computer-science/ai/deep-q-networks-dqn-combining-q-learning-and-neural-networks/) on MYCPLUS. A 25-64-64-4 DQN with replay and a target network, two ablations and a tabular Q-learning baseline on RL02's 5x5 floor.

| File | What it is |
| --- | --- |
| `dqn_lab.py` | Q-network, replay buffer, target network, training loop, no-replay and no-target ablations, tabular baseline, checkpoints and summaries |
| `rl_core.py` | RL02/RL03 5x5 floor, vectorised tabular trainer, exact greedy evaluation |
| `quick_start.py` | The program from the article: a complete DQN that learns to balance a pole, one agent, about a minute |
| `cartpole_study.py` | 20 agents on the pole: DQN, no replay, no target network, double DQN and tables. About eight minutes |
| `tests/test_cartpole_study.py` | 6 tests for the physics, small training runs and the stored results |
| `derived.py` | Mean checkpoint values and matched-subset means from `results/dqn.json` |
| `hand_check.py` | Target arithmetic, online-network target, Huber loss and gradient |
| `tests/test_dqn.py` | 10 tests for the floor, network, sampling, hand values, deterministic small runs, captures and derived aggregates |
| `summarize_results.py` | Compares Windows and Ubuntu captures; writes `summary.json` with the replication note |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, experiment, derived, summary |
| `results/` | Captures, hand values, derived aggregates, tests and versions for Windows and Ubuntu |

## Reproduce

```sh
python dqn_lab.py --out results/dqn.json
python hand_check.py
python derived.py
python quick_start.py
python cartpole_study.py
python -m pytest -q
python summarize_results.py
```

The full experiment takes about six minutes on CPU. It uses PyTorch 2.15.0+cpu, NumPy 2.4.2 and pytest 9.0.2. On Windows, `.\run_all.ps1` runs all checks; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result (Windows primary; Ubuntu replication)

800 episodes, seeds 0-9: full DQN value 0.082 (SD 0.025), success 0.9556 (SD 0.0442), action match 0.8454, 7/10 seeds above 95 percent; Q-table value 0.0974 (SD 0.0008), success 0.9981 (SD 0.0038), action match 0.8182, 10/10. Ubuntu full DQN: 0.087, 0.9669, 0.8636, 8/10; Q-table identical. Replay-off (5 seeds): value 0.0931, success 0.9807, action match 0.8091, 5/5, identical on both systems; it beats full DQN on value 4 of 5 pairs on both. No-target (3 seeds): 0.078 value, 0.9738 success on Windows; 0.0619 and 0.9382 on Ubuntu, so it is inconclusive.

The replay sampler uses NumPy's `Generator`, which made seed 0 and the no-replay runs identical across platforms. Other DQN seeds diverge slightly through neural-network numerics; Q-table, no-replay and hand captures are identical. The article reports Windows as primary and Ubuntu as replication.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0 CPU.
- `ruff check` is clean.
- 16 tests pass.
- Bounds check exact floor values, Q-table and no-replay captures, tolerant DQN ranges that cover both platforms, paired wins, derived aggregates and hand values.
