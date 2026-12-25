# MCTS on tic-tac-toe: UCT, rollouts and backpropagation

Companion code for [Monte Carlo Tree Search (MCTS): Selection, Expansion, Simulation, and Backpropagation](https://www.mycplus.com/computer-science/ai/monte-carlo-tree-search-mcts-selection-expansion-simulation-and-backpropagation/) on MYCPLUS. A from-scratch MCTS agent on 3x3 tic-tac-toe, tested at 50, 200 and 800 simulations per move against random and perfect minimax opponents.

| File | What it is |
| --- | --- |
| `mcts_lab.py` | Board rules, exact minimax, UCT Node and search, random rollouts, game play, budget and exploration sweeps, hero tree dump |
| `hand_check.py` | UCT scores for three children and the backpropagation signs on a winning path |
| `tests/test_mcts.py` | 10 tests for rules, minimax, hand values, search, play, captures, role splits and the tree |
| `summarize_results.py` | Compares Windows and Ubuntu captures; writes `summary.json` |
| `run_all.ps1` | Windows check: environment, tests, ruff, hand check, experiment, summary |
| `results/` | Captures, hand values, tests and versions for Windows and Ubuntu |

## Reproduce

```sh
python mcts_lab.py --out results/mcts.json
python hand_check.py
python -m pytest -q
python summarize_results.py
```

The full experiment takes about a minute. It uses NumPy 2.4.2 and pytest 9.0.2. On Windows, `.\run_all.ps1` runs everything; set `$env:PYTHON` if the global `python` is not the interpreter you want.

## Measured result

80 games per pairing, 40 seeds with both roles. Against random, wins/draws/losses: 69/6/5 at 50 simulations, 74/6/0 at 200, 76/4/0 at 800. Against perfect minimax: 0/53/27 at 50, 0/63/17 at 200, 0/78/2 at 800. As first player MCTS drew all 40 games against minimax at every budget; as second player its losses fell 27 to 17 to 2. Exploration sweep at 200: score vs random 0.925/0.9625/0.95 and minimax draw rate 0.7875/0.7875/0.8 for c = 0.2/1.4/2.8. Hand UCT scores 1.5501/1.8122/2.1244, select C. Windows and Ubuntu captures are identical.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows.
- `ruff check` is clean.
- 10 tests pass.
- Bounds check every budget and opponent, role splits, exploration sweep, hero tree and hand values.
