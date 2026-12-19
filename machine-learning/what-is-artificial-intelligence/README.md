# What is artificial intelligence?

Companion code for [What Is Artificial Intelligence (AI)?](https://www.mycplus.com/computer-science/ai/what-is-artificial-intelligence-ai/) on MYCPLUS. Three grid search agents, breadth-first, depth-first and greedy best-first, solve an 11 by 11 maze and a small hand-check maze without any training data. The demo uses only the Python standard library.

| File | What it is |
| --- | --- |
| `grid_search.py` | The two grids, the three search algorithms, the alternate greedy move order and path validation |
| `hand_check.py` | The 5 by 5 maze, the BFS expansion order and the three strategies' counts |
| `experiments.py` | BFS, DFS and greedy on the 11 by 11 maze, with explored cells and paths |
| `tests/` | 11 tests for grid properties, path validity, optimality, counts, the hand order and repeatability |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

Two synthetic mazes defined in `grid_search.py`. The 11 by 11 maze has 30 walls and 91 open cells; the 5 by 5 hand-check maze has 19 open cells. No dataset and no training are involved.

## Run

```sh
python hand_check.py
python experiments.py
python -m unittest discover -s tests -v
```

There are no runtime dependencies. For the same lint used by the build, install `requirements-dev.txt`.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with the standard library only.
- `ruff check` is clean.
- The 11 tests pass.
- The JSON is checked against bounds: the grid dimensions and open cells, BFS 91 expansions and 20 steps, DFS 70 and 28, greedy 34 and 28, the alternate greedy order, the hand grid's 19/8, 17/16 and 9/8, full BFS coverage and the path lengths.
