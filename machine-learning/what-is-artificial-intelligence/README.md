# What is artificial intelligence?

Companion code for [What Is Artificial Intelligence (AI)?](https://www.mycplus.com/computer-science/ai/what-is-artificial-intelligence-ai/) on MYCPLUS. One 11 by 11 maze is solved by a fixed rule, by search with a map, and by a learning agent that starts knowing nothing. Four search strategies are also compared on 1,000 random mazes. Everything uses only the Python standard library.

| File | What it is |
| --- | --- |
| `grid_search.py` | The two grids, the three search algorithms, the alternate greedy move order and path validation |
| `hand_check.py` | The 5 by 5 maze, the BFS expansion order and the three strategies' counts |
| `experiments.py` | BFS, DFS and greedy on the 11 by 11 maze, with explored cells and paths |
| `approaches.py` | The down-or-right rule, a wall follower, backtracking depth-first search, A* and Q-learning on the 11 by 11 maze; the same maze with one cell closed; 1,000 random 31 by 31 mazes |
| `tests/` | 18 tests for grid properties, path validity, optimality, counts, the agents and the random mazes |
| `results/` | Captured output and JSON, with the CI run in `ci-runner.txt` |

## Data

Two synthetic mazes defined in `grid_search.py`, and random mazes generated with a fixed seed. The 11 by 11 maze has 30 walls and 91 open cells; the 5 by 5 hand-check maze has 19 open cells. No dataset is involved. `dfs` in `grid_search.py` marks cells when they are pushed, while `depth_first` in `approaches.py` follows one branch and backtracks, so their counts differ.

## Run

```sh
python hand_check.py
python experiments.py
python approaches.py
python -m unittest discover -s tests -v
```

There are no runtime dependencies. For the same lint used by the build, install `requirements-dev.txt`.

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with the standard library only.
- `ruff check` is clean.
- The 18 tests pass.
- The JSON is checked against bounds: the grid dimensions and open cells, BFS 91 expansions and 20 steps, DFS 70 and 28, greedy 34 and 28, the alternate greedy order, the hand grid's 19/8, 17/16 and 9/8, full BFS coverage and the path lengths.
