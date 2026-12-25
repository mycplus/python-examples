# Windows results, MCTS on tic-tac-toe

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
numpy 2.4.2 pytest 9.0.2
```
exit code: 0

## Unit tests
```text
..........                                                               [100%]
10 passed in 0.28s
```
exit code: 0

## ruff check
```text
All checks passed!
```
exit code: 0

## hand_check.py
```text
{
  "c": 1.4,
  "ln_root_visits": 2.302585,
  "uct_children": [
    {
      "child": "A",
      "visits": 5,
      "value": 3.0,
      "wins": 3,
      "q": 0.6,
      "exploration": 0.9501,
      "uct": 1.5501
    },
    {
      "child": "B",
      "visits": 4,
      "value": 3.0,
      "wins": 3,
      "q": 0.75,
      "exploration": 1.0622,
      "uct": 1.8122
    },
    {
      "child": "C",
      "visits": 1,
      "value": 0.0,
      "wins": 0,
      "q": 0.0,
      "exploration": 2.1244,
      "uct": 2.1244
    }
  ],
  "uct_selected": "C",
  "backprop": {
    "root_player": "X",
    "result": "X wins",
    "path_root_to_terminal": [
      {
        "node": "root",
        "to_move": "X",
        "reward_added": -1,
        "reason": "player who moved before root is O; root value is not used for selection"
      },
      {
        "node": "after X's first move",
        "to_move": "O",
        "reward_added": 1,
        "reason": "X moved into this node and X won"
      },
      {
        "node": "after O's reply",
        "to_move": "X",
        "reward_added": -1,
        "reason": "O moved into this node and O lost"
      },
      {
        "node": "after X's winning move (terminal)",
        "to_move": "O",
        "reward_added": 1,
        "reason": "X just moved and won"
      }
    ]
  },
  "draw_backprop": "if the terminal result is a draw, reward_added is 0 on every node of the path",
  "notes": "UCT score = value/visits + c * sqrt(ln(parent visits)/visits). Child value is the total reward for the player who moved into that child; at the root the children's values are rewards for the root player. Root X to move: nodes after X's moves have to_move O and receive +1 when X wins; nodes after O's moves have to_move X and receive -1."
}
```
exit code: 0

## mcts_lab.py
```text
budget 50 {'random': {'games': 80, 'wins': 69, 'draws': 6, 'losses': 5, 'win_rate': 0.8625, 'draw_rate': 0.075, 'loss_rate': 0.0625, 'score': 0.9}, 'minimax': {'games': 80, 'wins': 0, 'draws': 53, 'losses': 27, 'win_rate': 0.0, 'draw_rate': 0.6625, 'loss_rate': 0.3375, 'score': 0.3312}}
budget 200 {'random': {'games': 80, 'wins': 74, 'draws': 6, 'losses': 0, 'win_rate': 0.925, 'draw_rate': 0.075, 'loss_rate': 0.0, 'score': 0.9625}, 'minimax': {'games': 80, 'wins': 0, 'draws': 63, 'losses': 17, 'win_rate': 0.0, 'draw_rate': 0.7875, 'loss_rate': 0.2125, 'score': 0.3937}}
budget 800 {'random': {'games': 80, 'wins': 76, 'draws': 4, 'losses': 0, 'win_rate': 0.95, 'draw_rate': 0.05, 'loss_rate': 0.0, 'score': 0.975}, 'minimax': {'games': 80, 'wins': 0, 'draws': 78, 'losses': 2, 'win_rate': 0.0, 'draw_rate': 0.975, 'loss_rate': 0.025, 'score': 0.4875}}
c 0.2 {'random': {'games': 80, 'wins': 69, 'draws': 10, 'losses': 1, 'win_rate': 0.8625, 'draw_rate': 0.125, 'loss_rate': 0.0125, 'score': 0.925}, 'minimax': {'games': 80, 'wins': 0, 'draws': 63, 'losses': 17, 'win_rate': 0.0, 'draw_rate': 0.7875, 'loss_rate': 0.2125, 'score': 0.3937}}
c 1.4 {'random': {'games': 80, 'wins': 74, 'draws': 6, 'losses': 0, 'win_rate': 0.925, 'draw_rate': 0.075, 'loss_rate': 0.0, 'score': 0.9625}, 'minimax': {'games': 80, 'wins': 0, 'draws': 63, 'losses': 17, 'win_rate': 0.0, 'draw_rate': 0.7875, 'loss_rate': 0.2125, 'score': 0.3937}}
c 2.8 {'random': {'games': 80, 'wins': 73, 'draws': 6, 'losses': 1, 'win_rate': 0.9125, 'draw_rate': 0.075, 'loss_rate': 0.0125, 'score': 0.95}, 'minimax': {'games': 80, 'wins': 0, 'draws': 64, 'losses': 16, 'win_rate': 0.0, 'draw_rate': 0.8, 'loss_rate': 0.2, 'score': 0.4}}
```
exit code: 0

## summarize_results.py
```text
identical: True
800 vs random {'games': 80, 'wins': 76, 'draws': 4, 'losses': 0, 'win_rate': 0.95, 'draw_rate': 0.05, 'loss_rate': 0.0, 'score': 0.975}
800 vs minimax {'games': 80, 'wins': 0, 'draws': 78, 'losses': 2, 'win_rate': 0.0, 'draw_rate': 0.975, 'loss_rate': 0.025, 'score': 0.4875}
```
exit code: 0

