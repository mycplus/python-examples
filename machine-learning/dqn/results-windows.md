# Windows results, DQN: replay, target network and a tabular baseline

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
torch 2.15.0+cpu numpy 2.4.2 pytest 9.0.2
```
exit code: 0

## Unit tests
```text
..........                                                               [100%]
10 passed in 5.93s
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
  "reward": -0.04,
  "gamma": 0.9,
  "target_net_next_max": 0.5,
  "online_net_next_max": 0.8,
  "current_q": 0.3,
  "target_from_target_network": 0.41,
  "target_from_online_network": 0.68,
  "target_gap": 0.27,
  "td_error": 0.11,
  "huber_loss": 0.00605,
  "huber_grad_current_q": -0.11,
  "terminal_target": 1.0,
  "terminal_huber_loss": 0.245,
  "terminal_huber_grad_current_q": -0.7,
  "huber_beta": 1.0,
  "dqn_parameters": 6084,
  "table_entries": 100
}
```
exit code: 0

## dqn_lab.py
```text
dqn_full value 0.082 goal 0.9556 moves 10.222 actions 0.8454 late_goal 0.9505 late_return 0.4735 above95 7 / 10
dqn_no_replay value 0.0931 goal 0.9807 moves 10.444 actions 0.8091 late_goal 0.969 late_return 0.4944 above95 5 / 5
dqn_no_target value 0.078 goal 0.9738 moves 10.9933 actions 0.7879 late_goal 0.9433 late_return 0.4561 above95 2 / 3
tabular value 0.0974 goal 0.9981 moves 10.834 actions 0.8182 late_goal 0.9885 late_return 0.5198 above95 10 / 10
paired dqn_full_minus_tabular {'value': (-0.0154, 4, 6, 0), 'reaches_goal': (-0.0425, 0, 9, 1), 'best_actions': (0.0273, 7, 3, 0), 'late_goal': (-0.038, 0, 9, 1), 'late_return': (-0.0464, 1, 9, 0)}
paired dqn_full_minus_no_replay {'value': (-0.0158, 1, 4, 0), 'reaches_goal': (-0.0226, 2, 3, 0), 'best_actions': (0.0, 2, 1, 2), 'late_goal': (-0.023, 1, 4, 0), 'late_return': (-0.0266, 2, 3, 0)}
paired dqn_full_minus_no_target {'value': (-0.0103, 1, 2, 0), 'reaches_goal': (-0.0389, 0, 3, 0), 'best_actions': (0.0, 1, 1, 1), 'late_goal': (-0.0033, 1, 1, 1), 'late_return': (0.0032, 2, 1, 0)}
```
exit code: 0

## derived.py
```text
{
  "progress_mean": {
    "full": {
      "200": {
        "value": 0.057,
        "reaches_goal": 0.9426
      },
      "400": {
        "value": 0.0823,
        "reaches_goal": 0.9568
      },
      "600": {
        "value": 0.0848,
        "reaches_goal": 0.9618
      },
      "800": {
        "value": 0.082,
        "reaches_goal": 0.9556
      }
    },
    "tabular": {
      "200": {
        "value": 0.0911,
        "reaches_goal": 0.9889
      },
      "400": {
        "value": 0.0977,
        "reaches_goal": 0.9969
      },
      "600": {
        "value": 0.0974,
        "reaches_goal": 0.9955
      },
      "800": {
        "value": 0.0974,
        "reaches_goal": 0.9981
      }
    }
  },
  "matched_full": {
    "3": {
      "value": 0.0676,
      "reaches_goal": 0.9349,
      "best_actions": 0.7879,
      "late_return": 0.4593,
      "late_goal": 0.94
    },
    "5": {
      "value": 0.0773,
      "reaches_goal": 0.9581,
      "best_actions": 0.8091,
      "late_return": 0.4678,
      "late_goal": 0.946
    }
  }
}
```
exit code: 0

## summarize_results.py
```text
identical: False
DQN value 0.082 success 0.9556
Q-table value 0.0974 success 0.9981
```
exit code: 0

