# Windows results, evaluating RL agents across multiple seeds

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
10 passed in 4.49s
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
  "first_three_seed_training_returns": [
    -25.82,
    -23.995,
    -23.125
  ],
  "first_three_mean": -24.3133,
  "first_three_stdev": 1.3754,
  "deviations": [
    -1.5067,
    0.3183,
    1.1883
  ],
  "squared_deviations": [
    2.2701,
    0.1013,
    1.4121
  ],
  "sum_squared_deviations": 3.7835,
  "sample_variance": 1.8917,
  "full_fifty_mean": -26.5276,
  "full_fifty_sd": 3.6951,
  "greedy_return_counts": {
    "-100.0": 4,
    "-19.0": 4,
    "-17.0": 42
  },
  "greedy_goal_seeds": 46,
  "greedy_fail_seeds": 4,
  "training_return_min": -36.645,
  "training_return_max": -21.3,
  "best_greedy_return": -17.0,
  "worst_greedy_return": -100.0,
  "floor_step_cost": -0.04,
  "floor_slip": 0.2
}
```
exit code: 0

## seeds_lab.py
```text
cliff sarsa goals 46 of 50; q 50 of 50
cliff sarsa {
"greedy_goal": {
"count": 46,
"of": 50,
"proportion": 0.92,
"ci": {
"low": 0.84,
"high": 0.98,
"draws": 5000
}
},
"greedy_return": {
"mean": -23.8,
"sd": 22.7048,
"median": -17.0,
"min": -100.0,
"max": -17.0,
"ci": {
"low": -30.44,
"high": -18.74,
"draws": 5000
}
},
"greedy_moves": {
"mean": 23.8,
"sd": 22.7048,
"median": 17.0,
"min": 17.0,
"max": 100.0,
"ci": {
"low": 18.74,
"high": 30.44,
"draws": 5000
}
},
"training_return": {
"mean": -26.5276,
"sd": 3.6951,
"median": -25.5,
"min": -36.645,
"max": -21.3,
"ci": {
"low": -27.5643,
"high": -25.5523,
"draws": 5000
}
},
"training_cliff_falls_p
cliff q_learning {
"greedy_goal": {
"count": 50,
"of": 50,
"proportion": 1.0,
"ci": {
"low": 1.0,
"high": 1.0,
"draws": 5000
}
},
"greedy_return": {
"mean": -13.0,
"sd": 0.0,
"median": -13.0,
"min": -13.0,
"max": -13.0,
"ci": {
"low": -13.0,
"high": -13.0,
"draws": 5000
}
},
"greedy_moves": {
"mean": 13.0,
"sd": 0.0,
"median": 13.0,
"min": 13.0,
"max": 13.0,
"ci": {
"low": 13.0,
"high": 13.0,
"draws": 5000
}
},
"training_return": {
"mean": -49.4125,
"sd": 4.7973,
"median": -49.78,
"min": -61.925,
"max": -40.16,
"ci": {
"low": -50.7397,
"high": -48.0934,
"draws": 5000
}
},
"training_cliff_falls_per_episode": {

floor_q {
"value": {
"mean": 0.0975,
"sd": 0.0007,
"median": 0.0976,
"min": 0.0958,
"max": 0.0994,
"ci": {
"low": 0.0973,
"high": 0.0977,
"draws": 5000
}
},
"reaches_goal": {
"mean": 0.9994,
"sd": 0.002,
"median": 1.0,
"min": 0.9867,
"max": 1.0,
"ci": {
"low": 0.9987,
"high": 0.9998,
"draws": 5000
}
},
"best_actions": {
"mean": 0.8336,
"sd": 0.05,
"median": 0.8182,
"min": 0.7273,
"max": 0.9091,
"ci": {
"low": 0.82,
"high": 0.8473,
"draws": 5000
}
},
"median_moves": {
"mean": 10.8634,
"sd": 0.064,
"median": 10.88,
"min": 10.49,
"max": 10.92
}
}
paired {
 "greedy_return": {
  "mean_diff": -10.8,
  "sd_diff": 22.7048,
  "left_wins": 0,
  "right_wins": 50,
  "ties": 0
 },
 "greedy_goal": {
  "mean_diff": -0.08,
  "sd_diff": 0.274,
  "left_wins": 0,
  "right_wins": 4,
  "ties": 46
 },
 "greedy_moves": {
  "mean_diff": 10.8,
  "sd_diff": 22.7048,
  "left_wins": 50,
  "right_wins": 0,
  "ties": 0
 },
 "training_return": {
  "mean_diff": 22.8849,
  "sd_diff": 5.6127,
  "left_wins": 50,
  "right_wins": 0,
  "ties": 0
 },
 "training_cliff_episode_rate": {
  "mean_diff": -0.2003,
  "sd_diff": 0.035,
  "left_wins": 0,
  "right_wins": 50,
  "ties": 0
 },
 "training_cliff_falls_per_episode": {
  "mean_diff": -0.2797,
  "sd_diff": 0.0465,
  "left_wins": 0,
  "right_wins": 50,
  "ties": 0
 }
}
budget {
 "cliff_sarsa_training_return": {
  "full_mean": -26.5276,
  "error_by_seed_count": [
   {
    "n": 3,
    "draws": 2000,
    "mean_abs_error": 1.7054,
    "p90_abs_error": 3.2499,
    "max_abs_error": 7.7441
   },
   {
    "n": 5,
    "draws": 2000,
    "mean_abs_error": 1.2417,
    "p90_abs_error": 2.4487,
    "max_abs_error": 5.4204
   },
   {
    "n": 10,
    "draws": 2000,
    "mean_abs_error": 0.8606,
    "p90_abs_error": 1.7374,
    "max_abs_error": 3.4574
   },
   {
    "n": 20,
    "draws": 2000,
    "mean_abs_error": 0.5075,
    "p90_abs_error": 1.0352,
    "max_abs_error": 2.2744
   },
   {
    "n": 50,
    "draws": 1,
    "mean_abs_error": 0.0,
    "p90_abs_error": 0.0,
    "max_abs_error": 0.0
   }
  ]
 },
 "cliff_sarsa_greedy_return": {
  "full_mean": -23.8,
  "error_by_seed_count": [
   {
    "n": 3,
    "draws": 2000,
    "mean_abs_error": 10.2485,
    "p90_abs_error": 20.8667,
    "max_abs_error": 49.2
   },
   {
    "n": 5,
    "draws": 2000,
    "mean_abs_error": 8.6049,
    "p90_abs_error": 10.2,
    "max_abs_error": 43.4
   },
   {
    "n": 10,
    "draws": 2000,
    "mean_abs_error": 5.262,
    "p90_abs_error": 10.0,
    "max_abs_error": 26.6
   },
   {
```
exit code: 0

## summarize_results.py
```text
identical: True
cliff sarsa goal 46 of 50
floor value {'mean': 0.0975, 'sd': 0.0007, 'median': 0.0976, 'min': 0.0958, 'max': 0.0994, 'ci': {'low': 0.0973, 'high': 0.0977, 'draws': 5000}}
```
exit code: 0

