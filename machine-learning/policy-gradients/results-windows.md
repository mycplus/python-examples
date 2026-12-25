# Windows results, policy gradients: REINFORCE, baselines and gradient noise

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
10 passed in 0.24s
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
  "p_a": 0.6,
  "p_b": 0.4,
  "q_a": 0.8,
  "q_b": 0.0,
  "expected_reward": 0.48,
  "exact_gradient": 0.192,
  "action_terminal_scores": {
    "A": 0.4,
    "B": -0.6
  },
  "estimates": [
    {
      "baseline": "none",
      "baseline_value": 0.0,
      "estimates_A1_A0_B0": [
        0.4,
        0.0,
        -0.0
      ],
      "mean": 0.192,
      "second_moment": 0.0768,
      "variance": 0.039936
    },
    {
      "baseline": "optimal_constant",
      "baseline_value": 0.48,
      "estimates_A1_A0_B0": [
        0.208,
        -0.192,
        0.288
      ],
      "mean": 0.192,
      "second_moment": 0.058368,
      "variance": 0.021504
    }
  ],
  "variance_ratio": 1.8571,
  "variance_reduction_percent": 46.15
}
```
exit code: 0

## pg_lab.py
```text
none value {'mean': 0.0984, 'sd': 0.0009, 'median': 0.099, 'min': 0.0968, 'max': 0.0992} goal {'mean': 0.9899, 'sd': 0.008, 'median': 0.9875, 'min': 0.975, 'max': 1.0} match {'mean': 0.7909, 'sd': 0.0533, 'median': 0.7954, 'min': 0.7273, 'max': 0.8636} entropy {'mean': 0.8003, 'sd': 0.0207, 'median': 0.8001, 'min': 0.7637, 'max': 0.8288} train_return {'mean': 0.0205, 'sd': 0.0209, 'median': 0.02, 'min': -0.0015, 'max': 0.0668}
constant value {'mean': 0.0982, 'sd': 0.0019, 'median': 0.0988, 'min': 0.0929, 'max': 0.0992} goal {'mean': 0.9872, 'sd': 0.0041, 'median': 0.9869, 'min': 0.9819, 'max': 0.9975} match {'mean': 0.8136, 'sd': 0.0452, 'median': 0.8182, 'min': 0.7273, 'max': 0.8636} entropy {'mean': 0.8098, 'sd': 0.0124, 'median': 0.8078, 'min': 0.7923, 'max': 0.827} train_return {'mean': 0.0198, 'sd': 0.0264, 'median': 0.0272, 'min': -0.0294, 'max': 0.0527}
state value {'mean': 0.0979, 'sd': 0.0027, 'median': 0.0988, 'min': 0.0903, 'max': 0.0992} goal {'mean': 0.988, 'sd': 0.0081, 'median': 0.9875, 'min': 0.9709, 'max': 1.0} match {'mean': 0.8045, 'sd': 0.0712, 'median': 0.7954, 'min': 0.6818, 'max': 0.9091} entropy {'mean': 0.8157, 'sd': 0.0148, 'median': 0.8173, 'min': 0.7941, 'max': 0.8469} train_return {'mean': 0.0166, 'sd': 0.0186, 'median': 0.0208, 'min': -0.0204, 'max': 0.0361}
q_reference value {'mean': 0.0975, 'sd': 0.0007, 'median': 0.0976, 'min': 0.0968, 'max': 0.0992} goal {'mean': 0.9995, 'sd': 0.0007, 'median': 1.0, 'min': 0.9984, 'max': 1.0} match {'mean': 0.8318, 'sd': 0.0644, 'median': 0.8409, 'min': 0.7273, 'max': 0.9091} entropy None train_return {'mean': 0.5224, 'sd': 0.0191, 'median': 0.5226, 'min': 0.4932, 'max': 0.5488}
bandit [
 {
  "baseline": "none",
  "mean": [
   0.083512,
   -0.063565
  ],
  "mse": 0.038335,
  "bias_norm": 0.000746,
  "mse_vs_none": 1.0
 },
 {
  "baseline": "constant",
  "mean": [
   0.08356,
   -0.063197
  ],
  "mse": 0.027532,
  "bias_norm": 0.000482,
  "mse_vs_none": 1.3924
 },
 {
  "baseline": "state",
  "mean": [
   0.083562,
   -0.063209
  ],
  "mse": 0.027776,
  "bias_norm": 0.000485,
  "mse_vs_none": 1.3801
 }
]
```
exit code: 0

## derived.py
```text
{
  "checkpoint_mean": {
    "none": {
      "500": {
        "value": -0.0295,
        "goal": 0.9756
      },
      "1000": {
        "value": 0.0984,
        "goal": 0.9895
      },
      "1500": {
        "value": 0.0984,
        "goal": 0.9899
      },
      "2000": {
        "value": 0.0984,
        "goal": 0.9899
      }
    },
    "constant": {
      "500": {
        "value": -0.016,
        "goal": 0.986
      },
      "1000": {
        "value": 0.0982,
        "goal": 0.9865
      },
      "1500": {
        "value": 0.0983,
        "goal": 0.9874
      },
      "2000": {
        "value": 0.0982,
        "goal": 0.9872
      }
    },
    "state": {
      "500": {
        "value": -0.1007,
        "goal": 0.9846
      },
      "1000": {
        "value": 0.0968,
        "goal": 0.9876
      },
      "1500": {
        "value": 0.097,
        "goal": 0.9864
      },
      "2000": {
        "value": 0.0979,
        "goal": 0.988
      }
    },
    "q_reference": {
      "500": {
        "value": 0.0977,
        "goal": 0.9968
      },
      "1000": {
        "value": 0.097,
        "goal": 0.9995
      },
      "1500": {
        "value": 0.0977,
        "goal": 0.9994
      },
      "2000": {
        "value": 0.0975,
        "goal": 0.9995
      }
    }
  },
  "paired": {
    "constant_minus_none": {
      "value": {
        "mean_diff": -0.0002,
        "left_wins": 3,
        "right_wins": 5,
        "ties": 2
      },
      "goal": {
        "mean_diff": -0.0027,
        "left_wins": 1,
        "right_wins": 7,
        "ties": 2
      },
      "match": {
        "mean_diff": 0.0227,
        "left_wins": 7,
        "right_wins": 3,
        "ties": 0
      },
      "entropy": {
        "mean_diff": 0.0094,
        "left_wins": 9,
        "right_wins": 1,
        "ties": 0
      }
    },
    "state_minus_none": {
      "value": {
        "mean_diff": -0.0006,
        "left_wins": 2,
        "right_wins": 3,
        "ties": 5
      },
      "goal": {
        "mean_diff": -0.0019,
        "left_wins": 2,
        "right_wins": 3,
        "ties": 5
      },
      "match": {
        "mean_diff": 0.0136,
        "left_wins": 5,
        "right_wins": 4,
        "ties": 1
      },
      "entropy": {
        "mean_diff": 0.0154,
        "left_wins": 7,
        "right_wins": 3,
        "ties": 0
      }
    }
  }
}
```
exit code: 0

## summarize_results.py
```text
identical: True
value none/constant/state/q 0.0984 0.0982 0.0979 0.0975
bandit mse [0.038335, 0.027532, 0.027776]
```
exit code: 0

