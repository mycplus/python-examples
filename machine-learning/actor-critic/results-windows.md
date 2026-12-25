# Windows results, actor-critic: one-step, four-step and Monte Carlo advantages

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
10 passed in 0.50s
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
  "gamma": 0.9,
  "p_a": 0.6,
  "p_b": 0.4,
  "alpha": 0.05,
  "beta": 0.1,
  "nonterminal": {
    "reward": -0.04,
    "value_s": 0.1,
    "value_next": 0.2,
    "target": 0.14,
    "delta": 0.04,
    "new_value_s": 0.104,
    "chosen": "A",
    "chosen_score": 0.4,
    "update_chosen_logit": 0.0008,
    "update_other_logit": -0.0008
  },
  "terminal": {
    "reward": -0.04,
    "value_s": 0.1,
    "value_next": 0.0,
    "target": -0.04,
    "delta": -0.14,
    "new_value_s": 0.086,
    "chosen": "A",
    "chosen_score": 0.4,
    "update_chosen_logit": -0.0028,
    "update_other_logit": 0.0028
  },
  "actor_scores": {
    "theta_A_if_A": 0.4,
    "theta_A_if_B": -0.6,
    "theta_B_if_A": -0.4,
    "theta_B_if_B": 0.6
  },
  "notes": "For chosen A, theta_A gets 1-pA=0.4 and theta_B gets -pB=-0.4. For chosen B, theta_A gets -pA=-0.6 and theta_B gets 1-pB=0.6. Both hand rows choose A, including the terminal row with delta=-0.14."
}
```
exit code: 0

## ac_lab.py
```text
one_step value {'mean': 0.0991, 'sd': 0.0002, 'median': 0.0992, 'min': 0.0986, 'max': 0.0992} goal {'mean': 0.9874, 'sd': 0.0005, 'median': 0.9875, 'min': 0.986, 'max': 0.9875} match {'mean': 0.9, 'sd': 0.0192, 'median': 0.9091, 'min': 0.8636, 'max': 0.9091} mae {'mean': 0.0712, 'sd': 0.0128, 'median': 0.0696, 'min': 0.0526, 'max': 0.0901} entropy {'mean': 0.8042, 'sd': 0.0086, 'median': 0.8042, 'min': 0.7855, 'max': 0.8158}
four_step value {'mean': 0.0992, 'sd': 0.0, 'median': 0.0992, 'min': 0.0992, 'max': 0.0992} goal {'mean': 0.9875, 'sd': 0.0, 'median': 0.9875, 'min': 0.9875, 'max': 0.9875} match {'mean': 0.8545, 'sd': 0.0671, 'median': 0.8636, 'min': 0.6818, 'max': 0.9091} mae {'mean': 0.069, 'sd': 0.0177, 'median': 0.0682, 'min': 0.045, 'max': 0.0965} entropy {'mean': 0.8146, 'sd': 0.0091, 'median': 0.8155, 'min': 0.796, 'max': 0.8293}
monte_carlo value {'mean': 0.0987, 'sd': 0.0008, 'median': 0.0992, 'min': 0.0976, 'max': 0.0992} goal {'mean': 0.9911, 'sd': 0.0061, 'median': 0.9875, 'min': 0.9863, 'max': 1.0} match {'mean': 0.8091, 'sd': 0.0559, 'median': 0.7954, 'min': 0.7273, 'max': 0.9091} mae {'mean': 0.0954, 'sd': 0.0158, 'median': 0.0925, 'min': 0.0789, 'max': 0.1329} entropy {'mean': 0.8195, 'sd': 0.0218, 'median': 0.8164, 'min': 0.7953, 'max': 0.8591}
q_reference value {'mean': 0.0975, 'sd': 0.0007, 'median': 0.0976, 'min': 0.0968, 'max': 0.0992} goal {'mean': 0.9995, 'sd': 0.0007, 'median': 1.0, 'min': 0.9984, 'max': 1.0} match {'mean': 0.8318, 'sd': 0.0644, 'median': 0.8409, 'min': 0.7273, 'max': 0.9091} mae None entropy None
paired one_step_minus_four_step {'value': (-0.0001, 0, 1, 9), 'goal': (-0.0002, 0, 1, 9), 'match': (0.0455, 7, 1, 2), 'critic_mae': (0.0022, 6, 4, 0)}
paired one_step_minus_monte_carlo {'value': (0.0005, 4, 1, 5), 'goal': (-0.0038, 1, 4, 5), 'match': (0.0909, 8, 0, 2), 'critic_mae': (-0.0241, 0, 10, 0)}
paired four_step_minus_monte_carlo {'value': (0.0005, 4, 0, 6), 'goal': (-0.0036, 1, 3, 6), 'match': (0.0454, 6, 1, 3), 'critic_mae': (-0.0264, 1, 9, 0)}
```
exit code: 0

## derived.py
```text
{
  "checkpoint_mean": {
    "one_step": {
      "500": {
        "value": 0.0988,
        "goal": 0.9899,
        "critic_mae": 0.0876
      },
      "1000": {
        "value": 0.0991,
        "goal": 0.9874,
        "critic_mae": 0.0665
      },
      "1500": {
        "value": 0.0991,
        "goal": 0.9874,
        "critic_mae": 0.0719
      },
      "2000": {
        "value": 0.0991,
        "goal": 0.9874,
        "critic_mae": 0.0712
      }
    },
    "four_step": {
      "500": {
        "value": 0.0745,
        "goal": 0.988,
        "critic_mae": 0.0771
      },
      "1000": {
        "value": 0.0972,
        "goal": 0.9853,
        "critic_mae": 0.0834
      },
      "1500": {
        "value": 0.099,
        "goal": 0.9888,
        "critic_mae": 0.0662
      },
      "2000": {
        "value": 0.0992,
        "goal": 0.9875,
        "critic_mae": 0.069
      }
    },
    "monte_carlo": {
      "500": {
        "value": -0.0649,
        "goal": 0.9877,
        "critic_mae": 0.1143
      },
      "1000": {
        "value": 0.0986,
        "goal": 0.9911,
        "critic_mae": 0.1127
      },
      "1500": {
        "value": 0.0988,
        "goal": 0.9899,
        "critic_mae": 0.0997
      },
      "2000": {
        "value": 0.0987,
        "goal": 0.9911,
        "critic_mae": 0.0954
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
  "spans": {
    "actor_critic_value_span": 0.0005,
    "actor_critic_success_span": 0.0037,
    "q_value_gap_min": 0.0012,
    "q_value_gap_max": 0.0017,
    "q_success_gap_min": 0.0084,
    "q_success_gap_max": 0.0121
  }
}
```
exit code: 0

## summarize_results.py
```text
identical: True
value one/four/MC/Q 0.0991 0.0992 0.0987 0.0975
critic mae 0.0712 0.069 0.0954
```
exit code: 0

