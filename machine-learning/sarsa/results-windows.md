# Windows results, SARSA on-policy TD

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
10 passed in 0.16s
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
  "alpha": 0.5,
  "gamma": 0.9,
  "current": 0.0,
  "reward": -1.0,
  "next_values": {
    "up": 1.0,
    "down": 2.0
  },
  "sarsa_up": {
    "target": -0.1,
    "new_q": -0.05
  },
  "sarsa_down": {
    "target": 0.8,
    "new_q": 0.4
  },
  "q_learning_max": {
    "target": 0.8,
    "new_q": 0.4
  },
  "terminal": {
    "reward": 1.0,
    "target": 1.0,
    "new_q": 0.5
  },
  "first_floor_step": {
    "current": 0.0,
    "reward": -0.04,
    "next_value": 0.0,
    "new_q": -0.004
  }
}
```
exit code: 0

## sarsa_lab.py
```text
settings {'agents': 500, 'floor_episodes': 2000, 'cliff_episodes': 500, 'floor_alpha': 0.1, 'floor_gamma': 0.9, 'floor_epsilon': [1.0, 0.05, 500], 'cliff_alpha': 0.5, 'cliff_gamma': 1.0, 'cliff_epsilon': [0.1, 0.1, 0], 'max_steps': 100, 'seed': 0}
floor exact {'value': 0.102, 'reaches_goal': 0.9767, 'median_moves': 10.12, 'worst_agent_reaches_goal': 0.9767, 'agents_above_95_percent': 1.0, 'best_actions': 1.0, 'believed_start_value': 0.102}
floor sarsa {'value': 0.0967, 'reaches_goal': 0.9953, 'median_moves': 10.86, 'worst_agent_reaches_goal': 0.9023, 'agents_above_95_percent': 0.996, 'best_actions': 0.8823, 'believed_start_value': 0.0564} {'goal_rate_last_200': 0.9878, 'trap_rate_last_200': 0.0122, 'cliff_episode_rate_last_200': 0.0, 'cliff_falls_per_episode_last_200': 0.0, 'mean_steps_last_200': 11.3202, 'mean_return_last_200': 0.5228, 'total_moves_mean': 25909.55}
cliff sarsa {'greedy_goal_rate': 0.82, 'greedy_failures': 90, 'greedy_fall_agents': 0, 'greedy_timeout_agents': 90, 'median_moves': 17.0, 'mean_moves': 32.032, 'mean_cliff_falls': 0.0, 'mean_return': -32.032, 'path_count': 132, 'top_paths': [{'path': '3,0 2,0 1,0 0,0 0,1 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 0,10 0,11 1,11 2,11 3,11', 'agents': 126}, {'path': '3,0 2,0 1,0 0,0 0,1 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 0,10 1,10 1,11 2,11 3,11', 'agents': 49}, {'path': '3,0 2,0 1,0 1,1 0,1 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 0,10 0,11 1,11 2,11 3,11', 'agents': 46}, {'path': '3,0 2,0 1,0 1,1 1,2 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 0,10 0,11 1,11 2,11 3,11', 'agents': 24}, {'path': '3,0 2,0 1,0 0,0 0,1 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 1,9 1,10 1,11 2,11 3,11', 'agents': 17}]} {'goal_rate_last_200': 0.9898, 'trap_rate_last_200': 0.0, 'cliff_episode_rate_last_200': 0.0454, 'cliff_falls_per_episode_last_200': 0.0489, 'mean_steps_last_200': 22.3032, 'mean_return_last_200': -27.1433, 'total_moves_mean': 13024.61}
floor q_learning {'value': 0.0974, 'reaches_goal': 0.9993, 'median_moves': 10.88, 'worst_agent_reaches_goal': 0.975, 'agents_above_95_percent': 1.0, 'best_actions': 0.8249, 'believed_start_value': 0.1028} {'goal_rate_last_200': 0.9906, 'trap_rate_last_200': 0.0094, 'cliff_episode_rate_last_200': 0.0, 'cliff_falls_per_episode_last_200': 0.0, 'mean_steps_last_200': 11.4434, 'mean_return_last_200': 0.5235, 'total_moves_mean': 25398.29}
cliff q_learning {'greedy_goal_rate': 1.0, 'greedy_failures': 0, 'greedy_fall_agents': 0, 'greedy_timeout_agents': 0, 'median_moves': 13.0, 'mean_moves': 13.0, 'mean_cliff_falls': 0.0, 'mean_return': -13.0, 'path_count': 1, 'top_paths': [{'path': '3,0 2,0 2,1 2,2 2,3 2,4 2,5 2,6 2,7 2,8 2,9 2,10 2,11 3,11', 'agents': 500}]} {'goal_rate_last_200': 1.0, 'trap_rate_last_200': 0.0, 'cliff_episode_rate_last_200': 0.2505, 'cliff_falls_per_episode_last_200': 0.3343, 'mean_steps_last_200': 16.9432, 'mean_return_last_200': -50.0418, 'total_moves_mean': 10211.25}
```
exit code: 0

## summarize_results.py
```text
identical: True
floor sarsa {'value': 0.0967, 'reaches_goal': 0.9953, 'median_moves': 10.86, 'worst_agent_reaches_goal': 0.9023, 'agents_above_95_percent': 0.996, 'best_actions': 0.8823, 'believed_start_value': 0.0564} {'goal_rate_last_200': 0.9878, 'trap_rate_last_200': 0.0122, 'cliff_episode_rate_last_200': 0.0, 'cliff_falls_per_episode_last_200': 0.0, 'mean_steps_last_200': 11.3202, 'mean_return_last_200': 0.5228, 'total_moves_mean': 25909.55}
floor q_learning {'value': 0.0974, 'reaches_goal': 0.9993, 'median_moves': 10.88, 'worst_agent_reaches_goal': 0.975, 'agents_above_95_percent': 1.0, 'best_actions': 0.8249, 'believed_start_value': 0.1028} {'goal_rate_last_200': 0.9906, 'trap_rate_last_200': 0.0094, 'cliff_episode_rate_last_200': 0.0, 'cliff_falls_per_episode_last_200': 0.0, 'mean_steps_last_200': 11.4434, 'mean_return_last_200': 0.5235, 'total_moves_mean': 25398.29}
cliff sarsa {'greedy_goal_rate': 0.82, 'greedy_failures': 90, 'greedy_fall_agents': 0, 'greedy_timeout_agents': 90, 'median_moves': 17.0, 'mean_moves': 32.032, 'mean_cliff_falls': 0.0, 'mean_return': -32.032, 'path_count': 132, 'top_paths': [{'path': '3,0 2,0 1,0 0,0 0,1 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 0,10 0,11 1,11 2,11 3,11', 'agents': 126}, {'path': '3,0 2,0 1,0 0,0 0,1 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 0,10 1,10 1,11 2,11 3,11', 'agents': 49}, {'path': '3,0 2,0 1,0 1,1 0,1 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 0,10 0,11 1,11 2,11 3,11', 'agents': 46}, {'path': '3,0 2,0 1,0 1,1 1,2 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 0,10 0,11 1,11 2,11 3,11', 'agents': 24}, {'path': '3,0 2,0 1,0 0,0 0,1 0,2 0,3 0,4 0,5 0,6 0,7 0,8 0,9 1,9 1,10 1,11 2,11 3,11', 'agents': 17}]} {'goal_rate_last_200': 0.9898, 'trap_rate_last_200': 0.0, 'cliff_episode_rate_last_200': 0.0454, 'cliff_falls_per_episode_last_200': 0.0489, 'mean_steps_last_200': 22.3032, 'mean_return_last_200': -27.1433, 'total_moves_mean': 13024.61}
cliff q_learning {'greedy_goal_rate': 1.0, 'greedy_failures': 0, 'greedy_fall_agents': 0, 'greedy_timeout_agents': 0, 'median_moves': 13.0, 'mean_moves': 13.0, 'mean_cliff_falls': 0.0, 'mean_return': -13.0, 'path_count': 1, 'top_paths': [{'path': '3,0 2,0 2,1 2,2 2,3 2,4 2,5 2,6 2,7 2,8 2,9 2,10 2,11 3,11', 'agents': 500}]} {'goal_rate_last_200': 1.0, 'trap_rate_last_200': 0.0, 'cliff_episode_rate_last_200': 0.2505, 'cliff_falls_per_episode_last_200': 0.3343, 'mean_steps_last_200': 16.9432, 'mean_return_last_200': -50.0418, 'total_moves_mean': 10211.25}
```
exit code: 0

