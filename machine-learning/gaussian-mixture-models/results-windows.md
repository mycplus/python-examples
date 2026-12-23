# Windows results, Gaussian mixture models

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
numpy 2.5.5 scikit-learn 1.9.1 scipy 1.17.1
Intel64 Family 6 Model 158 Stepping 10, GenuineIntel
```
exit code: 0

## Unit tests
```text
test_bic_identity_and_scatter (test_gmm.TestBenchmark.test_bic_identity_and_scatter) ... ok
test_components (test_gmm.TestBenchmark.test_components) ... ok
test_perfect_assignments (test_gmm.TestBenchmark.test_perfect_assignments) ... ok
test_protocol_and_sup03_bic (test_gmm.TestBenchmark.test_protocol_and_sup03_bic) ... ok
test_seeds (test_gmm.TestBenchmark.test_seeds) ... ok
test_variable_assignments (test_gmm.TestBenchmark.test_variable_assignments) ... ok
test_variable_bic (test_gmm.TestBenchmark.test_variable_bic) ... ok
test_variable_fit (test_gmm.TestComputation.test_variable_fit) ... ok
test_densities (test_gmm.TestHand.test_densities) ... ok
test_em_step (test_gmm.TestHand.test_em_step) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.128s

OK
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
  "points": [
    0.0,
    1.0,
    2.0,
    5.0
  ],
  "initial": {
    "weights": [
      0.6,
      0.4
    ],
    "means": [
      0.5,
      4.5
    ],
    "variances": [
      1.0,
      1.0
    ]
  },
  "weighted_densities": [
    [
      0.211239,
      6e-06
    ],
    [
      0.211239,
      0.000349
    ],
    [
      0.077711,
      0.007011
    ],
    [
      1e-05,
      0.140826
    ]
  ],
  "responsibilities": [
    [
      1.0,
      0.0
    ],
    [
      0.9984,
      0.0016
    ],
    [
      0.9172,
      0.0828
    ],
    [
      0.0001,
      0.9999
    ]
  ],
  "nk": [
    2.9156,
    1.0844
  ],
  "updated": {
    "weights": [
      0.7289,
      0.2711
    ],
    "means": [
      0.9717,
      4.7648
    ],
    "variances": [
      0.6571,
      0.6566
    ]
  },
  "loglik_before": -7.5364,
  "loglik_after": -6.6527,
  "loglik_gain": 0.8836,
  "formulas": {
    "E": "r_ik = pi_k N(x_i | mu_k, var_k) / sum_l pi_l N(x_i | mu_l, var_l)",
    "M": "pi_k = sum_i r_ik / n; mu_k = sum_i r_ik x_i / sum_i r_ik; var_k = sum_i r_ik (x_i - mu_k)^2 / sum_i r_ik"
  }
}
```
exit code: 0

## experiments.py
```text
=== sup03 best 3 gmm 1.0 km 1.0
  table [(1, 2548.6, 0.0), (2, 2406.6, 0.5698), (3, 2185.8, 1.0), (4, 2209.4, 0.8699), (5, 2239.3, 0.8363), (6, 2268.4, 0.6861)]
  assignment {'hard_sizes': [100, 100, 100], 'kmeans_sizes': [100, 100, 100], 'soft_expected_sizes': [100.0, 100.0, 100.0], 'uncertain_090': 0, 'uncertain_095': 0, 'mean_max_prob': 1.0, 'min_max_prob': 0.9997, 'hard_kmeans_agreement': 300, 'disagree_count': 0, 'disagree_max_probs': [], 'disagree_hard': [], 'disagree_kmeans': [], 'worst_point': [-2.127, 0.485], 'worst_responsibilities': [0.0, 0.0003, 0.9997], 'worst_hard': 2, 'worst_kmeans': 2}
  weights [0.3333, 0.3333, 0.3333] means [[5.91, -0.083], [-6.001, 0.114], [-0.114, -0.09]]
  seeds {'bic': {'mean': 2185.8, 'std': 0.0, 'min': 2185.8, 'max': 2185.8}, 'gmm_ari': {'mean': 1.0, 'std': 0.0, 'min': 1.0, 'max': 1.0}, 'kmeans_ari': {'mean': 1.0, 'std': 0.0, 'min': 1.0, 'max': 1.0}, 'uncertain': {'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}} [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
=== variable best 3 gmm 0.876 km 0.8148
  table [(1, 2132.8, 0.0), (2, 1993.7, 0.5508), (3, 1895.8, 0.876), (4, 1926.8, 0.7734), (5, 1948.6, 0.6368), (6, 1980.6, 0.6632)]
  assignment {'hard_sizes': [104, 107, 89], 'kmeans_sizes': [109, 111, 80], 'soft_expected_sizes': [102.89, 103.91, 93.2], 'uncertain_090': 24, 'uncertain_095': 36, 'mean_max_prob': 0.9731, 'min_max_prob': 0.5076, 'hard_kmeans_agreement': 291, 'disagree_count': 9, 'disagree_max_probs': [0.994, 0.999, 0.664, 0.999, 0.692, 0.508, 0.643, 0.989, 0.963], 'disagree_hard': [2, 2, 2, 2, 2, 2, 2, 2, 2], 'disagree_kmeans': [1, 1, 1, 0, 0, 1, 0, 0, 0], 'worst_point': [-1.865, -0.727], 'worst_responsibilities': [0.0, 0.4924, 0.5076], 'worst_hard': 2, 'worst_kmeans': 1}
  weights [0.3439, 0.348, 0.3081] means [[2.927, -0.055], [-2.974, 0.068], [-0.155, -0.141]]
  seeds {'bic': {'mean': 1895.8, 'std': 0.0, 'min': 1895.8, 'max': 1895.8}, 'gmm_ari': {'mean': 0.876, 'std': 0.0, 'min': 0.876, 'max': 0.876}, 'kmeans_ari': {'mean': 0.8207, 'std': 0.0039, 'min': 0.8148, 'max': 0.8233}, 'uncertain': {'mean': 24.0, 'std': 0.0, 'min': 24.0, 'max': 24.0}} [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
wrote gmm.json
```
exit code: 0

