# Windows results, hierarchical clustering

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
test_circles_rows (test_hierarchical.TestBenchmark.test_circles_rows) ... ok
test_cuts (test_hierarchical.TestBenchmark.test_cuts) ... ok
test_moons_rows (test_hierarchical.TestBenchmark.test_moons_rows) ... ok
test_protocol_and_sup03 (test_hierarchical.TestBenchmark.test_protocol_and_sup03) ... ok
test_seed_ari (test_hierarchical.TestBenchmark.test_seed_ari) ... ok
test_seed_cophenetic (test_hierarchical.TestBenchmark.test_seed_cophenetic) ... ok
test_sklearn_agreement (test_hierarchical.TestBenchmark.test_sklearn_agreement) ... ok
test_structure_and_tradeoff (test_hierarchical.TestBenchmark.test_structure_and_tradeoff) ... ok
test_single_moons_fit (test_hierarchical.TestComputation.test_single_moons_fit) ... ok
test_distances (test_hierarchical.TestHand.test_distances) ... ok
test_merges_and_cuts (test_hierarchical.TestHand.test_merges_and_cuts) ... ok

----------------------------------------------------------------------
Ran 11 tests in 0.014s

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
    4.0,
    7.0
  ],
  "distance_matrix": [
    [
      0.0,
      1.0,
      2.0,
      4.0,
      7.0
    ],
    [
      1.0,
      0.0,
      1.0,
      3.0,
      6.0
    ],
    [
      2.0,
      1.0,
      0.0,
      2.0,
      5.0
    ],
    [
      4.0,
      3.0,
      2.0,
      0.0,
      3.0
    ],
    [
      7.0,
      6.0,
      5.0,
      3.0,
      0.0
    ]
  ],
  "upper_distances": [
    1.0,
    2.0,
    4.0,
    7.0,
    1.0,
    3.0,
    6.0,
    2.0,
    5.0,
    3.0
  ],
  "rows": [
    {
      "method": "single",
      "merge_heights": [
        1.0,
        1.0,
        2.0,
        3.0
      ],
      "clusters": [
        [
          0.0,
          1.0,
          2.0,
          4.0
        ],
        [
          7.0
        ]
      ],
      "cut": 2.5,
      "cut_clusters": [
        [
          0.0,
          1.0,
          2.0,
          4.0
        ],
        [
          7.0
        ]
      ],
      "cut_cluster_count": 2
    },
    {
      "method": "complete",
      "merge_heights": [
        1.0,
        2.0,
        3.0,
        7.0
      ],
      "clusters": [
        [
          0.0,
          1.0,
          2.0
        ],
        [
          4.0,
          7.0
        ]
      ],
      "cut": 5.0,
      "cut_clusters": [
        [
          0.0,
          1.0,
          2.0
        ],
        [
          4.0,
          7.0
        ]
      ],
      "cut_cluster_count": 2
    },
    {
      "method": "average",
      "merge_heights": [
        1.0,
        1.5,
        3.0,
        5.25
      ],
      "clusters": [
        [
          0.0,
          1.0,
          2.0,
          4.0
        ],
        [
          7.0
        ]
      ],
      "cut": 4.125,
      "cut_clusters": [
        [
          0.0,
          1.0,
          2.0,
          4.0
        ],
        [
          7.0
        ]
      ],
      "cut_cluster_count": 2
    },
    {
      "method": "ward",
      "merge_heights": [
        1.0,
        1.7321,
        3.0,
        6.9714
      ],
      "clusters": [
        [
          0.0,
          1.0,
          2.0
        ],
        [
          4.0,
          7.0
        ]
      ],
      "cut": 4.9857,
      "cut_clusters": [
        [
          0.0,
          1.0,
          2.0
        ],
        [
          4.0,
          7.0
        ]
      ],
      "cut_cluster_count": 2
    }
  ],
  "rule": "single = minimum pairwise distance; complete = maximum; average = mean of all cross pairs; Ward = minimum increase in within-cluster sum of squares",
  "dendrogram": "rows are merged from the five singleton leaves; the last row joins the two k = 2 clusters; any cut between row 4 and row 5 heights gives two clusters"
}
```
exit code: 0

## experiments.py
```text
=== moons kmeans {'ari': 0.2408, 'silhouette': 0.4887}
  single {'ari': 1.0, 'silhouette': 0.3285, 'cophenetic': 0.4736, 'sizes': [150, 150], 'h2': 0.1406, 'root': 0.3159, 'cut': 0.2283, 'cut_ari': 1.0, 'cut_sizes': [150, 150], 'sklearn_ari': 1.0, 'labels_agree_sklearn': True} seed10 {'mean': 1.0, 'std': 0.0, 'min': 1.0, 'max': 1.0}
  complete {'ari': 0.297, 'silhouette': 0.4379, 'cophenetic': 0.7083, 'sizes': [218, 82], 'h2': 2.1701, 'root': 3.226, 'cut': 2.698, 'cut_ari': 0.297, 'cut_sizes': [218, 82], 'sklearn_ari': 0.297, 'labels_agree_sklearn': True} seed10 {'mean': 0.3822, 'std': 0.1145, 'min': 0.2542, 'max': 0.5968}
  average {'ari': 0.4252, 'silhouette': 0.4451, 'cophenetic': 0.7143, 'sizes': [202, 98], 'h2': 1.2513, 'root': 1.6926, 'cut': 1.4719, 'cut_ari': 0.4252, 'cut_sizes': [202, 98], 'sklearn_ari': 0.4252, 'labels_agree_sklearn': True} seed10 {'mean': 0.3297, 'std': 0.1145, 'min': 0.1416, 'max': 0.4699}
  ward {'ari': 0.2409, 'silhouette': 0.4756, 'cophenetic': 0.7075, 'sizes': [178, 122], 'h2': 9.3108, 'root': 18.6537, 'cut': 13.9823, 'cut_ari': 0.2409, 'cut_sizes': [178, 122], 'sklearn_ari': 0.2409, 'labels_agree_sklearn': True} seed10 {'mean': 0.4427, 'std': 0.1484, 'min': 0.1175, 'max': 0.6282}
=== circles kmeans {'ari': -0.003, 'silhouette': 0.3553}
  single {'ari': 1.0, 'silhouette': 0.1092, 'cophenetic': 0.2786, 'sizes': [150, 150], 'h2': 0.1583, 'root': 0.277, 'cut': 0.2176, 'cut_ari': 1.0, 'cut_sizes': [150, 150], 'sklearn_ari': 1.0, 'labels_agree_sklearn': True} seed10 {'mean': 1.0, 'std': 0.0, 'min': 1.0, 'max': 1.0}
  complete {'ari': -0.0026, 'silhouette': 0.3442, 'cophenetic': 0.6286, 'sizes': [160, 140], 'h2': 2.1177, 'root': 2.2076, 'cut': 2.1627, 'cut_ari': -0.0026, 'cut_sizes': [160, 140], 'sklearn_ari': -0.0026, 'labels_agree_sklearn': True} seed10 {'mean': 0.0005, 'std': 0.0033, 'min': -0.0029, 'max': 0.0083}
  average {'ari': 0.0097, 'silhouette': 0.3259, 'cophenetic': 0.6443, 'sizes': [185, 115], 'h2': 1.1399, 'root': 1.2333, 'cut': 1.1866, 'cut_ari': 0.0097, 'cut_sizes': [185, 115], 'sklearn_ari': 0.0097, 'labels_agree_sklearn': True} seed10 {'mean': 0.0001, 'std': 0.0041, 'min': -0.0033, 'max': 0.0097}
  ward {'ari': 0.0082, 'silhouette': 0.3327, 'cophenetic': 0.6179, 'sizes': [176, 124], 'h2': 8.9764, 'root': 11.4398, 'cut': 10.2081, 'cut_ari': 0.0082, 'cut_sizes': [176, 124], 'sklearn_ari': 0.0082, 'labels_agree_sklearn': True} seed10 {'mean': 0.0026, 'std': 0.0061, 'min': -0.0018, 'max': 0.0182}
wrote hier.json
```
exit code: 0

