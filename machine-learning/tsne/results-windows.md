# Windows results, t-SNE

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
test_distortion (test_tsne.TestBenchmark.test_distortion) ... ok
test_geometry (test_tsne.TestBenchmark.test_geometry) ... ok
test_label_metrics (test_tsne.TestBenchmark.test_label_metrics) ... ok
test_perplexity_rows (test_tsne.TestBenchmark.test_perplexity_rows) ... ok
test_protocol_and_sup04 (test_tsne.TestBenchmark.test_protocol_and_sup04) ... ok
test_seed_stability (test_tsne.TestBenchmark.test_seed_stability) ... ok
test_synthetic_sizes_and_scatter (test_tsne.TestBenchmark.test_synthetic_sizes_and_scatter) ... ok
test_knn_uses_labels (test_tsne.TestComputation.test_knn_uses_labels) ... ok
test_seed0_fit (test_tsne.TestComputation.test_seed0_fit) ... ok
test_perplexity_rows (test_tsne.TestHand.test_perplexity_rows) ... ok

----------------------------------------------------------------------
Ran 10 tests in 3.306s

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
  "distances": [
    1.0,
    1.0,
    3.0
  ],
  "formula": "p_j = exp(-d_j^2 / (2 sigma^2)) / sum_k exp(-d_k^2 / (2 sigma^2)); perplexity = 2 ** (-sum p log2 p)",
  "rows": [
    {
      "sigma": 0.5,
      "weights": [
        0.1353,
        0.1353,
        0.0
      ],
      "p": [
        0.5,
        0.5,
        0.0
      ],
      "entropy_bits": 1.0,
      "perplexity": 2.0
    },
    {
      "sigma": 1.0,
      "weights": [
        0.6065,
        0.6065,
        0.0111
      ],
      "p": [
        0.4955,
        0.4955,
        0.0091
      ],
      "entropy_bits": 1.0655,
      "perplexity": 2.0929
    },
    {
      "sigma": 2.0,
      "weights": [
        0.8825,
        0.8825,
        0.3247
      ],
      "p": [
        0.4223,
        0.4223,
        0.1554
      ],
      "entropy_bits": 1.4677,
      "perplexity": 2.7659
    }
  ],
  "perplexity_30": {
    "value": 30,
    "note": "target in the digits experiment; a point needs an effective neighbourhood of 30, far larger than three points"
  },
  "trust_hand": {
    "value": 0.75,
    "source": "SUP04 six-point hand check: sum of excess ranks 6, denominator 48"
  }
}
```
exit code: 0

## experiments.py
```text
perp 5 {'mean': 0.991, 'std': 0.0, 'min': 0.991, 'max': 0.991} {'mean': 0.9831, 'std': 0.0, 'min': 0.9831, 'max': 0.9831} {'mean': 0.9438, 'std': 0.0, 'min': 0.9438, 'max': 0.9438} {'mean': 0.9872, 'std': 0.0, 'min': 0.9872, 'max': 0.9872} {'mean': 0.9889, 'std': 0.0, 'min': 0.9889, 'max': 0.9889}
perp 10 {'mean': 0.9927, 'std': 0.0, 'min': 0.9927, 'max': 0.9927} {'mean': 0.9852, 'std': 0.0, 'min': 0.9852, 'max': 0.9852} {'mean': 0.9055, 'std': 0.0, 'min': 0.9055, 'max': 0.9055} {'mean': 0.9894, 'std': 0.0, 'min': 0.9894, 'max': 0.9894} {'mean': 0.99, 'std': 0.0, 'min': 0.99, 'max': 0.99}
perp 15 {'mean': 0.9923, 'std': 0.0, 'min': 0.9923, 'max': 0.9923} {'mean': 0.9862, 'std': 0.0, 'min': 0.9862, 'max': 0.9862} {'mean': 0.8555, 'std': 0.0, 'min': 0.8555, 'max': 0.8555} {'mean': 0.9905, 'std': 0.0, 'min': 0.9905, 'max': 0.9905} {'mean': 0.9911, 'std': 0.0, 'min': 0.9911, 'max': 0.9911}
perp 20 {'mean': 0.9929, 'std': 0.0, 'min': 0.9929, 'max': 0.9929} {'mean': 0.9871, 'std': 0.0, 'min': 0.9871, 'max': 0.9871} {'mean': 0.8188, 'std': 0.0, 'min': 0.8188, 'max': 0.8188} {'mean': 0.99, 'std': 0.0, 'min': 0.99, 'max': 0.99} {'mean': 0.9917, 'std': 0.0, 'min': 0.9917, 'max': 0.9917}
perp 30 {'mean': 0.9926, 'std': 0.0, 'min': 0.9926, 'max': 0.9926} {'mean': 0.9875, 'std': 0.0, 'min': 0.9875, 'max': 0.9875} {'mean': 0.7536, 'std': 0.0, 'min': 0.7536, 'max': 0.7536} {'mean': 0.9878, 'std': 0.0, 'min': 0.9878, 'max': 0.9878} {'mean': 0.9889, 'std': 0.0, 'min': 0.9889, 'max': 0.9889}
perp 40 {'mean': 0.9923, 'std': 0.0, 'min': 0.9923, 'max': 0.9923} {'mean': 0.9876, 'std': 0.0, 'min': 0.9876, 'max': 0.9876} {'mean': 0.709, 'std': 0.0, 'min': 0.709, 'max': 0.709} {'mean': 0.9866, 'std': 0.0, 'min': 0.9866, 'max': 0.9866} {'mean': 0.9878, 'std': 0.0, 'min': 0.9878, 'max': 0.9878}
perp 50 {'mean': 0.992, 'std': 0.0, 'min': 0.992, 'max': 0.992} {'mean': 0.9878, 'std': 0.0, 'min': 0.9878, 'max': 0.9878} {'mean': 0.6788, 'std': 0.0, 'min': 0.6788, 'max': 0.6788} {'mean': 0.9855, 'std': 0.0, 'min': 0.9855, 'max': 0.9855} {'mean': 0.9878, 'std': 0.0, 'min': 0.9878, 'max': 0.9878}
scores {'tsne': {'trust': 0.9926, 'continuity': 0.9875, 'one_nn': 0.9878, 'five_nn': 0.9889, 'silhouette': 0.5546}, 'pca2': {'trust': 0.83, 'continuity': 0.9505, 'one_nn': 0.5871, 'five_nn': 0.6349, 'silhouette': 0.1051}, 'raw': {'one_nn': 0.9883, 'five_nn': 0.9878, 'silhouette': 0.1629}}
seed stability 0.0 [{'seed': 0, 'trust': 0.9926, 'continuity': 0.9875}, {'seed': 1, 'trust': 0.9926, 'continuity': 0.9875}]
random [{'seed': 0, 'trust': 0.9933, 'continuity': 0.9871}, {'seed': 1, 'trust': 0.9922, 'continuity': 0.987}, {'seed': 2, 'trust': 0.9933, 'continuity': 0.9871}]
geometry 10.58 1.05 0.6768 0.2848 0.6
distances {'global_spearman': 0.508, 'global_spearman_pca2': 0.5824, 'centroid_spearman': 0.8172, 'centroid_spearman_pca2': 0.8138, 'largest64': {'a': 6, 'b': 7, 'd64': 43.51, 'd2': 68.7, 'd_pca2': 31.91, 'rank64': 0, 'rank2': 7}, 'farthest2': {'a': 0, 'b': 7, 'd64': 41.77, 'd2': 96.92, 'd_pca2': 37.0, 'rank64': 4, 'rank2': 0}}
synthetic [{'cluster': 0, 'n': 300, 'orig_spread': 3.06, 'spread2': 8.97, 'area2': 845.8}, {'cluster': 1, 'n': 120, 'orig_spread': 3.08, 'spread2': 4.76, 'area2': 157.8}, {'cluster': 2, 'n': 50, 'orig_spread': 6.14, 'spread2': 5.54, 'area2': 625.7}]
```
exit code: 0

