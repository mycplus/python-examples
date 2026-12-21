# Windows results, PCA

## Environment
```text
Windows-11-10.0.26300-SP0
3.14.6 (tags/v3.14.6:c63aec6, Jun 10 2026, 10:26:10) [MSC v.1944 64 bit (AMD64)]
numpy 2.5.5 scikit-learn 1.9.1
Intel64 Family 6 Model 158 Stepping 10, GenuineIntel
```
exit code: 0

## Unit tests
```text
test_covariance_matches_svd (test_pca.TestDigits.test_covariance_matches_svd) ... ok
test_cumulative_evr (test_pca.TestDigits.test_cumulative_evr) ... ok
test_eigenimages (test_pca.TestDigits.test_eigenimages) ... ok
test_evr_sums_to_one (test_pca.TestDigits.test_evr_sums_to_one) ... ok
test_mse_identity (test_pca.TestDigits.test_mse_identity) ... ok
test_mse_values (test_pca.TestDigits.test_mse_values) ... ok
test_shape_and_baseline (test_pca.TestDigits.test_shape_and_baseline) ... ok
test_thresholds (test_pca.TestDigits.test_thresholds) ... ok
test_covariance_and_eigenvalues (test_pca.TestHand.test_covariance_and_eigenvalues) ... ok
test_hand_mse (test_pca.TestHand.test_hand_mse) ... ok
test_svd_matches_eigen (test_pca.TestHand.test_svd_matches_eigen) ... ok

----------------------------------------------------------------------
Ran 11 tests in 0.094s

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
covariance [[1.25, 0.0], [0.0, 0.25]]
eigenvalues [1.25, 0.25] EVR [0.8333, 0.1667]
singular values [2.2361, 1.0] eigenvalues from SVD [1.25, 0.25]
max eigenvalue diff 0.0 min component alignment 1.0
MSE one component: PCA 0.125 eig 0.125 svd 0.125
PCA EVR [0.8333, 0.1667]
```
exit code: 0

## experiments.py
```text
rows, features 1797 64 total variance 1201.4787 mean variance 18.7731
max eigenvalue diff 0.0 min leading alignment 1.0
max EVR diff covariance vs sklearn 0.0 max reconstruction diff 0.0
k for thresholds {'0.8': 13, '0.9': 21, '0.95': 29, '0.99': 41}
k 1 EVR 0.1489 MSE 15.9777 MSE from EVR 15.9777
k 2 EVR 0.2851 MSE 13.421 MSE from EVR 13.421
k 5 EVR 0.545 MSE 8.5424 MSE from EVR 8.5424
k 10 EVR 0.7382 MSE 4.9143 MSE from EVR 4.9143
k 20 EVR 0.8943 MSE 1.9843 MSE from EVR 1.9843
k 30 EVR 0.9591 MSE 0.7681 MSE from EVR 0.7681
k 40 EVR 0.9882 MSE 0.2215 MSE from EVR 0.2215
k 50 EVR 0.9995 MSE 0.0085 MSE from EVR 0.0085
k 64 EVR 1.0 MSE 0.0 MSE from EVR 0.0
first eight EVR [0.1489, 0.1362, 0.1179, 0.0841, 0.0578, 0.0492, 0.0432, 0.0366]
wrote pca.json
```
exit code: 0

