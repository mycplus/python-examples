# Autoencoders

Companion code for [Autoencoders](https://www.mycplus.com/computer-science/ai/autoencoders/) on MYCPLUS. Linear and nonlinear autoencoders on 8x8 digits, compared with PCA, plus a denoising autoencoder.

| File | What it is |
| --- | --- |
| `autoencoder.py` | The data split, the linear and nonlinear models, training, the PCA baseline and the noise helper |
| `experiments.py` | Reconstruction by latent size, the denoiser, the latent codes and the reconstruction grid |
| `tests/` | 8 tests for the split, pixel range, output shapes, training progress, PCA, noise and the denoiser shape |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

scikit-learn's 8x8 digits: 1,797 images, split into 1,257 training and 540 test images, scaled to [0, 1].

## Run

```sh
python -m pip install -r requirements.txt
python experiments.py
python -m unittest discover -s tests -v
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0, NumPy 2.5.5 and scikit-learn 1.9.1.
- `ruff check` is clean.
- The 8 tests pass.
- The JSON is checked against bounds: at latent 2 the nonlinear model beats the linear one, at latent 8 the nonlinear model beats PCA, at latent 32 PCA beats the nonlinear model, and the denoiser improves on the noisy baseline.
- The numbers are checked with tolerances; the table reproduced exactly across builds.
