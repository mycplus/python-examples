# Autoencoders

Companion code for [Autoencoders](https://www.mycplus.com/computer-science/ai/autoencoders/) on MYCPLUS. Linear and nonlinear autoencoders on 8x8 digits, compared with PCA, plus a denoising autoencoder.

| File | What it is |
| --- | --- |
| `autoencoder.py` | The data split, the linear and nonlinear models, training, the PCA baseline and the noise helper |
| `experiments.py` | Reconstruction by latent size at 600 steps, a 6,000-step run at latents 8 and 32, the denoiser, the latent codes and the reconstruction grid |
| `tests/` | 8 tests for the split, pixel range, output shapes, training progress, PCA, noise and the denoiser shape |
| `results/` | Ubuntu 24.04.5 run of the current script (`experiments-ubuntu.txt`, `autoencoders-ubuntu.json`, `python-ubuntu.txt`), an earlier Windows 11 run without the 6,000-step rows (`experiments.txt`, `autoencoders-windows.json`), and the CI runs (`ci-runner.txt`) |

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
- The JSON is checked against bounds: at latent 2 the nonlinear model beats the linear one, at latent 8 the nonlinear model beats PCA, at latent 32 PCA beats the nonlinear model, and the denoiser improves on the noisy baseline. With 6,000 steps the linear model comes within 5 percent of PCA at latents 8 and 32, and the nonlinear model at latent 32 at least halves its 600-step error.
- The numbers are checked with tolerances. The linear and PCA columns match across builds; the nonlinear column differs in the sixth decimal between Linux and Windows.
