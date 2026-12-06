# Convolutional Neural Networks

Companion code for [Convolutional Neural Networks](https://www.mycplus.com/computer-science/ai/convolutional-neural-network/) on MYCPLUS. A convolution worked by hand, in NumPy, PyTorch and C++, then a small CNN trained on 8x8 digits and compared with dense baselines.

| File | What it is |
| --- | --- |
| `conv.py` | The 5x5 image, the 3x3 vertical-edge kernel, the NumPy loop and the PyTorch check; writes the C++ input file |
| `train.py` | The CNN, the dense baselines, the parameter counts, the one-pixel shift experiment, shift augmentation and the reduced-training tables |
| `cpp/conv.cpp` | A C++17 valid convolution, reading the image and kernel from a text file |
| `tests/` | 12 tests for the hand output, the PyTorch agreement, output sizes, edge detection, parameter counts, filter shapes, reproducibility, shifting, the loss fall and CNN accuracy |
| `results/` | Captured output and JSON from Windows 11 and Ubuntu 24.04.5 |

## Data

scikit-learn's handwritten digits: 1,797 images of 8x8, split into 1,257 training and 540 test images. No download is required.

## Run

```sh
python -m pip install -r requirements.txt
python conv.py
python train.py
python -m unittest discover -s tests -v
g++ -O2 -std=c++17 -o conv cpp/conv.cpp && ./conv cpp/conv_params.txt
```

## What the build checks

- Runs on Python 3.12, 3.13 and 3.14, on Linux and Windows, with PyTorch 2.15.0 and the pinned libraries.
- `ruff check` is clean.
- The 12 tests pass.
- The experiment prints its output and the JSON is checked against bounds: parameter counts, clean accuracy for all three models, the CNN's smaller shift drop and the augmented results.
- The C++ convolution is diffed against a committed expected output on Linux, and the program's arithmetic is integer, so that check is exact.
