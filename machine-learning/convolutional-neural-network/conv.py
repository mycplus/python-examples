"""A convolution by hand, in NumPy, and in PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

RESULTS = Path(__file__).resolve().parent / "results"
CPP = Path(__file__).resolve().parent.parent / "cpp"

IMAGE = np.array(
    [
        [1, 2, 3, 0, 1],
        [0, 1, 2, 3, 1],
        [2, 1, 0, 1, 2],
        [1, 0, 2, 1, 0],
        [0, 1, 1, 2, 1],
    ],
    dtype=np.float64,
)
KERNEL = np.array(
    [
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1],
    ],
    dtype=np.float64,
)


def conv2d_valid(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if kernel.shape[0] > image.shape[0] or kernel.shape[1] > image.shape[1]:
        raise ValueError("kernel is larger than the image")
    out_rows = image.shape[0] - kernel.shape[0] + 1
    out_cols = image.shape[1] - kernel.shape[1] + 1
    output = np.zeros((out_rows, out_cols))
    for row in range(out_rows):
        for col in range(out_cols):
            window = image[row:row + kernel.shape[0], col:col + kernel.shape[1]]
            output[row, col] = np.sum(window * kernel)
    return output


def conv2d_torch(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    tensor = torch.tensor(image, dtype=torch.float64).reshape(1, 1, *image.shape)
    weight = torch.tensor(kernel, dtype=torch.float64).reshape(1, 1, *kernel.shape)
    with torch.no_grad():
        return torch.nn.functional.conv2d(tensor, weight).numpy()[0, 0]


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    numpy_output = conv2d_valid(IMAGE, KERNEL)
    torch_output = conv2d_torch(IMAGE, KERNEL)
    print("image")
    print(IMAGE.astype(int))
    print("kernel")
    print(KERNEL.astype(int))
    print("numpy")
    print(numpy_output.astype(int))
    print(f"torch max difference {float(np.max(np.abs(numpy_output - torch_output))):.3e}")

    payload = {
        "image": IMAGE.tolist(),
        "kernel": KERNEL.tolist(),
        "output": numpy_output.tolist(),
        "torch_difference": float(np.max(np.abs(numpy_output - torch_output))),
        "shape": list(numpy_output.shape),
    }
    (RESULTS / "conv.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    CPP.mkdir(parents=True, exist_ok=True)
    lines = ["5 5 3 3", *[str(int(value)) for value in IMAGE.ravel()], *[str(int(value)) for value in KERNEL.ravel()]]
    (CPP / "conv_params.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote conv.json and cpp/conv_params.txt")


if __name__ == "__main__":
    main()
