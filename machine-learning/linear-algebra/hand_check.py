"""Hand arithmetic: projection, a 2x2 matrix product and a three-point least-squares fit."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    u = [3, 4]
    v = [4, 0]
    dot = sum(a * b for a, b in zip(u, v))
    norm_u = 5.0
    norm_v = 4.0
    cosine = dot / (norm_u * norm_v)
    projection = [dot / sum(b * b for b in v) * b for b in v]
    residual = [a - b for a, b in zip(u, projection)]
    residual_dot_v = sum(a * b for a, b in zip(residual, v))

    a_matrix = [[1, 2], [3, 4]]
    b_matrix = [[5, 6], [7, 8]]
    product = [
        [sum(a_matrix[i][k] * b_matrix[k][j] for k in range(2)) for j in range(2)]
        for i in range(2)
    ]
    product_t = [list(row) for row in zip(*product)]
    bt_at = [
        [sum(b_matrix[k][i] * a_matrix[j][k] for k in range(2)) for j in range(2)]
        for i in range(2)
    ]

    xs = [1.0, 2.0, 3.0]
    ys = [2.0, 3.0, 5.0]
    n = len(xs)
    sx = sum(xs)
    sy = sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    det = n * sxx - sx * sx
    intercept = (sy * sxx - sx * sxy) / det
    slope = (n * sxy - sx * sy) / det
    predictions = [intercept + slope * x for x in xs]
    errors = [y - prediction for y, prediction in zip(ys, predictions)]
    sse = sum(error * error for error in errors)
    x_dot_error = sum(x * error for x, error in zip(xs, errors))
    sum_error = sum(errors)

    print("dot", dot, "cosine", cosine, "projection", projection, "residual", residual, "residual_dot_v", residual_dot_v)
    print("product", product, "transpose check", product_t == bt_at)
    print("normal equations", n * intercept + sx * slope, sy, sx * intercept + sxx * slope, sxy)
    print("normal matrix", [[n, sx], [sx, sxx]], "inverse determinant", det)
    print("intercept", intercept, "slope", slope)
    print("predictions", predictions)
    print("errors", errors, "sse", sse, "sum_error", sum_error, "x_dot_error", x_dot_error)

    payload = {
        "dot": dot,
        "cosine": cosine,
        "projection": projection,
        "residual": residual,
        "residual_dot_v": residual_dot_v,
        "product": product,
        "transpose_identity": product_t == bt_at,
        "normal_matrix": [[n, sx], [sx, sxx]],
        "intercept": intercept,
        "slope": slope,
        "predictions": predictions,
        "errors": errors,
        "sse": sse,
        "sum_error": sum_error,
        "x_dot_error": x_dot_error,
        "slope_fraction": str(Fraction(slope).limit_denominator(10)),
        "intercept_fraction": str(Fraction(intercept).limit_denominator(10)),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("rounded", {"intercept": round(intercept, 4), "slope": slope, "predictions": [round(value, 4) for value in predictions], "errors": [round(value, 4) for value in errors], "sse": round(sse, 4)})
    print("wrote hand.json")


if __name__ == "__main__":
    main()
