"""Build a deliberately messy CSV for the pandas article.

Source data is the breast cancer table bundled with scikit-learn. The mess is
synthetic and reproducible: a high-cardinality site column with inconsistent
casing, a numeric column stored as text with question marks for missing values,
and a handful of duplicated rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

SEED = 7
SITES = 90
DUPLICATES = 5
MISSING_SHARE = 0.04
DATA = Path(__file__).resolve().parent / "data"
COLUMNS = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean concave points",
]


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    bunch = load_breast_cancer(as_frame=True)
    frame = bunch.data[COLUMNS].copy()
    frame.insert(0, "record_id", np.arange(1000, 1000 + len(frame)))
    frame["target"] = bunch.target.to_numpy()

    names = np.array([f"site_{index:03d}" for index in range(SITES)])
    site = rng.choice(names, size=len(frame)).astype(str)
    upper = rng.random(len(frame)) < 0.15
    capital = (rng.random(len(frame)) < 0.15) & ~upper
    site[upper] = np.char.upper(site[upper])
    site[capital] = np.char.capitalize(site[capital])
    frame["site"] = site

    frame["mean texture"] = frame["mean texture"].round(2).astype(str)
    missing = rng.random(len(frame)) < MISSING_SHARE
    frame.loc[missing, "mean texture"] = "?"

    duplicates = frame.sample(DUPLICATES, random_state=SEED)
    return pd.concat([frame, duplicates], ignore_index=True)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    frame = build()
    out = DATA / "clinical_sites.csv"
    frame.to_csv(out, index=False)
    folded = frame["site"].str.strip().str.lower()
    print(f"rows {len(frame)}, columns {frame.shape[1]}")
    print(f"site values {frame['site'].nunique()} as written, {folded.nunique()} after case folding")
    print(f"rows per site after folding {len(frame) / folded.nunique():.1f}")
    print(f"question marks {int((frame['mean texture'] == '?').sum())}, "
          f"duplicated rows {int(frame.duplicated().sum())}")
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
