"""One pipeline for numbers, a city and gaps, trained, saved, loaded and used for one new customer."""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from what_matters import customers

numbers = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
words = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
prepare = make_column_transformer((numbers, ["age", "income", "visits"]), (words, ["city"]))
model = make_pipeline(prepare, LogisticRegression())

table, cancelled = customers(1000, seed=0)
model.fit(table, cancelled)
print(table.head(3).to_string(index=False))
print("columns before and after:", table.shape[1], prepare.fit(table).transform(table).shape[1])

file = Path(tempfile.mkdtemp()) / "cancel-model.joblib"
joblib.dump(model, file)
new = pd.DataFrame({"age": [np.nan], "income": [np.nan], "visits": [2.0], "city": ["Atlantis"]})
print("chance of cancelling:", joblib.load(file).predict_proba(new)[0, 1].round(3))
