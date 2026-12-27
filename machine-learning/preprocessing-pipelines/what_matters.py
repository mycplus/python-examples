"""Which preprocessing step matters for which model? Measured on customers whose true behaviour is known.

The table is generated: some customers cancel their contract. Age, income and visits have an effect, every
city has its own, and people who keep their income to themselves cancel more often.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import SVC

import preprocess_lab as lab

NUMBERS, CITY = ["age", "income", "visits"], ["city"]
CITIES = [f"city {i:02d}" for i in range(30)]
CITY_EFFECT = np.random.default_rng(7).normal(0, 1.0, len(CITIES))
TRAIN, TEST, RUNS = 1000, 5000, 20

MODELS = {
    "k-nearest neighbours": lambda: KNeighborsClassifier(25),
    "support vector machine": lambda: SVC(),
    "logistic regression": lambda: LogisticRegression(max_iter=2000),
    "random forest": lambda: RandomForestClassifier(200, min_samples_leaf=5, random_state=0, n_jobs=2),
    "gradient boosting": lambda: HistGradientBoostingClassifier(random_state=0),
}


def customers(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n).astype(float)
    income = np.exp(rng.normal(10.5, 0.6, n)).round(-2)
    visits = rng.poisson(6, n).astype(float)
    city = rng.integers(0, len(CITIES), n)
    silent = rng.random(n) < 0.25
    signal = -0.045 * (age - 48) - 0.9 * (np.log(income) - 10.5) - 0.25 * (visits - 6) + CITY_EFFECT[city] + 1.2 * silent - 0.8
    cancelled = (rng.random(n) < 1 / (1 + np.exp(-signal))).astype(int)
    table = pd.DataFrame({"age": age, "income": np.where(silent, np.nan, income), "visits": visits, "city": np.array(CITIES, dtype=object)[city]})
    return table, cancelled


def numbers(scale: bool = True, flag: bool = True):
    steps = [SimpleImputer(strategy="median", add_indicator=flag)]
    return make_pipeline(*steps, StandardScaler()) if scale else make_pipeline(*steps)


def cities(kind: str):
    return {
        "one-hot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        "numbered": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        "target": TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0)),
        "left out": "drop",
    }[kind]


def pipeline(model: str, scale: bool = True, flag: bool = True, city: str = "one-hot"):
    encoder = cities(city)
    if city in ("numbered", "target") and scale:
        encoder = make_pipeline(encoder, StandardScaler())
    return make_pipeline(ColumnTransformer([("numbers", numbers(scale, flag), NUMBERS), ("city", encoder, CITY)]), MODELS[model]())


def score(model, x: pd.DataFrame, y: np.ndarray) -> float:
    values = model.decision_function(x) if hasattr(model, "decision_function") else model.predict_proba(x)[:, 1]
    return float(roc_auc_score(y, values))


def compare(settings: dict[str, dict]) -> dict[str, dict[str, float]]:
    out = {}
    for model in MODELS:
        values: dict[str, list[float]] = {name: [] for name in settings}
        for run in range(RUNS):
            (x, y), (x_new, y_new) = customers(TRAIN, run), customers(TEST, 10_000 + run)
            for name, options in settings.items():
                values[name].append(score(pipeline(model, **options).fit(x, y), x_new, y_new))
        out[model] = {name: round(float(np.mean(v)), 4) for name, v in values.items()}
        print(model, out[model], flush=True)
    return out


def leaks() -> dict[str, dict[str, float]]:
    """Cross-validation scores with the step inside the pipeline and with the step fitted on the whole table first."""
    out: dict[str, list[tuple[float, float]]] = {"scaling and medians": [], "average per postcode": []}
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    for run in range(RUNS):
        x, y = customers(TRAIN, run)
        model = pipeline("k-nearest neighbours", city="left out")
        inside = cross_val_score(model, x, y, cv=folds, scoring="roc_auc").mean()
        ready = numbers().fit_transform(x[NUMBERS])
        outside = cross_val_score(KNeighborsClassifier(25), ready, y, cv=folds, scoring="roc_auc").mean()
        out["scaling and medians"].append((inside, outside))
        rng = np.random.default_rng(20_000 + run)  # another stream than the customers
        postcode = pd.DataFrame({"postcode": rng.integers(0, 300, TRAIN).astype(str)})  # pure chance, no effect at all
        inside = cross_val_score(make_pipeline(TargetEncoder(cv=StratifiedKFold(5, shuffle=True, random_state=0)), LogisticRegression()), postcode, y, cv=folds, scoring="roc_auc").mean()
        average = postcode["postcode"].map(pd.Series(y).groupby(postcode["postcode"]).mean()).to_frame()
        outside = cross_val_score(LogisticRegression(), average, y, cv=folds, scoring="roc_auc").mean()
        out["average per postcode"].append((inside, outside))
    return {name: {"inside the pipeline": round(float(np.mean([v[0] for v in pairs])), 4), "on the whole table": round(float(np.mean([v[1] for v in pairs])), 4)} for name, pairs in out.items()}


def refitted_scaler() -> dict[str, float]:
    """New customers scaled with the stored values, and with a scaler fitted again on the new customers."""
    kept, refitted = [], []
    for run in range(RUNS):
        (x, y), (x_new, y_new) = customers(TRAIN, run), customers(TEST, 10_000 + run)
        prepare = numbers().fit(x[NUMBERS])
        model = LogisticRegression().fit(prepare.transform(x[NUMBERS]), y)
        older = x_new["age"].to_numpy() >= 60
        kept.append((model.predict_proba(prepare.transform(x_new.loc[older, NUMBERS]))[:, 1].mean(), y_new[older].mean()))
        refitted.append(model.predict_proba(numbers().fit_transform(x_new.loc[older, NUMBERS]))[:, 1].mean())
    one = customers(1, 1)[0]
    alone = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(one[["age", "visits"]])
    return {
        "customers over 60 who cancel": round(float(np.mean([k[1] for k in kept])), 4),
        "predicted with the stored scaler": round(float(np.mean([k[0] for k in kept])), 4),
        "predicted with a new scaler": round(float(np.mean(refitted)), 4),
        "one customer scaled alone": alone[0].tolist(),
    }


def neighbours_by_income() -> dict[str, float]:
    """Without scaling, are the 25 nearest customers more than the 25 closest incomes?"""
    x, y = customers(TRAIN, 0)
    new = customers(TEST, 10_000)[0].dropna()
    known = x["income"].notna().to_numpy()
    x = x[known]
    out: dict[str, float] = {"new customers": len(new)}
    by_income = np.argsort(np.abs(new["income"].to_numpy()[:, None] - x["income"].to_numpy()), axis=1, kind="stable")[:, 24]
    limit = np.abs(new["income"].to_numpy() - x["income"].to_numpy()[by_income])
    for name, prepare in (("not scaled", FunctionTransformer()), ("scaled", StandardScaler())):
        model = KNeighborsClassifier(25).fit(prepare.fit_transform(x[NUMBERS]), y[known])
        near = model.kneighbors(prepare.transform(new[NUMBERS]), return_distance=False)
        gap = np.abs(x["income"].to_numpy()[near] - new["income"].to_numpy()[:, None])
        out[name] = round(float((gap <= limit[:, None]).mean()), 4)
    return out


def scaled_flags() -> dict[str, dict[str, float]]:
    """The breast cancer table again: are the missing value flags scaled like measurements, or left at 0 and 1?"""
    features, target, _ = lab.load_table()
    x, _, _, y, _, _ = lab.split_data(features, target)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=lab.SEED)
    words = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    plain = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    apart = ColumnTransformer([("numbers", plain, lab.NUMERIC), ("flags", MissingIndicator(error_on_new=False), lab.MISSING_NUMERIC), ("words", words, lab.CATEGORICAL)])
    candidates = {
        "flags scaled": lab.build_pipeline("full"),
        "flags left at 0 and 1": make_pipeline(apart, KNeighborsClassifier(lab.NEIGHBORS)),
        "no flags": lab.build_pipeline("no_indicators"),
    }
    out = {}
    for name, model in candidates.items():
        result = cross_validate(model, x, y, cv=folds, scoring=("roc_auc", "accuracy"))
        out[name] = {"auc": round(float(result["test_roc_auc"].mean()), 4), "accuracy": round(float(result["test_accuracy"].mean()), 4)}
    prepared = lab.build_pipeline("full").fit(x, y).named_steps["prep"].transform(x)
    column = prepared[:, 30]  # the flag of mean radius
    out["scaled flag values"] = {"present": round(float(column.min()), 2), "missing": round(float(column.max()), 2)}
    return out


def steps_to_converge() -> dict[str, int]:
    x, y = customers(TRAIN, 0)
    return {name: int(pipeline("logistic regression", scale=scale).fit(x, y)[-1].n_iter_[0]) for name, scale in (("scaled", True), ("not scaled", False))}


def main() -> None:
    warnings.filterwarnings("ignore", message=".*Found unknown categories.*")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/what-matters.json")
    args = parser.parse_args()
    x, y = customers(100_000, 1)
    data = {
        "settings": {"train": TRAIN, "test": TEST, "runs": RUNS, "cancelled": round(float(y.mean()), 3), "income missing": round(float(x["income"].isna().mean()), 3), "cancelled when income is missing": round(float(y[x["income"].isna()].mean()), 3), "cancelled when income is known": round(float(y[x["income"].notna()].mean()), 3)},
        "scaling": compare({"scaled": {}, "not scaled": {"scale": False}}),
        "missing income": compare({"median and flag": {}, "median only": {"flag": False}}),
        "city": compare({name: {"city": name} for name in ("one-hot", "numbered", "target", "left out")}),
        "neighbours among the 25 closest incomes": neighbours_by_income(),
        "logistic regression iterations": steps_to_converge(),
        "flags": scaled_flags(),
        "leaks": leaks(),
        "scaler fitted again": refitted_scaler(),
    }
    Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for name, value in data.items():
        print(name, value)


if __name__ == "__main__":
    main()
