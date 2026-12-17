"""A tiny corpus worked by hand and checked against scikit-learn."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

import naive_bayes

RESULTS = Path(__file__).resolve().parent / "results"

DOCS = [
    "the cat sat",
    "the cat slept",
    "the dog barked",
    "the dog ran",
]
LABELS = np.array([0, 0, 1, 1])
QUERY = "the dog slept"


def main() -> None:
    vectorizer = CountVectorizer()
    counts = vectorizer.fit_transform(DOCS).toarray()
    vocabulary = vectorizer.get_feature_names_out()
    print("vocabulary", vocabulary)

    model = naive_bayes.ScratchMultinomialNB(alpha=1.0).fit(counts, LABELS)
    prior = model.prior_
    theta = np.exp(model.feature_log_prob_)
    print("priors", prior)
    for index, name in enumerate(vocabulary):
        print(f"  {name:<8} A {theta[0, index]:.6f}  B {theta[1, index]:.6f}")

    query_counts = vectorizer.transform([QUERY]).toarray()
    log_joint = query_counts @ model.feature_log_prob_.T + np.log(prior)
    probability = model.predict_proba(query_counts)
    print("query counts", query_counts)
    print("log joint", log_joint)
    print("probability", probability)
    print("predicted", "A" if model.predict(query_counts)[0] == 0 else "B")

    library = MultinomialNB(alpha=1.0).fit(counts, LABELS)
    print("sklearn priors", library.class_log_prior_)
    print("sklearn predicted", library.predict(query_counts))
    print(f"probability difference {float(np.max(np.abs(probability - library.predict_proba(query_counts)))):.3e}")

    payload = {
        "vocabulary": vocabulary.tolist(),
        "priors": prior.tolist(),
        "theta": theta.tolist(),
        "query_counts": query_counts.tolist(),
        "log_joint": log_joint.tolist(),
        "probability": probability.tolist(),
        "predicted": int(model.predict(query_counts)[0]),
        "probability_difference": float(np.max(np.abs(probability - library.predict_proba(query_counts)))),
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote hand.json")


if __name__ == "__main__":
    main()
