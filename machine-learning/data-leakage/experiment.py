"""Run each leakage experiment over 20 seeds and report paired differences."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import leakage

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = 20


def summarise(name: str, rows: list[dict[str, float]], unit: str) -> dict[str, object]:
    clean = np.array([row["clean"] for row in rows])
    leaky = np.array([row["leaky"] for row in rows])
    gap = leaky - clean
    print(
        f"{name:<10} honest {clean.mean():.4f} sd {clean.std(ddof=1):.4f}   "
        f"leaky {leaky.mean():.4f} sd {leaky.std(ddof=1):.4f}   "
        f"gap {gap.mean():+.4f}   leaky higher {int((gap > 0).sum())}/{len(gap)} {unit}"
    )
    return {
        "honest_mean": float(clean.mean()),
        "honest_sd": float(clean.std(ddof=1)),
        "leaky_mean": float(leaky.mean()),
        "leaky_sd": float(leaky.std(ddof=1)),
        "gap_mean": float(gap.mean()),
        "gap_sd": float(gap.std(ddof=1)),
        "leaky_higher": int((gap > 0).sum()),
        "seeds": len(gap),
        "values": {"honest": clean.tolist(), "leaky": leaky.tolist()},
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {"seeds": SEEDS}

    target = [leakage.target_leak(seed) for seed in range(SEEDS)]
    payload["target"] = summarise("target", target, "AUC")

    group = [leakage.group_leak(seed) for seed in range(SEEDS)]
    payload["group"] = summarise("group", group, "AUC")
    payload["group"]["subject_overlap"] = sorted({row["subject_overlap"] for row in group})

    temporal = [leakage.temporal_leak(seed) for seed in range(SEEDS)]
    payload["temporal"] = summarise("temporal", temporal, "R2")

    selection = [leakage.selection_leak(seed) for seed in range(SEEDS)]
    payload["selection"] = summarise("selection", selection, "AUC")
    payload["selection"]["honest_sd_mean"] = float(np.mean([row["honest_sd"] for row in selection]))
    payload["selection"]["leaky_sd_mean"] = float(np.mean([row["leaky_sd"] for row in selection]))

    (RESULTS / "leakage.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\nwrote leakage.json")


if __name__ == "__main__":
    main()
