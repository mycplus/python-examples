"""F08 measurements: screening, sampling, coverage, A/B tests and correlation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

import stats_lab

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    screening_rows = []
    for prevalence in stats_lab.SCREEN_PREVALENCES:
        counts = stats_lab.screen(prevalence, rng)
        positive_total = counts["tp"] + counts["fp"]
        ppv = counts["tp"] / positive_total
        npv = counts["tn"] / (counts["tn"] + counts["fn"])
        formula = (
            stats_lab.SCREEN_SENSITIVITY * prevalence
            / (
                stats_lab.SCREEN_SENSITIVITY * prevalence
                + (1 - stats_lab.SCREEN_SPECIFICITY) * (1 - prevalence)
            )
        )
        row = {
            "prevalence": prevalence,
            **counts,
            "ppv": round(float(ppv), 4),
            "formula": round(float(formula), 4),
            "npv": round(float(npv), 4),
        }
        screening_rows.append(row)
        print("screening", row)
    alt_counts = stats_lab.screen(0.01, rng, specificity=stats_lab.SCREEN_ALT_SPECIFICITY)
    alt_ppv = alt_counts["tp"] / (alt_counts["tp"] + alt_counts["fp"])
    alt = {
        "prevalence": 0.01,
        "specificity": stats_lab.SCREEN_ALT_SPECIFICITY,
        **alt_counts,
        "ppv": round(float(alt_ppv), 4),
        "formula": round(
            float(0.90 * 0.01 / (0.90 * 0.01 + 0.01 * 0.99)), 4
        ),
    }
    print("screening alt", alt)

    rng = np.random.default_rng(1)
    sampling_rows = []
    for size in stats_lab.SAMPLING_SIZES:
        means = rng.exponential(1.0, size=(stats_lab.SAMPLING_REPS, size)).mean(axis=1)
        row = {
            "n": size,
            "mean_of_means": round(float(means.mean()), 4),
            "sd_of_means": round(float(means.std(ddof=1)), 4),
            "theory": round(float(1 / size**0.5), 4),
        }
        sampling_rows.append(row)
        print("sampling", row)

    coverage_rows = []
    for size in stats_lab.SAMPLING_SIZES:
        rng = np.random.default_rng(100 + size)
        samples = rng.exponential(1.0, size=(stats_lab.SAMPLING_REPS, size))
        means = samples.mean(axis=1)
        sds = samples.std(axis=1, ddof=1)
        z_low = means - 1.96 / size**0.5
        z_high = means + 1.96 / size**0.5
        t_critical = float(stats.t.ppf(0.975, size - 1))
        t_low = means - t_critical * sds / size**0.5
        t_high = means + t_critical * sds / size**0.5
        row = {
            "n": size,
            "z_coverage": round(float(((z_low <= 1) & (1 <= z_high)).mean()), 4),
            "t_coverage": round(float(((t_low <= 1) & (1 <= t_high)).mean()), 4),
            "t_critical": round(t_critical, 3),
        }
        coverage_rows.append(row)
        print("coverage", row)

    ab_rows = []
    for n_per, treatment in stats_lab.AB_SCENARIOS:
        result = stats_lab.ab_rate(n_per, treatment)
        row = {
            "n_per": n_per,
            "control": stats_lab.AB_CONTROL,
            "treatment": treatment,
            "significant": result["significant"],
            "rate": round(result["rate"], 4),
        }
        ab_rows.append(row)
        print("ab", row)

    correlations = [{"feature": row["feature"], "pearson": round(row["pearson"], 4), "spearman": round(row["spearman"], 4)} for row in stats_lab.diabetes_correlations()]
    for row in correlations:
        print("corr", row)

    clean_x, clean_y, outlier_x, outlier_y = stats_lab.outlier_points()
    clean = {
        "pearson": round(float(stats.pearsonr(clean_x, clean_y)[0]), 4),
        "spearman": round(float(stats.spearmanr(clean_x, clean_y)[0]), 4),
    }
    outlier = {
        "pearson": round(float(stats.pearsonr(outlier_x, outlier_y)[0]), 4),
        "spearman": round(float(stats.spearmanr(outlier_x, outlier_y)[0]), 4),
    }
    print("corr clean", clean, "outlier", outlier)

    payload = {
        "screening": {
            "n": stats_lab.SCREEN_N,
            "sensitivity": stats_lab.SCREEN_SENSITIVITY,
            "specificity": stats_lab.SCREEN_SPECIFICITY,
            "rows": screening_rows,
            "specificity_99": alt,
        },
        "sampling": {"reps": stats_lab.SAMPLING_REPS, "rows": sampling_rows},
        "coverage": coverage_rows,
        "ab": {"reps": stats_lab.AB_REPS, "rows": ab_rows},
        "correlation": {
            "diabetes": correlations,
            "outlier": {
                **clean,
                **outlier,
                "clean_pearson": clean["pearson"],
                "clean_spearman": clean["spearman"],
                "outlier_pearson": outlier["pearson"],
                "outlier_spearman": outlier["spearman"],
                "clean_points": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(clean_x, clean_y)],
                "outlier_points": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(outlier_x, outlier_y)],
            },
        },
    }
    (RESULTS / "probability.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print("wrote probability.json")


if __name__ == "__main__":
    main()
