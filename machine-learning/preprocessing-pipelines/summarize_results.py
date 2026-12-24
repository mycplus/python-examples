"""Compare the Windows and Ubuntu captures and write the summary used by figures."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> None:
    win = json.loads((RESULTS / "preprocessing-windows.json").read_text(encoding="utf-8"))
    ubu = json.loads((RESULTS / "preprocessing-ubuntu.json").read_text(encoding="utf-8"))
    identical = win == ubu
    differences = []
    if not identical:
        for section in ("missing", "cv", "holdout", "learned", "settings"):
            if win.get(section) != ubu.get(section):
                differences.append(section)
    payload = dict(win)
    payload["cross_system"] = {"identical": identical, "differences": differences, "windows": "Windows 11, Python 3.14.6", "ubuntu": "Ubuntu 24.04.5, Python 3.12.3"}
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("identical:", identical, "differences:", differences)
    for row in payload["cv"]["variants"]:
        print(f"{row['variant']:14s} auc {row['auc_mean']:.4f} sd {row['auc_sd']:.4f} acc {row['acc_mean']:.4f} sd {row['acc_sd']:.4f} dAUC {row['delta_auc']:+.4f} wins/losses {row['auc_wins_vs_full']}/{row['auc_losses_vs_full']} features {row['features']}")


if __name__ == "__main__":
    main()
