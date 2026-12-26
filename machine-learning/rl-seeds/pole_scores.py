"""Train many agents on the pole with four methods and store one final score per agent.

The training code is ../actor-critic/two_networks.py, which needs PyTorch. The analysis in
how_many_seeds.py only reads the stored scores.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "actor-critic"))

AGENTS, BLOCK, FIRST_SEED = 400, 100, 5000


def main() -> None:
    import torch
    import two_networks as tn

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/pole-scores.json")
    parser.add_argument("--methods", nargs="*", default=["lambda 0", "lambda 0.5", "lambda 0.95", "REINFORCE"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    jobs = {
        "lambda 0": lambda seed: tn.actor_critic(trust=0.0, agents=BLOCK, seed=seed),
        "lambda 0.5": lambda seed: tn.actor_critic(trust=0.5, agents=BLOCK, seed=seed),
        "lambda 0.95": lambda seed: tn.actor_critic(trust=0.95, agents=BLOCK, seed=seed),
        "REINFORCE": lambda seed: tn.reinforce(agents=BLOCK, seed=seed),
    }
    scores: dict[str, list[float]] = {}
    for name in args.methods:
        began = time.perf_counter()
        scores[name] = [round(float(v), 2) for block in range(AGENTS // BLOCK) for v in jobs[name](FIRST_SEED + 10 * block)["last"]]
        print(f"{name}: mean {sum(scores[name]) / AGENTS:.1f}, {sum(v >= 475 for v in scores[name])} of {AGENTS} at 475 or more ({time.perf_counter() - began:.0f} s)", flush=True)
        Path(args.out).write_text(json.dumps({"steps": tn.BUDGET, "agents": AGENTS, "scores": scores}) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
