"""Hand check for RL04: DQN target arithmetic, Huber loss and gradient on a one-transition example."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

RESULTS = Path(__file__).resolve().parent / "results"


def huber(current: float, target: float) -> tuple[float, float]:
    q = torch.tensor(current, dtype=torch.float32, requires_grad=True)
    loss = F.smooth_l1_loss(q, torch.tensor(target, dtype=torch.float32))
    loss.backward()
    return round(float(loss.detach()), 6), round(float(q.grad), 4)


def main() -> None:
    import dqn_lab

    model = dqn_lab.QNet()
    dqn_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    reward, gamma = -0.04, 0.9
    target_net_max, online_net_max = 0.5, 0.8
    target = round(reward + gamma * target_net_max, 4)
    online_target = round(reward + gamma * online_net_max, 4)
    current = 0.30
    td_error = round(target - current, 4)
    loss, grad = huber(current, target)
    terminal_loss, terminal_grad = huber(current, 1.0)
    payload = {
        "reward": reward,
        "gamma": gamma,
        "target_net_next_max": target_net_max,
        "online_net_next_max": online_net_max,
        "current_q": current,
        "target_from_target_network": target,
        "target_from_online_network": online_target,
        "target_gap": round(online_target - target, 4),
        "td_error": td_error,
        "huber_loss": loss,
        "huber_grad_current_q": grad,
        "terminal_target": 1.0,
        "terminal_huber_loss": terminal_loss,
        "terminal_huber_grad_current_q": terminal_grad,
        "huber_beta": 1.0,
        "dqn_parameters": dqn_parameters,
        "table_entries": 25 * 4,
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
