"""Hand check: one closure, one late binding, one default and one decorator order."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import functions_lab as lab

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    add10 = lab.make_adder(10)
    bad = [f(10) for f in lab.make_multipliers_bad(3)]
    good = [f(10) for f in lab.make_multipliers_good(3)]
    bad_calls = [lab.append_bad(i) for i in (1, 2, 3)]
    good_calls = [lab.append_good(i) for i in (1, 2, 3)]
    lab.log.clear()
    pong = lab.ping()
    payload = {
        "adder": {"argument": 5, "outer": 10, "result": add10(5), "cell": add10.__closure__[0].cell_contents},
        "late_binding_three": {"bad": bad, "good": good, "bad_unique": len(set(bad)), "good_unique": len(set(good))},
        "mutable_default": {"bad_calls": bad_calls, "good_calls": good_calls},
        "order": {"double_outside": lab.double_outside(3), "add_outside": lab.add_outside(3)},
        "trace": {"result": pong, "log": lab.log},
        "wraps": {
            "plain": {"name": lab.plain.__name__, "doc": lab.plain.__doc__, "signature": str(inspect.signature(lab.plain)), "has_wrapped": hasattr(lab.plain, "__wrapped__"), "unwraps_to_add": inspect.unwrap(lab.plain) is lab.add},
            "wrapped": {"name": lab.good.__name__, "doc": lab.good.__doc__, "signature": str(inspect.signature(lab.good)), "has_wrapped": hasattr(lab.good, "__wrapped__"), "unwraps_to_add": inspect.unwrap(lab.good) is lab.add},
        },
    }
    (RESULTS / "hand.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
