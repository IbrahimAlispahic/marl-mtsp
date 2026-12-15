"""CLI: python -m marl_mtsp.evaluate --model dqn_general [--grid 1x5,4x20,8x40] [--episodes 200] [--write-report]"""

from __future__ import annotations

import argparse

from marl_mtsp.config import PolicySpec
from marl_mtsp.eval.evaluate import EVAL_SEED, evaluate, rows_to_markdown, write_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", default=[], help="model name (repeatable)")
    ap.add_argument("--baselines", default="random,greedy,classical")
    ap.add_argument("--grid", default="1x5,4x20,8x40")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--selection", default="softmax", choices=["softmax", "argmax", "epsilon"])
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument(
        "--write-report", action="store_true", help="write eval_report.* into the (first) model dir"
    )
    a = ap.parse_args()
    grid = [(int(n), int(m)) for n, m in (g.split("x") for g in a.grid.split(","))]
    specs = [
        PolicySpec(kind="model", name=m, selection=a.selection, temperature=a.temperature, epsilon=a.epsilon)
        for m in a.model
    ]
    specs += [PolicySpec(kind="baseline", name=b) for b in a.baselines.split(",") if b]
    rows = evaluate(specs, grid, a.episodes, a.seed)
    print(rows_to_markdown(rows))
    if a.write_report and a.model:
        write_report(a.model[0], rows, a.episodes, a.seed)


if __name__ == "__main__":
    main()
