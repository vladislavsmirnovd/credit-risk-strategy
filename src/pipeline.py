"""Run the full study end to end: python -m src.pipeline [stage ...]."""
from __future__ import annotations

import importlib
import sys
import time

from src.common import seed_everything

# (name, module, function) in study order.
STAGES = [
    ("sample", "src.prep", "build_sample"),
    ("sample_analysis", "src.prep", "analyse_sample"),
    ("vintages", "src.vintages", "run_vintages"),
    ("roll_rates", "src.roll_rates", "run_roll_rates"),
    ("scorecard", "src.scorecard", "run_scorecard"),
    ("challenger", "src.challenger", "run_challenger"),
    ("stability", "src.stability", "run_stability"),
    ("npv", "src.npv", "run_npv"),
    ("adverse_selection", "src.adverse_selection", "run_adverse_selection"),
    ("dashboard", "src.dashboard", "run_dashboard"),
]


def main(selected: list[str] | None = None) -> None:
    seed_everything()
    for name, module, func in STAGES:
        if selected and name not in selected:
            continue
        t0 = time.time()
        print(f"\n{'=' * 70}\n[pipeline] stage: {name}\n{'=' * 70}")
        getattr(importlib.import_module(module), func)()
        print(f"[pipeline] {name} done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
