"""Execution entry point.

    python run.py --experiment F1_2 --config configs/models.yaml

"""

from __future__ import annotations

import argparse
import sys

from experiments import (
    F0_1_lipschitz_existence,
    F0_2_termination,
    F0_3_metric_tractability,
    F1_1_role_constants,
    F1_2_temperature,
    F1_3_submultiplicativity,
    F1_4_read_mask,
)

EXPERIMENTS = {
    "F0_1": F0_1_lipschitz_existence,
    "F0_2": F0_2_termination,
    "F0_3": F0_3_metric_tractability,
    "F1_1": F1_1_role_constants,
    "F1_2": F1_2_temperature,
    "F1_3": F1_3_submultiplicativity,
    "F1_4": F1_4_read_mask,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="MAS-as-stochastic-operator experiment runner")
    parser.add_argument("--experiment", required=True, choices=sorted(EXPERIMENTS.keys()))
    parser.add_argument("--config", default=None, help="(accepted for compatibility; unused)")
    args, remainder = parser.parse_known_args()

    module = EXPERIMENTS[args.experiment]
    # forward any remaining CLI args to the experiment's own argparse parser
    sys.argv = [sys.argv[0]] + remainder
    module.main()


if __name__ == "__main__":
    main()
