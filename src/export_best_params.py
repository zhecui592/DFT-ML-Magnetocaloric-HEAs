"""Export fixed XGBoost parameters from a local Optuna study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib


DEFAULT_STUDY = "optuna_study_xgb_multioutput_regression_only.pkl"
DEFAULT_OUTPUT = "config/xgb_best_params.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export one Pareto trial's XGBoost parameters to JSON."
    )
    parser.add_argument("--study-path", default=DEFAULT_STUDY)
    parser.add_argument("--pareto-index", type=int, default=4)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    study = joblib.load(args.study_path)
    trial = study.best_trials[args.pareto_index]
    params = dict(trial.params)

    for key in ("n_estimators", "max_depth"):
        if key in params:
            params[key] = int(params[key])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(params, indent=2), encoding="utf-8")

    print(f"Exported Pareto trial #{trial.number} parameters to {output}")


if __name__ == "__main__":
    main()
