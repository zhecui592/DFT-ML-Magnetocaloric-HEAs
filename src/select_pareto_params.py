"""Select a Pareto trial by combined nMAE and export fixed parameters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from model_utils import LABEL_COLS


DEFAULT_INPUT = "pareto_trials_summary_xgb_regression_only_afshap_22.csv"
DEFAULT_PARAMS_OUTPUT = "config/xgb_best_params_after_shap_22.json"
DEFAULT_PLOT_OUTPUT = "outputs/metrics/pareto_after_shap_22.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Choose the Pareto solution with the lowest weighted combined nMAE."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--params-output", default=DEFAULT_PARAMS_OUTPUT)
    parser.add_argument("--plot-output", default=DEFAULT_PLOT_OUTPUT)
    parser.add_argument("--mean-weight", type=float, default=0.8)
    parser.add_argument("--max-weight", type=float, default=0.2)
    return parser.parse_args()


def select_params(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.input)
    missing = [col for col in LABEL_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing metric columns: {', '.join(missing)}")

    df["mean_nmae"] = df[LABEL_COLS].mean(axis=1)
    df["max_nmae"] = df[LABEL_COLS].max(axis=1)
    df["combined_nm"] = (
        args.mean_weight * df["mean_nmae"] + args.max_weight * df["max_nmae"]
    )

    best_idx = int(df["combined_nm"].idxmin())
    best_row = df.iloc[best_idx]

    metric_cols = set(LABEL_COLS + ["mean_nmae", "max_nmae", "combined_nm", "trial_number"])
    params = {
        col: best_row[col].item() if hasattr(best_row[col], "item") else best_row[col]
        for col in df.columns
        if col not in metric_cols
    }
    for key in ("n_estimators", "max_depth"):
        if key in params:
            params[key] = int(params[key])

    params_output = Path(args.params_output)
    plot_output = Path(args.plot_output)
    params_output.parent.mkdir(parents=True, exist_ok=True)
    plot_output.parent.mkdir(parents=True, exist_ok=True)
    params_output.write_text(json.dumps(params, indent=2), encoding="utf-8")

    plt.figure(figsize=(7, 7))
    plt.scatter(
        df["mean_nmae"],
        df["max_nmae"],
        s=50,
        alpha=0.7,
        label="Pareto trial",
    )
    plt.scatter(
        df.loc[best_idx, "mean_nmae"],
        df.loc[best_idx, "max_nmae"],
        s=200,
        linewidths=2,
        label="Best combined_nm",
    )
    plt.xlabel("Average robust-nMAE")
    plt.ylabel("Max robust-nMAE")
    plt.title("Pareto Front: mean nMAE vs max nMAE")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(plot_output, bbox_inches="tight")
    plt.close()

    print("Selected Pareto row:")
    print(best_row.to_frame().T)
    print("Generated files:")
    print(f"  - {params_output}")
    print(f"  - {plot_output}")


def main() -> None:
    select_params(parse_args())


if __name__ == "__main__":
    main()
