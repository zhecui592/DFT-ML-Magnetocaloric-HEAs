"""Run SHAP analysis and select final features from SHAP importance."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from model_utils import (
    LABEL_COLS,
    RANDOM_STATE,
    apply_column_aliases,
    load_feature_list,
    load_xgb_params,
    safe_filename,
    validate_columns,
)


DEFAULT_INPUT = "Parameters_MMX_with_features_filtered.csv"
DEFAULT_STUDY = "optuna_study_xgb_multioutput_regression_only.pkl"
DEFAULT_OUTPUT_DIR = "outputs/shap"
DEFAULT_SELECTED_FEATURES = "shap_selected_features.csv"
DEFAULT_FEATURES = "config/initial_29_features.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute SHAP values and export SHAP-selected features."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--params-json", default=None)
    parser.add_argument("--study-path", default=DEFAULT_STUDY)
    parser.add_argument("--features-csv", default=DEFAULT_FEATURES)
    parser.add_argument("--feature-column", default="feature_code")
    parser.add_argument("--pareto-index", type=int, default=4)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--selected-features-output", default=DEFAULT_SELECTED_FEATURES)
    parser.add_argument("--top-global", type=int, default=15)
    parser.add_argument("--top-per-label", type=int, default=10)
    return parser.parse_args()


def run_shap_feature_selection(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    xgb_params = load_xgb_params(args.params_json, args.study_path, args.pareto_index)
    xgb_params["n_jobs"] = -1
    print("XGBoost parameters:", xgb_params)
    feature_cols = load_feature_list(args.features_csv, args.feature_column)

    df = apply_column_aliases(pd.read_csv(args.input))
    validate_columns(df, LABEL_COLS + feature_cols)

    X = df[feature_cols].copy()
    y = df[LABEL_COLS].copy()

    X_train, _X_test, y_train, _y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        shuffle=True,
    )

    base_model = XGBRegressor(**xgb_params)
    model = MultiOutputRegressor(base_model, n_jobs=-1)
    model.fit(X_train, y_train)

    global_means = []

    for idx, estimator in enumerate(model.estimators_):
        label = LABEL_COLS[idx]
        label_name = safe_filename(label)

        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(X_train)

        pd.DataFrame(shap_values, columns=feature_cols).to_csv(
            output_dir / f"shap_values_reg_{label_name}.csv",
            index=False,
        )

        mean_abs = np.abs(shap_values).mean(axis=0)
        global_means.append(mean_abs)
        importance_df = pd.DataFrame(
            {
                "feature": feature_cols,
                "mean_abs_shap": mean_abs,
            }
        ).sort_values("mean_abs_shap", ascending=False)
        importance_df.to_csv(
            output_dir / f"shap_importance_reg_{label_name}.csv",
            index=False,
        )

        plt.figure(figsize=(8, 6))
        shap.summary_plot(
            shap_values,
            X_train,
            feature_names=feature_cols,
            show=False,
        )
        plt.title(f"SHAP Summary: {label}")
        plt.savefig(output_dir / f"shap_summary_reg_{label_name}.png", bbox_inches="tight")
        plt.close()

        top_feature = importance_df.iloc[0]["feature"]
        plt.figure(figsize=(6, 4))
        shap.dependence_plot(
            top_feature,
            shap_values,
            X_train,
            feature_names=feature_cols,
            show=False,
        )
        plt.title(f"SHAP Dependence: {top_feature} to {label}")
        plt.savefig(
            output_dir / f"shap_dependence_reg_{label_name}.png",
            bbox_inches="tight",
        )
        plt.close()

        print(f"[SHAP] Finished regression target: {label}")

    global_mean = np.vstack(global_means).mean(axis=0)
    global_importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "global_mean_abs_shap": global_mean,
        }
    ).sort_values("global_mean_abs_shap", ascending=False)
    global_importance.to_csv(output_dir / "shap_global_importance.csv", index=False)

    selected = set(global_importance["feature"].head(args.top_global).tolist())
    for label in LABEL_COLS:
        label_name = safe_filename(label)
        importance_df = pd.read_csv(output_dir / f"shap_importance_reg_{label_name}.csv")
        top_features = importance_df["feature"].head(args.top_per_label).tolist()
        selected.update(top_features)

    selected_features = [feature for feature in feature_cols if feature in selected]
    selected_output = Path(args.selected_features_output)
    selected_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "feature_code": selected_features,
            "selection_order": range(1, len(selected_features) + 1),
        }
    ).to_csv(selected_output, index=False)

    print(f"Selected {len(selected_features)} features:")
    print(selected_features)
    print("Generated files:")
    print(f"  - {output_dir / 'shap_global_importance.csv'}")
    print(f"  - {selected_output}")


def main() -> None:
    run_shap_feature_selection(parse_args())


if __name__ == "__main__":
    main()
