"""Optimize XGBoost parameters after SHAP feature selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from model_utils import (
    FINAL_22_FEATURE_COLS,
    LABEL_COLS,
    RANDOM_STATE,
    apply_column_aliases,
    load_feature_list,
    robust_nmae_pct,
    validate_columns,
)


DEFAULT_INPUT = "Parameters_MMX_with_features_filtered.csv"
DEFAULT_STUDY_OUTPUT = "optuna_study_xgb_multioutput_regression_only_afshap_22.pkl"
DEFAULT_SUMMARY_OUTPUT = "pareto_trials_summary_xgb_regression_only_afshap_22.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-objective Optuna optimization using SHAP-selected features."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument(
        "--features-csv",
        default=None,
        help="Optional CSV containing final selected features. If omitted, built-in 22 features are used.",
    )
    parser.add_argument("--feature-column", default="feature_code")
    parser.add_argument("--study-output", default=DEFAULT_STUDY_OUTPUT)
    parser.add_argument("--summary-output", default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--sampler-seed", type=int, default=0)
    return parser.parse_args()


def suggest_xgb_params(trial: optuna.Trial, random_state: int) -> dict[str, object]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.2, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=20),
        "max_depth": trial.suggest_int("max_depth", 3, 15),
        "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 10, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-6, 10, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 20.0, log=True),
        "tree_method": "hist",
        "random_state": random_state,
        "n_jobs": 1,
    }


def build_objective(
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    n_splits: int,
    random_state: int,
):
    def objective(trial: optuna.Trial) -> list[float]:
        params = suggest_xgb_params(trial, random_state)
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        per_fold = np.zeros((n_splits, len(LABEL_COLS)))

        for fold_idx, (train_idx, valid_idx) in enumerate(kfold.split(X_train)):
            X_fold_train = X_train.iloc[train_idx]
            X_fold_valid = X_train.iloc[valid_idx]
            y_fold_train = y_train.iloc[train_idx].reset_index(drop=True)
            y_fold_valid = y_train.iloc[valid_idx].reset_index(drop=True)

            base_model = XGBRegressor(objective="reg:squarederror", **params)
            model = MultiOutputRegressor(base_model, n_jobs=4)
            model.fit(X_fold_train, y_fold_train)
            y_pred = model.predict(X_fold_valid)

            for label_idx, label in enumerate(LABEL_COLS):
                per_fold[fold_idx, label_idx] = robust_nmae_pct(
                    y_fold_valid[label].values,
                    y_pred[:, label_idx],
                )

        return np.nan_to_num(per_fold.mean(axis=0), nan=1.0).tolist()

    return objective


def run_optimization(args: argparse.Namespace) -> None:
    feature_cols = (
        load_feature_list(args.features_csv, args.feature_column)
        if args.features_csv
        else FINAL_22_FEATURE_COLS
    )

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

    study = optuna.create_study(
        directions=["minimize"] * len(LABEL_COLS),
        sampler=optuna.samplers.NSGAIISampler(seed=args.sampler_seed),
    )
    study.optimize(
        build_objective(X_train, y_train, args.n_splits, args.random_state),
        n_trials=args.n_trials,
        show_progress_bar=False,
    )

    study_output = Path(args.study_output)
    summary_output = Path(args.summary_output)
    study_output.parent.mkdir(parents=True, exist_ok=True)
    summary_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(study, study_output)

    rows = []
    for trial in study.best_trials:
        row = {**trial.params, "trial_number": trial.number}
        for label, value in zip(LABEL_COLS, trial.values):
            row[label] = value
        rows.append(row)

    pd.DataFrame(rows).to_csv(summary_output, index=False)

    print(f"Found {len(study.best_trials)} Pareto-optimal trials")
    print("Generated files:")
    print(f"  - {study_output}")
    print(f"  - {summary_output}")


def main() -> None:
    run_optimization(parse_args())


if __name__ == "__main__":
    main()
