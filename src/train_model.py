"""Train the optimized multi-output XGBoost regression model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from model_utils import (
    LABEL_COLS,
    RANDOM_STATE,
    apply_column_aliases,
    load_feature_list,
    load_xgb_params,
    robust_nmae_pct,
    validate_columns,
)


DEFAULT_INPUT = "Parameters_MMX_with_features_filtered.csv"
DEFAULT_STUDY = "optuna_study_xgb_multioutput_regression_only.pkl"
DEFAULT_MODEL_OUTPUT = "models/final_xgb_multioutput.joblib"
DEFAULT_TRAIN_METRICS = "outputs/metrics/final_train_metrics.csv"
DEFAULT_TEST_METRICS = "outputs/metrics/final_test_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a multi-output XGBoost regressor and export metrics."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument(
        "--features-csv",
        default=None,
        help="Optional CSV containing selected features. If omitted, initial features are used.",
    )
    parser.add_argument("--feature-column", default="feature_code")
    parser.add_argument(
        "--params-json",
        default=None,
        help="JSON file with fixed XGBoost parameters. Recommended for GitHub reproducibility.",
    )
    parser.add_argument(
        "--study-path",
        default=DEFAULT_STUDY,
        help="Local Optuna study file used when --params-json is not provided.",
    )
    parser.add_argument("--pareto-index", type=int, default=4)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--model-output", default=DEFAULT_MODEL_OUTPUT)
    parser.add_argument("--train-metrics-output", default=DEFAULT_TRAIN_METRICS)
    parser.add_argument("--test-metrics-output", default=DEFAULT_TEST_METRICS)
    return parser.parse_args()


def evaluate_split(
    y_true_df: pd.DataFrame,
    y_pred: np.ndarray,
    label_cols: list[str],
) -> pd.DataFrame:
    results = {}
    for idx, label in enumerate(label_cols):
        y_true = y_true_df.iloc[:, idx].values
        pred = y_pred[:, idx]
        mae = mean_absolute_error(y_true, pred)
        rmse = np.sqrt(mean_squared_error(y_true, pred))
        value_range = y_true.max() - y_true.min()

        results[label] = {
            "R2": r2_score(y_true, pred),
            "MAE": mae,
            "RMSE": rmse,
            "nMAE": mae / (value_range + 1e-8),
            "robust-nMAE": robust_nmae_pct(y_true, pred),
        }

    return pd.DataFrame(results).T


def train_model(args: argparse.Namespace) -> None:
    feature_cols = load_feature_list(args.features_csv, args.feature_column)
    xgb_params = load_xgb_params(args.params_json, args.study_path, args.pareto_index)

    df = apply_column_aliases(pd.read_csv(args.input))
    validate_columns(df, LABEL_COLS + feature_cols)

    X = df[feature_cols].copy()
    y = df[LABEL_COLS].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        shuffle=True,
    )

    base_model = XGBRegressor(**xgb_params)
    model = MultiOutputRegressor(base_model, n_jobs=4)
    model.fit(X_train, y_train)

    train_metrics = evaluate_split(y_train, model.predict(X_train), LABEL_COLS)
    test_metrics = evaluate_split(y_test, model.predict(X_test), LABEL_COLS)

    model_output = Path(args.model_output)
    train_metrics_output = Path(args.train_metrics_output)
    test_metrics_output = Path(args.test_metrics_output)
    for path in [model_output, train_metrics_output, test_metrics_output]:
        path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_cols": feature_cols,
            "label_cols": LABEL_COLS,
            "xgb_params": xgb_params,
            "random_state": args.random_state,
            "test_size": args.test_size,
        },
        model_output,
    )
    train_metrics.to_csv(train_metrics_output)
    test_metrics.to_csv(test_metrics_output)

    print("\n=== Training Set Metrics ===")
    print(train_metrics.round(4))
    print("\n=== Test Set Metrics ===")
    print(test_metrics.round(4))
    print("\nGenerated files:")
    print(f"  - {model_output}")
    print(f"  - {train_metrics_output}")
    print(f"  - {test_metrics_output}")


def main() -> None:
    train_model(parse_args())


if __name__ == "__main__":
    main()
