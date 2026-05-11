"""Shared helpers for model training and SHAP analysis."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


RANDOM_STATE = 6

LABEL_COLS = [
    "volume_ort",
    "m_tot(mu_B)_ort",
    "E(eV)_hex",
    "volume_hex",
    "m_tot(mu_B)_hex",
    "E(eV)_ort",
]

COLUMN_ALIASES = {
    "volume_ort": "volume(Å3)_ort",
    "volume_hex": "volume(Å3)_hex",
}

INITIAL_FEATURE_COLS = [
    "F_11_3",
    "F_11_5",
    "F_11_6",
    "F_13_5",
    "F_16_5",
    "F_16_6",
    "F_18_1",
    "F_18_4",
    "F_18_5",
    "F_18_6",
    "F_21_5",
    "F_2_2",
    "F_2_3",
    "F_2_5",
    "F_2_6",
    "F_3_4",
    "F_3_5",
    "F_4_2",
    "F_4_3",
    "F_4_4",
    "F_4_6",
    "F_5_5",
    "F_6_2",
    "F_7_3",
    "F_7_4",
    "F_7_5",
    "F_7_6",
    "F_8_6",
    "F_9_4",
]

FINAL_22_FEATURE_COLS = [
    "F_11_5",
    "F_13_5",
    "F_16_5",
    "F_18_1",
    "F_18_4",
    "F_18_5",
    "F_18_6",
    "F_21_5",
    "F_2_2",
    "F_2_3",
    "F_2_5",
    "F_2_6",
    "F_3_4",
    "F_3_5",
    "F_4_3",
    "F_4_4",
    "F_4_6",
    "F_7_3",
    "F_7_4",
    "F_7_5",
    "F_7_6",
    "F_9_4",
]


def robust_nmae_pct(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_pct: float = 0,
    upper_pct: float = 100,
) -> float:
    eps = 1e-8
    mae = np.mean(np.abs(y_true - y_pred))
    low, high = np.percentile(y_true, [lower_pct, upper_pct])
    if high - low < eps:
        return np.nan
    return mae / (high - low + eps)


def validate_columns(df: pd.DataFrame, required_cols: list[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def apply_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Add canonical column aliases expected by the scripts when source columns exist."""
    df = df.copy()
    for canonical, source in COLUMN_ALIASES.items():
        if canonical not in df.columns and source in df.columns:
            df[canonical] = df[source]
    return df


def load_feature_list(
    features_csv: str | Path | None = None,
    feature_column: str = "feature_code",
) -> list[str]:
    if features_csv is None:
        return INITIAL_FEATURE_COLS.copy()

    features_df = pd.read_csv(features_csv)
    if feature_column not in features_df.columns:
        raise ValueError(
            f"Feature file must contain a '{feature_column}' column. "
            f"Available columns: {features_df.columns.tolist()}"
        )
    return features_df[feature_column].dropna().astype(str).tolist()


def load_xgb_params(
    params_json: str | Path | None = None,
    study_path: str | Path | None = None,
    pareto_index: int = 4,
) -> dict[str, Any]:
    if params_json is not None:
        with Path(params_json).open("r", encoding="utf-8") as file:
            params = json.load(file)
    elif study_path is not None:
        study = joblib.load(study_path)
        best_trial = study.best_trials[pareto_index]
        params = dict(best_trial.params)
        print(f"Using parameters from Pareto trial #{best_trial.number}")
    else:
        raise ValueError("Provide either --params-json or --study-path.")

    for key in ("n_estimators", "max_depth"):
        if key in params:
            params[key] = int(params[key])

    return {
        **params,
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "random_state": RANDOM_STATE,
    }


def safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
