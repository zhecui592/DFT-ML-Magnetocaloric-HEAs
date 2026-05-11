"""Select Magpie features for multi-output regression.

The selection pipeline follows these steps:
1. Remove label outliers by z-score.
2. Split the filtered data into train and test sets.
3. Remove zero-variance and near-zero-variance features.
4. Keep features with high mutual information for each label.
5. Remove highly correlated feature-feature redundancy.
6. Keep features with sufficient Pearson correlation to at least one label.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn.feature_selection import VarianceThreshold, mutual_info_regression
from sklearn.model_selection import train_test_split

from model_utils import apply_column_aliases


DEFAULT_INPUT = "Parameters_MMX_with_features.csv"
DEFAULT_FILTERED_OUTPUT = "Parameters_MMX_with_features_filtered.csv"
DEFAULT_SELECTED_OUTPUT = "Parameters_MMX_selected_features.csv"
DEFAULT_FEATURES_OUTPUT = "selected_features.csv"
DEFAULT_SUMMARY_OUTPUT = "feature_selection_summary.json"

META_COLS = ["Compound", "composition", "no"]
LABEL_COLS = [
    "volume_ort",
    "m_tot(mu_B)_ort",
    "E(eV)_hex",
    "volume_hex",
    "m_tot(mu_B)_hex",
    "E(eV)_ort",
]
FEATURE_COLS = [f"F_{i}_{j}" for i in range(1, 23) for j in range(1, 7)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run variance, mutual information, and Pearson feature selection."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--filtered-output", default=DEFAULT_FILTERED_OUTPUT)
    parser.add_argument("--selected-output", default=DEFAULT_SELECTED_OUTPUT)
    parser.add_argument("--features-output", default=DEFAULT_FEATURES_OUTPUT)
    parser.add_argument("--summary-output", default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=6)
    parser.add_argument("--zscore-threshold", type=float, default=5.0)
    parser.add_argument("--variance-threshold", type=float, default=0.02)
    parser.add_argument("--mi-top-k", type=int, default=30)
    parser.add_argument("--feature-corr-threshold", type=float, default=0.85)
    parser.add_argument("--label-corr-threshold", type=float, default=0.15)
    return parser.parse_args()


def validate_columns(df: pd.DataFrame, required_cols: list[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(f"Missing required columns: {preview}")


def remove_label_outliers(
    df: pd.DataFrame,
    label_cols: list[str],
    threshold: float,
) -> pd.DataFrame:
    zscores = np.abs(zscore(df[label_cols], nan_policy="omit"))
    mask = np.isfinite(zscores).all(axis=1) & (zscores < threshold).all(axis=1)
    return df.loc[mask].reset_index(drop=True)


def select_by_variance(
    X_train: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    zero_selector = VarianceThreshold(threshold=0.0)
    zero_selector.fit(X_train)
    feat_nonzero = X_train.columns[zero_selector.get_support()].tolist()

    X_train_var0 = X_train[feat_nonzero].copy()

    low_selector = VarianceThreshold(threshold=threshold)
    low_selector.fit(X_train_var0)
    feat_highvar = X_train_var0.columns[low_selector.get_support()].tolist()

    return X_train_var0[feat_highvar].copy(), feat_nonzero, feat_highvar


def select_by_mutual_information(
    X_train_var: pd.DataFrame,
    y_train: pd.DataFrame,
    top_k: int,
    random_state: int,
) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    feat_names = X_train_var.columns
    y_arr = y_train.values

    mi_reg = np.zeros((X_train_var.shape[1], y_arr.shape[1]))
    for label_idx in range(y_arr.shape[1]):
        mi_reg[:, label_idx] = mutual_info_regression(
            X_train_var,
            y_arr[:, label_idx],
            random_state=random_state,
        )

    keep_count = min(top_k, X_train_var.shape[1])
    feat_set = set()
    for label_idx in range(mi_reg.shape[1]):
        top_idx = np.argsort(mi_reg[:, label_idx])[-keep_count:]
        feat_set.update(feat_names[top_idx])

    mi_mean = mi_reg.mean(axis=1)
    avg_idx = np.argsort(mi_mean)[-keep_count:]
    feat_set.update(feat_names[avg_idx])

    feat_mi = sorted(feat_set)
    return X_train_var[feat_mi].copy(), feat_mi, mi_reg


def remove_feature_redundancy(
    X_train_mi: pd.DataFrame,
    y_train: pd.DataFrame,
    feat_mi: list[str],
    label_cols: list[str],
    corr_threshold: float,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    combined = pd.concat(
        [X_train_mi.reset_index(drop=True), y_train[label_cols].reset_index(drop=True)],
        axis=1,
    )
    corr_combined = combined.corr().abs()
    corr_feature_label = corr_combined.loc[feat_mi, label_cols]
    max_corr_with_target = corr_feature_label.max(axis=1)

    corr_mat = X_train_mi.corr().abs()
    high_corr_pairs = []
    for i, first_feature in enumerate(feat_mi):
        for j, second_feature in enumerate(feat_mi[i + 1 :], start=i + 1):
            if corr_mat.iat[i, j] >= corr_threshold:
                high_corr_pairs.append((first_feature, second_feature))

    to_drop = set()
    for first_feature, second_feature in high_corr_pairs:
        if first_feature in to_drop or second_feature in to_drop:
            continue
        if max_corr_with_target[first_feature] >= max_corr_with_target[second_feature]:
            to_drop.add(second_feature)
        else:
            to_drop.add(first_feature)

    feat_nonredundant = [feature for feature in feat_mi if feature not in to_drop]
    return X_train_mi[feat_nonredundant].copy(), feat_nonredundant, sorted(to_drop)


def select_by_label_correlation(
    X_train_nonredundant: pd.DataFrame,
    y_train: pd.DataFrame,
    feat_nonredundant: list[str],
    label_cols: list[str],
    corr_threshold: float,
) -> tuple[pd.DataFrame, list[str]]:
    combined = pd.concat(
        [
            X_train_nonredundant.reset_index(drop=True),
            y_train[label_cols].reset_index(drop=True),
        ],
        axis=1,
    )
    corr_combined = combined.corr().abs()
    corr_feature_label = corr_combined.loc[feat_nonredundant, label_cols]

    feat_final = sorted(
        [
            feature
            for feature in feat_nonredundant
            if corr_feature_label.loc[feature].max() >= corr_threshold
        ]
    )
    return X_train_nonredundant[feat_final].copy(), feat_final


def write_outputs(
    df_filtered: pd.DataFrame,
    feat_final: list[str],
    args: argparse.Namespace,
    summary: dict[str, object],
) -> None:
    filtered_output = Path(args.filtered_output)
    selected_output = Path(args.selected_output)
    features_output = Path(args.features_output)
    summary_output = Path(args.summary_output)

    for path in [filtered_output, selected_output, features_output, summary_output]:
        path.parent.mkdir(parents=True, exist_ok=True)

    df_filtered.to_csv(filtered_output, index=False)

    existing_meta_cols = [col for col in META_COLS if col in df_filtered.columns]
    selected_cols = existing_meta_cols + LABEL_COLS + feat_final
    df_filtered[selected_cols].to_csv(selected_output, index=False)

    pd.DataFrame(
        {
            "feature_code": feat_final,
            "selection_order": range(1, len(feat_final) + 1),
        }
    ).to_csv(features_output, index=False)

    summary_output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_feature_selection(args: argparse.Namespace) -> None:
    np.random.seed(args.random_state)

    df = apply_column_aliases(pd.read_csv(args.input))
    validate_columns(df, LABEL_COLS + FEATURE_COLS)

    df_filtered = remove_label_outliers(df, LABEL_COLS, args.zscore_threshold)
    print(f"Rows kept after z-score filtering: {len(df_filtered)}")
    print(f"Rows removed: {len(df) - len(df_filtered)}")

    X = df_filtered[FEATURE_COLS]
    y = df_filtered[LABEL_COLS]
    print(f"Total feature count: {X.shape[1]}")

    X_train, _X_test, y_train, _y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(f"Training samples: {X_train.shape[0]}, test samples: {_X_test.shape[0]}")

    X_train_var, feat_nonzero, feat_highvar = select_by_variance(
        X_train,
        args.variance_threshold,
    )
    print(f"Features after removing zero variance: {len(feat_nonzero)}")
    print(
        "Features after removing variance "
        f"< {args.variance_threshold}: {len(feat_highvar)}"
    )

    X_train_mi, feat_mi, _mi_scores = select_by_mutual_information(
        X_train_var,
        y_train,
        args.mi_top_k,
        args.random_state,
    )
    print(f"Features after mutual information filtering: {len(feat_mi)}")

    X_train_nonredundant, feat_nonredundant, dropped_redundant = (
        remove_feature_redundancy(
            X_train_mi,
            y_train,
            feat_mi,
            LABEL_COLS,
            args.feature_corr_threshold,
        )
    )
    print(
        "Features after removing redundant correlations "
        f"(|corr| >= {args.feature_corr_threshold}): {len(feat_nonredundant)}"
    )

    _X_train_final, feat_final = select_by_label_correlation(
        X_train_nonredundant,
        y_train,
        feat_nonredundant,
        LABEL_COLS,
        args.label_corr_threshold,
    )
    print(
        "Features after Pearson-label filtering "
        f"(thr={args.label_corr_threshold}): {len(feat_final)}"
    )
    print("Selected features:", feat_final)

    summary = {
        "input": args.input,
        "random_state": args.random_state,
        "test_size": args.test_size,
        "zscore_threshold": args.zscore_threshold,
        "variance_threshold": args.variance_threshold,
        "mutual_information_top_k": args.mi_top_k,
        "feature_corr_threshold": args.feature_corr_threshold,
        "label_corr_threshold": args.label_corr_threshold,
        "rows_original": int(len(df)),
        "rows_after_zscore_filter": int(len(df_filtered)),
        "features_original": int(X.shape[1]),
        "features_after_zero_variance": int(len(feat_nonzero)),
        "features_after_low_variance": int(len(feat_highvar)),
        "features_after_mutual_information": int(len(feat_mi)),
        "features_after_redundancy_filter": int(len(feat_nonredundant)),
        "features_final": int(len(feat_final)),
        "dropped_redundant_features": dropped_redundant,
        "selected_features": feat_final,
    }
    write_outputs(df_filtered, feat_final, args, summary)

    print("Generated files:")
    print(f"  - {args.filtered_output}")
    print(f"  - {args.selected_output}")
    print(f"  - {args.features_output}")
    print(f"  - {args.summary_output}")


def main() -> None:
    run_feature_selection(parse_args())


if __name__ == "__main__":
    main()
