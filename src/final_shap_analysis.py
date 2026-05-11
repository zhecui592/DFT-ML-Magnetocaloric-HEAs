"""Final SHAP analysis for the fixed 22-feature XGBoost model.

The script exports source tables for downstream plotting and generates default
SHAP example figures for quick visual inspection. Manuscript figures may be
prepared separately from the exported source data.
"""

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
    FINAL_22_FEATURE_COLS,
    RANDOM_STATE,
    apply_column_aliases,
    load_feature_list,
    load_xgb_params,
    safe_filename,
    validate_columns,
)


DEFAULT_INPUT = "Parameters_MMX_with_features_filtered.csv"
DEFAULT_FEATURES = "config/final_22_features.csv"
DEFAULT_PARAMS = "config/xgb_best_params_after_shap_22.json"
DEFAULT_STUDY = "optuna_study_xgb_multioutput_regression_only_afshap_22.pkl"
DEFAULT_FIG_DIR = "figures/shap_examples"
DEFAULT_VECTOR_DIR = "figures/shap_examples_vector"
DEFAULT_SOURCE_DIR = "results/shap_source_data"

REG_LABELS = [
    "volume_ort",
    "m_tot(mu_B)_ort",
    "E(eV)_hex",
    "volume_hex",
    "m_tot(mu_B)_hex",
    "E(eV)_ort",
    "delta_E",
    "delta_V_ratio",
    "E_f(eV)_hex",
    "E_f(eV)_ort",
]

DERIVED_LABEL_SOURCES = {
    "delta_E": "E_dif(eV)",
    "delta_V_ratio": "V_dif/V(%)",
}

KEY_TARGETS = [
    "E_f(eV)_ort",
    "m_tot(mu_B)_ort",
    "E_f(eV)_hex",
    "m_tot(mu_B)_hex",
    "delta_E",
    "delta_V_ratio",
]

DISPLAY_LABELS = {
    "volume_ort": r"$V^{\mathrm{ort}}$",
    "volume_hex": r"$V^{\mathrm{hex}}$",
    "m_tot(mu_B)_ort": r"$m^{\mathrm{ort}}$",
    "m_tot(mu_B)_hex": r"$m^{\mathrm{hex}}$",
    "E(eV)_ort": r"$E^{\mathrm{ort}}$",
    "E(eV)_hex": r"$E^{\mathrm{hex}}$",
    "E_f(eV)_ort": r"$E_f^{\mathrm{ort}}$",
    "E_f(eV)_hex": r"$E_f^{\mathrm{hex}}$",
    "delta_E": r"$\Delta E$",
    "delta_V_ratio": r"$\Delta V_{\mathrm{ratio}}$",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run final SHAP analysis and export source data plus default example figures."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--features-csv", default=DEFAULT_FEATURES)
    parser.add_argument("--feature-column", default="feature_code")
    parser.add_argument("--params-json", default=DEFAULT_PARAMS)
    parser.add_argument("--study-path", default=None)
    parser.add_argument("--pareto-index", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--fig-dir", default=DEFAULT_FIG_DIR)
    parser.add_argument("--vector-dir", default=DEFAULT_VECTOR_DIR)
    parser.add_argument("--source-dir", default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--top-k-global", type=int, default=15)
    parser.add_argument("--show-figs", action="store_true")
    return parser.parse_args()


def pretty_target(label: str) -> str:
    return DISPLAY_LABELS.get(label, label)


def save_figure(fig: plt.Figure, name_base: str, fig_dir: Path, vector_dir: Path) -> None:
    png_path = fig_dir / f"{name_base}.png"
    svg_path = vector_dir / f"{name_base}.svg"
    pdf_path = vector_dir / f"{name_base}.pdf"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Saved figure: {png_path}")


def add_derived_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for label, source_col in DERIVED_LABEL_SOURCES.items():
        if source_col not in df.columns:
            raise ValueError(f"Missing source column '{source_col}' for derived label '{label}'.")
        df[label] = df[source_col]
    return df


def train_final_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    xgb_params: dict[str, object],
    test_size: float,
    random_state: int,
) -> tuple[MultiOutputRegressor, pd.DataFrame]:
    X = df[feature_cols].copy()
    y = df[REG_LABELS].copy()
    X_train, _X_test, y_train, _y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    base_model = XGBRegressor(**xgb_params)
    model = MultiOutputRegressor(base_model, n_jobs=-1)
    model.fit(X_train, y_train)
    return model, X_train


def compute_shap_values(estimator: XGBRegressor, X_train: pd.DataFrame) -> np.ndarray:
    try:
        explainer = shap.TreeExplainer(estimator)
        return explainer.shap_values(X_train)
    except Exception:
        explainer = shap.explainers.Tree(estimator)
        return explainer(X_train).values


def export_target_outputs(
    label: str,
    shap_values: np.ndarray,
    X_train: pd.DataFrame,
    feature_cols: list[str],
    source_dir: Path,
    fig_dir: Path,
    vector_dir: Path,
    show_figs: bool,
) -> np.ndarray:
    label_file = safe_filename(label)
    display_label = pretty_target(label)

    pd.DataFrame(shap_values, columns=feature_cols).to_csv(
        source_dir / f"shap_values_{label_file}.csv",
        index=False,
    )

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv(source_dir / f"shap_importance_{label_file}.csv", index=False)

    if label in KEY_TARGETS:
        plt.close("all")
        shap.summary_plot(
            shap_values,
            X_train,
            feature_names=feature_cols,
            show=False,
            max_display=10,
            plot_type="dot",
        )
        fig = plt.gcf()
        axis = plt.gca()
        axis.set_xlabel(f"SHAP value (impact on {display_label})")
        save_figure(fig, f"shap_summary_{label_file}", fig_dir, vector_dir)
        if show_figs:
            plt.show()
        plt.close(fig)

        top_feature = str(importance_df.iloc[0]["feature"])
        plt.close("all")
        shap.dependence_plot(
            top_feature,
            shap_values,
            X_train,
            feature_names=feature_cols,
            show=False,
        )
        fig = plt.gcf()
        save_figure(
            fig,
            f"shap_dependence_{label_file}_{top_feature}",
            fig_dir,
            vector_dir,
        )
        if show_figs:
            plt.show()
        plt.close(fig)

    return mean_abs


def export_global_importance(
    per_target_mean_abs: dict[str, np.ndarray],
    feature_cols: list[str],
    source_dir: Path,
    fig_dir: Path,
    vector_dir: Path,
    top_k: int,
    show_figs: bool,
) -> None:
    all_means = np.vstack(list(per_target_mean_abs.values()))
    global_all = pd.DataFrame(
        {
            "feature": feature_cols,
            "global_mean_abs_shap": all_means.mean(axis=0),
        }
    ).sort_values("global_mean_abs_shap", ascending=False)
    global_all.to_csv(source_dir / "shap_global_importance_all_targets.csv", index=False)

    key_means = np.vstack([per_target_mean_abs[label] for label in KEY_TARGETS])
    global_key = pd.DataFrame(
        {
            "feature": feature_cols,
            "global_mean_abs_shap": key_means.mean(axis=0),
        }
    ).sort_values("global_mean_abs_shap", ascending=False)
    global_key.to_csv(source_dir / "shap_global_importance_key_targets.csv", index=False)

    top_df = global_key.head(top_k).iloc[::-1]
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.barh(top_df["feature"], top_df["global_mean_abs_shap"])
    axis.set_xlabel("Mean |SHAP|")
    axis.set_ylabel("Feature")
    axis.set_title("Global SHAP importance")
    fig.tight_layout()
    save_figure(fig, "shap_global_importance_key_targets", fig_dir, vector_dir)
    if show_figs:
        plt.show()
    plt.close(fig)


def run_final_shap_analysis(args: argparse.Namespace) -> None:
    fig_dir = Path(args.fig_dir)
    vector_dir = Path(args.vector_dir)
    source_dir = Path(args.source_dir)
    for path in [fig_dir, vector_dir, source_dir]:
        path.mkdir(parents=True, exist_ok=True)

    feature_cols = (
        load_feature_list(args.features_csv, args.feature_column)
        if args.features_csv
        else FINAL_22_FEATURE_COLS
    )

    params_json = args.params_json if args.params_json and Path(args.params_json).exists() else None
    study_path = args.study_path
    if params_json is None and study_path is None and Path(DEFAULT_STUDY).exists():
        study_path = DEFAULT_STUDY

    xgb_params = load_xgb_params(params_json, study_path, args.pareto_index)
    xgb_params["n_jobs"] = -1

    df = apply_column_aliases(pd.read_csv(args.input))
    df = add_derived_labels(df)
    validate_columns(df, feature_cols + REG_LABELS)

    model, X_train = train_final_model(
        df,
        feature_cols,
        xgb_params,
        args.test_size,
        args.random_state,
    )

    per_target_mean_abs = {}
    for idx, estimator in enumerate(model.estimators_):
        label = REG_LABELS[idx]
        print(f"[SHAP] Processing target: {label}")
        shap_values = compute_shap_values(estimator, X_train)
        per_target_mean_abs[label] = export_target_outputs(
            label,
            shap_values,
            X_train,
            feature_cols,
            source_dir,
            fig_dir,
            vector_dir,
            args.show_figs,
        )

    export_global_importance(
        per_target_mean_abs,
        feature_cols,
        source_dir,
        fig_dir,
        vector_dir,
        args.top_k_global,
        args.show_figs,
    )

    print("Generated SHAP outputs:")
    print(f"  - {source_dir}")
    print(f"  - {fig_dir}")
    print(f"  - {vector_dir}")


def main() -> None:
    run_final_shap_analysis(parse_args())


if __name__ == "__main__":
    main()
