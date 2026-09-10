# DFT-based Machine-Learning for the Rational Design of Magnetocaloric High-Entropy Alloys

This repository contains the machine-learning workflow used to predict and interpret structural, magnetic, and energetic properties of MMX materials using Magpie descriptors, XGBoost, and SHAP.

The workflow covers descriptor generation, feature selection, SHAP-assisted feature refinement, final XGBoost training, and SHAP data export for figure preparation.

## Repository Structure

```text
.
├─ config/
│  ├─ final_22_features.csv
│  ├─ initial_29_features.csv
│  └─ xgb_best_params_after_shap_22.json
├─ src/
│  ├─ generate_magpie_features.py
│  ├─ select_features.py
│  ├─ shap_feature_selection.py
│  ├─ optimize_xgb_after_shap.py
│  ├─ select_pareto_params.py
│  ├─ train_model.py
│  ├─ final_shap_analysis.py
│  ├─ export_best_params.py
│  └─ model_utils.py
├─ requirements.txt
└─ .gitignore
```

## Data and Code Availability

The curated dataset used in this study is available through the idUS repository: https://doi.org/10.12795/11441/186086. The raw data file is not included in this repository.

This software release is archived in idUS at: https://doi.org/10.12795/11441/186089.


Expected raw input:

```text
mmx_470_compositions_dft_properties.csv
```

The input table must contain a `Compound` column for Magpie descriptor generation. The later modeling scripts expect the processed table:

```text
Parameters_MMX_with_features_filtered.csv
```

## Installation

```bash
pip install -r requirements.txt
```

## Workflow

### 1. Generate Magpie Features

```bash
python src/generate_magpie_features.py
```

Input:

```text
mmx_470_compositions_dft_properties.csv
```

Outputs:

```text
Parameters_MMX_with_features.csv
feature_code_mapping.xlsx
```

`feature_code_mapping.xlsx` maps the original Magpie descriptor names to compact feature codes such as `F_11_5`.

If the CSV is encoded as `latin1`, run:

```bash
python src/generate_magpie_features.py --input mmx_470_compositions_dft_properties.csv --encoding latin1
```

### 2. Initial Feature Selection

```bash
python src/select_features.py
```

This step applies label z-score filtering, variance filtering, mutual information filtering, feature-feature Pearson redundancy removal, and feature-label Pearson filtering.

Outputs:

```text
Parameters_MMX_with_features_filtered.csv
Parameters_MMX_selected_features.csv
selected_features.csv
feature_selection_summary.json
```

### 3. SHAP-based Feature Selection

```bash
python src/shap_feature_selection.py --params-json path/to/initial_xgb_params.json
```

This step computes SHAP values using the initially optimized XGBoost model and exports SHAP importance tables. It uses the publication initial feature set in `config/initial_29_features.csv` and was used to identify the final 22-feature set. The initial Optuna study file is not included in this repository; provide either an initial parameter JSON file or a local Optuna study file if you want to rerun this exact selection step.

Final feature list:

```text
config/initial_29_features.csv
config/final_22_features.csv
```

### 4. XGBoost Optimization After SHAP Selection

```bash
python src/optimize_xgb_after_shap.py --features-csv config/final_22_features.csv
```

Outputs:

```text
optuna_study_xgb_multioutput_regression_only_afshap_22.pkl
pareto_trials_summary_xgb_regression_only_afshap_22.csv
```

These generated files are ignored by Git because they can be regenerated.

### 5. Select Final Pareto Parameters

```bash
python src/select_pareto_params.py
```

The final Pareto solution is selected using:

```text
combined_nm = 0.8 * mean_nmae + 0.2 * max_nmae
```

Output:

```text
config/xgb_best_params_after_shap_22.json
```

This parameter file is included in the repository so the final model can be reproduced without uploading the Optuna study file.

### 6. Train Final Model

```bash
python src/train_model.py --features-csv config/final_22_features.csv --params-json config/xgb_best_params_after_shap_22.json
```

Outputs:

```text
models/final_xgb_multioutput.joblib
outputs/metrics/final_train_metrics.csv
outputs/metrics/final_test_metrics.csv
```

### 7. Final SHAP Analysis

```bash
python src/final_shap_analysis.py
```

This script trains the final XGBoost model using the 22 selected features, computes SHAP values for the final regression targets, and exports plotting source tables plus default example figures.

Outputs:

```text
results/shap_source_data/
figures/shap_examples/
figures/shap_examples_vector/
```

The Python figures are included as default examples for quick inspection.

## Final Model Inputs

Final features:

```text
config/final_22_features.csv
```

Final XGBoost parameters:

```text
config/xgb_best_params_after_shap_22.json
```

Final SHAP targets include structural, magnetic, energetic, and derived quantities:

```text
volume_ort
m_tot(mu_B)_ort
E(eV)_hex
volume_hex
m_tot(mu_B)_hex
E(eV)_ort
delta_E
delta_V_ratio
E_f(eV)_hex
E_f(eV)_ort
```

## Citation

If you use this code, please cite:

```text
Cui, Z., Romero-Muñiz, C., Law, J.Y. et al. DFT-based machine-learning for the rational design of magnetocaloric high-entropy alloys. Nat Commun (2026). https://doi.org/10.1038/s41467-026-77123-w.
```

```text
Cui, Z.; Romero-Muniz, C.; Law, J. Y.; Franco Garcia, V. Software for DFT-based machine learning and SHAP analysis of MM'X alloys. idUS. https://doi.org/10.12795/11441/186089 (2026).
```

The associated dataset is available at:

```text
Cui, Z.; Romero-Muniz, C.; Law, J. Y.; Franco Garcia, V. Curated dataset of 470 MM'X alloy compositions and DFT-related properties. idUS. https://doi.org/10.12795/11441/186086 (2026).
```

## Notes

Generated data, Optuna study files, trained models, SHAP value tables, and figure output folders are excluded from Git by `.gitignore`. They can be regenerated using the scripts above.
