# Non-Invasive Renal Function (eGFR) Prediction from ECG & HRV Features

## 📌 Project Overview
This repository presents a machine learning regression pipeline designed to estimate Estimated Glomerular Filtration Rate (**eGFR**) using physiological features derived from electrocardiogram (**ECG**) and heart rate variability (**HRV**) signals. Evaluated on large-scale clinical datasets (**MIMIC-IV** for model development and **MIMIC-III** for external validation), the framework demonstrates strong cross-database generalization and clinical interpretability.

### Key Performance Metrics

| Metric | Value | Description |
| :--- | :---: | :--- |
| **R² Score** | **0.76** | Explained variance on eGFR estimation |
| **RMSE** | **11.68** | Root Mean Squared Error |
| **MAE** | **9.29** | Mean Absolute Error |

---

## 🛠️ Methodology & Pipeline Architecture

```text
[ECG/HRV Physiological Features & Clinical Labs]
                     │
                     ▼
[Cohort Filtering: Retain Stable Renal Function (eGFR_cv < 0.2)]
                     │
                     ▼
[Data Cleaning & Feature Engineering (Subject Aggregation, age², Median Imputation)]
                     │
                     ▼
[Patient-Level GroupKFold Split (Preventing Data Leakage)]
                     │
                     ▼
[Feature Selection (SelectKBest + f_regression) & Target Transform (log1p)]
                     │
                     ▼
[Model Training & Tuning (CatBoostRegressor + Optuna + Early Stopping)]
                     │
                     ▼
[Inverse Transform (expm1) & Clinical Interpretability (SHAP)]
```

### Core Technical Highlights
1. **Label Denoising via Coefficient of Variation (`eGFR_cv < 0.2`)**:
   In acute care settings (ICU), rapid physiological fluctuations and fluid resuscitation cause severe short-term shifts in serum creatinine and eGFR. Filtering for clinically stable cohorts (`eGFR_cv < 0.2`) eliminates acute label noise and enables the model to learn true baseline cardio-renal associations.
2. **Strict Data Leakage Prevention**:
   Implemented patient-level **`GroupKFold`** cross-validation grouped by `subject_id` to ensure zero overlap of patient records between training and validation sets.
3. **Feature Engineering & Automated Selection**:
   Aggregated subject-level statistical descriptors (`mean`, `std`) across time-domain HRV, RR-interval, and PQRST morphological features, augmented with non-linear demographic terms (`age²`). Applied **`SelectKBest` (`f_regression`)** jointly tuned via **`Optuna`** to eliminate high-dimensional noise.
4. **Target Skewness Handling & Post-Processing**:
   Applied `log1p` transformation to stabilize right-skewed eGFR distributions during `CatBoostRegressor` training, followed by `expm1` inverse transformation and physiological range clipping (`[0, 200]`).
5. **Explainable AI (`SHAP`)**:
   Utilized SHAP values to quantify individual feature contributions, identifying key autonomic and ECG morphological biomarkers driving renal function predictions.

---

## 💻 Tech Stack & Dependencies
* **Language:** Python 3.12
* **Machine Learning & Optimization:** `CatBoost`, `Optuna`, `Scikit-learn`
* **Data Processing & Explainability:** `Pandas`, `NumPy`, `SHAP`

```bash
pip install numpy pandas scikit-learn catboost optuna shap
```

---

## 📚 Data Availability & Disclaimer
* **Datasets:** Benchmark experiments utilize publicly available de-identified clinical databases (**MIMIC-IV** and **MIMIC-III**) accessible via [PhysioNet](https://physionet.org) upon completion of credentialed training.
* **Note:** No raw patient data or proprietary code is included in this repository.
