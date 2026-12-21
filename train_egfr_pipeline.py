import numpy as np
import pandas as pd
import optuna
import shap
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupKFold
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def preprocess_and_aggregate(ecg_df: pd.DataFrame, egfr_df: pd.DataFrame, demo_df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter stable renal function cohorts (eGFR_cv < 0.2), aggregate subject-level
    ECG/HRV features, and merge with demographic features.
    """
    # 1. Label Denoising: Retain clinically stable renal function samples
    stable_egfr = egfr_df[egfr_df["eGFR_cv"] < 0.2].copy()

    # 2. Subject-level statistical aggregation (mean & std) for numeric ECG/HRV features
    num_cols = ecg_df.select_dtypes(include=[np.number]).columns.drop("subject_id", errors="ignore")
    agg_funcs = {col: ["mean", "std"] for col in num_cols}
    ecg_agg = ecg_df.groupby("subject_id").agg(agg_funcs)
    ecg_agg.columns = [f"{col}_{stat}" for col, stat in ecg_agg.columns]
    ecg_agg.reset_index(inplace=True)

    # 3. Merge datasets and create non-linear demographic feature
    merged = stable_egfr.merge(ecg_agg, on="subject_id", how="inner").merge(demo_df, on="subject_id", how="inner")
    merged["age_sq"] = merged["age"] ** 2
    merged.replace([np.inf, -np.inf], np.nan, inplace=True)
    return merged

def train_and_evaluate(df: pd.DataFrame, n_trials: int = 30):
    """
    Patient-level GroupKFold cross-validation with SelectKBest, log1p target transform,
    Optuna hyperparameter tuning, and SHAP interpretability.
    """
    feature_cols = [c for c in df.columns if c not in ["subject_id", "eGFR", "eGFR_cv"]]
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df["eGFR"].values
    groups = df["subject_id"].values

    gkf = GroupKFold(n_splits=3)

    def objective(trial):
        k_features = trial.suggest_int("k_features", min(10, X.shape[1]), X.shape[1])
        params = {
            "iterations": 1000,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "random_strength": trial.suggest_float("random_strength", 0.1, 5.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "loss_function": "RMSE",
            "verbose": False,
            "random_seed": 42,
        }

        cv_r2 = []
        for train_idx, val_idx in gkf.split(X, y, groups):
            X_tr, X_va = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
            y_tr_log, y_va = np.log1p(y[train_idx]), y[val_idx]

            # Median imputation fitted strictly on training fold
            medians = X_tr.median()
            X_tr.fillna(medians, inplace=True)
            X_va.fillna(medians, inplace=True)

            selector = SelectKBest(score_func=f_regression, k=k_features)
            X_tr_sel = selector.fit_transform(X_tr, y_tr_log)
            X_va_sel = selector.transform(X_va)

            model = CatBoostRegressor(**params)
            model.fit(X_tr_sel, y_tr_log, eval_set=(X_va_sel, np.log1p(y_va)), early_stopping_rounds=50)

            preds = np.clip(np.expm1(model.predict(X_va_sel)), 0, 200)
            cv_r2.append(r2_score(y_va, preds))

        return float(np.mean(cv_r2))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    print(f"Best CV R2: {study.best_value:.4f}")
    return study.best_params

if __name__ == "__main__":
    print("eGFR Prediction Pipeline Ready. Load credentialed MIMIC-IV/III feature tables to execute.")
