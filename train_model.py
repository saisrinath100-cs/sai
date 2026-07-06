"""
Train the ER Wait Time Prediction models (leakage-safe).
Only uses features known at or before triage — nothing determined
during/after the physician visit (no IV, blood tests, imaging, procedures,
diagnoses, or specialist-on-duty flags).
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
import joblib

DATA_PATH = "/mnt/user-data/uploads/ER_WaitTime_Cleaned_Dataset__1_.xlsx"

FEATURES = [
    "Visit Month (Num)", "Day of Week (Num)", "Arrival Hour (0-23)",
    "Is Weekend (0/1)", "Is Night (0/1)", "Is Peak Hour (0/1)",
    "Is Ambulance (0/1)", "Age (Years)", "Sex Code",
    "Race/Ethnicity Code", "Payment Type Code", "Immediacy Code",
    "Arrival Mode Code", "Region Code", "Injury Visit (0/1)",
    "Total Chronic Conditions",
]
TARGET = "Wait Time (Minutes)"


def main():
    df = pd.read_excel(DATA_PATH, sheet_name="Cleaned Dataset")
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Baseline: Ridge regression ---
    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(X_train, y_train)
    ridge_pred = ridge.predict(X_test)
    ridge_mae = mean_absolute_error(y_test, ridge_pred)
    ridge_r2 = r2_score(y_test, ridge_pred)

    # --- Improved model: HistGradientBoosting ---
    hgb = HistGradientBoostingRegressor(
        max_iter=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
    )
    hgb.fit(X_train, y_train)
    hgb_pred = hgb.predict(X_test)
    hgb_mae = mean_absolute_error(y_test, hgb_pred)
    hgb_r2 = r2_score(y_test, hgb_pred)

    print(f"Ridge     -> MAE: {ridge_mae:.2f} min | R2: {ridge_r2:.4f}")
    print(f"HistGB    -> MAE: {hgb_mae:.2f} min | R2: {hgb_r2:.4f}")

    # --- Permutation importance (stand-in for SHAP, no internet needed) ---
    perm = permutation_importance(
        hgb, X_test, y_test, n_repeats=8, random_state=42, n_jobs=-1
    )
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "importance": perm.importances_mean,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    bundle = {
        "model": hgb,
        "ridge_model": ridge,
        "features": FEATURES,
        "metrics": {
            "ridge_mae": ridge_mae, "ridge_r2": ridge_r2,
            "hgb_mae": hgb_mae, "hgb_r2": hgb_r2,
        },
        "importance": importance_df,
        "median_wait": float(y.median()),
    }
    joblib.dump(bundle, "/home/claude/dashboard/model_bundle.pkl")
    print("Saved model_bundle.pkl")
    print(importance_df)


if __name__ == "__main__":
    main()
