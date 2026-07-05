"""
03_modeling.py
---------------
Trains and interprets ML models for BOTH target variables:
    1. Reversible Capacity (mAh/g)      -- primary target
    2. Capacity Retention (%)           -- secondary target

For each target:
    - Linear Regression (baseline)
    - Random Forest Regression
    - Gradient Boosting Regression
    - XGBoost Regression
Evaluated with 5-fold cross-validation (R2, MAE, RMSE) given the small
sample size (~45-49 rows). Interpretation via Random Forest feature
importance, permutation importance, and SHAP.

Outputs (per target, files prefixed with the target name):
    ../outputs/<target>_model_metrics.csv
    ../outputs/<target>_feature_importance.csv
    ../figures/<target>_feature_importance.png
    ../figures/<target>_permutation_importance.png
    ../figures/<target>_shap_summary.png
    ../figures/<target>_pred_vs_actual.png
    ../figures/<target>_residuals.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

RANDOM_STATE = 42
FIG = "../figures/"
OUT = "../outputs/"

df = pd.read_csv("../data/cleaned_dataset.csv")

NUMERIC_PREDICTORS = [
    "carbonization_temp_C", "bet_surface_area_m2_g", "pore_volume_cm3_g",
    "d002_spacing_A", "id_ig_ratio", "num_dopant_elements",
]
CATEGORICAL_PREDICTORS = [
    "material_category", "precursor_category", "synthesis_method",
]

TARGET_CONFIG = {
    "reversible_capacity_mAh_g": {
        "label": "Reversible Capacity (mAh/g)",
        "extra_numeric": ["current_density_A_g", "num_cycles"],
    },
    "capacity_retention_percent": {
        "label": "Capacity Retention (%)",
        "extra_numeric": ["cycling_current_density_A_g", "num_cycles"],
    },
}


def build_pipeline(model, numeric_cols, categorical_cols):
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_cols),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def get_feature_names(pipeline, numeric_cols, categorical_cols):
    ohe = pipeline.named_steps["pre"].named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(ohe.get_feature_names_out(categorical_cols))
    return numeric_cols + cat_names


results_all = {}

for target, cfg in TARGET_CONFIG.items():
    print(f"\n{'='*70}\nTARGET: {cfg['label']}\n{'='*70}")

    numeric_cols = NUMERIC_PREDICTORS + cfg["extra_numeric"]
    categorical_cols = CATEGORICAL_PREDICTORS
    feature_cols = numeric_cols + categorical_cols

    data = df.dropna(subset=[target]).copy()
    X = data[feature_cols]
    y = data[target]
    print(f"Samples available for this target: {len(data)}")

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                 random_state=RANDOM_STATE, verbosity=0),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}

    metric_rows = []
    for name, model in models.items():
        pipe = build_pipeline(model, numeric_cols, categorical_cols)
        cvres = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
        metric_rows.append({
            "model": name,
            "R2_mean": round(cvres["test_r2"].mean(), 3),
            "R2_std": round(cvres["test_r2"].std(), 3),
            "MAE_mean": round(-cvres["test_mae"].mean(), 2),
            "RMSE_mean": round(-cvres["test_rmse"].mean(), 2),
        })
    metrics_df = pd.DataFrame(metric_rows).sort_values("R2_mean", ascending=False)
    metrics_df.to_csv(f"{OUT}{target}_model_metrics.csv", index=False)
    print(metrics_df.to_string(index=False))

    # ---- Fit the Random Forest (interpretable, typically best for this data) on
    # a train/test split for prediction-quality plots, and on full data for
    # feature-importance / SHAP interpretation.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    rf_pipe = build_pipeline(
        RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE),
        numeric_cols, categorical_cols)
    rf_pipe.fit(X_train, y_train)
    y_pred = rf_pipe.predict(X_test)

    test_r2 = r2_score(y_test, y_pred)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Held-out test set (Random Forest): R2={test_r2:.3f}, MAE={test_mae:.2f}, RMSE={test_rmse:.2f}")

    # Predicted vs Actual
    plt.figure(figsize=(5.5, 5.5))
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "k--", lw=1)
    plt.scatter(y_test, y_pred, color="#4C72B0", edgecolor="k", s=60)
    plt.xlabel(f"Experimental {cfg['label']}")
    plt.ylabel(f"Predicted {cfg['label']}")
    plt.title(f"Predicted vs Experimental\n(Random Forest, R2={test_r2:.2f})")
    plt.tight_layout()
    plt.savefig(f"{FIG}{target}_pred_vs_actual.png", dpi=150)
    plt.close()

    # Residuals
    residuals = y_test.values - y_pred
    plt.figure(figsize=(5.5, 4.5))
    plt.scatter(y_pred, residuals, color="#C44E52", edgecolor="k", s=60)
    plt.axhline(0, color="k", ls="--", lw=1)
    plt.xlabel(f"Predicted {cfg['label']}")
    plt.ylabel("Residual (Experimental - Predicted)")
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig(f"{FIG}{target}_residuals.png", dpi=150)
    plt.close()

    # ---- Refit RF on ALL available data for the interpretation plots ----
    rf_full = build_pipeline(
        RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE),
        numeric_cols, categorical_cols)
    rf_full.fit(X, y)
    feat_names = get_feature_names(rf_full, numeric_cols, categorical_cols)

    # Feature importance (impurity-based)
    importances = rf_full.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({"feature": feat_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=False)
    imp_df.to_csv(f"{OUT}{target}_feature_importance.csv", index=False)

    plt.figure(figsize=(8, 6))
    top = imp_df.head(15)
    plt.barh(top["feature"][::-1], top["importance"][::-1], color="#55A868")
    plt.xlabel("Random Forest Feature Importance")
    plt.title(f"Feature Importance — {cfg['label']}")
    plt.tight_layout()
    plt.savefig(f"{FIG}{target}_feature_importance.png", dpi=150)
    plt.close()

    # Permutation importance (more reliable than impurity-based for mixed types)
    X_transformed = rf_full.named_steps["pre"].transform(X)
    perm = permutation_importance(
        rf_full.named_steps["model"], X_transformed, y,
        n_repeats=30, random_state=RANDOM_STATE)
    perm_df = pd.DataFrame({
        "feature": feat_names,
        "perm_importance_mean": perm.importances_mean,
        "perm_importance_std": perm.importances_std,
    }).sort_values("perm_importance_mean", ascending=False)
    perm_df.to_csv(f"{OUT}{target}_permutation_importance.csv", index=False)

    plt.figure(figsize=(8, 6))
    top_p = perm_df.head(15)
    plt.barh(top_p["feature"][::-1], top_p["perm_importance_mean"][::-1],
             xerr=top_p["perm_importance_std"][::-1], color="#DD8452")
    plt.xlabel("Permutation Importance (decrease in R2)")
    plt.title(f"Permutation Importance — {cfg['label']}")
    plt.tight_layout()
    plt.savefig(f"{FIG}{target}_permutation_importance.png", dpi=150)
    plt.close()

    # SHAP summary
    explainer = shap.TreeExplainer(rf_full.named_steps["model"])
    shap_values = explainer.shap_values(X_transformed)
    plt.figure()
    shap.summary_plot(shap_values, X_transformed, feature_names=feat_names, show=False)
    plt.title(f"SHAP Summary — {cfg['label']}")
    plt.tight_layout()
    plt.savefig(f"{FIG}{target}_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    results_all[target] = {
        "metrics": metrics_df,
        "importance": imp_df,
        "permutation": perm_df,
        "test_r2": test_r2, "test_mae": test_mae, "test_rmse": test_rmse,
        "n_samples": len(data),
    }

print("\nAll modeling outputs written to ../outputs/ and ../figures/")
