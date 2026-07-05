"""
02_eda.py
---------
Exploratory Data Analysis on the cleaned dataset.
Produces: summary statistics, missing-value heatmap, target distributions,
correlation matrix, and descriptor distribution plots.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.0)

df = pd.read_csv("../data/cleaned_dataset.csv")
FIG = "../figures/"

NUMERIC_PREDICTORS = [
    "carbonization_temp_C", "bet_surface_area_m2_g", "pore_volume_cm3_g",
    "d002_spacing_A", "id_ig_ratio", "current_density_A_g",
    "cycling_current_density_A_g", "num_cycles", "num_dopant_elements",
]
CATEGORICAL_PREDICTORS = [
    "material_category", "precursor_category", "synthesis_method",
]
TARGETS = ["reversible_capacity_mAh_g", "capacity_retention_percent"]

# 1. Summary statistics table
summary = df[NUMERIC_PREDICTORS + TARGETS].describe().T
summary.to_csv("../outputs/summary_statistics.csv")
print(summary)

# 2. Missing value heatmap
plt.figure(figsize=(10, 6))
cols_show = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS + TARGETS
sns.heatmap(df[cols_show].isna(), cbar=False, yticklabels=False, cmap="rocket_r")
plt.title("Missing Value Map (dark = missing)")
plt.tight_layout()
plt.savefig(FIG + "missing_value_heatmap.png", dpi=150)
plt.close()

# 3. Target distributions
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df["reversible_capacity_mAh_g"].dropna(), kde=True, ax=axes[0], color="#4C72B0")
axes[0].set_title("Reversible Capacity (mAh/g)")
sns.histplot(df["capacity_retention_percent"].dropna(), kde=True, ax=axes[1], color="#DD8452")
axes[1].set_title("Capacity Retention (%)")
plt.tight_layout()
plt.savefig(FIG + "target_distributions.png", dpi=150)
plt.close()

# 4. Correlation matrix (numeric predictors + both targets)
corr_cols = NUMERIC_PREDICTORS + TARGETS
corr = df[corr_cols].corr(method="pearson")
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Correlation Matrix (Pearson)")
plt.tight_layout()
plt.savefig(FIG + "correlation_matrix.png", dpi=150)
plt.close()
corr.to_csv("../outputs/correlation_matrix.csv")

# 5. Descriptor distributions
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, col in zip(axes.flat, NUMERIC_PREDICTORS):
    sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#55A868")
    ax.set_title(col)
plt.tight_layout()
plt.savefig(FIG + "descriptor_distributions.png", dpi=150)
plt.close()

# 6. Categorical predictor counts
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, CATEGORICAL_PREDICTORS):
    order = df[col].value_counts().index
    sns.countplot(y=df[col], order=order, ax=ax, palette="viridis")
    ax.set_title(col)
plt.tight_layout()
plt.savefig(FIG + "categorical_counts.png", dpi=150)
plt.close()

print("EDA figures written to ../figures/")
