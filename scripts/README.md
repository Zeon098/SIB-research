# SIB Hard-Carbon ML Pipeline

Run in this order (from inside the `scripts/` folder):

```bash
pip install pandas numpy scikit-learn matplotlib seaborn shap xgboost openpyxl

python 01_data_cleaning.py    # raw xlsx -> ../data/cleaned_dataset.csv
python 02_eda.py              # -> ../figures/*.png, ../outputs/summary_statistics.csv
python 03_modeling.py         # -> ../outputs/*_model_metrics.csv, *_feature_importance.csv
                               # -> ../figures/*_shap_summary.png, etc.
```

## Folder layout
```
project/
├── data/
│   ├── raw_renamed.csv         # raw file with corrected column names (no cleaning)
│   └── cleaned_dataset.csv     # analysis-ready, cleaned dataset
├── figures/                    # all PNG charts (EDA + model interpretation)
├── outputs/                    # metrics, importance tables, data quality report,
│                                # and the final Word report
└── scripts/
    ├── 01_data_cleaning.py
    ├── 02_eda.py
    └── 03_modeling.py
```

## Two targets modeled
1. `reversible_capacity_mAh_g` — the primary target specified in the project brief.
2. `capacity_retention_percent` — added per your note; the brief only listed
   reversible capacity, but the same full pipeline (cleaning → EDA → modeling →
   SHAP interpretation) is applied to capacity retention as well.

## Key modeling notes
- Small-sample dataset (43–49 rows): 5-fold CV is used for all models, plus a
  held-out 20% test split for the Random Forest (used for interpretation plots).
- Categorical descriptors are one-hot encoded; numeric descriptors are
  median-imputed + standardized, all inside an sklearn `Pipeline` /
  `ColumnTransformer` to avoid leakage.
- Interpretation uses three complementary views: Random Forest impurity-based
  importance, permutation importance, and SHAP (TreeExplainer) — see the
  accompanying report for how to read them together.
- `Dopant Concentration` from the project brief is not present as a clean
  column in the supplied Excel file and is therefore excluded from modeling.
