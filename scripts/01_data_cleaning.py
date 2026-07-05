"""
01_data_cleaning.py
--------------------
Cleans the raw 'SIB_ML_Dataset_Template.xlsx' (sheet: SIB_Anode_Dataset) into a
tidy, analysis-ready CSV for the materials-informatics study on doped hard
carbon anodes for sodium-ion batteries (SIBs).

Handles real-world messiness found in the literature-curated sheet:
  - unit suffixes glued to numbers ("690.3 mAh g-1", "0.3 A/g", "1250 cycles")
  - non-breaking spaces / stray whitespace inside numeric-looking cells
  - percentage columns mixed between fraction (0-1) and percent (0-100) scale
  - free-text categorical columns with inconsistent spelling/capitalisation
  - dual/combined values ("600 & 1400" for a two-stage carbonization temp)

Run:
    python 01_data_cleaning.py
Produces:
    ../data/cleaned_dataset.csv
    ../outputs/data_quality_report.csv
"""

import re
import numpy as np
import pandas as pd

RAW_PATH = "/mnt/user-data/uploads/SIB_ML_Dataset_Template.xlsx"
OUT_CSV = "../data/cleaned_dataset.csv"
DQ_REPORT = "../outputs/data_quality_report.csv"

# ---------------------------------------------------------------------------
# 1. Load and assign clean column names
#    (the source file has a corrupted header cell that concatenates many
#    column names into a single string; the *data* in that column is really
#    just `material_name`, and the columns after it already have their own
#    correct individual headers)
# ---------------------------------------------------------------------------
COLS = [
    "sample_id", "paper_title", "year", "journal", "doi", "material_name",
    "dopant_type", "material_category", "carbon_precursor", "precursor_category",
    "carbonization_temp_C", "synthesis_method", "bet_surface_area_m2_g",
    "pore_volume_cm3_g", "d002_spacing_A", "id_ig_ratio",
    "initial_discharge_capacity_mAh_g", "initial_charge_capacity_mAh_g",
    "ice_percent", "reversible_capacity_mAh_g", "current_density_A_g",
    "capacity_retention_percent", "num_cycles", "cycling_current_density_A_g",
    "data_source_type",
]

df = pd.read_excel(RAW_PATH, sheet_name="SIB_Anode_Dataset", header=0)
df.columns = COLS
df = df.drop(columns=["data_source_type"])  # constant / metadata, not a predictor


# ---------------------------------------------------------------------------
# 2. Generic numeric-cleaning helper
#    strips units, non-breaking spaces, stray text, "&"-joined dual values
#    (dual values are averaged, e.g. two-stage carbonization "600 & 1400")
# ---------------------------------------------------------------------------
def to_numeric_clean(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).replace("\xa0", " ").strip()
    s = s.replace("%", "")
    # dual values joined with & or , -> average them
    if "&" in s or ("," in s and re.search(r"\d", s)):
        parts = re.split(r"[&,]", s)
        nums = [float(m.group()) for p in parts if (m := re.search(r"-?\d+\.?\d*", p))]
        return float(np.mean(nums)) if nums else np.nan
    m = re.search(r"-?\d+\.?\d*", s)
    return float(m.group()) if m else np.nan


NUMERIC_COLS = [
    "carbonization_temp_C", "bet_surface_area_m2_g", "pore_volume_cm3_g",
    "d002_spacing_A", "id_ig_ratio", "initial_discharge_capacity_mAh_g",
    "initial_charge_capacity_mAh_g", "ice_percent", "reversible_capacity_mAh_g",
    "current_density_A_g", "capacity_retention_percent", "num_cycles",
    "cycling_current_density_A_g",
]
for c in NUMERIC_COLS:
    df[c] = df[c].apply(to_numeric_clean)

# ---------------------------------------------------------------------------
# 3. Fix percentage-scale columns: some entries were recorded as a fraction
#    (0-1) and others as a percentage (0-100). Standardize everything to
#    percent (0-100). A value <= 1 is assumed to be a fraction (multiply by
#    100); a value > 1 is assumed already a percent.
# ---------------------------------------------------------------------------
for c in ["ice_percent", "capacity_retention_percent"]:
    df[c] = df[c].apply(lambda v: v * 100 if pd.notna(v) and v <= 1 else v)

# A retention/ICE of exactly 0% is not physically meaningful for a cycled
# cell reported in a paper -> most likely a data-entry placeholder. Treat as missing.
df.loc[df["capacity_retention_percent"] == 0, "capacity_retention_percent"] = np.nan


# ---------------------------------------------------------------------------
# 4. Normalize free-text categorical columns into a smaller set of
#    scientifically meaningful buckets
# ---------------------------------------------------------------------------
def clean_text(s):
    if pd.isna(s):
        return np.nan
    return re.sub(r"\s+", " ", str(s).replace("\xa0", " ")).strip()


def map_material_category(s):
    if pd.isna(s):
        return np.nan
    s = clean_text(s).lower()
    if "undoped" in s:
        return "Undoped"
    if "transition metal" in s and "non metal" in s:
        return "Metal + Non-metal Co-doped"
    if "metalloid" in s:
        return "Metalloid-doped"
    if "enzyme" in s:
        return "Enzyme-treated"
    if "co-" in s or "co doped" in s or "co- doped" in s:
        if "non-metal" in s or "non metal" in s:
            return "Non-metal Co-doped"
        return "Co-doped"
    if "non-metal" in s or "non metal" in s:
        return "Non-metal-doped"
    if "metal" in s:
        return "Metal-doped"
    return clean_text(s).title()


def map_precursor_category(s):
    if pd.isna(s):
        return np.nan
    s = clean_text(s).lower()
    if "fossil" in s or "petroleum" in s or "coal" in s:
        return "Fossil-derived"
    if "biopolymer" in s:
        return "Biopolymer-derived"
    if "biomass" in s and ("organic" in s or "molecule" in s or "biomolecule" in s):
        return "Biomass + Organic Mixed"
    if "biomass" in s:
        return "Biomass-derived"
    if "organic" in s or "polymer" in s or "synthetic" in s:
        return "Synthetic Organic/Polymer"
    return "Other/Unclassified"


def map_synthesis_method(s):
    if pd.isna(s):
        return np.nan
    s = clean_text(s).lower()
    if "pre-oxidation" in s or "preoxidation" in s or "pre oxidation" in s:
        return "Pre-oxidation + Carbonization"
    if "two-step" in s or "two step" in s:
        return "Two-step Carbonization"
    if "template" in s or "molten salt" in s:
        return "Templating-assisted"
    if "hydrothermal" in s or "hydorthermal" in s:
        return "Hydrothermal-assisted"
    if "ball milling" in s and "carbon" in s:
        return "Ball Milling + Calcination/Carbonization"
    if "pyrolysis" in s:
        return "Pyrolysis"
    if "carbonization" in s:
        return "Direct Carbonization"
    return "Other"


def map_dopant_element_count(s):
    """Count how many distinct dopant elements are mentioned (0 = undoped)."""
    if pd.isna(s):
        return np.nan
    s = clean_text(s).lower()
    if "undoped" in s:
        return 0
    # count element-like tokens separated by common connectors
    tokens = re.split(r"and|,|&|/|\+", s)
    tokens = [t for t in tokens if re.search(r"[a-z]", t)]
    return max(1, len(tokens))


df["material_category"] = df["material_category"].apply(map_material_category)
df["precursor_category"] = df["precursor_category"].apply(map_precursor_category)
df["synthesis_method"] = df["synthesis_method"].apply(map_synthesis_method)
df["dopant_type"] = df["dopant_type"].apply(clean_text)
df["carbon_precursor"] = df["carbon_precursor"].apply(clean_text)
df["num_dopant_elements"] = df["dopant_type"].apply(map_dopant_element_count)

# ---------------------------------------------------------------------------
# 5. Drop exact duplicate rows, sanity-check ranges
# ---------------------------------------------------------------------------
before = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c != "sample_id"])
after = len(df)

# physically implausible values -> NaN (defensive check)
df.loc[df["d002_spacing_A"] < 3.0, "d002_spacing_A"] = np.nan
df.loc[df["capacity_retention_percent"] > 100, "capacity_retention_percent"] = np.nan

# ---------------------------------------------------------------------------
# 6. Save cleaned dataset
# ---------------------------------------------------------------------------
df.to_csv(OUT_CSV, index=False)
print(f"Cleaned dataset saved to {OUT_CSV}  (rows: {before} -> {after})")

# ---------------------------------------------------------------------------
# 7. Data Quality Report
# ---------------------------------------------------------------------------
dq_rows = []
for c in df.columns:
    n_missing = df[c].isna().sum()
    dq_rows.append({
        "column": c,
        "dtype": "numeric" if pd.api.types.is_numeric_dtype(df[c]) else "categorical",
        "n_missing": n_missing,
        "pct_missing": round(100 * n_missing / len(df), 1),
        "n_unique": df[c].nunique(dropna=True),
    })
dq_df = pd.DataFrame(dq_rows)
dq_df.to_csv(DQ_REPORT, index=False)
print(f"Data quality report saved to {DQ_REPORT}")
print(dq_df.to_string(index=False))
