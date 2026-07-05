const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ImageRun, AlignmentType, ShadingType, BorderStyle, PageBreak
} = require("docx");

const FIG = "../figures/";
const img = (name) => fs.readFileSync(FIG + name);

function h1(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 150 } }); }
function h2(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_2, spacing: { before: 250, after: 120 } }); }
function p(text, opts = {}) { return new Paragraph({ children: [new TextRun({ text, ...opts })], spacing: { after: 120 } }); }
function bullet(text) { return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 60 } }); }
function caption(text) { return new Paragraph({ children: [new TextRun({ text, italics: true, size: 20, color: "555555" })], alignment: AlignmentType.CENTER, spacing: { after: 240 } }); }

function figure(name, width, height, captionText) {
  return [
    new Paragraph({
      children: [new ImageRun({ data: img(name), type: "png", transformation: { width, height } })],
      alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: 60 },
    }),
    caption(captionText),
  ];
}

function cell(text, opts = {}) {
  return new TableCell({
    width: { size: opts.width || 2000, type: WidthType.DXA },
    shading: opts.header ? { type: ShadingType.CLEAR, fill: "2F5496" } : undefined,
    children: [new Paragraph({ children: [new TextRun({ text: String(text), bold: !!opts.header, color: opts.header ? "FFFFFF" : "000000", size: 20 })] })],
  });
}

function table(headers, rows, colWidths) {
  const totalWidth = colWidths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: totalWidth, type: WidthType.DXA },
    columnWidths: colWidths,
    rows: [
      new TableRow({ children: headers.map((hd, i) => cell(hd, { header: true, width: colWidths[i] })) }),
      ...rows.map(r => new TableRow({ children: r.map((v, i) => cell(v, { width: colWidths[i] })) })),
    ],
  });
}

const doc = new Document({
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 } } },
    children: [
      new Paragraph({ children: [new TextRun({ text: "Materials Informatics Report", bold: true, size: 36 })], alignment: AlignmentType.CENTER, spacing: { after: 80 } }),
      new Paragraph({ children: [new TextRun({ text: "Machine Learning–Assisted Identification of Key Material Descriptors Governing Sodium Storage Performance in Doped Hard Carbon Anodes", bold: true, size: 26, color: "2F5496" })], alignment: AlignmentType.CENTER, spacing: { after: 200 } }),
      new Paragraph({ children: [new TextRun({ text: "Targets analyzed: (1) Reversible Capacity (mAh g⁻¹)  and  (2) Capacity Retention (%)", italics: true, size: 22 })], alignment: AlignmentType.CENTER, spacing: { after: 400 } }),

      p("Note on scope: the original project brief specified Reversible Capacity as the sole modeling target, with Capacity Retention flagged as future work. Per your request, this report and the accompanying code extend the full workflow (cleaning → EDA → modeling → interpretation) to both target variables, so both are treated as primary targets here.", { italics: true, color: "555555" }),

      h1("1. Executive Summary"),
      p("This report applies a materials-informatics workflow to a literature-curated dataset of 50 doped hard-carbon anode samples for sodium-ion batteries (SIBs), following the raw file down to 48–49 usable rows after de-duplication. Random Forest, Gradient Boosting, XGBoost and a Linear Regression baseline were trained and cross-validated for two targets: Reversible Capacity (mAh g⁻¹) and Capacity Retention (%). Because the dataset is small (fewer than 50 rows) and assembled from many different papers with different testing protocols, prediction accuracy from all models is modest — this is expected and consistent with the project brief's own framing: the value of this study lies in identifying which descriptors matter, not in achieving a high R²."),
      p("Across both targets, the interlayer spacing (d002, from XRD) and BET surface area consistently emerge as the strongest structural descriptors, alongside cycling current density / cycle number for retention, and dopant/precursor chemistry for reversible capacity. Full details, caveats and figures follow."),

      h1("2. Dataset Overview"),
      p("The dataset was extracted from the 'SIB_Anode_Dataset' sheet of the provided template. Each row corresponds to one hard-carbon material sample reported in a peer-reviewed paper. After cleaning:"),
      bullet("Total usable samples: 48–49 (one fully blank row removed; sample counts differ slightly per target because of missing target values)."),
      bullet("Predictors organized into 4 categories per the project brief: Material (dopant/precursor chemistry), Processing (synthesis method, carbonization temperature), Structural (BET surface area, pore volume, d002 spacing, Raman ID/IG), and Electrochemical Conditions (current density, cycle number)."),
      bullet("Metadata columns (paper title, DOI, journal, year, sample ID) were excluded from modeling, as specified."),
      bullet("IMPORTANT — Dopant Concentration: the project brief lists 'Dopant Concentration' as an intended predictor, but the actual dataset file does not contain a usable numeric concentration column (it is not consistently reported across papers). This descriptor could not be included and is flagged here as a data-collection gap for future versions of the dataset."),

      h2("2.1 Data Quality Report"),
      p("Key data-quality issues found and how they were resolved:"),
      bullet("Unit strings glued to numbers, e.g. '690.3 mAh g⁻¹', '0.3 A/g', '1250 cycles' — numeric value extracted via text parsing."),
      bullet("Percentage columns (Capacity Retention, ICE) mixed fraction (0–1) and percent (0–100) scales across different papers — standardized to a single 0–100% scale."),
      bullet("Free-text categorical fields (dopant type, precursor, synthesis method) had 20–30 inconsistent spellings/phrasings — consolidated into a smaller number of scientifically meaningful categories (e.g. 'Non-metal-doped', 'Non-metal Co-doped', 'Metal-doped', 'Undoped')."),
      bullet("Dual/two-stage values (e.g. carbonization at '600 & 1400 °C') were averaged."),
      bullet("Missing values were imputed only inside the modeling pipeline (median for numeric, most-frequent for categorical) — the raw cleaned CSV retains true missingness for transparency."),
      ...figure("missing_value_heatmap.png", 500, 300, "Figure 1. Missing-value map across predictors and targets (dark = missing). Pore volume has the highest missingness (~55%), reflecting inconsistent reporting of BET pore-volume data across the source papers."),

      h2("2.2 Summary Statistics"),
      table(
        ["Variable", "N", "Mean", "Std", "Min", "Max"],
        [
          ["Carbonization Temp (°C)", "48", "1085", "268", "450", "1700"],
          ["BET Surface Area (m²/g)", "42", "104", "163", "0.5", "892"],
          ["Pore Volume (cm³/g)", "22", "0.088", "0.096", "0.01", "0.45"],
          ["d002 Spacing (Å)", "43", "3.84", "0.16", "3.5", "4.14"],
          ["Raman ID/IG Ratio", "46", "1.37", "0.55", "0.84", "2.87"],
          ["Reversible Capacity (mAh/g)", "48", "285.3", "111.4", "41.1", "690.3"],
          ["Capacity Retention (%)", "43", "85.2", "16.8", "20.0", "100.0"],
        ],
        [3200, 1000, 1400, 1400, 1400, 1400]
      ),
      caption("Table 1. Summary statistics for key numeric variables (see outputs/summary_statistics.csv for the complete table)."),

      h1("3. Exploratory Data Analysis"),
      ...figure("target_distributions.png", 550, 200, "Figure 2. Distribution of the two target variables. Reversible capacity is right-skewed with a long tail driven by a small number of very high-capacity samples; capacity retention is left-skewed, clustering near 80–100% with a low-retention tail."),
      ...figure("correlation_matrix.png", 480, 384, "Figure 3. Pearson correlation matrix of numeric descriptors and both targets."),
      ...figure("descriptor_distributions.png", 520, 371, "Figure 4. Distributions of the numeric structural, processing and electrochemical-condition descriptors."),
      ...figure("categorical_counts.png", 560, 175, "Figure 5. Sample counts across the three categorical descriptor groups. Non-metal-doped/co-doped materials and biomass-derived precursors dominate the dataset — a class-imbalance that should be kept in mind when interpreting categorical effects (e.g. only 1 sample is 'Metal-doped')."),

      h1("4. Modeling Methodology"),
      p("For each target, four regression models were trained: Linear Regression (baseline), Random Forest, Gradient Boosting, and XGBoost. Categorical descriptors were one-hot encoded; numeric descriptors were median-imputed and standardized (imputation and scaling were fit only on training folds to avoid leakage). Given the small sample size, 5-fold cross-validation was used for robustness, and results are also reported on a held-out 20% test split for the Random Forest model (used for interpretation, since it is the strongest and most interpretable of the four)."),
      p("Target-specific electrochemical-condition features: reversible capacity models use current density and cycle number at which capacity was measured; capacity retention models use cycling current density and cycle number, since these describe the conditions of the retention test itself."),

      h1("5. Model Performance"),
      h2("5.1 Reversible Capacity (mAh/g) — 48 samples"),
      table(
        ["Model", "CV R² (mean ± std)", "CV MAE", "CV RMSE"],
        [
          ["Random Forest", "-0.36 ± 0.14", "97.4", "121.8"],
          ["XGBoost", "-0.52 ± 0.35", "100.7", "128.3"],
          ["Gradient Boosting", "-0.54 ± 0.34", "104.0", "128.5"],
          ["Linear Regression", "-1.37 ± 1.31", "116.1", "146.3"],
        ],
        [2600, 2800, 1600, 1600]
      ),
      p("Held-out test set (Random Forest): R² = -0.41, MAE = 93.4 mAh/g, RMSE = 118.3 mAh/g.", { italics: true }),
      ...figure("reversible_capacity_mAh_g_pred_vs_actual.png", 300, 300, "Figure 6. Predicted vs. experimental reversible capacity (Random Forest, held-out test set)."),
      ...figure("reversible_capacity_mAh_g_residuals.png", 320, 262, "Figure 7. Residual plot for reversible capacity (Random Forest)."),

      h2("5.2 Capacity Retention (%) — 43 samples"),
      table(
        ["Model", "CV R² (mean ± std)", "CV MAE", "CV RMSE"],
        [
          ["Random Forest", "-0.58 ± 1.00", "9.95", "15.2"],
          ["XGBoost", "-0.82 ± 1.41", "10.6", "16.3"],
          ["Gradient Boosting", "-0.94 ± 1.86", "10.5", "16.0"],
          ["Linear Regression", "-22.16 ± 32.89", "23.5", "37.1"],
        ],
        [2600, 2800, 1600, 1600]
      ),
      p("Held-out test set (Random Forest): R² = -2.05, MAE = 7.9%, RMSE = 14.8%.", { italics: true }),
      ...figure("capacity_retention_percent_pred_vs_actual.png", 300, 300, "Figure 8. Predicted vs. experimental capacity retention (Random Forest, held-out test set)."),
      ...figure("capacity_retention_percent_residuals.png", 320, 262, "Figure 9. Residual plot for capacity retention (Random Forest)."),

      p("Interpreting the negative R² values: with only 43–48 samples pooled from dozens of independent papers using different current densities, cycle counts, and electrode formulations, the between-paper variance is very large relative to what a handful of descriptors can explain. A negative cross-validated R² means the model underperforms simply predicting the mean on some folds — a common and expected outcome for small, heterogeneous, literature-mined materials datasets. This does not invalidate the descriptor-importance analysis below, which is based on relative importance/SHAP contributions rather than absolute predictive accuracy, and is the primary scientific goal per the project brief.", { italics: true }),

      new Paragraph({ children: [new PageBreak()] }),
      h1("6. Feature Importance and Model Interpretation"),

      h2("6.1 Reversible Capacity"),
      ...figure("reversible_capacity_mAh_g_feature_importance.png", 480, 360, "Figure 10. Random Forest (impurity-based) feature importance for reversible capacity."),
      ...figure("reversible_capacity_mAh_g_permutation_importance.png", 480, 360, "Figure 11. Permutation importance for reversible capacity (agrees closely with Figure 10)."),
      ...figure("reversible_capacity_mAh_g_shap_summary.png", 420, 495, "Figure 12. SHAP summary plot for reversible capacity. Each point is one sample; color = feature value (red = high, blue = low); horizontal position = impact on predicted capacity."),
      p("Top descriptors (by both impurity and permutation importance): d002 spacing, the 'Metal-doped' material category, BET surface area, carbonization temperature, current density, number of dopant elements, and pore volume."),
      p("Important caveat: the 'Metal-doped' category contains only 1 sample in the whole dataset (SOP-600, 690.3 mAh/g — the highest reversible capacity recorded). Its high importance score is therefore a leverage effect of a single high-performing outlier, not a statistically robust trend across multiple metal-doped materials. This should be validated with more metal-doped samples before being treated as a genuine chemistry effect.", { bold: true }),

      h2("6.2 Capacity Retention"),
      ...figure("capacity_retention_percent_feature_importance.png", 480, 360, "Figure 13. Random Forest (impurity-based) feature importance for capacity retention."),
      ...figure("capacity_retention_percent_permutation_importance.png", 480, 360, "Figure 14. Permutation importance for capacity retention."),
      ...figure("capacity_retention_percent_shap_summary.png", 420, 495, "Figure 15. SHAP summary plot for capacity retention."),
      p("Top descriptors: d002 spacing (by far the strongest), number of cycles, cycling current density, Raman ID/IG ratio, precursor category ('Synthetic Organic/Polymer'), carbonization temperature, and BET surface area."),

      h1("7. Impact of Predictor Attributes on Target Attributes"),
      p("This section synthesizes the statistical findings (correlation, feature importance, SHAP) with established hard-carbon/SIB materials science to interpret each descriptor's role. Directionality is drawn from the Pearson correlation coefficients (Figure 3) and SHAP dependence patterns; magnitude/rank is drawn from the Random Forest importance and permutation importance results."),

      h2("7.1 Structural Descriptors"),
      p("d002 Spacing (XRD interlayer spacing) — the single most important structural descriptor for BOTH targets (top-ranked for capacity retention, 2nd-ranked for reversible capacity). Correlation is positive with both targets (r ≈ 0.27). Physically, a wider interlayer spacing lowers the energy barrier for Na⁺ intercalation between graphene-like layers (Na⁺ is larger than Li⁺), so materials with larger d002 tend to store and retain more sodium. This is the clearest, most literature-consistent signal in the dataset.", { bold: false }),
      p("BET Surface Area — ranked 3rd for reversible capacity, but corelation with the raw target is weak and non-monotonic (r ≈ 0.10 with reversible capacity, ≈ 0.00 with retention). SHAP shows a mixed/non-linear effect: moderate surface areas are generally favorable (more accessible sites for adsorption-type Na⁺ storage), but very high surface areas can promote excessive SEI (solid-electrolyte-interphase) formation, hurting first-cycle efficiency and — over many cycles — retention. The model output supports a 'moderate is better' relationship rather than 'more is always better'."),
      p("Pore Volume — moderate importance for reversible capacity, weak positive correlation with both targets (r ≈ 0.18–0.23), but the highest missingness (~55%) of any descriptor limits confidence in this result. Larger pore volume is generally associated with the pore-filling mechanism of Na⁺ storage in hard carbon, consistent with the positive sign observed, but the dataset would benefit from more consistently-reported pore-volume values before this conclusion is treated as strong."),
      p("Raman ID/IG Ratio (disorder/graphitization proxy) — moderate importance for both targets, weak positive correlation with reversible capacity and retention (r ≈ 0.15–0.17). A higher ID/IG indicates more structural disorder and defect density, which in hard carbon is generally linked to more active sites for Na⁺ adsorption. The positive but modest correlation is directionally consistent with this mechanism, without being a dominant effect in this dataset."),

      h2("7.2 Processing Descriptors"),
      p("Carbonization Temperature — moderate importance for both targets, but a very weak/near-zero linear correlation (r ≈ -0.08 with reversible capacity, +0.09 with retention), suggesting its effect is non-linear rather than absent — visible in the SHAP plots as a non-monotonic contribution. This matches known hard-carbon behavior: temperature governs the trade-off between higher graphitization (fewer defects, often lower capacity but better cycling stability) and disorder retention (more defects/capacity, potentially less stable structure) — an optimum somewhere in the middle rather than a simple 'higher is better' trend."),
      p("Synthesis Method — none of the individual synthesis-method categories rank highly for either target, and the method labels are highly fragmented (7 buckets across <50 samples, several with only 1–4 samples). The dataset cannot yet support a confident conclusion about synthesis-method effects; more samples per method are needed."),

      h2("7.3 Material Descriptors (Dopant & Precursor Chemistry)"),
      p("Number of Dopant Elements — positive correlation with both targets (r ≈ 0.26–0.31) and moderate importance for reversible capacity. Co-doping (2–3 heteroatoms, e.g. N,S or N,P) tends to modestly outperform single-element doping or undoped hard carbon in this dataset, consistent with the literature rationale that multiple heteroatom types create complementary defect/active-site chemistries (e.g. N for conductivity and defect sites, S/P for larger interlayer spacing)."),
      p("Material Category (dopant class: metal- vs. non-metal-doped vs. undoped) — see the important caveat in Section 6.1: the apparent strong effect of 'Metal-doped' is driven by a single sample and should not be generalized. Excluding that outlier, Non-metal Co-doped and Non-metal-doped materials (the two best-represented categories, 19 and 13 samples respectively) show a modest but not dramatic advantage over Undoped hard carbon."),
      p("Carbon Precursor / Precursor Category — 'Synthetic Organic/Polymer' precursors show up with non-trivial importance for capacity retention specifically, but this category only has 6 samples; biomass-derived (20 samples, the largest group) and fossil-derived (13 samples) precursors show no strong differential effect on either target in this dataset. Dopant Concentration could not be assessed as a predictor — see Section 2 caveat."),

      h2("7.4 Electrochemical Testing Conditions"),
      p("Current Density (rate at which capacity was measured) — negative correlation with reversible capacity (r ≈ -0.28) and with retention (r ≈ -0.32), and ranks in the top predictors for reversible capacity. This is the expected rate-capability effect: higher current densities (faster charge/discharge) generally reduce measured capacity because there is less time for Na⁺ to fully intercalate/adsorb."),
      p("Number of Cycles — the single strongest numeric predictor of capacity retention (r ≈ -0.45, 2nd-highest importance), which is intuitive: retention is measured after N cycles, and materials tested over more cycles mechanically show more cumulative capacity fade. This also means retention values are not directly comparable across papers that cycled for very different numbers of cycles (90 to 10,000 in this dataset) — a key caveat for cross-paper meta-analysis."),

      h1("8. Limitations"),
      bullet("Small sample size (43–49 rows) relative to the number of candidate descriptors and categorical levels — several categories have only 1–3 samples (e.g., Metal-doped, Enzyme-treated, Ball-Milling synthesis)."),
      bullet("Cross-paper heterogeneity: different labs report reversible capacity and retention at different current densities and cycle counts, which are confounded with the material descriptors themselves."),
      bullet("Missing data: pore volume is missing for ~55% of samples; several other descriptors are missing for 6–14% of samples. Median/mode imputation was used inside the pipeline, which is a reasonable default but not a substitute for more complete reporting."),
      bullet("Dopant Concentration, listed as an intended predictor in the project brief, is not present as a usable column in the supplied dataset."),
      bullet("Given these constraints, predictive R² is low; conclusions in Section 7 should be read as descriptor-ranking/directional evidence, not precise, generalizable quantitative relationships."),

      h1("9. Recommendations for the Manuscript"),
      bullet("Report d002 spacing as the most robust, literature-consistent structural descriptor for both reversible capacity and capacity retention."),
      bullet("Explicitly flag the single-sample 'Metal-doped' outlier rather than presenting it as a general trend; consider excluding it from headline importance claims or clearly caveating it."),
      bullet("Recommend expanding the dataset (more samples per synthesis method and dopant category, consistent pore-volume reporting, and an actual dopant-concentration column) as a concrete next step to strengthen a follow-up model."),
      bullet("Present SHAP summary plots (Figures 12 and 15) as the primary interpretability evidence in the manuscript, supported by the permutation-importance plots as a robustness check against the impurity-based Random Forest importances."),
    ],
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync("../outputs/ML_Impact_Analysis_Report.docx", buf);
  console.log("Report written.");
});
