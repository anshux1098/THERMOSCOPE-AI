# THERMOSCOPE-AI v2 — ML Engineering Playbook

A practical guide for learning real ML engineering directly on this project's satellite fire data.

## The Golden Rules We Follow in v2

1. **Never confuse weak labels with ground truth.**
   - In v1, XGBoost was trained on rule outputs, then agreement between rules and XGBoost was boosted to `0.99` confidence. That's circular.
   - In v2, every decision explicitly tracks `label_provenance` (`gold_analyst`, `gold_catalog`, `weak_supervision`, `rule_baseline`, `model_prediction`, `abstained`).
2. **Data beats algorithms.**
   - A 3-day snapshot (`1,268` rows) cannot teach persistence or seasonality. Pulling **6–12 months of NASA FIRMS archive** + **real WorldCover tiles** + **real mining/flaring catalogs** + **200–500 analyst-verified labels** will improve the model vastly more than tuning XGBoost depth.
3. **Never use random splits on geospatial time series.**
   - Two detections 300 m apart from the same factory or wildfire share nearly identical features. Random K-fold leaks them across train and test.
   - Always use **`spatial_block_folds`** (grid-grouped CV) and **`temporal_forward_split`** (train past, test future).
4. **Watch the right metrics.**
   - Accuracy is useless when 80%+ of rows are `unclassified`.
   - Track **macro F1**, per-class recall/precision, **support counts**, **Brier score**, and **Expected Calibration Error (ECE)**.
5. **Separate *what it is* from *how dangerous it is*.**
   - `classification_confidence`: certainty about the class label.
   - `risk_severity` / `hazard_score`: physical danger (FRP, brightness, cluster spread, proximity to refineries/industry/forest).
   - `review_priority`: human triage urgency (`p1_urgent` → `p4_low`).
6. **Honest missingness.**
   - Unknown distance = `999.0 km` (sentinel), **never** `0.0 km`.

## Learning Path Through the 5 Notebooks

| Notebook | Core ML Engineering Skill |
|---|---|
| `01_eda.ipynb` | Inspect raw data quality, missingness, skew, outliers, day/night balance |
| `02_spatial_and_temporal_features.ipynb` | Causal time-window persistence, sentinel auditing, feature distributions |
| `03_baselines_and_honest_cv.ipynb` | Linear baseline vs trees (`LogReg`, `RF`, `XGB`, `LGBM`), spatial/temporal CV, feature ablations |
| `04_tuning_calibration_and_shap.ipynb` | Probability calibration (Brier/ECE) & global/local SHAP explainability |
| `05_error_analysis_and_active_learning.ipynb` | Priority triage & selecting high-value examples for human gold labeling |

## Recommended Commands

```bash
# Install ML + dev dependencies
pip install -e ".[ml,dev]"

# 1. Bootstrap local SQLite store from existing snapshot (or ingest live FIRMS!)
thermoscope ingest bootstrap
thermoscope ingest status

# 2. Build causal spatio-temporal feature snapshot
thermoscope features --out data/parquet/features_v2.parquet

# 3. Run honest multi-model benchmark + save JSON manifest
thermoscope train --features data/parquet/features_v2.parquet --artifacts artifacts

# 4. Run rules + separate risk/priority audit on the feature snapshot
thermoscope eval --features data/parquet/features_v2.parquet
```
