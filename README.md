# Zoopla Housing Analytics ML Pipeline

AI-driven analytical framework for the UK housing market using Zoopla property listing data (~12k listings).

## Objectives

1. **Predict property prices** — supervised ML (Linear Regression, Random Forest, XGBoost)
2. **Segment the market** — unsupervised learning (K-Means, Hierarchical clustering)
3. **Detect overpricing** — residuals (actual − predicted)
4. **Explainability** — SHAP and Permutation Feature Importance (XAI)

## Structure

```
mlandbigdata/
├── data/
│   ├── raw/zoopla_raw.csv
│   ├── cleaned/zoopla_cleaned.csv
│   └── processed/zoopla_features.csv
├── notebooks/
│   ├── 01_data_overview.ipynb
│   ├── 02_eda_analysis.ipynb
│   ├── 03_data_preprocessing.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_unsupervised_segmentation.ipynb
│   ├── 06_price_prediction_models.ipynb
│   ├── 07_model_tuning.ipynb
│   ├── 08_xai_analysis.ipynb
│   └── 09_overpricing_detection.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── clustering_models.py
│   ├── regression_models.py
│   ├── model_tuning.py
│   └── xai_analysis.py
├── outputs/
│   ├── figures/
│   ├── models/
│   └── reports/
├── requirements.txt
└── instruction.MD
```

## Setup

```bash
cd mlandbigdata
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run pipeline

1. Run notebooks in order (01 → 09). From project root:
   - Notebooks use `os.chdir('..')` so run with project root as cwd, or run from IDE.
2. Or run preprocessing/feature engineering from Python:
   ```python
   from src.preprocessing import preprocess_pipeline
   from src.feature_engineering import feature_engineering_pipeline
   preprocess_pipeline()
   feature_engineering_pipeline()
   ```

## Group report (OIM7508-B)

This pipeline supports the **Applied Machine Learning and Big Data Strategy** group assignment:

- **Dataset:** Zoopla UK property data (>1,000 rows)
- **Supervised:** Price prediction (regression)
- **Unsupervised:** Market segmentation (clustering)
- **XAI:** SHAP, Permutation Feature Importance
- **Deliverable:** 5,000-word report + individual reflections (see assignment brief)

Use the notebooks and `outputs/figures/` for methodology, analytics, findings, and visualisations cited in the report.
