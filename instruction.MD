# Zoopla Housing Analytics ML Pipeline

## Project Overview

This project develops an AI-driven analytical framework for the UK housing market using property listing data scraped from Zoopla.

The objectives of the pipeline are to:

1. Predict property prices using supervised machine learning.
2. Segment the housing market using unsupervised learning.
3. Detect potentially overpriced properties using prediction residuals.
4. Provide explainability using modern Explainable AI (XAI) techniques.

Dataset size: approximately 12,000 property listings.

---

# Project Directory Structure

```
project_root/

data/
    raw/
        zoopla_raw.csv
    cleaned/
        zoopla_cleaned.csv
    processed/
        zoopla_features.csv

notebooks/

    01_data_overview.ipynb
    02_eda_analysis.ipynb
    03_data_preprocessing.ipynb
    04_feature_engineering.ipynb
    05_unsupervised_segmentation.ipynb
    06_price_prediction_models.ipynb
    07_model_tuning.ipynb
    08_xai_analysis.ipynb
    09_overpricing_detection.ipynb

src/

    preprocessing.py
    feature_engineering.py
    clustering_models.py
    regression_models.py
    model_tuning.py
    xai_analysis.py

outputs/

    figures/
    models/
    reports/
```

---

# Notebook 01 — Data Overview

File:

```
01_data_overview.ipynb
```

Objectives:

Understand dataset structure and data quality.

Steps:

Load dataset

```python
import pandas as pd

df = pd.read_csv("data/raw/zoopla_raw.csv")
```

Inspect dataset

```python
df.head()
df.info()
df.describe()
```

Check missing values

```python
df.isnull().sum()
```

Check duplicates

```python
df.duplicated().sum()
```

Output:

* dataset summary
* missing value report
* basic statistics

---

# Notebook 02 — Exploratory Data Analysis (EDA)

File:

```
02_eda_analysis.ipynb
```

Goal:

Explore the statistical and structural characteristics of the dataset.

Libraries:

```
matplotlib
seaborn
plotly (optional)
```

Key Visualisations:

### Price distribution

```
sns.histplot(df["price"], bins=50)
```

### Bedrooms distribution

```
sns.countplot(x="bedrooms", data=df)
```

### Area vs price

```
sns.scatterplot(x="area_sqft", y="price", data=df)
```

### Price by city

```
sns.boxplot(x="city", y="price", data=df)
```

### Correlation heatmap

```
sns.heatmap(df.corr(), annot=True)
```

Key insights to extract:

* relationship between price and property size
* bedroom count vs price
* city-based pricing patterns

---

# Notebook 03 — Data Preprocessing

File:

```
03_data_preprocessing.ipynb
```

Goal:

Clean and prepare data for machine learning.

---

## Remove duplicates

```
df = df.drop_duplicates()
```

---

## Clean price column

Remove currency symbols and convert to numeric.

```
df["price"] = (
    df["price"]
    .astype(str)
    .str.replace("[^0-9]", "", regex=True)
    .astype(float)
)
```

---

## Missing Value Handling

### Bedrooms / Bathrooms

Use median imputation.

```
df["bedrooms"].fillna(df["bedrooms"].median(), inplace=True)
df["bathrooms"].fillna(df["bathrooms"].median(), inplace=True)
```

---

### Area (sqft)

Use KNN imputation.

```
from sklearn.impute import KNNImputer

imputer = KNNImputer(n_neighbors=5)

cols = ["bedrooms", "bathrooms", "living_rooms", "area_sqft"]

df[cols] = imputer.fit_transform(df[cols])
```

---

### EPC Rating

Replace missing values with "Unknown".

```
df["epc_rating"].fillna("Unknown", inplace=True)
```

---

# Notebook 04 — Feature Engineering

File:

```
04_feature_engineering.ipynb
```

Goal:

Create informative features to improve model performance.

---

## Price per square foot

```
df["price_per_sqft"] = df["price"] / df["area_sqft"]
```

---

## Total rooms

```
df["total_rooms"] = df["bedrooms"] + df["bathrooms"] + df["living_rooms"]
```

---

## EPC numerical encoding

Map ratings to scores.

```
epc_map = {
"A":7,
"B":6,
"C":5,
"D":4,
"E":3,
"F":2,
"G":1,
"Unknown":0
}

df["epc_score"] = df["epc_rating"].map(epc_map)
```

---

## Extract postcode from address or description

Regex pattern:

```
[A-Z]{1,2}[0-9][0-9A-Z]? ?[0-9][A-Z]{2}
```

Create feature:

```
postcode_area
```

---

## Text feature extraction

From property description.

Binary features:

```
has_garden
has_parking
has_balcony
recently_renovated
```

Use keyword search.

---

# Notebook 05 — Unsupervised Learning (Market Segmentation)

File:

```
05_unsupervised_segmentation.ipynb
```

Goal:

Identify clusters of similar properties.

---

## Feature selection

Use:

```
price
area_sqft
bedrooms
price_per_sqft
```

---

## Standardise features

```
from sklearn.preprocessing import StandardScaler
```

---

## K-Means Clustering

```
from sklearn.cluster import KMeans
```

Determine optimal clusters using:

* Elbow method
* Silhouette score

---

## Hierarchical Clustering

```
from sklearn.cluster import AgglomerativeClustering
```

Generate dendrogram for cluster structure.

---

## Visualisation

Use PCA to project clusters into 2D.

```
from sklearn.decomposition import PCA
```

Output:

Property market segments such as:

* budget housing
* family housing
* luxury properties

---

# Notebook 06 — Supervised Learning (Price Prediction)

File:

```
06_price_prediction_models.ipynb
```

Goal:

Predict property prices using regression models.

---

## Train-test split

```
from sklearn.model_selection import train_test_split
```

```
X_train, X_test, y_train, y_test
```

---

## Models

### Linear Regression

```
from sklearn.linear_model import LinearRegression
```

---

### Random Forest Regressor

```
from sklearn.ensemble import RandomForestRegressor
```

---

### XGBoost Regressor

```
from xgboost import XGBRegressor
```

---

## Evaluation metrics

```
RMSE
MAE
R²
```

Example:

```
from sklearn.metrics import mean_squared_error
```

---

## Cross Validation

Use k-fold cross validation.

```
from sklearn.model_selection import cross_val_score
```

Example:

```
scores = cross_val_score(model, X, y, cv=5)
```

---

# Notebook 07 — Hyperparameter Tuning

File:

```
07_model_tuning.ipynb
```

Goal:

Improve model performance.

Use:

```
GridSearchCV
```

Example for Random Forest:

```
from sklearn.model_selection import GridSearchCV

param_grid = {
"n_estimators":[100,200,300],
"max_depth":[10,20,None],
"min_samples_split":[2,5]
}

grid = GridSearchCV(RandomForestRegressor(), param_grid, cv=5)
grid.fit(X_train, y_train)
```

Select best model.

---

# Notebook 08 — Explainable AI (XAI)

File:

```
08_xai_analysis.ipynb
```

Goal:

Interpret model predictions.

---

## SHAP

```
import shap
```

```
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
```

Visualisations:

* SHAP summary plot
* SHAP dependence plot
* SHAP waterfall plot

---

## Permutation Feature Importance

```
from sklearn.inspection import permutation_importance
```

Outputs:

Feature importance ranking.

---

# Notebook 09 — Overpricing Detection

File:

```
09_overpricing_detection.ipynb
```

Goal:

Identify potentially overpriced properties.

---

## Compute predicted price

```
y_pred = model.predict(X_test)
```

---

## Compute residual

```
residual = y_test - y_pred
```

---

## Create overpricing score

```
overpricing_score = actual_price - predicted_price
```

Interpretation:

Positive large value → overpriced property.

Negative large value → undervalued property.

---

## Visualisations

Residual distribution

Actual vs predicted scatter plot

Top overpriced properties table

---

# Final Outputs

The project should produce:

1. Housing market segmentation results
2. Multiple regression models for price prediction
3. Tuned best-performing model
4. Explainable AI insights on price drivers
5. Identification of overpriced property listings

These outputs support decision-making for:

* property buyers
* investors
* real estate platforms
* market analysts
