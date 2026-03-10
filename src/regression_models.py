"""
Regression models for property price prediction.
Linear Regression, Random Forest, XGBoost with train/test split and cross-validation.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def get_regression_Xy(
    df: pd.DataFrame,
    target: str = "price",
    drop_cols: tuple = ("id", "url", "address", "description", "created_at"),
    include_categoricals: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare X and y.
    Keeps numeric features by default and, if include_categoricals=True, also keeps:
    `city`, `property_type`, `epc_rating`, `postcode_outward` (for one-hot encoding in a pipeline).
    """
    df = df.copy()
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
    y = X[target].astype(float)
    X = X.drop(columns=[target], errors="ignore")

    if include_categoricals:
        keep_cat = [c for c in ["city", "property_type", "epc_rating", "postcode_outward", "postcode_area"] if c in X.columns]
        keep_num = [c for c in X.columns if c not in keep_cat]
        X = X[keep_cat + keep_num].copy()
        for c in keep_num:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    else:
        X = X.select_dtypes(include=[np.number])

    X = X.replace([np.inf, -np.inf], np.nan)
    valid = y.notna()
    return X.loc[valid], y.loc[valid]


def train_test_split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Return X_train, X_test, y_train, y_test."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def eval_metrics(y_true, y_pred) -> dict:
    """Compute RMSE, MAE, R²."""
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


# Columns that are always categorical (one-hot encoded). All others are treated as numeric.
CATEGORICAL_COLUMNS = ["city", "property_type", "epc_rating", "postcode_outward", "postcode_area"]


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Build ColumnTransformer with OneHotEncoder for categorical columns. Categorical list is fixed to avoid string leak into model."""
    cat_cols = [c for c in CATEGORICAL_COLUMNS if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )
    return pre, cat_cols, num_cols


def build_model_pipeline(model, X_sample: pd.DataFrame) -> Pipeline:
    """Wrap regressor with preprocessing (one-hot + passthrough numerics)."""
    pre, _, _ = build_preprocessor(X_sample)
    return Pipeline([("pre", pre), ("model", model)])


def get_models():
    """Return dict of name -> model instance (LinearRegression, RandomForest, XGBoost if available)."""
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=100, random_state=42)
    return models


def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, cv: int = 5, scoring: str = "neg_root_mean_squared_error"):
    """Return cross_val_score array (negative RMSE)."""
    return cross_val_score(model, X, y, cv=cv, scoring=scoring)
