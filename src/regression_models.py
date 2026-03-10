"""
Regression models for property price prediction.
Linear Regression, Random Forest, XGBoost with train/test split and cross-validation.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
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
    drop_cols: tuple = ("id", "url", "address", "description", "created_at", "price", "postcode_area", "city", "property_type", "epc_rating"),
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare X (numeric/categorical encoded) and y. Drops non-feature columns."""
    df = df.copy()
    exclude = list(drop_cols) + [target]
    X = df.drop(columns=[c for c in exclude if c in df.columns], errors="ignore")
    # Only numeric for simplicity; notebooks can add one-hot for city/property_type
    X = X.select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna(axis=1, how="all")
    # Drop rows with any NaN in remaining columns
    valid = X.notna().all(axis=1)
    X = X.loc[valid]
    y = df.loc[valid, target]
    return X, y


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


def get_models():
    """Return dict of name -> model instance (LinearRegression, RandomForest, XGBoost if available)."""
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=100, random_state=42)
    return models


def cross_validate_model(model, X: pd.DataFrame, y: pd.Series, cv: int = 5, scoring: str = "neg_root_mean_squared_error"):
    """Return cross_val_score array (negative RMSE)."""
    return cross_val_score(model, X, y, cv=cv, scoring=scoring)
