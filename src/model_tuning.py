"""
Hyperparameter tuning with GridSearchCV for regression models.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def rf_param_grid():
    """Default Random Forest grid for GridSearchCV."""
    return {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 20, None],
        "min_samples_split": [2, 5],
    }


def xgb_param_grid():
    """Default XGBoost grid (if available)."""
    if not HAS_XGB:
        return {}
    return {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1],
    }


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict | None = None,
    cv: int = 5,
    scoring: str = "neg_root_mean_squared_error",
    n_jobs: int = -1,
) -> GridSearchCV:
    """Run GridSearchCV for RandomForestRegressor. Returns fitted GridSearchCV."""
    param_grid = param_grid or rf_param_grid()
    grid = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    return grid


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: dict | None = None,
    cv: int = 5,
    scoring: str = "neg_root_mean_squared_error",
    n_jobs: int = -1,
) -> GridSearchCV | None:
    """Run GridSearchCV for XGBRegressor if available."""
    if not HAS_XGB:
        return None
    param_grid = param_grid or xgb_param_grid()
    grid = GridSearchCV(
        XGBRegressor(random_state=42),
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    return grid
