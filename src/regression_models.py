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


def eval_metrics_full(y_true, y_pred) -> dict:
    """Compute RMSE, MAE, R², and MAPE (%). MAPE uses only rows where y_true != 0."""
    m = eval_metrics(y_true, y_pred)
    nonzero = y_true != 0
    if nonzero.any():
        m["MAPE_%"] = float(np.mean(np.abs((np.asarray(y_true)[nonzero] - np.asarray(y_pred)[nonzero]) / np.asarray(y_true)[nonzero])) * 100)
    else:
        m["MAPE_%"] = np.nan
    return m


def eval_metrics_log_target(y_true_original_scale, y_pred_log) -> dict:
    """When target was log(price): convert predictions back to price and compute metrics on original scale."""
    y_pred_orig = np.expm1(np.asarray(y_pred_log))
    return eval_metrics_full(np.asarray(y_true_original_scale), y_pred_orig)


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


def predict_from_input(pipe: Pipeline, input_row: dict | pd.DataFrame, X_template: pd.DataFrame):
    """
    Predict price for one or more custom inputs.
    - input_row: dict of feature names -> values (e.g. {"city": "London", "bedrooms": 2}) or a DataFrame with same columns as X_template.
    - X_template: training X used to fill missing keys and enforce column order/dtypes.
    Returns: predicted price(s) as float or array.
    """
    if isinstance(input_row, pd.DataFrame):
        return pipe.predict(input_row)

    one = {}
    for c in X_template.columns:
        val = input_row.get(c) if isinstance(input_row, dict) else None
        is_missing = val is None or val == "" or (isinstance(val, (int, float)) and pd.isna(val))
        if not is_missing:
            one[c] = val
        else:
            if c in CATEGORICAL_COLUMNS:
                mode_val = X_template[c].mode()
                one[c] = mode_val.iloc[0] if len(mode_val) else X_template[c].iloc[0]
            else:
                one[c] = X_template[c].median()
    row_df = pd.DataFrame([one], columns=X_template.columns)
    # Fill any remaining NaN in numeric columns (e.g. user passed np.nan) so tree models don't fail
    for c in row_df.columns:
        if c not in CATEGORICAL_COLUMNS and row_df[c].isna().any():
            row_df[c] = row_df[c].fillna(X_template[c].median())
    pred = pipe.predict(row_df)
    return pred[0] if pred.shape[0] == 1 else pred
