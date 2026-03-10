import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except Exception:
    HAS_XGB = False

from src.preprocessing import preprocess_pipeline
from src.feature_engineering import feature_engineering_pipeline
from src.regression_models import (
    get_regression_Xy,
    build_model_pipeline,
    predict_from_input,
)


ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw" / "zoopla_raw.csv"
DATA_CLEAN = ROOT / "data" / "cleaned" / "zoopla_cleaned.csv"
DATA_FEAT = ROOT / "data" / "processed" / "zoopla_features.csv"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"


def _fmt_gbp(x: float) -> str:
    try:
        return f"£{float(x):,.0f}"
    except Exception:
        return str(x)


def ensure_artifacts():
    if not DATA_RAW.exists():
        raise FileNotFoundError(f"Missing raw dataset at {DATA_RAW}")
    # Build cleaned/features if missing
    if not DATA_CLEAN.exists():
        preprocess_pipeline(str(DATA_RAW), str(DATA_CLEAN))
    if not DATA_FEAT.exists():
        feature_engineering_pipeline(str(DATA_CLEAN), str(DATA_FEAT))


def list_images():
    if not FIG_DIR.exists():
        return []
    return sorted([p for p in FIG_DIR.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg", ".webp"]])


def list_reports():
    if not REPORT_DIR.exists():
        return []
    return sorted([p for p in REPORT_DIR.iterdir() if p.suffix.lower() in [".csv"]])


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    nonzero = y_true != 0
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100) if nonzero.any() else np.nan
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE_%": mape}


@st.cache_data(show_spinner=False)
def load_features() -> pd.DataFrame:
    ensure_artifacts()
    return pd.read_csv(DATA_FEAT)


@st.cache_resource(show_spinner=True)
def train_model(model_name: str, use_log_target: bool, test_size: float, random_state: int):
    df = load_features()
    X, y = get_regression_Xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if model_name == "Random Forest":
        base = RandomForestRegressor(
            n_estimators=300, random_state=random_state, n_jobs=-1
        )
    elif model_name == "XGBoost" and HAS_XGB:
        base = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
        )
    else:
        base = RandomForestRegressor(
            n_estimators=300, random_state=random_state, n_jobs=-1
        )

    pipe = build_model_pipeline(base, X_train)

    if use_log_target:
        y_train_fit = np.log1p(y_train)
        pipe.fit(X_train, y_train_fit)
        pred_log = pipe.predict(X_test)
        y_pred = np.expm1(pred_log)
        metrics = compute_metrics(y_test, y_pred)
    else:
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)

    return {
        "pipe": pipe,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "use_log_target": use_log_target,
        "metrics": metrics,
        "model_name": model_name,
    }


def main():
    st.set_page_config(page_title="Zoopla Housing Analytics", layout="wide")

    st.title("Zoopla Housing Analytics — Streamlit App")
    st.caption("Reports • Train/Evaluate • Predict (custom input)")

    with st.sidebar:
        st.header("Settings")
        page = st.radio("Page", ["Overview & Reports", "Train & Evaluate", "Predict"], index=0)
        model_name = st.selectbox("Model", ["Random Forest"] + (["XGBoost"] if HAS_XGB else []))
        use_log = st.toggle("Train on log(price)", value=True)
        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        seed = st.number_input("Random seed", min_value=0, max_value=10_000, value=42, step=1)
        retrain = st.button("Retrain (clear cache)", type="secondary")

    if retrain:
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Cache cleared. Re-run training from the page.")

    if page == "Overview & Reports":
        st.subheader("Dataset artifacts")
        try:
            ensure_artifacts()
            st.write(f"- Raw: `{DATA_RAW}`")
            st.write(f"- Cleaned: `{DATA_CLEAN}`")
            st.write(f"- Features: `{DATA_FEAT}`")
        except Exception as e:
            st.error(str(e))
            return

        st.subheader("Reports (CSV)")
        reps = list_reports()
        if not reps:
            st.info("No reports found in `outputs/reports/` yet.")
        else:
            rep = st.selectbox("Choose a report", reps, format_func=lambda p: p.name)
            try:
                df_rep = pd.read_csv(rep, header=None)
                st.dataframe(df_rep, use_container_width=True)
            except Exception:
                st.write(rep.read_text())

        st.subheader("Figures")
        imgs = list_images()
        if not imgs:
            st.info("No figures found in `outputs/figures/` yet.")
        else:
            cols = st.columns(3)
            for i, p in enumerate(imgs):
                with cols[i % 3]:
                    st.image(str(p), caption=p.name, use_container_width=True)

    elif page == "Train & Evaluate":
        st.subheader("Train and evaluate")
        with st.spinner("Training model..."):
            out = train_model(model_name, use_log, float(test_size), int(seed))
        m = out["metrics"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("RMSE", _fmt_gbp(m["RMSE"]))
        c2.metric("MAE", _fmt_gbp(m["MAE"]))
        c3.metric("R²", f"{m['R2']:.3f}")
        c4.metric("MAPE%", f"{m['MAPE_%']:.2f}%")

        st.caption("Metrics are computed on the original price scale (GBP).")

        # quick residual + scatter charts
        y_test = out["y_test"].to_numpy()
        y_pred = np.asarray(out["y_pred"], dtype=float)
        resid = y_test - y_pred

        chart_df = pd.DataFrame({"actual": y_test, "predicted": y_pred, "residual": resid})
        st.write("Preview")
        st.dataframe(chart_df.head(20), use_container_width=True)

        st.write("Actual vs Predicted (sample)")
        st.scatter_chart(chart_df[["actual", "predicted"]].sample(min(2000, len(chart_df)), random_state=1))

        st.write("Residuals (sample)")
        st.line_chart(chart_df["residual"].sample(min(2000, len(chart_df)), random_state=1).reset_index(drop=True))

    else:  # Predict
        st.subheader("Predict from custom input")
        st.caption("App will train a model first, then use it to predict your input.")

        with st.spinner("Training model..."):
            out = train_model(model_name, use_log, float(test_size), int(seed))
        pipe = out["pipe"]
        X_train = out["X_train"]

        df = load_features()
        cities = sorted(df["city"].dropna().unique().tolist()) if "city" in df.columns else []
        prop_types = sorted(df["property_type"].dropna().unique().tolist()) if "property_type" in df.columns else []
        epc = sorted(df["epc_rating"].dropna().unique().tolist()) if "epc_rating" in df.columns else []
        outward = sorted(df["postcode_outward"].dropna().unique().tolist()) if "postcode_outward" in df.columns else []

        col1, col2, col3 = st.columns(3)
        with col1:
            city = st.selectbox("City", cities, index=0 if cities else None)
            property_type = st.selectbox("Property type", prop_types, index=0 if prop_types else None)
            epc_rating = st.selectbox("EPC rating", epc, index=0 if epc else None)
        with col2:
            postcode_outward = st.selectbox("Postcode outward", outward, index=0 if outward else None)
            bedrooms = st.number_input("Bedrooms", min_value=0, max_value=20, value=2, step=1)
            bathrooms = st.number_input("Bathrooms", min_value=0, max_value=20, value=1, step=1)
        with col3:
            living_rooms = st.number_input("Living rooms", min_value=0, max_value=20, value=1, step=1)
            area_sqft = st.number_input("Area (sqft)", min_value=100.0, max_value=20000.0, value=750.0, step=10.0)
            has_garden = st.selectbox("Has garden", [0, 1], index=0)

        has_parking = st.selectbox("Has parking", [0, 1], index=1)
        has_balcony = st.selectbox("Has balcony", [0, 1], index=0)
        recently_renovated = st.selectbox("Recently renovated", [0, 1], index=0)

        # Derived inputs (allow override)
        total_rooms = int(bedrooms + bathrooms + living_rooms)
        price_per_sqft = st.number_input("price_per_sqft (optional)", value=500.0, step=10.0)
        EPC_MAP = {"A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1, "Unknown": 0}
        epc_score = float(EPC_MAP.get(epc_rating, 0))

        test_input = {
            "city": city,
            "property_type": property_type,
            "epc_rating": epc_rating,
            "postcode_outward": postcode_outward,
            "postcode_area": None,
            "bedrooms": float(bedrooms),
            "bathrooms": float(bathrooms),
            "living_rooms": float(living_rooms),
            "area_sqft": float(area_sqft),
            "price_per_sqft": float(price_per_sqft),
            "total_rooms": float(total_rooms),
            "epc_score": epc_score,
            "has_garden": float(has_garden),
            "has_parking": float(has_parking),
            "has_balcony": float(has_balcony),
            "recently_renovated": float(recently_renovated),
        }

        if st.button("Predict price", type="primary"):
            pred = predict_from_input(pipe, test_input, X_train)
            pred_price = float(np.expm1(pred)) if out["use_log_target"] else float(pred)
            st.success(f"Predicted price: {_fmt_gbp(pred_price)}")

            st.write("Input used")
            st.json(test_input)


if __name__ == "__main__":
    # Ensure app runs from project root
    os.chdir(ROOT)
    main()

