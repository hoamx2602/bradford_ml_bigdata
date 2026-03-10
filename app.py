import os
import uuid
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except Exception:
    HAS_XGB = False

from src.preprocessing import (
    preprocess_pipeline,
    clean_price,
    remove_duplicates,
    impute_bedrooms_bathrooms,
    impute_area_knn,
    fill_epc_unknown,
)
from src.feature_engineering import (
    feature_engineering_pipeline,
    add_price_per_sqft,
    add_total_rooms,
    add_epc_score,
    extract_postcode_area,
    add_text_features,
)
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


def _preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    """Run preprocessing steps on a DataFrame in memory (no disk)."""
    df = clean_price(df)
    df = remove_duplicates(df)
    df = impute_bedrooms_bathrooms(df)
    df = impute_area_knn(df)
    df = fill_epc_unknown(df)
    return df


def _feature_engineering_df(df: pd.DataFrame) -> pd.DataFrame:
    """Run feature engineering on a DataFrame in memory (no disk)."""
    df = add_price_per_sqft(df)
    df = add_total_rooms(df)
    df = add_epc_score(df)
    df = extract_postcode_area(df)
    df = add_text_features(df)
    return df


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


def _plot_overview_from_df(df: pd.DataFrame) -> None:
    """Render EDA figures from current dataframe (used in Overview & Reports)."""
    df = df.copy()
    if "price" not in df.columns:
        st.warning("Data không có cột price, bỏ qua một số biểu đồ.")
        return
    price_ok = pd.to_numeric(df["price"], errors="coerce").dropna()
    price_ok = price_ok[(price_ok > 0) & (price_ok < price_ok.quantile(0.99))]

    st.write("**Phân bố giá**")
    fig1, ax1 = plt.subplots(figsize=(8, 3))
    sns.histplot(price_ok, bins=50, ax=ax1)
    ax1.set_xlabel("Price")
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close()

    if "bedrooms" in df.columns:
        st.write("**Phân bố số phòng ngủ**")
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        b = df["bedrooms"].dropna()
        b = b[(b >= 0) & (b <= 20)]
        sns.countplot(x=b.astype(int), ax=ax2)
        ax2.set_xlabel("Bedrooms")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    if "area_sqft" in df.columns and "price" in df.columns:
        sub = df.dropna(subset=["area_sqft", "price"])
        sub = sub[(sub["area_sqft"] > 0) & (sub["price"] > 0)]
        if len(sub) > 0:
            st.write("**Diện tích vs Giá**")
            fig3, ax3 = plt.subplots(figsize=(7, 4))
            ax3.scatter(sub["area_sqft"], sub["price"], alpha=0.3, s=10)
            ax3.set_xlabel("Area (sqft)")
            ax3.set_ylabel("Price")
            plt.tight_layout()
            st.pyplot(fig3)
            plt.close()

    if "city" in df.columns and len(df["city"].dropna().unique()) <= 30:
        st.write("**Giá theo thành phố**")
        city_price = df[df["price"] > 0].copy()
        if len(city_price) > 0:
            fig4, ax4 = plt.subplots(figsize=(10, 4))
            sns.boxplot(x="city", y="price", data=city_price, ax=ax4)
            ax4.tick_params(axis="x", rotation=45)
            plt.tight_layout()
            st.pyplot(fig4)
            plt.close()

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Limit columns for readable heatmap
    prefer = [c for c in ["price", "area_sqft", "bedrooms", "bathrooms", "price_per_sqft", "total_rooms", "epc_score", "has_garden", "has_parking"] if c in num_cols]
    num_cols = prefer if len(prefer) >= 2 else num_cols[:15]
    if len(num_cols) > 1:
        st.write("**Ma trận tương quan**")
        corr = df[num_cols].corr()
        fig5, ax5 = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax5)
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close()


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


def get_features_df() -> pd.DataFrame:
    """Return current dataset: uploaded if set, else from disk (cached)."""
    if st.session_state.get("df_features") is not None:
        return st.session_state["df_features"]
    return load_features()


def _data_fingerprint(df: pd.DataFrame) -> str:
    """Fingerprint of the dataset so cache key changes when data changes."""
    try:
        if "price" in df.columns:
            p = pd.to_numeric(df["price"], errors="coerce").dropna()
            s = f"{len(df)}_{p.sum():.0f}_{p.median():.0f}_{p.std():.0f}"
        else:
            s = f"{len(df)}_{sorted(df.columns)}"
        return hashlib.md5(s.encode()).hexdigest()
    except Exception:
        return hashlib.md5(f"{len(df)}".encode()).hexdigest()


@st.cache_resource(show_spinner=True)
def train_model(
    model_name: str,
    use_log_target: bool,
    test_size: float,
    random_state: int,
    _df_hash: str,
):
    df = get_features_df()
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
    st.caption("Upload data • Reports • Train/Evaluate • Predict")

    if "df_features" not in st.session_state:
        st.session_state["df_features"] = None
    if "upload_id" not in st.session_state:
        st.session_state["upload_id"] = None

    with st.sidebar:
        st.header("Settings")
        page = st.radio(
            "Page",
            ["Upload Data", "Overview & Reports", "Train & Evaluate", "Predict"],
            index=0,
        )
        model_name = st.selectbox("Model", ["Random Forest"] + (["XGBoost"] if HAS_XGB else []))
        use_log = st.toggle("Train on log(price)", value=True)
        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        seed = st.number_input("Random seed", min_value=0, max_value=10_000, value=42, step=1)
        retrain = st.button("Retrain (clear cache)", type="secondary")

    if retrain:
        st.cache_resource.clear()
        st.cache_data.clear()
        st.session_state["df_features"] = None
        st.session_state["upload_id"] = None
        st.success("Cache cleared. Using default data from folder.")

    if page == "Upload Data":
        st.subheader("Đẩy data lên (thay cho data trong thư mục data)")
        st.caption("Upload file CSV dạng raw Zoopla (có cột: price, city, bedrooms, area_sqft, ...). App sẽ tự preprocessing + feature engineering.")

        uploaded = st.file_uploader("Chọn file CSV", type=["csv"], key="upload_csv")
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
                n_raw = len(raw)
                with st.spinner("Preprocessing + feature engineering..."):
                    cleaned = _preprocess_df(raw)
                    df_feat = _feature_engineering_df(cleaned)
                n_feat = len(df_feat)
                st.session_state["df_features"] = df_feat
                st.session_state["upload_id"] = str(uuid.uuid4())
                st.success(f"Đã xử lý: {n_raw} → {n_feat} dòng. Cột: {list(df_feat.columns)}")
                st.dataframe(df_feat.head(10), use_container_width=True)
            except Exception as e:
                st.error(f"Lỗi xử lý: {e}")
                import traceback
                st.code(traceback.format_exc())

        st.divider()
        if st.button("Dùng lại data mặc định trong thư mục data"):
            st.session_state["df_features"] = None
            st.session_state["upload_id"] = None
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

        if st.session_state.get("df_features") is not None:
            st.info("Đang dùng data đã upload. Các trang Train & Predict sẽ dùng bộ data này.")
        else:
            st.info("Đang dùng data mặc định từ data/raw, data/cleaned, data/processed.")

    elif page == "Overview & Reports":
        df = get_features_df()
        from_upload = st.session_state.get("df_features") is not None
        st.subheader("Data đang dùng")
        if from_upload:
            st.info("📤 **Data từ file đã upload.** Mọi biểu đồ và train/predict dùng bộ data này.")
        else:
            st.info("📁 **Data mặc định** từ thư mục `data/` (raw → cleaned → processed).")
        st.caption(f"Số dòng: **{len(df)}** | Số cột: **{len(df.columns)}**")

        st.subheader("Tổng quan & EDA (từ data hiện tại)")
        with st.spinner("Đang vẽ biểu đồ từ data hiện tại..."):
            _plot_overview_from_df(df)

        st.subheader("Thống kê nhanh (data hiện tại)")
        try:
            summary = df.describe(include="all").T
            st.dataframe(summary, use_container_width=True)
        except Exception:
            st.dataframe(df.describe(), use_container_width=True)

        st.divider()
        st.subheader("Reports từ thư mục (chỉ khi dùng data mặc định)")
        if not from_upload:
            try:
                ensure_artifacts()
                st.write(f"Features: `{DATA_FEAT}`")
            except Exception as e:
                st.warning(str(e))
            reps = list_reports()
            if reps:
                rep = st.selectbox("Chọn report CSV", reps, format_func=lambda p: p.name)
                try:
                    df_rep = pd.read_csv(rep, header=None)
                    st.dataframe(df_rep, use_container_width=True)
                except Exception:
                    st.code(Path(rep).read_text())
            imgs = list_images()
            if imgs:
                st.write("Figures đã lưu trong `outputs/figures/`:")
                cols = st.columns(3)
                for i, p in enumerate(imgs):
                    with cols[i % 3]:
                        st.image(str(p), caption=p.name, use_container_width=True)
        else:
            st.caption("Đang dùng data upload — reports/figures trong thư mục là từ data cũ. EDA ở trên đã theo data mới.")

    elif page == "Train & Evaluate":
        st.subheader("Train and evaluate")
        df = get_features_df()
        st.caption("Train trên **data đang chọn**: upload hoặc mặc định từ thư mục.")
        # Fingerprint từ chính data để cache khác khi đổi file (không dùng upload_id)
        _df_hash = _data_fingerprint(df)
        st.caption(f"Data: **{len(df)}** dòng — fingerprint `{_df_hash[:8]}...`")
        with st.spinner("Training model..."):
            out = train_model(model_name, use_log, float(test_size), int(seed), _df_hash)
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
        st.caption("Model được train trên **data đang chọn** (upload hoặc mặc định), rồi dùng để dự đoán.")
        df = get_features_df()
        _df_hash = _data_fingerprint(df)
        with st.spinner("Training model..."):
            out = train_model(model_name, use_log, float(test_size), int(seed), _df_hash)
        pipe = out["pipe"]
        X_train = out["X_train"]

        # --- Predict trên tập test: tương quan thực tế vs dự đoán ---
        st.divider()
        st.subheader("Dự đoán trên tập test")
        st.caption("So sánh giá **thực tế** và **dự đoán** trên phần data test (holdout) để xem tương quan.")
        y_test = out["y_test"].to_numpy()
        y_pred = np.asarray(out["y_pred"], dtype=float)
        test_corr = np.corrcoef(y_test, y_pred)[0, 1] if len(y_test) > 1 else 0
        test_r2 = float(r2_score(y_test, y_pred))
        c1, c2 = st.columns(2)
        c1.metric("Hệ số tương quan (test)", f"{test_corr:.3f}")
        c2.metric("R² (test)", f"{test_r2:.3f}")

        fig_test, ax_test = plt.subplots(figsize=(7, 6))
        ax_test.scatter(y_test, y_pred, alpha=0.35, s=15)
        mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
        ax_test.plot([mn, mx], [mn, mx], "r--", lw=2, label="Lý tưởng (actual = predicted)")
        ax_test.set_xlabel("Giá thực tế (£)")
        ax_test.set_ylabel("Giá dự đoán (£)")
        ax_test.set_title("Actual vs Predicted (tập test)")
        ax_test.legend()
        ax_test.set_aspect("equal", adjustable="box")
        plt.tight_layout()
        st.pyplot(fig_test)
        plt.close()

        test_df = pd.DataFrame({
            "actual (£)": y_test,
            "predicted (£)": y_pred,
            "residual (£)": y_test - y_pred,
        })
        st.write("Bảng mẫu (actual vs predicted):")
        st.dataframe(test_df.head(50), use_container_width=True)
        with st.expander("Xem thêm mẫu"):
            st.dataframe(test_df.sample(min(200, len(test_df)), random_state=42), use_container_width=True)

        st.divider()
        st.subheader("Nhập thông tin để dự đoán 1 căn")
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

