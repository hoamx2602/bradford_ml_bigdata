"""
Data preprocessing utilities for Zoopla housing data.
Cleans price, handles missing values (median, KNN, fill Unknown), removes duplicates.
"""
import pandas as pd
from sklearn.impute import KNNImputer


def load_raw(data_path: str = "data/raw/zoopla_raw.csv") -> pd.DataFrame:
    """Load raw Zoopla CSV."""
    return pd.read_csv(data_path)


def clean_price(df: pd.DataFrame, col: str = "price") -> pd.DataFrame:
    """Remove currency symbols and convert price to numeric."""
    df = df.copy()
    df[col] = (
        df[col].astype(str).str.replace(r"[^0-9.]", "", regex=True).astype(float)
    )
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    return df.drop_duplicates()


def impute_bedrooms_bathrooms(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing bedrooms and bathrooms with median."""
    df = df.copy()
    for col in ["bedrooms", "bathrooms"]:
        if col in df.columns:
            # Treat extreme outliers as missing (likely scrape errors)
            df.loc[df[col] > 20, col] = pd.NA
            # Bathrooms of 0 are typically missing in listings
            if col == "bathrooms":
                df.loc[df[col] == 0, col] = pd.NA
            df[col] = df[col].fillna(df[col].median())
    return df


def impute_area_knn(df: pd.DataFrame, n_neighbors: int = 5) -> pd.DataFrame:
    """KNN imputation for area_sqft and related numeric columns."""
    df = df.copy()
    cols = ["bedrooms", "bathrooms", "living_rooms", "area_sqft"]
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return df
    # Common in scraped listings: 0 means "missing"
    if "area_sqft" in df.columns:
        df.loc[df["area_sqft"] == 0, "area_sqft"] = pd.NA
        # Very large areas are likely bad parses; mark as missing
        df.loc[df["area_sqft"] > 20000, "area_sqft"] = pd.NA
    if "living_rooms" in df.columns:
        # Living rooms can be 0 for studios, keep 0 but drop extreme outliers
        df.loc[df["living_rooms"] > 20, "living_rooms"] = pd.NA
    imputer = KNNImputer(n_neighbors=n_neighbors)
    df[existing] = imputer.fit_transform(df[existing])
    return df


def fill_epc_unknown(df: pd.DataFrame, col: str = "epc_rating") -> pd.DataFrame:
    """Replace missing EPC rating with 'Unknown'."""
    df = df.copy()
    if col in df.columns:
        df[col] = df[col].fillna("Unknown")
    return df


def preprocess_pipeline(
    data_path: str = "data/raw/zoopla_raw.csv",
    save_path: str | None = "data/cleaned/zoopla_cleaned.csv",
) -> pd.DataFrame:
    """
    Full preprocessing pipeline: load, clean price, drop duplicates,
    impute bedrooms/bathrooms (median), area (KNN), EPC (Unknown), then save.
    """
    df = load_raw(data_path)
    df = clean_price(df)
    df = remove_duplicates(df)
    df = impute_bedrooms_bathrooms(df)
    df = impute_area_knn(df)
    df = fill_epc_unknown(df)
    if save_path:
        df.to_csv(save_path, index=False)
    return df
