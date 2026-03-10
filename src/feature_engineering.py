"""
Feature engineering for Zoopla housing data.
Adds price_per_sqft, total_rooms, epc_score, postcode_area, and text-based binary features.
"""
import re
import numpy as np
import pandas as pd

EPC_MAP = {
    "A": 7, "B": 6, "C": 5, "D": 4, "E": 3, "F": 2, "G": 1, "Unknown": 0
}
POSTCODE_PATTERN = re.compile(r"[A-Z]{1,2}[0-9][0-9A-Z]?\s?[0-9][A-Z]{2}", re.IGNORECASE)
OUTWARD_POSTCODE_PATTERN = re.compile(r"\b([A-Z]{1,2}[0-9]{1,2}[A-Z]?)\b", re.IGNORECASE)


def add_price_per_sqft(df: pd.DataFrame) -> pd.DataFrame:
    """Price per square foot (avoid div by zero)."""
    df = df.copy()
    if "area_sqft" in df.columns and "price" in df.columns:
        df["price_per_sqft"] = df["price"] / df["area_sqft"].replace(0, np.nan)
    return df


def add_total_rooms(df: pd.DataFrame) -> pd.DataFrame:
    """Total rooms = bedrooms + bathrooms + living_rooms."""
    df = df.copy()
    cols = ["bedrooms", "bathrooms", "living_rooms"]
    if all(c in df.columns for c in cols):
        df["total_rooms"] = df[cols].sum(axis=1)
    return df


def add_epc_score(df: pd.DataFrame, col: str = "epc_rating") -> pd.DataFrame:
    """Map EPC rating to numeric score."""
    df = df.copy()
    if col in df.columns:
        df["epc_score"] = df[col].map(EPC_MAP).fillna(0).astype(int)
    return df


def extract_postcode_area(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract postcode-like signals from address/description.
    - `postcode_area`: full postcode if present (e.g., SW11 2AA)
    - `postcode_outward`: outward code (e.g., SW11, CR2) which is common in listing addresses
    """
    df = df.copy()
    def extract_full(text):
        if pd.isna(text):
            return None
        m = POSTCODE_PATTERN.search(str(text))
        return m.group(0).strip().upper() if m else None
    def extract_outward(text):
        if pd.isna(text):
            return None
        s = str(text).upper()
        # Prefer tokens near end of the address string
        tokens = re.findall(OUTWARD_POSTCODE_PATTERN, s)
        if not tokens:
            return None
        # Heuristic: last outward-like token is usually the postcode district (e.g. "CR2", "HA2")
        return tokens[-1]

    if "address" in df.columns:
        df["postcode_area"] = df["address"].apply(extract_full)
        df["postcode_outward"] = df["address"].apply(extract_outward)
    elif "description" in df.columns:
        df["postcode_area"] = df["description"].apply(extract_full)
        df["postcode_outward"] = df["description"].apply(extract_outward)
    else:
        df["postcode_area"] = None
        df["postcode_outward"] = None
    return df


def _has_keyword(text, keywords: list) -> bool:
    if pd.isna(text):
        return False
    t = str(text).lower()
    return any(kw.lower() in t for kw in keywords)


def add_text_features(df: pd.DataFrame, desc_col: str = "description") -> pd.DataFrame:
    """Binary features from description: has_garden, has_parking, has_balcony, recently_renovated."""
    df = df.copy()
    if desc_col not in df.columns:
        return df
    df["has_garden"] = df[desc_col].apply(
        lambda x: _has_keyword(x, ["garden", "gardens", "private garden"])
    ).astype(int)
    df["has_parking"] = df[desc_col].apply(
        lambda x: _has_keyword(x, ["parking", "driveway", "garage", "allocated parking"])
    ).astype(int)
    df["has_balcony"] = df[desc_col].apply(
        lambda x: _has_keyword(x, ["balcony", "terrace", "patio"])
    ).astype(int)
    df["recently_renovated"] = df[desc_col].apply(
        lambda x: _has_keyword(x, ["renovated", "refurbished", "modern", "newly"])
    ).astype(int)
    return df


def feature_engineering_pipeline(
    data_path: str = "data/cleaned/zoopla_cleaned.csv",
    save_path: str | None = "data/processed/zoopla_features.csv",
) -> pd.DataFrame:
    """Run all feature engineering steps and optionally save."""
    df = pd.read_csv(data_path)
    df = add_price_per_sqft(df)
    df = add_total_rooms(df)
    df = add_epc_score(df)
    df = extract_postcode_area(df)
    df = add_text_features(df)
    if save_path:
        df.to_csv(save_path, index=False)
    return df
