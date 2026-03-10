"""
Clustering models for housing market segmentation.
K-Means and Hierarchical (Agglomerative) clustering with StandardScaler and PCA visualisation.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def get_clustering_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Select and return numeric features for clustering: price, area_sqft, bedrooms, price_per_sqft."""
    cols = ["price", "area_sqft", "bedrooms", "price_per_sqft"]
    available = [c for c in cols if c in df.columns]
    X = df[available].copy()
    X = X.replace([np.inf, -np.inf], np.nan).dropna()
    return X, available


def scale_features(X: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """Standardise features. Returns array and fitted scaler."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def fit_kmeans(X: np.ndarray, n_clusters: int = 4, random_state: int = 42) -> KMeans:
    """Fit K-Means and return fitted model."""
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    km.fit(X)
    return km


def elbow_silhouette(X: np.ndarray, k_range: range = range(2, 11)) -> tuple[list, list]:
    """Compute inertia and silhouette for each k. Returns (inertias, silhouettes)."""
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        if k >= 2:
            silhouettes.append(silhouette_score(X, labels))
        else:
            silhouettes.append(np.nan)
    return inertias, silhouettes


def fit_agglomerative(
    X: np.ndarray, n_clusters: int = 4, linkage: str = "ward"
) -> AgglomerativeClustering:
    """Fit AgglomerativeClustering (ward for Euclidean)."""
    ac = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    ac.fit(X)
    return ac


def pca_2d(X: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, PCA]:
    """Project to 2D for visualisation. Returns transformed array and fitted PCA."""
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    return X_pca, pca
