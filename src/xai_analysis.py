"""
Explainable AI (XAI): SHAP and Permutation Feature Importance.
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


def shap_tree_explainer(model, X: pd.DataFrame, **kwargs):
    """SHAP TreeExplainer. Returns explainer and shap_values if shap is installed."""
    if not HAS_SHAP:
        return None, None
    explainer = shap.TreeExplainer(model, X, **kwargs)
    shap_values = explainer.shap_values(X)
    return explainer, shap_values


def permutation_importance_ranking(
    model, X: pd.DataFrame, y: pd.Series, n_repeats: int = 10, random_state: int = 42
) -> pd.DataFrame:
    """Compute permutation importance and return sorted DataFrame."""
    perm = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state, scoring="r2"
    )
    imp = pd.DataFrame(
        {"importance_mean": perm.importances_mean, "importance_std": perm.importances_std},
        index=X.columns,
    ).sort_values("importance_mean", ascending=False)
    return imp
