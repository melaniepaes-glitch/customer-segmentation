"""Feature transformation and K-Means model selection."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, K_RANGE, N_INIT, RANDOM_STATE


def outlier_summary(df: pd.DataFrame, features=FEATURES) -> pd.DataFrame:
    """Count IQR outliers per feature.

    This is informational only. Outliers are deliberately RETAINED: the
    log1p transform below dampens their influence on the distance
    calculations, and the extreme spenders are genuine, commercially
    important customers rather than data errors.
    """
    rows = []
    for column in features:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[column] < lower) | (df[column] > upper)).sum())
        rows.append({"Feature": column, "Outliers": n_out,
                     "Lower_Bound": lower, "Upper_Bound": upper})
    return pd.DataFrame(rows)


def scale_features(df: pd.DataFrame, features=FEATURES) -> np.ndarray:
    """log1p to reduce right skew, then standardise."""
    transformed = np.log1p(df[features].to_numpy(dtype=float))
    return StandardScaler().fit_transform(transformed)


def _kmeans(k: int) -> KMeans:
    return KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)


def evaluate_k(scaled: np.ndarray, k_values=K_RANGE) -> pd.DataFrame:
    """Inertia (elbow) and average silhouette score for each K."""
    rows = []
    for k in k_values:
        model = _kmeans(k)
        labels = model.fit_predict(scaled)
        rows.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette_Score": silhouette_score(scaled, labels),
        })
    return pd.DataFrame(rows)


def fit_clusters(scaled: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    """Fit the final model; return labels and the silhouette score."""
    labels = _kmeans(int(k)).fit_predict(scaled)
    return labels, silhouette_score(scaled, labels)
