"""Isolation Forest + SHAP anomaly detector.

Uses sklearn IsolationForest with optional rolling window statistics to capture
short-term temporal dynamics. SHAP TreeExplainer provides exact Shapley values.

Reference: Liu et al. (2012) "Isolation-Based Anomaly Detection" ACM TKDD;
Lundberg & Lee (2017) "A Unified Approach to Interpreting Model Predictions" NeurIPS.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
from typing import Optional

from pump_fault_lib.detectors.base_detector import BaseAnomalyDetector
from pump_fault_lib.config import DetectorConfig


class IsolationForestDetector(BaseAnomalyDetector):
    """Isolation Forest with SHAP explainability.

    When use_window_stats=True, appends rolling mean and std (over window_size)
    to the feature vector, doubling dimensionality and capturing short-term dynamics.
    """

    def __init__(
        self,
        cfg: DetectorConfig = None,
        n_estimators: int = 300,
        contamination: float = 0.005,
        use_window_stats: bool = True,
    ):
        self.cfg = cfg or DetectorConfig()
        super().__init__(window_size=self.cfg.window_size)
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.use_window_stats = use_window_stats
        self._scaler = RobustScaler()
        self._clf: Optional[IsolationForest] = None
        self._shap_explainer = None
        self._feature_names: list[str] = []

    @property
    def requires_sequence(self) -> bool:
        return False

    def fit(self, X: pd.DataFrame, **kwargs) -> "IsolationForestDetector":
        numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
        self._feature_names = numeric_cols.copy()
        data = X[numeric_cols].ffill().fillna(0).values

        if self.use_window_stats:
            data, extra_names = self._add_window_stats(X[numeric_cols])
            self._feature_names = numeric_cols + extra_names

        scaled = self._scaler.fit_transform(data)

        self._clf = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1,
        )
        self._clf.fit(scaled)

        # Build SHAP explainer on a subsample (SHAP is exact for trees, but large N is slow)
        subsample_size = min(5000, len(scaled))
        idx = np.random.default_rng(0).integers(0, len(scaled), subsample_size)
        try:
            import shap
            self._shap_explainer = shap.TreeExplainer(self._clf, scaled[idx], feature_names=self._feature_names)
        except Exception:
            self._shap_explainer = None

        train_scores = -self._clf.score_samples(scaled)
        self._calibrate_threshold(train_scores)
        self._fitted = True
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        numeric_cols = [c for c in X.select_dtypes(include=np.number).columns if c in self._feature_names or not self.use_window_stats]
        data = X.select_dtypes(include=np.number).ffill().fillna(0).values
        if self.use_window_stats:
            data, _ = self._add_window_stats(X.select_dtypes(include=np.number))
        scaled = self._scaler.transform(data)
        return -self._clf.score_samples(scaled)

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        if self._shap_explainer is None:
            return super().explain(X)
        data = X.select_dtypes(include=np.number).ffill().fillna(0).values
        if self.use_window_stats:
            data, _ = self._add_window_stats(X.select_dtypes(include=np.number))
        scaled = self._scaler.transform(data)
        import shap
        shap_vals = self._shap_explainer.shap_values(scaled)
        return pd.DataFrame(shap_vals, columns=self._feature_names, index=X.index)

    def _add_window_stats(self, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        """Append rolling mean and std features."""
        W = self.cfg.window_size
        arr = df.ffill().fillna(0).values
        roll_mean = pd.DataFrame(arr).rolling(W, min_periods=1).mean().values
        roll_std = pd.DataFrame(arr).rolling(W, min_periods=1).std().fillna(0).values
        combined = np.hstack([arr, roll_mean, roll_std])
        extra_names = (
            [f"{c}_rollmean" for c in df.columns]
            + [f"{c}_rollstd" for c in df.columns]
        )
        return combined, extra_names
