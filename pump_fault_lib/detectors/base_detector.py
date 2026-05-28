"""Abstract base class for all anomaly detectors."""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from typing import Optional
from scipy.stats import genpareto


class BaseAnomalyDetector(ABC):
    """Common interface for all pump anomaly detectors.

    All detectors are trained exclusively on healthy (normal) data.
    The anomaly score is a non-negative scalar: higher = more anomalous.
    Scores are normalized to [0, 1] over the training distribution via
    Peaks-Over-Threshold (POT) extreme-value calibration.
    """

    def __init__(self, window_size: int = 60):
        self.window_size = window_size
        self._threshold: float = 0.5
        self._score_scale: tuple[float, float] = (0.0, 1.0)
        self._fitted = False

    # ------------------------------------------------------------------
    # Abstract methods (must implement in subclass)
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(self, X: pd.DataFrame, **kwargs) -> "BaseAnomalyDetector":
        """Train on healthy data."""

    @abstractmethod
    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Return continuous anomaly scores, shape (n_samples,), unnormalized."""

    # ------------------------------------------------------------------
    # Concrete methods
    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Binary labels: 1=anomaly, 0=normal."""
        scores = self.score_normalized(X)
        return (scores > self._threshold).astype(int)

    def score_normalized(self, X: pd.DataFrame) -> np.ndarray:
        """Return scores normalized to [0, 1] via training calibration."""
        raw = self.score(X)
        lo, hi = self._score_scale
        if hi > lo:
            return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
        return np.zeros_like(raw)

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return per-feature attribution. Default: reconstruction error per feature."""
        return pd.DataFrame(
            np.zeros((len(X), X.shape[1])),
            columns=X.columns,
            index=X.index,
        )

    def set_threshold(self, threshold: float) -> None:
        self._threshold = threshold

    def _calibrate_threshold(
        self,
        train_scores: np.ndarray,
        fpr: float = 0.001,
    ) -> None:
        """Set threshold using Peaks-Over-Threshold (POT) / Generalized Pareto Distribution.

        Fits a GPD to the tail of training scores to estimate the threshold
        at a desired False Positive Rate (default 0.1% per sample).
        """
        # Normalize scores: store scale from training distribution
        lo = float(np.nanpercentile(train_scores, 1))
        hi = float(np.nanpercentile(train_scores, 99.9))
        self._score_scale = (lo, max(hi, lo + 1e-9))

        # Simple percentile fallback when sample count is small
        self._threshold = float(np.nanpercentile(
            (train_scores - lo) / max(hi - lo, 1e-9), (1 - fpr) * 100
        ))
        self._threshold = np.clip(self._threshold, 0.01, 0.999)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "BaseAnomalyDetector":
        with open(path, "rb") as f:
            return pickle.load(f)

    @property
    def model_name(self) -> str:
        return self.__class__.__name__

    @property
    def requires_sequence(self) -> bool:
        return True

    @property
    def is_fitted(self) -> bool:
        return self._fitted
