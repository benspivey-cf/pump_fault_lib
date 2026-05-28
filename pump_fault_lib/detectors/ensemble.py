"""Ensemble anomaly detector: combines multiple detectors via weighted score fusion.

Supports soft voting (score averaging), rank aggregation, and max-vote fusion.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Optional

from pump_fault_lib.detectors.base_detector import BaseAnomalyDetector


class EnsembleDetector(BaseAnomalyDetector):
    """Combine multiple detectors into a single ensemble.

    Parameters
    ----------
    detectors : list of BaseAnomalyDetector subclasses (already instantiated)
    weights : optional per-detector weights (default: uniform)
    fusion : 'mean', 'max', or 'rank' (rank average)
    """

    def __init__(
        self,
        detectors: list[BaseAnomalyDetector],
        weights: Optional[list[float]] = None,
        fusion: str = "mean",
    ):
        super().__init__()
        self.detectors = detectors
        self.weights = weights or [1.0] * len(detectors)
        assert len(self.weights) == len(self.detectors)
        assert fusion in ("mean", "max", "rank")
        self.fusion = fusion

    @property
    def requires_sequence(self) -> bool:
        return any(d.requires_sequence for d in self.detectors)

    def fit(self, X: pd.DataFrame, **kwargs) -> "EnsembleDetector":
        for det in self.detectors:
            det.fit(X, **kwargs)
        all_scores = np.stack([det.score_normalized(X) for det in self.detectors], axis=1)
        ensemble_scores = self._fuse(all_scores)
        self._calibrate_threshold(ensemble_scores)
        self._fitted = True
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        all_scores = np.stack([det.score_normalized(X) for det in self.detectors], axis=1)
        return self._fuse(all_scores)

    def _fuse(self, scores: np.ndarray) -> np.ndarray:
        w = np.array(self.weights)
        w = w / w.sum()
        if self.fusion == "mean":
            return (scores * w).sum(axis=1)
        if self.fusion == "max":
            return scores.max(axis=1)
        if self.fusion == "rank":
            # Rank aggregation: average of percentile ranks
            ranks = np.argsort(np.argsort(scores, axis=0), axis=0).astype(float)
            ranks /= len(scores)
            return (ranks * w).sum(axis=1)
        raise ValueError(f"Unknown fusion: {self.fusion}")

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-detector normalized score as column."""
        data = {
            det.model_name: det.score_normalized(X)
            for det in self.detectors
        }
        return pd.DataFrame(data, index=X.index)
