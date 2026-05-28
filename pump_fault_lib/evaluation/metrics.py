"""Evaluation metrics for anomaly detection on pump fault data."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def detection_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Compute AUC-ROC and AUPR for binary anomaly labels."""
    y_bin = (y_true != "healthy").astype(int) if y_true.dtype == object else y_true.astype(int)
    if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        return {"auc_roc": float("nan"), "aupr": float("nan")}
    return {
        "auc_roc": roc_auc_score(y_bin, scores),
        "aupr": average_precision_score(y_bin, scores),
    }


def detection_latency(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    resolution_minutes: int = 1,
) -> float:
    """Minutes from fault onset to first threshold crossing."""
    fault_start = np.where(y_true > 0)[0]
    if len(fault_start) == 0:
        return float("nan")
    onset = fault_start[0]
    crossings = np.where(scores[onset:] > threshold)[0]
    if len(crossings) == 0:
        return float("inf")
    return float(crossings[0] * resolution_minutes)
