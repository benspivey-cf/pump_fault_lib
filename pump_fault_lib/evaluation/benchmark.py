"""Benchmark harness: fit and compare all detectors on a labeled dataset."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from pump_fault_lib.detectors.base_detector import BaseAnomalyDetector
from pump_fault_lib.evaluation.metrics import detection_metrics, detection_latency
from pump_fault_lib.simulator.feature_engine.feature_schema import FEATURE_COLUMNS


class BenchmarkHarness:
    """Fit each detector on healthy data, score the full dataset, report metrics."""

    def __init__(self, detectors: list[BaseAnomalyDetector]):
        self.detectors = detectors
        self.results_: pd.DataFrame | None = None

    def run(
        self,
        df: pd.DataFrame,
        healthy_mask: np.ndarray | None = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
        X = df[feature_cols]

        if healthy_mask is None:
            healthy_mask = df["fault_type"] == "healthy" if "fault_type" in df.columns else np.ones(len(df), bool)

        X_train = X[healthy_mask]
        y_true = (df["fault_severity"] > 0.0).values if "fault_severity" in df.columns else np.zeros(len(df))

        rows = []
        for det in self.detectors:
            name = det.model_name
            if verbose:
                print(f"Fitting {name}...")

            t0 = time.time()
            det.fit(X_train)
            fit_time = time.time() - t0

            t0 = time.time()
            scores = det.score_normalized(X)
            infer_time = time.time() - t0

            m = detection_metrics(y_true, scores)
            latency = detection_latency(y_true.astype(int), scores, det._threshold)

            rows.append({
                "model": name,
                "auc_roc": m["auc_roc"],
                "aupr": m["aupr"],
                "detection_latency_min": latency,
                "fit_time_s": fit_time,
                "infer_time_s": infer_time,
            })
            if verbose:
                print(f"  AUC-ROC={m['auc_roc']:.3f}  AUPR={m['aupr']:.3f}  latency={latency:.0f}min")

        self.results_ = pd.DataFrame(rows).set_index("model")
        return self.results_
