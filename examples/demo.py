"""End-to-end demo: simulate pump faults, train detectors, benchmark.

Run: python examples/demo.py
"""
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np

from pump_fault_lib.config import FaultType, PumpConfig, SimulatorConfig, DetectorConfig
from pump_fault_lib.simulator.fault_simulator import FaultSimulator
from pump_fault_lib.simulator.feature_engine.feature_schema import FEATURE_COLUMNS
from pump_fault_lib.detectors.lstm_ae import LSTMAEDetector
from pump_fault_lib.detectors.conv_ae import ConvAEDetector
from pump_fault_lib.detectors.vae import VAEDetector
from pump_fault_lib.detectors.tcn_forecast import TCNForecastDetector
from pump_fault_lib.detectors.isolation_forest import IsolationForestDetector
from pump_fault_lib.detectors.fits import FITSDetector
from pump_fault_lib.detectors.timesnet import TimesNetDetector
from pump_fault_lib.detectors.patch_tst import PatchTSTDetector
from pump_fault_lib.detectors.pinn import PINNDetector
from pump_fault_lib.evaluation.benchmark import BenchmarkHarness


def main():
    print("=" * 60)
    print("Water Pump Fault Simulator + Anomaly Detection Demo")
    print("=" * 60)

    # ── 1. Simulate 5 years of pump operation with two injected faults ──
    print("\n[1] Generating 5-year simulation (1-min resolution) ...")
    pump_cfg = PumpConfig(
        rated_speed_rpm=1480,
        rated_flow_m3h=120,
        rated_head_m=45,
        rated_power_kw=22,
    )
    sim_cfg = SimulatorConfig(duration_years=5, seed=42)

    sim = FaultSimulator(pump_config=pump_cfg, sim_config=sim_cfg)
    # Bearing inner race fault starts at year 1.5, cavitation at year 3.5
    sim.add_fault(FaultType.BEARING_INNER, onset_year=1.5, label="bearing_inner")
    sim.add_fault(FaultType.CAVITATION, onset_year=3.5, label="cavitation")

    df = sim.generate(start_date="2020-01-01")
    print(f"   DataFrame shape: {df.shape}")
    print(f"   Columns: {list(df.columns[:8])} ... ({len(df.columns)} total)")
    print(f"   Fault distribution:\n{df['fault_type'].value_counts()}")

    # ── 2. Summary statistics by fault stage ──
    print("\n[2] Mean kurtosis by health stage:")
    print(df.groupby("health_stage")["vib_de_kurtosis"].mean().round(2))

    print("\n[3] Mean hydraulic efficiency by fault type:")
    print(df.groupby("fault_type")["hydraulic_efficiency"].mean().round(1))

    # ── 3. Save a sample to parquet ──
    out_path = "/tmp/pump_simulation.parquet"
    df.to_parquet(out_path)
    print(f"\n[4] Saved simulation to {out_path}")

    # ── 4. Quick detector demo (small config for speed) ──
    print("\n[5] Training detectors on healthy data (small config) ...")
    cfg = DetectorConfig(
        window_size=30,
        stride_train=15,
        stride_infer=5,
        batch_size=128,
        max_epochs=5,
        patience=3,
        learning_rate=1e-3,
        latent_dim=8,
    )

    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[feature_cols]
    healthy_mask = df["fault_type"] == "healthy"
    X_train = X[healthy_mask]

    # Use a fast subset for demo
    n_demo = min(50_000, len(X_train))
    X_train_demo = X_train.iloc[:n_demo]

    detectors = [
        IsolationForestDetector(cfg=cfg, n_estimators=100),
        LSTMAEDetector(cfg=cfg),
        ConvAEDetector(cfg=cfg),
        VAEDetector(cfg=cfg),
        TCNForecastDetector(cfg=cfg),
        FITSDetector(cfg=cfg),
        TimesNetDetector(cfg=cfg),
        PatchTSTDetector(cfg=cfg),
        PINNDetector(cfg=cfg),
    ]

    harness = BenchmarkHarness(detectors)
    results = harness.run(df.iloc[:100_000], healthy_mask=healthy_mask.iloc[:100_000])

    print("\n[6] Benchmark Results:")
    print(results[["auc_roc", "aupr", "detection_latency_min", "fit_time_s"]].to_string())

    # ── 5. PINN physics explanation demo ──
    print("\n[7] PINN physics explanation (first 100 anomalous samples):")
    pinn = [d for d in detectors if "PINN" in d.model_name][0]
    anomalous = df[df["fault_severity"] > 0.5].iloc[:100]
    if len(anomalous) > 0:
        expl = pinn.explain(anomalous[feature_cols])
        print(expl.describe().round(4))

    print("\nDemo complete.")


if __name__ == "__main__":
    main()
