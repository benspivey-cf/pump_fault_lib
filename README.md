# Pump Fault Simulator & Anomaly Detection Library

Synthetic water pump fault simulation at 1-minute resolution over 3–10 years, paired with state-of-the-art anomaly detection models.

## Features

### Fault Simulator
Generates realistic multi-variate sensor features (42 columns) for a centrifugal water pump, including:

| Fault Type | Physics Basis | Primary Indicators |
|---|---|---|
| `bearing_inner` | BPFI envelope, ISO 17359 4-stage | kurtosis, env_bpfi_amplitude |
| `bearing_outer` | BPFO envelope, no shaft sidebands | kurtosis, env_bpfo_amplitude |
| `bearing_ball` | BSF envelope, complex pattern | env_bsf_amplitude, env_energy_ratio |
| `cavitation` | NPSH collapse, bubble implosion | hydraulic_efficiency, npsh_margin |
| `imbalance` | 1× synchronous radial force | vib_radial_x/y_rms |
| `misalignment` | 2× + axial forcing | vib_axial_rms |
| `rotor_bar` | MCSA sidebands at fs±2sf | current_sideband_left/right |
| `stator_fault` | Negative-sequence current | current_imbalance, motor_winding_temp |
| `impeller_wear` | H-Q curve degradation | hydraulic_efficiency, pump_efficiency_ratio |

All faults follow **Weibull degradation** (calibrated k, λ) with ISO 17359 stage classification (0–3).

### Anomaly Detectors

| Detector | Architecture | Anomaly Score |
|---|---|---|
| `LSTMAEDetector` | Bidirectional LSTM-AE | Reconstruction MSE |
| `ConvAEDetector` | 1D Conv-AE | Reconstruction MSE |
| `VAEDetector` | VAE with β-annealing | −ELBO = MSE + β·KL |
| `TCNForecastDetector` | Dilated causal TCN | One-step forecast error |
| `IsolationForestDetector` | IF + SHAP explainability | Isolation score |
| `FITSDetector` | Complex freq-domain MLP | Low-pass reconstruction error |
| `TimesNetDetector` | 2D Inception on folded periods | Reconstruction MSE |
| `PatchTSTDetector` | Channel-independent Transformer | Masked patch reconstruction |
| `PINNDetector` | TCN + affinity law residuals | Neural score + ‖r_Q, r_H, r_P‖² |
| `EnsembleDetector` | Weighted score fusion | Mean/max/rank aggregation |

All detectors share a common interface: `fit(X)`, `score(X)`, `predict(X)`, `explain(X)`.

## Quick Start

```python
from pump_fault_lib.config import FaultType, PumpConfig, SimulatorConfig
from pump_fault_lib.simulator.fault_simulator import FaultSimulator
from pump_fault_lib.detectors.lstm_ae import LSTMAEDetector
from pump_fault_lib.detectors.pinn import PINNDetector

# 1. Simulate 5 years with a bearing fault
sim = FaultSimulator()
sim.add_fault(FaultType.BEARING_INNER, onset_year=2.0)
df = sim.generate()  # ~2.6M rows × 47 columns

# 2. Train on healthy data
healthy = df[df["fault_type"] == "healthy"]
detector = PINNDetector()
detector.fit(healthy)

# 3. Score the full dataset
scores = detector.score_normalized(df)

# 4. Physics explanation
explanation = detector.explain(df)
# Returns: score_physics, score_data per sample
```

## Physics: Pump Affinity Laws (PINN)

The PINN uses dimensionless residuals:

```
r_Q = Q/Q_r − N/N_r          (flow law)
r_H = H/H_r − (N/N_r)²       (head law)
r_P = P/P_r − (N/N_r)³       (power law)
```

Healthy operation: r ≈ 0. Faults break these relationships (cavitation: r_H ↑; impeller wear: r_H ↑ + r_Q ↑; stator fault: r_P < 0).

## Bearing Fault Frequencies

Computed from rolling element geometry (ISO 15243):

```
BPFI = (N_b/2) · f_r · (1 + (d/D)·cos α)
BPFO = (N_b/2) · f_r · (1 − (d/D)·cos α)
BSF  = (D/2d)  · f_r · (1 − (d/D)²·cos²α)
FTF  = (1/2)   · f_r · (1 − (d/D)·cos α)
```

## Installation

```bash
pip install -r requirements.txt
python examples/demo.py
```

## References
- ISO 17359:2018 — Condition monitoring and diagnostics of machines
- Randall (2011) — Vibration-based Condition Monitoring
- Gülich (2020) — Centrifugal Pumps
- Thomson & Fenger (2001) — Motor Current Signature Analysis
- Wu et al. (2023) — TimesNet (ICLR 2023)
- Nie et al. (2023) — PatchTST (ICLR 2023)
- Xu et al. (2023) — FITS (ICLR 2024)
- Raissi et al. (2019) — Physics-Informed Neural Networks
