"""FaultSimulator: generates multi-year water pump sensor data with injected faults.

Usage
-----
    sim = FaultSimulator(pump_config=PumpConfig(), sim_config=SimulatorConfig())
    sim.add_fault(FaultType.BEARING_INNER, onset_year=1.5)
    sim.add_fault(FaultType.CAVITATION, onset_year=3.0)
    df = sim.generate()
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from pump_fault_lib.config import (
    PumpConfig, SimulatorConfig, FaultType, HealthStage, OperatingRegime
)
from pump_fault_lib.simulator.degradation_models import FAULT_DEGRADATION
from pump_fault_lib.simulator.operating_point import (
    build_operating_trajectory, solve_operating_point, compute_power, npsh_available
)
from pump_fault_lib.simulator.fault_profiles import FAULT_CLASSES, FaultInjectionSpec
from pump_fault_lib.simulator.noise_models import apply_all_noise
from pump_fault_lib.simulator.feature_engine.feature_schema import FEATURE_COLUMNS, LABEL_COLUMNS
from pump_fault_lib.physics.bearing_kinematics import bearing_fault_frequencies
from pump_fault_lib.physics.mcsa import motor_slip


@dataclass
class _FaultEntry:
    spec: FaultInjectionSpec
    profile: object  # BaseFault instance


class FaultSimulator:
    """Simulates a water pump with realistic multi-variate sensor features.

    The simulator operates in three phases:
    1. Generate healthy baseline operating trajectory (speed, temperature, pressure).
    2. Compute physics-based healthy feature values at each timestep.
    3. For each injected fault, apply severity-modulated feature perturbations.

    Output is a pandas DataFrame with DatetimeIndex at 1-minute resolution.
    """

    def __init__(
        self,
        pump_config: Optional[PumpConfig] = None,
        sim_config: Optional[SimulatorConfig] = None,
    ):
        self.cfg = pump_config or PumpConfig()
        self.sim = sim_config or SimulatorConfig()
        self._faults: list[_FaultEntry] = []
        self._rng = np.random.default_rng(self.sim.seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_fault(
        self,
        fault_type: FaultType,
        onset_year: float,
        label: str = "",
    ) -> "FaultSimulator":
        """Schedule a fault to begin at onset_year (fractional years from start)."""
        onset_minute = int(onset_year * 365.25 * 24 * 60)
        spec = FaultInjectionSpec(
            fault_type=fault_type,
            onset_minute=onset_minute,
            label=label or fault_type.value,
        )
        profile_cls = FAULT_CLASSES[fault_type]
        self._faults.append(_FaultEntry(spec=spec, profile=profile_cls()))
        return self

    def generate(self, start_date: str = "2020-01-01") -> pd.DataFrame:
        """Generate the full simulation and return a labeled DataFrame.

        Parameters
        ----------
        start_date : ISO date string for the DatetimeIndex start
        """
        n = int(self.sim.duration_years * 365.25 * 24 * 60)
        index = pd.date_range(start_date, periods=n, freq="1min")

        op = build_operating_trajectory(
            n, self.cfg, self._rng, self.sim.seasonal_temp_amplitude_c
        )

        features = self._build_healthy_features(n, op)
        labels = self._build_labels(n)

        self._apply_faults(features, labels, op, n)

        apply_all_noise(
            features,
            self.sim.noise_level,
            self.sim.sensor_dropout_rate,
            self._rng,
        )

        df = pd.DataFrame(features, index=index)
        label_df = pd.DataFrame(labels, index=index)
        df = pd.concat([df, label_df], axis=1)
        df.index.name = "timestamp"
        return df

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_healthy_features(
        self, n: int, op: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        N = op["N"]
        fluid_temp = op["fluid_temp"]
        suction_p = op["suction_p"]

        # Solve operating point at each timestep (vectorised approximation)
        Q = self.cfg.Q_r * (N / self.cfg.N_r)
        H_nominal = self.cfg.H_r * (N / self.cfg.N_r) ** 2

        # Add operating-point scatter around nominal (system curve variation)
        Q += self._rng.normal(0, 0.01 * self.cfg.Q_r, n)
        H = H_nominal + self._rng.normal(0, 0.005 * self.cfg.H_r, n)
        Q = np.maximum(Q, 0.1)
        H = np.maximum(H, 1.0)

        # Power and efficiency
        P_shaft = self.cfg.P_r * (N / self.cfg.N_r) ** 3
        rho, g = 1000.0, 9.81
        P_hydraulic = rho * g * (Q / 3600.0) * H / 1000.0
        eta = np.clip(P_hydraulic / (P_shaft + 1e-6), 0.3, 0.95)

        # NPSH
        NPSHa = npsh_available(suction_p, fluid_temp)
        npsh_margin = NPSHa - self.cfg.npsh_required_m

        # Bearing fault frequencies at current speed (mid-array representative)
        N_mean = float(np.mean(N))
        bf = bearing_fault_frequencies(
            N_mean,
            self.cfg.bearing_n_balls,
            self.cfg.bearing_ball_dia_m,
            self.cfg.bearing_pitch_dia_m,
            self.cfg.bearing_contact_angle_deg,
        )

        # Motor slip and rated phase current
        slip = motor_slip(N, self.cfg.supply_freq_hz, self.cfg.motor_poles)
        I_rated = (self.cfg.P_r * 1000.0) / (np.sqrt(3) * 400.0 * 0.85)
        I_phase = I_rated * (N / self.cfg.N_r) ** 1.5  # approx VFD scaling

        # Discharge pressure from head: P_d = rho*g*H/100000 + P_suction
        P_discharge = rho * g * H / 100000.0 + suction_p

        feats: dict[str, np.ndarray] = {
            # Vibration
            "vib_de_rms":          0.15 * np.ones(n),
            "vib_nde_rms":         0.12 * np.ones(n),
            "vib_de_kurtosis":     3.0  * np.ones(n),
            "vib_nde_kurtosis":    3.0  * np.ones(n),
            "vib_de_crest_factor": 3.0  * np.ones(n),
            "vib_de_skewness":     np.zeros(n),
            "vib_de_peak":         0.45 * np.ones(n),
            "vib_radial_x_rms":    0.5  * np.ones(n),
            "vib_radial_y_rms":    0.5  * np.ones(n),
            "vib_axial_rms":       0.3  * np.ones(n),
            # Envelope
            "env_bpfi_amplitude":  0.01 * np.ones(n),
            "env_bpfo_amplitude":  0.01 * np.ones(n),
            "env_bsf_amplitude":   0.008 * np.ones(n),
            "env_ftf_amplitude":   0.005 * np.ones(n),
            "env_bpfi_snr":        5.0  * np.ones(n),
            "env_bpfo_snr":        5.0  * np.ones(n),
            "env_energy_ratio":    0.05 * np.ones(n),
            # Current
            "current_rms_a":          I_phase.copy(),
            "current_rms_b":          I_phase.copy(),
            "current_rms_c":          I_phase.copy(),
            "current_thd":            3.5  * np.ones(n),
            "current_imbalance":      0.5  * np.ones(n),
            "current_sideband_left":  np.zeros(n),
            "current_sideband_right": np.zeros(n),
            "current_rotor_sideband_1": np.zeros(n),
            "voltage_thd":            2.0  * np.ones(n),
            "power_factor":           0.85 * np.ones(n),
            # Process
            "flow_rate":              Q,
            "discharge_pressure":     P_discharge,
            "suction_pressure":       suction_p,
            "differential_pressure":  H,
            "shaft_speed":            N,
            "shaft_power":            P_shaft,
            "hydraulic_efficiency":   eta * 100.0,
            "pump_efficiency_ratio":  np.ones(n),
            "npsh_available":         NPSHa,
            "npsh_margin":            npsh_margin,
            # Thermal
            "motor_winding_temp": 80.0 + fluid_temp * 0.3 * np.ones(n),
            "bearing_de_temp":    50.0 + fluid_temp * 0.2 * np.ones(n),
            "bearing_nde_temp":   48.0 + fluid_temp * 0.2 * np.ones(n),
            "fluid_temperature":  fluid_temp.copy(),
            "motor_frame_temp":   60.0 + fluid_temp * 0.1 * np.ones(n),
        }

        # Small natural correlations (speed-dependent bearing temp)
        speed_ratio = N / self.cfg.N_r
        feats["bearing_de_temp"] += 5.0 * (speed_ratio - 1.0)
        feats["bearing_nde_temp"] += 5.0 * (speed_ratio - 1.0)

        return feats

    def _build_labels(self, n: int) -> dict[str, np.ndarray]:
        return {
            "fault_type":   np.full(n, FaultType.HEALTHY.value, dtype=object),
            "fault_severity": np.zeros(n, dtype=float),
            "health_stage":   np.zeros(n, dtype=int),
            "operating_regime": np.full(n, OperatingRegime.NORMAL.value, dtype=object),
            "time_since_fault_onset_hours": np.full(n, np.nan),
        }

    def _apply_faults(
        self,
        features: dict[str, np.ndarray],
        labels: dict[str, np.ndarray],
        op: dict[str, np.ndarray],
        n: int,
    ) -> None:
        for entry in self._faults:
            onset = entry.spec.onset_minute
            if onset >= n:
                continue

            fault_minutes = np.arange(n, dtype=float) - onset
            hours_since_onset = np.maximum(fault_minutes, 0.0) / 60.0

            deg_params = FAULT_DEGRADATION[entry.spec.fault_type]
            severity = deg_params.severity(hours_since_onset)
            # Zero severity before onset
            severity[:onset] = 0.0

            # Build per-timestep feature slices for the fault to modify
            # We pass the full arrays; fault profile modifies only active region
            active = severity > 0.0
            if not active.any():
                continue

            # Extract sub-arrays for active period
            active_feats = {k: v[active].copy() for k, v in features.items()}
            active_op = {k: v[active] for k, v in op.items()}

            entry.profile.apply(active_feats, severity[active], active_op)

            # Write back
            for k in active_feats:
                features[k][active] = active_feats[k]

            # Update labels (most severe fault wins per timestep)
            stage = deg_params.stage(severity)
            update_mask = active & (severity > labels["fault_severity"])
            labels["fault_type"][update_mask] = entry.spec.fault_type.value
            labels["fault_severity"][update_mask] = severity[update_mask]
            labels["health_stage"][update_mask] = stage[update_mask]
            labels["time_since_fault_onset_hours"][update_mask] = hours_since_onset[update_mask]
