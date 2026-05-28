"""Pump operating point engine: H-Q curve intersection and affinity law scaling.

The pump H-Q curve is modeled as:
    H(Q, N) = a0*(N/Nr)^2 - a2*(Q/(N/Nr))^2

The system curve is:
    Hsys(Q) = H_static + R*Q^2

Operating point (Q_op, H_op) is the intersection, solved via Newton iteration.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from pump_fault_lib.config import PumpConfig


@dataclass
class OperatingPoint:
    Q: float    # m³/h
    H: float    # m
    N: float    # RPM
    P: float    # kW
    eta: float  # efficiency (0–1)
    npsh_margin: float  # m


def pump_head(Q: float, N: float, cfg: PumpConfig, wear_factor: float = 0.0) -> float:
    """H-Q curve, Weisner model, affinity-law consistent, with optional impeller wear."""
    ratio = N / cfg.N_r
    q_scaled = Q / ratio if ratio > 0 else Q
    H = (cfg.hq_a0 - cfg.hq_a1 * q_scaled - cfg.hq_a2 * q_scaled ** 2) * ratio ** 2
    return H * (1.0 - wear_factor * 0.4)  # wear degrades head by up to 40%


def system_head(Q: float, cfg: PumpConfig) -> float:
    return cfg.system_static_head_m + cfg.system_resistance * Q ** 2


def solve_operating_point(
    N: float,
    cfg: PumpConfig,
    wear_factor: float = 0.0,
) -> tuple[float, float]:
    """Newton solve for Q,H at pump-system intersection."""
    Q = cfg.Q_r * (N / cfg.N_r)  # initial guess: affinity-scaled rated flow
    for _ in range(50):
        Hp = pump_head(Q, N, cfg, wear_factor)
        Hs = system_head(Q, cfg)
        residual = Hp - Hs
        # dHp/dQ
        ratio = N / cfg.N_r if N > 0 else 1.0
        q_s = Q / ratio
        dHp_dq = -(cfg.hq_a1 + 2 * cfg.hq_a2 * q_s) * ratio * (1.0 - wear_factor * 0.4)
        dHs_dq = 2 * cfg.system_resistance * Q
        dR_dQ = dHp_dq - dHs_dq
        if abs(dR_dQ) < 1e-12:
            break
        Q -= residual / dR_dQ
        Q = max(Q, 1.0)  # clamp to positive flow
        if abs(residual) < 1e-6:
            break
    H = pump_head(Q, N, cfg, wear_factor)
    return Q, H


def compute_power(Q: float, H: float, cfg: PumpConfig, motor_degradation: float = 0.0) -> tuple[float, float]:
    """Shaft power from hydraulic power and efficiency."""
    rho = 1000.0  # kg/m³
    g = 9.81
    P_hydraulic = rho * g * (Q / 3600.0) * H / 1000.0  # kW
    # efficiency degrades with motor faults
    eta = cfg.rated_efficiency * (1.0 - 0.3 * motor_degradation)
    eta = max(eta, 0.3)
    P_shaft = P_hydraulic / eta
    return P_shaft, eta


def npsh_available(suction_pressure_bar: float, fluid_temp_c: float = 20.0) -> float:
    """Compute NPSHa from suction pressure and vapor pressure."""
    rho = 1000.0
    g = 9.81
    # Antoine equation simplified for water vapor pressure
    Pv_kPa = 0.6113 * np.exp(17.27 * fluid_temp_c / (fluid_temp_c + 237.3))
    Patm_kPa = suction_pressure_bar * 100.0
    return (Patm_kPa - Pv_kPa) * 1000.0 / (rho * g)


def build_operating_trajectory(
    n_minutes: int,
    cfg: PumpConfig,
    rng: np.random.Generator,
    seasonal_temp_amplitude: float = 5.0,
) -> dict[str, np.ndarray]:
    """Generate a realistic multi-year operating trajectory."""
    t = np.arange(n_minutes, dtype=float)  # minutes from start
    t_hours = t / 60.0
    t_years = t / (60.0 * 24.0 * 365.25)

    # Speed: mostly rated with slow VFD-like drifts + daily load cycles
    daily_cycle = 0.03 * np.sin(2 * np.pi * t / (60 * 24))
    weekly_cycle = 0.02 * np.sin(2 * np.pi * t / (60 * 24 * 7))
    speed_noise = rng.normal(0, 0.005, n_minutes)
    speed_ratio = 1.0 + daily_cycle + weekly_cycle + speed_noise
    N = np.clip(cfg.N_r * speed_ratio, cfg.N_r * 0.6, cfg.N_r * 1.05)

    # Seasonal fluid temperature
    fluid_temp = 20.0 + seasonal_temp_amplitude * np.sin(2 * np.pi * t_years)

    # Suction pressure with slow drift and noise
    suction_p = 1.5 + 0.05 * np.sin(2 * np.pi * t_years * 2) + rng.normal(0, 0.01, n_minutes)

    return {
        "N": N,
        "fluid_temp": fluid_temp,
        "suction_p": suction_p,
    }
