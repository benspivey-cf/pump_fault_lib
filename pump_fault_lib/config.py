"""Global constants, pump defaults, and fault type registry."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum


class FaultType(str, Enum):
    HEALTHY = "healthy"
    BEARING_INNER = "bearing_inner"
    BEARING_OUTER = "bearing_outer"
    BEARING_BALL = "bearing_ball"
    CAVITATION = "cavitation"
    IMBALANCE = "imbalance"
    MISALIGNMENT = "misalignment"
    ROTOR_BAR = "rotor_bar"
    STATOR_FAULT = "stator_fault"
    IMPELLER_WEAR = "impeller_wear"


class HealthStage(int, Enum):
    HEALTHY = 0
    INCIPIENT = 1
    DEVELOPING = 2
    SEVERE = 3


class OperatingRegime(str, Enum):
    NORMAL = "normal"
    LOW_FLOW = "low_flow"
    HIGH_FLOW = "high_flow"
    VARIABLE_SPEED = "variable_speed"


@dataclass
class PumpConfig:
    """Centrifugal pump nameplate and geometry."""
    rated_speed_rpm: float = 1480.0       # synchronous 4-pole at 50 Hz
    rated_flow_m3h: float = 120.0
    rated_head_m: float = 45.0
    rated_power_kw: float = 22.0
    rated_efficiency: float = 0.75
    num_vanes: int = 6
    supply_freq_hz: float = 50.0
    motor_poles: int = 4

    # Bearing geometry (SKF 6309 as typical example)
    bearing_n_balls: int = 9
    bearing_ball_dia_m: float = 0.01588
    bearing_pitch_dia_m: float = 0.0656
    bearing_contact_angle_deg: float = 0.0

    # H-Q curve coefficients: H = a0*(N/Nr)^2 - a1*(N/Nr)*q - a2*q^2
    # where q = Q*(Nr/N), Nr = rated speed
    hq_a0: float = 55.0   # shutoff head / rated head ratio * rated head
    hq_a1: float = 0.0
    hq_a2: float = 0.008  # m / (m3/h)^2

    # System curve: Hsys = H_static + R*Q^2
    system_static_head_m: float = 20.0
    system_resistance: float = 0.00174   # m/(m3/h)^2  → BEP at rated point

    # NPSH
    npsh_required_m: float = 3.5
    npsh_available_m: float = 8.0

    # Nameplate references (aliases for affinity law base)
    @property
    def Q_r(self) -> float: return self.rated_flow_m3h
    @property
    def H_r(self) -> float: return self.rated_head_m
    @property
    def N_r(self) -> float: return self.rated_speed_rpm
    @property
    def P_r(self) -> float: return self.rated_power_kw


@dataclass
class SimulatorConfig:
    duration_years: float = 5.0
    resolution_minutes: int = 1
    seed: int = 42
    noise_level: float = 0.02        # fraction of signal amplitude
    sensor_dropout_rate: float = 1e-3  # probability per minute
    seasonal_temp_amplitude_c: float = 5.0


@dataclass
class DetectorConfig:
    window_size: int = 60            # minutes
    stride_train: int = 10
    stride_infer: int = 1
    batch_size: int = 256
    max_epochs: int = 100
    patience: int = 10
    learning_rate: float = 1e-3
    latent_dim: int = 16
    false_positive_rate: float = 0.001  # for POT threshold
