"""Motor Current Signature Analysis (MCSA) helper functions."""
from __future__ import annotations
import numpy as np


def motor_slip(shaft_speed_rpm: float, supply_freq_hz: float, motor_poles: int) -> float:
    """Fractional slip: s = (Ns - N) / Ns."""
    synchronous_speed = 120.0 * supply_freq_hz / motor_poles
    return (synchronous_speed - shaft_speed_rpm) / synchronous_speed


def rotor_bar_fault_frequencies(
    supply_freq_hz: float,
    slip: float,
    n_harmonics: int = 3,
) -> list[float]:
    """MCSA rotor bar fault sideband frequencies.

    Upper and lower sidebands: f_s * (1 ± 2*k*s) for k=1,2,...
    Reference: Thomson & Fenger (2001) IEEE IAS.
    """
    freqs = []
    for k in range(1, n_harmonics + 1):
        freqs.append(supply_freq_hz * (1.0 - 2.0 * k * slip))
        freqs.append(supply_freq_hz * (1.0 + 2.0 * k * slip))
    return freqs


def eccentricity_frequencies(
    supply_freq_hz: float,
    slip: float,
    motor_poles: int,
    n_harmonics: int = 2,
) -> list[float]:
    """Air-gap eccentricity sideband frequencies."""
    p = motor_poles / 2
    freqs = []
    for k in range(1, n_harmonics + 1):
        nd = k * (1 - slip) / p
        freqs.append(supply_freq_hz * (1 - nd))
        freqs.append(supply_freq_hz * (1 + nd))
    return freqs


def negative_sequence_ratio(current_imbalance_fraction: float) -> float:
    """Approximate negative-sequence current ratio from phase current imbalance.

    NEMA MG-1: I2/I1 ≈ k * V_imbalance where k ≈ 6 for typical motors.
    We use current imbalance directly: I2/I1 ≈ 0.5 * I_imbalance_fraction.
    """
    return 0.5 * current_imbalance_fraction
