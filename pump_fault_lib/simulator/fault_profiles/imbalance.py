"""Imbalance fault profile.

Rotating mass eccentricity generates pure 1× synchronous centrifugal force.
ISO 1940-1:2003 residual unbalance grades used for severity calibration.

Key discriminators vs other faults:
- 1× dominant in radial, no axial elevation
- kurtosis stays near 3 (sinusoidal, not impulsive)
- circular rotor orbit
"""
from __future__ import annotations
import numpy as np
from pump_fault_lib.config import FaultType
from pump_fault_lib.simulator.fault_profiles.base_fault import BaseFault


class ImbalanceFault(BaseFault):
    fault_type = FaultType.IMBALANCE

    def apply(self, features, severity, operating_state):
        s = severity

        # 1× radial vibration increase — the dominant indicator
        radial_mult = 1.0 + 4.0 * s
        features["vib_radial_x_rms"] *= radial_mult
        features["vib_radial_y_rms"] *= radial_mult  # circular orbit, both axes equal

        # Overall RMS rises (dominated by 1× component)
        features["vib_de_rms"] *= (1.0 + 3.0 * s)

        # Kurtosis: DOES NOT increase for sinusoidal imbalance forcing
        # (kurtosis of sine wave is 1.5; combined with background noise → near 3)
        # Imbalance actually REDUCES kurtosis slightly by masking impulsive background
        features["vib_de_kurtosis"] = np.maximum(
            features["vib_de_kurtosis"] * (1.0 - 0.1 * s),
            2.8
        )

        # Axial: minimal increase (imbalance is radial)
        features["vib_axial_rms"] *= (1.0 + 0.1 * s)

        # Secondary bearing loading (late stage)
        features["bearing_de_temp"] += 5.0 * s ** 2
        features["bearing_nde_temp"] += 5.0 * s ** 2

        # Slight power increase (extra friction from unbalanced loads)
        features["shaft_power"] *= (1.0 + 0.05 * s)
