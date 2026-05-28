"""Misalignment fault profile.

Angular misalignment: 2× dominant, strong axial.
Parallel misalignment: 1× + 2× radial, moderate axial.

References
----------
- Piotrowski (2006) Shaft Alignment Handbook
- ISO 10816-7:2009 — Pump vibration guidelines
"""
from __future__ import annotations
import numpy as np
from pump_fault_lib.config import FaultType
from pump_fault_lib.simulator.fault_profiles.base_fault import BaseFault


class MisalignmentFault(BaseFault):
    """Angular + parallel combined misalignment (most common in field)."""
    fault_type = FaultType.MISALIGNMENT

    def apply(self, features, severity, operating_state):
        s = severity

        # Strong axial vibration – key differentiator from imbalance
        features["vib_axial_rms"] *= (1.0 + 5.0 * s)

        # 2× radial (angular component)
        features["vib_radial_x_rms"] *= (1.0 + 2.0 * s)
        features["vib_radial_y_rms"] *= (1.0 + 2.0 * s)

        features["vib_de_rms"] *= (1.0 + 2.5 * s)

        # Low kurtosis (sinusoidal forcing)
        features["vib_de_kurtosis"] = np.maximum(
            features["vib_de_kurtosis"] * (1.0 - 0.08 * s), 2.8
        )

        # Bearing temperatures rise on both ends due to coupling forces
        features["bearing_de_temp"] += 20.0 * s ** 1.5
        features["bearing_nde_temp"] += 20.0 * s ** 1.5

        # Shaft power slightly elevated (coupling losses)
        features["shaft_power"] *= (1.0 + 0.04 * s)
