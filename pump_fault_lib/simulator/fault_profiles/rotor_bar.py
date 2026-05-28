"""Rotor bar (broken bar) fault profile — MCSA-based detection.

Frequency signature: sidebands at fs*(1 ± 2ks) in motor current spectrum.
Lower sideband (fs - 2sf) is the primary MCSA indicator.

References
----------
- Thomson & Fenger (2001) IEEE IAS Magazine: MCSA tutorial
- Nandi et al. (2005) IEEE Trans. Industry Applications: broken bar detection
- IEC 60034-4:2008 — Motor parameter definitions
"""
from __future__ import annotations
import numpy as np
from pump_fault_lib.config import FaultType
from pump_fault_lib.simulator.fault_profiles.base_fault import BaseFault


class RotorBarFault(BaseFault):
    fault_type = FaultType.ROTOR_BAR

    def apply(self, features, severity, operating_state):
        s = severity

        # MCSA primary indicator: lower sideband amplitude rises (less negative dB)
        # Healthy: ~-60 dB; one broken bar: ~-40 dB; multiple: ~-25 dB
        # We model in absolute amplitude (normalized) rather than dB
        features["current_sideband_left"] += 35.0 * s    # dB rise from baseline
        features["current_sideband_right"] += 30.0 * s
        features["current_rotor_sideband_1"] += 35.0 * s

        # Current THD increase
        features["current_thd"] += 5.0 * s

        # Phase current imbalance
        features["current_imbalance"] += 10.0 * s

        # Motor heating due to asymmetric rotor current
        features["motor_winding_temp"] += 30.0 * s ** 1.5

        # Vibration (torque pulsation at 2*slip*fs)
        features["vib_de_rms"] *= (1.0 + 0.6 * s)

        # Reduced effective output (broken bar reduces available torque)
        features["shaft_power"] *= (1.0 - 0.20 * s)
        features["hydraulic_efficiency"] *= (1.0 - 0.15 * s)
