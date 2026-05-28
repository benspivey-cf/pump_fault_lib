"""Impeller wear fault profile.

Gradual erosion of vane profiles degrades the H-Q curve, shifts BEP to
lower flow, and reduces hydraulic efficiency. Asymmetric wear also creates
hydraulic imbalance (vibration at shaft frequency).

References
----------
- Gülich (2020) Centrifugal Pumps, Ch. 14 (wear mechanisms)
- Perez (2014) Journal of Failure Analysis: pump wear patterns
- ISO 9906:2012 — Rotodynamic pumps for general purpose (performance test)
"""
from __future__ import annotations
import numpy as np
from pump_fault_lib.config import FaultType
from pump_fault_lib.simulator.fault_profiles.base_fault import BaseFault


class ImpellerWearFault(BaseFault):
    fault_type = FaultType.IMPELLER_WEAR

    def apply(self, features, severity, operating_state):
        s = severity

        # Hydraulic performance degradation (primary indicators)
        features["hydraulic_efficiency"] *= (1.0 - 0.30 * s)
        features["flow_rate"] *= (1.0 - 0.20 * s)
        features["differential_pressure"] *= (1.0 - 0.18 * s)

        # Pump efficiency ratio (normalized to affinity prediction) – strongest indicator
        features["pump_efficiency_ratio"] *= (1.0 - 0.30 * s)

        # Shaft power drops with hydraulic output
        features["shaft_power"] *= (1.0 - 0.12 * s)

        # Motor current falls with reduced hydraulic load
        current_mult = 1.0 - 0.18 * s
        features["current_rms_a"] *= current_mult
        features["current_rms_b"] *= current_mult
        features["current_rms_c"] *= current_mult

        # Hydraulic imbalance → vibration (asymmetric erosion)
        features["vib_de_rms"] *= (1.0 + 1.2 * s)
        features["vib_radial_x_rms"] *= (1.0 + 1.0 * s)

        # Kurtosis rises moderately (hydraulic turbulence)
        kurtosis_add = 7.0 * s ** 1.5
        features["vib_de_kurtosis"] += kurtosis_add

        # NPSH available degrades with worn impeller (reduced suction performance)
        features["npsh_margin"] -= 2.5 * s
