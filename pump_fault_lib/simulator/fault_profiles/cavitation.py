"""Cavitation fault profile.

References
----------
- Gülich (2020) Centrifugal Pumps, Ch. 6 (NPSH, cavitation regimes)
- Adamkowski & Lewandowski (2012) ASME Journal of Fluids Engineering
- Čdina (2003) NDT&E International – cavitation detection

Key signatures: broadband noise, hydraulic H-Q collapse, axial vibration,
impulsive envelope energy (bubble collapse), reduced flow and head.
"""
from __future__ import annotations
import numpy as np
from pump_fault_lib.config import FaultType
from pump_fault_lib.simulator.fault_profiles.base_fault import BaseFault


class CavitationFault(BaseFault):
    fault_type = FaultType.CAVITATION

    def apply(self, features, severity, operating_state):
        s = severity

        # Broadband vibration noise from bubble collapse
        rms_mult = 1.0 + 1.5 * s
        features["vib_de_rms"] *= rms_mult
        features["vib_axial_rms"] *= (1.0 + 2.5 * s)   # axial more affected

        # Impulsive kurtosis from bubble collapse transients
        kurtosis_peak = 3.0 + 12.0 * s ** 1.5
        features["vib_de_kurtosis"] = np.maximum(features["vib_de_kurtosis"], kurtosis_peak)

        features["vib_de_crest_factor"] *= (1.0 + 1.5 * s)

        # Broadband envelope energy – NOT frequency-specific like bearing faults
        features["env_energy_ratio"] *= (1.0 + 5.0 * s)

        # Hydraulic performance collapse (rapid onset at high severity)
        # H-Q curve collapses: head drops, flow drops
        head_factor = 1.0 - 0.20 * s ** 2
        flow_factor = 1.0 - 0.30 * s ** 2
        features["differential_pressure"] *= head_factor
        features["flow_rate"] *= flow_factor

        # NPSHa margin narrows
        features["npsh_margin"] -= 4.5 * s

        # Hydraulic efficiency loss
        features["hydraulic_efficiency"] *= (1.0 - 0.40 * s)

        # Slight temperature rise from dissipated bubble collapse energy
        features["fluid_temperature"] += 5.0 * s

        # Reduced electrical load as hydraulic output falls
        features["current_rms_a"] *= (1.0 - 0.15 * s)
        features["current_rms_b"] *= (1.0 - 0.15 * s)
        features["current_rms_c"] *= (1.0 - 0.15 * s)
