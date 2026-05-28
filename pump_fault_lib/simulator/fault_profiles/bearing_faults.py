"""Bearing fault profiles: inner race, outer race, ball defect.

ISO 17359 four-stage model with Weibull severity progression.
Feature multipliers derived from:
- Smith (1982) four-stage bearing vibration model
- Randall (2011) Vibration-based Condition Monitoring, Ch. 5
- Caesarendra & Tjahjowidodo (2017) MDPI Applied Sciences

Stage 1 (s < 0.25):  Elevated kurtosis and envelope energy; RMS still low.
Stage 2 (0.25–0.70): Kurtosis peaks, RMS rising, bearing temp rising.
Stage 3 (s > 0.70):  Kurtosis plateaus/falls as random damage dominates; RMS rapid rise.
"""
from __future__ import annotations
import numpy as np
from pump_fault_lib.config import FaultType
from pump_fault_lib.simulator.fault_profiles.base_fault import BaseFault


class BearingInnerFault(BaseFault):
    """Inner race spall. BPFI envelope and inner-race sidebands dominate."""

    fault_type = FaultType.BEARING_INNER

    def apply(self, features, severity, operating_state):
        s = severity

        # Kurtosis: rises to peak ~s=0.5 then partially declines (Smith model)
        kurtosis_peak = 3.0 + 50.0 * 4 * s * (1 - s)   # bell shape centered at s=0.5
        features["vib_de_kurtosis"] = np.maximum(features["vib_de_kurtosis"], kurtosis_peak)

        # RMS: relatively flat early, exponential rise late
        rms_mult = 1.0 + 0.05 * s + 1.95 * s ** 3
        features["vib_de_rms"] *= rms_mult
        features["vib_nde_rms"] *= (1.0 + 0.5 * (rms_mult - 1.0))  # less at NDE

        # Crest factor follows kurtosis
        features["vib_de_crest_factor"] *= (1.0 + 2.5 * 4 * s * (1 - s))

        # Envelope bearing frequency energy – inner race
        features["env_bpfi_amplitude"] *= (1.0 + 8.0 * s)
        features["env_bpfi_snr"] += 25.0 * s        # dB additive

        # Bearing temperature
        features["bearing_de_temp"] += 25.0 * s ** 2

        # Late-stage: minor BPFO contamination (race-to-race damage)
        features["env_bpfo_amplitude"] *= (1.0 + 0.5 * np.maximum(s - 0.7, 0.0) / 0.3)


class BearingOuterFault(BaseFault):
    """Outer race spall. Clean BPFO signature, no shaft-speed sidebands."""

    fault_type = FaultType.BEARING_OUTER

    def apply(self, features, severity, operating_state):
        s = severity

        kurtosis_peak = 3.0 + 80.0 * 4 * s * (1 - s)
        features["vib_de_kurtosis"] = np.maximum(features["vib_de_kurtosis"], kurtosis_peak)

        rms_mult = 1.0 + 0.03 * s + 0.90 * s ** 3
        features["vib_de_rms"] *= rms_mult

        features["vib_de_crest_factor"] *= (1.0 + 3.5 * 4 * s * (1 - s))

        features["env_bpfo_amplitude"] *= (1.0 + 10.0 * s)
        features["env_bpfo_snr"] += 28.0 * s

        features["bearing_de_temp"] += 35.0 * s ** 2


class BearingBallFault(BaseFault):
    """Ball defect. BSF and 2×BSF, more complex envelope pattern."""

    fault_type = FaultType.BEARING_BALL

    def apply(self, features, severity, operating_state):
        s = severity

        # BSF signature – more complex, rises more slowly than race faults
        kurtosis_peak = 3.0 + 35.0 * 4 * s * (1 - s)
        features["vib_de_kurtosis"] = np.maximum(features["vib_de_kurtosis"], kurtosis_peak)

        rms_mult = 1.0 + 0.02 * s + 0.50 * s ** 3
        features["vib_de_rms"] *= rms_mult

        features["env_bsf_amplitude"] *= (1.0 + 5.0 * s)

        features["env_energy_ratio"] *= (1.0 + 2.0 * s)

        features["bearing_de_temp"] += 15.0 * s ** 2
