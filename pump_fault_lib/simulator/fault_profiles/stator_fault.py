"""Stator winding fault (inter-turn short) profile.

Turn-to-turn insulation failure creates negative-sequence current,
increased winding temperature (I²R losses), and reduced output torque.

References
----------
- Kliman et al. (1996) IEEE Trans. Magnetics: stator fault detection
- Stone et al. (2004) Electrical Insulation for Rotating Machines
- NEMA MG-1: voltage imbalance derating rules
"""
from __future__ import annotations
import numpy as np
from pump_fault_lib.config import FaultType
from pump_fault_lib.simulator.fault_profiles.base_fault import BaseFault


class StatorFault(BaseFault):
    fault_type = FaultType.STATOR_FAULT

    def apply(self, features, severity, operating_state):
        s = severity

        # Phase current imbalance (most direct electrical indicator)
        features["current_imbalance"] += 20.0 * s

        # THD increases with harmonic injection from shorted turns
        features["current_thd"] += 12.0 * s

        # Phase C (or worst phase) current diverges from others
        features["current_rms_c"] *= (1.0 + 0.3 * s)  # shorted turns = higher current
        features["current_rms_a"] *= (1.0 - 0.1 * s)

        # Winding temperature: dominant indicator (thermal runaway)
        features["motor_winding_temp"] += 60.0 * s ** 1.8

        # Voltage THD slightly affected
        features["voltage_thd"] += 6.0 * s

        # Power factor degradation
        features["power_factor"] -= 0.08 * s

        # Reduced mechanical output
        features["shaft_power"] *= (1.0 - 0.15 * s)
        features["hydraulic_efficiency"] *= (1.0 - 0.10 * s)

        # Vibration (magnetic force imbalance)
        features["vib_de_rms"] *= (1.0 + 0.5 * s)
