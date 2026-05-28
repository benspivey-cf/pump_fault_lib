from pump_fault_lib.simulator.fault_profiles.base_fault import BaseFault, FaultInjectionSpec
from pump_fault_lib.simulator.fault_profiles.bearing_faults import BearingInnerFault, BearingOuterFault, BearingBallFault
from pump_fault_lib.simulator.fault_profiles.cavitation import CavitationFault
from pump_fault_lib.simulator.fault_profiles.imbalance import ImbalanceFault
from pump_fault_lib.simulator.fault_profiles.misalignment import MisalignmentFault
from pump_fault_lib.simulator.fault_profiles.rotor_bar import RotorBarFault
from pump_fault_lib.simulator.fault_profiles.stator_fault import StatorFault
from pump_fault_lib.simulator.fault_profiles.impeller_wear import ImpellerWearFault
from pump_fault_lib.config import FaultType

FAULT_CLASSES = {
    FaultType.BEARING_INNER:  BearingInnerFault,
    FaultType.BEARING_OUTER:  BearingOuterFault,
    FaultType.BEARING_BALL:   BearingBallFault,
    FaultType.CAVITATION:     CavitationFault,
    FaultType.IMBALANCE:      ImbalanceFault,
    FaultType.MISALIGNMENT:   MisalignmentFault,
    FaultType.ROTOR_BAR:      RotorBarFault,
    FaultType.STATOR_FAULT:   StatorFault,
    FaultType.IMPELLER_WEAR:  ImpellerWearFault,
}

__all__ = [
    "BaseFault", "FaultInjectionSpec", "FAULT_CLASSES",
    "BearingInnerFault", "BearingOuterFault", "BearingBallFault",
    "CavitationFault", "ImbalanceFault", "MisalignmentFault",
    "RotorBarFault", "StatorFault", "ImpellerWearFault",
]
