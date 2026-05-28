__version__ = "0.1.0"

def __getattr__(name):
    if name == "FaultSimulator":
        from pump_fault_lib.simulator.fault_simulator import FaultSimulator
        return FaultSimulator
    if name == "EnsembleDetector":
        from pump_fault_lib.detectors.ensemble import EnsembleDetector
        return EnsembleDetector
    raise AttributeError(f"module 'pump_fault_lib' has no attribute {name!r}")
