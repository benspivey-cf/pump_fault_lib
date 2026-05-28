"""Abstract base class for all fault profiles."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from pump_fault_lib.config import FaultType


@dataclass
class FaultInjectionSpec:
    """Specification for a single fault injection into the simulation."""
    fault_type: FaultType
    onset_minute: int          # index in the time series when fault begins
    seed_severity: float = 0.0  # initial severity at onset (0 = undetectable start)
    label: str = ""             # optional human label


class BaseFault(ABC):
    """Apply fault-induced feature perturbations at each severity level.

    Subclasses implement `apply(features, severity, operating_state)` which
    modifies the feature dictionary in-place. All multipliers are relative to
    the healthy baseline at the current operating point.
    """

    fault_type: FaultType

    @abstractmethod
    def apply(
        self,
        features: dict[str, np.ndarray],
        severity: np.ndarray,
        operating_state: dict[str, np.ndarray],
    ) -> None:
        """Modify features in-place based on fault severity vector.

        Parameters
        ----------
        features : dict mapping column name → (n_samples,) array
        severity : (n_samples,) Weibull CDF value in [0, 1]
        operating_state : dict with keys N, Q, H, P, fluid_temp, etc.
        """

    @staticmethod
    def _modulate(base: np.ndarray, severity: np.ndarray, max_multiplier: float) -> np.ndarray:
        """Scale base values multiplicatively by severity."""
        return base * (1.0 + (max_multiplier - 1.0) * severity)

    @staticmethod
    def _additive(base: np.ndarray, severity: np.ndarray, max_delta: float) -> np.ndarray:
        return base + max_delta * severity
