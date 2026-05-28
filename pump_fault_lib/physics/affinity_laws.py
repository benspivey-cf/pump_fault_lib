"""Pump affinity laws and physics residual computation for PINN."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Union

ArrayLike = Union[np.ndarray, float]


class AffinityLaws:
    """Scale operating point from reference speed to new speed using affinity laws.

    Q2/Q1 = N2/N1
    H2/H1 = (N2/N1)^2
    P2/P1 = (N2/N1)^3
    """

    @staticmethod
    def scale_flow(Q_ref: ArrayLike, N_ref: float, N_new: ArrayLike) -> ArrayLike:
        return Q_ref * (N_new / N_ref)

    @staticmethod
    def scale_head(H_ref: ArrayLike, N_ref: float, N_new: ArrayLike) -> ArrayLike:
        return H_ref * (N_new / N_ref) ** 2

    @staticmethod
    def scale_power(P_ref: ArrayLike, N_ref: float, N_new: ArrayLike) -> ArrayLike:
        return P_ref * (N_new / N_ref) ** 3

    @staticmethod
    def expected_flow(Q_r: float, N_r: float, N: ArrayLike) -> ArrayLike:
        return Q_r * (N / N_r)

    @staticmethod
    def expected_head(H_r: float, N_r: float, N: ArrayLike) -> ArrayLike:
        return H_r * (N / N_r) ** 2

    @staticmethod
    def expected_power(P_r: float, N_r: float, N: ArrayLike) -> ArrayLike:
        return P_r * (N / N_r) ** 3


@dataclass
class AffinityResiduals:
    """Dimensionless physics residuals from pump affinity laws.

    r = 0 when physics are satisfied exactly.
    r > 0 indicates the measured value is lower than affinity prediction.
    r < 0 indicates the measured value is higher than affinity prediction.
    """
    r_Q: np.ndarray  # (Q_measured/Q_r) - (N/N_r)
    r_H: np.ndarray  # (H_measured/H_r) - (N/N_r)^2
    r_P: np.ndarray  # (P_measured/P_r) - (N/N_r)^3

    @property
    def norm(self) -> np.ndarray:
        return np.sqrt(self.r_Q ** 2 + self.r_H ** 2 + self.r_P ** 2)

    @staticmethod
    def compute(
        Q: ArrayLike,
        H: ArrayLike,
        P: ArrayLike,
        N: ArrayLike,
        Q_r: float,
        H_r: float,
        P_r: float,
        N_r: float,
    ) -> "AffinityResiduals":
        speed_ratio = np.asarray(N) / N_r
        r_Q = np.asarray(Q) / Q_r - speed_ratio
        r_H = np.asarray(H) / H_r - speed_ratio ** 2
        r_P = np.asarray(P) / P_r - speed_ratio ** 3
        return AffinityResiduals(r_Q=r_Q, r_H=r_H, r_P=r_P)
