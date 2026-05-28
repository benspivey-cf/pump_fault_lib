"""Bearing fault frequency calculations from rolling element geometry."""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Union

ArrayLike = Union[float, "np.ndarray"]


@dataclass
class BearingFrequencies:
    """Bearing fault characteristic frequencies in Hz."""
    ftf: float    # Fundamental train (cage) frequency
    bpfo: float   # Ball pass frequency, outer race
    bpfi: float   # Ball pass frequency, inner race
    bsf: float    # Ball spin frequency

    def harmonics(self, freq_name: str, n: int = 5) -> list[float]:
        base = getattr(self, freq_name)
        return [base * k for k in range(1, n + 1)]

    def sideband_frequencies(self, center: float, shaft_freq: float, n: int = 3) -> list[float]:
        """Return sidebands around center at ±k*shaft_freq."""
        freqs = []
        for k in range(1, n + 1):
            freqs.extend([center - k * shaft_freq, center + k * shaft_freq])
        return sorted(freqs)


def bearing_fault_frequencies(
    shaft_speed_rpm: float,
    n_balls: int,
    ball_diameter_m: float,
    pitch_diameter_m: float,
    contact_angle_deg: float = 0.0,
) -> BearingFrequencies:
    """Compute the four bearing fault characteristic frequencies.

    Based on rolling element bearing kinematics (Harris & Kotzalas, 2006).
    All output frequencies are in Hz.
    """
    fr = shaft_speed_rpm / 60.0
    cos_alpha = math.cos(math.radians(contact_angle_deg))
    ratio = (ball_diameter_m / pitch_diameter_m) * cos_alpha

    ftf  = fr / 2.0 * (1.0 - ratio)
    bpfo = n_balls / 2.0 * fr * (1.0 - ratio)
    bpfi = n_balls / 2.0 * fr * (1.0 + ratio)
    # BSF: the (d/D) correction for finite ball size in the speed equation
    bsf  = (pitch_diameter_m / (2.0 * ball_diameter_m)) * fr * (1.0 - ratio ** 2)

    return BearingFrequencies(ftf=ftf, bpfo=bpfo, bpfi=bpfi, bsf=bsf)
