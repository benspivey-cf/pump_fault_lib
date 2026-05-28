"""Sensor noise, drift, dropout, and outlier injection."""
from __future__ import annotations
import numpy as np


def add_gaussian_noise(
    arr: np.ndarray,
    noise_level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Multiplicative Gaussian noise: amplitude proportional to local value."""
    return arr * (1.0 + rng.normal(0, noise_level, arr.shape))


def add_sensor_drift(
    arr: np.ndarray,
    max_drift: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Random-walk drift for slowly varying sensors (e.g., temperature)."""
    drift = np.cumsum(rng.normal(0, max_drift / np.sqrt(len(arr)), len(arr)))
    return arr + drift


def inject_dropouts(
    arr: np.ndarray,
    dropout_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Replace random samples with NaN (sensor dropout)."""
    mask = rng.random(arr.shape) < dropout_rate
    result = arr.copy()
    result[mask] = np.nan
    return result


def inject_spike_outliers(
    arr: np.ndarray,
    spike_rate: float,
    spike_magnitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject random impulse spikes (e.g., electrical interference)."""
    mask = rng.random(arr.shape) < spike_rate
    result = arr.copy()
    result[mask] *= (1.0 + spike_magnitude * rng.choice([-1, 1], mask.sum()))
    return result


def apply_all_noise(
    features: dict[str, np.ndarray],
    noise_level: float,
    dropout_rate: float,
    rng: np.random.Generator,
) -> None:
    """Apply noise model to all features in-place."""
    for key, arr in features.items():
        arr = add_gaussian_noise(arr, noise_level, rng)
        arr = inject_dropouts(arr, dropout_rate, rng)
        features[key] = arr
