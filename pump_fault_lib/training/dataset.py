"""Sliding window dataset for PyTorch anomaly detection training."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SlidingWindowDataset(Dataset):
    """Yield overlapping fixed-length windows from a multivariate time series.

    NaN values are forward-filled then mean-filled before windowing.
    """

    def __init__(
        self,
        data: np.ndarray | pd.DataFrame,
        window_size: int = 60,
        stride: int = 10,
    ):
        if isinstance(data, pd.DataFrame):
            data = data.values.astype(np.float32)
        # Impute NaNs
        data = _ffill_nan(data)
        col_means = np.nanmean(data, axis=0)
        nan_mask = np.isnan(data)
        data[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
        self.data = data.astype(np.float32)
        self.window_size = window_size
        self.stride = stride
        self.indices = list(range(0, len(data) - window_size + 1, stride))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = self.indices[idx]
        window = self.data[start : start + self.window_size]
        return torch.from_numpy(window)


def _ffill_nan(arr: np.ndarray) -> np.ndarray:
    """Forward-fill NaNs along axis 0."""
    arr = arr.copy()
    for j in range(arr.shape[1]):
        col = arr[:, j]
        mask = np.isnan(col)
        if mask.any():
            idx = np.where(~mask, np.arange(len(col)), 0)
            np.maximum.accumulate(idx, out=idx)
            arr[:, j] = col[idx]
    return arr


def make_loaders(
    train_data: np.ndarray,
    val_data: np.ndarray,
    window_size: int = 60,
    stride_train: int = 10,
    stride_val: int = 1,
    batch_size: int = 256,
) -> tuple:
    train_ds = SlidingWindowDataset(train_data, window_size, stride_train)
    val_ds = SlidingWindowDataset(val_data, window_size, stride_val)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader
