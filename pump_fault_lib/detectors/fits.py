"""FITS (Frequency Interpolation for Time Series) anomaly detector.

Key idea: normal time series can be represented by low-frequency components.
A learnable complex-weight linear layer interpolates in the truncated frequency
domain. High reconstruction error = anomalous high-frequency content introduced
by a fault (e.g., bearing envelope frequency).

Reference: Xu et al. (2023) "FITS: Modeling Time Series with 10k Parameters"
ICLR 2024.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import RobustScaler

from pump_fault_lib.detectors.base_detector import BaseAnomalyDetector
from pump_fault_lib.training.dataset import SlidingWindowDataset, make_loaders
from pump_fault_lib.config import DetectorConfig


class _FITSModel(nn.Module):
    """Low-pass + learnable complex interpolation in frequency domain."""

    def __init__(self, n_features: int, seq_len: int, cutoff_freq: int = 40):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len
        self.cutoff = cutoff_freq
        # Complex-valued linear layer per feature (independent channels)
        # Real and imaginary parts handled separately
        self.weight_real = nn.Parameter(torch.eye(cutoff_freq).unsqueeze(0).expand(n_features, -1, -1).clone())
        self.weight_imag = nn.Parameter(torch.zeros(n_features, cutoff_freq, cutoff_freq))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        B, T, F = x.shape
        # FFT along time axis
        X_f = torch.fft.rfft(x, dim=1)                          # (B, T//2+1, F)
        X_trunc = X_f[:, :self.cutoff, :]                        # (B, C, F)
        # Apply per-feature complex weight: (B, F, C) × W → (B, F, C)
        Xr = X_trunc.real.permute(0, 2, 1)  # (B, F, C)
        Xi = X_trunc.imag.permute(0, 2, 1)
        # Complex multiply: (Wr + iWi)(Xr + iXi) = WrXr - WiXi + i(WrXi + WiXr)
        out_r = torch.einsum("bfc,fcd->bfd", Xr, self.weight_real) - \
                torch.einsum("bfc,fcd->bfd", Xi, self.weight_imag)
        out_i = torch.einsum("bfc,fcd->bfd", Xr, self.weight_imag) + \
                torch.einsum("bfc,fcd->bfd", Xi, self.weight_real)
        # Reconstruct full spectrum (zero-pad high freqs)
        n_rfft = T // 2 + 1
        X_out = torch.zeros(B, F, n_rfft, dtype=torch.complex64, device=x.device)
        X_out[:, :, :self.cutoff] = torch.complex(out_r, out_i)
        # IFFT back to time domain
        recon = torch.fft.irfft(X_out.permute(0, 2, 1), n=T, dim=1)  # (B, T, F)
        return recon


class FITSDetector(BaseAnomalyDetector):
    """FITS frequency-interpolation anomaly detector."""

    def __init__(self, cfg: DetectorConfig = None, cutoff_freq: int = 40):
        self.cfg = cfg or DetectorConfig()
        self.cutoff_freq = cutoff_freq
        super().__init__(window_size=self.cfg.window_size)
        self._scaler = RobustScaler()
        self._model: _FITSModel | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X: pd.DataFrame, val_split: float = 0.1, **kwargs) -> "FITSDetector":
        data = self._scaler.fit_transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        n_val = max(int(len(data) * val_split), self.cfg.window_size)
        train_data, val_data = data[:-n_val], data[-n_val:]
        n_features = data.shape[1]

        self._model = _FITSModel(n_features, self.cfg.window_size, self.cutoff_freq)

        train_loader, val_loader = make_loaders(
            train_data, val_data,
            window_size=self.cfg.window_size,
            stride_train=self.cfg.stride_train,
            batch_size=self.cfg.batch_size,
        )

        def loss_fn(model, batch):
            return nn.functional.mse_loss(model(batch), batch)

        from pump_fault_lib.training.trainer import Trainer
        trainer = Trainer(self._model, lr=self.cfg.learning_rate,
                          max_epochs=self.cfg.max_epochs, patience=self.cfg.patience,
                          device=self._device)
        trainer.fit(train_loader, val_loader, loss_fn)

        train_scores = self._score_raw(train_data)
        self._calibrate_threshold(train_scores)
        self._fitted = True
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        data = self._scaler.transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        return self._score_raw(data)

    @torch.no_grad()
    def _score_raw(self, data: np.ndarray) -> np.ndarray:
        self._model.eval()
        ds = SlidingWindowDataset(data, self.cfg.window_size, self.cfg.stride_infer)
        loader = DataLoader(ds, batch_size=self.cfg.batch_size)

        window_errors, starts = [], ds.indices
        for batch in loader:
            batch = batch.to(self._device)
            err = ((batch - self._model(batch)) ** 2).mean(dim=(1, 2)).cpu().numpy()
            window_errors.extend(err.tolist())

        n = len(data)
        score_sum, count = np.zeros(n), np.zeros(n)
        W = self.cfg.window_size
        for start, err in zip(starts, window_errors):
            score_sum[start:start + W] += err
            count[start:start + W] += 1
        return score_sum / np.maximum(count, 1)
