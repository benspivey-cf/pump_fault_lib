"""TimesNet anomaly detector.

Transforms 1D time series to 2D by folding along dominant period, then applies
2D Inception-style convolutions to capture intra-period and inter-period variation.

Reference: Wu et al. (2023) "TimesNet: Temporal 2D-Variation Modeling for General
Time Series Analysis" ICLR 2023.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.preprocessing import RobustScaler

from pump_fault_lib.detectors.base_detector import BaseAnomalyDetector
from pump_fault_lib.training.dataset import SlidingWindowDataset, make_loaders
from pump_fault_lib.config import DetectorConfig


class _InceptionBlock2D(nn.Module):
    """Inception block adapted for 2D temporal maps."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch // 4
        self.branch1 = nn.Sequential(nn.Conv2d(in_ch, mid, 1), nn.BatchNorm2d(mid), nn.ReLU())
        self.branch3 = nn.Sequential(nn.Conv2d(in_ch, mid, 1), nn.BatchNorm2d(mid), nn.ReLU(),
                                     nn.Conv2d(mid, mid, 3, padding=1), nn.BatchNorm2d(mid), nn.ReLU())
        self.branch5 = nn.Sequential(nn.Conv2d(in_ch, mid, 1), nn.BatchNorm2d(mid), nn.ReLU(),
                                     nn.Conv2d(mid, mid, 5, padding=2), nn.BatchNorm2d(mid), nn.ReLU())
        self.branchp = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1),
                                     nn.Conv2d(in_ch, mid, 1), nn.BatchNorm2d(mid), nn.ReLU())
        self.out = nn.Conv2d(out_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.branch1(x), self.branch3(x), self.branch5(x), self.branchp(x)], dim=1)
        return self.out(out)


class _TimesBlock(nn.Module):
    """Single TimesNet block: detect period, fold to 2D, apply inception, unfold."""
    def __init__(self, d_model: int, top_k: int = 3):
        super().__init__()
        self.top_k = top_k
        self.inception = _InceptionBlock2D(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        B, T, D = x.shape
        # Detect top-k dominant periods via FFT
        x_freq = torch.fft.rfft(x.permute(0, 2, 1), dim=2)  # (B, D, T//2+1)
        freq_amp = x_freq.abs().mean(dim=1)                    # (B, T//2+1) avg over channels
        _, top_periods_idx = torch.topk(freq_amp[:, 1:T // 2 + 1], self.top_k, dim=1)
        periods = T // (top_periods_idx + 1).float()          # convert freq idx to period length
        period = int(periods[0, 0].item())                     # use dominant period of first batch item
        period = max(period, 2)

        # Fold: pad time to multiple of period then reshape
        pad = (period - T % period) % period
        x_pad = F.pad(x, (0, 0, 0, pad))                        # (B, T+pad, D)
        T_pad = T + pad
        x_2d = x_pad.reshape(B, T_pad // period, period, D)    # (B, rows, period, D)
        # 2D conv expects (B, D, rows, period)
        x_2d = x_2d.permute(0, 3, 1, 2)
        x_2d = self.inception(x_2d)
        # Fold back
        x_2d = x_2d.permute(0, 2, 3, 1).reshape(B, T_pad, D)
        return self.norm(x_2d[:, :T, :] + x)


class _TimesNetModel(nn.Module):
    def __init__(self, n_features: int, d_model: int = 32, n_blocks: int = 2, top_k: int = 3):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.blocks = nn.ModuleList([_TimesBlock(d_model, top_k) for _ in range(n_blocks)])
        self.out_proj = nn.Linear(d_model, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.out_proj(h)


class TimesNetDetector(BaseAnomalyDetector):
    """TimesNet 2D temporal variation anomaly detector."""

    def __init__(self, cfg: DetectorConfig = None):
        self.cfg = cfg or DetectorConfig()
        super().__init__(window_size=self.cfg.window_size)
        self._scaler = RobustScaler()
        self._model: _TimesNetModel | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X: pd.DataFrame, val_split: float = 0.1, **kwargs) -> "TimesNetDetector":
        data = self._scaler.fit_transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        n_val = max(int(len(data) * val_split), self.cfg.window_size)
        train_data, val_data = data[:-n_val], data[-n_val:]
        n_features = data.shape[1]

        self._model = _TimesNetModel(n_features, d_model=32, n_blocks=2)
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
