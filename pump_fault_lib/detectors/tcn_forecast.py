"""TCN + one-step-ahead forecasting anomaly detector.

Architecture
------------
Temporal Convolutional Network with dilated causal convolutions.
Receptive field: 2 * (kernel-1) * sum(dilations) covers >4 hours lookback.
Anomaly score: prediction error at each timestep.

Reference: Bai et al. (2018) "An Empirical Evaluation of Generic Convolutional
and Recurrent Networks for Sequence Modeling";
Oord et al. (2016) WaveNet dilated causal convolution architecture.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import RobustScaler

from pump_fault_lib.detectors.base_detector import BaseAnomalyDetector
from pump_fault_lib.config import DetectorConfig


class _CausalConv1d(nn.Module):
    """Causal convolution: only uses past context."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=pad)
        self.trim = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)[:, :, :-self.trim] if self.trim else self.conv(x)


class _TCNBlock(nn.Module):
    def __init__(self, n_ch: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            _CausalConv1d(n_ch, n_ch, kernel_size, dilation),
            nn.utils.weight_norm(nn.Conv1d(n_ch, n_ch, 1)),  # 1×1 weight-normed
            nn.ReLU(),
            nn.Dropout(dropout),
            _CausalConv1d(n_ch, n_ch, kernel_size, dilation),
            nn.utils.weight_norm(nn.Conv1d(n_ch, n_ch, 1)),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(n_ch, n_ch, 1) if True else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.relu(self.net(x) + x)


class _TCNModel(nn.Module):
    """TCN forecaster: predict next step from context window."""
    def __init__(self, n_features: int, n_channels: int = 64, kernel_size: int = 3,
                 n_layers: int = 6, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Conv1d(n_features, n_channels, 1)
        self.blocks = nn.ModuleList([
            _TCNBlock(n_channels, kernel_size, dilation=2 ** i, dropout=dropout)
            for i in range(n_layers)
        ])
        self.out_proj = nn.Linear(n_channels, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = self.input_proj(x.permute(0, 2, 1))  # (B, C, T)
        for block in self.blocks:
            h = block(h)
        # Predict one step ahead: use all T outputs shifted by 1
        h = h.permute(0, 2, 1)   # (B, T, C)
        return self.out_proj(h)   # (B, T, F) — prediction for next timestep


class _ForecastDataset(Dataset):
    def __init__(self, data: np.ndarray, window_size: int, stride: int):
        self.data = torch.from_numpy(data.astype(np.float32))
        self.window_size = window_size
        self.stride = stride
        self.indices = list(range(0, len(data) - window_size, stride))

    def __len__(self): return len(self.indices)

    def __getitem__(self, idx):
        s = self.indices[idx]
        ctx = self.data[s : s + self.window_size]           # input context
        target = self.data[s + 1 : s + self.window_size + 1]  # next-step targets
        return ctx, target


class TCNForecastDetector(BaseAnomalyDetector):
    """TCN next-step forecast detector. Anomaly = high prediction error."""

    def __init__(self, cfg: DetectorConfig = None):
        self.cfg = cfg or DetectorConfig()
        super().__init__(window_size=self.cfg.window_size)
        self._scaler = RobustScaler()
        self._model: _TCNModel | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X: pd.DataFrame, val_split: float = 0.1, **kwargs) -> "TCNForecastDetector":
        data = self._scaler.fit_transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        n_val = max(int(len(data) * val_split), self.cfg.window_size + 1)
        train_data, val_data = data[:-n_val], data[-n_val:]
        n_features = data.shape[1]

        self._model = _TCNModel(n_features, n_channels=64, kernel_size=3, n_layers=6)
        self._model.to(self._device)

        train_ds = _ForecastDataset(train_data, self.cfg.window_size, self.cfg.stride_train)
        val_ds = _ForecastDataset(val_data, self.cfg.window_size, stride=1)
        train_loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.cfg.batch_size)

        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.cfg.learning_rate)
        best_val, no_improve = np.inf, 0

        for epoch in range(self.cfg.max_epochs):
            self._model.train()
            for ctx, target in train_loader:
                ctx, target = ctx.to(self._device), target.to(self._device)
                pred = self._model(ctx)
                loss = nn.functional.mse_loss(pred, target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()

            val_loss = self._val_loss(val_loader)
            if val_loss < best_val - 1e-5:
                best_val = val_loss
                no_improve = 0
                best_state = {k: v.clone() for k, v in self._model.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= self.cfg.patience:
                    break

        self._model.load_state_dict(best_state)
        train_scores = self._score_raw(train_data)
        self._calibrate_threshold(train_scores)
        self._fitted = True
        return self

    @torch.no_grad()
    def _val_loss(self, loader) -> float:
        self._model.eval()
        total = 0.0
        for ctx, target in loader:
            ctx, target = ctx.to(self._device), target.to(self._device)
            total += nn.functional.mse_loss(self._model(ctx), target).item()
        return total / max(len(loader), 1)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        data = self._scaler.transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        return self._score_raw(data)

    @torch.no_grad()
    def _score_raw(self, data: np.ndarray) -> np.ndarray:
        """Forecast error per timestep."""
        self._model.eval()
        n, f = data.shape
        tensor = torch.from_numpy(data.astype(np.float32)).to(self._device)

        W = self.cfg.window_size
        scores = np.zeros(n)
        count = np.zeros(n)

        # Batch over windows
        starts = list(range(0, n - W, self.cfg.stride_infer))
        batch_size = self.cfg.batch_size
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i:i + batch_size]
            ctx = torch.stack([tensor[s:s + W] for s in batch_starts])
            pred = self._model(ctx)                          # (B, W, F)
            # Error at each position (t+1 prediction vs actual t+1)
            targets = torch.stack([tensor[s + 1:s + W + 1] for s in batch_starts])
            errs = ((pred - targets) ** 2).mean(dim=2).cpu().numpy()  # (B, W)
            for j, s in enumerate(batch_starts):
                scores[s + 1:s + W + 1] += errs[j]
                count[s + 1:s + W + 1] += 1

        return scores / np.maximum(count, 1)
