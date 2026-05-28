"""LSTM Autoencoder anomaly detector.

Architecture
------------
Encoder: 2-layer bidirectional LSTM → bottleneck
Decoder: repeat vector → 2-layer LSTM → TimeDistributed Linear reconstruction

Anomaly score: mean window reconstruction MSE, voted across overlapping windows.

Reference: Malhotra et al. (2016) "LSTM-based Encoder-Decoder for Multi-sensor
Anomaly Detection", ICML Anomaly Detection Workshop.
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
from pump_fault_lib.training.trainer import Trainer
from pump_fault_lib.config import DetectorConfig


class _LSTMAEModel(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64, latent_dim: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.latent_dim = latent_dim

        # Encoder: bidirectional to capture forward+backward context
        self.encoder = nn.LSTM(
            n_features, hidden_size, num_layers=2,
            batch_first=True, dropout=0.2, bidirectional=True
        )
        self.enc_proj = nn.Linear(hidden_size * 2, latent_dim)
        self.enc_norm = nn.LayerNorm(latent_dim)

        # Decoder: unidirectional (causal reconstruction)
        self.decoder = nn.LSTM(
            latent_dim, hidden_size, num_layers=2,
            batch_first=True, dropout=0.2
        )
        self.out_proj = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        enc_out, _ = self.encoder(x)  # (B, T, 2*H)
        # Use final timestep as bottleneck
        bottleneck = self.enc_norm(self.enc_proj(enc_out[:, -1, :]))  # (B, latent)
        # Repeat bottleneck across time for decoder input
        dec_in = bottleneck.unsqueeze(1).expand(-1, x.size(1), -1)  # (B, T, latent)
        dec_out, _ = self.decoder(dec_in)                             # (B, T, H)
        return self.out_proj(dec_out)                                  # (B, T, F)


class LSTMAEDetector(BaseAnomalyDetector):
    """LSTM Autoencoder for multivariate time-series anomaly detection."""

    def __init__(self, cfg: DetectorConfig = None):
        self.cfg = cfg or DetectorConfig()
        super().__init__(window_size=self.cfg.window_size)
        self._scaler = RobustScaler()
        self._model: _LSTMAEModel | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X: pd.DataFrame, val_split: float = 0.1, **kwargs) -> "LSTMAEDetector":
        data = self._scaler.fit_transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        n_val = max(int(len(data) * val_split), self.cfg.window_size)
        train_data, val_data = data[:-n_val], data[-n_val:]

        n_features = data.shape[1]
        self._model = _LSTMAEModel(n_features, hidden_size=64, latent_dim=self.cfg.latent_dim * 2)

        train_loader, val_loader = make_loaders(
            train_data, val_data,
            window_size=self.cfg.window_size,
            stride_train=self.cfg.stride_train,
            batch_size=self.cfg.batch_size,
        )

        def loss_fn(model, batch):
            recon = model(batch)
            return nn.functional.mse_loss(recon, batch)

        trainer = Trainer(
            self._model, lr=self.cfg.learning_rate,
            max_epochs=self.cfg.max_epochs, patience=self.cfg.patience,
            device=self._device,
        )
        trainer.fit(train_loader, val_loader, loss_fn)

        # Calibrate threshold on training reconstruction errors
        train_scores = self._score_raw(train_data)
        self._calibrate_threshold(train_scores, fpr=self.cfg.false_positive_rate)
        self._fitted = True
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        data = self._scaler.transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        raw = self._score_raw(data)
        return raw

    def _score_raw(self, data: np.ndarray) -> np.ndarray:
        """Per-sample anomaly scores via overlapping window reconstruction."""
        self._model.eval()
        ds = SlidingWindowDataset(data, self.cfg.window_size, stride=self.cfg.stride_infer)
        loader = DataLoader(ds, batch_size=self.cfg.batch_size)

        window_errors = []
        window_starts = ds.indices

        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self._device)
                recon = self._model(batch)
                err = ((batch - recon) ** 2).mean(dim=(1, 2)).cpu().numpy()
                window_errors.extend(err.tolist())

        # Vote: each sample score = mean of all windows containing it
        n = len(data)
        score_sum = np.zeros(n)
        count = np.zeros(n)
        W = self.cfg.window_size
        for i, (start, err) in enumerate(zip(window_starts, window_errors)):
            score_sum[start:start + W] += err
            count[start:start + W] += 1

        count = np.maximum(count, 1)
        return score_sum / count

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-feature reconstruction error as attribution."""
        cols = X.select_dtypes(include=np.number).columns.tolist()
        data = self._scaler.transform(X[cols].fillna(method="ffill").fillna(0))
        self._model.eval()
        ds = SlidingWindowDataset(data, self.cfg.window_size, self.cfg.stride_infer)
        loader = DataLoader(ds, batch_size=self.cfg.batch_size)

        feat_err_sum = np.zeros((len(data), len(cols)))
        count = np.zeros(len(data))

        with torch.no_grad():
            for batch_idx, batch in enumerate(loader):
                batch = batch.to(self._device)
                recon = self._model(batch)
                err = ((batch - recon) ** 2).mean(dim=1).cpu().numpy()  # (B, F)
                for i in range(len(err)):
                    start = ds.indices[batch_idx * self.cfg.batch_size + i]
                    feat_err_sum[start:start + self.cfg.window_size] += err[i]
                    count[start:start + self.cfg.window_size] += 1

        count = np.maximum(count[:, None], 1)
        return pd.DataFrame(feat_err_sum / count, columns=cols, index=X.index)
