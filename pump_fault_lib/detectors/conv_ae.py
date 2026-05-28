"""1D Convolutional Autoencoder anomaly detector.

Architecture
------------
Encoder: Conv1d (channels-first) with stride downsampling → linear bottleneck
Decoder: transposed convolutions → reconstruction

Faster training than LSTM-AE and better at detecting periodic fault signatures
(bearing envelope frequencies sit within convolution receptive field).

Reference: Bao et al. (2017) "Deep Learning Framework for Financial Time Series
Using Stacked Autoencoders and LSTM"; Zhang et al. (2019) CAE for bearing faults.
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


class _ConvAEModel(nn.Module):
    def __init__(self, n_features: int, seq_len: int, latent_dim: int = 32):
        super().__init__()
        # Encoder: (B, F, T) → bottleneck
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, 64,  kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256), nn.ReLU(),
        )
        # Compute encoder output length
        enc_len = seq_len // 8
        self.flat_dim = 256 * enc_len
        self.enc_len = enc_len
        self.bottleneck = nn.Linear(self.flat_dim, latent_dim)
        self.unbottleneck = nn.Linear(latent_dim, self.flat_dim)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128), nn.ReLU(),
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.ConvTranspose1d(64, n_features, kernel_size=4, stride=2, padding=1),
        )
        self.seq_len = seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) → transpose to (B, F, T)
        x = x.permute(0, 2, 1)
        enc = self.encoder(x)                              # (B, 256, T/8)
        z = self.bottleneck(enc.flatten(1))                # (B, latent)
        dec_in = self.unbottleneck(z).view(-1, 256, self.enc_len)
        recon = self.decoder(dec_in)                       # (B, F, T')
        # Crop / pad to original length
        recon = recon[:, :, :self.seq_len]
        return recon.permute(0, 2, 1)                      # (B, T, F)


class ConvAEDetector(BaseAnomalyDetector):
    """1D Convolutional Autoencoder detector."""

    def __init__(self, cfg: DetectorConfig = None):
        self.cfg = cfg or DetectorConfig()
        super().__init__(window_size=self.cfg.window_size)
        self._scaler = RobustScaler()
        self._model: _ConvAEModel | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X: pd.DataFrame, val_split: float = 0.1, **kwargs) -> "ConvAEDetector":
        data = self._scaler.fit_transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        n_val = max(int(len(data) * val_split), self.cfg.window_size)
        train_data, val_data = data[:-n_val], data[-n_val:]
        n_features = data.shape[1]

        self._model = _ConvAEModel(n_features, self.cfg.window_size, self.cfg.latent_dim * 2)

        train_loader, val_loader = make_loaders(
            train_data, val_data,
            window_size=self.cfg.window_size,
            stride_train=self.cfg.stride_train,
            batch_size=self.cfg.batch_size,
        )

        def loss_fn(model, batch):
            return nn.functional.mse_loss(model(batch), batch)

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

    def _score_raw(self, data: np.ndarray) -> np.ndarray:
        self._model.eval()
        ds = SlidingWindowDataset(data, self.cfg.window_size, self.cfg.stride_infer)
        loader = DataLoader(ds, batch_size=self.cfg.batch_size)

        window_errors, window_starts = [], ds.indices
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self._device)
                err = ((batch - self._model(batch)) ** 2).mean(dim=(1, 2)).cpu().numpy()
                window_errors.extend(err.tolist())

        n = len(data)
        score_sum = np.zeros(n)
        count = np.zeros(n)
        W = self.cfg.window_size
        for start, err in zip(window_starts, window_errors):
            score_sum[start:start + W] += err
            count[start:start + W] += 1
        return score_sum / np.maximum(count, 1)
