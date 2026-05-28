"""Variational Autoencoder (VAE) anomaly detector.

Anomaly score = reconstruction loss + β * KL divergence.
Points with unusual latent encodings AND high reconstruction error are scored highest.
β is annealed 0→1 over first 10 epochs to prevent posterior collapse.

Reference: Kingma & Welling (2014) "Auto-Encoding Variational Bayes";
An & Cho (2015) "Variational Autoencoder based Anomaly Detection using
Reconstruction Probability".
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


class _VAEModel(nn.Module):
    def __init__(self, n_features: int, latent_dim: int = 16):
        super().__init__()
        # Encoder: LSTM → (mu, log_var)
        self.encoder_lstm = nn.LSTM(n_features, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.mu_layer = nn.Linear(64, latent_dim)
        self.logvar_layer = nn.Linear(64, latent_dim)

        # Decoder
        self.decoder_lstm = nn.LSTM(latent_dim, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.out_proj = nn.Linear(64, n_features)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.encoder_lstm(x)
        h = out[:, -1, :]
        return self.mu_layer(h), self.logvar_layer(h)

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # deterministic at inference

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        dec_in = z.unsqueeze(1).expand(-1, seq_len, -1)
        out, _ = self.decoder_lstm(dec_in)
        return self.out_proj(out)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar)
        recon = self.decode(z, x.size(1))
        return recon, mu, logvar


def _vae_loss(model, batch, beta: float = 1.0):
    recon, mu, logvar = model(batch)
    rec_loss = nn.functional.mse_loss(recon, batch, reduction="mean")
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return rec_loss + beta * kl, rec_loss, kl


class VAEDetector(BaseAnomalyDetector):
    """Variational Autoencoder anomaly detector."""

    def __init__(self, cfg: DetectorConfig = None, kl_weight: float = 0.1):
        self.cfg = cfg or DetectorConfig()
        self.kl_weight = kl_weight
        super().__init__(window_size=self.cfg.window_size)
        self._scaler = RobustScaler()
        self._model: _VAEModel | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X: pd.DataFrame, val_split: float = 0.1, **kwargs) -> "VAEDetector":
        data = self._scaler.fit_transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        n_val = max(int(len(data) * val_split), self.cfg.window_size)
        train_data, val_data = data[:-n_val], data[-n_val:]
        n_features = data.shape[1]

        self._model = _VAEModel(n_features, self.cfg.latent_dim)

        train_loader, val_loader = make_loaders(
            train_data, val_data,
            window_size=self.cfg.window_size,
            stride_train=self.cfg.stride_train,
            batch_size=self.cfg.batch_size,
        )

        # β annealing schedule
        def make_loss(epoch_ref: list):
            def loss_fn(model, batch):
                beta = min(1.0, epoch_ref[0] / 10.0) * self.kl_weight
                total, _, _ = _vae_loss(model, batch, beta)
                return total
            return loss_fn

        epoch_counter = [0]
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.cfg.learning_rate)
        self._model.to(self._device)

        best_val = np.inf
        no_improve = 0
        for epoch in range(self.cfg.max_epochs):
            epoch_counter[0] = epoch
            self._model.train()
            for batch in train_loader:
                batch = batch.to(self._device)
                beta = min(1.0, epoch / 10.0) * self.kl_weight
                loss, _, _ = _vae_loss(self._model, batch, beta)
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
        total = sum(_vae_loss(self._model, b.to(self._device), self.kl_weight)[0].item()
                    for b in loader)
        return total / max(len(loader), 1)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        data = self._scaler.transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        return self._score_raw(data)

    @torch.no_grad()
    def _score_raw(self, data: np.ndarray) -> np.ndarray:
        self._model.eval()
        ds = SlidingWindowDataset(data, self.cfg.window_size, self.cfg.stride_infer)
        loader = DataLoader(ds, batch_size=self.cfg.batch_size)

        window_scores, starts = [], ds.indices
        for batch in loader:
            batch = batch.to(self._device)
            recon, mu, logvar = self._model(batch)
            rec = ((batch - recon) ** 2).mean(dim=(1, 2))
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(dim=1)
            s = (rec + self.kl_weight * kl).cpu().numpy()
            window_scores.extend(s.tolist())

        n = len(data)
        score_sum = np.zeros(n)
        count = np.zeros(n)
        W = self.cfg.window_size
        for start, sc in zip(starts, window_scores):
            score_sum[start:start + W] += sc
            count[start:start + W] += 1
        return score_sum / np.maximum(count, 1)
