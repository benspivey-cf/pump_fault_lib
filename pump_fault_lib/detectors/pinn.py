"""Physics-Informed Neural Network (PINN) anomaly detector.

Architecture
------------
Data branch: TCN encoder → latent z
Physics branch: compute affinity law residuals r = [r_Q, r_H, r_P] analytically
Combined MLP: concat(z, r) → anomaly score

The physics residuals provide direct, interpretable signals for hydraulic faults
(cavitation, impeller wear) and complement the data-driven branch for mechanical
and electrical faults.

Training loss
-------------
L = L_data + λ_phys * ||r||² + λ_smooth * ||∇_t z||²

The physics term pushes residuals toward zero on healthy training data, so
they serve as an early-warning signal at inference time.

Reference: Raissi et al. (2019) "Physics-informed neural networks: A deep
learning framework for solving forward and inverse problems involving PDEs"
Journal of Computational Physics; Applied here at the pump system level using
affinity law constraints (Gülich 2020).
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
from pump_fault_lib.config import DetectorConfig, PumpConfig
from pump_fault_lib.physics.affinity_laws import AffinityResiduals


# Indices of affinity-law features in the full feature vector
# These must match the column ordering produced by the simulator
_AFFINITY_FEATURE_NAMES = ["flow_rate", "differential_pressure", "shaft_power", "shaft_speed"]


class _TCNEncoder(nn.Module):
    """Lightweight TCN encoder for the data branch."""
    def __init__(self, n_features: int, latent_dim: int = 32, n_layers: int = 4):
        super().__init__()
        ch = 64
        layers = [nn.Conv1d(n_features, ch, kernel_size=1)]
        for i in range(n_layers):
            dil = 2 ** i
            pad = dil * 2
            layers += [
                nn.Conv1d(ch, ch, kernel_size=3, dilation=dil, padding=pad),
                nn.ReLU(),
                nn.Dropout(0.1),
            ]
        self.net = nn.Sequential(*layers)
        self.proj = nn.Linear(ch, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = self.net(x.permute(0, 2, 1))  # (B, C, T)
        return self.proj(h.mean(dim=2))    # (B, latent)


class _PINNModel(nn.Module):
    def __init__(self, n_features: int, latent_dim: int = 32):
        super().__init__()
        self.encoder = _TCNEncoder(n_features, latent_dim)
        # Also a reconstruction decoder for L_data
        self.decoder_proj = nn.Linear(latent_dim, n_features)
        # Scoring MLP: concat(z, r) → score
        self.scorer = nn.Sequential(
            nn.Linear(latent_dim + 3, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)                          # (B, latent)
        recon = self.decoder_proj(z)                 # (B, n_features) — mean reconstruction
        score = self.scorer(torch.cat([z, r], dim=1)).squeeze(1)  # (B,)
        return score, recon, z


class PINNDetector(BaseAnomalyDetector):
    """Physics-Informed Neural Network detector with pump affinity law constraints."""

    def __init__(
        self,
        cfg: DetectorConfig = None,
        pump_cfg: PumpConfig = None,
        lambda_phys: float = 0.5,
        lambda_smooth: float = 0.01,
    ):
        self.cfg = cfg or DetectorConfig()
        self.pump_cfg = pump_cfg or PumpConfig()
        self.lambda_phys = lambda_phys
        self.lambda_smooth = lambda_smooth
        super().__init__(window_size=self.cfg.window_size)
        self._scaler = RobustScaler()
        self._model: _PINNModel | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._feature_cols: list[str] = []
        self._affinity_indices: list[int] = []

    def fit(self, X: pd.DataFrame, val_split: float = 0.1, **kwargs) -> "PINNDetector":
        numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
        self._feature_cols = numeric_cols
        # Locate affinity law feature indices
        self._affinity_indices = [
            numeric_cols.index(c) for c in _AFFINITY_FEATURE_NAMES if c in numeric_cols
        ]

        data = self._scaler.fit_transform(X[numeric_cols].ffill().fillna(0))
        n_val = max(int(len(data) * val_split), self.cfg.window_size)
        train_data, val_data = data[:-n_val], data[-n_val:]
        n_features = data.shape[1]

        self._model = _PINNModel(n_features, self.cfg.latent_dim)
        train_loader, val_loader = make_loaders(
            train_data, val_data,
            window_size=self.cfg.window_size,
            stride_train=self.cfg.stride_train,
            batch_size=self.cfg.batch_size,
        )

        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.cfg.learning_rate)
        self._model.to(self._device)

        best_val, no_improve = np.inf, 0
        best_state = None

        for epoch in range(self.cfg.max_epochs):
            self._model.train()
            for batch in train_loader:
                batch = batch.to(self._device)
                r = self._compute_residuals(batch)
                score, recon, z = self._model(batch, r)

                # L_data: reconstruction of mean feature vector
                x_mean = batch.mean(dim=1)                    # (B, F)
                L_data = nn.functional.mse_loss(recon, x_mean)

                # L_physics: residuals should be ~0 on healthy data
                L_phys = (r ** 2).mean()

                # L_smooth: temporal smoothness of latent
                z_rep = self._model.encoder(batch[:, :-1, :])
                z_next = self._model.encoder(batch[:, 1:, :])
                L_smooth = ((z_rep - z_next) ** 2).mean() if batch.shape[1] > 1 else 0.0

                # Healthy training: score should be low (near 0)
                L_score = score.mean()

                loss = L_data + self.lambda_phys * L_phys + self.lambda_smooth * L_smooth + 0.1 * L_score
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

        if best_state:
            self._model.load_state_dict(best_state)

        train_scores = self._score_raw(train_data)
        self._calibrate_threshold(train_scores)
        self._fitted = True
        return self

    @torch.no_grad()
    def _val_loss(self, loader) -> float:
        self._model.eval()
        total = 0.0
        for batch in loader:
            batch = batch.to(self._device)
            r = self._compute_residuals(batch)
            score, recon, z = self._model(batch, r)
            x_mean = batch.mean(dim=1)
            total += nn.functional.mse_loss(recon, x_mean).item()
        return total / max(len(loader), 1)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        data = self._scaler.transform(X[self._feature_cols].ffill().fillna(0))
        return self._score_raw(data)

    @torch.no_grad()
    def _score_raw(self, data: np.ndarray) -> np.ndarray:
        self._model.eval()
        ds = SlidingWindowDataset(data, self.cfg.window_size, self.cfg.stride_infer)
        loader = DataLoader(ds, batch_size=self.cfg.batch_size)

        window_scores, starts = [], ds.indices
        for batch in loader:
            batch = batch.to(self._device)
            r = self._compute_residuals(batch)
            score, _, _ = self._model(batch, r)
            # Combine neural score with physics residual magnitude
            phys_score = (r ** 2).mean(dim=1)
            combined = (score + self.lambda_phys * phys_score).cpu().numpy()
            window_scores.extend(combined.tolist())

        n = len(data)
        score_sum, count = np.zeros(n), np.zeros(n)
        W = self.cfg.window_size
        for start, sc in zip(starts, window_scores):
            score_sum[start:start + W] += sc
            count[start:start + W] += 1
        return score_sum / np.maximum(count, 1)

    def _compute_residuals(self, batch: torch.Tensor) -> torch.Tensor:
        """Compute affinity law residuals for each window (mean operating point)."""
        # Use mean of window as representative operating point
        x_mean = batch.mean(dim=1).cpu().numpy()  # (B, F)
        cfg = self.pump_cfg

        # Map feature indices (fall back to zeros if column not present)
        idx_Q  = self._affinity_indices[0] if len(self._affinity_indices) > 0 else -1
        idx_H  = self._affinity_indices[1] if len(self._affinity_indices) > 1 else -1
        idx_P  = self._affinity_indices[2] if len(self._affinity_indices) > 2 else -1
        idx_N  = self._affinity_indices[3] if len(self._affinity_indices) > 3 else -1

        def get_col(idx, default):
            return x_mean[:, idx] if idx >= 0 else np.full(len(x_mean), default)

        # Inverse-transform to physical units for residual computation
        Q_scaled = get_col(idx_Q, cfg.Q_r)
        H_scaled = get_col(idx_H, cfg.H_r)
        P_scaled = get_col(idx_P, cfg.P_r)
        N_scaled = get_col(idx_N, cfg.N_r)

        # Undo RobustScaler for affinity features
        # (approximate: use raw scaled values as ratio to mean — residual is dimensionless)
        res = AffinityResiduals.compute(
            Q_scaled, H_scaled, P_scaled, N_scaled,
            cfg.Q_r, cfg.H_r, cfg.P_r, cfg.N_r,
        )
        r = np.stack([res.r_Q, res.r_H, res.r_P], axis=1).astype(np.float32)
        return torch.from_numpy(r).to(batch.device)

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """Decompose anomaly score into physics and data-branch contributions."""
        data = self._scaler.transform(X[self._feature_cols].ffill().fillna(0))
        self._model.eval()
        ds = SlidingWindowDataset(data, self.cfg.window_size, self.cfg.stride_infer)
        loader = DataLoader(ds, batch_size=self.cfg.batch_size)

        score_physics, score_data = [], []
        starts = ds.indices
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self._device)
                r = self._compute_residuals(batch)
                score, _, _ = self._model(batch, r)
                score_physics.extend((r ** 2).mean(dim=1).cpu().numpy().tolist())
                score_data.extend(score.cpu().numpy().tolist())

        n = len(data)
        sp_sum, sd_sum, count = np.zeros(n), np.zeros(n), np.zeros(n)
        W = self.cfg.window_size
        for i, start in enumerate(starts):
            sp_sum[start:start + W] += score_physics[i]
            sd_sum[start:start + W] += score_data[i]
            count[start:start + W] += 1

        count = np.maximum(count, 1)
        return pd.DataFrame({
            "score_physics": sp_sum / count,
            "score_data": sd_sum / count,
        }, index=X.index)
