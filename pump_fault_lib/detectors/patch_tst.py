"""PatchTST anomaly detector.

Divides each channel into non-overlapping patches, treats each patch as a token
for a Transformer encoder with channel independence. Reconstructed via masked
patch modeling (MPM): random 40% of patches masked; model predicts them.
At inference, anomaly score = reconstruction MSE of all patches.

Reference: Nie et al. (2023) "A Time Series is Worth 64 Words: Long-term
Forecasting with Transformers" ICLR 2023.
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


class _PatchTSTModel(nn.Module):
    """Channel-independent PatchTST with masked patch modeling head."""

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_heads: int = 8,
        n_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.patch_len = patch_len
        self.stride = stride
        self.n_patches = (seq_len - patch_len) // stride + 1

        # Patch embedding (same weights for all channels — channel independence)
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Embedding(self.n_patches, d_model)

        # Transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # Reconstruction head
        self.recon_head = nn.Linear(d_model, patch_len)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, F) → (B*F, N_patches, patch_len)."""
        B, T, F = x.shape
        patches = x.unfold(1, self.patch_len, self.stride)  # (B, N, F, P)
        patches = patches.permute(0, 2, 1, 3)               # (B, F, N, P)
        return patches.reshape(B * F, self.n_patches, self.patch_len)

    def forward(self, x: torch.Tensor, mask_ratio: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        BF = x.shape[0] * x.shape[2]
        patches = self.patchify(x)   # (B*F, N, P)

        # Embed patches
        pos = torch.arange(self.n_patches, device=x.device)
        h = self.patch_embed(patches) + self.pos_embed(pos)  # (B*F, N, d_model)

        # Masked patch modeling during training
        mask = torch.zeros(BF, self.n_patches, dtype=torch.bool, device=x.device)
        if mask_ratio > 0 and self.training:
            n_mask = int(self.n_patches * mask_ratio)
            for i in range(BF):
                idx = torch.randperm(self.n_patches, device=x.device)[:n_mask]
                mask[i, idx] = True
            h[mask] = 0.0  # zero out masked tokens

        out = self.transformer(h)                  # (B*F, N, d_model)
        recon = self.recon_head(out)               # (B*F, N, patch_len)
        return recon, patches, mask


class PatchTSTDetector(BaseAnomalyDetector):
    """PatchTST masked patch modeling anomaly detector."""

    def __init__(self, cfg: DetectorConfig = None, patch_len: int = 16, patch_stride: int = 8):
        self.cfg = cfg or DetectorConfig()
        self.patch_len = patch_len
        self.patch_stride = patch_stride
        super().__init__(window_size=self.cfg.window_size)
        self._scaler = RobustScaler()
        self._model: _PatchTSTModel | None = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def fit(self, X: pd.DataFrame, val_split: float = 0.1, **kwargs) -> "PatchTSTDetector":
        data = self._scaler.fit_transform(X.select_dtypes(include=np.number).fillna(method="ffill").fillna(0))
        n_val = max(int(len(data) * val_split), self.cfg.window_size)
        train_data, val_data = data[:-n_val], data[-n_val:]
        n_features = data.shape[1]

        self._model = _PatchTSTModel(
            n_features, self.cfg.window_size,
            patch_len=self.patch_len, stride=self.patch_stride,
            d_model=128, n_heads=8, n_layers=3
        )
        train_loader, val_loader = make_loaders(
            train_data, val_data,
            window_size=self.cfg.window_size,
            stride_train=self.cfg.stride_train,
            batch_size=self.cfg.batch_size,
        )

        def loss_fn(model, batch):
            recon, patches, mask = model(batch, mask_ratio=0.4)
            if mask.any():
                return nn.functional.mse_loss(recon[mask], patches[mask])
            return nn.functional.mse_loss(recon, patches)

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
            recon, patches, _ = self._model(batch, mask_ratio=0.0)
            err = ((recon - patches) ** 2).mean(dim=(1, 2)).cpu().numpy()
            window_errors.extend(err.tolist())

        n = len(data)
        score_sum, count = np.zeros(n), np.zeros(n)
        W = self.cfg.window_size
        for start, err in zip(starts, window_errors):
            score_sum[start:start + W] += err
            count[start:start + W] += 1
        return score_sum / np.maximum(count, 1)
