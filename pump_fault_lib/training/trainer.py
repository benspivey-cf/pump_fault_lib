"""Common PyTorch training loop with early stopping and LR scheduling."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Callable, Optional
from tqdm import tqdm


class Trainer:
    """Minimal trainer: Adam + cosine annealing + early stopping."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        max_epochs: int = 100,
        patience: int = 10,
        device: Optional[str] = None,
        grad_clip: float = 1.0,
    ):
        self.model = model
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip = grad_clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: Callable,
        verbose: bool = True,
    ) -> list[float]:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.max_epochs
        )
        scaler = torch.cuda.amp.GradScaler() if self.device == "cuda" else None

        best_val = np.inf
        no_improve = 0
        val_losses = []

        for epoch in range(self.max_epochs):
            self.model.train()
            train_loss = 0.0
            for batch in train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()

                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        loss = loss_fn(self.model, batch)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss = loss_fn(self.model, batch)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    optimizer.step()

                train_loss += loss.item()

            scheduler.step()
            val_loss = self._validate(val_loader, loss_fn)
            val_losses.append(val_loss)

            if verbose and (epoch % 10 == 0 or epoch == self.max_epochs - 1):
                print(f"Epoch {epoch:3d} | train={train_loss/len(train_loader):.4f} | val={val_loss:.4f}")

            if val_loss < best_val - 1e-5:
                best_val = val_loss
                no_improve = 0
                self._best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    if verbose:
                        print(f"Early stop at epoch {epoch}")
                    break

        if hasattr(self, "_best_state"):
            self.model.load_state_dict(self._best_state)
        return val_losses

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader, loss_fn: Callable) -> float:
        self.model.eval()
        total = 0.0
        for batch in val_loader:
            batch = batch.to(self.device)
            total += loss_fn(self.model, batch).item()
        return total / max(len(val_loader), 1)
