"""
autoencoder.py — Standalone Denoising Autoencoder for Clinical Feature Learning

Provides:
  - DenoisingAutoencoder: noise-injection encoder-decoder for structured clinical vectors
  - SparseAutoencoder: L1-penalised sparsity on latent space
  - StackedAutoencoder: layer-wise pre-training then fine-tuning
  - ContrastiveAutoencoder: contrastive loss to cluster patients by disease profile
  - AutoencoderTrainer: unified training interface
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from typing import Optional, Tuple, List, Dict

# ─────────────────────────────────────────────────────────────────────────────
# Base Autoencoder
# ─────────────────────────────────────────────────────────────────────────────
class BaseAutoencoder(nn.Module):
    """Abstract base — all autoencoders inherit encode() / decode()."""

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def get_embedding(self, x: torch.Tensor) -> np.ndarray:
        """Return latent embedding as numpy array (no grad)."""
        self.eval()
        with torch.no_grad():
            z = self.encode(x)
        return z.cpu().numpy()

# ─────────────────────────────────────────────────────────────────────────────
# Building block: MLP block
# ─────────────────────────────────────────────────────────────────────────────
def _mlp_block(in_dim: int, out_dim: int, dropout: float = 0.1, activation: bool = True) -> nn.Sequential:
    layers: list = [nn.Linear(in_dim, out_dim), nn.BatchNorm1d(out_dim)]
    if activation:
        layers += [nn.GELU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)

# ─────────────────────────────────────────────────────────────────────────────
# 1. Denoising Autoencoder (DAE)
# ─────────────────────────────────────────────────────────────────────────────
class DenoisingAutoencoder(BaseAutoencoder):
    """
    Denoising Autoencoder that learns robust representations by reconstructing
    clean input from a noise-corrupted version.

    Noise types:
        'gaussian' — additive Gaussian noise (σ = noise_std)
        'dropout'  — randomly zeros features (p = noise_std)
        'masking'  — randomly masks patches of features
    """

    def __init__(
        self,
        input_dim: int = 32,
        hidden_dims: List[int] = None,
        latent_dim: int = 16,
        noise_type: str = "gaussian",
        noise_std: float = 0.1,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32]

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.noise_type = noise_type
        self.noise_std = noise_std

        # ── Encoder ──────────────────────────────────────────────────────────
        enc_dims = [input_dim] + hidden_dims + [latent_dim]
        enc_layers = []
        for i in range(len(enc_dims) - 1):
            enc_layers.append(_mlp_block(enc_dims[i], enc_dims[i + 1], dropout=dropout,
                                          activation=(i < len(enc_dims) - 2)))
        self.encoder = nn.Sequential(*enc_layers)

        # ── Decoder ──────────────────────────────────────────────────────────
        dec_dims = [latent_dim] + list(reversed(hidden_dims)) + [input_dim]
        dec_layers = []
        for i in range(len(dec_dims) - 1):
            dec_layers.append(_mlp_block(dec_dims[i], dec_dims[i + 1], dropout=dropout,
                                          activation=(i < len(dec_dims) - 2)))
        self.decoder = nn.Sequential(*dec_layers)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _corrupt(self, x: torch.Tensor) -> torch.Tensor:
        """Apply noise to input during training."""
        if not self.training:
            return x
        if self.noise_type == "gaussian":
            noise = torch.randn_like(x) * self.noise_std
            return x + noise
        elif self.noise_type == "dropout":
            mask = torch.bernoulli(torch.ones_like(x) * (1 - self.noise_std))
            return x * mask
        elif self.noise_type == "masking":
            mask = torch.bernoulli(torch.ones_like(x) * (1 - self.noise_std))
            return x * mask
        return x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        x_corrupted = self._corrupt(x)
        z = self.encode(x_corrupted)
        x_hat = self.decode(z)
        return x_hat, z, x_corrupted

# ─────────────────────────────────────────────────────────────────────────────
# 2. Sparse Autoencoder
# ─────────────────────────────────────────────────────────────────────────────
class SparseAutoencoder(BaseAutoencoder):
    """
    Sparse Autoencoder with L1 regularisation on the latent activation.
    Encourages disentangled, interpretable feature representations.
    """

    def __init__(
        self,
        input_dim: int = 32,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        sparsity_lambda: float = 1e-4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.sparsity_lambda = sparsity_lambda

        self.encoder = nn.Sequential(
            _mlp_block(input_dim, hidden_dim, dropout=dropout),
            _mlp_block(hidden_dim, latent_dim, dropout=0.0, activation=False),
            nn.ReLU(),  # ensures non-negative latent (easier to L1-penalise)
        )
        self.decoder = nn.Sequential(
            _mlp_block(latent_dim, hidden_dim, dropout=dropout),
            _mlp_block(hidden_dim, input_dim, dropout=0.0, activation=False),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def sparsity_loss(self, z: torch.Tensor) -> torch.Tensor:
        return self.sparsity_lambda * torch.mean(torch.abs(z))

# ─────────────────────────────────────────────────────────────────────────────
# 3. Stacked Autoencoder (Greedy layer-wise pre-training)
# ─────────────────────────────────────────────────────────────────────────────
class StackedAutoencoder(BaseAutoencoder):
    """
    Stacked Autoencoder trained greedily layer-by-layer.
    Each layer is a mini-DAE; after pre-training, the full network is fine-tuned.
    """

    def __init__(
        self,
        input_dim: int = 32,
        layer_dims: List[int] = None,
        latent_dim: int = 16,
        noise_std: float = 0.05,
        dropout: float = 0.1,
    ):
        super().__init__()
        if layer_dims is None:
            layer_dims = [64, 32]

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.noise_std = noise_std
        all_dims = [input_dim] + layer_dims + [latent_dim]

        # Full encoder
        enc_layers = []
        for i in range(len(all_dims) - 1):
            enc_layers.append(_mlp_block(all_dims[i], all_dims[i + 1], dropout=dropout,
                                          activation=(i < len(all_dims) - 2)))
        self.encoder = nn.Sequential(*enc_layers)

        # Full decoder (symmetric)
        rev_dims = list(reversed(all_dims))
        dec_layers = []
        for i in range(len(rev_dims) - 1):
            dec_layers.append(_mlp_block(rev_dims[i], rev_dims[i + 1], dropout=dropout,
                                          activation=(i < len(rev_dims) - 2)))
        self.decoder = nn.Sequential(*dec_layers)

        # Mini autoencoders for layer-wise pre-training
        self.mini_encoders = nn.ModuleList()
        self.mini_decoders = nn.ModuleList()
        for i in range(len(all_dims) - 1):
            self.mini_encoders.append(nn.Linear(all_dims[i], all_dims[i + 1]))
            self.mini_decoders.append(nn.Linear(all_dims[i + 1], all_dims[i]))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def pretrain_layer(self, layer_idx: int, data: torch.Tensor,
                       epochs: int = 10, lr: float = 1e-3) -> List[float]:
        """Pre-train a single layer as a denoising autoencoder."""
        enc = self.mini_encoders[layer_idx]
        dec = self.mini_decoders[layer_idx]
        params = list(enc.parameters()) + list(dec.parameters())
        optimizer = optim.Adam(params, lr=lr)
        losses = []
        for _ in range(epochs):
            noise = torch.randn_like(data) * self.noise_std
            corrupted = data + noise
            z = torch.relu(enc(corrupted))
            x_hat = dec(z)
            loss = nn.functional.mse_loss(x_hat, data)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        # Copy weights to main network
        list(self.encoder.children())[layer_idx][0].weight.data = enc.weight.data.clone()
        list(self.encoder.children())[layer_idx][0].bias.data = enc.bias.data.clone()
        return losses

# ─────────────────────────────────────────────────────────────────────────────
# 4. Contrastive Autoencoder
# ─────────────────────────────────────────────────────────────────────────────
class ContrastiveAutoencoder(BaseAutoencoder):
    """
    Autoencoder with an additional contrastive loss component.
    Positive pairs: augmented versions of the same patient.
    Negative pairs: different patients.
    Encourages compact, disease-discriminative latent clusters.
    """

    def __init__(
        self,
        input_dim: int = 32,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        temperature: float = 0.07,
        recon_weight: float = 1.0,
        contrastive_weight: float = 0.5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.temperature = temperature
        self.recon_weight = recon_weight
        self.contrastive_weight = contrastive_weight

        self.encoder = nn.Sequential(
            _mlp_block(input_dim, hidden_dim, dropout=dropout),
            _mlp_block(hidden_dim, latent_dim, dropout=0.0, activation=False),
        )
        self.decoder = nn.Sequential(
            _mlp_block(latent_dim, hidden_dim, dropout=dropout),
            _mlp_block(hidden_dim, input_dim, dropout=0.0, activation=False),
        )
        # Projection head for contrastive loss (SimCLR-style)
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim // 2),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def nt_xent_loss(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """NT-Xent (Normalized Temperature-scaled Cross-Entropy) loss."""
        batch_size = z_i.size(0)
        z_i = nn.functional.normalize(self.projector(z_i), dim=1)
        z_j = nn.functional.normalize(self.projector(z_j), dim=1)
        z = torch.cat([z_i, z_j], dim=0)            # (2B, D)
        sim = torch.mm(z, z.t()) / self.temperature  # (2B, 2B)
        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, float("-inf"))
        # Positive pairs are (i, i+B) and (i+B, i)
        labels = torch.arange(batch_size, device=z.device)
        labels = torch.cat([labels + batch_size, labels])
        loss = nn.functional.cross_entropy(sim, labels)
        return loss

    def augment(self, x: torch.Tensor, noise_std: float = 0.05) -> torch.Tensor:
        """Simple Gaussian augmentation to create positive pairs."""
        return x + torch.randn_like(x) * noise_std

    def full_loss(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        x_aug1 = self.augment(x)
        x_aug2 = self.augment(x)
        z1 = self.encode(x_aug1)
        z2 = self.encode(x_aug2)
        x_hat1 = self.decode(z1)
        x_hat2 = self.decode(z2)
        recon_loss = 0.5 * (nn.functional.mse_loss(x_hat1, x) + nn.functional.mse_loss(x_hat2, x))
        contrastive_loss = self.nt_xent_loss(z1, z2)
        total_loss = self.recon_weight * recon_loss + self.contrastive_weight * contrastive_loss
        return total_loss, {
            "total": total_loss.item(),
            "reconstruction": recon_loss.item(),
            "contrastive": contrastive_loss.item(),
        }

# ─────────────────────────────────────────────────────────────────────────────
# Unified Trainer
# ─────────────────────────────────────────────────────────────────────────────
class AutoencoderTrainer:
    """
    Unified training interface for all autoencoder variants.

    Usage:
        trainer = AutoencoderTrainer(model, lr=1e-3)
        history = trainer.fit(X_tensor, epochs=50, batch_size=64)
        embeddings = trainer.transform(X_tensor)
        trainer.save(path)
    """

    def __init__(
        self,
        model: BaseAutoencoder,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        device: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5, verbose=False
        )
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}

    def _compute_loss(self, batch: torch.Tensor) -> torch.Tensor:
        """Dispatch to the right loss function based on model type."""
        if isinstance(self.model, ContrastiveAutoencoder):
            loss, _ = self.model.full_loss(batch)
            return loss
        elif isinstance(self.model, SparseAutoencoder):
            x_hat, z = self.model(batch)
            recon = nn.functional.mse_loss(x_hat, batch)
            sparsity = self.model.sparsity_loss(z)
            return recon + sparsity
        elif isinstance(self.model, DenoisingAutoencoder):
            x_hat, z, _ = self.model(batch)
            return nn.functional.mse_loss(x_hat, batch)
        else:
            x_hat, z = self.model(batch)
            return nn.functional.mse_loss(x_hat, batch)

    def fit(
        self,
        X: torch.Tensor,
        epochs: int = 50,
        batch_size: int = 64,
        val_split: float = 0.1,
        patience: int = 10,
    ) -> Dict[str, List[float]]:
        """Train the autoencoder with early stopping."""
        dataset = TensorDataset(X)
        val_size = max(1, int(len(dataset) * val_split))
        train_size = len(dataset) - val_size
        train_ds, val_ds = random_split(dataset, [train_size, val_size])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            # Training
            self.model.train()
            train_losses = []
            for (batch,) in train_loader:
                batch = batch.to(self.device)
                loss = self._compute_loss(batch)
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                train_losses.append(loss.item())

            # Validation
            self.model.eval()
            val_losses = []
            with torch.no_grad():
                for (batch,) in val_loader:
                    batch = batch.to(self.device)
                    if isinstance(self.model, DenoisingAutoencoder):
                        x_hat, _, _ = self.model(batch)
                    elif isinstance(self.model, ContrastiveAutoencoder):
                        z = self.model.encode(batch)
                        x_hat = self.model.decode(z)
                    else:
                        x_hat, _ = self.model(batch)
                    val_losses.append(nn.functional.mse_loss(x_hat, batch).item())

            train_loss = float(np.mean(train_losses))
            val_loss = float(np.mean(val_losses))
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.scheduler.step(val_loss)

            if epoch % 10 == 0:
                print(f"Epoch {epoch:3d}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch} (best val: {best_val_loss:.4f})")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self.history

    def transform(self, X: torch.Tensor, batch_size: int = 256) -> np.ndarray:
        """Return latent embeddings for all samples."""
        self.model.eval()
        loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=False)
        embeddings = []
        with torch.no_grad():
            for (batch,) in loader:
                batch = batch.to(self.device)
                z = self.model.encode(batch)
                embeddings.append(z.cpu().numpy())
        return np.concatenate(embeddings, axis=0)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "model_class": type(self.model).__name__,
            "history": self.history,
        }, path)
        print(f"Saved autoencoder to {path}")

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.history = checkpoint.get("history", {})
        print(f"Loaded autoencoder from {path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def train_autoencoder(
    input_dim: int = 32,
    latent_dim: int = 16,
    model_type: str = "denoising",
    epochs: int = 50,
    lr: float = 1e-3,
    save_path: str = "checkpoints/autoencoder.pt",
    data_path: Optional[str] = None,
) -> Tuple[BaseAutoencoder, np.ndarray]:
    """
    Train an autoencoder on structured clinical features.

    model_type: 'denoising' | 'sparse' | 'stacked' | 'contrastive'
    """
    # Load or synthesise data
    if data_path and os.path.exists(data_path):
        X = np.load(data_path).astype(np.float32)
    else:
        print("No data found — generating synthetic structured features.")
        rng = np.random.RandomState(42)
        X = rng.randn(1000, input_dim).astype(np.float32)

    X_tensor = torch.tensor(X)

    # Instantiate model
    if model_type == "denoising":
        model = DenoisingAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "sparse":
        model = SparseAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "stacked":
        model = StackedAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    elif model_type == "contrastive":
        model = ContrastiveAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    print(f"Training {model_type} autoencoder | input_dim={input_dim} | latent_dim={latent_dim}")
    trainer = AutoencoderTrainer(model, lr=lr)
    trainer.fit(X_tensor, epochs=epochs)
    trainer.save(save_path)

    embeddings = trainer.transform(X_tensor)
    print(f"Embeddings shape: {embeddings.shape}")
    return model, embeddings


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train standalone autoencoder")
    parser.add_argument("--input_dim", type=int, default=32)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--model_type", type=str, default="denoising",
                        choices=["denoising", "sparse", "stacked", "contrastive"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_path", type=str, default="checkpoints/autoencoder.pt")
    parser.add_argument("--data_path", type=str, default=None)
    args = parser.parse_args()

    train_autoencoder(
        input_dim=args.input_dim,
        latent_dim=args.latent_dim,
        model_type=args.model_type,
        epochs=args.epochs,
        lr=args.lr,
        save_path=args.save_path,
        data_path=args.data_path,
    )
