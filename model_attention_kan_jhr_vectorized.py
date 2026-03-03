import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List

from servo_constraints_fixed import SERVO_CONFIG, NUM_SERVOS


def servo_normalize(y_raw: torch.Tensor) -> torch.Tensor:
    mins = torch.tensor([c["min"] for c in SERVO_CONFIG], device=y_raw.device, dtype=y_raw.dtype)
    maxs = torch.tensor([c["max"] for c in SERVO_CONFIG], device=y_raw.device, dtype=y_raw.dtype)
    return 2.0 * (y_raw - mins) / (maxs - mins) - 1.0


def servo_denormalize(y_norm: torch.Tensor) -> torch.Tensor:
    mins = torch.tensor([c["min"] for c in SERVO_CONFIG], device=y_norm.device, dtype=y_norm.dtype)
    maxs = torch.tensor([c["max"] for c in SERVO_CONFIG], device=y_norm.device, dtype=y_norm.dtype)
    return (y_norm + 1.0) * 0.5 * (maxs - mins) + mins


def servo_defaults(device, dtype=torch.float32) -> torch.Tensor:
    return torch.tensor([c["default"] for c in SERVO_CONFIG], device=device, dtype=dtype)


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, seq_len: int, d_model: int):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        return x + self.pos


class BlendshapeAttentionEncoder(nn.Module):
    def __init__(
        self,
        seq_len: int = 52,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        pooling: str = "mean",  # "mean" or "cls"
    ):
        super().__init__()
        assert pooling in ("mean", "cls")
        self.seq_len = seq_len
        self.pooling = pooling

        self.scalar_embed = nn.Linear(1, d_model)

        if pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            pos_len = seq_len + 1
        else:
            self.cls_token = None
            pos_len = seq_len

        self.pos_embed = LearnablePositionalEmbedding(pos_len, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, blendshape_52: torch.Tensor) -> torch.Tensor:
        b, t = blendshape_52.shape
        if t != self.seq_len:
            raise ValueError(f"Expected {self.seq_len} blendshape dims, got {t}")

        x = blendshape_52.unsqueeze(-1)   # [B,52,1]
        x = self.scalar_embed(x)          # [B,52,D]

        if self.pooling == "cls":
            cls = self.cls_token.expand(b, -1, -1)
            x = torch.cat([cls, x], dim=1)

        x = self.pos_embed(x)
        x = self.encoder(x)
        x = self.norm(x)

        if self.pooling == "cls":
            return x[:, 0, :]
        return x.mean(dim=1)


class VectorizedRBFKAN(nn.Module):
    """Vectorized KAN activation (RBF basis), no Python loops."""
    def __init__(self, hidden_dim: int, num_centers: int = 16, init_range: float = 2.5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_centers = num_centers

        centers = torch.linspace(-init_range, init_range, num_centers)
        self.centers = nn.Parameter(centers)                      # [K]
        self.log_sigmas = nn.Parameter(torch.zeros(num_centers))  # [K]

        self.weights = nn.Parameter(torch.randn(hidden_dim, num_centers) * 0.02)  # [H,K]
        self.bias = nn.Parameter(torch.zeros(hidden_dim))                          # [H]

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B,H]
        x = h.unsqueeze(-1)                    # [B,H,1]
        c = self.centers.view(1, 1, -1)       # [1,1,K]
        s = (torch.exp(self.log_sigmas) + 1e-6).view(1, 1, -1)

        phi = torch.exp(-0.5 * ((x - c) / s) ** 2)  # [B,H,K]
        w = self.weights.view(1, self.hidden_dim, self.num_centers)
        b = self.bias.view(1, self.hidden_dim)
        return (phi * w).sum(dim=-1) + b            # [B,H]


class KANLayer(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_centers: int = 16, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.kan = VectorizedRBFKAN(hidden_dim=hidden_dim, num_centers=num_centers)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self.kan(h)
        h = self.dropout(h)
        y = self.fc2(h)
        return self.norm(y)


class KANRegressor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, width: int = 128, depth: int = 2, num_centers: int = 16, dropout: float = 0.1):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth - 1):
            layers.append(KANLayer(d, width, width, num_centers=num_centers, dropout=dropout))
            d = width
        layers.append(KANLayer(d, width, out_dim, num_centers=num_centers, dropout=dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionKANServoNetJHR(nn.Module):
    """Attention + vectorized KAN. Output in [-1,1] by default."""
    def __init__(
        self,
        seq_len: int = 52,
        d_model: int = 128,
        nhead: int = 8,
        enc_layers: int = 3,
        enc_ffn: int = 256,
        enc_dropout: float = 0.1,
        pooling: str = "mean",
        kan_width: int = 128,
        kan_depth: int = 2,
        kan_centers: int = 16,
        kan_dropout: float = 0.1,
        out_squash: str = "tanh",  # "tanh" or "none"
    ):
        super().__init__()
        self.encoder = BlendshapeAttentionEncoder(
            seq_len=seq_len,
            d_model=d_model,
            nhead=nhead,
            num_layers=enc_layers,
            dim_feedforward=enc_ffn,
            dropout=enc_dropout,
            pooling=pooling,
        )
        self.regressor = KANRegressor(
            in_dim=d_model,
            out_dim=NUM_SERVOS,
            width=kan_width,
            depth=kan_depth,
            num_centers=kan_centers,
            dropout=kan_dropout,
        )
        self.out_squash = out_squash

    def forward(self, blendshape_52: torch.Tensor) -> torch.Tensor:
        z = self.encoder(blendshape_52)
        y = self.regressor(z)
        return torch.tanh(y) if self.out_squash == "tanh" else y


@dataclass
class JHRConstraintLossCfg:
    lam_blink: float = 0.05
    lam_brow_mutex: float = 0.02
    lam_mouth_mutex: float = 0.02
    lam_range: float = 0.01
    mutex_threshold: float = 0.15


def _activation_strength(y_norm: torch.Tensor, idxs: List[int], default_norm: torch.Tensor) -> torch.Tensor:
    g = y_norm[:, idxs]
    d = default_norm[idxs].unsqueeze(0)
    return (g - d).abs().mean(dim=1)


def jhr_constraint_loss(y_norm: torch.Tensor, cfg: JHRConstraintLossCfg) -> torch.Tensor:
    device = y_norm.device
    dtype = y_norm.dtype

    d_raw = servo_defaults(device=device, dtype=dtype)
    d_norm = servo_normalize(d_raw.unsqueeze(0)).squeeze(0)

    loss = torch.tensor(0.0, device=device, dtype=dtype)

    # blink sync
    blink_l, blink_r = 13, 14
    loss += cfg.lam_blink * (y_norm[:, blink_l] - y_norm[:, blink_r]).abs().mean()

    # brow mutex
    brow2 = [8, 9]
    brow1 = [16, 17]
    a_brow2 = F.relu(_activation_strength(y_norm, brow2, d_norm) - cfg.mutex_threshold)
    a_brow1 = F.relu(_activation_strength(y_norm, brow1, d_norm) - cfg.mutex_threshold)
    loss += cfg.lam_brow_mutex * (a_brow1 * a_brow2).mean()

    # mouth mutex
    mouth_smile = [3, 5]
    mouth_lower = [4, 6]
    mouth_upper = [11, 12]
    mouth_chin  = [10]
    a_smile = F.relu(_activation_strength(y_norm, mouth_smile, d_norm) - cfg.mutex_threshold)
    a_lower = F.relu(_activation_strength(y_norm, mouth_lower, d_norm) - cfg.mutex_threshold)
    a_upper = F.relu(_activation_strength(y_norm, mouth_upper, d_norm) - cfg.mutex_threshold)
    a_chin  = F.relu(_activation_strength(y_norm, mouth_chin,  d_norm) - cfg.mutex_threshold)
    loss_mouth = (
        a_smile * a_lower +
        a_smile * a_upper +
        a_smile * a_chin +
        a_lower * a_upper +
        a_lower * a_chin +
        a_upper * a_chin
    ).mean()
    loss += cfg.lam_mouth_mutex * loss_mouth

    # range penalty (useful if out_squash="none")
    loss += cfg.lam_range * (F.relu(y_norm - 1.0) + F.relu(-1.0 - y_norm)).mean()

    return loss
