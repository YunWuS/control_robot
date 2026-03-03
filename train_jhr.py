import os
import json
import time
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from servo_constraints import SERVO_CONFIG, NUM_SERVOS

# 向量化 KAN 模型
from model_attention_kan_jhr_vectorized import (
    AttentionKANServoNetJHR,
    JHRConstraintLossCfg,
    jhr_constraint_loss,
)

# -----------------------------
# Servo normalize/denormalize (supports min>max)
# -----------------------------
def _servo_mins_maxs(device, dtype):
    mins = torch.tensor([c["min"] for c in SERVO_CONFIG], device=device, dtype=dtype)
    maxs = torch.tensor([c["max"] for c in SERVO_CONFIG], device=device, dtype=dtype)
    return mins, maxs

def servo_normalize(y_raw: torch.Tensor) -> torch.Tensor:
    """
    y_raw: [B,18] raw ticks
    return: [B,18] in [-1,1] (works even if max<min)
    """
    mins, maxs = _servo_mins_maxs(y_raw.device, y_raw.dtype)
    return 2.0 * (y_raw - mins) / (maxs - mins) - 1.0

def servo_denormalize(y_norm: torch.Tensor) -> torch.Tensor:
    """
    y_norm: [B,18] in [-1,1]
    return: [B,18] raw ticks (float)
    """
    mins, maxs = _servo_mins_maxs(y_norm.device, y_norm.dtype)
    return (y_norm + 1.0) * 0.5 * (maxs - mins) + mins

def servo_clamp_raw(y_raw: torch.Tensor) -> torch.Tensor:
    """
    clamp per-servo to [lo,hi] where lo=min(min,max), hi=max(min,max)
    """
    mins = torch.tensor([c["min"] for c in SERVO_CONFIG], device=y_raw.device, dtype=y_raw.dtype)
    maxs = torch.tensor([c["max"] for c in SERVO_CONFIG], device=y_raw.device, dtype=y_raw.dtype)
    lo = torch.minimum(mins, maxs)
    hi = torch.maximum(mins, maxs)
    return torch.max(torch.min(y_raw, hi), lo)

# -----------------------------
# Dataset
# -----------------------------
class PTBlendshapeDataset(Dataset):
    """
    pt format:
      data["X"] : [N,52] float32
      data["Y"] : [N,18] float32  (raw ticks OR normalized)
    """
    def __init__(self, pt_path: str):
        d = torch.load(pt_path, map_location="cpu")
        self.X = d["X"].float()
        self.Y = d["Y"].float()
        assert self.X.ndim == 2 and self.X.shape[1] == 52
        assert self.Y.ndim == 2 and self.Y.shape[1] == NUM_SERVOS

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.Y[i]

def detect_y_format(y: torch.Tensor) -> Literal["raw", "norm"]:
    """
    Heuristic:
      if values roughly within [-1.5, 1.5] => normalized
      else => raw ticks
    """
    if y.numel() == 0:
        return "raw"
    y_min = float(y.min())
    y_max = float(y.max())
    if y_min >= -1.5 and y_max <= 1.5:
        return "norm"
    return "raw"

# -----------------------------
# Train config
# -----------------------------
@dataclass
class TrainCfg:
    train_pt: str = "train.pt"
    test_pt: str = "test.pt"
    out_dir: str = "outputs_jhr_attention_kan"
    epochs: int = 80
    batch_size: int = 256
    lr: float = 1e-5
    num_workers: int = 4
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # If None => auto-detect from pt
    y_format: Optional[Literal["raw", "norm"]] = None

    # Loss weights
    lam_constraint: float = 1.0  # constraint loss already weighted internally by cfg

def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# -----------------------------
# Eval helpers
# -----------------------------
@torch.no_grad()
def evaluate(model, loader, mse_loss, device, y_format: Literal["raw", "norm"], con_cfg: JHRConstraintLossCfg):
    model.eval()
    total = 0
    sum_loss = 0.0
    sum_mse = 0.0
    sum_mae_ticks = 0.0

    for X, Y in loader:
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)

        # Convert GT to normalized if needed
        if y_format == "raw":
            Y_norm = servo_normalize(Y)
            Y_raw = Y
        else:
            Y_norm = Y
            Y_raw = servo_denormalize(Y)  # float

        pred_norm = model(X)  # expected [-1,1]
        loss_mse = mse_loss(pred_norm, Y_norm)
        loss_con = jhr_constraint_loss(pred_norm, con_cfg)
        loss = loss_mse + loss_con

        # MAE in ticks (more interpretable)
        pred_raw = servo_denormalize(pred_norm)
        pred_raw = servo_clamp_raw(pred_raw)
        mae_ticks = (pred_raw - Y_raw).abs().mean()

        bs = X.size(0)
        total += bs
        sum_loss += float(loss.item()) * bs
        sum_mse += float(loss_mse.item()) * bs
        sum_mae_ticks += float(mae_ticks.item()) * bs

    return {
        "loss": sum_loss / total,
        "mse": sum_mse / total,
        "mae_ticks": sum_mae_ticks / total,
    }

def main(cfg: TrainCfg):
    set_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)

    train_ds = PTBlendshapeDataset(cfg.train_pt)
    test_ds = PTBlendshapeDataset(cfg.test_pt)

    # auto detect format
    y_format = cfg.y_format or detect_y_format(train_ds.Y)
    print(f"[Info] Detected y_format = {y_format} (override with cfg.y_format)")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=True, drop_last=False
    )

    device = cfg.device
    model = AttentionKANServoNetJHR().to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    mse_loss = nn.MSELoss()

    # 约束损失权重（可按你数据调整）
    con_cfg = JHRConstraintLossCfg(
        lam_blink=0.05,
        lam_brow_mutex=0.02,
        lam_mouth_mutex=0.02,
        lam_range=0.01,
    )

    best = 1e9
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()

        total = 0
        sum_loss = 0.0
        sum_mse = 0.0
        sum_con = 0.0

        for X, Y in train_loader:
            X = X.to(device, non_blocking=True)
            Y = Y.to(device, non_blocking=True)

            # GT -> normalized space
            if y_format == "raw":
                Y_norm = servo_normalize(Y)
            else:
                Y_norm = Y

            pred_norm = model(X)
            loss_mse = mse_loss(pred_norm, Y_norm)
            loss_con = jhr_constraint_loss(pred_norm, con_cfg)
            loss = loss_mse + cfg.lam_constraint * loss_con

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = X.size(0)
            total += bs
            sum_loss += float(loss.item()) * bs
            sum_mse += float(loss_mse.item()) * bs
            sum_con += float(loss_con.item()) * bs

        train_log = {
            "epoch": ep,
            "train_loss": sum_loss / total,
            "train_mse": sum_mse / total,
            "train_con": sum_con / total,
            "sec": round(time.time() - t0, 2),
        }

        test_metrics = evaluate(model, test_loader, mse_loss, device, y_format, con_cfg)

        log = {**train_log, **{f"test_{k}": v for k, v in test_metrics.items()}}
        print(json.dumps(log, ensure_ascii=False))

        # save best
        if test_metrics["loss"] < best:
            best = test_metrics["loss"]
            ckpt = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "epoch": ep,
                "best": best,
                "y_format": y_format,
                "con_cfg": con_cfg.__dict__,
            }
            torch.save(ckpt, os.path.join(cfg.out_dir, "best.pt"))

    torch.save({"model": model.state_dict(), "y_format": y_format}, os.path.join(cfg.out_dir, "last.pt"))
    print(f"[Done] best test loss = {best:.6f}, saved to {cfg.out_dir}/best.pt")


if __name__ == "__main__":
    cfg = TrainCfg(
        train_pt="train.pt",
        test_pt="test.pt",
        out_dir="outputs_jhr_attention_kan",
        epochs=80,
        batch_size=256,
        lr=1e-5,
        num_workers=4,
        seed=0,
        y_format=None,  # None => auto-detect
    )
    main(cfg)