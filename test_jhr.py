import os
import json
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from servo_constraints import SERVO_CONFIG, NUM_SERVOS
from model_attention_kan_jhr_vectorized import AttentionKANServoNetJHR, JHRConstraintLossCfg, jhr_constraint_loss


def _servo_mins_maxs(device, dtype):
    mins = torch.tensor([c["min"] for c in SERVO_CONFIG], device=device, dtype=dtype)
    maxs = torch.tensor([c["max"] for c in SERVO_CONFIG], device=device, dtype=dtype)
    return mins, maxs

def servo_normalize(y_raw: torch.Tensor) -> torch.Tensor:
    mins, maxs = _servo_mins_maxs(y_raw.device, y_raw.dtype)
    return 2.0 * (y_raw - mins) / (maxs - mins) - 1.0

def servo_denormalize(y_norm: torch.Tensor) -> torch.Tensor:
    mins, maxs = _servo_mins_maxs(y_norm.device, y_norm.dtype)
    return (y_norm + 1.0) * 0.5 * (maxs - mins) + mins

def servo_clamp_raw(y_raw: torch.Tensor) -> torch.Tensor:
    mins = torch.tensor([c["min"] for c in SERVO_CONFIG], device=y_raw.device, dtype=y_raw.dtype)
    maxs = torch.tensor([c["max"] for c in SERVO_CONFIG], device=y_raw.device, dtype=y_raw.dtype)
    lo = torch.minimum(mins, maxs)
    hi = torch.maximum(mins, maxs)
    return torch.max(torch.min(y_raw, hi), lo)


class PTBlendshapeDataset(Dataset):
    def __init__(self, pt_path: str):
        d = torch.load(pt_path, map_location="cpu")
        self.X = d["X"].float()
        self.Y = d["Y"].float()
        assert self.X.shape[1] == 52
        assert self.Y.shape[1] == NUM_SERVOS

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i): return self.X[i], self.Y[i]


def detect_y_format(y: torch.Tensor) -> Literal["raw", "norm"]:
    y_min = float(y.min())
    y_max = float(y.max())
    if y_min >= -1.5 and y_max <= 1.5:
        return "norm"
    return "raw"


@torch.no_grad()
def main(
    ckpt_path="outputs_jhr_attention_kan/best.pt",
    test_pt="test.pt",
    batch_size=256,
    device="cuda" if torch.cuda.is_available() else "cpu",
):
    ds = PTBlendshapeDataset(test_pt)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = AttentionKANServoNetJHR().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    y_format = ckpt.get("y_format", None) or detect_y_format(ds.Y)
    con_cfg_dict = ckpt.get("con_cfg", None)
    if con_cfg_dict:
        con_cfg = JHRConstraintLossCfg(**con_cfg_dict)
    else:
        con_cfg = JHRConstraintLossCfg(lam_blink=0.05, lam_brow_mutex=0.02, lam_mouth_mutex=0.02, lam_range=0.01)

    mse_loss = nn.MSELoss()

    total = 0
    sum_loss = 0.0
    sum_mse = 0.0
    sum_mae_ticks = 0.0

    # per-servo MAE ticks
    mae_servo_sum = torch.zeros(NUM_SERVOS, device=device)
    mae_servo_cnt = 0

    for X, Y in loader:
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)

        if y_format == "raw":
            Y_norm = servo_normalize(Y)
            Y_raw = Y
        else:
            Y_norm = Y
            Y_raw = servo_denormalize(Y)

        pred_norm = model(X)
        loss_mse = mse_loss(pred_norm, Y_norm)
        loss_con = jhr_constraint_loss(pred_norm, con_cfg)
        loss = loss_mse + loss_con

        pred_raw = servo_denormalize(pred_norm)
        pred_raw = servo_clamp_raw(pred_raw)

        mae_ticks = (pred_raw - Y_raw).abs()
        mae_servo_sum += mae_ticks.mean(dim=0)
        mae_servo_cnt += 1

        bs = X.size(0)
        total += bs
        sum_loss += float(loss.item()) * bs
        sum_mse += float(loss_mse.item()) * bs
        sum_mae_ticks += float(mae_ticks.mean().item()) * bs

    metrics = {
        "ckpt": ckpt_path,
        "y_format": y_format,
        "test_loss": sum_loss / total,
        "test_mse": sum_mse / total,
        "test_mae_ticks": sum_mae_ticks / total,
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    per_servo_mae = (mae_servo_sum / max(mae_servo_cnt, 1)).detach().cpu().tolist()

    # 排序输出：哪个舵机误差最大
    items = []
    for i, v in enumerate(per_servo_mae):
        name = SERVO_CONFIG[i].get("name", f"servo_{i+1}")
        items.append((i, name, v))
    items.sort(key=lambda x: x[2], reverse=True)

    print("\nPer-servo MAE (ticks), descending:")
    for i, name, v in items:
        print(f"  idx={i:2d} (ID={i+1:2d}) {name:16s}  MAE={v:.3f} ticks")


if __name__ == "__main__":
    main()