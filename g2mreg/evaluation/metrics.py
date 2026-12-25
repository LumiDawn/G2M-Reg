from __future__ import annotations

import math

import torch

def pose_errors(pred: torch.Tensor, gt: torch.Tensor):
    pred_r, gt_r = pred[:3, :3], gt[:3, :3]
    relative = pred_r.transpose(0, 1) @ gt_r
    cosine = ((torch.trace(relative) - 1.0) / 2.0).clamp(-1.0, 1.0)
    re_deg = torch.acos(cosine) * (180.0 / math.pi)
    te_cm = torch.norm(pred[:3, 3] - gt[:3, 3]) * 100.0
    return float(re_deg), float(te_cm)
