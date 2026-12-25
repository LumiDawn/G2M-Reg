from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import torch

@dataclass
class RegistrationSample:
    src_points: torch.Tensor
    tgt_points: torch.Tensor
    src_features: torch.Tensor
    tgt_features: torch.Tensor
    transform: torch.Tensor
    pair_id: str
    scene: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        for name, value in (
            ("src_points", self.src_points),
            ("tgt_points", self.tgt_points),
        ):
            if value.ndim != 2 or value.shape[1] != 3:
                raise ValueError(f"{name} must have shape [N,3], got {tuple(value.shape)}")
        for name, value, points in (
            ("src_features", self.src_features, self.src_points),
            ("tgt_features", self.tgt_features, self.tgt_points),
        ):
            if value.ndim != 2 or value.shape[0] != points.shape[0]:
                raise ValueError(
                    f"{name} must have shape [N,D] and match points; got {tuple(value.shape)}"
                )
        if self.transform.shape != (4, 4):
            raise ValueError(f"transform must have shape [4,4], got {tuple(self.transform.shape)}")
        tensors = [self.src_points, self.tgt_points, self.src_features,
                   self.tgt_features, self.transform]
        if not all(torch.isfinite(x).all() for x in tensors):
            raise ValueError(f"Sample {self.pair_id} contains NaN or Inf")
