from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from .base import RegistrationSample
from .helpers import (
    as_float_tensor,
    deterministic_subsample,
    normalize_features,
    numeric_sort_key,
    resolve_path,
)

class KITTIPairDataset:
    def __init__(self, config: Dict, project_root: Path):
        self.root = resolve_path(config["root"], project_root)
        self.files = sorted(self.root.glob(config.get("pattern", "*.npz")), key=numeric_sort_key)
        if not self.files:
            raise FileNotFoundError(f"No KITTI pair files found under {self.root}")
        self.descriptor = str(config.get("descriptor", "fcgf")).lower()
        self.num_node = config.get("num_node", 8000)
        self.seed = int(config.get("seed", 51))
        self.normalize_descriptor = bool(config.get(
            "normalize_features", self.descriptor == "fpfh"
        ))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index: int) -> RegistrationSample:
        path = self.files[index]
        data = np.load(path)
        required = ("xyz0", "xyz1", "features0", "features1", "gt_trans")
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"{path} missing keys {missing}; available={list(data.keys())}")
        src_points = as_float_tensor(data["xyz0"])
        tgt_points = as_float_tensor(data["xyz1"])
        src_features = as_float_tensor(data["features0"])
        tgt_features = as_float_tensor(data["features1"])
        if self.normalize_descriptor:
            src_features = normalize_features(src_features)
            tgt_features = normalize_features(tgt_features)
        src_points, src_features = deterministic_subsample(
            src_points, src_features, self.num_node, self.seed + index * 2
        )
        tgt_points, tgt_features = deterministic_subsample(
            tgt_points, tgt_features, self.num_node, self.seed + index * 2 + 1
        )
        sample = RegistrationSample(
            src_points, tgt_points, src_features, tgt_features,
            as_float_tensor(data["gt_trans"]).reshape(4, 4),
            pair_id=path.stem, scene=str(data["sequence"]) if "sequence" in data else "KITTI",
            metadata={"file": str(path), "index": index},
        )
        sample.validate()
        return sample
