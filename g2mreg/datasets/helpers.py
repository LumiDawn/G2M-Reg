from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

def resolve_path(value, project_root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (project_root / path).resolve()

def as_float_tensor(value) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().cpu().float().contiguous()
    return torch.as_tensor(np.asarray(value), dtype=torch.float32).contiguous()

def normalize_features(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(dim=1, keepdim=True).clamp_min(1e-6)

def integrate_transform(rotation, translation) -> torch.Tensor:
    rotation = as_float_tensor(rotation).reshape(3, 3)
    translation = as_float_tensor(translation).reshape(3)
    result = torch.eye(4, dtype=torch.float32)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result

def numeric_sort_key(path: Path):
    pieces = re.split(r"(\d+)", str(path))
    return [int(piece) if piece.isdigit() else piece.lower() for piece in pieces]

def deterministic_subsample(
    points: torch.Tensor,
    features: torch.Tensor,
    count,
    seed: int,
    scores: torch.Tensor | None = None,
):
    if isinstance(count, str) or count is None or int(count) <= 0 or points.shape[0] <= int(count):
        return points, features
    count = int(count)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if scores is not None:
        probability = scores.detach().cpu().float().flatten().clamp_min(0)
        if probability.numel() == points.shape[0] and probability.sum() > 0:
            probability = probability / probability.sum()
            indices = torch.multinomial(probability, count, replacement=False, generator=generator)
        else:
            indices = torch.randperm(points.shape[0], generator=generator)[:count]
    else:
        indices = torch.randperm(points.shape[0], generator=generator)[:count]
    return points[indices], features[indices]

def load_npz_feature(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Feature file not found: {path}")
    data = np.load(path)
    point_key = next((k for k in ("xyz", "points", "keypts") if k in data), None)
    feature_key = next((k for k in ("feature", "features", "feats") if k in data), None)
    if point_key is None or feature_key is None:
        raise KeyError(
            f"{path} must contain point key xyz/points/keypts and feature key feature/features/feats; "
            f"available keys={list(data.keys())}"
        )
    return as_float_tensor(data[point_key]), as_float_tensor(data[feature_key])

def load_gt_log(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Ground-truth log not found: {path}")
    lines = path.read_text().splitlines()
    output = []
    index = 0
    while index < len(lines):
        header = lines[index].replace("\t", " ").split()
        if len(header) < 2:
            index += 1
            continue
        matrix = np.stack([
            np.fromstring(lines[index + row], dtype=np.float64, sep=" ")
            for row in range(1, 5)
        ], axis=0)
        output.append((int(header[0]), int(header[1]), torch.tensor(matrix, dtype=torch.float32)))
        index += 5
    return output
