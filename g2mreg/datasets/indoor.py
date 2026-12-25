from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch

from .base import RegistrationSample
from .helpers import (
    deterministic_subsample,
    integrate_transform,
    load_gt_log,
    load_npz_feature,
    normalize_features,
    resolve_path,
)

SCENES = [
    "7-scenes-redkitchen",
    "sun3d-home_at-home_at_scan1_2013_jan_1",
    "sun3d-home_md-home_md_scan9_2012_sep_30",
    "sun3d-hotel_uc-scan3",
    "sun3d-hotel_umd-maryland_hotel1",
    "sun3d-hotel_umd-maryland_hotel3",
    "sun3d-mit_76_studyroom-76-1studyroom2",
    "sun3d-mit_lab_hj-lab_hj_tea_nov_2_2012_scan1_erika",
]

class FragmentFeatureMixin:
    def _feature_path(self, scene: str, fragment_id: str) -> Path:
        suffix = self.feature_suffix or self.descriptor
        return self.root / "fragments" / scene / f"cloud_bin_{fragment_id}_{suffix}.npz"

    def _load_fragment(self, scene: str, fragment_id: str):
        points, features = load_npz_feature(self._feature_path(scene, fragment_id))
        if self.normalize_descriptor:
            features = normalize_features(features)
        points, features = deterministic_subsample(
            points, features, self.num_node,
            seed=self.seed + int(fragment_id) * 1009,
        )
        return points, features

class ThreeDMatchDataset(FragmentFeatureMixin):
    def __init__(self, config: Dict, project_root: Path):
        self.root = resolve_path(config["root"], project_root)
        self.descriptor = str(config.get("descriptor", "fcgf")).lower()
        self.feature_suffix = config.get("feature_suffix", self.descriptor)
        self.normalize_descriptor = bool(config.get(
            "normalize_features", self.descriptor == "fpfh"
        ))
        self.num_node = config.get("num_node", "all")
        self.seed = int(config.get("seed", 51))
        scenes = config.get("scenes", SCENES)
        self.pairs = []
        for scene in scenes:
            gt_path = self.root / "gt_result" / f"{scene}-evaluation" / "gt.log"
            for src_id, tgt_id, target_to_source in load_gt_log(gt_path):
                self.pairs.append({
                    "scene": scene,
                    "src_id": str(src_id),
                    "tgt_id": str(tgt_id),
                    "transform": torch.linalg.inv(target_to_source),
                })

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index: int) -> RegistrationSample:
        pair = self.pairs[index]
        src_points, src_features = self._load_fragment(pair["scene"], pair["src_id"])
        tgt_points, tgt_features = self._load_fragment(pair["scene"], pair["tgt_id"])
        sample = RegistrationSample(
            src_points, tgt_points, src_features, tgt_features,
            pair["transform"].clone(),
            pair_id=f'{pair["scene"]}/{pair["src_id"]}_{pair["tgt_id"]}',
            scene=pair["scene"],
            metadata={"src_id": pair["src_id"], "tgt_id": pair["tgt_id"]},
        )
        sample.validate()
        return sample

class ThreeDLoMatchDataset(FragmentFeatureMixin):
    def __init__(self, config: Dict, project_root: Path):
        self.root = resolve_path(config["root"], project_root)
        self.descriptor = str(config.get("descriptor", "fcgf")).lower()
        self.feature_suffix = config.get("feature_suffix", self.descriptor)
        self.normalize_descriptor = bool(config.get(
            "normalize_features", self.descriptor == "fpfh"
        ))
        self.num_node = config.get("num_node", 5000)
        self.seed = int(config.get("seed", 51))
        metadata = resolve_path(config.get(
            "metadata", self.root / "metadata/3DLoMatch.json"
        ), project_root)
        with metadata.open(encoding="utf-8") as file:
            self.infos = json.load(file)

    def __len__(self):
        return len(self.infos["rot"])

    def __getitem__(self, index: int) -> RegistrationSample:
        scene = self.infos["src"][index].split("/")[1]
        src_id = Path(self.infos["src"][index]).stem.split("_")[-1]
        tgt_id = Path(self.infos["tgt"][index]).stem.split("_")[-1]
        src_points, src_features = self._load_fragment(scene, src_id)
        tgt_points, tgt_features = self._load_fragment(scene, tgt_id)
        transform = integrate_transform(
            self.infos["rot"][index], self.infos["trans"][index]
        )
        sample = RegistrationSample(
            src_points, tgt_points, src_features, tgt_features, transform,
            pair_id=f"{index:04d}_{scene}/{src_id}_{tgt_id}",
            scene=scene,
            metadata={
                "index": index,
                "src_id": src_id,
                "tgt_id": tgt_id,
                "overlap": float(self.infos.get("overlap", [float("nan")]*len(self))[index]),
            },
        )
        sample.validate()
        return sample
