
from __future__ import annotations

from typing import Dict, List

import torch

from .common import rigid_transform_3d
from .graph_base import Matcher as BaseMatcher
from ..utils.se3 import transform

def _minmax_rows(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    lo = x.amin(dim=-1, keepdim=True)
    hi = x.amax(dim=-1, keepdim=True)
    return (x - lo) / (hi - lo + eps)

def _safe_float(value: torch.Tensor, default: float = 0.0) -> float:
    value = value.detach()
    if value.numel() != 1 or not torch.isfinite(value).item():
        return default
    return float(value.item())

class Matcher(BaseMatcher):

    def __init__(
        self,
        *args,
        rco_seed_budget: int = 384,
        rco_original_core: int = 192,
        rco_reliability_core: int = 128,
        rco_candidate_factor: float = 2.0,
        rco_diversity_weight: float = 0.40,
        rco_original_prior_weight: float = 0.10,
        rco_cluster_rotation_deg: float = 5.0,
        rco_cluster_translation: float = 0.10,
        rco_cluster_keep: int = 24,
        rco_cluster_support_weight: float = 0.12,
        rco_observability_weight: float = 0.15,
        rco_reliability_weight: float = 0.20,
        rco_residual_weight: float = 0.15,
        rco_selector_top_degree: int = 10,
        rco_min_refine_inliers: int = 3,
        rco_enable_clustering: bool = True,
        rco_enable_observability: bool = True,
        rco_enable_safe_nms: bool = True,
        rco_return_diagnostics: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if rco_seed_budget < 3:
            raise ValueError("rco_seed_budget must be at least 3.")
        if rco_original_core < 0 or rco_reliability_core < 0:
            raise ValueError("RCO core sizes must be non-negative.")
        if rco_candidate_factor < 1.0:
            raise ValueError("rco_candidate_factor must be >= 1.")
        if rco_cluster_keep < 1:
            raise ValueError("rco_cluster_keep must be positive.")

        self.rco_seed_budget = int(rco_seed_budget)
        self.rco_original_core = int(rco_original_core)
        self.rco_reliability_core = int(rco_reliability_core)
        self.rco_candidate_factor = float(rco_candidate_factor)
        self.rco_diversity_weight = float(rco_diversity_weight)
        self.rco_original_prior_weight = float(rco_original_prior_weight)
        self.rco_cluster_rotation_deg = float(rco_cluster_rotation_deg)
        self.rco_cluster_translation = float(rco_cluster_translation)
        self.rco_cluster_keep = int(rco_cluster_keep)
        self.rco_cluster_support_weight = float(rco_cluster_support_weight)
        self.rco_observability_weight = float(rco_observability_weight)
        self.rco_reliability_weight = float(rco_reliability_weight)
        self.rco_residual_weight = float(rco_residual_weight)
        self.rco_selector_top_degree = int(rco_selector_top_degree)
        self.rco_min_refine_inliers = int(rco_min_refine_inliers)
        self.rco_enable_clustering = bool(rco_enable_clustering)
        self.rco_enable_observability = bool(rco_enable_observability)
        self.rco_enable_safe_nms = bool(rco_enable_safe_nms)
        self.rco_return_diagnostics = bool(rco_return_diagnostics)

        self.last_diagnostics: Dict[str, object] = {}

    def post_refinement(
        self,
        initial_trans,
        src_keypts,
        tgt_keypts,
        it_num,
        weights=None,
    ):
        del weights
        assert initial_trans.shape[0] == 1

        current = initial_trans.clone()
        if not torch.isfinite(current).all():
            current = torch.eye(
                4,
                dtype=src_keypts.dtype,
                device=src_keypts.device,
            )[None]

        threshold = 0.10 if self.inlier_threshold == 0.10 else 1.2
        previous_inlier_num = -1

        for _ in range(it_num):
            warped = transform(src_keypts, current)
            distances = torch.norm(warped - tgt_keypts, dim=-1)
            inliers = (distances < threshold)[0]
            inlier_num = int(inliers.sum().item())

            if inlier_num < self.rco_min_refine_inliers:
                break
            if inlier_num == previous_inlier_num:
                break
            previous_inlier_num = inlier_num

            robust_weights = 1.0 / (
                1.0 + (distances[:, inliers] / threshold).square()
            )
            candidate = rigid_transform_3d(
                A=src_keypts[:, inliers, :],
                B=tgt_keypts[:, inliers, :],
                weights=robust_weights,
            )

            if not torch.isfinite(candidate).all():
                break
            current = candidate

        return current

    def pick_seeds(self, dists, scores, R, max_num):
        if not self.rco_enable_safe_nms:
            return super().pick_seeds(dists, scores, R, max_num)

        if scores.shape[0] != 1:
            raise ValueError("RCO currently follows SC2-PCR's batch-size-1 path.")

        max_num = max(1, min(int(max_num), scores.shape[1]))
        score_relation = scores.T >= scores
        score_relation = score_relation.bool() | (dists[0] >= R).bool()
        is_local_max = score_relation.all(dim=-1)

        local_indices = torch.where(is_local_max)[0]
        local_scores = scores[0, local_indices]
        local_order = local_indices[
            torch.argsort(local_scores, descending=True)
        ]

        raw_order = torch.argsort(scores[0], descending=True)
        chosen = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
        output: List[torch.Tensor] = []

        for index in local_order:
            idx = int(index.item())
            if not chosen[idx]:
                output.append(index)
                chosen[idx] = True
                if len(output) == max_num:
                    break

        if len(output) < max_num:
            for index in raw_order:
                idx = int(index.item())
                if not chosen[idx]:
                    output.append(index)
                    chosen[idx] = True
                    if len(output) == max_num:
                        break

        return torch.stack(output, dim=0)[None].detach()
