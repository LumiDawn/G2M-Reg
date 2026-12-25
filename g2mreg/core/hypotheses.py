

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from .common import rigid_transform_3d
from .graph_consensus import Matcher as SafeMatcher
from ..utils.se3 import transform

def _safe_scalar(value: torch.Tensor, default: float = 0.0) -> float:
    value = value.detach()
    if value.numel() != 1 or not torch.isfinite(value).item():
        return default
    return float(value.item())

def _minmax(vector: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    lo = torch.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0).min()
    hi = torch.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0).max()
    return (vector - lo) / (hi - lo + eps)

class Matcher(SafeMatcher):

    VALID_SELECTOR_MODES = {"baseline", "fs_tcd", "rrf"}

    def __init__(
        self,
        *args,
        proposal_scales: Sequence[float] = (1.0, 0.75, 1.25),
        proposal_k1: Sequence[int] = (30, 24, 40),
        proposal_k2: Sequence[int] = (20, 16, 24),
        proposal_base_seed_budget: int = 0,
        proposal_aux_seed_budget: int = 256,
        proposal_base_anchor_keep: int = 50,
        proposal_shortlist_per_metric: int = 16,
        proposal_shortlist_per_branch: int = 8,
        proposal_shortlist_max: int = 80,
        proposal_selector_mode: str = "rrf",
        proposal_enable_guided_refinement: bool = True,
        proposal_enable_mode_voting: bool = True,
        proposal_enable_guard: bool = True,
        proposal_guard_min_wins: int = 4,
        proposal_refine_iterations: int = 3,
        proposal_verify_source_limit: int = 2048,
        proposal_refine_max_corr: int = 256,
        proposal_graph_corr: int = 96,
        proposal_rrf_constant: float = 20.0,
        proposal_descriptor_weight: float = 0.35,
        proposal_mode_rotation_sigma_deg: float = 5.0,
        proposal_mode_translation_sigma: float = 0.10,
        proposal_return_diagnostics: bool = True,
        **kwargs,
    ):
        kwargs = dict(kwargs)

        for key in (
            "rco_seed_budget", "rco_original_core", "rco_reliability_core",
            "rco_candidate_factor", "rco_diversity_weight",
            "rco_original_prior_weight", "rco_cluster_rotation_deg",
            "rco_cluster_translation", "rco_cluster_keep",
            "rco_cluster_support_weight", "rco_observability_weight",
            "rco_reliability_weight", "rco_residual_weight",
            "rco_enable_clustering", "rco_enable_observability",
            "rco_enable_safe_nms", "rco_return_diagnostics",
        ):
            kwargs.pop(key, None)

        super().__init__(
            *args,
            rco_seed_budget=384,
            rco_original_core=0,
            rco_reliability_core=0,
            rco_candidate_factor=1.0,
            rco_diversity_weight=0.0,
            rco_original_prior_weight=0.0,
            rco_cluster_keep=50,
            rco_observability_weight=0.0,
            rco_reliability_weight=0.0,
            rco_residual_weight=0.0,
            rco_enable_clustering=False,
            rco_enable_observability=False,

            rco_enable_safe_nms=False,
            rco_return_diagnostics=True,
            **kwargs,
        )

        self.proposal_scales = tuple(float(v) for v in proposal_scales)
        self.proposal_k1 = tuple(int(v) for v in proposal_k1)
        self.proposal_k2 = tuple(int(v) for v in proposal_k2)
        if not (
            len(self.proposal_scales)
            == len(self.proposal_k1)
            == len(self.proposal_k2)
        ):
            raise ValueError("proposal_scales, proposal_k1 and proposal_k2 must have equal length.")
        if len(self.proposal_scales) < 1:
            raise ValueError("At least one G2MReg branch is required.")
        if min(self.proposal_scales) <= 0:
            raise ValueError("All G2MReg scales must be positive.")

        self.proposal_base_branch = min(
            range(len(self.proposal_scales)),
            key=lambda index: abs(self.proposal_scales[index] - 1.0),
        )
        if abs(self.proposal_scales[self.proposal_base_branch] - 1.0) > 1e-6:
            raise ValueError("G2MReg branches must include scale 1.0 for baseline anchors.")

        mode = str(proposal_selector_mode).lower()
        if mode not in self.VALID_SELECTOR_MODES:
            raise ValueError(
                f"proposal_selector_mode must be one of {sorted(self.VALID_SELECTOR_MODES)}."
            )
        self.proposal_selector_mode = mode
        self.proposal_base_seed_budget = int(proposal_base_seed_budget)
        self.proposal_aux_seed_budget = int(proposal_aux_seed_budget)
        self.proposal_base_anchor_keep = int(proposal_base_anchor_keep)
        self.proposal_shortlist_per_metric = int(proposal_shortlist_per_metric)
        self.proposal_shortlist_per_branch = int(proposal_shortlist_per_branch)
        self.proposal_shortlist_max = int(proposal_shortlist_max)
        self.proposal_enable_guided_refinement = bool(proposal_enable_guided_refinement)
        self.proposal_enable_mode_voting = bool(proposal_enable_mode_voting)
        self.proposal_enable_guard = bool(proposal_enable_guard)
        self.proposal_guard_min_wins = int(proposal_guard_min_wins)
        self.proposal_refine_iterations = int(proposal_refine_iterations)
        self.proposal_verify_source_limit = int(proposal_verify_source_limit)
        self.proposal_refine_max_corr = int(proposal_refine_max_corr)
        self.proposal_graph_corr = int(proposal_graph_corr)
        self.proposal_rrf_constant = float(proposal_rrf_constant)
        self.proposal_descriptor_weight = float(proposal_descriptor_weight)
        self.proposal_mode_rotation_sigma_deg = float(proposal_mode_rotation_sigma_deg)
        self.proposal_mode_translation_sigma = float(proposal_mode_translation_sigma)
        self.proposal_return_diagnostics = bool(proposal_return_diagnostics)

        if self.proposal_shortlist_max < self.proposal_base_anchor_keep:
            raise ValueError("proposal_shortlist_max must preserve all base anchors.")
        if self.proposal_guard_min_wins < 1:
            raise ValueError("proposal_guard_min_wins must be positive.")

        self.last_hypothesis_pool: Optional[torch.Tensor] = None
        self.last_shortlist_transforms: Optional[torch.Tensor] = None
        self.last_refined_transforms: Optional[torch.Tensor] = None
        self.last_baseline_transform: Optional[torch.Tensor] = None

    def _match_pair_proposal(self, src_keypts, tgt_keypts, src_features, tgt_features):
        device = src_features.device
        n_src = src_features.shape[1]
        n_tgt = tgt_features.shape[1]

        if self.num_node == "all":
            src_sel = np.arange(n_src)
            tgt_sel = np.arange(n_tgt)
        else:
            src_sel = (
                np.random.choice(n_src, self.num_node, replace=False)
                if self.num_node < n_src else np.arange(n_src)
            )
            tgt_sel = (
                np.random.choice(n_tgt, self.num_node, replace=False)
                if self.num_node < n_tgt else np.arange(n_tgt)
            )

        src_desc = src_features[:, src_sel]
        tgt_desc = tgt_features[:, tgt_sel]
        src_keypts = src_keypts[:, src_sel]
        tgt_keypts = tgt_keypts[:, tgt_sel]

        distance = torch.sqrt(
            torch.clamp(2.0 - 2.0 * (src_desc[0] @ tgt_desc[0].T), min=1e-6)
        ).unsqueeze(0)

        forward_target = torch.argmin(distance[0], dim=1)
        reverse_source = torch.argmin(distance[0], dim=0)
        source_ids = torch.arange(forward_target.numel(), device=device)
        mutual = reverse_source[forward_target] == source_ids

        relax_num = min(self.relax_match_num, distance.shape[-1])
        relax_distance, relax_target_indices = torch.topk(
            distance, k=relax_num, dim=-1, largest=False, sorted=True
        )
        gather = relax_target_indices.reshape(1, -1, 1).expand(-1, -1, 3)
        relax_match_points = tgt_keypts.gather(1, gather).view(
            1, -1, relax_num, 3
        )

        src_corr = src_keypts
        tgt_corr = tgt_keypts[:, forward_target]
        return {
            "src_keypts": src_keypts,
            "tgt_keypts": tgt_keypts,
            "relax_points": relax_match_points,
            "relax_distance": relax_distance,
            "relax_target_indices": relax_target_indices,
            "src_corr": src_corr,
            "tgt_corr": tgt_corr,
            "mutual": mutual,
            "target_count": int(tgt_keypts.shape[1]),
        }

    def _generate_branch(
        self,
        cross_dist: torch.Tensor,
        seeds: torch.Tensor,
        src_corr: torch.Tensor,
        tgt_corr: torch.Tensor,
        scale: float,
        requested_k1: int,
        requested_k2: int,
        branch_id: int,
    ) -> Dict[str, torch.Tensor]:
        bs, num_corr = src_corr.shape[:2]
        seed_num = seeds.shape[1]
        threshold = self.d_thre * scale
        k1 = min(int(requested_k1), num_corr)
        k2 = min(int(requested_k2), k1)
        if k2 < 3:
            raise ValueError(f"Branch {branch_id} has k2={k2}; at least 3 required.")

        hard = (cross_dist < threshold).float()
        tight = (cross_dist < threshold / 2.0).float()
        seed_hard = hard.gather(
            1, seeds[:, :, None].expand(-1, -1, num_corr)
        )
        seed_tight = tight.gather(
            1, seeds[:, :, None].expand(-1, -1, num_corr)
        )
        sc2 = torch.matmul(seed_tight, tight) * seed_hard

        first_indices = torch.topk(
            sc2, k=k1, dim=-1, largest=True, sorted=True
        ).indices
        gather = first_indices.reshape(bs, -1, 1).expand(-1, -1, 3)
        src_first = src_corr.gather(1, gather).view(bs, seed_num, k1, 3)
        tgt_first = tgt_corr.gather(1, gather).view(bs, seed_num, k1, 3)

        src_dist = torch.norm(
            src_first[:, :, :, None] - src_first[:, :, None, :], dim=-1
        )
        tgt_dist = torch.norm(
            tgt_first[:, :, :, None] - tgt_first[:, :, None, :], dim=-1
        )
        local_hard = (torch.abs(src_dist - tgt_dist) < threshold).float()
        local_sc2 = torch.matmul(local_hard[:, :, :1], local_hard)
        fine_local = torch.topk(
            local_sc2, k=k2, dim=-1, largest=True, sorted=True
        ).indices.reshape(bs, seed_num, k2)
        fine_gather = fine_local[:, :, :, None].expand(-1, -1, -1, 3)
        src_fine = src_first.gather(2, fine_gather)
        tgt_fine = tgt_first.gather(2, fine_gather)

        src_dist = torch.norm(
            src_fine[:, :, :, None] - src_fine[:, :, None, :], dim=-1
        )
        tgt_dist = torch.norm(
            tgt_fine[:, :, :, None] - tgt_fine[:, :, None, :], dim=-1
        )
        local_soft = torch.clamp(
            1.0 - torch.abs(src_dist - tgt_dist).square() / (threshold ** 2),
            min=0.0,
        ).view(-1, k2, k2)
        diagonal = torch.arange(k2, device=local_soft.device)
        local_soft[:, diagonal, diagonal] = 0

        weights = self.cal_leading_eigenvector(local_soft, method="power")
        weights = weights.view(bs, seed_num, k2)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        transforms = rigid_transform_3d(
            src_fine.reshape(-1, k2, 3),
            tgt_fine.reshape(-1, k2, 3),
            weights.reshape(-1, k2),
        ).view(bs, seed_num, 4, 4)
        finite = torch.isfinite(transforms).flatten(-2).all(dim=-1)
        identity = torch.eye(
            4, dtype=transforms.dtype, device=transforms.device
        )[None, None]
        transforms = torch.where(finite[:, :, None, None], transforms, identity)

        predicted = (
            torch.einsum("bsij,bnj->bsni", transforms[:, :, :3, :3], src_corr)
            + transforms[:, :, None, :3, 3]
        )
        residual = torch.norm(predicted - tgt_corr[:, None], dim=-1)
        return {
            "transforms": transforms,
            "residual": residual,
            "branch_ids": torch.full(
                (seed_num,), branch_id, dtype=torch.long, device=src_corr.device
            ),
            "seed_indices": seeds[0],
        }

    def _generate_pool(self, src_corr, tgt_corr) -> Dict[str, torch.Tensor]:
        if src_corr.shape[0] != 1:
            raise ValueError("G2MReg currently supports batch size 1.")
        if src_corr.shape[1] > self.max_points:
            src_corr = src_corr[:, : self.max_points]
            tgt_corr = tgt_corr[:, : self.max_points]

        num_corr = src_corr.shape[1]
        src_dist = torch.cdist(src_corr, src_corr)
        tgt_dist = torch.cdist(tgt_corr, tgt_corr)
        cross_dist = torch.abs(src_dist - tgt_dist)
        soft = torch.clamp(
            1.0 - cross_dist.square() / (self.d_thre ** 2), min=0.0
        )
        confidence = self.cal_leading_eigenvector(soft, method="power")
        candidate_num = max(1, min(num_corr, int(num_corr * self.ratio)))
        all_seeds = self.pick_seeds(
            src_dist, confidence, R=self.nms_radius, max_num=candidate_num
        )

        outputs = []
        branch_counts = []
        offset = 0
        base_indices = None
        for branch_id, (scale, k1, k2) in enumerate(
            zip(self.proposal_scales, self.proposal_k1, self.proposal_k2)
        ):
            if branch_id == self.proposal_base_branch:
                budget = (
                    all_seeds.shape[1]
                    if self.proposal_base_seed_budget <= 0
                    else min(self.proposal_base_seed_budget, all_seeds.shape[1])
                )
            else:
                budget = min(self.proposal_aux_seed_budget, all_seeds.shape[1])
            branch_seeds = all_seeds[:, :budget]
            output = self._generate_branch(
                cross_dist, branch_seeds, src_corr, tgt_corr,
                scale=scale, requested_k1=k1, requested_k2=k2,
                branch_id=branch_id,
            )
            outputs.append(output)
            branch_counts.append(int(budget))
            if branch_id == self.proposal_base_branch:
                base_indices = torch.arange(
                    offset, offset + budget, device=src_corr.device
                )
            offset += budget

        assert base_indices is not None
        return {
            "transforms": torch.cat([item["transforms"] for item in outputs], dim=1),
            "residual": torch.cat([item["residual"] for item in outputs], dim=1),
            "branch_ids": torch.cat([item["branch_ids"] for item in outputs]),
            "seed_indices": torch.cat([item["seed_indices"] for item in outputs]),
            "base_indices": base_indices,
            "branch_counts": branch_counts,
            "src_corr": src_corr,
            "tgt_corr": tgt_corr,
            "candidate_seed_num": int(all_seeds.shape[1]),
        }

    def _cheap_metrics(self, residual: torch.Tensor) -> Dict[str, torch.Tensor]:
        residual = residual[0]
        threshold = self.inlier_threshold
        count_05 = (residual < threshold * 0.5).float().sum(dim=-1)
        count_10 = (residual < threshold).float().sum(dim=-1)
        count_15 = (residual < threshold * 1.5).float().sum(dim=-1)
        soft = torch.exp(-0.5 * (residual / threshold).square()).sum(dim=-1)
        num_corr = residual.shape[-1]
        trim_num = min(num_corr, max(16, min(128, num_corr // 20)))
        trimmed = torch.topk(
            residual, k=trim_num, dim=-1, largest=False, sorted=False
        ).values.mean(dim=-1)
        return {
            "count_05": count_05,
            "count_10": count_10,
            "count_15": count_15,
            "soft_support": soft,
            "trimmed_quality": -trimmed,
        }

    def _rrf(self, metrics: Dict[str, torch.Tensor]) -> torch.Tensor:
        first = next(iter(metrics.values()))
        total = torch.zeros_like(first, dtype=torch.float32)
        count = first.numel()
        for vector in metrics.values():
            safe = torch.nan_to_num(vector.float(), nan=-torch.inf)
            order = torch.argsort(safe, descending=True)
            ranks = torch.empty(count, dtype=torch.float32, device=vector.device)
            ranks[order] = torch.arange(
                1, count + 1, dtype=torch.float32, device=vector.device
            )
            total += 1.0 / (self.proposal_rrf_constant + ranks)
        return total

    def _source_confidence(self, relax_distance: torch.Tensor, mutual: torch.Tensor):
        first = relax_distance[0, :, 0]
        if relax_distance.shape[-1] > 1:
            second = relax_distance[0, :, 1]
            ratio = (1.0 - first / second.clamp_min(1e-6)).clamp(0.0, 1.0)
        else:
            ratio = torch.ones_like(first)
        return ratio * (0.75 + 0.25 * mutual.float())

    def _conditioned_matches(
        self,
        current: torch.Tensor,
        match: Dict[str, torch.Tensor],
        source_indices: torch.Tensor,
        gate: float,
    ) -> Dict[str, torch.Tensor]:
        src = match["src_keypts"][:, source_indices]
        candidates = match["relax_points"][:, source_indices]
        descriptor = match["relax_distance"][:, source_indices]
        target_indices = match["relax_target_indices"][:, source_indices]

        warped = transform(src, current)
        geometric = torch.norm(warped[:, :, None] - candidates, dim=-1)[0]
        desc = descriptor[0]
        desc_norm = (desc - desc[:, :1]) / (
            desc[:, -1:] - desc[:, :1] + 1e-6
        )
        cost = (geometric / max(gate, 1e-6)).square() + self.proposal_descriptor_weight * desc_norm
        best_cost, best_rank = cost.min(dim=-1)
        row = torch.arange(best_rank.numel(), device=best_rank.device)
        best_geo = geometric[row, best_rank]
        best_desc = desc_norm[row, best_rank]
        best_target_index = target_indices[0, row, best_rank]
        best_target = candidates[0, row, best_rank]
        valid = best_geo < gate

        source_confidence = self._source_confidence(
            match["relax_distance"], match["mutual"]
        )[source_indices]
        weight = (
            torch.exp(-0.5 * (best_geo / max(self.inlier_threshold, 1e-6)).square())
            * torch.exp(-best_desc)
            * source_confidence.clamp_min(0.05)
        )

        if valid.any():
            multiplicity = torch.bincount(
                best_target_index[valid], minlength=match["target_count"]
            ).clamp_min(1)
            weight = weight / multiplicity[best_target_index].float()
        weight = weight * valid.float()

        return {
            "src": src[0],
            "tgt": best_target,
            "residual": best_geo,
            "weight": weight,
            "valid": valid,
            "target_index": best_target_index,
            "source_index": source_indices,
            "best_cost": best_cost,
        }

    def _guided_refine_one(
        self,
        initial: torch.Tensor,
        match: Dict[str, torch.Tensor],
        source_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        current = initial.clone()
        schedule = [1.5, 1.0, 0.75]
        iterations = min(self.proposal_refine_iterations, len(schedule))
        info = None
        for iteration in range(iterations):
            gate = self.inlier_threshold * schedule[iteration]
            info = self._conditioned_matches(current, match, source_indices, gate)
            valid_ids = torch.where(info["valid"] & (info["weight"] > 0))[0]
            if valid_ids.numel() < self.rco_min_refine_inliers:
                break
            if valid_ids.numel() > self.proposal_refine_max_corr:
                valid_ids = valid_ids[
                    torch.topk(
                        info["weight"][valid_ids],
                        k=self.proposal_refine_max_corr,
                    ).indices
                ]
            candidate = rigid_transform_3d(
                info["src"][valid_ids][None],
                info["tgt"][valid_ids][None],
                info["weight"][valid_ids][None],
            )
            if not torch.isfinite(candidate).all():
                break
            current = candidate

        info = self._conditioned_matches(
            current, match, source_indices, self.inlier_threshold * 1.5
        )
        return current, info

    def _mode_support(
        self,
        candidates: torch.Tensor,
        pool: torch.Tensor,
        pool_quality: torch.Tensor,
        pool_branch_ids: torch.Tensor,
    ) -> torch.Tensor:
        if not self.proposal_enable_mode_voting:
            return torch.zeros(candidates.shape[1], device=candidates.device)
        candidate_rot = candidates[0, :, :3, :3]
        pool_rot = pool[0, :, :3, :3]

        relative = torch.matmul(
            candidate_rot[:, None].transpose(-1, -2), pool_rot[None]
        )
        trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
        rotation_distance = torch.acos(
            ((trace - 1.0) / 2.0).clamp(-1.0, 1.0)
        ) * (180.0 / math.pi)
        translation_distance = torch.cdist(
            candidates[0, :, :3, 3], pool[0, :, :3, 3]
        )
        kernel = torch.exp(
            -0.5 * (rotation_distance / self.proposal_mode_rotation_sigma_deg).square()
            -0.5 * (translation_distance / self.proposal_mode_translation_sigma).square()
        )
        quality = _minmax(pool_quality).clamp_min(0.05)
        branch_scores = []
        for branch in torch.unique(pool_branch_ids).tolist():
            mask = pool_branch_ids == int(branch)
            if mask.any():
                branch_scores.append((kernel[:, mask] * quality[mask]).amax(dim=1))
        return torch.stack(branch_scores, dim=1).mean(dim=1)

    def _guarded_choice(self, metrics: Dict[str, torch.Tensor], rrf: torch.Tensor) -> Tuple[int, int, int]:
        winner = int(torch.argmax(rrf).item())
        baseline = 0
        if winner == baseline or not self.proposal_enable_guard:
            return winner, winner, len(metrics)
        wins = 0
        for vector in metrics.values():
            if vector[winner] > vector[baseline] + 1e-8:
                wins += 1
        selected = winner if wins >= self.proposal_guard_min_wins else baseline
        return selected, winner, wins
