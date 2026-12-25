
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch

from .common import rigid_transform_3d
from .hypotheses import _safe_scalar
from .surface import Matcher as SurfaceMatcher
from .surface import _harmonic, _rank_percentile
from ..utils.se3 import transform

_EPS = 1e-8

def _batch_harmonic(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 2.0 * a * b / (a + b + _EPS)

def _rotation_distance_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    relative = torch.matmul(a.transpose(-1, -2), b)
    trace = relative[..., 0, 0] + relative[..., 1, 1] + relative[..., 2, 2]
    cosine = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.acos(cosine) * (180.0 / math.pi)

class Matcher(SurfaceMatcher):

    VALID_FINAL_REFINEMENT = {"legacy", "none", "surface_aware"}

    def __init__(
        self,
        *args,
        verification_batch_guided_refinement: bool = True,
        verification_batch_coarse_geometry: bool = True,
        verification_shared_geometry_pyramid: bool = True,
        verification_geometry_batch_size: int = 96,
        verification_use_overlap_coherence: bool = True,
        verification_coherence_knn: int = 8,
        verification_coherence_fraction: float = 0.20,
        verification_structure_group_weight: float = 0.75,
        verification_use_observability: bool = True,
        verification_observability_corr: int = 96,
        verification_enable_surface_polish: bool = True,
        verification_polish_keep: int = 6,
        verification_polish_iterations: int = 2,
        verification_polish_max_corr: int = 192,
        verification_polish_min_corr: int = 12,
        verification_polish_max_rotation_deg: float = 6.0,
        verification_polish_max_translation: float = 0.15,
        verification_final_refinement: str = "surface_aware",
        verification_final_min_manifold_ratio: float = 0.995,
        verification_final_min_topology_ratio: float = 0.98,
        verification_final_min_coherence_ratio: float = 0.98,
        verification_adaptive_detail: bool = False,
        verification_detail_min: int = 20,
        verification_detail_agree_rank: int = 3,
        verification_return_timings: bool = True,
        **kwargs,
    ):

        kwargs = dict(kwargs)
        kwargs.setdefault("surface_mode", "fused")
        super().__init__(*args, **kwargs)

        final_mode = str(verification_final_refinement).lower()
        if final_mode not in self.VALID_FINAL_REFINEMENT:
            raise ValueError(
                "verification_final_refinement must be one of "
                f"{sorted(self.VALID_FINAL_REFINEMENT)}, got {final_mode!r}."
            )

        self.verification_batch_guided_refinement = bool(
            verification_batch_guided_refinement
        )
        self.verification_batch_coarse_geometry = bool(verification_batch_coarse_geometry)
        self.verification_shared_geometry_pyramid = bool(
            verification_shared_geometry_pyramid
        )
        self.verification_geometry_batch_size = max(1, int(verification_geometry_batch_size))
        self.verification_use_overlap_coherence = bool(verification_use_overlap_coherence)
        self.verification_coherence_knn = max(2, int(verification_coherence_knn))
        self.verification_coherence_fraction = float(verification_coherence_fraction)
        self.verification_structure_group_weight = float(verification_structure_group_weight)
        self.verification_use_observability = bool(verification_use_observability)
        self.verification_observability_corr = max(8, int(verification_observability_corr))
        self.verification_enable_surface_polish = bool(verification_enable_surface_polish)
        self.verification_polish_keep = max(0, int(verification_polish_keep))
        self.verification_polish_iterations = max(1, int(verification_polish_iterations))
        self.verification_polish_max_corr = max(6, int(verification_polish_max_corr))
        self.verification_polish_min_corr = max(3, int(verification_polish_min_corr))
        self.verification_polish_max_rotation_deg = float(
            verification_polish_max_rotation_deg
        )
        self.verification_polish_max_translation = float(
            verification_polish_max_translation
        )
        self.verification_final_refinement = final_mode
        self.verification_final_min_manifold_ratio = float(
            verification_final_min_manifold_ratio
        )
        self.verification_final_min_topology_ratio = float(
            verification_final_min_topology_ratio
        )
        self.verification_final_min_coherence_ratio = float(
            verification_final_min_coherence_ratio
        )
        self.verification_adaptive_detail = bool(verification_adaptive_detail)
        self.verification_detail_min = max(4, int(verification_detail_min))
        self.verification_detail_agree_rank = max(1, int(verification_detail_agree_rank))
        self.verification_return_timings = bool(verification_return_timings)

        if not 0.05 <= self.verification_coherence_fraction <= 0.50:
            raise ValueError("verification_coherence_fraction must be in [0.05, 0.50].")
        if self.verification_detail_min > self.surface_detail_max:
            raise ValueError("verification_detail_min cannot exceed surface_detail_max.")

        self.last_verification_polished: Optional[torch.Tensor] = None
        self.last_candidate_scores: Dict[str, torch.Tensor] = {}

        self.last_detail_candidates: Optional[torch.Tensor] = None
        self.last_detail_correspondence_score: Optional[torch.Tensor] = None
        self.last_detail_geometry_metrics: Dict[str, torch.Tensor] = {}
        self.last_detail_detail_indices: Optional[torch.Tensor] = None
        self.last_detail_geometry_state: Optional[Dict[str, object]] = None

    @staticmethod
    def _slice_geometry(
        geometry: Dict[str, torch.Tensor], indices: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        return {
            name: value[indices]
            for name, value in geometry.items()
            if torch.is_tensor(value) and value.shape[0] == geometry["points"].shape[0]
        }

    def _attach_graph(self, geometry: Dict[str, torch.Tensor]) -> None:
        points = geometry["points"]
        count = int(points.shape[0])
        k = min(self.verification_coherence_knn, max(count - 1, 1))
        distance = torch.cdist(points[None], points[None])[0]
        geometry["graph_indices"] = torch.topk(
            distance,
            k=min(k + 1, count),
            dim=1,
            largest=False,
            sorted=True,
        ).indices[:, 1:]

    def _prepare_geometry_state(
        self, match: Dict[str, torch.Tensor]
    ) -> Dict[str, object]:
        if not self.verification_shared_geometry_pyramid:
            state = super()._prepare_geometry_state(match)
            self._attach_graph(state["coarse"]["src"])
            self._attach_graph(state["coarse"]["tgt"])
            self._attach_graph(state["detail"]["src"])
            self._attach_graph(state["detail"]["tgt"])
            return state
        src_full = match["src_keypts"][0]
        tgt_full = match["tgt_keypts"][0]

        src_detail_index = self._farthest_point_indices(
            src_full, self.surface_detail_points
        )
        tgt_detail_index = self._farthest_point_indices(
            tgt_full, self.surface_detail_points
        )
        src_detail = self._local_manifold_signature(src_full[src_detail_index])
        tgt_detail = self._local_manifold_signature(tgt_full[tgt_detail_index])
        self._attach_graph(src_detail)
        self._attach_graph(tgt_detail)

        src_coarse_index = self._farthest_point_indices(
            src_detail["points"], self.surface_coarse_points
        )
        tgt_coarse_index = self._farthest_point_indices(
            tgt_detail["points"], self.surface_coarse_points
        )
        src_coarse = self._slice_geometry(src_detail, src_coarse_index)
        tgt_coarse = self._slice_geometry(tgt_detail, tgt_coarse_index)
        self._attach_graph(src_coarse)
        self._attach_graph(tgt_coarse)

        return {
            "coarse": {"src": src_coarse, "tgt": tgt_coarse},
            "detail": {"src": src_detail, "tgt": tgt_detail},
        }

    def _conditioned_matches_batch(
        self,
        current: torch.Tensor,
        match: Dict[str, torch.Tensor],
        source_indices: torch.Tensor,
        gate: float,
    ) -> Dict[str, torch.Tensor]:
        src = match["src_keypts"][0, source_indices]
        relaxed = match["relax_points"][0, source_indices]
        descriptor = match["relax_distance"][0, source_indices]
        relaxed_target_ids = match["relax_target_indices"][0, source_indices]

        rotation = current[:, :3, :3]
        translation = current[:, :3, 3]
        warped = torch.einsum("cij,nj->cni", rotation, src) + translation[:, None]
        geometric = torch.norm(
            warped[:, :, None] - relaxed[None], dim=-1
        )

        desc_norm = (descriptor - descriptor[:, :1]) / (
            descriptor[:, -1:] - descriptor[:, :1] + 1e-6
        )
        cost = (
            geometric / max(float(gate), 1e-6)
        ).square() + self.proposal_descriptor_weight * desc_norm[None]
        best_cost, best_rank = cost.min(dim=-1)

        candidate_count, source_count = best_rank.shape
        relaxed_expanded = relaxed[None].expand(candidate_count, -1, -1, -1)
        best_target = torch.gather(
            relaxed_expanded,
            2,
            best_rank[:, :, None, None].expand(-1, -1, 1, 3),
        ).squeeze(2)
        target_ids = relaxed_target_ids[None].expand(candidate_count, -1, -1)
        best_target_id = torch.gather(
            target_ids, 2, best_rank[:, :, None]
        ).squeeze(2)
        best_geo = torch.gather(
            geometric, 2, best_rank[:, :, None]
        ).squeeze(2)
        best_desc = torch.gather(
            desc_norm[None].expand(candidate_count, -1, -1),
            2,
            best_rank[:, :, None],
        ).squeeze(2)
        valid = best_geo < gate

        source_confidence = self._source_confidence(
            match["relax_distance"], match["mutual"]
        )[source_indices]
        weight = (
            torch.exp(
                -0.5
                * (
                    best_geo / max(float(self.inlier_threshold), 1e-6)
                ).square()
            )
            * torch.exp(-best_desc)
            * source_confidence[None].clamp_min(0.05)
        )

        multiplicity = torch.zeros(
            candidate_count,
            int(match["target_count"]),
            dtype=weight.dtype,
            device=weight.device,
        )
        multiplicity.scatter_add_(
            1,
            best_target_id,
            valid.float(),
        )
        multiplicity = multiplicity.clamp_min(1.0)
        chosen_multiplicity = torch.gather(
            multiplicity, 1, best_target_id
        )
        weight = weight / chosen_multiplicity
        weight = weight * valid.float()

        return {
            "src": src,
            "tgt": best_target,
            "residual": best_geo,
            "weight": weight,
            "valid": valid,
            "target_index": best_target_id,
            "source_index": source_indices,
            "best_cost": best_cost,
        }

    def _guided_refine_batch(
        self,
        initial: torch.Tensor,
        match: Dict[str, torch.Tensor],
        source_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
        current = initial[0].clone()
        schedule = [1.5, 1.0, 0.75]
        iterations = min(self.proposal_refine_iterations, len(schedule))

        for iteration in range(iterations):
            gate = self.inlier_threshold * schedule[iteration]
            info = self._conditioned_matches_batch(
                current, match, source_indices, gate
            )
            weights = info["weight"]
            valid_count = (weights > 0).sum(dim=1)

            if weights.shape[1] > self.proposal_refine_max_corr:
                top_indices = torch.topk(
                    weights,
                    k=self.proposal_refine_max_corr,
                    dim=1,
                ).indices
                keep_mask = torch.zeros_like(weights)
                keep_mask.scatter_(1, top_indices, 1.0)
                weights = weights * keep_mask

            source_batch = info["src"][None].expand(
                current.shape[0], -1, -1
            )
            try:
                candidate = rigid_transform_3d(
                    source_batch,
                    info["tgt"],
                    weights,
                )
            except Exception:

                candidate_rows = []
                for row in range(current.shape[0]):
                    candidate_rows.append(
                        rigid_transform_3d(
                            source_batch[row : row + 1],
                            info["tgt"][row : row + 1],
                            weights[row : row + 1],
                        )[0]
                    )
                candidate = torch.stack(candidate_rows, dim=0)

            if candidate.dim() == 4 and candidate.shape[0] == 1:
                candidate = candidate[0]
            usable = (
                valid_count >= self.rco_min_refine_inliers
            ) & torch.isfinite(candidate).all(dim=-1).all(dim=-1)
            current = torch.where(
                usable[:, None, None], candidate, current
            )

        final = self._conditioned_matches_batch(
            current,
            match,
            source_indices,
            self.inlier_threshold * 1.5,
        )
        infos: List[Dict[str, torch.Tensor]] = []
        for row in range(current.shape[0]):
            infos.append(
                {
                    "src": final["src"],
                    "tgt": final["tgt"][row],
                    "residual": final["residual"][row],
                    "weight": final["weight"][row],
                    "valid": final["valid"][row],
                    "target_index": final["target_index"][row],
                    "source_index": source_indices,
                    "best_cost": final["best_cost"][row],
                }
            )
        return current[None], infos

    @staticmethod
    def _batch_top_fraction_curve(evidence: torch.Tensor) -> torch.Tensor:
        count = int(evidence.shape[1])
        output = torch.zeros(
            evidence.shape[0], device=evidence.device, dtype=evidence.dtype
        )
        for fraction, weight in ((0.10, 0.40), (0.20, 0.35), (0.30, 0.25)):
            keep = min(count, max(4, int(math.ceil(count * fraction))))
            output = output + weight * torch.topk(
                evidence, k=keep, dim=1
            ).values.mean(dim=1)
        return output

    @staticmethod
    def _gather_batched_points(
        points: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        if points.dim() == 2:
            return points[indices]
        batch = torch.arange(
            points.shape[0], device=points.device
        )[:, None, None]
        return points[batch, indices]

    def _batch_nearest_direction(
        self,
        distance: torch.Tensor,
        source_points: torch.Tensor,
        target_points: torch.Tensor,
        source_signature: torch.Tensor,
        target_signature: torch.Tensor,
        source_normal: torch.Tensor,
        target_normal: torch.Tensor,
        source_saliency: torch.Tensor,
        target_saliency: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        nearest_distance, nearest_index = distance.min(dim=2)
        batch_count, source_count = nearest_index.shape

        target_point = self._gather_batched_points(
            target_points, nearest_index[:, :, None]
        ).squeeze(2)
        target_n = self._gather_batched_points(
            target_normal, nearest_index[:, :, None]
        ).squeeze(2)
        target_sig = target_signature[nearest_index]
        target_sal = target_saliency[nearest_index]

        if source_points.dim() == 2:
            source_points_batch = source_points[None].expand(batch_count, -1, -1)
        else:
            source_points_batch = source_points
        if source_normal.dim() == 2:
            source_normal_batch = source_normal[None].expand(batch_count, -1, -1)
        else:
            source_normal_batch = source_normal

        signature_residual = torch.mean(
            torch.abs(source_signature[None] - target_sig), dim=-1
        )
        displacement = source_points_batch - target_point
        point_plane = torch.abs(
            torch.sum(displacement * target_n, dim=-1)
        )
        normal_cosine = torch.abs(
            torch.sum(source_normal_batch * target_n, dim=-1)
        ).clamp(0.0, 1.0)

        reverse_best = distance.argmin(dim=1)
        reciprocal_source = torch.gather(
            reverse_best, 1, nearest_index
        )
        row = torch.arange(source_count, device=distance.device)[None]
        reciprocal = reciprocal_source == row

        multiplicity = torch.zeros(
            batch_count,
            int(target_signature.shape[0]),
            dtype=distance.dtype,
            device=distance.device,
        )
        multiplicity.scatter_add_(
            1, nearest_index, torch.ones_like(nearest_distance)
        )
        uniqueness = torch.gather(
            multiplicity.clamp_min(1.0), 1, nearest_index
        ).rsqrt()

        likelihood = torch.exp(
            -0.5 * (nearest_distance / self.surface_distance_sigma).square()
            -0.5 * (point_plane / self.surface_point_plane_sigma).square()
        )
        if self.surface_use_normals:
            likelihood = likelihood * torch.exp(
                -(1.0 - normal_cosine) / self.surface_normal_sigma
            )
        if self.surface_use_signatures:
            likelihood = likelihood * torch.exp(
                -signature_residual / self.surface_signature_sigma
            )
        if self.surface_use_saliency:
            saliency = torch.sqrt(source_saliency[None] * target_sal)
        else:
            saliency = torch.ones_like(likelihood)
        evidence = (
            likelihood
            * uniqueness
            * (0.55 + 0.45 * reciprocal.float())
            * saliency
        )
        return {
            "distance": nearest_distance,
            "index": nearest_index,
            "point_plane": point_plane,
            "normal_cosine": normal_cosine,
            "signature": signature_residual,
            "reciprocal": reciprocal.float(),
            "uniqueness": uniqueness,
            "evidence": evidence,
        }

    def _evaluate_coarse_candidates_batch(
        self,
        candidates: torch.Tensor,
        state: Dict[str, object],
    ) -> Dict[str, torch.Tensor]:
        src = state["coarse"]["src"]
        tgt = state["coarse"]["tgt"]
        outputs: Dict[str, List[torch.Tensor]] = {}
        candidate_count = int(candidates.shape[1])

        for start in range(0, candidate_count, self.verification_geometry_batch_size):
            end = min(candidate_count, start + self.verification_geometry_batch_size)
            batch = candidates[0, start:end]
            rotation = batch[:, :3, :3]
            translation = batch[:, :3, 3]
            warped = torch.einsum(
                "bij,nj->bni", rotation, src["points"]
            ) + translation[:, None]
            warped_normal = torch.einsum(
                "bij,nj->bni", rotation, src["normal"]
            )
            target_points = tgt["points"][None].expand(end - start, -1, -1)
            target_normal = tgt["normal"][None].expand(end - start, -1, -1)
            distance = torch.cdist(warped, target_points)

            forward = self._batch_nearest_direction(
                distance,
                warped,
                target_points,
                src["signature"],
                tgt["signature"],
                warped_normal,
                target_normal,
                src["saliency"],
                tgt["saliency"],
            )
            reverse = self._batch_nearest_direction(
                distance.transpose(1, 2),
                target_points,
                warped,
                tgt["signature"],
                src["signature"],
                target_normal,
                warped_normal,
                tgt["saliency"],
                src["saliency"],
            )

            curve = _batch_harmonic(
                self._batch_top_fraction_curve(forward["evidence"]),
                self._batch_top_fraction_curve(reverse["evidence"]),
            )
            reciprocal = 0.5 * (
                forward["reciprocal"].mean(dim=1)
                + reverse["reciprocal"].mean(dim=1)
            )
            normal = 0.5 * (
                forward["normal_cosine"].mean(dim=1)
                + reverse["normal_cosine"].mean(dim=1)
            )
            shape = 0.5 * (
                torch.exp(-forward["signature"].mean(dim=1))
                + torch.exp(-reverse["signature"].mean(dim=1))
            )
            point_plane = 0.5 * (
                torch.exp(
                    -forward["point_plane"].mean(dim=1)
                    / self.surface_point_plane_sigma
                )
                + torch.exp(
                    -reverse["point_plane"].mean(dim=1)
                    / self.surface_point_plane_sigma
                )
            )
            strict = 0.5 * (
                (forward["distance"] < self.inlier_threshold * 0.5)
                .float()
                .mean(dim=1)
                + (reverse["distance"] < self.inlier_threshold * 0.5)
                .float()
                .mean(dim=1)
            )
            unique = 0.5 * (
                forward["uniqueness"].mean(dim=1)
                + reverse["uniqueness"].mean(dim=1)
            )
            evidence = torch.exp(
                torch.stack(
                    [
                        torch.log(curve.clamp_min(1e-6)),
                        torch.log((0.25 + 0.75 * reciprocal).clamp_min(1e-6)),
                        torch.log((0.25 + 0.75 * shape).clamp_min(1e-6)),
                        torch.log((0.25 + 0.75 * normal).clamp_min(1e-6)),
                        torch.log((0.25 + 0.75 * point_plane).clamp_min(1e-6)),
                    ],
                    dim=1,
                ).mean(dim=1)
            )
            chunk = {
                "coarse_evidence": evidence,
                "coarse_surface": curve,
                "coarse_reciprocal": reciprocal,
                "coarse_normal": normal,
                "coarse_shape": shape,
                "coarse_point_plane": point_plane,
                "coarse_strict": strict,
                "coarse_unique": unique,
            }
            for name, value in chunk.items():
                outputs.setdefault(name, []).append(value)

        return {name: torch.cat(parts, dim=0) for name, parts in outputs.items()}

    def _overlap_coherence_score(
        self,
        likelihood: torch.Tensor,
        valid: torch.Tensor,
        graph_indices: torch.Tensor,
    ) -> torch.Tensor:
        if not self.verification_use_overlap_coherence:
            return torch.tensor(1.0, device=likelihood.device)
        count = int(likelihood.numel())
        keep = min(
            count,
            max(6, int(math.ceil(count * self.verification_coherence_fraction))),
        )
        masked = likelihood.masked_fill(~valid, -1.0)
        selected = torch.topk(masked, k=keep).indices
        mask = torch.zeros_like(likelihood, dtype=torch.bool)
        mask[selected] = True
        mask = mask & valid
        if int(mask.sum().item()) < 4:
            return torch.tensor(0.0, device=likelihood.device)

        neighbor_mask = mask[graph_indices]
        retention = (
            mask.float() * neighbor_mask.float().mean(dim=1)
        ).sum() / mask.float().sum().clamp_min(1.0)

        normalized = likelihood / likelihood.max().clamp_min(1e-6)
        neighbor_value = normalized[graph_indices]
        variation = torch.abs(normalized[:, None] - neighbor_value)
        scale = torch.maximum(normalized[:, None], neighbor_value)
        smoothness = 1.0 - variation.mean() / scale.mean().clamp_min(1e-6)
        return (0.65 * retention + 0.35 * smoothness.clamp(0.0, 1.0)).clamp(
            0.0, 1.0
        )

    def _observability_score(
        self,
        source_points: torch.Tensor,
        target_normals: torch.Tensor,
        direction: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.verification_use_observability:
            one = torch.tensor(1.0, device=source_points.device)
            return one, one
        valid = torch.where(direction["valid"])[0]
        if valid.numel() < 8:
            zero = torch.tensor(0.0, device=source_points.device)
            return zero, zero
        keep = min(self.verification_observability_corr, int(valid.numel()))
        valid = valid[
            torch.topk(direction["likelihood"][valid], k=keep).indices
        ]
        point = source_points[valid]
        normal = target_normals[direction["best_index"][valid]]
        weight = direction["likelihood"][valid].clamp_min(1e-8)
        weight = weight / weight.sum().clamp_min(1e-8)

        center = (weight[:, None] * point).sum(dim=0, keepdim=True)
        centered = point - center
        scale = torch.sqrt(
            (weight[:, None] * centered.square()).sum()
        ).clamp_min(1e-4)
        normalized_point = centered / scale
        jacobian = torch.cat(
            [torch.cross(normalized_point, normal, dim=-1), normal], dim=-1
        )
        information = torch.einsum(
            "ni,n,nj->ij", jacobian, weight, jacobian
        )
        information = information / torch.trace(information).clamp_min(1e-8)
        eigen = torch.linalg.eigvalsh(information).clamp_min(1e-8)
        observability = (
            6.0 * torch.exp(torch.log(eigen).mean())
        ).clamp(0.0, 1.0)

        normal_moment = torch.einsum(
            "ni,n,nj->ij", normal, weight, normal
        )
        normal_eigen = torch.linalg.eigvalsh(normal_moment).clamp_min(0.0)
        normal_span = (
            (1.0 - normal_eigen[-1]) / (2.0 / 3.0)
        ).clamp(0.0, 1.0)
        return observability, normal_span

    def _detail_pose_metrics(
        self,
        candidate: torch.Tensor,
        level: Dict[str, Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        src = level["src"]
        tgt = level["tgt"]
        rotation = candidate[:3, :3]
        translation = candidate[:3, 3]
        warped = src["points"] @ rotation.T + translation
        warped_normal = src["normal"] @ rotation.T
        distance = torch.cdist(warped[None], tgt["points"][None])[0]

        forward = self._attention_direction(
            distance,
            warped,
            tgt["points"],
            src["signature"],
            tgt["signature"],
            warped_normal,
            tgt["normal"],
            src["saliency"],
            tgt["saliency"],
        )
        reverse = self._attention_direction(
            distance.T,
            tgt["points"],
            warped,
            tgt["signature"],
            src["signature"],
            tgt["normal"],
            warped_normal,
            tgt["saliency"],
            src["saliency"],
        )

        surface = _harmonic(
            self._top_fraction_curve(forward["likelihood"]),
            self._top_fraction_curve(reverse["likelihood"]),
        )
        reciprocal = 0.5 * (
            forward["reciprocal"].mean() + reverse["reciprocal"].mean()
        )
        uniqueness = 0.5 * (
            forward["unique_weight"].mean() + reverse["unique_weight"].mean()
        )
        normal = 0.5 * (
            torch.exp(-forward["normal"].mean() / self.surface_normal_sigma)
            + torch.exp(-reverse["normal"].mean() / self.surface_normal_sigma)
        )
        shape = 0.5 * (
            torch.exp(-forward["shape"].mean() / self.surface_signature_sigma)
            + torch.exp(-reverse["shape"].mean() / self.surface_signature_sigma)
        )
        point_plane = 0.5 * (
            torch.exp(
                -forward["point_plane"].mean() / self.surface_point_plane_sigma
            )
            + torch.exp(
                -reverse["point_plane"].mean() / self.surface_point_plane_sigma
            )
        )
        concentration = 0.5 * (
            forward["concentration"].mean()
            + reverse["concentration"].mean()
        )
        topology = 0.5 * (
            self._topology_score(src["points"], tgt["points"], forward)
            + self._topology_score(tgt["points"], src["points"], reverse)
        )
        coverage = 0.5 * (
            self._coverage_score(src["points"], tgt["points"], forward)
            + self._coverage_score(tgt["points"], src["points"], reverse)
        )
        salient = 0.5 * (
            (forward["likelihood"] * forward["saliency"]).mean()
            + (reverse["likelihood"] * reverse["saliency"]).mean()
        )
        strict = 0.5 * (
            (forward["geometric"] < self.inlier_threshold * 0.5)
            .float()
            .mean()
            + (reverse["geometric"] < self.inlier_threshold * 0.5)
            .float()
            .mean()
        )

        coherence = 0.5 * (
            self._overlap_coherence_score(
                forward["likelihood"],
                forward["valid"],
                src["graph_indices"],
            )
            + self._overlap_coherence_score(
                reverse["likelihood"],
                reverse["valid"],
                tgt["graph_indices"],
            )
        )
        obs_forward, span_forward = self._observability_score(
            warped, tgt["normal"], forward
        )
        obs_reverse, span_reverse = self._observability_score(
            tgt["points"], warped_normal, reverse
        )
        observability = _harmonic(obs_forward, obs_reverse)
        normal_span = 0.5 * (span_forward + span_reverse)

        base_factors = [
            surface,
            reciprocal,
            uniqueness,
            normal,
            shape,
            point_plane,
            topology,
            salient,
        ]
        manifold = torch.exp(
            torch.stack(
                [torch.log(value.clamp_min(1e-6)) for value in base_factors]
            ).mean()
        )
        structural = torch.exp(
            torch.stack(
                [
                    torch.log(coherence.clamp_min(1e-6)),
                    torch.log(observability.clamp_min(1e-6)),
                    torch.log(normal_span.clamp_min(1e-6)),
                ]
            ).mean()
        )

        def _directional_surface(
            direction: Dict[str, torch.Tensor],
        ) -> torch.Tensor:
            factors = [
                self._top_fraction_curve(direction["likelihood"]),
                direction["reciprocal"].mean(),
                direction["unique_weight"].mean(),
                torch.exp(
                    -direction["normal"].mean()
                    / self.surface_normal_sigma
                ),
                torch.exp(
                    -direction["shape"].mean()
                    / self.surface_signature_sigma
                ),
                torch.exp(
                    -direction["point_plane"].mean()
                    / self.surface_point_plane_sigma
                ),
            ]
            return torch.exp(
                torch.stack(
                    [
                        torch.log(value.clamp_min(1e-6))
                        for value in factors
                    ]
                ).mean()
            )

        forward_surface = _directional_surface(forward)
        reverse_surface = _directional_surface(reverse)
        bidirectional_surface = _harmonic(
            forward_surface, reverse_surface
        )
        structural_certificate = torch.exp(
            torch.stack(
                [
                    torch.log(topology.clamp_min(1e-6)),
                    torch.log(coherence.clamp_min(1e-6)),
                    torch.log(observability.clamp_min(1e-6)),
                ]
            ).mean()
        )

        metrics = {
            "manifold_evidence": manifold,
            "surface_curve": surface,
            "reciprocal_surface": reciprocal,
            "unique_surface": uniqueness,
            "normal_surface": normal,
            "signature_surface": shape,
            "point_plane_surface": point_plane,
            "topology_surface": topology,
            "coverage_surface": coverage,
            "salient_surface": salient,
            "strict_surface": strict,
            "overlap_coherence": coherence,
            "observability_surface": observability,
            "normal_span_surface": normal_span,
            "structural_evidence": structural,
            "_diag_oneway_surface": forward_surface,
            "_diag_reverse_surface": reverse_surface,
            "_diag_bidirectional_surface": bidirectional_surface,
            "_diag_structural_certificate": structural_certificate,
        }
        if self.surface_use_attention_entropy:
            metrics["attention_concentration"] = concentration
        return metrics

    @staticmethod
    def _base_geometry_names(metrics: Dict[str, torch.Tensor]) -> List[str]:
        structural = {
            "overlap_coherence",
            "observability_surface",
            "normal_span_surface",
            "structural_evidence",
        }
        return [
            name
            for name in metrics
            if name not in structural
            and not name.startswith("_diag_")
        ]

    def _structure_geometry_names(
        self, metrics: Dict[str, torch.Tensor]
    ) -> List[str]:
        names: List[str] = []
        if self.verification_use_overlap_coherence and "overlap_coherence" in metrics:
            names.append("overlap_coherence")
        if self.verification_use_observability:
            for name in ("observability_surface", "normal_span_surface"):
                if name in metrics:
                    names.append(name)
        if names and "structural_evidence" in metrics:
            names.append("structural_evidence")
        return names

    def _geometry_group_score(
        self, detail_metrics: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_names = self._base_geometry_names(detail_metrics)
        base_rrf = self._rrf({name: detail_metrics[name] for name in base_names})
        structure_names = self._structure_geometry_names(detail_metrics)
        if structure_names:
            structure_rrf = self._rrf(
                {name: detail_metrics[name] for name in structure_names}
            )
            geometry = (
                _rank_percentile(base_rrf)
                + self.verification_structure_group_weight
                * _rank_percentile(structure_rrf)
            )
        else:
            structure_rrf = torch.zeros_like(base_rrf)
            geometry = _rank_percentile(base_rrf)
        return geometry, base_rrf, structure_rrf

    def _adaptive_detail_count(
        self,
        v1_rrf: torch.Tensor,
        coarse_metrics: Dict[str, torch.Tensor],
        v1_winner: int,
    ) -> int:
        if not self.verification_adaptive_detail:
            return self.surface_detail_max
        coarse_rrf = self._rrf(coarse_metrics)
        coarse_order = torch.argsort(coarse_rrf, descending=True)
        rank = torch.where(coarse_order == int(v1_winner))[0]
        if rank.numel() and int(rank[0].item()) < self.verification_detail_agree_rank:
            return self.verification_detail_min
        return self.surface_detail_max

    def _detail_candidate_indices(
        self,
        v1_rrf: torch.Tensor,
        coarse_metrics: Dict[str, torch.Tensor],
        v1_winner: int,
    ) -> torch.Tensor:
        count = int(v1_rrf.numel())
        limit = self._adaptive_detail_count(v1_rrf, coarse_metrics, v1_winner)
        if self.surface_detail_all or count <= limit:
            return torch.arange(count, device=v1_rrf.device)
        coarse_rrf = self._rrf(coarse_metrics)
        selected: List[int] = [0, int(v1_winner)]
        for order, keep in (
            (torch.argsort(v1_rrf, descending=True), self.surface_detail_keep),
            (
                torch.argsort(coarse_rrf, descending=True),
                self.surface_surface_detail_keep,
            ),
        ):
            for value in order[:keep]:
                index = int(value.item())
                if index not in selected:
                    selected.append(index)
                if len(selected) >= limit:
                    break
            if len(selected) >= limit:
                break
        return torch.tensor(
            selected[:limit], dtype=torch.long, device=v1_rrf.device
        )

    def _surface_polish_one(
        self,
        candidate: torch.Tensor,
        level: Dict[str, Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        src = level["src"]
        tgt = level["tgt"]
        original = candidate.clone()
        current = candidate.clone()

        for _ in range(self.verification_polish_iterations):
            rotation = current[:3, :3]
            translation = current[:3, 3]
            warped = src["points"] @ rotation.T + translation
            warped_normal = src["normal"] @ rotation.T
            distance = torch.cdist(warped[None], tgt["points"][None])[0]
            nearest_distance, nearest_index = distance.min(dim=1)
            reverse_best = distance.argmin(dim=0)
            row = torch.arange(nearest_index.numel(), device=distance.device)
            reciprocal = reverse_best[nearest_index] == row
            target_normal = tgt["normal"][nearest_index]
            point_plane = torch.abs(
                torch.sum(
                    (warped - tgt["points"][nearest_index]) * target_normal,
                    dim=-1,
                )
            )
            normal = torch.abs(
                torch.sum(warped_normal * target_normal, dim=-1)
            ).clamp(0.0, 1.0)
            shape = torch.mean(
                torch.abs(
                    src["signature"] - tgt["signature"][nearest_index]
                ),
                dim=-1,
            )
            multiplicity = torch.bincount(
                nearest_index, minlength=tgt["points"].shape[0]
            ).clamp_min(1)
            uniqueness = multiplicity[nearest_index].float().rsqrt()
            saliency = torch.sqrt(
                src["saliency"] * tgt["saliency"][nearest_index]
            )
            weight = (
                torch.exp(
                    -0.5
                    * (nearest_distance / self.surface_distance_sigma).square()
                    -0.5
                    * (point_plane / self.surface_point_plane_sigma).square()
                    - (1.0 - normal) / self.surface_normal_sigma
                    - shape / self.surface_signature_sigma
                )
                * uniqueness
                * (0.55 + 0.45 * reciprocal.float())
                * saliency
            )
            valid = nearest_distance < self.surface_attention_radius
            valid_ids = torch.where(valid & (weight > 0))[0]
            if valid_ids.numel() < self.verification_polish_min_corr:
                break
            keep = min(self.verification_polish_max_corr, int(valid_ids.numel()))
            valid_ids = valid_ids[
                torch.topk(weight[valid_ids], k=keep).indices
            ]
            updated = rigid_transform_3d(
                src["points"][valid_ids][None],
                tgt["points"][nearest_index[valid_ids]][None],
                weight[valid_ids][None],
            )[0]
            if not torch.isfinite(updated).all():
                break
            rotation_delta = _rotation_distance_deg(
                original[:3, :3][None], updated[:3, :3][None]
            )[0]
            translation_delta = torch.norm(
                original[:3, 3] - updated[:3, 3]
            )
            if (
                rotation_delta > self.verification_polish_max_rotation_deg
                or translation_delta > self.verification_polish_max_translation
            ):
                break
            current = updated
        return current

    def _build_polished_candidates(
        self,
        local_candidates: torch.Tensor,
        local_v1_score: torch.Tensor,
        detail_metrics: Dict[str, torch.Tensor],
        level: Dict[str, Dict[str, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        if (
            not self.verification_enable_surface_polish
            or self.verification_polish_keep <= 0
            or local_candidates.shape[0] == 0
        ):
            return local_candidates, local_v1_score, []

        geometry, _, _ = self._geometry_group_score(detail_metrics)
        pre_fused = (
            self.surface_group_weight * _rank_percentile(local_v1_score)
            + self.surface_surface_group_weight * _rank_percentile(geometry)
        )
        keep = min(self.verification_polish_keep, int(local_candidates.shape[0]))
        parent_indices = torch.topk(pre_fused, k=keep).indices.tolist()
        polished: List[torch.Tensor] = []
        inherited: List[torch.Tensor] = []
        accepted_parents: List[int] = []

        for parent in parent_indices:
            candidate = self._surface_polish_one(
                local_candidates[parent], level
            )
            if not torch.isfinite(candidate).all():
                continue
            rotation_delta = _rotation_distance_deg(
                local_candidates[parent, :3, :3][None],
                candidate[:3, :3][None],
            )[0]
            translation_delta = torch.norm(
                local_candidates[parent, :3, 3] - candidate[:3, 3]
            )
            if rotation_delta < 1e-4 and translation_delta < 1e-5:
                continue
            polished.append(candidate)
            inherited.append(local_v1_score[parent])
            accepted_parents.append(int(parent))

        if not polished:
            return local_candidates, local_v1_score, []
        return (
            torch.cat([local_candidates, torch.stack(polished)], dim=0),
            torch.cat([local_v1_score, torch.stack(inherited)], dim=0),
            accepted_parents,
        )

    def _verification_choice(
        self,
        local_v1_score: torch.Tensor,
        detail_metrics: Dict[str, torch.Tensor],
    ) -> Tuple[int, Dict[str, float]]:
        geometry, base_rrf, structure_rrf = self._geometry_group_score(
            detail_metrics
        )
        combined = (
            self.surface_group_weight * _rank_percentile(local_v1_score)
            + self.surface_surface_group_weight * _rank_percentile(geometry)
        )
        winner = int(torch.argmax(combined).item())
        return winner, {
            "verification_geometry_score": _safe_scalar(geometry[winner]),
            "verification_base_geometry_rrf": _safe_scalar(base_rrf[winner]),
            "verification_structure_rrf": _safe_scalar(structure_rrf[winner]),
        }

    @staticmethod
    def _correspondence_soft_support(
        candidate: torch.Tensor,
        src_corr: torch.Tensor,
        tgt_corr: torch.Tensor,
        threshold: float,
    ) -> torch.Tensor:
        residual = torch.norm(
            transform(src_corr, candidate) - tgt_corr, dim=-1
        )
        return torch.exp(-0.5 * (residual / threshold).square()).sum()

    def _finalize_transform(
        self,
        selected: torch.Tensor,
        match: Dict[str, torch.Tensor],
        geometry_level: Optional[Dict[str, Dict[str, torch.Tensor]]],
    ) -> Tuple[torch.Tensor, bool]:
        if self.verification_final_refinement == "none":
            return selected, False

        candidate = self.post_refinement(
            selected, match["src_corr"], match["tgt_corr"], 20
        )
        if not torch.isfinite(candidate).all():
            return selected, False
        before_corr = self._correspondence_soft_support(
            selected,
            match["src_corr"],
            match["tgt_corr"],
            self.inlier_threshold,
        )
        after_corr = self._correspondence_soft_support(
            candidate,
            match["src_corr"],
            match["tgt_corr"],
            self.inlier_threshold,
        )
        if after_corr < before_corr:
            return selected, False
        if self.verification_final_refinement == "legacy" or geometry_level is None:
            return candidate, True

        before_geometry = self._detail_pose_metrics(
            selected[0], geometry_level
        )
        after_geometry = self._detail_pose_metrics(
            candidate[0], geometry_level
        )
        accepted = (
            after_geometry["manifold_evidence"]
            >= self.verification_final_min_manifold_ratio
            * before_geometry["manifold_evidence"]
            and after_geometry["topology_surface"]
            >= self.verification_final_min_topology_ratio
            * before_geometry["topology_surface"]
            and after_geometry["overlap_coherence"]
            >= self.verification_final_min_coherence_ratio
            * before_geometry["overlap_coherence"]
        )
        return (candidate, True) if bool(accepted) else (selected, False)

    def estimator(self, src_keypts, tgt_keypts, src_features, tgt_features):
        timings: Dict[str, float] = {}
        start_total = time.perf_counter()
        self.last_diagnostics = {}
        self.last_detail_candidates = None
        self.last_detail_correspondence_score = None
        self.last_detail_geometry_metrics = {}
        self.last_detail_detail_indices = None
        self.last_detail_geometry_state = None

        stage = time.perf_counter()
        match = self._match_pair_proposal(
            src_keypts, tgt_keypts, src_features, tgt_features
        )
        pool = self._generate_pool(match["src_corr"], match["tgt_corr"])
        cheap = self._cheap_metrics(pool["residual"])
        cheap_rrf = self._rrf(cheap)
        shortlist_indices, base_anchor_indices = self._build_shortlist(
            cheap, pool["branch_ids"], pool["base_indices"]
        )
        timings["generation"] = time.perf_counter() - stage

        stage = time.perf_counter()
        base_transforms = pool["transforms"].gather(
            1,
            base_anchor_indices[None, :, None, None].expand(-1, -1, 4, 4),
        )
        baseline_transform = self.select_best_trans(
            base_transforms,
            match["src_keypts"],
            match["relax_points"],
            match["relax_distance"],
            match["src_corr"],
            match["tgt_corr"],
            candidate_prior=None,
        )
        baseline_transform = self.post_refinement(
            baseline_transform, match["src_corr"], match["tgt_corr"], 20
        )

        self.last_hypothesis_pool = pool["transforms"].detach()
        self.last_shortlist_transforms = pool["transforms"].gather(
            1,
            shortlist_indices[None, :, None, None].expand(-1, -1, 4, 4),
        ).detach()
        self.last_baseline_transform = baseline_transform.detach()

        source_confidence = self._source_confidence(
            match["relax_distance"], match["mutual"]
        )
        source_limit = min(
            self.proposal_verify_source_limit, int(source_confidence.numel())
        )
        source_indices = torch.topk(
            source_confidence, k=source_limit
        ).indices
        initial = torch.cat(
            [baseline_transform[:, None], self.last_shortlist_transforms], dim=1
        )

        if self.verification_batch_guided_refinement:
            refined, infos = self._guided_refine_batch(
                initial, match, source_indices
            )
        else:
            refined_list = []
            infos = []
            for index in range(initial.shape[1]):
                if self.proposal_enable_guided_refinement:
                    refined_one, info = self._guided_refine_one(
                        initial[:, index], match, source_indices
                    )
                else:
                    refined_one = initial[:, index]
                    info = self._conditioned_matches(
                        refined_one,
                        match,
                        source_indices,
                        self.inlier_threshold * 1.5,
                    )
                refined_list.append(refined_one)
                infos.append(info)
            refined = torch.stack(refined_list, dim=1).squeeze(2)
        self.last_refined_transforms = refined.detach()
        timings["guided_refinement"] = time.perf_counter() - stage

        stage = time.perf_counter()
        v1_metrics = self._final_metrics(refined, infos, match, pool, cheap_rrf)
        v1_rrf = self._rrf(v1_metrics)
        v1_selected, v1_raw, v1_guard_wins = self._guarded_choice(
            v1_metrics, v1_rrf
        )
        self.last_v1_selected_transform = refined[:, v1_selected].detach()
        timings["v1_verification"] = time.perf_counter() - stage

        geometry_state = None
        detail_indices = torch.tensor(
            [int(v1_selected)], device=refined.device, dtype=torch.long
        )
        detail_metrics: Dict[str, torch.Tensor] = {}
        selected_transform = refined[:, int(v1_selected)]
        selected_global_index = int(v1_selected)
        selected_local_index = 0
        polished_parents: List[int] = []
        verification_choice_info: Dict[str, float] = {}

        if self.surface_enable and self.surface_mode != "v1":
            stage = time.perf_counter()
            geometry_state = self._prepare_geometry_state(match)
            timings["geometry_prepare"] = time.perf_counter() - stage

            stage = time.perf_counter()
            if self.verification_batch_coarse_geometry:
                coarse_metrics = self._evaluate_coarse_candidates_batch(
                    refined, geometry_state
                )
            else:
                coarse_metrics = self._evaluate_coarse_candidates(
                    refined, geometry_state
                )
            detail_indices = self._detail_candidate_indices(
                v1_rrf, coarse_metrics, int(v1_selected)
            )
            timings["coarse_geometry"] = time.perf_counter() - stage

            stage = time.perf_counter()
            local_candidates = refined[0, detail_indices]
            local_v1_score = v1_rrf[detail_indices]
            detail_metrics = self._evaluate_detail_candidates(
                refined, detail_indices, geometry_state
            )

            self.last_detail_candidates = (
                local_candidates[None].detach()
            )
            self.last_detail_correspondence_score = (
                local_v1_score.detach()
            )
            self.last_detail_geometry_metrics = {
                name: value.detach()
                for name, value in detail_metrics.items()
            }
            self.last_detail_detail_indices = (
                detail_indices.detach()
            )
            self.last_detail_geometry_state = geometry_state

            local_candidates, local_v1_score, polished_parents = (
                self._build_polished_candidates(
                    local_candidates,
                    local_v1_score,
                    detail_metrics,
                    geometry_state["detail"],
                )
            )
            if polished_parents:
                polished_count = len(polished_parents)
                polished_metrics_rows: Dict[str, List[torch.Tensor]] = {}
                for candidate in local_candidates[-polished_count:]:
                    metrics = self._detail_pose_metrics(
                        candidate, geometry_state["detail"]
                    )
                    for name, value in metrics.items():
                        polished_metrics_rows.setdefault(name, []).append(value)
                for name, rows in polished_metrics_rows.items():
                    detail_metrics[name] = torch.cat(
                        [detail_metrics[name], torch.stack(rows)], dim=0
                    )

            geometry_score, base_rrf_score, structure_rrf_score = self._geometry_group_score(
                detail_metrics
            )
            correspondence_percentile = _rank_percentile(local_v1_score)
            geometry_percentile = _rank_percentile(geometry_score)
            fused_score = (
                self.surface_group_weight * correspondence_percentile
                + self.surface_surface_group_weight * geometry_percentile
            )
            self.last_candidate_scores = {
                "correspondence": correspondence_percentile.detach(),
                "geometry": geometry_percentile.detach(),
                "fused": fused_score.detach(),
                "base_rrf": base_rrf_score.detach(),
                "structure_rrf": structure_rrf_score.detach(),
            }
            selected_local_index, verification_choice_info = self._verification_choice(
                local_v1_score, detail_metrics
            )
            selected_transform = local_candidates[
                selected_local_index
            ][None]
            if selected_local_index < detail_indices.numel():
                selected_global_index = int(
                    detail_indices[selected_local_index].item()
                )
            else:
                parent_position = polished_parents[
                    selected_local_index - detail_indices.numel()
                ]
                selected_global_index = int(
                    detail_indices[parent_position].item()
                )

            self.last_geometry_candidates = local_candidates[None].detach()
            self.last_geometry_metrics = {
                name: value.detach() for name, value in detail_metrics.items()
            }
            if polished_parents:
                self.last_verification_polished = local_candidates[
                    -len(polished_parents) :
                ][None].detach()
            timings["detail_geometry_and_polish"] = time.perf_counter() - stage

        stage = time.perf_counter()
        pred_trans, final_refine_accepted = self._finalize_transform(
            selected_transform,
            match,
            None if geometry_state is None else geometry_state["detail"],
        )
        timings["final_refinement"] = time.perf_counter() - stage

        self.last_surface_selected_transform = pred_trans.detach()
        fallback = not bool(torch.isfinite(pred_trans).all().item())
        if fallback:
            pred_trans = torch.eye(
                4,
                dtype=match["src_corr"].dtype,
                device=match["src_corr"].device,
            )[None]
        output_residual = torch.norm(
            transform(match["src_corr"], pred_trans) - match["tgt_corr"],
            dim=-1,
        )
        pred_labels = (output_residual < self.inlier_threshold).float()

        timings["total_estimator"] = time.perf_counter() - start_total
        if self.surface_return_diagnostics:
            self.last_diagnostics.update(
                {
                    "candidate_seed_num": pool["candidate_seed_num"],
                    "pool_size": int(pool["transforms"].shape[1]),
                    "shortlist_size": int(shortlist_indices.numel()),
                    "refined_candidate_num": int(refined.shape[1]),
                    "v1_selected_index": int(v1_selected),
                    "v1_raw_winner": int(v1_raw),
                    "v1_guard_wins": int(v1_guard_wins),
                    "surface_selected_index": int(selected_global_index),
                    "surface_detail_count": int(detail_indices.numel()),
                    "verification_local_candidate_count": int(
                        0
                        if self.last_geometry_candidates is None
                        else self.last_geometry_candidates.shape[1]
                    ),
                    "verification_polished_count": len(polished_parents),
                    "verification_selected_polished": bool(
                        selected_local_index >= detail_indices.numel()
                    ),
                    "surface_replaced_v1": bool(
                        selected_global_index != int(v1_selected)
                        or selected_local_index >= detail_indices.numel()
                    ),
                    "verification_final_refine_accepted": bool(
                        final_refine_accepted
                    ),
                    "fallback_identity": fallback,
                    "output_inlier_num": int(pred_labels.sum().item()),
                    "mean_mutual_ratio": _safe_scalar(
                        match["mutual"].float().mean()
                    ),
                    **verification_choice_info,
                }
            )
            if detail_metrics:
                for name, vector in detail_metrics.items():
                    self.last_diagnostics[f"selected_{name}"] = _safe_scalar(
                        vector[selected_local_index]
                    )
            if self.verification_return_timings:
                for name, value in timings.items():
                    self.last_diagnostics[f"time_{name}_s"] = float(value)

        return pred_trans, pred_labels, match["src_corr"], match["tgt_corr"]
