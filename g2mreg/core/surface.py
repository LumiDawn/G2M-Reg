
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch

from .hypotheses import Matcher as ProposalMatcher

_EPS = 1e-8

def _harmonic(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 2.0 * a * b / (a + b + _EPS)

def _rank_percentile(vector: torch.Tensor) -> torch.Tensor:
    safe = torch.nan_to_num(vector.float(), nan=-torch.inf)
    count = safe.numel()
    if count <= 1:
        return torch.ones_like(safe)
    order = torch.argsort(safe, descending=True)
    ranks = torch.empty(count, device=safe.device, dtype=torch.float32)
    ranks[order] = torch.arange(count, device=safe.device, dtype=torch.float32)
    return 1.0 - ranks / float(count - 1)

class Matcher(ProposalMatcher):

    VALID_MODES = {"v1", "surface_only", "fused", "guarded_fused"}

    def __init__(
        self,
        *args,
        surface_enable: bool = True,
        surface_mode: str = "guarded_fused",
        surface_coarse_points: int = 256,
        surface_detail_points: int = 512,
        surface_local_k: int = 20,
        surface_attention_k: int = 8,
        surface_detail_keep: int = 20,
        surface_surface_detail_keep: int = 20,
        surface_detail_max: int = 32,
        surface_detail_all: bool = False,
        surface_distance_sigma: float = 0.10,
        surface_point_plane_sigma: float = 0.06,
        surface_normal_sigma: float = 0.25,
        surface_signature_sigma: float = 0.35,
        surface_attention_radius: float = 0.20,
        surface_topology_corr: int = 96,
        surface_topology_threshold: float = 0.08,
        surface_group_weight: float = 1.0,
        surface_surface_group_weight: float = 1.35,
        surface_guard_min_wins: int = 5,
        surface_guard_evidence_margin: float = 0.015,
        surface_guard_min_surface_ratio: float = 0.98,
        surface_guard_min_topology_ratio: float = 0.95,
        surface_use_normals: bool = True,
        surface_use_signatures: bool = True,
        surface_use_attention_entropy: bool = False,
        surface_use_topology: bool = True,
        surface_use_saliency: bool = True,
        surface_return_diagnostics: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        mode = str(surface_mode).lower()
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"surface_mode must be one of {sorted(self.VALID_MODES)}, got {mode}."
            )
        self.surface_enable = bool(surface_enable)
        self.surface_mode = mode
        self.surface_coarse_points = int(surface_coarse_points)
        self.surface_detail_points = int(surface_detail_points)
        self.surface_local_k = int(surface_local_k)
        self.surface_attention_k = int(surface_attention_k)
        self.surface_detail_keep = int(surface_detail_keep)
        self.surface_surface_detail_keep = int(surface_surface_detail_keep)
        self.surface_detail_max = int(surface_detail_max)
        self.surface_detail_all = bool(surface_detail_all)
        self.surface_distance_sigma = float(surface_distance_sigma)
        self.surface_point_plane_sigma = float(surface_point_plane_sigma)
        self.surface_normal_sigma = float(surface_normal_sigma)
        self.surface_signature_sigma = float(surface_signature_sigma)
        self.surface_attention_radius = float(surface_attention_radius)
        self.surface_topology_corr = int(surface_topology_corr)
        self.surface_topology_threshold = float(surface_topology_threshold)
        self.surface_group_weight = float(surface_group_weight)
        self.surface_surface_group_weight = float(surface_surface_group_weight)
        self.surface_guard_min_wins = int(surface_guard_min_wins)
        self.surface_guard_evidence_margin = float(surface_guard_evidence_margin)
        self.surface_guard_min_surface_ratio = float(surface_guard_min_surface_ratio)
        self.surface_guard_min_topology_ratio = float(surface_guard_min_topology_ratio)
        self.surface_use_normals = bool(surface_use_normals)
        self.surface_use_signatures = bool(surface_use_signatures)
        self.surface_use_attention_entropy = bool(surface_use_attention_entropy)
        self.surface_use_topology = bool(surface_use_topology)
        self.surface_use_saliency = bool(surface_use_saliency)
        self.surface_return_diagnostics = bool(surface_return_diagnostics)

        if min(self.surface_coarse_points, self.surface_detail_points) < 32:
            raise ValueError("G2MReg point budgets must be at least 32.")
        if self.surface_local_k < 4:
            raise ValueError("surface_local_k must be at least 4.")
        if self.surface_attention_k < 1:
            raise ValueError("surface_attention_k must be positive.")
        if self.surface_detail_max < 2:
            raise ValueError("surface_detail_max must be at least 2.")
        if self.surface_guard_min_wins < 1:
            raise ValueError("surface_guard_min_wins must be positive.")

        self.proposal_enable_mode_voting = False

        self.last_geometry_candidates: Optional[torch.Tensor] = None
        self.last_geometry_metrics: Dict[str, torch.Tensor] = {}
        self.last_v1_selected_transform: Optional[torch.Tensor] = None
        self.last_surface_selected_transform: Optional[torch.Tensor] = None
        self.last_geometry_state: Optional[Dict[str, object]] = None

    @staticmethod
    def _farthest_point_indices(points: torch.Tensor, count: int) -> torch.Tensor:
        n = int(points.shape[0])
        count = min(int(count), n)
        if count >= n:
            return torch.arange(n, device=points.device)
        center = points.mean(dim=0, keepdim=True)
        first = int(torch.argmax(torch.sum((points - center) ** 2, dim=-1)).item())
        selected = torch.empty(count, dtype=torch.long, device=points.device)
        selected[0] = first
        minimum = torch.sum((points - points[first]) ** 2, dim=-1)
        for i in range(1, count):
            index = torch.argmax(minimum)
            selected[i] = index
            distance = torch.sum((points - points[index]) ** 2, dim=-1)
            minimum = torch.minimum(minimum, distance)
        return selected

    def _local_manifold_signature(self, points: torch.Tensor) -> Dict[str, torch.Tensor]:
        n = int(points.shape[0])
        maximum_k = min(self.surface_local_k, max(n - 1, 1))
        distance = torch.cdist(points[None], points[None])[0]
        scales = sorted(set([max(4, maximum_k // 2), maximum_k]))
        signatures = []
        saliencies = []
        normal = None
        scale_value = None
        for local_k in scales:
            neighbors = torch.topk(
                distance,
                k=min(local_k + 1, n),
                largest=False,
                sorted=True,
            ).indices[:, 1:]
            local = points[neighbors]
            centered = local - local.mean(dim=1, keepdim=True)
            denom = max(int(centered.shape[1]) - 1, 1)
            covariance = torch.einsum(
                "nki,nkj->nij", centered, centered
            ) / float(denom)
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            eigenvalues = eigenvalues.clamp_min(1e-10)
            if local_k == maximum_k:
                normal = eigenvectors[:, :, 0]

            l0, l1, l2 = eigenvalues.unbind(dim=-1)
            total = eigenvalues.sum(dim=-1).clamp_min(1e-10)
            largest = l2.clamp_min(1e-10)
            linearity = (l2 - l1) / largest
            planarity = (l1 - l0) / largest
            scattering = l0 / largest
            curvature = l0 / total
            anisotropy = (l2 - l0) / largest
            scale = torch.sqrt(total)
            scale_value = scale
            log_scale = torch.log(scale.clamp_min(1e-8))
            median = log_scale.median()
            log_scale = (log_scale - median) / (
                (log_scale - median).abs().median() + 1e-6
            )
            log_scale = log_scale.clamp(-3.0, 3.0) / 3.0
            signatures.append(torch.stack(
                [linearity, planarity, scattering, curvature, anisotropy, log_scale],
                dim=-1,
            ))
            saliencies.append((
                0.20
                + 0.45 * linearity
                + 0.25 * scattering
                + 1.50 * curvature
            ).clamp(0.20, 1.0))

        assert normal is not None and scale_value is not None
        return {
            "points": points,
            "normal": normal,
            "signature": torch.cat(signatures, dim=-1),
            "saliency": torch.stack(saliencies, dim=0).mean(dim=0),
            "scale": scale_value,
        }

    def _prepare_geometry_level(
        self,
        src_points: torch.Tensor,
        tgt_points: torch.Tensor,
        point_limit: int,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        src_index = self._farthest_point_indices(src_points, point_limit)
        tgt_index = self._farthest_point_indices(tgt_points, point_limit)
        return {
            "src": self._local_manifold_signature(src_points[src_index]),
            "tgt": self._local_manifold_signature(tgt_points[tgt_index]),
        }

    def _prepare_geometry_state(self, match: Dict[str, torch.Tensor]) -> Dict[str, object]:
        src = match["src_keypts"][0]
        tgt = match["tgt_keypts"][0]
        return {
            "coarse": self._prepare_geometry_level(
                src, tgt, self.surface_coarse_points
            ),
            "detail": self._prepare_geometry_level(
                src, tgt, self.surface_detail_points
            ),
        }

    def _nearest_direction_metrics(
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
        transformed_source_normal: torch.Tensor,
        reverse_best: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        nearest_distance, nearest_index = distance.min(dim=1)

        row = torch.arange(nearest_index.numel(), device=distance.device)
        reciprocal = reverse_best[nearest_index] == row

        target_sig = target_signature[nearest_index]
        signature_residual = torch.mean(
            torch.abs(source_signature - target_sig), dim=-1
        )
        target_n = target_normal[nearest_index]
        displacement = source_points - target_points[nearest_index]
        point_plane_residual = torch.abs(
            torch.sum(displacement * target_n, dim=-1)
        )
        normal_cosine = torch.abs(
            torch.sum(transformed_source_normal * target_n, dim=-1)
        ).clamp(0.0, 1.0)

        multiplicity = torch.bincount(
            nearest_index, minlength=target_signature.shape[0]
        ).clamp_min(1)
        uniqueness_weight = multiplicity[nearest_index].float().rsqrt()

        distance_likelihood = torch.exp(
            -0.5 * (nearest_distance / self.surface_distance_sigma).square()
            -0.5 * (point_plane_residual / self.surface_point_plane_sigma).square()
        )
        if self.surface_use_normals:
            normal_likelihood = torch.exp(
                -(1.0 - normal_cosine) / self.surface_normal_sigma
            )
        else:
            normal_likelihood = torch.ones_like(distance_likelihood)
        if self.surface_use_signatures:
            signature_likelihood = torch.exp(
                -signature_residual / self.surface_signature_sigma
            )
        else:
            signature_likelihood = torch.ones_like(distance_likelihood)

        saliency = torch.sqrt(
            source_saliency * target_saliency[nearest_index]
        ) if self.surface_use_saliency else torch.ones_like(distance_likelihood)
        evidence = (
            distance_likelihood
            * normal_likelihood
            * signature_likelihood
            * uniqueness_weight
            * (0.55 + 0.45 * reciprocal.float())
            * saliency
        )
        return {
            "nearest_distance": nearest_distance,
            "nearest_index": nearest_index,
            "point_plane_residual": point_plane_residual,
            "reciprocal": reciprocal.float(),
            "normal_cosine": normal_cosine,
            "signature_residual": signature_residual,
            "uniqueness_weight": uniqueness_weight,
            "evidence": evidence,
            "saliency": saliency,
        }

    @staticmethod
    def _top_fraction_curve(evidence: torch.Tensor) -> torch.Tensor:
        n = int(evidence.numel())
        values = []
        for fraction, weight in ((0.10, 0.40), (0.20, 0.35), (0.30, 0.25)):
            k = min(n, max(4, int(math.ceil(n * fraction))))
            values.append(weight * torch.topk(evidence, k=k).values.mean())
        return sum(values)

    def _coarse_pose_metrics(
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
        reverse_best = distance.argmin(dim=0)
        forward = self._nearest_direction_metrics(
            distance,
            warped, tgt["points"],
            src["signature"], tgt["signature"],
            src["normal"], tgt["normal"],
            src["saliency"], tgt["saliency"],
            warped_normal, reverse_best,
        )

        reverse = self._nearest_direction_metrics(
            distance.T,
            tgt["points"], warped,
            tgt["signature"], src["signature"],
            tgt["normal"], warped_normal,
            tgt["saliency"], src["saliency"],
            tgt["normal"], distance.argmin(dim=1),
        )
        curve = _harmonic(
            self._top_fraction_curve(forward["evidence"]),
            self._top_fraction_curve(reverse["evidence"]),
        )
        reciprocal = 0.5 * (
            forward["reciprocal"].mean() + reverse["reciprocal"].mean()
        )
        normal = 0.5 * (
            forward["normal_cosine"].mean() + reverse["normal_cosine"].mean()
        )
        shape = 0.5 * (
            torch.exp(-forward["signature_residual"].mean())
            + torch.exp(-reverse["signature_residual"].mean())
        )
        point_plane = 0.5 * (
            torch.exp(-forward["point_plane_residual"].mean() / self.surface_point_plane_sigma)
            + torch.exp(-reverse["point_plane_residual"].mean() / self.surface_point_plane_sigma)
        )
        strict = 0.5 * (
            (forward["nearest_distance"] < self.inlier_threshold * 0.5).float().mean()
            + (reverse["nearest_distance"] < self.inlier_threshold * 0.5).float().mean()
        )
        unique = 0.5 * (
            forward["uniqueness_weight"].mean()
            + reverse["uniqueness_weight"].mean()
        )
        evidence = torch.exp(torch.stack([
            torch.log(curve.clamp_min(1e-6)),
            torch.log((0.25 + 0.75 * reciprocal).clamp_min(1e-6)),
            torch.log((0.25 + 0.75 * shape).clamp_min(1e-6)),
            torch.log((0.25 + 0.75 * normal).clamp_min(1e-6)),
            torch.log((0.25 + 0.75 * point_plane).clamp_min(1e-6)),
        ]).mean())
        return {
            "coarse_evidence": evidence,
            "coarse_surface": curve,
            "coarse_reciprocal": reciprocal,
            "coarse_normal": normal,
            "coarse_shape": shape,
            "coarse_point_plane": point_plane,
            "coarse_strict": strict,
            "coarse_unique": unique,
        }

    def _attention_direction(
        self,
        distance: torch.Tensor,
        source_points: torch.Tensor,
        target_points: torch.Tensor,
        source_signature: torch.Tensor,
        target_signature: torch.Tensor,
        transformed_source_normal: torch.Tensor,
        target_normal: torch.Tensor,
        source_saliency: torch.Tensor,
        target_saliency: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        k = min(self.surface_attention_k, int(target_signature.shape[0]))
        values, indices = torch.topk(
            distance, k=k, dim=1, largest=False, sorted=True
        )
        target_sig = target_signature[indices]
        signature_residual = torch.mean(
            torch.abs(source_signature[:, None] - target_sig), dim=-1
        )
        target_n = target_normal[indices]
        displacement = source_points[:, None] - target_points[indices]
        point_plane = torch.abs(torch.sum(displacement * target_n, dim=-1))
        normal_cosine = torch.abs(
            torch.sum(transformed_source_normal[:, None] * target_n, dim=-1)
        ).clamp(0.0, 1.0)
        normal_residual = 1.0 - normal_cosine

        logits = (
            -0.5 * (values / self.surface_distance_sigma).square()
            -0.5 * (point_plane / self.surface_point_plane_sigma).square()
        )
        if self.surface_use_signatures:
            logits = logits - signature_residual / self.surface_signature_sigma
        if self.surface_use_normals:
            logits = logits - normal_residual / self.surface_normal_sigma
        valid = values < self.surface_attention_radius
        logits = logits.masked_fill(~valid, -1e4)
        attention = torch.softmax(logits, dim=-1)
        any_valid = valid.any(dim=-1)
        attention = attention * any_valid[:, None].float()

        geometric = (attention * values).sum(dim=-1)
        point_plane_residual = (attention * point_plane).sum(dim=-1)
        shape = (attention * signature_residual).sum(dim=-1)
        normal = (attention * normal_residual).sum(dim=-1)
        entropy = -(
            attention.clamp_min(1e-12) * torch.log(attention.clamp_min(1e-12))
        ).sum(dim=-1) / max(math.log(max(k, 2)), 1e-6)
        concentration = (1.0 - entropy).clamp(0.0, 1.0)

        best_rank = attention.argmax(dim=-1)
        row = torch.arange(best_rank.numel(), device=distance.device)
        best_index = indices[row, best_rank]
        reverse_best = distance.argmin(dim=0)
        reciprocal = reverse_best[best_index] == row
        multiplicity = torch.bincount(
            best_index, minlength=target_signature.shape[0]
        ).clamp_min(1)
        unique_weight = multiplicity[best_index].float().rsqrt()

        likelihood = torch.exp(
            -0.5 * (geometric / self.surface_distance_sigma).square()
            -0.5 * (point_plane_residual / self.surface_point_plane_sigma).square()
        )
        if self.surface_use_signatures:
            likelihood = likelihood * torch.exp(-shape / self.surface_signature_sigma)
        if self.surface_use_normals:
            likelihood = likelihood * torch.exp(-normal / self.surface_normal_sigma)
        if self.surface_use_attention_entropy:
            likelihood = likelihood * (0.50 + 0.50 * concentration)
        saliency = torch.sqrt(
            source_saliency * target_saliency[best_index]
        ) if self.surface_use_saliency else torch.ones_like(likelihood)
        likelihood = (
            likelihood
            * unique_weight
            * (0.55 + 0.45 * reciprocal.float())
            * saliency
            * any_valid.float()
        )
        return {
            "likelihood": likelihood,
            "geometric": geometric,
            "point_plane": point_plane_residual,
            "shape": shape,
            "normal": normal,
            "concentration": concentration,
            "reciprocal": reciprocal.float(),
            "unique_weight": unique_weight,
            "best_index": best_index,
            "saliency": saliency,
            "valid": any_valid,
        }

    def _topology_score(
        self,
        source_points: torch.Tensor,
        target_points: torch.Tensor,
        direction: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if not self.surface_use_topology:
            return torch.tensor(1.0, device=source_points.device)
        valid = torch.where(direction["valid"])[0]
        if valid.numel() < 6:
            return torch.tensor(0.0, device=source_points.device)
        keep = min(self.surface_topology_corr, int(valid.numel()))
        valid = valid[
            torch.topk(direction["likelihood"][valid], k=keep).indices
        ]
        src = source_points[valid]
        tgt = target_points[direction["best_index"][valid]]
        discrepancy = torch.abs(
            torch.cdist(src[None], src[None])[0]
            - torch.cdist(tgt[None], tgt[None])[0]
        )
        compatibility = (discrepancy < self.surface_topology_threshold).float()
        compatibility.fill_diagonal_(0.0)
        degree = compatibility.mean(dim=-1)
        top_q = min(16, int(degree.numel()))
        return 0.5 * compatibility.mean() + 0.5 * torch.topk(
            degree, k=top_q
        ).values.mean()

    @staticmethod
    def _coverage_score(
        source_points: torch.Tensor,
        target_points: torch.Tensor,
        direction: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        valid = torch.where(direction["valid"])[0]
        if valid.numel() < 6:
            return torch.tensor(0.0, device=source_points.device)
        keep = min(128, int(valid.numel()))
        valid = valid[
            torch.topk(direction["likelihood"][valid], k=keep).indices
        ]
        src = source_points[valid]
        tgt = target_points[direction["best_index"][valid]]

        def extent(points: torch.Tensor) -> torch.Tensor:
            centered = points - points.mean(dim=0, keepdim=True)
            covariance = centered.T @ centered / max(int(points.shape[0]) - 1, 1)
            eigen = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
            return torch.sqrt(eigen[-1] + eigen[-2] + 1e-8)

        src_extent = extent(src)
        tgt_extent = extent(tgt)
        return torch.minimum(src_extent, tgt_extent) / (
            torch.maximum(src_extent, tgt_extent) + 1e-6
        )

    def _evaluate_coarse_candidates(
        self,
        candidates: torch.Tensor,
        state: Dict[str, object],
    ) -> Dict[str, torch.Tensor]:
        rows: Dict[str, List[torch.Tensor]] = {}
        for index in range(candidates.shape[1]):
            metrics = self._coarse_pose_metrics(
                candidates[0, index], state["coarse"]
            )
            for name, value in metrics.items():
                rows.setdefault(name, []).append(value)
        return {name: torch.stack(values) for name, values in rows.items()}
