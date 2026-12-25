from __future__ import annotations

from contextlib import contextmanager
import math
import time
from typing import Dict, Iterable, List, Tuple

import torch

from g2mreg.core.fusion import FACTOR_NAMES, Matcher as FusionMatcher

class _ProfileMixin:

    def configure_production_profile(self, enabled: bool = True) -> None:
        self.accel_profile_enabled = bool(enabled)
        self.last_accel_stage_seconds: Dict[str, float] = {}
        self.last_accel_cpu_enqueue_seconds: Dict[str, float] = {}
        self.last_accel_wall_seconds = 0.0
        self.last_accel_peak_vram_bytes = 0
        self._accel_events: List[Tuple[str, object, object]] = []
        self._accel_cpu: Dict[str, float] = {}
        self._accel_post_pending = 0
        self._accel_attention_call = 0
        self._accel_coarse_direction_call = 0

    @contextmanager
    def _accel_scope(self, name: str):
        if not getattr(self, "accel_profile_enabled", False):
            yield
            return
        started = time.perf_counter()
        if torch.cuda.is_available():
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            try:
                yield
            finally:
                end.record()
                self._accel_events.append((name, begin, end))
                self._accel_cpu[name] = self._accel_cpu.get(name, 0.0) + time.perf_counter() - started
        else:
            try:
                yield
            finally:
                elapsed = time.perf_counter() - started
                self._accel_cpu[name] = self._accel_cpu.get(name, 0.0) + elapsed

    def estimator(self, *args, **kwargs):
        self._accel_events = []
        self._accel_cpu = {}
        self._accel_post_pending = 0
        self._accel_attention_call = 0
        self._accel_coarse_direction_call = 0
        device = args[0].device if args and torch.is_tensor(args[0]) else None
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        result = super().estimator(*args, **kwargs)
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
            self.last_accel_peak_vram_bytes = int(torch.cuda.max_memory_allocated(device))
        self.last_accel_wall_seconds = time.perf_counter() - started
        gpu: Dict[str, float] = {}
        if device is not None and device.type == "cuda":
            for name, begin, end in self._accel_events:
                gpu[name] = gpu.get(name, 0.0) + begin.elapsed_time(end) / 1000.0
        else:
            gpu = dict(self._accel_cpu)
        self.last_accel_stage_seconds = gpu
        self.last_accel_cpu_enqueue_seconds = dict(self._accel_cpu)
        return result

    def _match_pair_proposal(self, *args, **kwargs):
        with self._accel_scope("descriptor_correspondence"):
            return super()._match_pair_proposal(*args, **kwargs)

    def _generate_pool(self, *args, **kwargs):
        with self._accel_scope("graph_proposal_candidate_generation"):
            return super()._generate_pool(*args, **kwargs)

    def _guided_refine_batch(self, *args, **kwargs):
        with self._accel_scope("guided_refinement"):
            return super()._guided_refine_batch(*args, **kwargs)

    def _farthest_point_indices(self, *args, **kwargs):
        with self._accel_scope("geometry_farthest_point_sampling"):
            return super()._farthest_point_indices(*args, **kwargs)

    def _local_manifold_signature(self, *args, **kwargs):
        with self._accel_scope("geometry_local_manifold_signature"):
            return super()._local_manifold_signature(*args, **kwargs)

    def _attach_graph(self, *args, **kwargs):
        with self._accel_scope("geometry_graph_construction"):
            return super()._attach_graph(*args, **kwargs)

    def _prepare_geometry_state(self, *args, **kwargs):
        with self._accel_scope("geometry_static_precompute"):
            return super()._prepare_geometry_state(*args, **kwargs)

    def _evaluate_coarse_candidates_batch(self, *args, **kwargs):
        with self._accel_scope("coarse_candidate_geometry"):
            return super()._evaluate_coarse_candidates_batch(*args, **kwargs)

    def _build_polished_candidates(self, *args, **kwargs):
        with self._accel_scope("surface_polish_and_acceptance"):
            result = super()._build_polished_candidates(*args, **kwargs)
        self._accel_post_pending = len(result[2])
        return result

    def _surface_polish_one(self, *args, **kwargs):
        with self._accel_scope("surface_polish"):
            return super()._surface_polish_one(*args, **kwargs)

    def _detail_pose_metrics(self, *args, **kwargs):
        post = self._accel_post_pending > 0
        name = "post_polish_evidence_recomputation" if post else "detail_pose_evidence_leaf"
        with self._accel_scope(name):
            result = super()._detail_pose_metrics(*args, **kwargs)
        if post:
            self._accel_post_pending -= 1
        return result

    def _attention_direction(self, *args, **kwargs):
        name = "manifold_forward" if self._accel_attention_call % 2 == 0 else "manifold_reverse"
        self._accel_attention_call += 1
        with self._accel_scope(name):
            return super()._attention_direction(*args, **kwargs)

    def _batch_nearest_direction(self, *args, **kwargs):
        name = "coarse_manifold_forward" if self._accel_coarse_direction_call % 2 == 0 else "coarse_manifold_reverse"
        self._accel_coarse_direction_call += 1
        with self._accel_scope(name):
            return super()._batch_nearest_direction(*args, **kwargs)

    def _topology_score(self, *args, **kwargs):
        with self._accel_scope("topology"):
            return super()._topology_score(*args, **kwargs)

    def _overlap_coherence_score(self, *args, **kwargs):
        with self._accel_scope("overlap_coherence"):
            return super()._overlap_coherence_score(*args, **kwargs)

    def _observability_score(self, *args, **kwargs):

        with self._accel_scope("observability_and_normal_span"):
            return super()._observability_score(*args, **kwargs)

    def _geometry_group_score(self, *args, **kwargs):
        with self._accel_scope("grouped_rrf"):
            return super()._geometry_group_score(*args, **kwargs)

    def _verification_choice(self, *args, **kwargs):
        with self._accel_scope("final_ranking"):
            return super()._verification_choice(*args, **kwargs)

    def _finalize_transform(self, *args, **kwargs):
        with self._accel_scope("final_pose_policy"):
            return super()._finalize_transform(*args, **kwargs)

class AcceleratedMatcher(_ProfileMixin, FusionMatcher):

    def configure_acceleration(self, profile: bool = True) -> None:
        self.configure_production_profile(profile)
        self.accel_backend = "accelerated"
        self._accel_post_metric_queue: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]] = []
        self.last_accel_phase1_candidate_count = 0

    @staticmethod
    def _as_batch(value: torch.Tensor, count: int) -> torch.Tensor:
        return value[None].expand(count, *value.shape) if value.dim() == 2 else value

    @staticmethod
    def _batch_gather(value: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        if value.dim() == 2:
            return value[indices]
        batch = torch.arange(value.shape[0], device=value.device)[:, None, None]
        return value[batch, indices]

    def _attention_direction_batch_exact(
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
        count = int(distance.shape[0])
        source_points_b = self._as_batch(source_points, count)
        target_points_b = self._as_batch(target_points, count)
        source_normal_b = self._as_batch(source_normal, count)
        target_normal_b = self._as_batch(target_normal, count)
        k = min(self.surface_attention_k, int(target_signature.shape[0]))
        values, indices = torch.topk(distance, k=k, dim=2, largest=False, sorted=True)
        target_sig = target_signature[indices]
        signature_residual = torch.mean(
            torch.abs(source_signature[None, :, None] - target_sig), dim=-1
        )
        target_n = self._batch_gather(target_normal_b, indices)
        target_p = self._batch_gather(target_points_b, indices)
        displacement = source_points_b[:, :, None] - target_p
        point_plane = torch.abs(torch.sum(displacement * target_n, dim=-1))
        normal_cosine = torch.abs(
            torch.sum(source_normal_b[:, :, None] * target_n, dim=-1)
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
        attention = attention * any_valid[:, :, None].float()
        geometric = (attention * values).sum(dim=-1)
        point_plane_residual = (attention * point_plane).sum(dim=-1)
        shape = (attention * signature_residual).sum(dim=-1)
        normal = (attention * normal_residual).sum(dim=-1)
        entropy = -(
            attention.clamp_min(1e-12) * torch.log(attention.clamp_min(1e-12))
        ).sum(dim=-1) / max(math.log(max(k, 2)), 1e-6)
        concentration = (1.0 - entropy).clamp(0.0, 1.0)
        best_rank = attention.argmax(dim=-1)
        best_index = torch.gather(indices, 2, best_rank[:, :, None]).squeeze(2)
        reverse_best = distance.argmin(dim=1)
        reciprocal_source = torch.gather(reverse_best, 1, best_index)
        row = torch.arange(best_rank.shape[1], device=distance.device)[None]
        reciprocal = reciprocal_source == row
        multiplicity = torch.zeros(
            count, int(target_signature.shape[0]), dtype=distance.dtype, device=distance.device
        )
        multiplicity.scatter_add_(1, best_index, torch.ones_like(geometric))
        unique_weight = torch.gather(multiplicity.clamp_min(1), 1, best_index).rsqrt()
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
        if self.surface_use_saliency:
            target_sal = target_saliency[best_index]
            saliency = torch.sqrt(source_saliency[None] * target_sal)
        else:
            saliency = torch.ones_like(likelihood)
        likelihood = (
            likelihood * unique_weight * (0.55 + 0.45 * reciprocal.float())
            * saliency * any_valid.float()
        )
        return {
            "likelihood": likelihood, "geometric": geometric,
            "point_plane": point_plane_residual, "shape": shape, "normal": normal,
            "concentration": concentration, "reciprocal": reciprocal.float(),
            "unique_weight": unique_weight, "best_index": best_index,
            "saliency": saliency, "valid": any_valid,
        }

    def _top_fraction_curve_batch(self, evidence: torch.Tensor) -> torch.Tensor:
        count = int(evidence.shape[1])
        output = torch.zeros(evidence.shape[0], device=evidence.device, dtype=evidence.dtype)
        weights = getattr(self, "fusion_partial_overlap_weights", ())
        entries: Iterable[Tuple[float, float]] = zip(
            (0.10, 0.20, 0.30), weights or (0.40, 0.35, 0.25)
        )
        for fraction, weight in entries:
            keep = min(count, max(4, int(math.ceil(count * fraction))))
            output = output + float(weight) * torch.topk(
                evidence, k=keep, dim=1
            ).values.mean(dim=1)
        return output

    def _topology_batch(self, source_points, target_points, direction) -> torch.Tensor:
        count = int(direction["valid"].shape[0])
        source_b = self._as_batch(source_points, count)
        target_b = self._as_batch(target_points, count)
        output = [None] * count
        groups: Dict[int, List[Tuple[int, torch.Tensor]]] = {}
        for row in range(count):
            valid = torch.where(direction["valid"][row])[0]
            if valid.numel() < 6:
                output[row] = torch.tensor(0.0, device=source_b.device)
                continue
            keep = min(self.surface_topology_corr, int(valid.numel()))
            selected = valid[torch.topk(direction["likelihood"][row, valid], k=keep).indices]
            groups.setdefault(keep, []).append((row, selected))
        for keep, entries in groups.items():
            rows = torch.tensor([entry[0] for entry in entries], device=source_b.device)
            selected = torch.stack([entry[1] for entry in entries])
            batch = torch.arange(len(entries), device=source_b.device)[:, None]
            src = source_b[rows[:, None], selected]
            best = direction["best_index"][rows[:, None], selected]
            tgt = target_b[rows][batch, best]
            discrepancy = torch.abs(torch.cdist(src, src) - torch.cdist(tgt, tgt))
            compatibility = (discrepancy < self.surface_topology_threshold).float()
            diagonal = torch.arange(keep, device=source_b.device)
            compatibility[:, diagonal, diagonal] = 0.0
            degree = compatibility.mean(dim=-1)
            top_q = min(16, keep)
            values = 0.5 * compatibility.mean(dim=(1, 2)) + 0.5 * torch.topk(
                degree, k=top_q, dim=1
            ).values.mean(dim=1)
            for position, (row, _) in enumerate(entries):
                output[row] = values[position]
        return torch.stack(output)

    def _coverage_batch(self, source_points, target_points, direction) -> torch.Tensor:
        count = int(direction["valid"].shape[0])
        source_b = self._as_batch(source_points, count)
        target_b = self._as_batch(target_points, count)
        output = [None] * count
        groups: Dict[int, List[Tuple[int, torch.Tensor]]] = {}
        for row in range(count):
            valid = torch.where(direction["valid"][row])[0]
            if valid.numel() < 6:
                output[row] = torch.tensor(0.0, device=source_b.device)
                continue
            keep = min(128, int(valid.numel()))
            selected = valid[torch.topk(direction["likelihood"][row, valid], k=keep).indices]
            groups.setdefault(keep, []).append((row, selected))

        def extent(points):
            centered = points - points.mean(dim=1, keepdim=True)
            covariance = centered.transpose(1, 2) @ centered / max(int(points.shape[1]) - 1, 1)
            eigen = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
            return torch.sqrt(eigen[:, -1] + eigen[:, -2] + 1e-8)

        for _, entries in groups.items():
            rows = torch.tensor([entry[0] for entry in entries], device=source_b.device)
            selected = torch.stack([entry[1] for entry in entries])
            batch = torch.arange(len(entries), device=source_b.device)[:, None]
            src = source_b[rows[:, None], selected]
            best = direction["best_index"][rows[:, None], selected]
            tgt = target_b[rows][batch, best]
            src_extent, tgt_extent = extent(src), extent(tgt)
            values = torch.minimum(src_extent, tgt_extent) / (
                torch.maximum(src_extent, tgt_extent) + 1e-6
            )
            for position, (row, _) in enumerate(entries):
                output[row] = values[position]
        return torch.stack(output)

    def _coherence_batch(self, likelihood, valid, graph_indices) -> torch.Tensor:
        count = int(likelihood.shape[1])
        keep = min(count, max(6, int(math.ceil(count * self.verification_coherence_fraction))))
        masked = likelihood.masked_fill(~valid, -1.0)
        selected = torch.topk(masked, k=keep, dim=1).indices
        mask = torch.zeros_like(likelihood, dtype=torch.bool)
        mask.scatter_(1, selected, True)
        mask = mask & valid
        selected_count = mask.sum(dim=1)
        neighbor_mask = mask[:, graph_indices]
        retention = (mask.float() * neighbor_mask.float().mean(dim=2)).sum(dim=1) / (
            mask.float().sum(dim=1).clamp_min(1.0)
        )
        normalized = likelihood / likelihood.max(dim=1, keepdim=True).values.clamp_min(1e-6)
        neighbor_value = normalized[:, graph_indices]
        variation = torch.abs(normalized[:, :, None] - neighbor_value)
        scale = torch.maximum(normalized[:, :, None], neighbor_value)
        smoothness = 1.0 - variation.mean(dim=(1, 2)) / scale.mean(dim=(1, 2)).clamp_min(1e-6)
        score = (0.65 * retention + 0.35 * smoothness.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        return torch.where(selected_count < 4, torch.zeros_like(score), score)

    def _observability_batch(self, source_points, target_normals, direction):
        count = int(direction["valid"].shape[0])
        source_b = self._as_batch(source_points, count)
        normal_b = self._as_batch(target_normals, count)
        observability = [None] * count
        span = [None] * count
        groups: Dict[int, List[Tuple[int, torch.Tensor]]] = {}
        for row in range(count):
            valid = torch.where(direction["valid"][row])[0]
            if valid.numel() < 8:
                zero = torch.tensor(0.0, device=source_b.device)
                observability[row], span[row] = zero, zero
                continue
            keep = min(self.verification_observability_corr, int(valid.numel()))
            selected = valid[torch.topk(direction["likelihood"][row, valid], k=keep).indices]
            groups.setdefault(keep, []).append((row, selected))
        for _, entries in groups.items():
            rows = torch.tensor([entry[0] for entry in entries], device=source_b.device)
            selected = torch.stack([entry[1] for entry in entries])
            batch = torch.arange(len(entries), device=source_b.device)[:, None]
            point = source_b[rows[:, None], selected]
            best = direction["best_index"][rows[:, None], selected]
            normal = normal_b[rows][batch, best]
            weight = direction["likelihood"][rows[:, None], selected].clamp_min(1e-8)
            weight = weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-8)
            center = (weight[:, :, None] * point).sum(dim=1, keepdim=True)
            centered = point - center
            scale = torch.sqrt((weight[:, :, None] * centered.square()).sum(dim=(1, 2))).clamp_min(1e-4)
            normalized_point = centered / scale[:, None, None]
            jacobian = torch.cat([torch.cross(normalized_point, normal, dim=-1), normal], dim=-1)
            information = torch.einsum("bni,bn,bnj->bij", jacobian, weight, jacobian)
            information = information / torch.diagonal(information, dim1=1, dim2=2).sum(dim=1)[:, None, None].clamp_min(1e-8)
            eigen = torch.linalg.eigvalsh(information).clamp_min(1e-8)
            obs_values = (6.0 * torch.exp(torch.log(eigen).mean(dim=1))).clamp(0.0, 1.0)
            normal_moment = torch.einsum("bni,bn,bnj->bij", normal, weight, normal)
            normal_eigen = torch.linalg.eigvalsh(normal_moment).clamp_min(0.0)
            span_values = ((1.0 - normal_eigen[:, -1]) / (2.0 / 3.0)).clamp(0.0, 1.0)
            for position, (row, _) in enumerate(entries):
                observability[row], span[row] = obs_values[position], span_values[position]
        return torch.stack(observability), torch.stack(span)

    def _detail_pose_metrics_batch(self, candidates: torch.Tensor, level) -> Dict[str, torch.Tensor]:
        src, tgt = level["src"], level["tgt"]
        count = int(candidates.shape[0])
        rotation = candidates[:, :3, :3]
        translation = candidates[:, :3, 3]
        warped = torch.einsum("bij,nj->bni", rotation, src["points"]) + translation[:, None]
        warped_normal = torch.einsum("bij,nj->bni", rotation, src["normal"])
        target_points = tgt["points"][None].expand(count, -1, -1)
        distance = torch.cdist(warped, target_points)
        forward = self._attention_direction_batch_exact(
            distance, warped, target_points, src["signature"], tgt["signature"],
            warped_normal, tgt["normal"], src["saliency"], tgt["saliency"],
        )
        reverse = self._attention_direction_batch_exact(
            distance.transpose(1, 2), target_points, warped, tgt["signature"],
            src["signature"], tgt["normal"], warped_normal, tgt["saliency"],
            src["saliency"],
        )
        forward_curve = self._top_fraction_curve_batch(forward["likelihood"])
        reverse_curve = self._top_fraction_curve_batch(reverse["likelihood"])
        surface = 2.0 * forward_curve * reverse_curve / (forward_curve + reverse_curve + 1e-8)
        reciprocal = 0.5 * (forward["reciprocal"].mean(1) + reverse["reciprocal"].mean(1))
        uniqueness = 0.5 * (forward["unique_weight"].mean(1) + reverse["unique_weight"].mean(1))
        normal = 0.5 * (
            torch.exp(-forward["normal"].mean(1) / self.surface_normal_sigma)
            + torch.exp(-reverse["normal"].mean(1) / self.surface_normal_sigma)
        )
        shape = 0.5 * (
            torch.exp(-forward["shape"].mean(1) / self.surface_signature_sigma)
            + torch.exp(-reverse["shape"].mean(1) / self.surface_signature_sigma)
        )
        point_plane = 0.5 * (
            torch.exp(-forward["point_plane"].mean(1) / self.surface_point_plane_sigma)
            + torch.exp(-reverse["point_plane"].mean(1) / self.surface_point_plane_sigma)
        )
        concentration = 0.5 * (forward["concentration"].mean(1) + reverse["concentration"].mean(1))
        with self._accel_scope("topology_batched"):
            topology_t = 0.5 * (
                self._topology_batch(warped, tgt["points"], forward)
                + self._topology_batch(tgt["points"], warped, reverse)
            )
        with self._accel_scope("coverage_batched"):
            coverage_t = 0.5 * (
                self._coverage_batch(warped, tgt["points"], forward)
                + self._coverage_batch(tgt["points"], warped, reverse)
            )
        with self._accel_scope("overlap_coherence_batched"):
            coherence_t = 0.5 * (
                self._coherence_batch(forward["likelihood"], forward["valid"], src["graph_indices"])
                + self._coherence_batch(reverse["likelihood"], reverse["valid"], tgt["graph_indices"])
            )
        with self._accel_scope("observability_normal_span_batched"):
            obs_f, span_f = self._observability_batch(warped, tgt["normal"], forward)
            obs_r, span_r = self._observability_batch(tgt["points"], warped_normal, reverse)
            observability_t = 2.0 * obs_f * obs_r / (obs_f + obs_r + 1e-8)
            normal_span_t = 0.5 * (span_f + span_r)
        salient = 0.5 * (
            (forward["likelihood"] * forward["saliency"]).mean(1)
            + (reverse["likelihood"] * reverse["saliency"]).mean(1)
        )
        strict = 0.5 * (
            (forward["geometric"] < self.inlier_threshold * 0.5).float().mean(1)
            + (reverse["geometric"] < self.inlier_threshold * 0.5).float().mean(1)
        )
        factors = [surface, reciprocal, uniqueness, normal, shape, point_plane, topology_t, salient]
        manifold = torch.exp(torch.stack(
            [torch.log(value.clamp_min(1e-6)) for value in factors], dim=1
        ).mean(dim=1))
        structural = torch.exp(torch.stack([
            torch.log(coherence_t.clamp_min(1e-6)),
            torch.log(observability_t.clamp_min(1e-6)),
            torch.log(normal_span_t.clamp_min(1e-6)),
        ], dim=1).mean(dim=1))

        def directional(direction):
            directional_factors = [
                self._top_fraction_curve_batch(direction["likelihood"]),
                direction["reciprocal"].mean(1), direction["unique_weight"].mean(1),
                torch.exp(-direction["normal"].mean(1) / self.surface_normal_sigma),
                torch.exp(-direction["shape"].mean(1) / self.surface_signature_sigma),
                torch.exp(-direction["point_plane"].mean(1) / self.surface_point_plane_sigma),
            ]
            return torch.exp(torch.stack([
                torch.log(value.clamp_min(1e-6)) for value in directional_factors
            ], dim=1).mean(dim=1))

        forward_surface, reverse_surface = directional(forward), directional(reverse)
        bidirectional = 2.0 * forward_surface * reverse_surface / (
            forward_surface + reverse_surface + 1e-8
        )
        certificate = torch.exp(torch.stack([
            torch.log(topology_t.clamp_min(1e-6)),
            torch.log(coherence_t.clamp_min(1e-6)),
            torch.log(observability_t.clamp_min(1e-6)),
        ], dim=1).mean(dim=1))
        metrics = {
            "manifold_evidence": manifold, "surface_curve": surface,
            "reciprocal_surface": reciprocal, "unique_surface": uniqueness,
            "normal_surface": normal, "signature_surface": shape,
            "point_plane_surface": point_plane, "topology_surface": topology_t,
            "coverage_surface": coverage_t, "salient_surface": salient,
            "strict_surface": strict, "overlap_coherence": coherence_t,
            "observability_surface": observability_t, "normal_span_surface": normal_span_t,
            "structural_evidence": structural, "_diag_oneway_surface": forward_surface,
            "_diag_reverse_surface": reverse_surface,
            "_diag_bidirectional_surface": bidirectional,
            "_diag_structural_certificate": certificate,
        }
        if self.surface_use_attention_entropy:
            metrics["attention_concentration"] = concentration
        weights = getattr(self, "fusion_manifold_weights", {})
        if weights:
            terms, denominator = [], 0.0
            for name in FACTOR_NAMES:
                weight = float(weights.get(name, 1.0))
                terms.append(weight * torch.log(metrics[name].clamp_min(1e-6)))
                denominator += weight
            metrics["manifold_evidence"] = torch.exp(
                torch.stack(terms, dim=1).sum(dim=1) / max(denominator, 1e-8)
            )
        return metrics

    def _build_polished_candidates(self, *args, **kwargs):
        result = super()._build_polished_candidates(*args, **kwargs)
        candidates, _, parents = result
        self._accel_post_metric_queue = []
        self.last_accel_phase1_candidate_count = len(parents)
        if parents:
            polished = candidates[-len(parents):]
            with self._accel_scope("post_polish_evidence_recomputation_batched"):
                metrics = self._detail_pose_metrics_batch(polished, args[3])
            self._accel_post_metric_queue = [
                (polished[row].detach(), {name: value[row] for name, value in metrics.items()})
                for row in range(len(parents))
            ]
        return result

    def _detail_pose_metrics(self, candidate, level):
        if self._accel_post_metric_queue:
            expected, metrics = self._accel_post_metric_queue.pop(0)
            if not torch.equal(candidate, expected):
                raise RuntimeError("Phase-1 post-polish metric queue lost candidate ordering")
            if self._accel_post_pending > 0:
                self._accel_post_pending -= 1
            return metrics
        return super()._detail_pose_metrics(candidate, level)

class Phase2AMatcher(AcceleratedMatcher):

    def configure_acceleration(self, profile: bool = True) -> None:
        super().configure_acceleration(profile)
        self.accel_backend = "phase2a"

    def _farthest_point_indices_pair(
        self,
        first_points: torch.Tensor,
        second_points: torch.Tensor,
        count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if int(first_points.shape[0]) != int(second_points.shape[0]):
            return (
                self._farthest_point_indices(first_points, count),
                self._farthest_point_indices(second_points, count),
            )
        n = int(first_points.shape[0])
        count = min(int(count), n)
        if count >= n:
            indices = torch.arange(n, device=first_points.device)
            return indices, indices.clone()

        centers = (
            first_points.mean(dim=0, keepdim=True),
            second_points.mean(dim=0, keepdim=True),
        )
        first = torch.stack([
            torch.argmax(torch.sum((first_points - centers[0]) ** 2, dim=-1)),
            torch.argmax(torch.sum((second_points - centers[1]) ** 2, dim=-1)),
        ])
        points = torch.stack([first_points, second_points])
        selected = torch.empty(2, count, dtype=torch.long, device=points.device)
        selected[:, 0] = first
        batch = torch.arange(2, device=points.device)
        minimum = torch.sum((points - points[batch, first][:, None]) ** 2, dim=-1)
        for index in range(1, count):
            farthest = torch.argmax(minimum, dim=1)
            selected[:, index] = farthest
            distance = torch.sum(
                (points - points[batch, farthest][:, None]) ** 2, dim=-1
            )
            minimum = torch.minimum(minimum, distance)
        return selected[0], selected[1]

    def _local_manifold_signature_with_distance(
        self, points: torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        n = int(points.shape[0])
        maximum_k = min(self.surface_local_k, max(n - 1, 1))
        with self._accel_scope("geometry_pairwise_distance"):
            distance = torch.cdist(points[None], points[None])[0]
        scales = sorted(set([max(4, maximum_k // 2), maximum_k]))
        signatures = []
        saliencies = []
        normal = None
        scale_value = None
        for local_k in scales:
            with self._accel_scope("geometry_neighbor_topk"):
                neighbors = torch.topk(
                    distance,
                    k=min(local_k + 1, n),
                    largest=False,
                    sorted=True,
                ).indices[:, 1:]
            with self._accel_scope("geometry_local_covariance"):
                local = points[neighbors]
                centered = local - local.mean(dim=1, keepdim=True)
                denom = max(int(centered.shape[1]) - 1, 1)
                covariance = torch.einsum(
                    "nki,nkj->nij", centered, centered
                ) / float(denom)
            with self._accel_scope("geometry_local_eigendecomposition"):
                eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
                eigenvalues = eigenvalues.clamp_min(1e-10)
            if local_k == maximum_k:
                normal = eigenvectors[:, :, 0]

            with self._accel_scope("geometry_signature_assembly"):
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
        geometry = {
            "points": points,
            "normal": normal,
            "signature": torch.cat(signatures, dim=-1),
            "saliency": torch.stack(saliencies, dim=0).mean(dim=0),
            "scale": scale_value,
        }
        return geometry, distance

    def _attach_graph_from_distance(
        self, geometry: Dict[str, torch.Tensor], distance: torch.Tensor
    ) -> None:
        count = int(geometry["points"].shape[0])
        k = min(self.verification_coherence_knn, max(count - 1, 1))
        with self._accel_scope("geometry_graph_topk"):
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
            with self._accel_scope("geometry_static_precompute"):
                return super()._prepare_geometry_state(match)

        with self._accel_scope("geometry_static_precompute"):
            src_full = match["src_keypts"][0]
            tgt_full = match["tgt_keypts"][0]

            with self._accel_scope("geometry_fps_detail"):
                src_detail_index, tgt_detail_index = self._farthest_point_indices_pair(
                    src_full, tgt_full, self.surface_detail_points
                )
            src_detail, src_distance = self._local_manifold_signature_with_distance(
                src_full[src_detail_index]
            )
            tgt_detail, tgt_distance = self._local_manifold_signature_with_distance(
                tgt_full[tgt_detail_index]
            )
            self._attach_graph_from_distance(src_detail, src_distance)
            self._attach_graph_from_distance(tgt_detail, tgt_distance)

            with self._accel_scope("geometry_fps_coarse"):
                src_coarse_index, tgt_coarse_index = self._farthest_point_indices_pair(
                    src_detail["points"], tgt_detail["points"], self.surface_coarse_points
                )
            src_coarse = self._slice_geometry(src_detail, src_coarse_index)
            tgt_coarse = self._slice_geometry(tgt_detail, tgt_coarse_index)
            src_coarse_distance = src_distance[src_coarse_index][:, src_coarse_index]
            tgt_coarse_distance = tgt_distance[tgt_coarse_index][:, tgt_coarse_index]
            self._attach_graph_from_distance(src_coarse, src_coarse_distance)
            self._attach_graph_from_distance(tgt_coarse, tgt_coarse_distance)

            return {
                "coarse": {"src": src_coarse, "tgt": tgt_coarse},
                "detail": {"src": src_detail, "tgt": tgt_detail},
            }

class Phase2BMatcher(Phase2AMatcher):

    def configure_acceleration(
        self, profile: bool = True, detail_batch_size: int = 32
    ) -> None:
        super().configure_acceleration(profile)
        if detail_batch_size not in (4, 8, 16, 32):
            raise ValueError("detail_batch_size must be one of 4, 8, 16, 32")
        self.accel_backend = "phase2b"
        self.accel_detail_batch_size = int(detail_batch_size)
        self.last_accel_detail_candidate_count = 0

    def _evaluate_detail_candidates(
        self,
        candidates: torch.Tensor,
        indices: torch.Tensor,
        state: Dict[str, object],
    ) -> Dict[str, torch.Tensor]:
        local_candidates = candidates[0, indices]
        self.last_accel_detail_candidate_count = int(local_candidates.shape[0])
        chunks: Dict[str, List[torch.Tensor]] = {}
        with self._accel_scope("pre_polish_detail_evidence"):
            for start in range(0, int(local_candidates.shape[0]), self.accel_detail_batch_size):
                stop = min(start + self.accel_detail_batch_size, int(local_candidates.shape[0]))
                with self._accel_scope("pre_polish_detail_evidence_batched"):
                    metrics = self._detail_pose_metrics_batch(
                        local_candidates[start:stop], state["detail"]
                    )
                for name, value in metrics.items():
                    chunks.setdefault(name, []).append(value)
        return {
            name: values[0] if len(values) == 1 else torch.cat(values, dim=0)
            for name, values in chunks.items()
        }
