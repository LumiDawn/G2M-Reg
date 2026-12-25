from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from g2mreg.core.evidence_batch import Phase2BMatcher

class Phase3ProfileMatcher(Phase2BMatcher):

    def configure_phase3(self, profile: bool = True, detail_batch_size: int = 8) -> None:
        self.configure_acceleration(profile, detail_batch_size)
        self.accel_backend = "phase3-profile-v1-reference"

    def _cheap_metrics(self, *args, **kwargs):
        with self._accel_scope("cheap_candidate_metrics"):
            return super()._cheap_metrics(*args, **kwargs)

    def _rrf(self, *args, **kwargs):
        with self._accel_scope("rrf_all_calls"):
            return super()._rrf(*args, **kwargs)

    def post_refinement(self, *args, **kwargs):
        with self._accel_scope("baseline_post_refinement"):
            return super().post_refinement(*args, **kwargs)

    def _conditioned_matches_batch(self, *args, **kwargs):
        with self._accel_scope("guided_conditioned_matching"):
            return super()._conditioned_matches_batch(*args, **kwargs)

    def _guarded_choice(self, *args, **kwargs):
        with self._accel_scope("v1_guarded_choice"):
            return super()._guarded_choice(*args, **kwargs)

    def _detail_candidate_indices(self, *args, **kwargs):
        with self._accel_scope("detail_routing_indices"):
            return super()._detail_candidate_indices(*args, **kwargs)

class Phase3AMatcher(Phase3ProfileMatcher):

    def configure_phase3(self, profile: bool = True, detail_batch_size: int = 8) -> None:
        super().configure_phase3(profile, detail_batch_size)
        self.accel_backend = "phase3a-ragged-fps"

    def _farthest_point_indices_pair(
        self,
        first_points: torch.Tensor,
        second_points: torch.Tensor,
        count: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        first_n, second_n = int(first_points.shape[0]), int(second_points.shape[0])
        if first_n == second_n:
            return super()._farthest_point_indices_pair(first_points, second_points, count)
        if count >= first_n or count >= second_n:
            return (
                self._farthest_point_indices(first_points, count),
                self._farthest_point_indices(second_points, count),
            )
        maximum = max(first_n, second_n)
        points = torch.zeros(2, maximum, 3, dtype=first_points.dtype, device=first_points.device)
        points[0, :first_n] = first_points
        points[1, :second_n] = second_points
        valid = torch.arange(maximum, device=points.device)[None] < torch.tensor(
            [first_n, second_n], device=points.device
        )[:, None]
        centers = (
            first_points.mean(dim=0, keepdim=True),
            second_points.mean(dim=0, keepdim=True),
        )
        first = torch.stack([
            torch.argmax(torch.sum((first_points - centers[0]) ** 2, dim=-1)),
            torch.argmax(torch.sum((second_points - centers[1]) ** 2, dim=-1)),
        ])
        selected = torch.empty(2, count, dtype=torch.long, device=points.device)
        selected[:, 0] = first
        batch = torch.arange(2, device=points.device)
        minimum = torch.sum((points - points[batch, first][:, None]) ** 2, dim=-1)
        minimum = minimum.masked_fill(~valid, -torch.inf)
        for index in range(1, count):
            farthest = torch.argmax(minimum, dim=1)
            selected[:, index] = farthest
            distance = torch.sum(
                (points - points[batch, farthest][:, None]) ** 2, dim=-1
            )
            distance = distance.masked_fill(~valid, -torch.inf)
            minimum = torch.minimum(minimum, distance)
        return selected[0], selected[1]

class Phase3BMatcher(Phase3AMatcher):

    def configure_phase3(self, profile: bool = True, detail_batch_size: int = 8) -> None:
        super().configure_phase3(profile, detail_batch_size)
        self.accel_backend = "phase3b-batched-v1-graph-coverage"

    def _graph_and_coverage_batch(
        self, infos: List[Dict[str, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not infos:
            raise ValueError("infos must not be empty")
        device = infos[0]["src"].device
        dtype = infos[0]["src"].dtype
        graph = torch.zeros(len(infos), device=device, dtype=dtype)
        coverage = torch.zeros(len(infos), device=device, dtype=dtype)
        buckets: Dict[int, List[Tuple[int, torch.Tensor]]] = {}
        for index, info in enumerate(infos):
            valid = torch.where(
                info["valid"]
                & (info["residual"] < self.inlier_threshold * 1.5)
            )[0]
            if valid.numel() < 3:
                continue
            if valid.numel() > self.proposal_graph_corr:
                valid = valid[
                    torch.topk(
                        info["weight"][valid], k=self.proposal_graph_corr
                    ).indices
                ]
            buckets.setdefault(int(valid.numel()), []).append((index, valid))

        for count, members in buckets.items():
            src = torch.stack([infos[index]["src"][valid] for index, valid in members])
            tgt = torch.stack([infos[index]["tgt"][valid] for index, valid in members])
            compatibility = (
                torch.abs(torch.cdist(src, src) - torch.cdist(tgt, tgt))
                < self.FS_TCD_thre
            ).float()
            degree = compatibility.sum(dim=-1)
            top_q = min(16, count)
            core = torch.topk(degree, k=top_q, dim=1).values.mean(dim=1) / max(
                float(count), 1.0
            )
            graph_values = 0.5 * core + 0.5 * compatibility.mean(dim=(1, 2))

            centered = src - src.mean(dim=1, keepdim=True)
            covariance = torch.matmul(centered.transpose(1, 2), centered) / max(
                count - 1, 1
            )
            eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
            coverage_values = torch.log1p(eigenvalues[:, -1] + eigenvalues[:, -2])
            output_indices = torch.tensor(
                [index for index, _ in members], device=device, dtype=torch.long
            )
            graph[output_indices] = graph_values
            coverage[output_indices] = coverage_values
        return graph, coverage

    def _final_metrics(
        self,
        candidates: torch.Tensor,
        infos: List[Dict[str, torch.Tensor]],
        match: Dict[str, torch.Tensor],
        pool: Dict[str, torch.Tensor],
        cheap_rrf: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with self._accel_scope("v1_final_metrics"):
            predicted = (
                torch.einsum(
                    "csij,bnj->csni", candidates[:, :, :3, :3], match["src_corr"]
                )
                + candidates[:, :, None, :3, 3]
            )
            residual = torch.norm(predicted - match["tgt_corr"][:, None], dim=-1)[0]
            threshold = self.inlier_threshold
            one_support = (
                0.25 * (residual < threshold * 0.5).float().sum(dim=-1)
                + 0.50 * (residual < threshold).float().sum(dim=-1)
                + 0.25 * (residual < threshold * 1.5).float().sum(dim=-1)
            )
            one_soft = torch.exp(-0.5 * (residual / threshold).square()).sum(dim=-1)

            guided_support = []
            residual_quality = []
            for info in infos:
                guided_support.append(
                    (info["weight"] * (info["residual"] < threshold).float()).sum()
                )
                valid_residual = info["residual"][info["valid"]]
                if valid_residual.numel() == 0:
                    residual_quality.append(torch.tensor(-1e6, device=residual.device))
                else:
                    residual_quality.append(-valid_residual.median())
            with self._accel_scope("v1_graph_and_coverage_batched"):
                graph, coverage = self._graph_and_coverage_batch(infos)

            mode = self._mode_support(
                candidates,
                pool["transforms"],
                cheap_rrf,
                pool["branch_ids"],
            )
            return {
                "one_support": one_support,
                "one_soft": one_soft,
                "guided_support": torch.stack(guided_support),
                "graph": graph,
                "mode": mode,
                "coverage": coverage,
                "residual_quality": torch.stack(residual_quality),
            }

class Phase3CMatcher(Phase3BMatcher):

    def configure_phase3(self, profile: bool = True, detail_batch_size: int = 8) -> None:
        super().configure_phase3(profile, detail_batch_size)
        self.accel_backend = "phase3c-batched-baseline-verification"
