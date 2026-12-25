from __future__ import annotations

from typing import Dict
import math
import torch

from g2mreg.core.verification import Matcher as ProductionMatcher

FACTOR_NAMES = ("surface_curve", "reciprocal_surface", "unique_surface",
                "normal_surface", "signature_surface", "point_plane_surface",
                "topology_surface", "salient_surface")

class Matcher(ProductionMatcher):
    def configure_fusion(self, parameters: Dict[str, object]) -> None:
        self.fusion_parameters = dict(parameters)
        self.proposal_rrf_constant = float(parameters.get("rrf_kappa", self.proposal_rrf_constant))
        self.surface_group_weight = 1.0
        self.surface_surface_group_weight = float(parameters.get("geometry_group_weight", self.surface_surface_group_weight))
        self.verification_structure_group_weight = float(parameters.get("structure_group_weight", self.verification_structure_group_weight))
        self.fusion_metric_weights = dict(parameters.get("metric_weights", {}))
        self.fusion_manifold_weights = dict(parameters.get("manifold_weights", {}))
        self.fusion_partial_overlap_weights = tuple(parameters.get("partial_overlap_weights", ()))

    def _top_fraction_curve(self, evidence: torch.Tensor) -> torch.Tensor:
        weights = getattr(self, "fusion_partial_overlap_weights", ())
        if not weights:
            return super()._top_fraction_curve(evidence)
        n = int(evidence.numel()); values=[]
        for fraction, weight in zip((0.10, 0.20, 0.30), weights):
            k=min(n,max(4,int(math.ceil(n*fraction))))
            values.append(float(weight)*torch.topk(evidence,k=k).values.mean())
        return sum(values)

    def _rrf(self, metrics: Dict[str, torch.Tensor]) -> torch.Tensor:
        weights = getattr(self, "fusion_metric_weights", {})
        if not weights:
            return super()._rrf(metrics)
        first = next(iter(metrics.values()))
        total = torch.zeros_like(first, dtype=torch.float32)
        count = first.numel()
        for name, vector in metrics.items():
            safe = torch.nan_to_num(vector.float(), nan=-torch.inf)
            order = torch.argsort(safe, descending=True)
            ranks = torch.empty(count, dtype=torch.float32, device=vector.device)
            ranks[order] = torch.arange(1, count + 1, dtype=torch.float32, device=vector.device)
            total += float(weights.get(name, 1.0)) / (self.proposal_rrf_constant + ranks)
        return total

    def _detail_pose_metrics(self, candidate, level):
        metrics = super()._detail_pose_metrics(candidate, level)
        weights = getattr(self, "fusion_manifold_weights", {})
        if weights:
            terms, denom = [], 0.0
            for name in FACTOR_NAMES:
                weight = float(weights.get(name, 1.0))
                terms.append(weight * torch.log(metrics[name].clamp_min(1e-6)))
                denom += weight
            metrics["manifold_evidence"] = torch.exp(torch.stack(terms).sum() / max(denom, 1e-8))
        return metrics
