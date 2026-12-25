from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from g2mreg.core.graph_batch import Phase3CMatcher

class Phase4Matcher(Phase3CMatcher):

    def configure_phase4(self, profile: bool = True, detail_batch_size: int = 8) -> None:
        super().configure_phase3(profile, detail_batch_size)
        self.accel_backend = "phase4-host-shortlist-dedup"

    @staticmethod
    def _append_unique_host(
        output: List[int], selected_set: set[int], order: List[int], limit: int
    ) -> None:

        for index in order:
            index = int(index)
            if index not in selected_set:
                output.append(index)
                selected_set.add(index)
                if len(output) >= limit:
                    return

    def _build_shortlist(
        self,
        metrics: Dict[str, torch.Tensor],
        branch_ids: torch.Tensor,
        base_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with self._accel_scope("shortlist_routing"):
            count = branch_ids.numel()
            selected: List[int] = []
            selected_set: set[int] = set()

            base_quality = metrics["count_10"][base_indices]
            anchor_num = min(self.proposal_base_anchor_keep, base_indices.numel())
            anchor_order = base_indices[
                torch.topk(base_quality, k=anchor_num, largest=True).indices
            ]
            self._append_unique_host(
                selected, selected_set, anchor_order.tolist(), anchor_num
            )

            for vector in metrics.values():
                keep = min(self.proposal_shortlist_per_metric, count)
                order = torch.argsort(vector, descending=True).tolist()
                self._append_unique_host(
                    selected,
                    selected_set,
                    order,
                    min(self.proposal_shortlist_max, len(selected) + keep),
                )

            for branch in torch.unique(branch_ids).tolist():
                members = torch.where(branch_ids == int(branch))[0]
                if members.numel() == 0:
                    continue
                keep = min(self.proposal_shortlist_per_branch, members.numel())
                order = members[
                    torch.topk(metrics["count_10"][members], k=keep).indices
                ].tolist()
                self._append_unique_host(
                    selected,
                    selected_set,
                    order,
                    min(self.proposal_shortlist_max, len(selected) + keep),
                )

            rrf = self._rrf(metrics)
            if len(selected) > self.proposal_shortlist_max:
                anchors = selected[:anchor_num]
                remaining = torch.tensor(
                    selected[anchor_num:], dtype=torch.long, device=branch_ids.device
                )
                need = self.proposal_shortlist_max - len(anchors)
                chosen = remaining[
                    torch.topk(rrf[remaining], k=need).indices
                ].tolist()
                selected = anchors + chosen
            elif len(selected) < self.proposal_shortlist_max:
                self._append_unique_host(
                    selected,
                    selected_set,
                    torch.argsort(rrf, descending=True).tolist(),
                    min(self.proposal_shortlist_max, count),
                )

            return (
                torch.tensor(selected, dtype=torch.long, device=branch_ids.device),
                anchor_order,
            )
