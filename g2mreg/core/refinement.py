from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch

from g2mreg.core.shortlist import Phase4Matcher
from g2mreg.utils.se3 import integrate_trans, transform

FS_TCD_MAX_BATCH_ELEMENTS = 32_000_000

class Phase5AMatcher(Phase4Matcher):

    def configure_phase5(self, profile: bool = True, detail_batch_size: int = 8) -> None:
        super().configure_phase4(profile, detail_batch_size)
        self.accel_backend = "phase5a-hybrid-baseline-svd-transfer"

    @staticmethod
    def _fs_tcd_hypothesis_chunk_size(valid_count: int, group_count: int) -> int:
        matrix_elements = max(1, int(valid_count) * int(valid_count))
        return max(
            1,
            min(
                int(group_count),
                FS_TCD_MAX_BATCH_ELEMENTS // matrix_elements,
            ),
        )

    def _baseline_refine_once_hybrid(
        self,
        seed_trans: torch.Tensor,
        src_keypts: torch.Tensor,
        tgt_keypts: torch.Tensor,
    ) -> List[torch.Tensor]:
        refined = []
        pending: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        threshold = 0.10 if self.inlier_threshold == 0.10 else 1.2
        for index in range(int(seed_trans.shape[1])):
            current = seed_trans[:, index].clone()
            if not torch.isfinite(current).all():
                current = torch.eye(4, dtype=src_keypts.dtype, device=src_keypts.device)[None]
            warped = transform(src_keypts, current)
            distances = torch.norm(warped - tgt_keypts, dim=-1)
            inliers = (distances < threshold)[0]
            inlier_num = int(inliers.sum().item())
            refined.append(current)
            if inlier_num < self.rco_min_refine_inliers:
                continue

            source = src_keypts[:, inliers, :]
            target = tgt_keypts[:, inliers, :]
            weights = 1.0 / (1.0 + (distances[:, inliers] / threshold).square())
            weights[weights < 0] = 0
            centroid_source = torch.sum(
                source * weights[:, :, None], dim=1, keepdim=True
            ) / (torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6)
            centroid_target = torch.sum(
                target * weights[:, :, None], dim=1, keepdim=True
            ) / (torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6)
            source_centered = source - centroid_source
            target_centered = target - centroid_target
            weight_matrix = torch.diag_embed(weights)
            covariance = (
                source_centered.permute(0, 2, 1)
                @ weight_matrix
                @ target_centered
            )
            pending.append((index, covariance, centroid_source, centroid_target))

        if not pending:
            return refined
        with self._accel_scope("baseline_svd_coalesced_transfer"):
            covariance_cpu = torch.cat([value[1] for value in pending], dim=0).cpu()
            cpu_decompositions = [
                torch.svd(covariance_cpu[row : row + 1])
                for row in range(int(covariance_cpu.shape[0]))
            ]
            all_u = torch.cat([value[0] for value in cpu_decompositions], dim=0).to(seed_trans.device)
            all_s = torch.cat([value[1] for value in cpu_decompositions], dim=0).to(seed_trans.device)
            all_v = torch.cat([value[2] for value in cpu_decompositions], dim=0).to(seed_trans.device)
            del all_s
            for row, (index, _, centroid_source, centroid_target) in enumerate(pending):
                u = all_u[row : row + 1]
                vt = all_v[row : row + 1]
                delta = torch.det(vt @ u.permute(0, 2, 1))
                eye = torch.eye(3)[None, :, :].repeat(1, 1, 1).to(seed_trans.device)
                eye[:, -1, -1] = delta
                rotation = vt @ eye @ u.permute(0, 2, 1)
                translation = (
                    centroid_target.permute(0, 2, 1)
                    - rotation @ centroid_source.permute(0, 2, 1)
                )
                candidate = integrate_trans(rotation, translation)
                if torch.isfinite(candidate).all():
                    refined[index] = candidate
        return refined

    def select_best_trans(
        self,
        seed_trans: torch.Tensor,
        src_keypts: torch.Tensor,
        relax_match_points: torch.Tensor,
        relax_distance: torch.Tensor,
        src_keypts_corr: torch.Tensor,
        tgt_keypts_corr: torch.Tensor,
        candidate_prior: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with self._accel_scope("baseline_pose_selection"):
            if seed_trans.shape[1] < 1:
                raise ValueError("At least one transformation hypothesis is required.")
            device = seed_trans.device
            count = int(seed_trans.shape[1])
            refined_rows = self._baseline_refine_once_hybrid(
                seed_trans, src_keypts_corr, tgt_keypts_corr
            )
            usable_rows = [
                index for index, refined in enumerate(refined_rows)
                if bool(torch.isfinite(refined).all())
            ]
            scores = torch.full((count,), -torch.inf, dtype=seed_trans.dtype, device=device)
            if usable_rows:
                usable_index = torch.tensor(usable_rows, device=device, dtype=torch.long)
                refined = torch.cat([refined_rows[index] for index in usable_rows], dim=0)
                source = src_keypts.expand(len(usable_rows), -1, -1)
                relaxed = relax_match_points.expand(len(usable_rows), -1, -1, -1)
                descriptor = relax_distance.expand(len(usable_rows), -1, -1)
                with self._accel_scope("baseline_verification_batched"):
                    warped = torch.matmul(
                        refined[:, :3, :3], source.permute(0, 2, 1)
                    ) + refined[:, :3, 3:4]
                    warped = warped.permute(0, 2, 1)
                    cross_dist = torch.norm(warped[:, :, None] - relaxed, dim=-1)
                    valid = (cross_dist <= self.inlier_threshold).any(dim=-1)
                    nearest = (
                        descriptor + 2.0 * (cross_dist > self.inlier_threshold * 1.5).float()
                    ).min(dim=-1).indices
                    groups: Dict[int, List[Tuple[int, torch.Tensor]]] = {}
                    for local_row in range(len(usable_rows)):
                        row_ids = torch.where(valid[local_row])[0]
                        if row_ids.numel() < self.rco_min_refine_inliers:
                            scores[usable_index[local_row]] = 0.0
                            continue
                        groups.setdefault(int(row_ids.numel()), []).append((local_row, row_ids))
                    for valid_count, members in groups.items():
                        chunk_size = self._fs_tcd_hypothesis_chunk_size(
                            valid_count, len(members)
                        )
                        for begin in range(0, len(members), chunk_size):
                            chunk = members[begin : begin + chunk_size]
                            source_group = torch.stack([
                                src_keypts[0, row_ids] for _, row_ids in chunk
                            ])
                            target_group = torch.stack([
                                relax_match_points[
                                    0, row_ids, nearest[local_row, row_ids]
                                ]
                                for local_row, row_ids in chunk
                            ])
                            compatibility = (
                                torch.abs(
                                    torch.cdist(source_group, source_group)
                                    - torch.cdist(target_group, target_group)
                                ) < self.FS_TCD_thre
                            ).float()
                            degree = compatibility.sum(dim=-1)
                            top_q = min(
                                self.rco_selector_top_degree,
                                int(degree.shape[-1]),
                            )
                            values = torch.topk(
                                degree, k=top_q, dim=-1
                            ).values.mean(dim=-1)
                            output_index = torch.tensor(
                                [usable_rows[local_row] for local_row, _ in chunk],
                                device=device,
                                dtype=torch.long,
                            )
                            scores[output_index] = values
            if candidate_prior is not None:
                finite = torch.isfinite(scores)
                scores = torch.where(finite, scores + 0.05 * candidate_prior, scores)
            winner = int(torch.argmax(scores).item())
            self.last_diagnostics["selector_candidate_scores"] = scores.detach().cpu().tolist()
            self.last_diagnostics["selector_best_fitness"] = float(scores[winner].item())
            return refined_rows[winner]
