# Rigid fitting adapted from SC2-PCR++, see licenses/SC2-PCR-plusplus.txt
from __future__ import annotations
import torch
import torch as t
import numpy as np
import triton
import triton.language as tl
from g2mreg.utils.se3 import integrate_trans
from g2mreg.core.fusion import FACTOR_NAMES


def weighted_covariance(a, b, w):
    return t.bmm((a * w.unsqueeze(-1)).transpose(1, 2).contiguous(), b)


@triton.jit(do_not_specialize=["N", "K"])
def fps_kernel(X, first, Y, N, K, L: tl.constexpr):
    j = tl.arange(0, L)
    x = tl.load(X + j * 3, j < N, 0.0)
    y = tl.load(X + j * 3 + 1, j < N, 0.0)
    z = tl.load(X + j * 3 + 2, j < N, 0.0)
    best = tl.where(j < N, 1.0e30, -1.0)
    p = tl.load(first).to(tl.int32)
    for i in range(K):
        tl.store(Y + i, p)
        a = x - tl.load(X + 3 * p)
        b = y - tl.load(X + 3 * p + 1)
        c = z - tl.load(X + 3 * p + 2)
        best = tl.minimum(best, a * a + b * b + c * c)
        p = tl.argmax(best, axis=0)


def fps(x, k):
    if k >= len(x):
        return t.arange(len(x), device=x.device)
    first = ((x - x.mean(0, keepdim=True)) ** 2).sum(-1).argmax()
    out = t.empty(k, dtype=t.long, device=x.device)
    fps_kernel[(1,)](
        x.contiguous(),
        first,
        out,
        len(x),
        k,
        triton.next_power_of_2(len(x)),
        enable_fp_fusion=False,
        num_warps=16,
    )
    return out


def paired(m, x, y, k):
    return fps(x, k), fps(y, k)


@triton.jit(do_not_specialize=["N", "S"])
def geo_kernel(
    W,
    P,
    D,
    I,
    G,
    C,
    N,
    S,
    R: tl.constexpr,
    gate,
    B: tl.constexpr,
    L: tl.constexpr,
    F: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.arange(0, L)
    off = (i % S)[:, None] * R + j[None, :]
    mask = (i[:, None] < N) & (j[None, :] < R)
    a = tl.load(W + 3 * i, i < N, 0.0)[:, None] - tl.load(P + 3 * off, mask, 0.0)
    b = tl.load(W + 3 * i + 1, i < N, 0.0)[:, None] - tl.load(
        P + 3 * off + 1, mask, 0.0
    )
    c = tl.load(W + 3 * i + 2, i < N, 0.0)[:, None] - tl.load(
        P + 3 * off + 2, mask, 0.0
    )
    if F:
        r = tl.sqrt_rn(tl.fma(c, c, tl.fma(b, b, a * a)))
    else:
        r = tl.sqrt_rn(a * a + b * b + c * c)
    q = tl.div_rn(r, gate)
    cost = tl.where(mask, q * q + tl.load(D + off, mask, 0.0), float("inf"))
    val, k = tl.min(cost, axis=1, return_indices=True)
    tl.store(I + i, k, i < N)
    tl.store(C + i, val, i < N)
    tl.store(G + i, tl.max(tl.where(j[None, :] == k[:, None], r, 0.0), axis=1), i < N)


def fastgeo(w, p, d, g, f=True):
    s = w.shape[:2]
    i = t.empty(s, dtype=t.long, device=w.device)
    r = t.empty(s, device=w.device)
    c = t.empty_like(r)
    geo_kernel[(triton.cdiv(i.numel(), 8),)](
        w.contiguous(),
        p.contiguous(),
        d.contiguous(),
        i,
        r,
        c,
        i.numel(),
        s[1],
        p.shape[1],
        float(g),
        8,
        triton.next_power_of_2(p.shape[1]),
        f,
        enable_fp_fusion=False,
    )
    return c, i, r


def vectorgraph(self, infos):
    w = t.stack([x["weight"] for x in infos])
    valid = t.stack([x["valid"] for x in infos]) & (
        t.stack([x["residual"] for x in infos]) < self.inlier_threshold * 1.5
    )
    k = min(w.shape[1], self.proposal_graph_corr)
    idx = w.masked_fill(~valid, -1).topk(k, dim=1).indices
    mask = valid.gather(1, idx)
    n = mask.sum(1).float().clamp_min(1)
    x = infos[0]["src"][idx]
    y = t.stack([i["tgt"] for i in infos]).gather(1, idx[..., None].expand(-1, -1, 3))
    comp = (
        ((t.cdist(x, x) - t.cdist(y, y)).abs() < self.FS_TCD_thre)
        & mask[:, :, None]
        & mask[:, None, :]
    )
    core = comp.float().sum(-1).topk(16, dim=1).values.sum(1) / n.clamp_max(16) / n
    g = 0.5 * core + 0.5 * comp.float().sum((1, 2)) / n.square()
    z = x * mask[:, :, None]
    z = (z - z.sum(1, keepdim=True) / n[:, None, None]) * mask[:, :, None]
    vals = t.linalg.eigvalsh(
        (z.mT @ z) / (n - 1).clamp_min(1)[:, None, None]
    ).clamp_min(0)
    return g * (n >= 3), t.log1p(vals[:, -1] + vals[:, -2]) * (n >= 3)
    # end


def pack(self, x, y, d, k):
    if k not in d:
        score = d["likelihood"].masked_fill(~d["valid"], -1.0)
        val, idx = score.topk(min(k, score.size(1)), dim=1)
        d[k] = val, idx, d["best_index"].gather(1, idx)
    val, idx, j = d[k]

    def take(x, i):
        return self._as_batch(x, len(val)).gather(1, i[:, :, None].expand(-1, -1, 3))

    mask = val >= 0
    return take(x, idx), take(y, j), mask, mask.sum(1).float().clamp_min(1), val


def topology(self, x, y, d):
    a, b, mask, n, _ = pack(self, x, y, d, 96)
    ok = (
        ((t.cdist(a, a) - t.cdist(b, b)).abs() < self.surface_topology_threshold)
        & mask[:, None, :]
        & mask[:, :, None]
    )
    ok.diagonal(dim1=1, dim2=2).zero_()
    deg = ok.float().sum(-1) / n[:, None]
    return (
        0.5
        * (deg.sum(1) / n + deg.topk(16, dim=1).values.sum(1) / n.clamp_max(16))
        * (n >= 6)
    )


def coverage(self, x, y, d):
    a, b, mask, n, _ = pack(self, x, y, d, 128)

    def extent(z):
        z = z * mask[:, :, None]
        z = (z - z.sum(1, keepdim=True) / n[:, None, None]) * mask[:, :, None]
        vals = t.linalg.eigvalsh(
            (z.mT @ z) / (n - 1).clamp_min(1)[:, None, None]
        ).clamp_min(0.0)
        return t.sqrt(vals[:, -1] + vals[:, -2] + 1e-8)

    p, q = extent(a), extent(b)
    return (n >= 6) * t.minimum(p, q) / (t.maximum(p, q) + 1e-6)


def observability(self, x, y, d):
    a, b, mask, n, val = pack(self, x, y, d, 96)
    w = val.clamp_min(1e-8) * mask
    w = w / w.sum(1, keepdim=True).clamp_min(1e-8)
    z = a - (a * w[:, :, None]).sum(1, keepdim=True)
    z = (
        z
        / (z.square() * w[:, :, None]).sum((1, 2)).sqrt().clamp_min(1e-4)[:, None, None]
    )
    jac = t.cat([t.linalg.cross(z, b), b], -1)
    mat = (jac.mT * w[:, None]) @ jac
    mat = mat / mat.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1e-8)[:, None, None]
    obs = (6 * t.linalg.eigvalsh(mat).clamp_min(1e-8).log().mean(1).exp()).clamp(0, 1)
    span = ((1 - t.linalg.eigvalsh((b.mT * w[:, None]) @ b)[:, -1]) / (2 / 3)).clamp(
        0, 1
    )
    return obs * (n >= 8), span * (n >= 8)


@triton.jit(do_not_specialize=["N"])
def degree_kernel(
    X, Y, Offsets, Map, Out, N, Threshold, B: tl.constexpr, L: tl.constexpr
):
    group = tl.program_id(0)
    a = tl.load(Map + group * 2)
    start = tl.load(Map + group * 2 + 1)
    lo = tl.load(Offsets + a)
    hi = tl.load(Offsets + a + 1)
    i = lo + start + tl.arange(0, B)
    x = tl.load(X + 3 * i, i < hi, 0.0)
    y = tl.load(X + 3 * i + 1, i < hi, 0.0)
    z = tl.load(X + 3 * i + 2, i < hi, 0.0)
    u = tl.load(Y + 3 * i, i < hi, 0.0)
    v0 = tl.load(Y + 3 * i + 1, i < hi, 0.0)
    w = tl.load(Y + 3 * i + 2, i < hi, 0.0)
    count = tl.full((B,), 0, tl.int32)
    for k in range(0, tl.cdiv(hi - lo, L)):
        j = lo + k * L + tl.arange(0, L)
        dx = x[:, None] - tl.load(X + 3 * j, j < hi, 0.0)[None, :]
        dy = y[:, None] - tl.load(X + 3 * j + 1, j < hi, 0.0)[None, :]
        dz = z[:, None] - tl.load(X + 3 * j + 2, j < hi, 0.0)[None, :]
        du = u[:, None] - tl.load(Y + 3 * j, j < hi, 0.0)[None, :]
        dv = v0[:, None] - tl.load(Y + 3 * j + 1, j < hi, 0.0)[None, :]
        dw = w[:, None] - tl.load(Y + 3 * j + 2, j < hi, 0.0)[None, :]
        diff = tl.abs(
            tl.sqrt_rn(dx * dx + dy * dy + dz * dz)
            - tl.sqrt_rn(du * du + dv * dv + dw * dw)
        )
        count += tl.sum(((diff < Threshold) & (j[None, :] < hi)).to(tl.int32), axis=1)
    tl.store(Out + a * N + start + tl.arange(0, B), count, i < hi)


def fastbase(self, seeds, src, relax, descriptor, X, Y):
    rows = refine_batch(self, seeds, X, Y)
    T = t.cat(rows)
    p = (T[:, :3, :3] @ src.mT + T[:, :3, 3:4]).mT
    d = (p[:, :, None] - relax).norm(dim=-1)
    valid = (d <= self.inlier_threshold).any(-1)
    best = (descriptor + 2 * (d > 1.5 * self.inlier_threshold).float()).min(-1).indices
    sizes = valid.sum(1)
    ix, j = valid.nonzero(as_tuple=True)
    a = src[0, j]
    b = relax[0, j, best[ix, j]]
    offsets = t.nn.functional.pad(sizes.cumsum(0), (1, 0)).int()
    N = valid.size(1)
    device = p.device
    res = t.zeros(valid.shape, device=device)
    groups = [(k, s) for k, n in enumerate(sizes.tolist()) for s in range(0, n, 64)]
    if groups:
        jobs = t.tensor(groups, dtype=t.int32, device=device)
        degree_kernel[(len(groups),)](
            a, b, offsets, jobs, res, N, self.FS_TCD_thre, 64, 64
        )
    q = self.rco_selector_top_degree
    score = res.topk(q, dim=1).values.sum(1) / sizes.clamp(1, q)
    score[sizes < self.rco_min_refine_inliers] = 0
    return rows[int(score.argmax())]


def pair_scores(infos, threshold, exact=False):
    w, res, valid = [
        t.stack([x[k] for x in infos]) for k in ("weight", "residual", "valid")
    ]
    values = w * (res < threshold).float()
    support = t.stack([r.sum() for r in values.unbind()]) if exact else values.sum(1)
    count = valid.sum(1)
    ordered = res.masked_fill(~valid, t.inf).sort(dim=1).values
    lower = ((count - 1).clamp_min(0) // 2).unsqueeze(1)
    quality = -ordered.gather(1, lower).squeeze(1)
    return support, quality.masked_fill(count == 0, -1e6)


def refine_batch(self, seeds, src, tgt):
    threshold = 0.1 if self.inlier_threshold == 0.1 else 1.2
    T = seeds[0].clone()
    eye = t.eye(4, dtype=T.dtype, device=T.device)
    T = t.where(T.isfinite().all((1, 2))[:, None, None], T, eye)
    warped = (T[:, :3, :3] @ src.transpose(1, 2) + T[:, :3, 3:4]).transpose(1, 2)
    dist = t.norm(warped - tgt, dim=-1)
    mask = dist < threshold
    counts = mask.sum(1).tolist()
    rows = mask.nonzero(as_tuple=True)[1].split(counts)
    groups = {}
    for i, n in enumerate(counts):
        if n >= self.rco_min_refine_inliers:
            groups.setdefault(n, []).append(i)
    if not groups:
        return list(T.split(1))
    packed = []
    indices = []
    for n, b in groups.items():
        ix = t.stack([rows[i] for i in b])
        a = src[0, ix]
        y = tgt[0, ix]
        w = 1.0 / (1.0 + (dist[b].gather(1, ix) / threshold).square())
        den = w.sum(1, keepdim=True)[:, :, None] + 1e-6
        c = (a * w[:, :, None]).sum(1, keepdim=True) / den
        d = (y * w[:, :, None]).sum(1, keepdim=True) / den
        packed.append((weighted_covariance(a - c, y - d, w), c, d))
        indices.extend(b)
    cov, c, d = [t.cat(v) for v in zip(*packed)]
    # Same CPU solver on independent 1x3x3 inputs, with coalesced transfers.
    decomp = [t.svd(mat) for mat in cov.cpu().split(1)]
    u = t.cat([q.U for q in decomp]).to(T.device)
    v = t.cat([q.V for q in decomp]).to(T.device)
    correction = t.eye(3, device=T.device)[None].repeat(len(indices), 1, 1)
    correction[:, 2, 2] = t.det(v @ u.transpose(1, 2))
    R = v @ correction @ u.transpose(1, 2)
    h = d.transpose(1, 2) - R @ c.transpose(1, 2)
    new = integrate_trans(R, h)
    idx = t.tensor(indices, device=T.device)
    T[idx] = t.where(new.isfinite().all((1, 2))[:, None, None], new, T[idx])
    return list(T.split(1))


def rigid_transform_3d(A, B, weights=None, weight_threshold=0):
    bs = A.shape[0]
    if weights is None:
        weights = torch.ones_like(A[:, :, 0])
    weights[weights < weight_threshold] = 0

    centroid_A = torch.sum(A * weights[:, :, None], dim=1, keepdim=True) / (
        torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6
    )
    centroid_B = torch.sum(B * weights[:, :, None], dim=1, keepdim=True) / (
        torch.sum(weights, dim=1, keepdim=True)[:, :, None] + 1e-6
    )

    Am = A - centroid_A
    Bm = B - centroid_B

    H = weighted_covariance(Am, Bm, weights)

    U, S, Vt = torch.svd(H.cpu())
    U, S, Vt = U.to(weights.device), S.to(weights.device), Vt.to(weights.device)
    delta_UV = torch.det(Vt @ U.permute(0, 2, 1))
    eye = torch.eye(3)[None, :, :].repeat(bs, 1, 1).to(A.device)
    eye[:, -1, -1] = delta_UV
    R = Vt @ eye @ U.permute(0, 2, 1)
    t = centroid_B.permute(0, 2, 1) - R @ centroid_A.permute(0, 2, 1)

    return integrate_trans(R, t)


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
        info = self._conditioned_matches_batch(current, match, source_indices, gate)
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

        source_batch = info["src"][None].expand(current.shape[0], -1, -1)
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
        usable = (valid_count >= self.rco_min_refine_inliers) & torch.isfinite(
            candidate
        ).all(dim=-1).all(dim=-1)
        current = torch.where(usable[:, None, None], candidate, current)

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
    desc_norm = (descriptor - descriptor[:, :1]) / (
        descriptor[:, -1:] - descriptor[:, :1] + 1e-6
    )
    best_cost, best_rank, best_geo = fastgeo(
        warped, relaxed, self.proposal_descriptor_weight * desc_norm, gate
    )
    candidate_count, source_count = best_rank.shape
    relaxed_expanded = relaxed[None].expand(candidate_count, -1, -1, -1)
    best_target = torch.gather(
        relaxed_expanded,
        2,
        best_rank[:, :, None, None].expand(-1, -1, 1, 3),
    ).squeeze(2)
    target_ids = relaxed_target_ids[None].expand(candidate_count, -1, -1)
    best_target_id = torch.gather(target_ids, 2, best_rank[:, :, None]).squeeze(2)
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
        torch.exp(-0.5 * (best_geo / max(float(self.inlier_threshold), 1e-6)).square())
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
    chosen_multiplicity = torch.gather(multiplicity, 1, best_target_id)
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
            torch.einsum("csij,bnj->csni", candidates[:, :, :3, :3], match["src_corr"])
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

        guided_support, residual_quality = pair_scores(infos, threshold)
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
            "guided_support": guided_support,
            "graph": graph,
            "mode": mode,
            "coverage": coverage,
            "residual_quality": residual_quality,
        }


def _detail_pose_metrics_batch(
    self, candidates: torch.Tensor, level
) -> Dict[str, torch.Tensor]:
    src, tgt = level["src"], level["tgt"]
    count = int(candidates.shape[0])
    rotation = candidates[:, :3, :3]
    translation = candidates[:, :3, 3]
    warped = torch.einsum("bij,nj->bni", rotation, src["points"]) + translation[:, None]
    warped_normal = torch.einsum("bij,nj->bni", rotation, src["normal"])
    target_points = tgt["points"][None].expand(count, -1, -1)
    distance = torch.cdist(warped, target_points)
    forward = self._attention_direction_batch_exact(
        distance,
        warped,
        target_points,
        src["signature"],
        tgt["signature"],
        warped_normal,
        tgt["normal"],
        src["saliency"],
        tgt["saliency"],
    )
    reverse = self._attention_direction_batch_exact(
        distance.transpose(1, 2),
        target_points,
        warped,
        tgt["signature"],
        src["signature"],
        tgt["normal"],
        warped_normal,
        tgt["saliency"],
        src["saliency"],
    )
    forward_curve = self._top_fraction_curve_batch(forward["likelihood"])
    reverse_curve = self._top_fraction_curve_batch(reverse["likelihood"])
    surface = (
        2.0 * forward_curve * reverse_curve / (forward_curve + reverse_curve + 1e-8)
    )
    reciprocal = 0.5 * (forward["reciprocal"].mean(1) + reverse["reciprocal"].mean(1))
    uniqueness = 0.5 * (
        forward["unique_weight"].mean(1) + reverse["unique_weight"].mean(1)
    )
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
    concentration = 0.5 * (
        forward["concentration"].mean(1) + reverse["concentration"].mean(1)
    )
    with self._accel_scope("topology_batched"):
        topology_t = 0.5 * (
            self._topology_batch(warped, tgt["points"], forward)
            + self._topology_batch(tgt["points"], warped, reverse)
        )
    coverage_t = coherence_t = observability_t = normal_span_t = torch.zeros_like(
        topology_t
    )
    salient = 0.5 * (
        (forward["likelihood"] * forward["saliency"]).mean(1)
        + (reverse["likelihood"] * reverse["saliency"]).mean(1)
    )
    strict = 0.5 * (
        (forward["geometric"] < self.inlier_threshold * 0.5).float().mean(1)
        + (reverse["geometric"] < self.inlier_threshold * 0.5).float().mean(1)
    )
    factors = [
        surface,
        reciprocal,
        uniqueness,
        normal,
        shape,
        point_plane,
        topology_t,
        salient,
    ]
    manifold = torch.exp(
        torch.stack(
            [torch.log(value.clamp_min(1e-6)) for value in factors], dim=1
        ).mean(dim=1)
    )
    structural = torch.exp(
        torch.stack(
            [
                torch.log(coherence_t.clamp_min(1e-6)),
                torch.log(observability_t.clamp_min(1e-6)),
                torch.log(normal_span_t.clamp_min(1e-6)),
            ],
            dim=1,
        ).mean(dim=1)
    )

    def directional(direction):
        directional_factors = [
            self._top_fraction_curve_batch(direction["likelihood"]),
            direction["reciprocal"].mean(1),
            direction["unique_weight"].mean(1),
            torch.exp(-direction["normal"].mean(1) / self.surface_normal_sigma),
            torch.exp(-direction["shape"].mean(1) / self.surface_signature_sigma),
            torch.exp(
                -direction["point_plane"].mean(1) / self.surface_point_plane_sigma
            ),
        ]
        return torch.exp(
            torch.stack(
                [torch.log(value.clamp_min(1e-6)) for value in directional_factors],
                dim=1,
            ).mean(dim=1)
        )

    forward_surface, reverse_surface = directional(forward), directional(reverse)
    bidirectional = (
        2.0
        * forward_surface
        * reverse_surface
        / (forward_surface + reverse_surface + 1e-8)
    )
    certificate = torch.exp(
        torch.stack(
            [
                torch.log(topology_t.clamp_min(1e-6)),
                torch.log(coherence_t.clamp_min(1e-6)),
                torch.log(observability_t.clamp_min(1e-6)),
            ],
            dim=1,
        ).mean(dim=1)
    )
    metrics = {
        "manifold_evidence": manifold,
        "surface_curve": surface,
        "reciprocal_surface": reciprocal,
        "unique_surface": uniqueness,
        "normal_surface": normal,
        "signature_surface": shape,
        "point_plane_surface": point_plane,
        "topology_surface": topology_t,
        "coverage_surface": coverage_t,
        "salient_surface": salient,
        "strict_surface": strict,
        "overlap_coherence": coherence_t,
        "observability_surface": observability_t,
        "normal_span_surface": normal_span_t,
        "structural_evidence": structural,
        "_diag_oneway_surface": forward_surface,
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


def install(m, c):
    methods = dict(
        _guided_refine_batch=_guided_refine_batch,
        _conditioned_matches_batch=_conditioned_matches_batch,
        _topology_batch=topology,
        _coverage_batch=coverage,
        _observability_batch=observability,
        _graph_and_coverage_batch=vectorgraph,
        _farthest_point_indices_pair=paired,
        _final_metrics=_final_metrics,
        select_best_trans=fastbase,
    )
    if c.get("prune"):
        methods["_detail_pose_metrics_batch"] = _detail_pose_metrics_batch
    for key, fn in methods.items():
        setattr(m, key, fn.__get__(m))
