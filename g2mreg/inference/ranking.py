import numpy as np
import torch as t
from g2mreg.core.fusion import FACTOR_NAMES

K = (
    "one_support one_soft guided_support graph coverage residual_quality "
    "manifold_evidence surface_curve reciprocal_surface unique_surface normal_surface signature_surface "
    "point_plane_surface topology_surface coverage_surface salient_surface strict_surface "
    "overlap_coherence observability_surface normal_span_surface structural_evidence"
).split()
drop = {"unique_surface", "reciprocal_surface", "guided_support"}
names = [k for k in K if k not in drop]


def fuse(X, T, cfg):
    mw = cfg["manifold_weights"]
    factors = [k for k in FACTOR_NAMES if k not in drop]
    a = t.stack([mw[k] * X[K.index(k)].clamp_min(1e-6).log() for k in factors], -1)
    M = (a.sum(-1) / sum(mw[k] for k in factors)).exp()
    Z = t.stack([M if k == "manifold_evidence" else X[K.index(k)] for k in names])
    return Z, rank(Z, T, cfg), None


def rank(Z, T, cfg):
    val, o = Z.sort(descending=True)
    n = len(T)
    seq = t.arange(1, n + 1, device=Z.device).expand_as(o)
    lo = t.where(val != val.roll(1, -1), seq, 0)
    lo[:, 0] = 1
    hi = t.where(val != val.roll(-1, -1), seq, n)
    hi[:, -1] = n
    mid = (lo.cummax(-1).values + hi.flip(-1).cummin(-1).values.flip(-1)) * 0.5
    ranks = t.empty_like(val).scatter_(-1, o, mid)
    ranks[val[:, 0] == val[:, -1]] = t.inf
    c = [
        cfg["metric_weights"].get(k, 1.0) / (20.0 + r)
        for k, r in zip(names, ranks)
        if k not in ["one_support", "surface_curve"]
    ]
    s = 1.3 * sum(c[:4]) + sum(c[4:12]) + 1.1 * sum(c[12:])
    return s


def order(s, T):
    return np.lexsort((*T.reshape(len(T), 16).T[::-1], -s))


def nms(m, T, protected, priority, limit):
    R = T[:, :3, :3].flatten(1)
    cos = (R @ R.T - 1) * 0.5
    close = (cos > np.cos(np.deg2rad(m.proposal_mode_rotation_sigma_deg))) & (
        t.cdist(T[:, :3, 3], T[:, :3, 3], compute_mode="donot_use_mm_for_euclid_dist")
        < m.proposal_mode_translation_sigma
    )
    close.fill_diagonal_(True)
    near = close.cpu().numpy()
    keep = list(dict.fromkeys(protected))
    blocked = near[keep].any(0)
    order = list(dict.fromkeys(priority))
    for j in order:
        if len(keep) >= limit:
            break
        if not blocked[j]:
            keep.append(j)
            blocked |= near[j]
    chosen = set(keep)
    keep.extend([j for j in order if j not in chosen][: max(0, limit - len(keep))])
    assert len(keep) == min(limit, len(T)) and len(keep) == len(set(keep))
    return t.tensor(keep, device=T.device)


def prescreen(m, pool, limits):
    cheap = m._cheap_metrics(pool["residual"])
    n = min(limits[0], len(pool["branch_ids"]))
    keys = "proposal_shortlist_max proposal_base_anchor_keep proposal_shortlist_per_metric proposal_shortlist_per_branch".split()
    prior = [getattr(m, k) for k in keys]
    try:
        for k, x in zip(keys, limits):
            setattr(m, k, min(n, x))
        sel, _ = m._build_shortlist(cheap, pool["branch_ids"], pool["base_indices"])
    finally:
        for k, x in zip(keys, prior):
            setattr(m, k, x)
    assert len(sel) == len(sel.unique()) == n
    return sel, pool["transforms"][0, sel]


def merge(items, order):
    return {k: t.cat([d[k] for d in items])[order] for k in items[0]}


def selector(m, g, v, co, win):
    cr = m._rrf(co)
    pq = (
        t.stack([v.argsort(descending=True), cr.argsort(descending=True)], 1)
        .flatten()
        .tolist()
    )
    before = m._detail_candidate_indices(v, co, win).tolist()
    return nms(m, g, [0, win, *pq[:2]], before + pq, m.limit)
