import numpy as np
import torch as t
from scipy.stats import rankdata
from time import perf_counter as now
from g2mreg.utils.seed import set_seed
from g2mreg.core.factory import build_matcher
from . import ranking as v, accel
from .icp import tail

BUDGET = {
    "indoor": {
        "Fast": {
            "k": 256,
            "seeds": 0,
            "gn": 96,
            "mode": "nms",
            "g": 2,
            "sources": 2048,
            "detail": 32,
            "sample": 384,
            "local": 20,
            "attention": 8,
            "keep": 2,
            "it": 1,
            "icp": 4,
            "fraction": 1,
            "bidir": 0,
            "bpoints": 8000,
            "terms": 16,
            "engine": 111,
            "early": False,
            "anchors": 8,
        },
        "Full": {
            "k": 256,
            "seeds": 0,
            "gn": 256,
            "mode": "prefix",
            "g": 3,
            "sources": 2048,
            "detail": 64,
            "sample": 512,
            "local": 20,
            "attention": 8,
            "keep": 6,
            "it": 2,
            "icp": 5,
            "fraction": 1,
            "bidir": 0,
            "bpoints": 8000,
            "terms": 16,
            "engine": 111,
            "early": False,
        },
    },
    "outdoor": {
        "Fast": {
            "k": 256,
            "seeds": 64,
            "gn": 64,
            "mode": "prefix",
            "g": 1,
            "sources": 2048,
            "detail": 12,
            "sample": 128,
            "local": 20,
            "attention": 8,
            "keep": 0,
            "it": 0,
            "icp": 3,
            "fraction": 1,
            "bidir": 0,
            "bpoints": 8000,
            "terms": 6,
            "engine": 111,
            "early": False,
            "anchors": 4,
            "prune": True,
        },
        "Full": {
            "k": 256,
            "seeds": 0,
            "gn": 256,
            "mode": "prefix",
            "g": 3,
            "sources": 2048,
            "detail": 32,
            "sample": 512,
            "local": 20,
            "attention": 8,
            "keep": 6,
            "it": 2,
            "icp": 5,
            "fraction": 1,
            "bidir": 32,
            "bpoints": 8000,
            "terms": 16,
            "engine": 111,
            "early": False,
        },
    },
}


def setup(cfg, descriptor, variant="Full"):
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = False
    c = BUDGET["outdoor" if cfg["dataset"] == "kitti" else "indoor"][variant]
    m = build_matcher(cfg, descriptor)
    m.settings = cfg
    m.budget = c

    for key, name in [
        ("seeds", "proposal_base_seed_budget"),
        ("g", "proposal_refine_iterations"),
        ("sources", "proposal_verify_source_limit"),
        ("sample", "surface_detail_points"),
        ("local", "surface_local_k"),
        ("attention", "surface_attention_k"),
        ("keep", "verification_polish_keep"),
        ("it", "verification_polish_iterations"),
        ("detail", "limit"),
    ]:
        setattr(m, name, c[key])
    m.proposal_base_anchor_keep = c.get("anchors", 50)
    m.surface_coarse_points = min(c["sample"], 256)
    m.verification_enable_surface_polish = bool(c["keep"] and c["it"])
    if c["engine"] or c["early"]:
        accel.install(m, c)
    return m


@t.inference_mode()
def run(m, data, c, profile=False):
    events = []

    def mark(k):
        if profile:
            e = t.cuda.Event(enable_timing=True)
            e.record()
            events.append((k, e))

    out = m.inlier_threshold > 0.2
    t.cuda.synchronize()
    t.cuda.reset_peak_memory_stats()
    start = now()
    mark("start")
    set_seed(51)
    m.last_diagnostics = {}
    m.configure_production_profile(False)
    inputs = [x[None].cuda() for x in data]
    mark("setup_H2D")
    h = m._match_pair_proposal(*inputs)
    mark("matching_corr")
    pool = m._generate_pool(h["src_corr"], h["tgt_corr"])
    generated = len(pool["branch_ids"])
    mark("generation")
    raw, P = v.prescreen(m, pool, [256, 160, 52, 26])
    del pool
    P = P[: c["k"]]
    raw = raw[: len(P)]
    pred = (
        t.einsum("sij,bnj->bsni", P[:, :3, :3], h["src_corr"]) + P[None, :, None, :3, 3]
    )
    cheap = m._cheap_metrics((pred - h["tgt_corr"][:, None]).norm(dim=-1))
    r = m._rrf(cheap)
    initial = P
    if c["gn"] < len(P):
        ix = t.arange(c["gn"], device=P.device)
        if c["mode"] == "top":
            ix = r.argsort(descending=True)[: c["gn"]]
        if c["mode"] == "nms":
            o = r.argsort(descending=True).tolist()
            ix = v.nms(m, P, o[:1], o, c["gn"])
        P = P[ix]
        raw = raw[ix]
        cheap = {k: z[ix] for k, z in cheap.items()}
        r = r[ix]
    bank = t.arange(len(P) + 1, device=P.device)
    ids = bank[:-1]
    short, anchor = m._build_shortlist(cheap, t.zeros_like(ids), ids)
    first = t.cat([bank[:1], short + 1])
    rest = bank[~t.isin(bank, first)]
    order = t.cat([first, rest]).argsort()
    mark("prescreen")
    base = m.select_best_trans(
        P[anchor][None],
        h["src_keypts"],
        h["relax_points"],
        h["relax_distance"],
        h["src_corr"],
        h["tgt_corr"],
    )
    base = m.post_refinement(base, h["src_corr"], h["tgt_corr"], 3)
    mark("baseline")
    init = t.cat([base, P])
    conf = m._source_confidence(h["relax_distance"], h["mutual"])
    src = conf.topk(min(m.proposal_verify_source_limit, len(conf))).indices
    poses = []
    metrics = []
    for ix in [first, *rest.split(64)]:
        if not len(ix):
            continue
        T, infos = m._guided_refine_batch(init[ix][None], h, src)
        mark("guided_refine")
        poses.append(T[0])
        metrics.append(
            m._final_metrics(
                T, infos, h, dict(transforms=P[None], branch_ids=t.zeros_like(ids)), r
            )
        )
        mark("graph_metrics")
    guided = t.cat(poses)[order]
    scores = v.merge(metrics, order)
    v1 = m._rrf(scores)
    win = m._guarded_choice(scores, v1)[0]
    mark("graph_metrics")
    state = m._prepare_geometry_state(h)
    mark("geometry")
    co = v.merge(
        [
            m._evaluate_coarse_candidates_batch(guided[ix][None], state)
            for ix in (first, rest)
            if len(ix)
        ],
        order,
    )
    mark("coarse")
    di = v.selector(m, guided, v1, co, win)
    mark("diversity")
    m.accel_profile_enabled = profile
    d = m._detail_pose_metrics_batch(guided[di], state["detail"])
    m.accel_profile_enabled = False
    mark("detail")
    final, _, pp = m._build_polished_candidates(guided[di], v1[di], d, state["detail"])
    parents = t.cat([di, di[pp]])
    if pp:
        for k in d:
            d[k] = t.cat([d[k], t.stack([z[k] for _, z in m._accel_post_metric_queue])])
    mark("polish")
    X = t.stack([scores[k][parents] if k in scores else d[k] for k in v.K])
    Z, s, w = v.fuse(X, final, m.settings["fusion"])
    if c["terms"] == 6:
        z = (
            Z[
                [
                    v.names.index(k)
                    for k in (
                        "one_soft",
                        "coverage",
                        "residual_quality",
                        "manifold_evidence",
                        "topology_surface",
                        "salient_surface",
                    )
                ]
            ]
            .cpu()
            .numpy()
        )
        weights = np.array([1.3] * 3 + [1.0] * 3)
        weights[z.max(1) == z.min(1)] = 0
        s = (weights[:, None] / (20 + rankdata(-z, axis=1))).sum(0)
    else:
        s = s.cpu().numpy()
    ranked = v.order(s, final.cpu().numpy())
    mark("fusion")
    pose, w = tail(final, ranked, h, c, out, mark)
    mark("D2H")
    t.cuda.synchronize()
    ms = (now() - start) * 1000
    timing = {}
    if profile:
        for (_, a), (k, b) in zip(events, events[1:]):
            timing[k] = timing.get(k, 0) + a.elapsed_time(b)
        timing["structure"] = sum(
            a.elapsed_time(b)
            for k, a, b in m._accel_events
            if k in ("overlap_coherence_batched", "observability_normal_span_batched")
        )
        timing["detail"] -= timing["structure"]
        timing["other"] = ms - sum(timing.values())
    return dict(
        pose=pose,
        w=w,
        initial=initial,
        pre=P,
        raw=raw,
        guided=guided,
        parents=parents,
        final=final,
        ms=ms,
        peak=t.cuda.max_memory_allocated() / 2**20,
        generated=generated,
        **timing
    )
