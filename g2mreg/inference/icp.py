import numpy as np
import torch as t

from .ranking import order as rank_order
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N", "M"])
def closest(Q, Y, I, N, M, B: tl.constexpr, L: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(Q + 3 * i, i < N, 0.0)
    y = tl.load(Q + 3 * i + 1, i < N, 0.0)
    z = tl.load(Q + 3 * i + 2, i < N, 0.0)
    best = tl.full((B,), 1e30, tl.float32)
    ids = tl.full((B,), 0, tl.int32)
    for a in range(0, tl.cdiv(M, L)):
        j = a * L + tl.arange(0, L)
        u = tl.load(Y + 3 * j, j < M, 0.0)
        w = tl.load(Y + 3 * j + 1, j < M, 0.0)
        h = tl.load(Y + 3 * j + 2, j < M, 0.0)
        dx = x[:, None] - u[None, :]
        dy = y[:, None] - w[None, :]
        dz = z[:, None] - h[None, :]
        dd = tl.where(j[None, :] < M, dx * dx + dy * dy + dz * dz, 1e30)
        val, k = tl.min(dd, axis=1, return_indices=True)
        ids = tl.where(val < best, k + a * L, ids)
        best = tl.minimum(val, best)
    tl.store(I + i, ids, i < N)


def nn(q, y):
    out = t.empty(q.shape[:-1], device=q.device, dtype=t.int32)
    closest[(triton.cdiv(out.numel(), 64),)](
        q.contiguous(), y.contiguous(), out, out.numel(), len(y), 64, 64
    )
    return out.long()


def normals(y):
    z = []
    for x in y.split(1024):
        ii = t.cdist(x, y).topk(16, largest=False).indices
        p = y[ii]
        p = p - p.mean(1, keepdim=True)
        z.append(t.linalg.eigh(p.mT @ p).eigenvectors[:, :, 0])
    return t.cat(z)


def step(T, p, q, normal, mode, rad, trimmed=False):
    # Solve incremental rigid transform in target frame with double precision sums.
    pp = p.double()
    target = q.double()
    r2 = (pp - target).square().sum(-1)
    z = r2 / rad[:, None].square()
    mask = z < 1
    trim = mode == 8
    if trimmed:
        limit = r2.kthvalue(max(1, int(0.2 * r2.shape[1])), dim=1).values
        mask &= ~trim[:, None] | (r2 <= limit[:, None])
    robust = mode == 7
    mode = t.where(trim | robust, 2, mode)
    form = mode[:, None]
    w = (
        t.where(
            form == 0,
            t.exp(-0.5 * z),
            t.where((form == 3) | (form == 4), 1 / (1 + 4 * z), 1.0),
        )
        * mask
    )
    w = t.where(robust[:, None], w / (1 + 4 * z), w)
    count = w.sum(1)
    w = w / count[:, None].clamp_min(1e-12)
    a = w[:, None] @ pp
    b = w[:, None] @ target
    X = pp - a
    Y = target - b
    u, s, vh = t.linalg.svd((X * w[:, :, None]).mT @ Y)
    R = vh.mT @ u.mT
    vh[:, -1] *= t.sign(t.linalg.det(R))[:, None]
    R = vh.mT @ u.mT
    eye = t.eye(3, device=p.device, dtype=t.float64)
    R = t.where((mode == 4)[:, None, None], eye, R)
    dt = b[:, 0] - (R @ a.mT)[:, :, 0]
    good = (mask.sum(1) >= 32) & (s[:, 1] > s[:, 0] * 1e-4) & (s[:, 0] > 1e-6 / 36)
    if normal is not None:
        n = normal.double()
        H = t.cat([t.linalg.cross(pp, n), n], 2)
        L = H.mT * w[:, None]
        M = L @ H
        sv = t.linalg.eigvalsh(M)
        rhs = L @ ((target - pp) * n).sum(-1, keepdim=True)
        delta = t.linalg.solve_ex(M + 1e-8 * t.eye(6, device=p.device), rhs).result[
            :, :, 0
        ]
        ang = delta[:, :3]
        theta = ang.norm(dim=1)
        k = ang / theta.clamp_min(1e-12)[:, None]
        K = t.linalg.cross(
            k[:, None, :].expand(-1, 3, -1), eye.expand(len(p), -1, -1)
        ).mT
        rot = (
            eye
            + t.sin(theta)[:, None, None] * K
            + (1 - t.cos(theta))[:, None, None] * (K @ K)
        )
        R = t.where((mode == 2)[:, None, None], rot, R)
        dt = t.where((mode == 2)[:, None], delta[:, 3:], dt)
        good &= (mode != 2) | (sv[:, 0] > 1e-7 * sv[:, -1])
    good &= (dt.norm(dim=1) <= 0.15) & (
        R.diagonal(dim1=1, dim2=2).sum(1) > 1 + 2 * np.cos(np.deg2rad(6))
    )
    new = T.clone()
    new[:, :3, :3] = (R @ T[:, :3, :3].double()).float()
    new[:, :3, 3] = ((R @ T[:, :3, 3:].double())[:, :, 0] + dt).float()
    return t.where(good[:, None, None], new, T)


def transform(T, x):
    return x @ T[:, :3, :3].mT + T[:, None, :3, 3]


def dist(T, x, y):
    p = transform(T, x)
    idx = nn(p, y)
    return (p - y[idx]).square().sum(-1), idx


def both(T, x, y):
    d, idx = dist(T, x, y)
    rev = (y - T[:, None, :3, 3]) @ T[:, :3, :3]
    b = (rev - x[nn(rev, x)]).square().sum(-1)
    return d, b, idx


def improve(T, x, y, n, plans0, first=None):
    if first is None:
        first = dist(T, x, y)
    poses = T
    old, ids = first
    lookup = {(): 0}
    res = {}
    L = len(T)
    for j in range(1, max(map(len, plans0.values())) + 1):
        keys = sorted({seq[:j] for seq in plans0.values() if len(seq) >= j})
        parent = t.tensor([lookup[z[:-1]] for z in keys], device=x.device)
        ix = (parent[:, None] * L + t.arange(L, device=x.device)).flatten()
        start = poses[ix]
        err0 = old[ix]
        id0 = ids[ix]
        mode = t.tensor([k[-1][1] for k in keys], device=x.device).repeat_interleave(L)
        rad = t.tensor([k[-1][0] for k in keys], device=x.device).repeat_interleave(L)
        new = step(
            start,
            transform(start, x),
            y[id0],
            n[id0],
            mode,
            rad,
            any(k[-1][1] == 8 for k in keys),
        )
        err1, id1 = dist(new, x, y)
        yes = err1.clamp_max(0.01).mean(1) < err0.clamp_max(0.01).mean(1) - 1e-8 / 36
        poses = t.where(yes[:, None, None], new, start)
        old = t.where(yes[:, None], err1, err0)
        ids = t.where(yes[:, None], id1, id0)
        lookup = {k: i for i, k in enumerate(keys)}
        for key, z in plans0.items():
            if z in lookup:
                res[key] = poses.view(len(keys), L, 4, 4)[lookup[z]]
    return res


def outstep(T, p, q, normal, mode, rad, trimmed=False):
    # Solve incremental rigid transform in target frame with double precision sums.
    pp = p.double()
    target = q.double()
    r2 = (pp - target).square().sum(-1)
    z = r2 / rad[:, None].square()
    mask = z < 1
    trim = mode == 8
    if trimmed:
        limit = r2.kthvalue(max(1, int(0.2 * r2.shape[1])), dim=1).values
        mask &= ~trim[:, None] | (r2 <= limit[:, None])
    robust = mode == 7
    mode = t.where(trim | robust, 2, mode)
    form = mode[:, None]
    w = (
        t.where(
            form == 0,
            t.exp(-0.5 * z),
            t.where((form == 3) | (form == 4), 1 / (1 + 4 * z), 1.0),
        )
        * mask
    )
    w = t.where(robust[:, None], w / (1 + 4 * z), w)
    count = w.sum(1)
    w = w / count[:, None].clamp_min(1e-12)
    a = w[:, None] @ pp
    b = w[:, None] @ target
    X = pp - a
    Y = target - b
    u, s, vh = t.linalg.svd((X * w[:, :, None]).mT @ Y)
    R = vh.mT @ u.mT
    vh[:, -1] *= t.sign(t.linalg.det(R))[:, None]
    R = vh.mT @ u.mT
    eye = t.eye(3, device=p.device, dtype=t.float64)
    R = t.where((mode == 4)[:, None, None], eye, R)
    dt = b[:, 0] - (R @ a.mT)[:, :, 0]
    good = (mask.sum(1) >= 32) & (s[:, 1] > s[:, 0] * 1e-4) & (s[:, 0] > 1e-6)
    if normal is not None:
        n = normal.double()
        H = t.cat([t.linalg.cross(pp, n), n], 2)
        L = H.mT * w[:, None]
        M = L @ H
        sv = t.linalg.eigvalsh(M)
        rhs = L @ ((target - pp) * n).sum(-1, keepdim=True)
        delta = t.linalg.solve_ex(M + 1e-8 * t.eye(6, device=p.device), rhs).result[
            :, :, 0
        ]
        ang = delta[:, :3]
        theta = ang.norm(dim=1)
        k = ang / theta.clamp_min(1e-12)[:, None]
        K = t.linalg.cross(
            k[:, None, :].expand(-1, 3, -1), eye.expand(len(p), -1, -1)
        ).mT
        rot = (
            eye
            + t.sin(theta)[:, None, None] * K
            + (1 - t.cos(theta))[:, None, None] * (K @ K)
        )
        R = t.where((mode == 2)[:, None, None], rot, R)
        dt = t.where((mode == 2)[:, None], delta[:, 3:], dt)
        good &= (mode != 2) | (sv[:, 0] > 1e-7 * sv[:, -1])
    good &= (dt.norm(dim=1) <= 0.9) & (
        R.diagonal(dim1=1, dim2=2).sum(1) > 1 + 2 * np.cos(np.deg2rad(6))
    )
    new = T.clone()
    new[:, :3, :3] = (R @ T[:, :3, :3].double()).float()
    new[:, :3, 3] = ((R @ T[:, :3, 3:].double())[:, :, 0] + dt).float()
    return t.where(good[:, None, None], new, T)


def outimprove(T, x, y, n, plans0, first=None):
    if first is None:
        first = dist(T, x, y)
    poses = T
    old, ids = first
    lookup = {(): 0}
    res = {}
    L = len(T)
    for j in range(1, max(map(len, plans0.values())) + 1):
        keys = sorted({seq[:j] for seq in plans0.values() if len(seq) >= j})
        parent = t.tensor([lookup[z[:-1]] for z in keys], device=x.device)
        ix = (parent[:, None] * L + t.arange(L, device=x.device)).flatten()
        start = poses[ix]
        err0 = old[ix]
        id0 = ids[ix]
        mode = t.tensor([k[-1][1] for k in keys], device=x.device).repeat_interleave(L)
        rad = t.tensor([k[-1][0] for k in keys], device=x.device).repeat_interleave(L)
        new = outstep(
            start,
            transform(start, x),
            y[id0],
            n[id0],
            mode,
            rad,
            any(k[-1][1] == 8 for k in keys),
        )
        err1, id1 = dist(new, x, y)
        yes = err1.clamp_max(0.36).mean(1) < err0.clamp_max(0.36).mean(1) - 1e-8
        poses = t.where(yes[:, None, None], new, start)
        old = t.where(yes[:, None], err1, err0)
        ids = t.where(yes[:, None], id1, id0)
        lookup = {k: i for i, k in enumerate(keys)}
        for key, z in plans0.items():
            if z in lookup:
                res[key] = poses.view(len(keys), L, 4, 4)[lookup[z]]
    return res


def tail(T, order, h, c, out, mark):
    x, y = [h[k][0] for k in ("src_keypts", "tgt_keypts")]
    win = order[0]
    b = c["bidir"]
    if b:
        idx = order[:b].copy()
        p = T[idx]
        limit = c["bpoints"]
        d, r, _ = both(p, x[:limit], y[:limit])
        s = 0.5 * (t.exp(-0.5 * d / 0.09).mean(1) + t.exp(-0.5 * r / 0.09).mean(1))
        win = idx[rank_order(s.cpu().numpy(), p.cpu().numpy())[0]]
    mark("bidi")
    q = T[win]
    i = c["icp"]
    if i:
        x = x[: int(len(x) * c["fraction"])]
        y = y[: int(len(y) * c["fraction"])]
        n = normals(y)
        mark("normals")
        levels, it = [None, (1, 1), (2, 1), (2, 2), (3, 1), (3, 3)][i]
        radii = ([0.6, 0.3, 0.15] if out else [0.1, 0.05, 0.025])[:levels]
        q = (outimprove if out else improve)(
            q[None], x, y, n, {"I": tuple((r, 2) for r in radii for _ in range(it))}
        )["I"][0]
        mark("icp")
    return q.cpu(), int(win)
