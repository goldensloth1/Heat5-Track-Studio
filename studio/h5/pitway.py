"""A pit lane that cuts through a wall, led round it.

Some pit lanes were recorded roughly and cut a corner through its fence, with the real pit road just outside (Sochi: two corners, 8 m of
free road round each). Opening the fence there left a gap in the bend no car got through: 2 of 23 stops were served. Where a way round the
wall exists that is not much longer, the lane takes it; where none does (a pit exit straight through a wall), the wall is opened later
(walls.open_lane)."""
import numpy as np

CELL = 0.5
ROOM = 1.4                     # m from the lane's middle to a wall at the least
JOIN = 40.0                    # m between two crossings that are one corner
LONGER, EXTRA = 1.5, 8.0       # a way round is at most this much longer


def _crossings(L, solid):
    d = np.diff(L, axis=0)
    ln = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    hit = np.zeros(len(d), bool)
    for h in (0.35, 0.8):
        hit |= solid.first(L[:-1] + [0, h, 0], d / ln[:, None], float(ln.max()) + 0.01) < ln
    return np.where(hit)[0]


def _cut_points(W, y):
    """points every 0.2 m where the wall triangles pass the height y"""
    out = []
    for h in (0.35, 0.8):
        lo, hi = W[:, :, 1].min(1), W[:, :, 1].max(1)
        for z in W[(lo < y + h) & (hi > y + h)]:
            q = [z[a] + (z[b] - z[a]) * ((y + h - z[a, 1]) / (z[b, 1] - z[a, 1])) for a, b in ((0, 1), (1, 2), (2, 0))
                 if (z[a, 1] > y + h) != (z[b, 1] > y + h)]
            if len(q) == 2:
                t = np.linspace(0, 1, int(np.linalg.norm(q[1] - q[0]) / 0.2) + 2)[:, None]
                out.append((q[0] * (1 - t) + q[1] * t)[:, [0, 2]])
    return np.concatenate(out) if out else np.zeros((0, 2))


def _way(A, B, y, W, cover, pad=16.0, least=ROOM):
    """the cheapest way from A to B between the walls, points about CELL apart, or None"""
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    o = np.minimum(A, B)[[0, 2]] - pad
    n = np.ceil((np.maximum(A, B)[[0, 2]] + pad - o) / CELL).astype(int) + 1
    if n.prod() > 400_000:
        return None
    gx, gz = np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij")
    X = np.c_[(gx.ravel() + 0.5) * CELL + o[0], np.full(gx.size, y), (gz.ravel() + 0.5) * CELL + o[1]]
    free = (~np.isnan(cover.near(X, 1.0))).reshape(n)
    p = np.floor((_cut_points(W, y) - o) / CELL).astype(int)
    p = p[((p >= 0) & (p < n)).all(1)]
    free[p[:, 0], p[:, 1]] = False
    room = distance_transform_edt(free) * CELL
    ok = room >= least
    num = np.full(n, -1)
    num[ok] = np.arange(ok.sum())
    I = np.argwhere(ok)
    ends = []
    for q in (A, B):
        c = np.floor((q[[0, 2]] - o) / CELL).astype(int)
        k = np.argmin(((I - c) ** 2).sum(1)) if len(I) else 0
        if not len(I) or np.linalg.norm(I[k] - c) * CELL > 1.5:
            return None
        ends.append(int(k))
    w = 1.0 + 4.0 / room[ok]                                      # the middle of the road is the cheap way
    ei, ej, ec = [], [], []
    for dx, dz in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)):
        J = I + [dx, dz]
        k = ((J >= 0) & (J < n)).all(1)
        v = np.full(len(I), -1)
        v[k] = num[J[k, 0], J[k, 1]]
        u = np.where(v >= 0)[0]
        ei.append(u), ej.append(v[u]), ec.append((w[u] + w[v[u]]) / 2 * np.hypot(dx, dz) * CELL)
    g = coo_matrix((np.concatenate(ec), (np.concatenate(ei), np.concatenate(ej))), shape=(len(I), len(I))).tocsr()
    dist, prev = dijkstra(g, directed=False, indices=ends[1], return_predecessors=True)
    if not np.isfinite(dist[ends[0]]):
        return None
    way = [ends[0]]
    while way[-1] != ends[1]:
        way.append(int(prev[way[-1]]))
    P = (I[way] + 0.5) * CELL + o
    return np.c_[P[:, 0], np.full(len(P), y), P[:, 1]]


def _joined(L, a, b, T, cover, least, sig):
    """-> (from, line, to): the way from L[a] to L[b] with the lane's own metres before and after, smoothed, on the ground; or None"""
    from scipy.ndimage import gaussian_filter1d
    from ..geometry import resample
    P = _way(L[a], L[b], float(np.median(L[a:b + 1, 1])), T, cover, least=least)
    if P is None:
        return None
    Q = resample(np.concatenate([L[a:a + 1], P, L[b:b + 1]]), 1.0, False)[0]
    if len(Q) > LONGER * (b - a) + EXTRA or len(Q) < 6:
        return None
    lo, hi = max(a - 12, 0), min(b + 13, len(L))
    J = np.concatenate([L[lo:a], Q, L[b + 1:hi]])
    e = np.clip(np.minimum(np.arange(len(J)), np.arange(len(J))[::-1]) / 8.0, 0, 1)[:, None]
    S = J * (1 - e) + gaussian_filter1d(J, sig, axis=0, mode="nearest") * e
    h = cover.near(S, 1.5)
    S[:, 1] = np.where(np.isnan(h), S[:, 1], h)
    return lo, S, hi


def _tightest(P):
    """the smallest radius (m) along the 1 m line, over 6 m"""
    a, b, c = P[:-6, [0, 2]], P[3:-3, [0, 2]], P[6:, [0, 2]]
    u, v, w = b - a, c - b, c - a
    area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    return float((np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) * np.linalg.norm(w, axis=1) / np.maximum(2 * area, 1e-6)).min())


def reroute(d, tris, log=print):
    """d: the flat project; tris(object) -> its world triangles. The lane in it led round walls (build only: the project keeps its own)"""
    pit = d.get("pit") or {}
    if len(pit.get("lane") or []) < 2:
        return False
    from .collision import classify
    W, G = [], []
    for o in d.get("objects") or []:
        cls = classify((d.get("surfaces") or {}).get(o["physics"])) if o.get("physics") and not o.get("deleted") else None
        T = tris(o) if cls else ()
        if len(T):
            (W if cls == "wall" else G).append(T)
    if not W or not G:
        return False
    out = around(pit["lane"], np.concatenate(W), np.concatenate(G), log)
    if len(out) == len(pit["lane"]) and np.allclose(out, np.asarray(pit["lane"], np.float64)[:, :3]):
        return False
    pit["lane"] = np.round(out, 3).tolist()
    return True


def around(lane, walls, ground, log=print):
    """lane (n, 3); walls, ground (m, 3, 3) triangles -> the lane, led round the walls it cuts through where there is a way"""
    from ..geometry import resample
    from .reach import Walls
    from .seal import Cover
    lane = np.asarray(lane, np.float64)[:, :3]
    if len(lane) < 2 or not len(walls) or not len(ground):
        return lane
    L = resample(lane, 1.0, False)[0]
    near = lambda T, r: T[(np.abs(T.mean(1)[:, [0, 2]] - (L.min(0) + L.max(0))[[0, 2]] / 2) < np.ptp(L[:, [0, 2]], axis=0) / 2 + r
                           + np.linalg.norm(T - T.mean(1, keepdims=True), axis=2).max(1)[:, None]).all(1)]
    W = near(np.asarray(walls, np.float64), 40.0)
    f = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    W = W[np.abs(f[:, 1]) < 0.7 * np.linalg.norm(f, axis=1)]
    if not len(W):
        return lane
    solid = Walls(W.reshape(-1, 3), np.arange(len(W) * 3).reshape(-1, 3))
    hit = _crossings(L, solid)
    hit = hit[(hit > 12) & (hit < len(L) - 12)]
    if not len(hit):
        return lane
    cover, led = None, []
    for c in np.split(hit, np.where(np.diff(hit) > JOIN)[0] + 1)[::-1]:            # from the back: the indices before stay
        best = None
        for m in (10, 16, 24, 34, 46):
            a, b = max(int(c[0]) - m, 0), min(int(c[-1]) + 1 + m, len(L) - 1)
            T = W[np.linalg.norm(W.mean(1) - L[(a + b) // 2], axis=1) < b - a + 60 + np.linalg.norm(W - W.mean(1, keepdims=True), axis=2).max(1)]
            cover = cover or Cover(near(np.asarray(ground, np.float64), 40.0))
            for least, sig in ((3.0, 2.5), (2.2, 2.5), (ROOM, 2.5), (ROOM, 1.2)):
                S = _joined(L, a, b, T, cover, least, sig)
                if S is not None and not len(_crossings(S[1], solid)):
                    break
            else:
                continue
            lo, S, hi = S
            r = _tightest(S)
            if best is None or r > best[0] + 0.5:                                  # the join without a kink
                best = (r, lo, S, hi)
            if r > 18.0:
                break
        if best:
            L = np.concatenate([L[:best[1]], best[2], L[best[3]:]])
            led.append(int(c[0]))
    if not led:
        return lane
    log(f"  pit lane: it cut through a wall at {', '.join(f'{x} m' for x in led[::-1][:4])} from its start, led round it along the road")
    return resample(L, 1.0, False)[0]
