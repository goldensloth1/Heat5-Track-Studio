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
EASY = 20.0                    # m radius a car gets round without queueing: with a way round tighter than that, a longer one is looked for
AHEAD = 130.0                  # m of race track looked at before the lane's first and after its last point for such a way


def _crossings(L, solid):
    d = np.diff(L, axis=0)
    ln = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    hit = np.zeros(len(d), bool)
    for h in (0.35, 0.8):
        hit |= solid.first(L[:-1] + [0, h, 0], d / ln[:, None], float(ln.max()) + 0.01) < ln
    return np.where(hit)[0]


def _cut_points(W, y):
    """points every 0.2 m where the wall triangles pass the height y (one, or one per corner: a wall may sink into a hillside)"""
    out = []
    if np.ndim(y):
        W, y = W - np.asarray(y)[:, :, None] * [0, 1, 0], 0.0
    for h in (0.35, 0.8):
        lo, hi = W[:, :, 1].min(1), W[:, :, 1].max(1)
        for z in W[(lo < y + h) & (hi > y + h)]:
            q = [z[a] + (z[b] - z[a]) * ((y + h - z[a, 1]) / (z[b, 1] - z[a, 1])) for a, b in ((0, 1), (1, 2), (2, 0))
                 if (z[a, 1] > y + h) != (z[b, 1] > y + h)]
            if len(q) == 2:
                t = np.linspace(0, 1, int(np.linalg.norm(q[1] - q[0]) / 0.2) + 2)[:, None]
                out.append((q[0] * (1 - t) + q[1] * t)[:, [0, 2]])
    return np.concatenate(out) if out else np.zeros((0, 2))


def _way(A, B, y, W, cover, pad=16.0, least=ROOM, memo=None):
    """the cheapest way from A to B between the walls, points about CELL apart, or None. y = the ground's height there, or the lane's points
    between A and B: the ground within 2 m of the height of the nearest one (Nemuno's pit road falls 2 m in 40)"""
    from scipy.spatial import cKDTree
    H = np.asarray(y, np.float64).reshape(-1, 3) if np.ndim(y) else np.array([[A[0], y, A[2]]])
    tree = cKDTree(H[:, [0, 2]])

    def high(q):
        z = H[tree.query(q)[1], 1]
        if len(H) < 2:
            return z
        g = cover.near(np.c_[q[:, 0], z, q[:, 1]], 2.0)
        return np.where(np.isnan(g), z, g)
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    o = np.minimum(A, B)[[0, 2]] - pad
    n = np.ceil((np.maximum(A, B)[[0, 2]] + pad - o) / CELL).astype(int) + 1
    if n.prod() > 400_000:
        return None
    gx, gz = np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij")
    if memo:
        room = memo[0]
    else:
        X = np.c_[(gx.ravel() + 0.5) * CELL + o[0], np.zeros(gx.size), (gz.ravel() + 0.5) * CELL + o[1]]
        X[:, 1] = high(X[:, [0, 2]])
        free = (~np.isnan(cover.near(X, 1.0))).reshape(n)
        p = np.floor((_cut_points(W, high(W.reshape(-1, 3)[:, [0, 2]]).reshape(-1, 3) if np.ndim(y) else y) - o) / CELL).astype(int)
        p = p[((p >= 0) & (p < n)).all(1)]
        free[p[:, 0], p[:, 1]] = False
        room = distance_transform_edt(free) * CELL
        if memo is not None:
            memo.append(room)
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
    return np.c_[P[:, 0], high(P), P[:, 1]]


def _joined(L, a, b, T, cover, least, sig, memo=None):
    """-> (from, line, to): the way from L[a] to L[b] with the lane's own metres before and after, smoothed, on the ground; or None"""
    from scipy.ndimage import gaussian_filter1d
    from ..geometry import resample
    P = _way(L[a], L[b], L[a:b + 1], T, cover, least=least, memo=memo)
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
    out = around(pit["lane"], np.concatenate(W), np.concatenate(G), log, (d.get("line") or {}).get("points"),
                 [x["p"] for x in pit.get("stalls") or [] if not x.get("added")])     # the track's own: added ones move with the lane
    if len(out) == len(pit["lane"]) and np.allclose(out, np.asarray(pit["lane"], np.float64)[:, :3]):
        return False
    pit["lane_own"] = pit["lane"]                       # pipeline.gameplay goes back to it where Heat 5 can't number the new way
    pit["lane"] = np.round(out, 3).tolist()
    return True


def _along(lane, racing, far=AHEAD, least=20.0):
    """(points before the 1 m lane's start, points after its end): along the racing line, its distance from the lane's end run out over 40 m.
    Empty where the lane's end is not beside the racing line or runs another way"""
    from ..geometry import resample
    none = np.zeros((0, 3))
    if racing is None or len(racing) < 20:
        return none, none
    R = resample(np.asarray(racing, np.float64)[:, :3], 1.0, True)[0]
    n, out = len(R), []
    for end, way in ((0, -1), (len(lane) - 1, 1)):
        P = lane[end]
        i = int(np.argmin(np.linalg.norm((R - P)[:, [0, 2]], axis=1)))
        t = R[(i + 3) % n] - R[i - 3]
        u = lane[min(end + 6, len(lane) - 1)] - lane[max(end - 6, 0)]
        m = int(min(far, n / 4))
        if np.linalg.norm((R[i] - P)[[0, 2]]) > least or (t @ u) < 0.5 * np.linalg.norm(t) * np.linalg.norm(u):
            out.append(none)
            continue
        k = np.arange(1, m + 1)
        f = np.clip(1 - k / 40.0, 0, 1)
        Q = R[(i + way * k) % n] + (P - R[i]) * (f * f * (3 - 2 * f))[:, None]
        out.append(Q[::-1] if way < 0 else Q)
    return out[0], out[1]


SKIPS = 200.0      # m along the lap the lane may leave out in one go: gamedata.AHEAD (Ricard's leaves out the last corner, 165 m, and is right)


def _back(lane, racing):
    """how far back along the lap the nearest place on the racing line jumps, going down the lane (m)"""
    from scipy.spatial import cKDTree
    from ..geometry import resample
    R = resample(np.asarray(racing, np.float64)[:, :3], 1.0, True)[0]
    L, n = resample(np.asarray(lane, np.float64)[:, :3], 1.0, False)[0], len(R)
    j = cKDTree(R[:, [0, 2]]).query(L[:, [0, 2]])[1].astype(np.int64)
    u = np.cumsum(np.r_[0, (np.diff(j) + n // 2) % n - n // 2])
    return float((np.maximum.accumulate(u) - u).max())


def _shut(L, R, solid, i, way):
    """no way from the racing line to the lane's end for a car that steers straight for it, from any place 15 - 90 m along the track"""
    P = L[0 if way < 0 else -1]
    if np.linalg.norm((R[i] - P)[[0, 2]]) < 5.0:
        return False
    Q = np.array([R[(i + way * k) % len(R)] for k in range(0, 91, 5)])
    d = Q - P
    ln = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    hit = np.zeros(len(Q), bool)
    for h in (0.35, 0.8):
        hit |= solid.first(np.repeat(P[None], len(Q), 0) + [0, h, 0], d / ln[:, None], float(ln.max()) + 0.01) < ln
    return bool(hit.all())


def _by_stalls(L, R, solid, stalls, least=9.0, beside=6.5, ease=60):
    """The lane laid beside its pit boxes where a wall stands between the two all along -> lane or None. Montreal's own lane in the download
    was driven down the race track, 15 m from the boxes with the pit wall in between: no place for Heat 5's pit road at all"""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    if stalls is None or len(stalls) < 8:
        return None
    S = np.asarray(stalls, np.float64)[:, :3]
    if R is not None:
        j = cKDTree(L[:, [0, 2]]).query(S[:, [0, 2]])[1]
        if len(np.unique(j)) < 0.8 * len(j):                # it doesn't even go past all of them: along the racing line instead
            n = len(R)
            i = cKDTree(R[:, [0, 2]]).query(S[:, [0, 2]])[1].astype(np.int64)
            u = (i - i[len(i) // 2] + n // 2) % n - n // 2
            if np.ptp(u) > 0.4 * n:
                return None
            L = R[(np.arange(u.min() - 130, u.max() + 131) + i[len(i) // 2]) % n].copy()
    d, j = cKDTree(L[:, [0, 2]]).query(S[:, [0, 2]])
    v = S - L[j]
    ln = np.maximum(np.linalg.norm(v, axis=1), 1e-6)
    hit = np.ones(len(S), bool)
    for h in (0.5, 0.8):
        hit &= solid.first(L[j] + [0, h, 0], v / ln[:, None], float(ln.max()) + 0.01) < ln - 1.5
    if np.median(d) < least or np.median(d) > 45.0 or hit.mean() < 0.8 or np.abs(v[:, 1]).max() > 2.5:
        return None
    o = np.argsort(j)
    S, j, v = S[o], j[o], v[o]
    T = L[np.minimum(j + 5, len(L) - 1)] - L[np.maximum(j - 5, 0)]
    T /= np.maximum(np.linalg.norm(T[:, [0, 2]], axis=1), 1e-6)[:, None]
    lat = (v * np.stack([-T[:, 2], T[:, 0] * 0, T[:, 0]], 1)).sum(1)               # to the left of the lane
    if (np.sign(lat) != np.sign(np.median(lat))).any() or np.abs(np.diff(j)).max() > 60 or len(np.unique(j)) < 0.8 * len(j):
        return None
    # what the lane is moved by: up to `beside` m before the boxes, run out to nothing over `ease` m at both ends
    k = np.arange(len(L))
    u, q = np.unique(j, return_index=True)
    by = np.interp(k, u, lat[q]) - np.sign(np.median(lat)) * beside
    by *= np.interp(k, [u[0] - 15 - ease, u[0] - 15, u[-1] + 15, u[-1] + 15 + ease], [0, 1, 1, 0])
    by = gaussian_filter1d(by, 6.0, mode="nearest")
    t = L[np.minimum(k + 5, len(L) - 1)] - L[np.maximum(k - 5, 0)]
    t /= np.maximum(np.linalg.norm(t[:, [0, 2]], axis=1), 1e-6)[:, None]
    N = np.stack([-t[:, 2], t[:, 0] * 0, t[:, 0]], 1)
    O = L + N * by[:, None]
    m = (k > u[0]) & (k < u[-1])
    d2 = np.maximum(np.linalg.norm(S - O[j], axis=1), 1e-6)
    shut = solid.first(O[j] + [0, 0.6, 0], (S - O[j]) / d2[:, None], 20.0) < d2 - 1.5
    if shut.mean() > 0.3 or len(np.intersect1d(_crossings(O, solid), k[m])):       # no road there either
        return None
    return O


def _led_out(L, R, solid, stalls=None):
    """The lane with a way to the track at an end that lies behind a wall -> (lane, m added before, m added after). The cars steer straight
    for the lane's first point: Jyllands' lane starts behind the pit wall (50 % of the stops served, 256 wall hits), and Velo Citta's comes
    off a hairpin over a part of the lap Heat 5 numbers wrongly, and what is left of it starts behind the wall too (21 %). Slowly across,
    beside the track: through a gap where around() finds one, else the wall is opened there (walls.open_lane)"""
    from scipy.spatial import cKDTree
    n, add, kd = len(R), [0, 0], cKDTree(R[:, [0, 2]])
    own = L
    j = kd.query(L[:, [0, 2]])[1].astype(np.int64)
    u = np.r_[0, np.cumsum((np.diff(j) + n // 2) % n - n // 2)] + j[0]            # metres along the lap, never wrapped
    for end, way in ((0, -1), (1, 1)):
        if end == 0:                                              # what Heat 5 can't number: the lane before the last place it runs back
            top = np.maximum.accumulate(u)
            back = np.where((top - u > 15) | (np.r_[0, np.diff(u)] < -25) | (np.r_[0, np.diff(u)] > SKIPS))[0]
            k = int(back[-1]) + 1 if len(back) else 0
            while 0 < k < len(L) - 1 and u[k + 1:].min() < u[k]:
                k += 1
            for k_ in range(k, min(k + 80, len(L) - 20) if k else 0):      # and what still turns there
                t, v = R[(j[k_] + 3) % n] - R[j[k_] - 3], L[k_ + 12] - L[k_]
                if t @ v > 0.97 * np.linalg.norm(t) * np.linalg.norm(v):
                    k = k_
                    break
            first = int(cKDTree(L[:, [0, 2]]).query(np.asarray(stalls, np.float64)[:, [0, 2]])[1].min()) if stalls is not None and len(stalls) else len(L)
            if k > min(first - 20, len(L) - 60) and k:
                continue
            S = L[k:]
        else:
            S = L
        i = int(kd.query(S[0 if way < 0 else -1][[0, 2]])[1])
        P = S[0 if way < 0 else -1]
        t, v = R[(i + 3) % n] - R[i - 3], (S[min(12, len(S) - 1)] - S[0] if way < 0 else S[-1] - S[max(len(S) - 13, 0)])
        off = float(np.linalg.norm((R[i] - P)[[0, 2]]))
        if off > 40.0 or abs(R[i, 1] - P[1]) > 1.5 or t @ v < 0.7 * np.linalg.norm(t) * np.linalg.norm(v) or not _shut(S, R, solid, i, way):
            continue
        ease = float(np.clip(4.5 * off, 45.0, 120.0))
        m = int(min(ease + 25, n / 5))
        q = np.arange(1, m + 1)
        f = np.clip(1 - q / ease, 0, 1)
        Q = R[(i + way * q) % n] + (P - R[i]) * (f * f * (3 - 2 * f))[:, None]
        L = np.concatenate([Q[::-1], S] if way < 0 else [S, Q])
        add[end] = m
    return (L, *add) if any(add) else (own, 0, 0)


def around(lane, walls, ground, log=print, racing=None, stalls=None):
    """lane (n, 3); walls, ground (m, 3, 3) triangles; racing = the racing line's points -> the lane, led round the walls it cuts through
    where there is a way. Not through the first narrow gap: a lane that crossed the end of a pit wall was led between two barriers with
    turns of 2 - 4 m radius while the real pit entry, wide open, was 40 m back (Adria: 0 of 40 stops served, Brno 17 %)"""
    from ..geometry import resample
    from .reach import Walls
    from .seal import Cover
    lane = np.asarray(lane, np.float64)[:, :3]
    if len(lane) < 2 or not len(walls) or not len(ground):
        return lane
    L = resample(lane, 1.0, False)[0]
    near = lambda T, r: T[(np.abs(T.mean(1)[:, [0, 2]] - (L.min(0) + L.max(0))[[0, 2]] / 2) < np.ptp(L[:, [0, 2]], axis=0) / 2 + r
                           + np.linalg.norm(T - T.mean(1, keepdims=True), axis=2).max(1)[:, None]).all(1)]
    W = near(np.asarray(walls, np.float64), AHEAD + 20.0)
    f = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    W = W[np.abs(f[:, 1]) < 0.7 * np.linalg.norm(f, axis=1)]
    if not len(W):
        return lane
    solid = Walls(W.reshape(-1, 3), np.arange(len(W) * 3).reshape(-1, 3))
    B = _by_stalls(L, resample(np.asarray(racing, np.float64)[:, :3], 1.0, True)[0] if racing is not None and len(racing) > 20 else None, solid, stalls)
    if B is not None:
        h = Cover(near(np.asarray(ground, np.float64), 20.0)).near(B, 1.5)
        B[:, 1] = np.where(np.isnan(h), B[:, 1], h)
        log(f"  pit lane: the track's own runs on the other side of a wall from its {len(stalls)} pit boxes: laid beside the boxes")
        L, lane = B, B.copy()
    if racing is not None and len(racing) > 20:
        L, m0, m1 = _led_out(L, resample(np.asarray(racing, np.float64)[:, :3], 1.0, True)[0], solid, stalls)
        if m0 or m1:
            h = Cover(near(np.asarray(ground, np.float64), 20.0)).near(L, 1.5)
            L[:, 1] = np.where(np.isnan(h), L[:, 1], h)
            log(f"  pit lane: it {' and '.join(x for x, m in (('starts', m0), ('ends', m1)) if m)} behind a wall: led on along the track there, "
                "so that cars get to it")
            lane = L.copy()
    hit = _crossings(L, solid)
    hit = hit[(hit > 12) & (hit < len(L) - 12)]
    if not len(hit):
        return lane
    before, after = _along(L, racing)
    n_b, n_l = len(before), len(L)
    L, hit = np.concatenate([before, L, after]), hit + n_b
    first, last_, cover, led = n_b, len(after), None, []             # how much of the race track at both ends is not in use
    for c in np.split(hit, np.where(np.diff(hit) > JOIN)[0] + 1)[::-1]:            # from the back: the indices before stay
        best = None
        for m, m_b in [(x, x) for x in (10, 16, 24, 34, 46)] + [z for x in (64, 90, 120) for z in ((x, 24), (24, x), (x, 46), (46, x), (x, x))]:
            if max(m, m_b) > 46 and best and best[0] >= EASY:
                break
            tail = len(L) - 1 if max(m, m_b) > 46 else n_b + n_l - 1 + (len(L) - n_b - n_l - len(after))
            a, b = max(int(c[0]) - m, 0 if max(m, m_b) > 46 else n_b), min(int(c[-1]) + 1 + m_b, tail)
            T = W[np.linalg.norm(W.mean(1) - L[(a + b) // 2], axis=1) < b - a + 60 + np.linalg.norm(W - W.mean(1, keepdims=True), axis=2).max(1)]
            cover = cover or Cover(near(np.asarray(ground, np.float64), AHEAD + 20.0))
            memo = []                                             # the room to the walls there, the same for all of these
            for least, sig in (((5.0, 8.0), (4.0, 6.0), (3.0, 6.0), (3.0, 4.0)) if max(m, m_b) > 34 else ()) + ((3.0, 2.5), (2.2, 2.5), (ROOM, 2.5), (ROOM, 1.2)):
                S = _joined(L, a, b, T, cover, least, sig, memo)
                if S is not None and not len(_crossings(S[1], solid)):
                    break
            else:
                continue
            lo, S, hi = S
            r = _tightest(S)
            if best is None or r > best[0] + 0.5:                                  # the join without a kink
                best = (r, lo, S, hi)
            if r > 25.0:
                break
        if best:
            at = int(c[0]) - n_b
            if best[3] > len(L) - last_:
                last_ = max(len(L) - best[3], 0)
            first = min(first, best[1])
            L = np.concatenate([L[:best[1]], best[2], L[best[3]:]])
            led.append(at)
    if not led:
        return lane
    L = L[first:len(L) - last_]
    if racing is not None and len(racing) > 20 and _back(L, racing) > 15.0 >= _back(lane, racing):
        # Velo Citta: round the tip of the pit wall there is another part of the track beside the lane, and Heat 5 stops at the loading screen
        log(f"  pit lane: the way round the wall {led[::-1][0]} m from its start lies beside another part of the lap (Heat 5 can't number it): "
            "the wall is opened there instead")
        return lane
    log(f"  pit lane: it cut through a wall at {', '.join(f'{x} m' for x in led[::-1][:4])} from its start, led round it along the road")
    return resample(L, 1.0, False)[0]
