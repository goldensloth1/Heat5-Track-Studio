"""A driving line for a track that came without one: once round the paved road, along its middle.

Many Assetto Corsa tracks have an empty ai/fast_lane.ai or none at all. The road surface, the timing gate and the first grid place are
enough: the road is laid out in 2 m cells, cut at the start line, and the cheapest way from one side of the cut round to the other,
staying away from the road's edges, is a lap."""
import numpy as np

CELL, MOST = 2.0, 6_000_000          # m; cells at the most
PAVED = 1_500_000                    # paved cells at the most (the search needs about 350 bytes for each)
LEAST_LAP = 300.0                    # m


class NoLap(ValueError):
    pass


def _cells(T, o, shape):
    """The cells the triangles (n, 3, 2) cover: points no more than half a cell apart on each of them"""
    mask = np.zeros(shape, bool)
    size = np.linalg.norm(T - np.roll(T, -1, 1), axis=2).max(1)
    for k in np.unique(np.minimum(np.ceil(size / (CELL * 0.6)).astype(int), 400)):
        P = T[np.minimum(np.ceil(size / (CELL * 0.6)).astype(int), 400) == k]
        k = max(int(k), 1)
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        ok = i + j <= k
        a, b = i[ok] / k, j[ok] / k
        for q in range(0, len(P), max(1, 2_000_000 // len(a))):
            S = P[q:q + max(1, 2_000_000 // len(a))]
            X = S[:, None, 0] * (1 - a - b)[:, None] + S[:, None, 1] * a[:, None] + S[:, None, 2] * b[:, None]
            c = np.floor((X.reshape(-1, 2) - o) / CELL).astype(np.int64)
            mask[c[:, 0], c[:, 1]] = True
    return mask


def beside(tris, p, heading):
    """(a point in the middle of the road next to p, the way the road goes there, nearest to heading) or None"""
    from scipy.ndimage import distance_transform_edt
    T = np.asarray(tris, np.float64).reshape(-1, 3, 3)
    o = T[:, :, [0, 2]].min((0, 1)) - 3 * CELL
    shape = tuple(np.ceil((T[:, :, [0, 2]].max((0, 1)) - o) / CELL).astype(int) + 4)
    if shape[0] * shape[1] > MOST * 4:
        return None
    mask = _cells(T[:, :, [0, 2]], o, shape)
    room = distance_transform_edt(mask) * CELL
    I = np.argwhere(mask)
    if not len(I):
        return None
    C, p = (I + 0.5) * CELL + o, np.asarray(p, np.float64)
    d = np.linalg.norm(C - p[[0, 2]], axis=1)
    k = np.where(d < d.min() + 12.0)[0]
    q = C[k[np.argmax(room[I[k, 0], I[k, 1]] - 0.1 * d[k])]]
    X = C[np.linalg.norm(C - q, axis=1) < 25.0]
    h = np.linalg.eigh(np.cov((X - X.mean(0)).T))[1][:, 1] if len(X) > 3 else np.asarray(heading, np.float64)
    v = T.reshape(-1, 3)
    y = v[np.argmin(np.linalg.norm(v[:, [0, 2]] - q, axis=1)), 1]
    return np.array([q[0], y, q[1]]), (h if h @ np.asarray(heading, np.float64) >= 0 else -h)


def lap(tris, start, heading, gate=None, step=3.0, through=(), length=None, walls=None):
    """walls: (n, 3, 3) wall triangles, the line never crosses one (a pit wall keeps the track and the pit road apart);
    tris: (n, 3, 3) paved triangles; start: a point on the road; heading: (x, z) the way the cars drive there; gate: the two ends of
    the start line; through: places the lap passes, in order (sector gates);
    length: the lap in metres the track says it has: where the road forks, the way round nearest to it is taken -> (points every `step` m from the start line on, closed). NoLap when the road does not lead round to the start."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter1d
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from .. import geometry as G
    T = np.asarray(tris, np.float64).reshape(-1, 3, 3)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    T = T[np.abs(n[:, 1]) > 0.6 * (np.linalg.norm(n, axis=1) + 1e-12)]
    if not len(T):
        raise NoLap("there is no paved road")
    h = np.asarray(heading, np.float64)
    h = h / max(np.linalg.norm(h), 1e-9)
    s = np.asarray(start, np.float64)[[0, 2]]
    wide = 40.0
    if gate is not None:
        a, b = (np.asarray(g, np.float64)[[0, 2]] for g in gate)
        if 4.0 < np.linalg.norm(b - a) < 120.0:
            s, wide = (a + b) / 2, np.linalg.norm(b - a) / 2 + 12.0
            x = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
            h = x if x @ h >= 0 else -x                          # square to the line, the way the grid faces
    o = T[:, :, [0, 2]].min((0, 1)) - 3 * CELL
    shape = tuple(np.ceil((T[:, :, [0, 2]].max((0, 1)) - o) / CELL).astype(int) + 4)
    if shape[0] * shape[1] > MOST * 4:
        raise NoLap("the paved ground is spread over too large an area")
    mask = _cells(T[:, :, [0, 2]], o, shape)
    # a lone cell without pavement, paved on all four sides, is a seam in the road. (Closing every gap of a cell joined the track and
    # a pit road 2 - 4 m beside it into one road, and the line ran along the wall between them.)
    mask[1:-1, 1:-1] |= mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    if walls is not None and len(walls):
        W = np.asarray(walls, np.float64).reshape(-1, 3, 3)[:, :, [0, 2]]
        W = W[((W >= o + CELL).all((1, 2))) & ((W <= o + (np.array(shape) - 1) * CELL).all((1, 2)))]
        if len(W):
            mask &= ~_cells(W, o, shape)
    if int(mask.sum()) > PAVED:
        raise NoLap("the paved ground is too large to be one road")
    room = distance_transform_edt(mask) * CELL
    I = np.argwhere(mask)
    C = (I + 0.5) * CELL + o
    d = C - s
    along, across = d @ h, d @ np.array([-h[1], h[0]])
    near = np.abs(across) < min(wide, 25.0)
    front, back = np.where(near & (along >= CELL * 1.5) & (along < CELL * 4))[0], np.where(near & (along <= -CELL * 1.5) & (along > -CELL * 4))[0]
    if not len(front) or not len(back):
        raise NoLap("there is no paved road at the start line")
    num = np.full(shape, -1, np.int64)
    num[I[:, 0], I[:, 1]] = np.arange(len(I))
    w = 1.0 + 6.0 / (room[I[:, 0], I[:, 1]] / CELL) ** 1.5       # dear by the edge, cheap in the middle
    pick = lambda k: k[np.argmin(np.abs(across[k]) * 0.2 - room[I[k, 0], I[k, 1]])]
    at_ = float((np.asarray(start, np.float64)[[0, 2]] - s) @ np.array([-h[1], h[0]]))

    def own(k):
        """Of the cells by the start line, those of the pavement the first grid place stands on: a gate that spans the track and a
        wider pit road (or an apron) gave the start to the pit road"""
        v = np.sort(across[k])
        cut = np.where(np.diff(v) > CELL * 1.5)[0]
        for lo, hi in zip(np.r_[0, cut + 1], np.r_[cut, len(v) - 1]):
            if v[lo] - CELL <= at_ <= v[hi] + CELL:
                return k[(across[k] >= v[lo]) & (across[k] <= v[hi])]
        return k
    a, b = pick(own(front)), pick(own(back))
    P, ln = None, 0.0
    via = []
    for q in through:
        q = np.asarray(q, np.float64)[[0, 2]]
        k = np.where(np.linalg.norm(C - q, axis=1) < 25.0)[0]
        if len(k):
            via.append(int(k[np.argmin(np.linalg.norm(C[k] - q, axis=1) * 0.3 - room[I[k, 0], I[k, 1]])]))
    stops = [int(a)] + via + [int(b)]

    def graph(shut):
        m = num.copy()
        m[I[shut, 0], I[shut, 1]] = -1
        ei, ej, ec = [], [], []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            u, v = m[I[:, 0], I[:, 1]], m[I[:, 0] + dx, I[:, 1] + dy]
            ok = (u >= 0) & (v >= 0)
            if dx and dy:                              # never between two shut cells that touch at a corner (a wall drawn slantwise)
                ok &= (m[I[:, 0] + dx, I[:, 1]] >= 0) | (m[I[:, 0], I[:, 1] + dy] >= 0)
            ei.append(u[ok])
            ej.append(v[ok])
            ec.append((w[u[ok]] + w[v[ok]]) / 2 * np.hypot(dx, dy) * CELL)
        return coo_matrix((np.concatenate(ec), (np.concatenate(ei), np.concatenate(ej))), shape=(len(I), len(I))).tocsr()

    def round_(shut, apart=True):
        """(the cells of the cheapest way round, its length) or None. apart: a leg keeps off the road the legs before it took (but for
        30 m at its start), so it cannot turn round and run back along it"""
        from scipy.spatial import cKDTree
        g, way = graph(shut), [int(a)]
        for n_, (u, v) in enumerate(zip(stops, stops[1:])):
            if n_ and apart:
                cum = np.cumsum(np.r_[0, np.linalg.norm(np.diff(C[way], axis=0), axis=1)])
                far = np.array(way)[cum[-1] - cum > 30.0]
                far = far[np.linalg.norm(C[far] - C[int(a)], axis=1) > 30.0]
                if len(far):
                    dd, ii = cKDTree(C[far]).query(C)
                    more = dd < room[I[far[ii], 0], I[far[ii], 1]] + 2 * CELL
                    more[[u, v]] = False
                    g = graph(shut | more)
            dist, prev = dijkstra(g, directed=False, indices=v, return_predecessors=True)
            if not np.isfinite(dist[u]):
                return round_(shut, False) if apart and n_ else None
            while way[-1] != v:
                way.append(int(prev[way[-1]]))
        return way, float(np.linalg.norm(np.diff(C[way], axis=0), axis=1).sum())
    shut = None
    from scipy.ndimage import label
    band = (np.abs(along) < CELL * 1.5) & (np.abs(across) < wide * 5)
    img = np.zeros(shape, bool)
    img[I[band, 0], I[band, 1]] = True
    lab = label(img, structure=np.ones((3, 3), int))[0][I[:, 0], I[:, 1]]
    for reach in (wide, wide * 1.7, wide * 3, wide * 5):         # the cut across the road at the start line, wider while a way leads round its end
        # a pavement the cut reaches is cut right across (half a pit road cut left a way round the cut's end, the same at two widths)
        s1 = band & np.isin(lab, np.unique(lab[band & (np.abs(across) < reach)]))
        got = round_(s1)
        if got is None:
            if via and P is None:
                return lap(tris, start, heading, gate, step, length=length, walls=walls)
            break
        # a way of lap length is only taken when a wider cut finds the same one: 438 m through a pit road that joins the track on both
        # sides of the line passed for the lap of a 942 m track
        same = P is not None and ln >= LEAST_LAP and abs(got[1] - ln) < 0.03 * ln
        if not same:
            (P, ln), shut = got, s1
        if same:
            break
    if shut is None:
        shut = s1
    for _ in range(3):                                           # forks: another layout's short cut is shut and the way round found again
        if P is None or not length or abs(ln - length) < 0.08 * length:
            break
        best = None
        for f in np.linspace(0.06, 0.94, 23):
            q = P[int(f * (len(P) - 1))]
            r = room[I[q, 0], I[q, 1]] + 2.0 * CELL
            s2 = shut | (np.linalg.norm(C - C[q], axis=1) < r)
            if s2[stops].any():
                continue
            got = round_(s2)
            if got and got[1] >= LEAST_LAP and abs(got[1] - length) < abs(ln - length) - 0.03 * length and (best is None or abs(got[1] - length) < abs(best[1] - length)):
                best = (*got, s2)
        if best is None:
            break
        P, ln, shut = best
    if P is not None:
        P = C[P]
    if P is None:
        raise NoLap("the road does not lead round to its start line")
    if ln < LEAST_LAP:
        raise NoLap(f"the only way round is {ln:.0f} m long")
    P = np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]]
    P = G.resample(P, 2.0, True)[0]
    raw = gaussian_filter1d(P, 1.2, axis=0, mode="wrap")
    for sd in (4.0, 3.0):
        P = gaussian_filter1d(P, sd, axis=0, mode="wrap")
    # where that pulled the line to the road's edge or off it (the inside of a hairpin of 10 m radius), back to the middle
    c_ = np.clip(np.floor((P[:, [0, 2]] - o) / CELL).astype(np.int64), 0, np.array(shape) - 1)
    w_ = gaussian_filter1d(np.clip((1.6 * CELL - room[c_[:, 0], c_[:, 1]]) / CELL, 0.0, 1.0), 2.0, mode="wrap")
    P = P + np.clip(w_ * 1.5, 0.0, 1.0)[:, None] * (raw - P)
    P = G.resample(P, step, True)[0]
    # heights: the road under each point, followed from the start (a road may cross over itself)
    from ..h5.seal import Cover
    c = Cover(T)
    y, last = np.zeros(len(P)), float(np.asarray(start, np.float64)[1])
    for i, q in enumerate(P):
        v = next((v for r in (2.0, 6.0, 1e4) for v in [c.near(np.array([[q[0], last, q[2]]]), r)[0]] if v == v), last)
        y[i] = last = v
    P[:, 1] = y
    k = int(np.argmin(np.linalg.norm(P[:, [0, 2]] - s, axis=1)))
    return np.roll(P, -k, axis=0)
