"""Narrow cracks between the ground's pieces near the track, closed from below.

Road, kerb and verge meshes often leave a few centimetres between them (Volusia: 18 cm along a turn). Heat 5 looks for the ground with
one ray per wheel, straight down; in a crack it finds the catch plane 15 m below. Each open edge with ground again within WIDEST
beyond it gets a strip across the crack, a centimetre under the surface, so nothing stands proud."""
import numpy as np

NEAR = 14.0                                                                     # m from the racing line / pit lane
STEP = 0.25                                                                     # m along an edge
OUT = np.array([0.0015, 0.005, 0.015, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4])    # m beyond it
# a bank whose side is missing in the source: the ground goes on lower, metres away (Meadowdale: 0.5 to 2.5 m of nothing beside the ramp)
LEDGE, DROP = np.r_[OUT, np.arange(0.5, 3.01, 0.25)], (0.15, 3.0)
LEVEL = 0.5                                                                     # m: up to this step, ground beyond a slit goes on level
DY = 0.8                                                                        # m: other ground this much higher / lower is another level


class Cover:
    """heights of the triangles over / under many points at once.

    Every triangle is listed in the cells of a grid it lies over, in a grid coarse enough for it: at most MOST cells a triangle (1 m
    cells, then 16 m, 256 m ...). One grid of 1 m cells listed every square metre under a triangle's outline: a flat ground polygon
    60 km across asked for 161 GB and froze the PC (2026-12-24); a 5 km one, as many Assetto Corsa tracks have round them, for 1 GB."""
    MOST, GROW, PAIRS = 64, 16, 1500000

    def __init__(self, P, cell=1.0):
        self.P, self.cell, self.grids = P, cell, []
        if not len(P):
            return
        q = P[:, :, [0, 2]]
        qlo, qhi = q.min(1), q.max(1)
        left = np.arange(len(P))
        while len(left):
            lo, hi = (np.floor(f[left] / cell).astype(np.int64) for f in (qlo, qhi))
            cnt = (hi - lo + 1).prod(1)
            fits = cnt <= self.MOST
            if fits.any():
                lo, hi, cnt, ids = lo[fits], hi[fits], cnt[fits], left[fits]
                o, w = lo.min(0), int(hi[:, 0].max() - lo[:, 0].min()) + 3
                wx = hi[:, 0] - lo[:, 0] + 1
                t = np.repeat(np.arange(len(ids)), cnt)
                j = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                key = (lo[t, 1] + j // wx[t] - o[1]) * w + lo[t, 0] + j % wx[t] - o[0]
                s = np.argsort(key, kind="stable")
                self.grids.append((cell, o, w, ids[t[s]], key[s]))
            left, cell = left[~fits], cell * self.GROW

    def near(self, X, dy):
        """the height of the ground closest to each point's own height, nan where none is within dy (one number, or one per point)"""
        out, dy = np.full(len(X), np.nan), np.broadcast_to(np.asarray(dy, np.float64), len(X))
        for a in range(0, len(X), 200000):
            out[a:a + 200000] = self._near(X[a:a + 200000], dy[a:a + 200000])
        return out

    def _near(self, X, dy):
        out = np.full(len(X), np.nan)
        found = []
        for cell, o, w, ids, key in self.grids:
            c = np.floor(X[:, [0, 2]] / cell).astype(np.int64) - o
            k = c[:, 1] * w + c[:, 0]
            k = np.where((c >= 0).all(1) & (c[:, 0] < w), k, -1)
            a = np.searchsorted(key, k, "left")
            m = np.searchsorted(key, k, "right") - a
            if m.sum():
                found.append((ids, a, m))
        if not found:
            return out
        # counted before anything is listed: long thin triangles share their coarse cells with many points, and a pair costs about
        # 180 bytes below (Detroit: 1 GB for 200,000 points)
        if sum(int(m.sum()) for _, _, m in found) > self.PAIRS and len(X) > 1:
            h = len(X) // 2
            return np.r_[self._near(X[:h], dy[:h]), self._near(X[h:], dy[h:])]
        pts, tris = [], []
        for ids, a, m in found:
            i = np.repeat(np.arange(len(X)), m)
            pts.append(i)
            tris.append(ids[a[i] + np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)])
        i = np.concatenate(pts)
        T = self.P[np.concatenate(tris)]
        q = X[i]
        w = [(T[:, (v + 2) % 3, 0] - T[:, (v + 1) % 3, 0]) * (q[:, 2] - T[:, (v + 1) % 3, 2])
             - (T[:, (v + 2) % 3, 2] - T[:, (v + 1) % 3, 2]) * (q[:, 0] - T[:, (v + 1) % 3, 0]) for v in range(3)]
        d = w[0] + w[1] + w[2]
        ok = np.abs(d) > 1e-9
        d = np.where(ok, d, 1.0)
        w = [x / d for x in w]
        ok &= (w[0] >= -1e-7) & (w[1] >= -1e-7) & (w[2] >= -1e-7)
        h = w[0] * T[:, 0, 1] + w[1] * T[:, 1, 1] + w[2] * T[:, 2, 1]
        ok &= np.abs(h - q[:, 1]) <= dy[i]
        i, h = i[ok], h[ok]
        s = np.argsort(-np.abs(h - X[i, 1]), kind="stable")                     # the closest is written last
        out[i[s]] = h[s]
        return out


def strips(P, ways, log=print, ledge=False, slit=False):
    """P (n, 3, 3): every drivable triangle; ways (m, 3): racing line + pit lane -> strip triangles (k, 3, 3), facing up.
    ledge: only wider gaps with lower ground beyond, closed with a slope
    slit: wider gaps (up to 3 m) with level ground beyond, closed flat (Nordschleife: slits of 0.3 to 2 m in Assetto Corsa's own verge,
    4 to 12 m from the line with no rail before them: a car that ran wide fell through)"""
    reach, tall = (LEDGE, DROP[1]) if ledge else (LEDGE, LEVEL) if slit else (OUT, DY)
    from scipy.spatial import cKDTree
    none = np.zeros((0, 3, 3))
    if not len(P) or len(ways) < 4:
        return none
    P = np.asarray(P, np.float64)
    kd = cKDTree(np.asarray(ways, np.float64)[:, [0, 2]])
    c = P.mean(1)
    P = P[kd.query(c[:, [0, 2]])[0] < NEAR + 1 + np.linalg.norm(P - c[:, None], axis=2).max(1)]
    if not len(P):
        return none
    # open edges: used by one triangle only, corners welded to the millimetre
    v = np.round(P.reshape(-1, 3) * 1000).astype(np.int64)
    v -= v.min(0)
    u = v.max(0) + 1
    inv = np.unique(v[:, 0] * u[2] + v[:, 2], return_inverse=True)[1]                # (x, z), then with the height
    inv = np.unique(inv * u[1] + v[:, 1], return_inverse=True)[1]
    I = inv.reshape(-1, 3)
    E = np.sort(np.concatenate([I[:, [0, 1]], I[:, [1, 2]], I[:, [2, 0]]]), axis=1)
    A = np.concatenate([P[:, 0], P[:, 1], P[:, 2]])
    B = np.concatenate([P[:, 1], P[:, 2], P[:, 0]])
    O = np.concatenate([P[:, 2], P[:, 0], P[:, 1]])                              # the corner across
    _, first, cnt = np.unique(E[:, 0] * (int(I.max()) + 1) + E[:, 1], return_index=True, return_counts=True)
    k = first[cnt == 1]
    A, B, O = A[k], B[k], O[k]
    D = (B - A)[:, [0, 2]]
    ln = np.linalg.norm(D, axis=1)
    k = ln > 0.01
    A, B, O, D, ln = A[k], B[k], O[k], D[k], ln[k]
    n = np.c_[-D[:, 1], D[:, 0]] / ln[:, None]
    n *= np.where((n * (O - A)[:, [0, 2]]).sum(1) > 0, -1.0, 1.0)[:, None]        # away from the triangle
    # places along them, STEP apart
    m = np.maximum(np.ceil(ln / STEP).astype(int), 1)
    e = np.repeat(np.arange(len(A)), m)
    j = np.arange(len(e)) - np.repeat(np.cumsum(m) - m, m)
    f = ((j + 0.5) / m[e])[:, None]
    X = A[e] * (1 - f) + B[e] * f
    k = kd.query(X[:, [0, 2]])[0] < NEAR
    e, j, X = e[k], j[k], X[k]
    if not len(e):
        return none
    cov = Cover(P)
    out3 = lambda d, i: X[i] + np.c_[n[e[i], 0] * d, np.zeros(len(i)), n[e[i], 1] * d]
    i = np.where(np.isnan(cov.near(out3(reach[0], np.arange(len(X))), tall)))[0]      # nothing right beyond the edge
    wide, high = np.zeros(len(X)), np.zeros(len(X))
    for d in reach[1:]:
        if not len(i):
            break
        h = cov.near(out3(d, i), tall)
        g = ~np.isnan(h)
        k = g & (h < X[i, 1] - DROP[0]) if ledge else g                           # ground at the same height: a gap that is meant
        wide[i[k]], high[i[k]] = d, h[k]
        i = i[~g]
    s = np.where(wide > 0)[0]
    if not len(s):
        return none
    count, widest = len(s), wide.max()
    # places next to each other on one edge with the same step: one strip
    dh = high[s] - X[s, 1]
    g = np.r_[0, np.cumsum((np.diff(e[s]) != 0) | (np.diff(j[s]) != 1) | (np.abs(np.diff(dh)) > (0.15 if ledge else 0.02)))]
    f0 = np.flatnonzero(np.r_[True, np.diff(g) > 0])
    f1 = np.r_[f0[1:], len(s)] - 1
    wide[s[f0]], high[s[f0]] = np.maximum.reduceat(wide[s], f0), X[s[f0], 1] + np.minimum.reduceat(dh, f0)
    s, last = s[f0], s[f1]
    a, b = (j[s] / m[e[s]])[:, None], ((j[last] + 1) / m[e[s]])[:, None]
    low = np.array([0, 0.01, 0])
    p, q = A[e[s]] * (1 - a) + B[e[s]] * a - low, A[e[s]] * (1 - b) + B[e[s]] * b - low
    v = np.c_[n[e[s], 0], np.zeros(len(s)), n[e[s], 1]] * (wide[s] + 0.03)[:, None]
    dy = np.minimum(high[s] - X[s, 1], 0.0)                                       # to the lower side where the ground steps
    v[:, 1] = high[s] - X[s, 1] if slit else np.where(high[s] >= X[s, 1], np.minimum(high[s] - X[s, 1], 0.05), dy)
    S = np.concatenate([np.stack([p, q, q + v], 1), np.stack([p, q + v, p + v], 1)])
    up = np.cross(S[:, 1] - S[:, 0], S[:, 2] - S[:, 0])[:, 1] < 0
    S[up] = S[up][:, [0, 2, 1]]
    if ledge:
        log(f"  ground: {count * STEP:.0f} m of open bank edges closed with a slope (up to {widest:.1f} m wide; a car over one fell through)")
        return S
    if slit:
        log(f"  ground: {count * STEP:.0f} m of open edges with level ground beyond closed (gaps up to {widest:.1f} m wide; a car over one fell through)")
        return S
    log(f"  ground: {count} narrow cracks between its pieces closed (up to {widest * 100:.0f} cm; a wheel over one finds no ground)")
    return S


# --- wider holes: drawn road without collision ------------------------------------------------------------------------------------------
PATCH_LINE, PATCH_LANE, SPAN = 18.0, 8.0, 4.0            # m from the racing line / the pit lane; m to the next solid ground, on both sides


def patches(sets, drawn, line, lane, log=print):
    """Holes in the ground near the track with a drawn surface over them (Nashville: a strip 2 m wide along 600 m of banking, in the
    source's own physics): the drawn surface becomes solid there. Only where solid ground at the same slope goes on at both sides of
    the hole. sets: {name: (n, 3, 3)} drivable triangles; drawn: (m, 3, 3) -> {name: triangles to add}; each piece joins the kind of ground next to it"""
    from scipy.spatial import cKDTree
    from .walls import _split
    names = [k for k in sets if len(sets[k])]
    if not names or not len(drawn) or len(line) < 4:
        return {}
    from .common import left_of, tangents
    from .gamedata import resample
    ways = [(resample(np.asarray(q, np.float64)[:, :3], 1.0, closed=c)[0], r, c) for q, r, c in ((line, PATCH_LINE, True), (lane, PATCH_LANE, False))
            if len(q) > 3]
    trees = [(cKDTree(q[:, [0, 2]]), r) for q, r, _ in ways]

    def near(P, more=0.0):
        c = P.mean(1)
        r = np.linalg.norm(P - c[:, None], axis=2).max(1)
        return P[np.any([t.query(c[:, [0, 2]])[0] < w + r + more for t, w in trees], axis=0)]
    G = [near(sets[k], SPAN + 1) for k in names]
    kind = np.repeat(np.arange(len(names)), [len(x) for x in G])
    G = np.concatenate(G)
    if not len(G):
        return {}
    g = Cover(G)
    # walk outward from the line: the spots where the ground ends under the walker
    spots = []
    for q, most, closed in ways:
        side = left_of(tangents(q, closed)) * [1.0, 0.0, 1.0]
        h = g.near(q, 2.0)
        y0 = np.where(np.isnan(h), q[:, 1], h)
        for sg in (1.0, -1.0):
            y, gone = y0.copy(), np.zeros(len(q))
            for o in np.arange(0.0, most, 0.5):
                x = q + side * sg * o
                x[:, 1] = y
                h = g.near(x, 0.5 + 0.7 * gone)
                gone = np.where(np.isnan(h), gone + 0.5, 0.0)
                spots.append(x[np.isnan(h)])
                y = np.where(np.isnan(h), y, h)
    spots = np.concatenate(spots)
    if not len(spots):
        return {}
    ks = cKDTree(spots[:, [0, 2]])
    c = drawn.mean(1)
    r = np.linalg.norm(drawn - c[:, None], axis=2).max(1)
    c, lo, hi = c[:, [0, 2]], spots[:, [0, 2]].min(0), spots[:, [0, 2]].max(0)
    k = ((c > lo - r[:, None] - 1) & (c < hi + r[:, None] + 1)).all(1)
    for small in (True, False):                          # the search reach is the largest triangle's: the few huge ones on their own
        i = np.where(k & ((r < 4.0) == small))[0]
        if len(i):
            k[i] = ks.query(c[i], distance_upper_bound=float(r[i].max()) + 1.0, workers=-1)[0] < r[i] + 0.8
    D = drawn[k]
    n = np.cross(D[:, 1] - D[:, 0], D[:, 2] - D[:, 0])
    D = D[np.abs(n[:, 1]) > 0.75 * (np.linalg.norm(n, axis=1) + 1e-12)]
    if not len(D):
        return {}
    P = near(_split(near(_split(D, 12.0)[0]), 0.8)[0])
    P = P[ks.query(P.mean(1)[:, [0, 2]])[0] < 1.2] if len(P) else P
    if not len(P):
        return {}
    c = P.mean(1)
    k = np.isnan(g.near(c, 2.0))                 # nothing solid just above or below: a drawn layer under the road is no hole
    P, c = P[k], c[k]
    if not len(P):
        return {}
    ok = np.zeros(len(P), bool)
    for a in np.arange(0, np.pi, np.pi / 6):
        v = np.array([np.cos(a), 0.0, np.sin(a)])
        ends = []
        for sg in (1.0, -1.0):
            far, h = np.full(len(P), np.nan), np.full(len(P), np.nan)
            for d in (0.75, 1.5, 2.5, SPAN):
                x = g.near(c + v * sg * d, 0.7 * d + 0.1)
                new = np.isnan(far) & ~np.isnan(x)
                far[new], h[new] = d, x[new]
            ends.append((far, h))
        (d1, h1), (d2, h2) = ends
        with np.errstate(invalid="ignore"):      # on the straight line from the ground on one side to the ground on the other
            ok |= np.abs(h1 + (h2 - h1) * d1 / (d1 + d2) - c[:, 1]) < 0.25
    P, c = P[ok], c[ok]
    area = float(np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum() / 2) if len(P) else 0.0
    if area < 2.0:
        return {}
    j = cKDTree(G.mean(1)).query(c, k=min(8, len(G)))[1].reshape(len(P), -1)
    pick = np.array([np.bincount(x).argmax() for x in kind[j]])
    log(f"  ground: {area:.0f} m2 of drawn surface near the track had no collision under it (a car would fall through): made solid")
    return {names[i]: P[pick == i] for i in np.unique(pick)}
