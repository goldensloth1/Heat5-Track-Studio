"""Narrow cracks between the ground's pieces near the track, closed from below.

Road, kerb and verge meshes often leave a few centimetres between them (Volusia: 18 cm along a turn). Heat 5 looks for the ground with
one ray per wheel, straight down; in a crack it finds the catch plane 15 m below. Each open edge with ground again within WIDEST
beyond it gets a strip across the crack, a centimetre under the surface, so nothing stands proud."""
import numpy as np

NEAR = 14.0                                                                     # m from the racing line / pit lane
STEP = 0.25                                                                     # m along an edge
OUT = np.array([0.005, 0.015, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4])    # m beyond it
DY = 0.8                                                                        # m: other ground this much higher / lower is another level


class Cover:
    """heights of the triangles over / under many points at once"""

    def __init__(self, P, cell=1.0):
        self.P, self.cell = P, cell
        q = P[:, :, [0, 2]]
        lo, hi = (np.floor(f / cell).astype(np.int64) for f in (q.min(1), q.max(1)))
        self.o, self.w = lo.min(0), int(np.ptp(np.r_[lo[:, 0], hi[:, 0]])) + 3
        wx, cnt = hi[:, 0] - lo[:, 0] + 1, (hi - lo + 1).prod(1)
        t = np.repeat(np.arange(len(P)), cnt)
        j = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        key = (lo[t, 1] + j // wx[t] - self.o[1]) * self.w + lo[t, 0] + j % wx[t] - self.o[0]
        s = np.argsort(key, kind="stable")
        self.t, self.key = t[s], key[s]

    def near(self, X, dy):
        """the height of the ground closest to each point's own height, nan where none is within dy"""
        out = np.full(len(X), np.nan)
        for a in range(0, len(X), 200000):
            out[a:a + 200000] = self._near(X[a:a + 200000], dy)
        return out

    def _near(self, X, dy):
        c = np.floor(X[:, [0, 2]] / self.cell).astype(np.int64) - self.o
        k = c[:, 1] * self.w + c[:, 0]
        k = np.where((c >= 0).all(1) & (c[:, 0] < self.w), k, -1)
        a = np.searchsorted(self.key, k, "left")
        m = np.searchsorted(self.key, k, "right") - a
        out = np.full(len(X), np.nan)
        if not m.sum():
            return out
        i = np.repeat(np.arange(len(X)), m)
        T = self.P[self.t[a[i] + np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)]]
        q = X[i]
        w = [(T[:, (v + 2) % 3, 0] - T[:, (v + 1) % 3, 0]) * (q[:, 2] - T[:, (v + 1) % 3, 2])
             - (T[:, (v + 2) % 3, 2] - T[:, (v + 1) % 3, 2]) * (q[:, 0] - T[:, (v + 1) % 3, 0]) for v in range(3)]
        d = w[0] + w[1] + w[2]
        ok = np.abs(d) > 1e-9
        d = np.where(ok, d, 1.0)
        w = [x / d for x in w]
        ok &= (w[0] >= -1e-7) & (w[1] >= -1e-7) & (w[2] >= -1e-7)
        h = w[0] * T[:, 0, 1] + w[1] * T[:, 1, 1] + w[2] * T[:, 2, 1]
        ok &= np.abs(h - q[:, 1]) <= dy
        i, h = i[ok], h[ok]
        s = np.argsort(-np.abs(h - X[i, 1]), kind="stable")                     # the closest is written last
        out[i[s]] = h[s]
        return out


def strips(P, ways, log=print):
    """P (n, 3, 3): every drivable triangle; ways (m, 3): racing line + pit lane -> strip triangles (k, 3, 3), facing up"""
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
    i = np.where(np.isnan(cov.near(out3(OUT[0], np.arange(len(X))), DY)))[0]      # nothing right beyond the edge
    wide, high = np.zeros(len(X)), np.zeros(len(X))
    for d in OUT[1:]:
        if not len(i):
            break
        h = cov.near(out3(d, i), DY)
        g = ~np.isnan(h)
        wide[i[g]], high[i[g]] = d, h[g]
        i = i[~g]
    s = np.where(wide > 0)[0]
    if not len(s):
        return none
    count, widest = len(s), wide.max()
    # places next to each other on one edge with the same step: one strip
    dh = high[s] - X[s, 1]
    g = np.r_[0, np.cumsum((np.diff(e[s]) != 0) | (np.diff(j[s]) != 1) | (np.abs(np.diff(dh)) > 0.02))]
    f0 = np.flatnonzero(np.r_[True, np.diff(g) > 0])
    f1 = np.r_[f0[1:], len(s)] - 1
    wide[s[f0]], high[s[f0]] = np.maximum.reduceat(wide[s], f0), X[s[f0], 1] + np.minimum.reduceat(dh, f0)
    s, last = s[f0], s[f1]
    a, b = (j[s] / m[e[s]])[:, None], ((j[last] + 1) / m[e[s]])[:, None]
    low = np.array([0, 0.01, 0])
    p, q = A[e[s]] * (1 - a) + B[e[s]] * a - low, A[e[s]] * (1 - b) + B[e[s]] * b - low
    v = np.c_[n[e[s], 0], np.zeros(len(s)), n[e[s], 1]] * (wide[s] + 0.03)[:, None]
    dy = np.minimum(high[s] - X[s, 1], 0.0)                                       # to the lower side where the ground steps
    v[:, 1] = np.where(high[s] >= X[s, 1], np.minimum(high[s] - X[s, 1], 0.05), dy)
    S = np.concatenate([np.stack([p, q, q + v], 1), np.stack([p, q + v, p + v], 1)])
    up = np.cross(S[:, 1] - S[:, 0], S[:, 2] - S[:, 0])[:, 1] < 0
    S[up] = S[up][:, [0, 2, 1]]
    log(f"  ground: {count} narrow cracks between its pieces closed (up to {widest * 100:.0f} cm; a wheel over one finds no ground)")
    return S
