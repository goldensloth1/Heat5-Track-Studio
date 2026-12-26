"""How far a car can move sideways from the racing line before it meets a wall: exact, against the collision's own triangles.

The edge scan in gamedata.py looks every 4 m in 0.5 m cells, and its result only counts where it is 2 m off the source's own edges; on
a street circuit that let the AI's lanes run through the walls (Gold Coast: 133 places, up to 5 m; all 24 cars jammed there). On Heat
5's own tracks no lane reaches past a wall anywhere."""
import numpy as np

CELL = 4.0
HEIGHTS = (0.12, 0.35, 0.8)      # over the ground: a low chicane block (Gold Coast: 0.2 - 0.35 m) stops a car as well as a wall


class Walls:
    """Every wall triangle is listed in the cells of a grid it lies over, in a grid coarse enough for it: at most MOST cells a triangle
    (4 m cells, then 32 m, 256 m ...). In one grid of 4 m cells a single wall a few km long, standing askew to the axes, listed millions
    of cells (see seal.Cover: that froze a PC)."""
    MOST, GROW = 64, 8

    def __init__(self, V, T):
        P = np.asarray(V, np.float64)[np.asarray(T, np.int64)] if len(T) else np.zeros((0, 3, 3))
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        ln = np.linalg.norm(n, axis=1)
        k = (ln > 1e-6) & (np.abs(n[:, 1]) < 0.9 * ln)
        self.P, self.n = P[k], n[k] / ln[k, None]
        self.t, self.grids = np.zeros(0, np.int64), []
        if not len(self.P):
            return
        q = self.P[:, :, [0, 2]]
        o = q.min((0, 1)) - 4096.0
        qlo, qhi = q.min(1) - o, q.max(1) - o
        left, cell = np.arange(len(q)), CELL
        while len(left):
            # in every cell within a quarter of a cell of its box: first() looks into the cells under points half a cell apart along a
            # ray, and a ray that only clips the corner of a cell between two of them never looked into that cell (a 2.4 m wall 1.3 m
            # ahead was not found; 5 in 2,000 random rays)
            lo, hi = np.floor((qlo[left] - cell / 4) / cell).astype(np.int64), np.floor((qhi[left] + cell / 4) / cell).astype(np.int64)
            cnt = (hi - lo + 1).prod(1)
            fits = cnt <= self.MOST
            if fits.any():
                lo, hi, cnt, ids = lo[fits], hi[fits], cnt[fits], left[fits]
                w = int(hi[:, 0].max()) + 2
                wx = hi[:, 0] - lo[:, 0] + 1
                t = np.repeat(np.arange(len(ids)), cnt)
                j = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
                key = (lo[t, 1] + j // wx[t]) * w + lo[t, 0] + j % wx[t]
                s = np.argsort(key, kind="stable")
                self.grids.append((cell, o, w, ids[t[s]], key[s]))
            left, cell = left[~fits], cell * self.GROW
        self.t = np.concatenate([g[3] for g in self.grids])

    PAIRS = 2_000_000                                                    # ray - triangle pairs looked at in one go (about 0.5 GB)

    def first(self, O, D, reach):
        """distance along each ray (O + s D, D of length 1) to the first wall, inf when there is none within reach"""
        best = np.full(len(O), np.inf)
        for cell, o, w, tris, key in self.grids:
            for f in np.arange(0.0, reach + cell / 2, cell / 2):
                i = np.where(best > f - cell)[0]
                c = np.floor(((O[i] + D[i] * f)[:, [0, 2]] - o) / cell).astype(np.int64)
                ok = (c[:, 0] >= 0) & (c[:, 0] < w) & (c[:, 1] >= 0)
                i, k = i[ok], (c[:, 1] * w + c[:, 0])[ok]
                a = np.searchsorted(key, k, "left")
                m = np.searchsorted(key, k, "right") - a
                some = m > 0
                i, a, m = i[some], a[some], m[some]
                # in parts: a million rays through a dense fence met 45 million triangles in one step (Sochi: 3 GB for one array)
                part = (np.cumsum(m) - m) // self.PAIRS
                for x in np.split(np.arange(len(m)), np.flatnonzero(np.diff(part)) + 1):
                    if len(x):
                        self._nearest(O, D, reach, best, i[x], a[x], m[x], tris)
        return best

    def _nearest(self, O, D, reach, best, i, a, m, tris):
        """best[i] = the nearest hit of ray i among its triangles tris[a : a + m]"""
        r = np.repeat(np.arange(len(i)), m)
        t = tris[a[r] + np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)]
        r = i[r]
        n, P = self.n[t], self.P[t]
        dn = np.einsum("ij,ij->i", n, D[r])
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.einsum("ij,ij->i", n, P[:, 0] - O[r]) / dn
        g = np.where((np.abs(dn) > 1e-3) & (s >= 0) & (s <= reach) & (s < best[r]))[0]
        q = O[r[g]] + D[r[g]] * s[g, None]
        inside = np.ones(len(g), bool)
        for x, y in ((0, 1), (1, 2), (2, 0)):
            e = P[g, y] - P[g, x]
            inside &= np.einsum("ij,ij->i", np.cross(e, q - P[g, x]), n[g]) >= -0.01 * np.linalg.norm(e, axis=1)
        np.minimum.at(best, r[g[inside]], s[g[inside]])


OUT = (0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 11.0, 15.0, 20.0, 25.0)       # the rays follow the ground from one of these to the next


def sides(W, R, Lv, height, every=3):
    """(left, right): room to the first wall at every station of the line. height(x, z, hint) = the ground there or None: the rays run
    over the ground as it lies (a straight one goes over a 0.2 m block on a crowned road)."""
    from scipy.spatial import cKDTree
    n = len(R)
    idx = np.arange(0, n, every)
    # the walls' own corners: a ray every metre goes past a barrier that points its end at the track (Sebring 1970's hairpin: the whole
    # field ran into the end of a rail)
    Q, near, side = np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros(0)
    if len(W.t):
        Q = W.P.reshape(-1, 3)
        top, low = np.repeat(W.P[:, :, 1].max(1), 3), np.repeat(W.P[:, :, 1].min(1), 3)
        d, near = cKDTree(R[:, [0, 2]]).query(Q[:, [0, 2]], distance_upper_bound=OUT[-1])
        k = np.isfinite(d)
        Q, near, top, low = Q[k], near[k], top[k], low[k]
        side = np.einsum("ij,ij->i", (Q - R[near])[:, [0, 2]], Lv[near][:, [0, 2]])
    at = np.arange(n)
    out = []
    for sg in (1.0, -1.0):
        Y = np.zeros((len(OUT), len(idx)))
        Y[0] = R[idx, 1]
        for k in range(1, len(OUT)):
            for a, i in enumerate(idx):
                q = R[i] + Lv[i] * sg * OUT[k]
                h = height(q[0], q[2], Y[k - 1, a] + 0.6)
                Y[k, a] = h if h is not None and abs(h - Y[k - 1, a]) < 0.6 * (OUT[k] - OUT[k - 1]) + 0.1 else Y[k - 1, a]
        room = np.full(n, np.inf)
        Yn = np.stack([np.interp(at, idx, y, period=n) for y in Y])
        for k in range(1, len(OUT)):
            todo = np.where(~np.isfinite(room))[0]
            if not len(todo):
                break
            A, B = (R[todo] + Lv[todo] * sg * OUT[m] for m in (k - 1, k))
            A[:, 1], B[:, 1] = Yn[k - 1, todo], Yn[k, todo]
            D = B - A
            ln = np.linalg.norm(D, axis=1)
            d = np.min([W.first(A + [0.0, h, 0.0], D / ln[:, None], float(ln.max())) for h in HEIGHTS], axis=0) / ln
            room[todo] = np.where(d <= 1.0, OUT[k - 1] + d * (OUT[k] - OUT[k - 1]), np.inf)
        if len(Q):
            far = side * sg
            m = np.clip(np.searchsorted(OUT, far), 1, len(OUT) - 1)
            g = Yn[m - 1, near]                              # the ground there
            ok = (far > 0) & (top > g + HEIGHTS[0]) & (low < g + HEIGHTS[-1])
            for o in (-1, 0, 1):
                np.minimum.at(room, (near[ok] + o) % n, far[ok])
        out.append(room)
    return out


def hold_in(edge, room, sigma=4.0, gap=0.1):
    """An edge distance per metre, brought in wherever it reaches past the wall; sigma (m) = how gently it gets there and back."""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d
    cap = np.minimum(room - gap, 40.0)
    if not (edge > cap).any():
        return edge
    over = np.where(edge > cap, cap, edge)
    return np.minimum(edge, gaussian_filter1d(minimum_filter1d(np.minimum(over, edge), int(4 * sigma) + 3, mode="wrap"), sigma, mode="wrap"))
