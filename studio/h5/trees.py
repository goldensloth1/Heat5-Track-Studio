"""3D trees out of the flat ones (user, 2026-12-23: "no more 2d trees").

Most Assetto Corsa and NR2003 trees are one picture on two or three crossing panels. Close to the road that shows: the crown has no depth and
turns into a cross from above. Here such a tree gets a crown of leaf clusters instead, cut out of ITS OWN picture (never another game's
art): the picture's outline gives the crown's radius at every height and the clusters (two leaf cards at an angle) fill that shape on all
sides. The trunk is a round, tapered stem and the limbs run from it into the crown, both in the bark of the same picture.

find(P, U, T)       the flat trees in a mesh: upright panels that share a foot and one picture
Model(picture)      the 3D tree of one picture: texture sheet (picture + clusters) + a few differently grown versions
Trees further from the track than NEAR keep their panels (the car never sees them from close by), so the vertex count stays in hand.
"""
import re

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

NAME = re.compile(r"(?<!s)tree|kstree|forest|pine|birch|\\boak|maple|spruce|cedar|cypress|poplar|foliage|vegetation|baum|arbre", re.I)
NOT = re.compile(r"people|crowd|spectat|person|flag|light|lamp|sign|banner|shadow|palm|fence|grass", re.I)
RANGES = ((60.0, 130.0), (45.0, 100.0), (30.0, 75.0), (20.0, 50.0))     # m from the racing line: (full trees, simpler trees); further = flat
BUDGET = 2_500_000           # vertices for all of a track's trees (stock Heat 5 tracks have ~3 M in all)
FULL = dict(sides=7, faces=5, inner=3, limbs=8)
SIMPLE = dict(sides=5, faces=3, inner=0, limbs=0)
VERSIONS = 4
VERSION = 3                  # raise when the texture sheets change (the art step keeps its textures by name)
MAX_PICTURES = 48
BANDS = 4                    # height bands of the crown = rows of the sheet
GAP = 0.15                   # of a cell: see-through strip between bark and leaves
COLS = 8                     # cells across the sheet: 2 of bark, then edge A, edge B, face 1, face 2, inner, tip / inner 2


def _pieces(P, T):
    """component number of every triangle, corners welded at 2 cm"""
    _, w = np.unique(np.round(P / 0.02).astype(np.int64), axis=0, return_inverse=True)
    J = w.ravel()[T]
    n = int(J.max()) + 1
    g = coo_matrix((np.ones(len(J) * 2), (np.r_[J[:, 0], J[:, 1]], np.r_[J[:, 1], J[:, 2]])), shape=(n, n))
    return connected_components(g, directed=False)[1][J[:, 0]]


def wall_row(P, T):
    """Is this solid piece a stretch of wall (all of it in one plane)? NR2003 paints rows of trees on walls, piece by piece; a piece 19 m long
    and 15 m high passed for one tree, and the rest of it stayed solid with nothing drawn (AVUS, 516 m of invisible wall). A solid tree
    has panels that cross."""
    P, T = np.asarray(P, np.float64), np.asarray(T, np.int64)
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    A = np.hypot(n[:, 0], n[:, 2])
    k = A > 1e-6 + 0.3 * np.abs(n[:, 1])
    if not k.any():
        return False
    d = n[k][:, [0, 2]] / A[k][:, None]
    return bool((np.abs(d @ d[A[k].argmax()]) > 0.7).all())


def find(P, U, T):
    """-> (trees, rest): trees = [dict(foot, height, width, yaw, rect (u0, v0, u1, v1), flip, tris)], rest = the triangles that are none.
    A flat tree: upright panels only, 2 to 45 m high, no wider than 1.7 x its height, all showing the same upright part of the picture."""
    P, U, T = np.asarray(P, np.float64), np.asarray(U, np.float64), np.asarray(T, np.int64)
    if not len(T):
        return [], T
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    A = np.linalg.norm(fn, axis=1)
    fn = fn / (A[:, None] + 1e-12)
    comp = _pieces(P, T)
    order = np.argsort(comp, kind="stable")
    parts = np.split(order, np.nonzero(np.diff(comp[order]))[0] + 1)
    info = []
    for t in parts:
        v = np.unique(T[t])
        p, u = P[v], U[v]
        lo, hi = p.min(0), p.max(0)
        info.append((t, lo, hi, u.min(0), u.max(0), float((np.abs(fn[t, 1]) * A[t]).sum() / max(A[t].sum(), 1e-9)), v))
    # panels that are not welded to each other: same foot, same height, same part of the picture
    keys = {}
    for i, (t, lo, hi, u0, u1, ny, v) in enumerate(info):
        c = (lo + hi) / 2
        h = hi[1] - lo[1]
        k = (int(round(c[0] / 0.6)), int(round(c[2] / 0.6)), int(round(lo[1] / 0.6)), int(round(h / 0.6)), *np.round(u0, 1), *np.round(u1, 1))
        keys.setdefault(k, []).append(i)
    trees, used = [], np.zeros(len(T), bool)
    for ids in keys.values():
        t = np.concatenate([info[i][0] for i in ids])
        lo, hi = np.min([info[i][1] for i in ids], 0), np.max([info[i][2] for i in ids], 0)
        u0, u1 = np.min([info[i][3] for i in ids], 0), np.max([info[i][4] for i in ids], 0)
        ny = max(info[i][5] for i in ids)
        h = hi[1] - lo[1]
        if ny > 0.2 or not 2.0 <= h <= 45.0 or len(t) > 200 or (u1 - u0 > 1.02).any() or (u1 - u0 < 0.02).any():
            continue
        # one side of one panel. Often three half panels meet at the trunk (seen from any side, two of them make up the picture), and
        # the two sides of a panel show different halves of it: so one side is fitted, and the picture's scale on it gives the width
        az = np.degrees(np.arctan2(fn[t, 2], fn[t, 0]))
        first = az[np.argmax(A[t])]
        side = t[np.abs((az - first + 180) % 360 - 180) < 12]
        d = np.array([-np.sin(np.radians(first)), 0.0, np.cos(np.radians(first))])           # along the panel
        mid = (u0[0] + u1[0]) / 2
        fit = None
        for s in (side, side[U[T[side], 0].mean(1) < mid], side[U[T[side], 0].mean(1) >= mid]):
            v = np.unique(T[s])
            if len(v) < 3:
                continue
            lat = P[v] @ d
            X = np.c_[lat - lat.mean(), P[v, 1] - P[v, 1].mean(), np.ones(len(v))]
            f, *_ = np.linalg.lstsq(X, U[v], rcond=None)
            if np.abs(X @ f - U[v]).max() < 0.06 and abs(f[1, 0]) * h < 0.25 * (u1[0] - u0[0]) and abs(f[1, 1]) * h > 0.6 * (u1[1] - u0[1]) \
                    and abs(f[0, 0]) > 1e-4:
                fit = f
                break
        if fit is None:
            continue
        width = float((u1[0] - u0[0]) / abs(fit[0, 0]))
        if width < 0.12 * h or width > 1.7 * h or width > 2.5 * max(hi[0] - lo[0], hi[2] - lo[2]):
            continue
        trees.append(dict(foot=_foot(P, U, T[t], u0, u1, lo),
                          height=float(h), width=width, yaw=float(np.radians(first)), rect=(float(u0[0]), float(u0[1]), float(u1[0]), float(u1[1])),
                          up=bool(fit[1, 1] > 0), tris=t))
        used[t] = True
    return trees, T[~used]


def _foot(P, U, T, u0, u1, lo):
    """the trunk: where the middle of the picture is (the panels meet there), at the lowest height"""
    v = np.unique(T)
    near = np.abs(U[v, 0] - (u0[0] + u1[0]) / 2) < 0.12 * (u1[0] - u0[0])
    c = P[v[near]].mean(0) if near.any() else (P[v].min(0) + P[v].max(0)) / 2
    return np.array([c[0], lo[1], c[2]])


def crop(img, rect, up, size=(512, 1024)):
    """the tree's picture, top row = top of the tree, from the texture (h, w, 4) in 0..1 with v = 0 at the first row"""
    h, w = img.shape[:2]
    u = rect[0] + (np.arange(size[0]) + 0.5) / size[0] * (rect[2] - rect[0])
    v = rect[1] + (np.arange(size[1]) + 0.5) / size[1] * (rect[3] - rect[1])
    if up:
        v = v[::-1]
    # area average when the source is finer than the sheet, else the nearest texel (the alpha edges stay sharp)
    kx, ky = max(1, int(round((rect[2] - rect[0]) * w / size[0]))), max(1, int(round(abs(rect[3] - rect[1]) * h / size[1])))
    out, wsum = np.zeros((size[1], size[0], 4), np.float64), 0
    for ox in (np.arange(kx) - (kx - 1) / 2):
        for oy in (np.arange(ky) - (ky - 1) / 2):
            x, y = np.floor(u * w + ox).astype(int) % w, np.floor(v * h + oy).astype(int) % h
            s = img[np.ix_(y, x)].astype(np.float64)
            out[..., :3] += s[..., :3] * (s[..., 3:] + 1e-3)
            out[..., 3] += s[..., 3]
            wsum += 1
    out[..., :3] /= (out[..., 3:] + 1e-3 * wsum)
    out[..., 3] /= wsum
    return out.astype(np.float32)


def bleed(a, n=24):
    """leaf colour under the see-through texels, so the edges don't get a dark or white rim when the texture is drawn small"""
    w = (a[..., 3:] > 0.4).astype(np.float32)
    rgb, ww = a[..., :3] * w, w.copy()
    col, got = rgb.copy(), w.copy()
    H, W = a.shape[:2]
    pad = ((0, -H % 4), (0, -W % 4), (0, 0))
    small = [np.pad(x, pad).reshape((H + 3) // 4, 4, (W + 3) // 4, 4, -1).mean((1, 3)) for x in (rgb, ww)]
    for s in (2, 6, n):
        if s <= 2:
            b, bw = gaussian_filter(rgb, (s, s, 0)), gaussian_filter(ww, (s, s, 0))
        else:                                                                    # wide blurs at a quarter of the size: the same colours, 16x less work
            b, bw = (gaussian_filter(x, (s / 4, s / 4, 0)).repeat(4, 0).repeat(4, 1)[:H, :W] for x in small)
        f = b / np.maximum(bw, 1e-5)
        m = (got < 0.5) & (bw > 1e-3)
        col, got = np.where(m, f, col), np.where(m, 1.0, got)
    mean = rgb.reshape(-1, 3).sum(0) / max(ww.sum(), 1.0)
    out = a.copy()
    out[..., :3] = np.where(got > 0.5, col, mean)
    return out


class Model:
    """The 3D tree of one picture, 1 high and 1 wide (x, z in -0.5..0.5); mesh(version) -> (P, N, U, T)."""

    def __init__(self, pic, aspect, seed=1):
        """pic: crop() result; aspect: the tree's width / height"""
        self.aspect = aspect
        self.sz = pic.shape[0]                                                   # the texture sheet is as high as the picture
        self.cell = self.sz // BANDS
        rng = np.random.default_rng(seed)
        H, W = pic.shape[:2]
        solid = pic[..., 3] > 0.4
        rows = solid.sum(1) / W
        self.ok = bool(solid.mean() > 0.08)
        if not self.ok:
            return
        # the crown's outline: half width left / right of the trunk at 32 heights (0 = foot)
        n = 32
        xs = (np.arange(W) + 0.5) / W - 0.5
        base = solid[int(H * 0.9):]
        self.trunk_x = float((base * xs).sum() / base.sum()) if base.sum() > 20 else 0.0
        prof = np.zeros(n)
        cen = np.zeros(n)
        for i in range(n):
            s = solid[int(H * (1 - (i + 1) / n)):max(int(H * (1 - i / n)), 1)]
            col = s.mean(0)
            x = np.nonzero(col > 0.12)[0]
            if len(x):
                prof[i], cen[i] = (x[-1] - x[0] + 1) / W / 2, (xs[x[0]] + xs[x[-1]]) / 2
        top = prof.max()
        crown = np.nonzero(prof > 0.45 * top)[0]
        lo = crown[0]
        while lo > 0 and prof[lo - 1] > 0.3 * top:
            lo -= 1
        hi = np.nonzero(prof > 0.02)[0][-1]
        self.y0, self.y1 = lo / n, (hi + 1) / n
        self.prof, self.cen = gaussian_filter(prof, 0.8, mode="nearest"), cen
        self._bark(pic, solid)
        self._crown(pic, solid, rng)
        # kept as the bytes the file gets, without the pieces it was made of: as floats 17 kinds of tree held more than 5 GB (Zolder 2017)
        self._bytes = (np.clip(self._sheet(pic), 0, 1) * 255 + 0.5).astype(np.uint8)
        del self.bark, self.cells
        self.seed = seed

    @property
    def sheet(self):
        """the texture (h, w, 4) in 0..1"""
        return self._bytes.astype(np.float32) / 255

    def _bark(self, pic, solid):
        """the trunk's half width (of the tree's width) and its bark, from the rows below the crown (else the lowest rows)"""
        H, W = pic.shape[:2]
        cx = int((self.trunk_x + 0.5) * W)
        y0 = max(self.y0, 0.06)
        rows, half = [], []
        for y in range(int(H * (1 - y0)), int(H * 0.985)):
            r = solid[y]
            if not r[max(cx - 3, 0):cx + 4].any():
                continue
            a = b = cx if r[cx] else cx - 3 + int(np.argmax(r[max(cx - 3, 0):cx + 4]))
            while a > 0 and r[a - 1]:
                a -= 1
            while b < W - 1 and r[b + 1]:
                b += 1
            rows.append((y, a, b))
            half.append((b - a + 1) / 2 / W)
        w = float(np.percentile(half, 30)) if half else 0.02
        self.trunk = float(np.clip(w * self.aspect, 0.009, 0.045))               # radius, of the tree's height
        px = max(self.trunk / self.aspect * W * 0.8, 1.5)
        use = [y for (y, _, _), h_ in zip(rows, half) if h_ < 2.2 * w] or [int(H * 0.95)]
        x = cx + np.linspace(-px, px, self.sz // 2)
        ys = np.interp(np.linspace(0, 1, self.sz // 2), np.linspace(0, 1, len(use)), use)
        y0_, x0_ = np.floor(ys).astype(int).clip(0, H - 1), np.floor(x).astype(int).clip(0, W - 1)
        x1_, f = (x0_ + 1).clip(0, W - 1), (x - np.floor(x))[None, :, None]
        full = bleed(pic)
        b = full[np.ix_(y0_, x0_)][..., :3] * (1 - f) + full[np.ix_(y0_, x1_)][..., :3] * f
        b = np.vstack([b, b[::-1]])                                              # tiles without a seam up the trunk
        self.bark = np.dstack([b, np.ones(b.shape[:2], np.float32)])

    def _crown(self, pic, solid, rng):
        """The crown's pieces, by height band (row 0 = top): the two sides of the picture out to its true outline (they stand edge on to the
        trunk), two pieces of its middle (they face outwards), darker ones for the inside, and the tip. Every piece is used at the height
        it has in the picture, so a fir keeps its tiers and its point. Shade is painted in: darker inside and low down."""
        H, W = pic.shape[:2]
        n = self.cell
        full = bleed(pic)
        full[..., 3] = pic[..., 3]
        # the picture's own flat trunk goes: the round one stands there
        flat = max(1.6 * self.trunk / self.aspect, 0.02) * W
        low_ = int(H * (1 - max(self.y0 + 0.12 * (self.y1 - self.y0), 0.14)))
        cx = (0.5 + self.trunk_x) * W
        full[low_:, max(int(cx - flat), 0):int(cx + flat) + 1, 3] = 0
        lum = pic[..., :3].mean(-1)
        tx = (0.5 + self.trunk_x) * W
        g, gx = np.meshgrid((np.arange(n) + 0.5) / n * 2 - 1, (np.arange(n) + 0.5) / n * 2 - 1, indexing="ij")

        def take(x0, x1, y0, y1):
            """the picture's rectangle (pixels, may reach outside) as one cell"""
            x = x0 + (np.arange(n) + 0.5) / n * (x1 - x0)
            y = y0 + (np.arange(n) + 0.5) / n * (y1 - y0)
            xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
            c = full[np.ix_(yi.clip(0, H - 1), xi.clip(0, W - 1))].copy()
            c[..., 3] *= ((yi >= 0) & (yi < H))[:, None] * ((xi >= 0) & (xi < W))[None, :]
            L = lum[np.ix_(yi.clip(0, H - 1), xi.clip(0, W - 1))]
            L = L - gaussian_filter(L, n / 14)
            return c, gaussian_filter(np.clip(L / (L.std() + 1e-4), -2, 2) / 2, 1.0)

        def wave(t):
            return sum(rng.uniform(0.03, 0.08) * np.sin(m * t + rng.uniform(0, 6.28)) for m in (2, 3, 5, 9))

        def shade(c, k):
            c[..., :3] = np.clip(c[..., :3] * (k[..., None] if np.ndim(k) else k), 0, 1)
            return c
        ch = self.y1 - self.y0
        self.bands, self.cells = [], []
        for b in range(BANDS):
            top, bot = self.y1 - ch * (b / BANDS - 0.1), self.y1 - ch * ((b + 1) / BANDS + 0.12)
            top, bot = min(top, 1.0), max(bot, self.y0 - 0.02)
            yp0, yp1 = H * (1 - top), H * (1 - bot)
            cols = np.nonzero(solid[int(max(yp0, 0)):int(min(yp1, H))].mean(0) > 0.03)[0]
            xl, xr = (cols[0], cols[-1] + 1) if len(cols) else (tx - 0.1 * W, tx + 0.1 * W)
            xl, xr = min(xl, tx - 0.03 * W), max(xr, tx + 0.03 * W)
            low = 1.12 - 0.26 * (b + 0.5) / BANDS                                  # the crown shades its own lower branches
            row = []
            for out in (xr, xl):                                                # inner end first: u runs from the trunk outwards
                c, L = take(tx, out, yp0, yp1)
                t = (gx + 1) / 2
                keep = (np.abs(g) < 0.86 + wave(gx * 3) + 0.2 * L) | ((b == 0) & (g < 0)) | ((b == BANDS - 1) & (g > 0))
                c[..., 3] *= keep
                row.append(shade(c, low * (0.66 + 0.5 * np.clip(t * 1.3, 0, 1))))
            half = 0.62 * min(tx - xl, xr - tx) + 0.1 * (xr - xl)
            hy = (yp1 - yp0) / 2
            for k in range(4):
                cx = tx + (rng.uniform(0.15, 0.35) * half * (1 if k % 2 else -1))
                c, L = take(cx - half, cx + half, (yp0 + yp1) / 2 - hy, (yp0 + yp1) / 2 + hy)
                r = np.hypot(g, gx) - wave(np.arctan2(g, gx))
                c[..., 3] *= (0.84 + 0.25 * L - r) > 0
                row.append(shade(c, low * (1.14 if k < 2 else 0.62) * (1 - 0.14 * g)))
            self.bands.append(dict(y=((top + bot) / 2), h=top - bot, out=((xr - tx) / W, (tx - xl) / W), half=half / W))
            self.cells.append(row)
        # the tip: the top of the picture at its full width
        th = 0.3 * ch
        c, L = take(0.0, float(W), H * (1 - min(self.y1 + 0.01, 1.0)), H * (1 - self.y1 + th))
        c[..., 3] *= g < 0.7 + wave(gx * 3) + 0.2 * L
        self.tip = (min(self.y1 + 0.01, 1.0), self.y1 - th)
        self.cells[0][5] = shade(c, 1.12)

    def _sheet(self, pic):
        n = self.cell
        s = np.zeros((self.sz, COLS * n, 4), np.float32)
        s[:, :2 * n] = self.bark
        # see-through borders: drawn small, the solid bark and the next row would show as thin lines over the tree (the picture also wraps)
        s[:, int((2 - GAP) * n):2 * n, 3] = 0
        m = max(n // 32, 1)
        for b, row in enumerate(self.cells):
            for i, c in enumerate(row):
                c = bleed(c)
                c[:m, :, 3] = c[-m:, :, 3] = 0
                c[:, :m, 3] = c[:, -m:, 3] = 0
                s[b * n:(b + 1) * n, (2 + i) * n:(3 + i) * n] = c
        return s

    def _r(self, y):
        i = np.clip(y * len(self.prof) - 0.5, 0, len(self.prof) - 1)
        return float(np.interp(i, np.arange(len(self.prof)), self.prof))

    def mesh(self, version=0, sides=7, faces=5, inner=3, limbs=8):
        """in units of the tree's height: y 0..1, x / z in heights (aspect already in them). v = 0 at the sheet's first row.
        sides / faces / inner: leaf cards per height band that stand edge on, face outwards, fill the inside."""
        rng = np.random.default_rng(self.seed * 100 + version)
        P, N, U, T = [], [], [], []
        count = 0
        e = 1.5 / self.sz
        ys = np.linspace(self.y0, self.y1, 65)
        r = np.array([self._r(y) for y in ys]) * self.aspect                   # in heights
        rmax = max(float(r.max()), 0.05)
        mid = np.array([0, self.y0 + 0.4 * (self.y1 - self.y0), 0])

        def add(p, n, u, t):
            nonlocal count
            P.append(p), N.append(n), U.append(u), T.append(np.asarray(t) + count)
            count += len(p)

        def tube(path, radii, sides, v_per):
            path = np.asarray(path)
            k = len(path)
            d = np.gradient(path, axis=0)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            a0 = np.cross(d, [0.0, 0.0, 1.0] if abs(d[0, 1]) > 0.5 else [0.0, 1.0, 0.0])
            a0 /= np.linalg.norm(a0, axis=1, keepdims=True)
            b0 = np.cross(d, a0)
            th = np.linspace(0, 2 * np.pi, sides + 1)
            n = a0[:, None] * np.cos(th)[None, :, None] + b0[:, None] * np.sin(th)[None, :, None]
            p = path[:, None] + n * np.asarray(radii)[:, None, None]
            ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            u = np.stack(np.broadcast_arrays((e + ((2 - 1.5 * GAP) / COLS - 2 * e) * th / (2 * np.pi))[None], (ln * v_per)[:, None]), -1)
            t = []
            for i in range(k - 1):
                for j in range(sides):
                    q = i * (sides + 1) + j
                    t += [[q, q + 1, q + sides + 2], [q, q + sides + 2, q + sides + 1]]
            add(p.reshape(-1, 3), n.reshape(-1, 3), u.reshape(-1, 2), t)

        # trunk: a little bend, wider at the foot
        tr = self.trunk
        bend = rng.uniform(-1, 1, (2, 2)) * 0.012
        top = self.y0 + 0.8 * (self.y1 - self.y0)
        hs = np.array([-0.01, 0.03, 0.15, 0.35, 0.65, 1.0]) * top
        stem = np.c_[bend[0, 0] * np.sin(hs * 5) + bend[1, 0] * hs, hs, bend[0, 1] * np.sin(hs * 6) + bend[1, 1] * hs]
        tube(stem, tr * np.array([1.5, 1.12, 1.0, 0.82, 0.5, 0.12]), 8, 2.2)

        def on_stem(y):
            return np.array([np.interp(y, hs, stem[:, 0]), y, np.interp(y, hs, stem[:, 2])])

        def card(c, hx, hy, b, col, flip=False):
            """one leaf card, seen from both sides; hx / hy: half its width (u) and half its height (up)"""
            p = np.array([c - hx - hy, c + hx - hy, c + hx + hy, c - hx + hy])
            u0, u1 = (2 + col) / COLS + e / 2, (3 + col) / COLS - e / 2
            if flip:
                u0, u1 = u1, u0
            v0, v1 = b / BANDS + e, (b + 1) / BANDS - e
            # light: mostly from above on all sides, a little by the side the leaves are on, the same on both faces of a card
            g = (p - mid) / np.array([rmax, (self.y1 - self.y0) * 0.6, rmax])
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1.0)
            g = g * [0.55, 0.35, 0.55] + [0, 0.9, 0]
            g /= np.linalg.norm(g, axis=1, keepdims=True)
            uv = np.array([[u0, v1], [u1, v1], [u1, v0], [u0, v0]])
            add(p, g, uv, [[0, 1, 2], [0, 2, 3]])
            add(p, g, uv, [[0, 2, 1], [0, 3, 2]])

        up = np.array([0.0, 1.0, 0.0])
        for b, B in enumerate(self.bands):
            turn = rng.uniform(0, 2 * np.pi)
            hy = B["h"] / 2
            for q in range(sides):
                an = turn + (q + rng.uniform(-0.25, 0.25)) * 2 * np.pi / sides
                out = np.array([np.cos(an), 0.0, np.sin(an)])
                k = q % 2
                w = max(B["out"][k] * self.aspect, 0.02) * rng.uniform(0.9, 1.08)
                y = B["y"] + rng.uniform(-0.02, 0.02)
                # not quite through the trunk's middle, so the cards don't all meet in one line
                off = np.cross(up, out) * rng.uniform(-0.12, 0.12) * w
                card(out * w / 2 + off + on_stem(min(y, top)) * [1, 0, 1] + [0, y, 0], out * w / 2, up * hy * rng.uniform(0.96, 1.08), b, k)
                if limbs and b and q % max(1, (BANDS - 1) * sides // limbs) == 0 and w > 3 * tr:
                    y1 = max(y - w * rng.uniform(0.5, 0.9), self.y0 * 0.75, 0.05)
                    a0 = on_stem(min(y1, top * 0.95))
                    c1 = out * w * 0.7 + off + [0, y, 0]
                    tube([a0, (a0 + c1) / 2 + [0, -0.06 * w, 0], c1], np.array([0.45, 0.3, 0.08]) * tr, 4, 3.0)
            wm = (B["out"][0] + B["out"][1]) / 2 * self.aspect
            # how the crown closes in over this band: a fir's cards lean with its slope and stand at its own radius there. Upright at the
            # band's widest place they filled the cone up to a round block (Hickory's firs, 2026-12-25)
            ra, rb = self._r(B["y"] + 0.35 * B["h"]) * self.aspect, self._r(B["y"] - 0.35 * B["h"]) * self.aspect
            slope = float(np.clip(np.arctan2(rb - ra, 0.7 * B["h"]), 0.0, 0.8))
            tight = float(np.clip(self._r(B["y"]) * self.aspect / max(wm, 1e-3), 0.45, 1.0))
            fir = min(slope / 0.35, 1.0)                                         # 0: round or straight crown (as before), 1: a cone
            wm *= 1 - fir * (1 - tight)
            hw = B["half"] * self.aspect * (1 - fir * (1 - tight))
            for q in range(faces + inner):
                deep = q >= faces
                an = turn + ((q + 0.5) / max(faces, 1) if not deep else (q - faces) / max(inner, 1) + 0.13) * 2 * np.pi + rng.uniform(-0.3, 0.3)
                out = np.array([np.cos(an), 0.0, np.sin(an)])
                side = np.cross(up, out)
                roll, lean = rng.uniform(-0.2, 0.2) * (1 - 0.6 * fir), rng.uniform(-0.1, 0.35) * (1 - 0.6 * fir) + slope
                vy = up * np.cos(lean) - out * np.sin(lean)
                ax, ay = side * np.cos(roll) + vy * np.sin(roll), vy * np.cos(roll) - side * np.sin(roll)
                size = rng.uniform(0.85, 1.1) * (1.0 if not deep else 0.95) * (1 - 0.12 * fir)
                rad = wm * (rng.uniform(0.5, 0.72) if not deep else rng.uniform(0.12, 0.3))
                card(out * rad + [0, B["y"] + rng.uniform(-0.06, 0.06) * B["h"], 0], ax * hw * size, ay * hy * 0.92 * size, b,
                     (4 if deep else 2) if b == 0 or q % 2 else (5 if deep else 3), flip=rng.random() < 0.5)
        # the point of the tree
        t1, t0 = self.tip
        an = rng.uniform(0, np.pi)
        for k in range(2):
            d = np.array([np.cos(an + k * np.pi / 2), 0.0, np.sin(an + k * np.pi / 2)])
            card(-d * self.trunk_x * self.aspect + [0, (t0 + t1) / 2, 0], d * self.aspect / 2, up * (t1 - t0) / 2, 0, 5)
        return np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(T)


def convert(parts, route, picture, log=print):
    """parts: {material: [(P, N, U, T, shadows)]} of the tree materials, in the build's frame. picture(material) -> (h, w, 4) 0..1.
    -> (what stays flat, in the same form; new: [(material, Model, [(P, N, U, T, shadows)])]). The nearest trees come first when the
    vertices run out."""
    from scipy.spatial import cKDTree
    line = cKDTree(np.asarray(route, np.float64)[:, [0, 2]])
    found, dist, src = [], [], []
    for mk, L in parts.items():
        for i, (P, N, U, T, sh) in enumerate(L):
            tr, _ = find(P, U, T)
            if tr:
                q = line.query(np.array([t["foot"] for t in tr])[:, [0, 2]])[0]
                found += tr
                dist += q.tolist()
                src += [(mk, i)] * len(tr)
    if not found:
        return parts, []
    dist = np.array(dist)
    cost = {}
    probe = np.ones((1024, 512, 4), np.float32)
    m0 = Model(probe, 0.8)
    for k, a in (("full", FULL), ("simple", SIMPLE)):
        cost[k] = len(m0.mesh(0, **a)[0])
    for a, b in RANGES:
        if (dist < a).sum() * cost["full"] + ((dist >= a) & (dist < b)).sum() * cost["simple"] <= BUDGET:
            break
    order = np.argsort(dist, kind="stable")
    models, groups, used, spent, cut = {}, {}, {}, 0, 0
    rng = np.random.default_rng(7)
    for i in order:
        if dist[i] >= b:
            break
        t, (mk, pi) = found[i], src[i]
        r = t["rect"]
        du, dv = np.floor(r[0] + 0.02), np.floor(r[1] + 0.02)                    # the same picture one tile further is the same picture
        key = (mk, t["up"], *(int(round(x * 16)) for x in (r[0] - du, r[1] - dv, r[2] - du, r[3] - dv)))
        if key not in models:
            if len([m for m in models.values() if m]) >= MAX_PICTURES:
                continue
            img = picture(mk)
            hi = abs(r[3] - r[1]) * img.shape[0] > 700
            m = Model(crop(img, r, t["up"], (1024, 2048) if hi else (512, 1024)), t["width"] / t["height"], seed=len(models) + 1)
            models[key] = m if m.ok else None
            if m.ok:
                m.cache, m.key = {}, key
        m = models[key]
        if m is None:
            continue
        lv = "full" if dist[i] < a else "simple"
        if spent + cost[lv] > BUDGET:
            cut += 1
            continue
        v = int(rng.integers(VERSIONS))
        if (lv, v) not in m.cache:
            m.cache[lv, v] = m.mesh(v, **(FULL if lv == "full" else SIMPLE))
        P, N, U, T = m.cache[lv, v]
        spent += len(P)
        an = t["yaw"] + rng.uniform(0, 2 * np.pi)
        c, s = np.cos(an), np.sin(an)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        wide = t["width"] / (t["height"] * m.aspect)
        groups.setdefault(key, []).append((t["foot"] + (P * [wide, 1, wide]) @ R.T * t["height"], N @ R.T, U, T, parts[mk][pi][4]))
        used.setdefault((mk, pi), []).append(t["tris"])
    rest = {}
    for mk, L in parts.items():
        for i, (P, N, U, T, sh) in enumerate(L):
            if (mk, i) in used:
                keep = np.ones(len(T), bool)
                keep[np.concatenate(used[mk, i])] = False
                T = T[keep]
                if not len(T):
                    continue
                u_, inv = np.unique(T.ravel(), return_inverse=True)
                P, N, U, T = P[u_], N[u_], U[u_], inv.reshape(-1, 3)
            rest.setdefault(mk, []).append((P, N, U, T, sh))
    n = sum(len(g) for g in groups.values())
    log(f"  3D trees: {n} of {len(found)} flat trees rebuilt from their own pictures ({len(groups)} kinds, {spent / 1e6:.1f} M vertices; full "
        f"within {a:.0f} m of the racing line, simpler to {b:.0f} m, flat beyond{f'; {cut} more kept flat to stay in the budget' if cut else ''})")
    return rest, [(k[0], models[k], g) for k, g in groups.items()]


GRASS_VERTS = 800_000


def on_road(V, T, cell=0.25):
    """a test for points (n, 3): on the road's triangles, seen from above (drawn into a picture with `cell` metres a dot)"""
    from PIL import Image, ImageDraw
    V = np.asarray(V, np.float64)[:, [0, 2]]
    T = np.asarray(T, np.int64).reshape(-1, 3)
    if not len(T):
        return lambda p: np.zeros(len(p), bool)
    lo, hi = V[T].min((0, 1)) - 1, V[T].max((0, 1)) + 1
    cell = max(cell, float(np.sqrt(np.prod(hi - lo) / 1e8)))
    im = Image.new("L", tuple(int(x) + 1 for x in np.ceil((hi - lo) / cell)))
    dr = ImageDraw.Draw(im)
    for t in ((V[T] - lo) / cell).reshape(-1, 6).tolist():
        dr.polygon(t, fill=1, outline=1)
    m = np.asarray(im) > 0

    def test(p):
        q = np.floor((np.asarray(p)[:, [0, 2]] - lo) / cell).astype(np.int64)
        ok = (q >= 0).all(1) & (q[:, 0] < m.shape[1]) & (q[:, 1] < m.shape[0])
        out = np.zeros(len(q), bool)
        out[ok] = m[q[ok, 1], q[ok, 0]]
        return out
    return test


def tufts(parts, route, log=print, road=None):
    """The long upright grass strips of a track, near the racing line, become short tufts standing every way: each strip is cut in pieces of
    about 0.7 m that turn and move a little to the side. Same picture, same amount. road: on_road() test; a tuft never moves onto it. parts / result as in convert()."""
    from scipy.spatial import cKDTree
    line = cKDTree(np.asarray(route, np.float64)[:, [0, 2]])
    cand = []
    for mk, L in parts.items():
        for i, (P, N, U, T, sh) in enumerate(L):
            if not len(T):
                continue
            comp = _pieces(P, T)
            order = np.argsort(comp, kind="stable")
            cut = np.r_[0, np.nonzero(np.diff(comp[order]))[0] + 1, len(order)]
            few = np.nonzero(np.diff(cut) <= 4)[0]
            if len(few):
                at = line.query(P[T[order[cut[few]], 0]][:, [0, 2]], distance_upper_bound=60.0)[0]
                cand += [(d, mk, i, order[cut[k]:cut[k + 1]]) for k, d in zip(few, at) if d < 60.0]
    cand.sort(key=lambda c: c[0])
    # nearest first, and no more than the budget can hold (some tracks have hundreds of thousands)
    found, want = [], 0
    for _, mk, i, t in cand:
        if want > 1.25 * GRASS_VERTS:
            break
        P, U, T = parts[mk][i][0], parts[mk][i][2], parts[mk][i][3]
        v = np.unique(T[t])
        p, u = P[v], U[v]
        up = u[:, 1] > (u[:, 1].min() + u[:, 1].max()) / 2                        # one long edge of the strip, by the picture's v
        if up.all() or not up.any():
            continue
        if p[up, 1].mean() < p[~up, 1].mean():
            up = ~up
        lo, hi = p[~up], p[up]
        a, b = np.argmin(u[~up, 0]), np.argmax(u[~up, 0])
        A, B = lo[a], lo[b]
        h, w = hi[:, 1].mean() - lo[:, 1].mean(), float(np.hypot(*(B - A)[[0, 2]]))
        if 0.05 < h < 1.0 and w > max(0.7, 2 * h):
            found.append((mk, i, t, A, B, h, w, u[~up, 0][a], u[~up, 0][b], u[~up, 1].mean(), u[up, 1].mean()))
            want += 8 * max(2, int(round(w / 0.7)))
    if not found:
        return parts
    dist = line.query(np.array([(f[3] + f[4])[[0, 2]] / 2 for f in found]))[0]
    rng = np.random.default_rng(5)
    drop, new, spent, n = {}, {}, 0, 0
    for q in np.argsort(dist, kind="stable"):
        mk, i, t, A, B, h, w, ua, ub, vlo, vhi = found[q]
        k = max(2, int(round(w / 0.7)))
        if dist[q] > 45 or spent + 8 * k > GRASS_VERTS:
            break
        f = (np.arange(k) + 0.5) / k
        side = np.array([-(B - A)[2], 0, (B - A)[0]]) / w
        off = rng.uniform(-1.3, 1.3, (k, 1))                                     # out of the row they stand in
        c = A + f[:, None] * (B - A) + side * off
        if road is not None:                                                     # its middle and its ends (at most 0.75 w / k away) stay off the road
            r = 0.75 * w / k
            bad = road(c)
            for e in ([r, 0, 0], [-r, 0, 0], [0, 0, r], [0, 0, -r]):
                bad |= road(c + e)
            off[bad] = 0
            c = A + f[:, None] * (B - A) + side * off
        c[:, 1] -= 0.03 + 0.03 * np.abs(off[:, 0])                               # the ground there may lie a little lower
        an = rng.uniform(0, 2 * np.pi, k)
        d = np.c_[np.cos(an), np.zeros(k), np.sin(an)] * (0.75 * w / k)
        d = np.where(off == 0, (B - A) / w * [1, 0, 1] * (0.5 * w / k), d)        # left where it was: along its strip
        top = np.c_[rng.uniform(-0.15, 0.15, k), np.ones(k), rng.uniform(-0.15, 0.15, k)] * h * rng.uniform(0.8, 1.25, (k, 1))
        P = np.stack([c - d, c + d, c + d + top, c - d + top], 1).reshape(-1, 3)
        u0, u1 = ua + (f - 0.75 / k) * (ub - ua), ua + (f + 0.75 / k) * (ub - ua)
        U = np.stack([np.c_[u0, np.full(k, vlo)], np.c_[u1, np.full(k, vlo)], np.c_[u1, np.full(k, vhi)], np.c_[u0, np.full(k, vhi)]], 1).reshape(-1, 2)
        o = np.arange(k)[:, None, None] * 4
        F = (o + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
        new.setdefault((mk, i), []).append((np.vstack([P, P]), np.vstack([U, U]), np.vstack([F, F[:, [0, 2, 1]] + 4 * k])))
        drop.setdefault((mk, i), []).append(t)
        spent += 8 * k
        n += 1
    out = {}
    for mk, L in parts.items():
        for i, (P, N, U, T, sh) in enumerate(L):
            if (mk, i) in drop:
                keep = np.ones(len(T), bool)
                keep[np.concatenate(drop[mk, i])] = False
                g = new[mk, i]
                off = np.cumsum([0] + [len(x[0]) for x in g[:-1]])
                Q = np.concatenate([x[0] for x in g])
                out.setdefault(mk, []).append((Q, np.tile([0.0, 1.0, 0.0], (len(Q), 1)), np.concatenate([x[1] for x in g]),
                                               np.concatenate([x[2] + o_ for x, o_ in zip(g, off)]), False))
                T = T[keep]
                if not len(T):
                    continue
                u_, inv = np.unique(T.ravel(), return_inverse=True)
                P, N, U, T = P[u_], N[u_], U[u_], inv.reshape(-1, 3)
            out.setdefault(mk, []).append((P, N, U, T, sh))
    log(f"  grass: {n} long strips cut into tufts ({spent / 1e6:.1f} M vertices, nearest to the racing line first)")
    return out
