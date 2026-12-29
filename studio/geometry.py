"""Line / speed / surface helpers in the project (AC) frame: x, z horizontal, y up, metres.

Speed models (proven on earlier track ports):
  road  = silverstone_trackdata.speed_profile_model with the stock road-course refit (Mexico: matches the stock Cup lines of
          COTA / WG / Sonoma / Chicago / Lime Rock / Portland / St Pete / Coronado, lap ratio 1.000 mean)
  oval  = oval.speed (banked-corner limit, power-limited acceleration, lift instead of a brake stab in long corners)
"""
import math

import numpy as np

ROAD_MODEL = dict(mu0=1.336, mu_v2=9.38e-5, acc_trac=6.3, acc_a=251.6, acc_b=3.5e-4, dec0=8.91, dec_v=0.0594, vmax=91.0)
OVAL_MODEL = dict(mu=1.40, acc_a=150.0, acc_b=1.5e-4, dec=8.0, dec_corner=1.5, corner_r=400.0, vmax=95.0)
# superspeedways run the restrictor package: less power -> flat out at ~(acc_a / acc_b)^(1/3) = 86 m/s (192 mph)
SUPERSPEEDWAY_POWER = 95.0 / 150.0


def kind_speeds(kind, rad, bank, step, closed=True, **k):
    """Speed profile for a track kind: road model, or the oval model (superspeedways at restrictor power)."""
    if kind == "road":
        return road_speeds(rad, step, closed, **k)
    if kind == "superspeedway":
        k = dict(k, power=k.get("power", 1.0) * SUPERSPEEDWAY_POWER)
    return oval_speeds(rad, bank, step, closed, **k)


def xz(p):
    return np.asarray(p, np.float64)[:, [0, 2]]


def one_way(points, span=45.0):
    """-> (minority, majority): how many degrees a closed line turns each way in one lap, smoothed over `span` metres.

    An oval turns one way only. Measured 2026-12-23 on the 74 Assetto Corsa layouts at hand, on the line as the importer hands it
    over (every 3 m): the eight oval layouts (Bowman Gray, Hickory, Eldora asphalt and dirt, Five Flags, Nashville, two Fontanas)
    give 0 - 4 degrees the other way out of 360 - 364 (Nashville 4.0); the most oval-like road course (Monza 1966 junior: one
    chicane) gives 52 of 412, every other layout more than 60. The 28 NR2003 ovals at hand give 0 - 2.4 (Pocono). A racing line
    that swings 8 m in and out on a three- or four-cornered oval costs up to 20 degrees, so the limit of 20 has little room on
    that side (tests/test_oval_detection.py). Every one of those ovals had been imported as a road course."""
    P = xz(points)
    n = len(P)
    if n < 20:
        return 0.0, 0.0
    step = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1))) or 1.0
    k = int(np.clip(round(span / step / 2), 1, max(1, n // 8)))
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    Q = np.stack([np.convolve(np.r_[P[-k:, c], P[:, c], P[:k, c]], ker, "valid") for c in (0, 1)], 1)
    d = np.roll(Q, -1, 0) - Q
    h = np.arctan2(d[:, 1], d[:, 0])
    dh = np.degrees(np.angle(np.exp(1j * (np.roll(h, -1) - h))))
    pos, neg = float(dh[dh > 0].sum()), float(-dh[dh < 0].sum())
    return min(pos, neg), max(pos, neg)


def closing_turn(points, span=10.0):
    """Degrees an open line has to turn to get from its last point straight back to its first: the larger of the turn onto that
    closing piece and the turn off it, in plan, with the line's own direction taken over `span` metres at each end.

    A lap whose recording began a little after it ended closes smoothly (a few degrees on a straight, half the missing arc in a
    corner); a drag strip, hill climb or stage has to double back: 180 for the five ks_drag layouts, 150 - 155 for trento-bondone,
    the only point-to-point lines among the 75 Assetto Corsa lines at hand (2026-12-23)."""
    P = xz(points)
    if len(P) < 3:
        return 0.0
    ch = P[0] - P[-1]
    if float(np.hypot(*ch)) < 1e-6:
        return 0.0

    def run(Q):                                       # from Q[0] to the first point at least `span` away
        d = np.hypot(*(Q - Q[0]).T)
        far = np.nonzero(d >= span)[0]
        return Q[far[0] if len(far) else int(np.argmax(d))] - Q[0]

    def turn(a, b):
        return abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])))
    return max(turn(-run(P[::-1]), ch), turn(ch, run(P)))


def ease_kinks(points, limit=20.0, step=4.0, most=2.5):
    """A closed line with its small kinks eased -> (points, how many kinks, most m moved). A kink = more than `limit` degrees in `step`
    metres of lap: hand-drawn and recorded AI lines have a few (second_creek 55 deg, sand_creek 42, Mexico 1967 31), and Heat 5's
    centre line can't follow them (the build stopped). Only the metres around each are smoothed, harder until it is gone; a line that
    would have to move more than `most` metres stays as it is."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    src = np.asarray(points, np.float64)
    if len(src) < 40:
        return src, 0, 0.0
    P0 = np.asarray(resample(src, 1.0, True)[0], np.float64)
    m = int(round(step))

    def turn(P):
        f = np.roll(P, -m, 0) - P
        h = np.arctan2(f[:, 2], f[:, 0])
        return np.abs(np.degrees(np.angle(np.exp(1j * (h - np.roll(h, m))))))
    bad = turn(P0) > limit
    if not bad.any():
        return src, 0, 0.0
    wide = maximum_filter1d(bad.astype(np.uint8), 2 * m + 1, mode="wrap") > 0
    n_bad = max(1, int((wide & ~np.roll(wide, 1)).sum()))
    P = P0.copy()
    for k in range(24):
        bad = turn(P) > limit * 0.9
        if not bad.any():
            break
        r = 8 + 2 * k
        w = gaussian_filter1d(maximum_filter1d(bad.astype(float), 2 * r + 1, mode="wrap"), r / 2, mode="wrap")[:, None]
        P = P * (1 - w) + gaussian_filter1d(P, max(1.0, (3 + k) / 2), axis=0, mode="wrap") * w
    far = float(np.hypot(*(P - P0)[:, [0, 2]].T).max())
    if (turn(P) > limit).any() or far > most:
        return src, 0, 0.0
    s = np.r_[0, np.cumsum(seg_lengths(src))]                       # back to the line's own points, each moved with its place on the lap
    x = s[:-1] / s[-1] * len(P)
    o = np.stack([np.interp(x, np.arange(len(P) + 1), np.r_[P[:, c], P[:1, c]] - np.r_[P0[:, c], P0[:1, c]]) for c in range(3)], 1)
    return src + o, n_bad, far


def oval_kind(points, length_mi, bank=None, open_gap=None):
    """"short" / "oval" / "superspeedway" for a line that is an oval by its shape, else None (a road course, or too little to tell).
    Superspeedway = Daytona / Talladega class: 2.3 miles or more with turns banked 24 degrees or more, or today's Atlanta: 1.4 miles
    or more banked 27 or more (28 there; the other 1.5-mile ovals have 24 at most)."""
    if open_gap or not length_mi or len(points) < 20:
        return None
    minority, majority = one_way(points)
    if minority > 20.0 or not (340.0 <= majority <= 380.0):
        return None
    if length_mi < 0.8:
        return "short"
    steep = float(np.percentile(np.abs(bank), 90)) if bank is not None and len(bank) else 0.0
    if (length_mi >= 2.3 and steep >= 24.0) or (length_mi >= 1.4 and steep >= 27.0):
        return "superspeedway"
    return "oval"


def seg_lengths(p, closed=True):
    q = np.vstack([p, p[:1]]) if closed else p
    return np.linalg.norm(np.diff(q, axis=0), axis=1)


def resample(p, step, closed=True, extra=None):
    """Polyline -> points every `step` m (3D). extra: dict of per-point arrays interpolated along."""
    p = np.asarray(p, np.float64)
    q = np.vstack([p, p[:1]]) if closed else p
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    total = s[-1]
    n = max(2, int(round(total / step)))
    t = np.linspace(0, total, n, endpoint=not closed)
    out = np.stack([np.interp(t, s, q[:, k]) for k in range(3)], -1)
    ex = {}
    for k, v in (extra or {}).items():
        v = np.asarray(v, np.float64)
        vv = np.r_[v, v[:1]] if closed else v
        ex[k] = np.interp(t, s, vv)
    return out, ex, total


def tangents(p, closed=True):
    p = np.asarray(p, np.float64)
    nxt = np.roll(p, -1, 0) if closed else np.vstack([p[1:], 2 * p[-1:] - p[-2:-1]])
    prv = np.roll(p, 1, 0) if closed else np.vstack([2 * p[:1] - p[1:2], p[:-1]])
    t = nxt - prv
    t[:, 1] = 0
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)


def left_of(t):
    """Left of travel in the AC frame (y up, right-handed): up x forward."""
    return np.stack([t[:, 2], np.zeros(len(t)), -t[:, 0]], -1)


def curvature_radius(p, closed=True, span=5):
    p = xz(p)
    a = np.roll(p, span, 0) if closed else np.vstack([np.repeat(p[:1], span, 0), p[:-span]])
    c = np.roll(p, -span, 0) if closed else np.vstack([p[span:], np.repeat(p[-1:], span, 0)])
    ab, bc, ca = (np.linalg.norm(x - y, axis=1) for x, y in ((p, a), (c, p), (a, c)))
    cross = np.abs((p - a)[:, 0] * (c - a)[:, 1] - (p - a)[:, 1] * (c - a)[:, 0])
    return np.where(cross > 1e-9, ab * bc * ca / (2 * cross + 1e-12), 1e9)


def signed_curvature(p, closed=True, span=5):
    """1/R, + = turning left."""
    r = curvature_radius(p, closed, span)
    q = xz(p)
    a = np.roll(q, span, 0)
    c = np.roll(q, -span, 0)
    cr = (q - a)[:, 0] * (c - q)[:, 1] - (q - a)[:, 1] * (c - q)[:, 0]
    # AC frame from above (x right, z down the screen when y is up): a left turn has negative cross in (x, z)
    return -np.sign(cr) / r


def road_speeds(radius, step, closed=True, mu0=1.336, mu_v2=9.38e-5, acc_trac=6.3, acc_a=251.6, acc_b=3.5e-4,
                dec0=8.91, dec_v=0.0594, vmax=91.0, grip=1.0, power=1.0, brake=1.0):
    g = 9.81
    mu0, mu_v2 = mu0 * grip, mu_v2 * grip
    vmax = min(vmax, 0.995 * ((acc_a * power) / acc_b) ** (1.0 / 3.0))
    den = 1.0 - mu_v2 * g * radius
    v = np.where(den > 0, np.sqrt(mu0 * g * radius / np.maximum(den, 1e-9)), vmax)
    v = np.minimum(v, vmax).astype(np.float64)
    acc = lambda u: max(0.0, min(acc_trac * power, (acc_a * power) / max(u, 1.0) - acc_b * u * u))
    for _ in range(3 if closed else 1):
        for i in range(1, len(v)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * acc(v[i - 1]) * step))
        if closed:
            v[0] = min(v[0], math.sqrt(v[-1] ** 2 + 2 * acc(v[-1]) * step))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * brake * (dec0 + dec_v * v[i + 1]) * step))
        if closed:
            v[-1] = min(v[-1], math.sqrt(v[0] ** 2 + 2 * brake * (dec0 + dec_v * v[0]) * step))
    return v


def oval_speeds(radius, bank_deg, step, closed=True, mu=1.40, acc_a=150.0, acc_b=1.5e-4, dec=8.0, dec_corner=1.5,
                corner_r=400.0, vmax=95.0, grip=1.0, power=1.0, brake=1.0):
    g = 9.81
    mu = mu * grip
    vmax = min(vmax, 0.995 * ((acc_a * power) / acc_b) ** (1.0 / 3.0))     # where power = drag: the car's top speed
    th = np.radians(np.asarray(bank_deg, np.float64))
    den = np.cos(th) - mu * np.sin(th)
    v = np.where(den > 0, np.sqrt(np.maximum(g * radius * (np.sin(th) + mu * np.cos(th)) / np.maximum(den, 1e-6), 0)), vmax)
    v = np.minimum(v, vmax).astype(np.float64)
    acc = lambda u: max(0.0, (acc_a * power) / max(u, 1.0) - acc_b * u * u)
    dec_at = np.where(np.asarray(radius) < corner_r, dec_corner, dec) * brake if dec_corner else np.full(len(v), dec * brake)
    for _ in range(3 if closed else 1):
        for i in range(1, len(v)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * acc(v[i - 1]) * step))
        if closed:
            v[0] = min(v[0], math.sqrt(v[-1] ** 2 + 2 * acc(v[-1]) * step))
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * dec_at[i] * step))
        if closed:
            v[-1] = min(v[-1], math.sqrt(v[0] ** 2 + 2 * dec_at[-1] * step))
    return v


def lap_time(points, speed, closed=True):
    seg = seg_lengths(np.asarray(points, np.float64), closed)
    v = np.maximum(np.asarray(speed, np.float64), 0.1)
    return float((seg / v).sum())


def grid_bins(lo, hi):
    """{(a, b): [k, ...]} for boxes k that cover the grid cells lo[k]..hi[k] (N, 2; both ends count), every list in rising k:
    what `for k: for a: for b: bins.setdefault((a, b), []).append(k)` builds, without the three Python loops (2 - 4 s of every
    check of an Assetto Corsa track, 2026-12-23). Nothing reads the order of the cells, only bins.get((a, b))."""
    lo, hi = np.asarray(lo).reshape(-1, 2), np.asarray(hi).reshape(-1, 2)
    bins = {}
    if not len(lo):
        return bins
    na, nb = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0), np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    if max(abs(int(lo.min())), abs(int(lo.max())), abs(int(hi.min())), abs(int(hi.max()))) > 2 ** 40 \
            or float(na.astype(np.float64) @ nb.astype(np.float64)) > 3e7:
        # a NaN / infinite corner (its cell number is not a real one) or a box over tens of millions of cells: the plain loops
        for k in range(len(lo)):
            for a in range(lo[k, 0], hi[k, 0] + 1):
                for b in range(lo[k, 1], hi[k, 1] + 1):
                    bins.setdefault((a, b), []).append(k)
        return bins
    cnt = na * nb
    k = np.repeat(np.arange(len(lo)), cnt)
    if not len(k):
        return bins
    r = np.arange(len(k)) - np.repeat(np.cumsum(cnt) - cnt, cnt)        # 0, 1, 2 ... within each box
    a, b = lo[k, 0] + r // nb[k], lo[k, 1] + r % nb[k]
    order = np.lexsort((b, a))                                          # a stable sort: one cell's boxes stay in rising k
    a, b, k = a[order], b[order], k[order]
    cut = np.r_[0, np.flatnonzero((a[1:] != a[:-1]) | (b[1:] != b[:-1])) + 1, len(k)]
    ks = k.tolist()
    for a_, b_, s, e in zip(a[cut[:-1]].tolist(), b[cut[:-1]].tolist(), cut[:-1].tolist(), cut[1:].tolist()):
        bins[(a_, b_)] = ks[s:e]
    return bins


def plain(a):
    """True when every number is finite and of a sane size (under 1e15 m). The many-at-once functions below give the answers of
    the one-by-one ones bit for bit for such numbers; anything else (NaN, infinity) is left to the one-by-one code, which
    also raises what it always raised."""
    a = np.asarray(a, np.float64)
    return bool(np.isfinite(a).all() and (not a.size or np.abs(a).max() < 1e15))


def under(t, bins, cell, P, chunk=2_000_000):
    """For many points (N, 3) at once: the triangle of the soup t (M, 3, 3; bins = grid_bins of its cells) under each (x, z)
    whose height there is nearest the point's own y -> (triangle index, -1 = none; that height, NaN = none).
    The arithmetic of SurfaceGrid.height / limits.Ground.at in the same order, the first of equally near triangles wins as
    there, so the answers are bit-for-bit theirs (tests/test_geometry_heights, tests/test_batch_pins): the seam check asked one
    vertex at a time and took 40 of the 50 s the checks need on a small track (2026-12-23)."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    tri = np.full(len(P), -1, np.int64)
    out = np.full(len(P), np.nan)
    if not len(P):
        return tri, out
    real = np.isfinite(P[:, 0]) & np.isfinite(P[:, 2])
    if not real.all():                                # NaN / inf has no cell (and no defined integer to cast to)
        if real.any():
            tri[real], out[real] = under(t, bins, cell, P[real], chunk)
        return tri, out
    with np.errstate(invalid="ignore"):               # a coordinate too large for any cell: no surface there either
        ca = np.floor(P[:, 0] / cell).astype(np.int64)
        cb = np.floor(P[:, 2] / cell).astype(np.int64)
    order = np.lexsort((cb, ca))
    ca, cb = ca[order], cb[order]
    cut = np.r_[0, np.nonzero((np.diff(ca) != 0) | (np.diff(cb) != 0))[0] + 1, len(order)]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for s, e in zip(cut[:-1], cut[1:]):
            ks = bins.get((int(ca[s]), int(cb[s])))
            if not ks:
                continue
            ka = np.asarray(ks)
            T = t[ka]
            a, b, c = T[:, 0], T[:, 1], T[:, 2]
            v0x, v0z = b[:, 0] - a[:, 0], b[:, 2] - a[:, 2]
            v1x, v1z = c[:, 0] - a[:, 0], c[:, 2] - a[:, 2]
            den = v0x * v1z - v1x * v0z
            good = ~(np.abs(den) < 1e-12)
            by, cy = b[:, 1] - a[:, 1], c[:, 1] - a[:, 1]
            step = max(1, chunk // max(len(ks), 1))
            for s2 in range(s, e, step):
                idx = order[s2:min(e, s2 + step)]
                p = P[idx]
                v2x = p[:, None, 0] - a[None, :, 0]
                v2z = p[:, None, 2] - a[None, :, 2]
                u = (v2x * v1z - v1x * v2z) / den
                w = (v0x * v2z - v2x * v0z) / den
                inside = good & ~((u < -1e-6) | (w < -1e-6) | (u + w > 1 + 1e-6))
                y = a[:, 1] + u * by + w * cy
                d = np.where(inside, np.abs(y - p[:, 1:2]), np.inf)
                rows = np.arange(len(idx))
                # height() starts from the first triangle under the point and moves on only for a strictly smaller
                # distance, which a NaN never is (a mesh with a NaN height; a point without a height of its own)
                first = np.argmax(inside, axis=1)
                j = np.where(np.isnan(d[rows, first]), first, np.argmin(np.where(np.isnan(d), np.inf, d), axis=1))
                has = inside[rows, j]
                out[idx[has]] = y[rows, j][has]
                tri[idx[has]] = ka[j[has]]
    return tri, out


class SurfaceGrid:
    """Height queries on a triangle soup (drivable surfaces): ray straight down at (x, z)."""

    def __init__(self, tris, cell=8.0):
        self.t = np.asarray(tris, np.float64)            # (M, 3, 3)
        self.cell = cell
        lo = self.t[:, :, [0, 2]].min(1)
        hi = self.t[:, :, [0, 2]].max(1)
        self.bins = grid_bins(np.floor(lo / cell).astype(int), np.floor(hi / cell).astype(int))
        self.plain = plain(self.t)

    def height(self, x, z, near_y=None):
        ks = self.bins.get((int(math.floor(x / self.cell)), int(math.floor(z / self.cell))))
        if not ks:
            return None
        best = None
        for k in ks:
            a, b, c = self.t[k]
            # barycentric in xz
            v0, v1 = (b - a)[[0, 2]], (c - a)[[0, 2]]
            v2 = np.array([x - a[0], z - a[2]])
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12:
                continue
            u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
            w = (v0[0] * v2[1] - v2[0] * v0[1]) / den
            if u < -1e-6 or w < -1e-6 or u + w > 1 + 1e-6:
                continue
            y = a[1] + u * (b[1] - a[1]) + w * (c[1] - a[1])
            if best is None or (near_y is not None and abs(y - near_y) < abs(best - near_y)) or (near_y is None and y > best):
                best = y
        return best

    def heights(self, P, chunk=2_000_000):
        """height(x, z, near_y=y) for many points (N, 3) at once -> (N,) with NaN where no surface lies under the point
        (under() above: bit-for-bit the answers of height())."""
        return under(self.t, self.bins, self.cell, P, chunk)[1]

    def drape(self, pts, lift=0.0):
        out = np.array(pts, np.float64, copy=True)
        if self.plain and out.ndim == 2 and out.shape[1] == 3 and plain(out):
            h = self.heights(out)                        # every point at once: the answers of height() one by one
            hit = ~np.isnan(h)
            out[hit, 1] = h[hit] + lift
            return out
        for i, p in enumerate(out):                      # NaN / infinity somewhere: one by one, as it always was
            h = self.height(p[0], p[2], p[1])
            if h is not None:
                out[i, 1] = h + lift
        return out

    def banking(self, pts, lft, half=2.0):
        """Cross slope (deg) under each point: + = the left side higher (an anticlockwise oval's banking is negative
        here; the caller takes abs)."""
        out = np.zeros(len(pts))
        if self.plain and all(isinstance(a, np.ndarray) and a.dtype == np.float64 and a.shape == (len(pts), 3) for a in (pts, lft)):
            A, B = pts + lft * half, pts - lft * half    # the two ends of each cross line, asked at the point's own height
            A, B = np.stack([A[:, 0], pts[:, 1], A[:, 2]], 1), np.stack([B[:, 0], pts[:, 1], B[:, 2]], 1)
            if plain(A) and plain(B):
                ha, hb = self.heights(A), self.heights(B)        # every end at once: the answers of height() one by one
                for i in np.flatnonzero(~(np.isnan(ha) | np.isnan(hb))):
                    out[i] = math.degrees(math.atan2(ha[i] - hb[i], 2 * half))
                return out
        for i, (p, l) in enumerate(zip(pts, lft)):       # NaN / infinity somewhere (or not plain tables): one by one
            a, b = p + l * half, p - l * half
            ha, hb = self.height(a[0], a[2], p[1]), self.height(b[0], b[2], p[1])
            if ha is not None and hb is not None:
                out[i] = math.degrees(math.atan2(ha - hb, 2 * half))
        return out


def fill_stalls(lane, stalls, count=40, side=None, room=None):
    """More pit stalls along the same row (a full field needs a stall per car), `count` in all. The track's own stay where they are
    painted when a car fits between them (5.5 m), the new ones ({"added": True}) go into the row's gaps and on at its ends at the
    same spacing; else, or when the lane is too short for that, evenly by arc length between the first and the last one, at their median
    distance beside the lane. lane: (N,3) entry -> exit, stalls: [{"p", "yaw"}]. Returns the new list (unchanged if it already has `count`).
    room: (paved(points), wall triangles) (pitroom.of_project): new ones only on pavement, clear of walls and on the same piece of pit road as
    the track's own; then it can be fewer than `count`."""
    lane = np.asarray(lane, np.float64)
    if len(stalls) >= count or len(lane) < 2 or len(stalls) < 2:
        return stalls
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lane, axis=0), axis=1))]
    P = np.array([st["p"] for st in stalls], np.float64)
    k = np.array([int(np.argmin(np.linalg.norm((lane - p)[:, [0, 2]], axis=1))) for p in P])
    t = tangents(lane, False)
    lft = left_of(t)
    lat = np.array([np.dot((p - lane[i])[[0, 2]], lft[i][[0, 2]]) for p, i in zip(P, k)])
    # stalls on both sides of the lane (Heat 5 has one pit side a track): the side with more of them is filled. Their median distance
    # was about 0 then, and all 40 stalls came out on the middle of the lane, the track's own gone
    n_l, n_r = int((lat > 1.5).sum()), int((lat < -1.5).sum())
    if min(n_l, n_r) >= 2 and min(n_l, n_r) >= 0.2 * len(lat):
        left = n_l > n_r or (n_l == n_r and side != "right")
        one = [st for st, v in zip(stalls, lat) if (v > 0) == left]
        return fill_stalls(lane, one, count, side, room) if 2 <= len(one) < len(stalls) else one
    at = s[k] + np.array([np.dot((p - lane[i])[[0, 2]], t[i][[0, 2]]) for p, i in zip(P, k)])
    o = np.argsort(at)
    off = float(np.median(lat))

    def place(q):
        j = int(np.clip(np.searchsorted(s, q) - 1, 0, len(lane) - 2))
        f = (q - s[j]) / max(s[j + 1] - s[j], 1e-9)
        c = lane[j] + f * (lane[j + 1] - lane[j])
        d = lane[j + 1] - lane[j]
        d[1] = 0
        d /= max(np.linalg.norm(d), 1e-9)
        l = np.array([d[2], 0.0, -d[0]])
        near = int(np.argmin(np.abs(at - q)))                    # the row need not run parallel to the lane
        w = float(lat[near]) if abs(lat[near] - off) < 2.5 else off
        return {"p": np.round(c + l * w, 3).tolist(), "yaw": float(np.arctan2(d[0], d[2])), "added": True}
    q = at[o]
    pitch = float(np.median(np.diff(q))) if len(q) > 2 else 0.0
    if room is not None and s[-1] > 20:
        from . import pitroom as PR
        at_ = np.arange(5.0, s[-1] - 5.0, 1.0)
        ok, cut, road = PR.spots([place(x)["p"] for x in at_], *room)
        a, b = (int(np.clip(round(x - 5.0), 0, len(at_) - 1)) for x in (q[0], q[-1]))
        if np.mean(road[a:b + 1]) < 0.6:                          # the track's own stand on grass or dirt: so can the others
            ok, cut, road = PR.spots([place(x)["p"] for x in at_], lambda P: np.ones(len(P), bool), room[1])
        lo, hi = PR.stretch(ok, cut, a, b)
        lo, hi = min(float(at_[lo]), float(q[0])), max(float(at_[hi]), float(q[-1]))
        for m_ in (8.0, 6.0, 4.0, 2.0):                            # a little room to the wall or the grass at both ends, when the row still fits
            a_, b_ = lo + m_, hi - m_
            if int((b_ - a_) / 7.5) + 1 >= count:
                lo, hi = a_, b_
                break
        fine = lambda x: q[0] <= x <= q[-1] or bool(ok[int(np.clip(round(x - 5.0), 0, len(at_) - 1))])
        most = int((hi - lo) / 7.5) + 1                            # as many as fit there with room to pull out (6 m apart: Adelaide, 98 of 128 stops served)
        new = more_in_row(q, count, min(pitch, 9.0), lo, hi, fine) if pitch >= 5.5 else []
        if len(q) + len(new) >= min(count, most):
            rows = [(float(at[i]), dict(stalls[i])) for i in o] + [(x, place(x)) for x in new]
            return [r for _, r in sorted(rows, key=lambda r: r[0])]
        even = [x for x in np.linspace(lo, hi, min(count, most)) if fine(x)]
        if len(even) > len(q) + len(new):
            return [place(x) for x in even]
        if len(q) + len(new) >= 20:
            rows = [(float(at[i]), dict(stalls[i])) for i in o] + [(x, place(x)) for x in new]
            return [r for _, r in sorted(rows, key=lambda r: r[0])]
    if pitch >= 5.5:
        pitch = min(pitch, 9.0)
        new = more_in_row(q, count, pitch, 5.0, s[-1] - 5.0)
        if len(q) + len(new) >= count:
            rows = [(float(at[i]), dict(stalls[i])) for i in o] + [(x, place(x)) for x in new]
            return [r for _, r in sorted(rows, key=lambda r: r[0])]
    return [place(x) for x in np.linspace(s[k].min(), s[k].max(), count)]


def more_in_row(q, count, pitch, lo, hi, fine=lambda x: True):
    """Stations for the stalls missing to `count` in the row q (sorted, m): in its gaps, then on at both ends in turn, within lo .. hi
    and only where fine(station) (up to 10 m further on when it isn't)."""
    new = []
    for a, b in zip(q[:-1], q[1:]):
        m = int((b - a) / pitch + 0.1) - 1
        new += [float(a + (b - a) * i / (m + 1)) for i in range(1, m + 1)]
    new = new[:max(count - len(q), 0)]
    ends = [float(q[-1]), float(q[0])]
    while len(q) + len(new) < count and any(e is not None for e in ends):
        for j, sg in ((0, 1.0), (1, -1.0)):
            if ends[j] is None or len(q) + len(new) >= count:
                continue
            ends[j] = next((x for x in (ends[j] + sg * (pitch + d) for d in np.arange(0.0, 10.5, 0.5)) if lo <= x <= hi and fine(x)), None)
            if ends[j] is not None:
                new.append(float(ends[j]))
    return new

