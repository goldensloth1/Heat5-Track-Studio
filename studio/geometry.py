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


class SurfaceGrid:
    """Height queries on a triangle soup (drivable surfaces): ray straight down at (x, z)."""

    def __init__(self, tris, cell=8.0):
        self.t = np.asarray(tris, np.float64)            # (M, 3, 3)
        self.cell = cell
        lo = self.t[:, :, [0, 2]].min(1)
        hi = self.t[:, :, [0, 2]].max(1)
        self.bins = {}
        i0 = np.floor(lo / cell).astype(int)
        i1 = np.floor(hi / cell).astype(int)
        for k in range(len(self.t)):
            for a in range(i0[k, 0], i1[k, 0] + 1):
                for b in range(i0[k, 1], i1[k, 1] + 1):
                    self.bins.setdefault((a, b), []).append(k)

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

    def drape(self, pts, lift=0.0):
        out = np.array(pts, np.float64, copy=True)
        for i, p in enumerate(out):
            h = self.height(p[0], p[2], p[1])
            if h is not None:
                out[i, 1] = h + lift
        return out

    def banking(self, pts, lft, half=2.0):
        """Cross slope (deg) under each point: + = the left side higher (an anticlockwise oval's banking is negative
        here; the caller takes abs)."""
        out = np.zeros(len(pts))
        for i, (p, l) in enumerate(zip(pts, lft)):
            a, b = p + l * half, p - l * half
            ha, hb = self.height(a[0], a[2], p[1]), self.height(b[0], b[2], p[1])
            if ha is not None and hb is not None:
                out[i] = math.degrees(math.atan2(ha - hb, 2 * half))
        return out


def fill_stalls(lane, stalls, count=40, side=None):
    """More pit stalls along the same row (NASCAR 26 fields need a stall per car): `count` stalls evenly by arc length along
    the pit lane between the first and last existing stall, at their median distance beside the lane, facing along it.
    lane: (N,3) entry -> exit, stalls: [{"p", "yaw"}]. Returns the new list (unchanged if it already has `count`)."""
    lane = np.asarray(lane, np.float64)
    if len(stalls) >= count or len(lane) < 2 or len(stalls) < 2:
        return stalls
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lane, axis=0), axis=1))]
    P = np.array([st["p"] for st in stalls], np.float64)
    k = np.array([int(np.argmin(np.linalg.norm((lane - p)[:, [0, 2]], axis=1))) for p in P])
    t = tangents(lane, False)
    lft = left_of(t)
    lat = np.array([np.dot((p - lane[i])[[0, 2]], lft[i][[0, 2]]) for p, i in zip(P, k)])
    off = float(np.median(lat))
    a, b = s[k].min(), s[k].max()
    out = []
    for q in np.linspace(a, b, count):
        j = int(np.clip(np.searchsorted(s, q) - 1, 0, len(lane) - 2))
        f = (q - s[j]) / max(s[j + 1] - s[j], 1e-9)
        c = lane[j] + f * (lane[j + 1] - lane[j])
        d = lane[j + 1] - lane[j]
        d[1] = 0
        d /= max(np.linalg.norm(d), 1e-9)
        l = np.array([d[2], 0.0, -d[0]])
        out.append({"p": np.round(c + l * off, 3).tolist(), "yaw": float(np.arctan2(d[0], d[2]))})
    return out
