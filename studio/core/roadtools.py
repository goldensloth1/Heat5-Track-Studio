"""Road tools: raise / lower, banking and width over a stretch of the racing line, applied to the road meshes, their collision
and the track data together (one operation).

Every vertex near the line gets a station s (metres along the line) and a lateral offset d (left of travel = +, AC frame).
The change is a displacement field:
  raise   dy = h * wa(s) * wl(d)                       (wl = 1 on the road + margin, fading to 0 over `blend` metres)
  bank    dy = tan(a) * clamp(d to the road + margin) * wa(s), fading the same way past the edge (+a = left side up)
  widen   the left half (0..L) stretched by dl, the right half by dr; past the edge the shift fades over `blend`
wa(s) = 1 inside the chosen points, cosine ramps of `ramp` metres at both ends. Vertices more than `vtol` metres above or
below the line are left alone (bridges, tunnels). Ground-like objects (road, terrain, walls, fences, kerbs) bend; objects
(buildings, trees, signs, stands ...) move as a whole by the change under them. Normals follow the height change exactly
(n' = n - (dh/dx, 0, dh/dz) * n.y), so hard edges stay hard.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

from . import deform as DF



def _cos_fade(x, length):
    """1 at x <= 0, 0 at x >= length, cosine in between."""
    if length <= 0:
        return (x <= 0).astype(np.float64)
    t = np.clip(x / length, 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * t)


class Corridor:
    def __init__(self, points, left, right, closed=True):
        P = np.asarray(points, np.float64)
        self.P, self.closed, self.n = P, closed, len(P)
        nxt = np.roll(P, -1, 0) if closed else np.vstack([P[1:], P[-1:]])
        seg = nxt - P
        self.seglen = np.hypot(seg[:, 0], seg[:, 2])
        if not closed:
            self.seglen[-1] = 0.0
        self.cum = np.concatenate([[0.0], np.cumsum(self.seglen)])
        self.total = float(self.cum[-1])
        self.L = np.asarray(left if left is not None and len(left) == len(P) else [5.0] * len(P), np.float64)
        self.R = np.asarray(right if right is not None and len(right) == len(P) else [5.0] * len(P), np.float64)
        self.tree = cKDTree(P[:, [0, 2]])

    def locate(self, X):
        """X (N,3) -> s, d, line y, L, R at the projection (all (N,))."""
        X = np.asarray(X, np.float64)
        _, k = self.tree.query(X[:, [0, 2]])
        n = self.n
        best = None
        for off in (-1, 0):
            i = (k + off) % n if self.closed else np.clip(k + off, 0, n - 2)
            j = (i + 1) % n if self.closed else i + 1
            a, b = self.P[i], self.P[j]
            ab = (b - a)[:, [0, 2]]
            l2 = np.maximum((ab ** 2).sum(1), 1e-12)
            t = np.clip(((X[:, [0, 2]] - a[:, [0, 2]]) * ab).sum(1) / l2, 0.0, 1.0)
            q = a[:, [0, 2]] + ab * t[:, None]
            dist = np.hypot(*(X[:, [0, 2]] - q).T)
            ln = np.sqrt(l2)
            tx, tz = ab[:, 0] / ln, ab[:, 1] / ln
            lat = (X[:, 0] - q[:, 0]) * tz + (X[:, 2] - q[:, 1]) * (-tx)      # left = (tz, 0, -tx)
            s = self.cum[i] + t * self.seglen[i]
            y = a[:, 1] + t * (b[:, 1] - a[:, 1])
            L = self.L[i] + t * (self.L[j] - self.L[i])
            R = self.R[i] + t * (self.R[j] - self.R[i])
            cur = (dist, s, lat, y, L, R)
            if best is None:
                best = cur
            else:
                m = cur[0] < best[0]
                best = tuple(np.where(m, c, b_) for c, b_ in zip(cur, best))
        return best[1], best[2], best[3], best[4], best[5]

    def along_weight(self, s, i0, i1, ramp):
        s0, s1 = self.cum[i0], self.cum[i1]
        if self.closed:
            T = self.total
            span = (s1 - s0) % T
            rel = (s - s0) % T                         # 0..T from the start point
            outside = np.where(rel <= span, 0.0, np.minimum(rel - span, T - rel))
        else:
            lo, hi = min(s0, s1), max(s0, s1)
            outside = np.maximum(lo - s, 0) + np.maximum(s - hi, 0)
        return _cos_fade(outside, ramp)


def displacement(cor, X, p):
    """-> (N,3) displacement for world points X under params p."""
    s, d, ly, L, R = cor.locate(X)
    wa = cor.along_weight(s, p["i0"], p["i1"], p["ramp"])
    m, B = p["margin"], p["blend"]
    near = np.abs(X[:, 1] - ly) <= p["vtol"]
    wa = wa * near
    past = np.where(d >= 0, d - (L + m), -d - (R + m))                    # metres beyond road + margin (<= 0 on the road)
    wl = _cos_fade(np.maximum(past, 0.0), B)
    out = np.zeros_like(X)
    dy = p["raise"] * wa * wl
    if p["bank"]:
        edge = np.clip(d, -(R + m), L + m)
        dy = dy + math.tan(math.radians(p["bank"])) * edge * wa * wl
    out[:, 1] = dy
    if p["widen_l"] or p["widen_r"]:
        sh = np.where(d >= 0,
                      p["widen_l"] * np.where(d <= L, d / np.maximum(L, 1e-6), _cos_fade(d - L, B)),
                      -p["widen_r"] * np.where(-d <= R, -d / np.maximum(R, 1e-6), _cos_fade(-d - R, B)))
        sh = sh * wa
        _, k = cor.tree.query(X[:, [0, 2]])
        t = np.roll(cor.P, -1, 0)[k] - np.roll(cor.P, 1, 0)[k] if cor.closed else cor.P[np.minimum(k + 1, cor.n - 1)] - cor.P[np.maximum(k - 1, 0)]
        ln = np.maximum(np.hypot(t[:, 0], t[:, 2]), 1e-9)
        out[:, 0] += sh * t[:, 2] / ln
        out[:, 2] += sh * -t[:, 0] / ln
    return out


def apply_road_tool(pr, p, log=print):
    """-> (label, changes, report). p: i0, i1 (line point indexes), raise (m), bank (deg), widen_l / widen_r (m), ramp,
    margin, blend, vtol (m)."""
    p = dict({"raise": 0.0, "bank": 0.0, "widen_l": 0.0, "widen_r": 0.0, "ramp": 30.0, "margin": 2.0, "blend": 15.0,
              "vtol": 12.0}, **{k: v for k, v in p.items() if v is not None})
    for k in ("raise", "bank", "widen_l", "widen_r", "ramp", "margin", "blend", "vtol"):
        p[k] = float(p[k])
    tr = pr.track
    line = tr.get("line") or {}
    pts = line.get("points") or []
    if len(pts) < 3:
        raise ValueError("the project has no racing line")
    n = len(pts)
    p["i0"], p["i1"] = int(p["i0"]) % n, int(p["i1"]) % n
    if not (p["raise"] or p["bank"] or p["widen_l"] or p["widen_r"]):
        raise ValueError("nothing to change: give a height, a banking angle or a width")
    cor = Corridor(pts, line.get("left"), line.get("right"), closed=True)
    # area that can change: the chosen points' bounding box, grown by the ramps, the road width, margin and blend
    sel = (np.arange(p["i0"], p["i0"] + ((p["i1"] - p["i0"]) % n) + 1) % n)
    grow = p["ramp"] + float(max(cor.L.max(), cor.R.max())) + p["margin"] + p["blend"] + abs(p["widen_l"]) + abs(p["widen_r"])
    field = lambda X: displacement(cor, X, p)
    ch, rep = DF.bend_scene(pr, field, cor.P[sel].min(0) - grow, cor.P[sel].max(0) + grow)
    # track data: the same field, so the AI line, pit lane, stalls, grid, gates and cameras stay on the new road
    widths = None
    if p["widen_l"] or p["widen_r"]:
        line_pts = np.asarray(line["points"], np.float64)
        s, _, _, _, _ = cor.locate(line_pts)
        wa = cor.along_weight(s, p["i0"], p["i1"], p["ramp"])
        widths = {k: [round(max(0.0, float(v) + dw * w), 2) for v, w in zip(line[k], wa)]
                  for k, dw in (("left", p["widen_l"]), ("right", p["widen_r"])) if dw and line.get(k)}
    tch = DF.track_changes(tr, DF.field_mover(field), widths)
    ch += tch
    what = []
    if p["raise"]:
        what.append(f"{'raise' if p['raise'] > 0 else 'lower'} {abs(p['raise']):g} m")
    if p["bank"]:
        what.append(f"bank {p['bank']:g} deg")
    if p["widen_l"] or p["widen_r"]:
        what.append(f"width {p['widen_l']:+g} / {p['widen_r']:+g} m")
    label = f"Road {', '.join(what)} (points {p['i0']}-{p['i1']})"
    rep["track_changes"] = len(tch)
    log(f"{label}: {rep['bent']} meshes bent ({rep['vertices']} vertices), {rep['moved']} objects moved")
    return label, ch, rep
