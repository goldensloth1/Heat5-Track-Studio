"""Corner-cut gates ("track limits") for NASCAR 26: automatic placement the way the stock road courses are authored.

How the game uses them (worked out by testing in game):
  - only road courses (IRTI TrackType 5 / 6) test gates; at most 32 gate actors are read;
  - a gate is a 2D line. The player is penalised when the CENTRE of the car crosses it more than half a car width
    (~1 m) from both ends, in either direction, on any surface, in any session. AI cars are never penalised;
  - the penalty: full brakes to a stop, then held for the gate's penalty time (2 s stock), then released.
Stock authoring: one gate on the inside of each corner, across the ground a cutting car would use, starting where the
racing surface (kerbs included) ends: 0 - 0.6 m past it at Watkins Glen / Sonoma / Lime Rock, ~2 m at COTA; it runs to
the first wall or stops short of any other legal road (median length 35 m).
"""
import math

import numpy as np

from . import geometry as G

ROADLIKE = ("ROAD", "KERB")                         # the racing surface a car may use
LEGAL = ("ROAD", "KERB", "PIT", "PITSTALL", "APRON_PITS")      # a gate must stop short of these
CAR_HALF_WIDTH = 1.0
MAX_GATES = 32


class Ground:
    """2D lookups on a project's physics meshes: the surface key under a point, and wall crossings."""

    def __init__(self, pr, cell=6.0):
        self.cell = cell
        tris, keys = [], []
        wa, wb = [], []
        for o in pr.d["objects"]:
            if o.get("deleted") or not o.get("physics"):
                continue
            p, idx, _, _ = pr.object_world(o)
            if not len(idx):
                continue
            if pr.d["surfaces"].get(o["physics"], {}).get("wall"):
                t = p[idx][:, :, [0, 2]]
                for e0, e1 in ((0, 1), (1, 2), (2, 0)):
                    wa.append(t[:, e0]); wb.append(t[:, e1])
            else:
                tris.append(p[idx])
                keys += [o["physics"]] * len(idx)
        self.t = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        self.keys = keys
        self.bins = {}
        if len(self.t):
            lo = np.floor(self.t[:, :, [0, 2]].min(1) / cell).astype(int)
            hi = np.floor(self.t[:, :, [0, 2]].max(1) / cell).astype(int)
            self.bins = G.grid_bins(lo, hi)
        self.plain = G.plain(self.t)
        self.wa = np.concatenate(wa) if wa else np.zeros((0, 2))
        self.wb = np.concatenate(wb) if wb else np.zeros((0, 2))
        keep = np.linalg.norm(self.wb - self.wa, axis=1) > 0.02          # vertical edges project to points
        self.wa, self.wb = self.wa[keep], self.wb[keep]
        self.wbins = {}
        if len(self.wa):
            lo = np.floor(np.minimum(self.wa, self.wb) / cell).astype(int)
            hi = np.floor(np.maximum(self.wa, self.wb) / cell).astype(int)
            self.wbins = G.grid_bins(lo, hi)

    def at_many(self, P):
        """at(x, z, near_y=y) for many points (N, 3) at once -> the list of (surface key, height) at() gives one by one
        (geometry.under: the same arithmetic in the same order; tests/test_batch_pins)."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        if not (self.plain and G.plain(P)):                # NaN / infinity somewhere: one by one, as it always was
            return [self.at(p[0], p[2], p[1]) for p in P]
        tri, y = G.under(self.t, self.bins, self.cell, P)
        return [(self.keys[k], h) if k >= 0 else (None, None) for k, h in zip(tri.tolist(), y)]

    def at(self, x, z, near_y=None):
        """(surface key, height) of the drivable triangle under (x, z), nearest to near_y; (None, None) off the mesh."""
        ks = self.bins.get((int(math.floor(x / self.cell)), int(math.floor(z / self.cell))))
        if not ks:
            return None, None
        if len(ks) > 16 and self.plain and all(isinstance(v, float) for v in (x, z, near_y)) and G.plain((x, z, near_y)):
            # a cell of a dense mesh (hundreds of triangles): all of them at once, the same arithmetic (geometry.under)
            tri, y = G.under(self.t, self.bins, self.cell, (x, near_y, z))
            return (self.keys[tri[0]], y[0]) if tri[0] >= 0 else (None, None)
        best = None
        for k in ks:
            a, b, c = self.t[k]
            d = (b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])
            if abs(d) < 1e-12:
                continue
            u = ((x - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (z - a[2])) / d
            w = ((b[0] - a[0]) * (z - a[2]) - (x - a[0]) * (b[2] - a[2])) / d
            if u < -1e-6 or w < -1e-6 or u + w > 1 + 1e-6:
                continue
            y = a[1] + u * (b[1] - a[1]) + w * (c[1] - a[1])
            if best is None or (near_y is not None and abs(y - near_y) < abs(best[1] - near_y)) or (near_y is None and y > best[1]):
                best = (self.keys[k], y)
        return best if best else (None, None)

    def wall_hit(self, p, q):
        """Smallest fraction t in [0, 1] where the 2D segment p -> q crosses a wall, or None."""
        if not len(self.wa):
            return None
        c = self.cell
        cells = {(a, b) for a in range(int(math.floor(min(p[0], q[0]) / c)), int(math.floor(max(p[0], q[0]) / c)) + 1)
                 for b in range(int(math.floor(min(p[1], q[1]) / c)), int(math.floor(max(p[1], q[1]) / c)) + 1)}
        ks = sorted({k for cl in cells for k in self.wbins.get(cl, ())})
        if not ks:
            return None
        A, B = self.wa[ks], self.wb[ks]
        r = np.array([q[0] - p[0], q[1] - p[1]])
        s = B - A
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        ap = A - np.array(p)
        t = (ap[:, 0] * s[:, 1] - ap[:, 1] * s[:, 0]) / den
        u = (ap[:, 0] * r[1] - ap[:, 1] * r[0]) / den
        hit = ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        return float(t[hit].min()) if hit.any() else None


def _seg_cross(p, q, P):
    """Smallest fraction along p -> q (2D) where it crosses the polyline P (N, 2) (consecutive points), or None."""
    if len(P) < 2:
        return None
    A, B = P[:-1], P[1:]
    r = q - p
    s = B - A
    den = r[0] * s[:, 1] - r[1] * s[:, 0]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    ap = A - p
    t = (ap[:, 0] * s[:, 1] - ap[:, 1] * s[:, 0]) / den
    u = (ap[:, 0] * r[1] - ap[:, 1] * r[0]) / den
    hit = ok & (t > 1e-6) & (t <= 1) & (u >= 0) & (u <= 1)
    return float(t[hit].min()) if hit.any() else None


def corners(pts, max_radius=200.0, min_arc=12.0):
    """Corners of a closed line: [(start index, end index, apex index, turning left?, arc length m)]."""
    n = len(pts)
    seg = G.seg_lengths(pts, True)
    step = float(np.median(seg))
    k = G.signed_curvature(pts, True, max(2, int(round(15.0 / step))))
    tight = np.abs(k) > 1.0 / max_radius
    sign = np.sign(k)
    lab = np.where(tight, sign, 0.0)
    if not tight.any():
        return []
    start = next((i for i in range(n) if lab[i] != lab[i - 1]), 0)       # begin at a boundary so no run wraps
    order = [(start + j) % n for j in range(n)]
    out, run = [], [order[0]]
    for i in order[1:] + [None]:
        if i is not None and lab[i] == lab[run[-1]]:
            run.append(i)
            continue
        if lab[run[0]] != 0:
            arc = float(seg[run].sum())
            if arc >= min_arc:
                apex = run[int(np.argmax(np.abs(k[run])))]
                out.append((run[0], run[-1], apex, bool(lab[run[0]] > 0), arc, run))
        run = [i] if i is not None else []
    return out


def auto_gates(pr, tolerance=0.5, max_len=60.0, min_len=6.0, max_radius=200.0, penalty=2.0, log=print):
    """Gates for a road course: on the inside of every corner, from `tolerance` metres past the end of the racing surface
    (kerbs included) to the first wall, or 3 m short of any other legal road / the racing line / the pit lane.
    Returns [{a, b, penalty, auto}] in the project frame (a = the end nearest the track)."""
    d = pr.d
    pts = np.asarray(d["line"]["points"], np.float64)
    if len(pts) < 30:
        return []
    gnd = Ground(pr)
    t = G.tangents(pts, True)
    lft = G.left_of(t)
    line2 = np.vstack([pts[:, [0, 2]], pts[:1, [0, 2]]])
    pit2 = np.asarray(d["pit"]["lane"], np.float64)[:, [0, 2]] if len(d["pit"]["lane"]) > 1 else np.zeros((0, 2))
    Lw = np.asarray(d["line"].get("left") or [6.0] * len(pts), float)
    Rw = np.asarray(d["line"].get("right") or [6.0] * len(pts), float)
    gates, skipped, gated = [], 0, set()
    cs = corners(pts, max_radius)
    for (i0, i1, apex, left, arc, run) in cs:
        picks = [apex]
        if arc > 60.0:
            picks += [run[len(run) // 4], run[(3 * len(run)) // 4]]
        for i in sorted(set(picks)):
            p = pts[i]
            nrm = (lft[i] if left else -lft[i])[[0, 2]]
            nrm = nrm / max(np.linalg.norm(nrm), 1e-9)
            o2 = p[[0, 2]]
            # 1. the end of the racing surface on the inside
            ds = 0.25
            s, s_end, on = 0.0, None, False
            y = p[1]
            while s < 40.0:
                q = o2 + nrm * s
                key, h = gnd.at(q[0], q[1], y)
                if h is not None:
                    y = h
                if key in ROADLIKE:
                    on = True
                elif on or s > 25.0:
                    s_end = s
                    break
                s += ds
            if s_end is None or not on:
                s_end = float(Lw[i] if left else Rw[i])
            a_s = s_end + tolerance
            # 2. how far the gate can run
            a2 = o2 + nrm * a_s
            far = a_s + max_len
            hit = gnd.wall_hit(tuple(o2 + nrm * max(s_end - 0.5, 0.0)), tuple(o2 + nrm * far))
            if hit is not None:
                far = max(s_end - 0.5, 0.0) + hit * (far - max(s_end - 0.5, 0.0)) - 0.3
            s = a_s + 1.0
            yy = y
            while s < far:
                q = o2 + nrm * s
                key, h = gnd.at(q[0], q[1], yy)
                if h is not None:
                    yy = h
                if key in LEGAL:
                    far = s - 3.0
                    break
                s += 0.5
            for poly in (line2, pit2):
                c = _seg_cross(a2, o2 + nrm * far, poly)
                if c is not None:
                    far = a_s + c * (far - a_s) - 3.0
            if far - a_s < min_len:
                skipped += 1
                continue
            b2 = o2 + nrm * far
            _, ha = gnd.at(a2[0], a2[1], y)
            _, hb = gnd.at(b2[0], b2[1], yy)
            A = [float(a2[0]), float(ha if ha is not None else y), float(a2[1])]
            B = [float(b2[0]), float(hb if hb is not None else yy), float(b2[1])]
            gates.append({"a": [round(v, 3) for v in A], "b": [round(v, 3) for v in B], "penalty": float(penalty), "auto": True})
            gated.add(apex)
    if len(gates) > MAX_GATES:
        # keep the tightest corners' gates (the game reads 32 at most)
        gates.sort(key=lambda g: -np.linalg.norm(np.array(g["a"]) - np.array(g["b"])))
        gates = gates[:MAX_GATES]
    log(f"track limits: {len(gates)} gates on {len(gated)} of {len(cs)} corners "
        f"(the other {len(cs) - len(gated)} have a wall or another road right on the inside)")
    return gates


def full_gates(pr, tolerance=0.0, spacing=20.0, max_len=60.0, min_len=6.0, max_radius=200.0, penalty=2.0,
               outside=True, log=print):
    """Track limits closer to iRacing's four-wheels-off rule ("all 4 tires past the kerbs and no
    penalty" at many corners). auto_gates puts one gate across the inside at the apex, so a car can run off the inside
    before or after it, and nothing on the outside. Here:
      - inside: a gate every `spacing` m along the whole corner (entry to exit), not only at the apex;
      - outside (outside=True): gates on the outside from the apex to the exit, where there is run-off (a wall right
        at the edge leaves no gate);
      - each starts `tolerance` m past the end of the racing surface (kerbs included). The game ignores the first ~1 m
        (half a car width) of a gate, so 0 = the car's centre 1 m past the kerb = all four wheels off.
    Every gate is perpendicular to the track: a car running off crosses the next one once (one stop); driving back
    onto the track it moves along the gates, not across them. The game reads 32 at most: each corner first gets its
    inside apex gate, then its first outside exit gate, then the rest by corner length.
    Returns [{a, b, penalty, auto}] like auto_gates."""
    d = pr.d
    pts = np.asarray(d["line"]["points"], np.float64)
    if len(pts) < 30:
        return []
    gnd = Ground(pr)
    t = G.tangents(pts, True)
    lft = G.left_of(t)
    seg = G.seg_lengths(pts, True)
    line2 = np.vstack([pts[:, [0, 2]], pts[:1, [0, 2]]])
    pit2 = np.asarray(d["pit"]["lane"], np.float64)[:, [0, 2]] if len(d["pit"]["lane"]) > 1 else np.zeros((0, 2))
    Lw = np.asarray(d["line"].get("left") or [6.0] * len(pts), float)
    Rw = np.asarray(d["line"].get("right") or [6.0] * len(pts), float)

    def gate_at(i, to_left):
        p = pts[i]
        nrm = (lft[i] if to_left else -lft[i])[[0, 2]]
        nrm = nrm / max(np.linalg.norm(nrm), 1e-9)
        o2 = p[[0, 2]]
        s, s_end, on, y = 0.0, None, False, p[1]
        while s < 40.0:
            q = o2 + nrm * s
            key, h = gnd.at(q[0], q[1], y)
            if h is not None:
                y = h
            if key in ROADLIKE:
                on = True
            elif on or s > 25.0:
                s_end = s
                break
            s += 0.25
        if s_end is None or not on:
            s_end = float(Lw[i] if to_left else Rw[i])
        a_s = s_end + tolerance
        a2 = o2 + nrm * a_s
        far = a_s + max_len
        hit = gnd.wall_hit(tuple(o2 + nrm * max(s_end - 0.5, 0.0)), tuple(o2 + nrm * far))
        if hit is not None:
            far = max(s_end - 0.5, 0.0) + hit * (far - max(s_end - 0.5, 0.0)) - 0.3
        s, yy = a_s + 1.0, y
        while s < far:
            q = o2 + nrm * s
            key, h = gnd.at(q[0], q[1], yy)
            if h is not None:
                yy = h
            if key in LEGAL:
                far = s - 3.0
                break
            s += 0.5
        for poly in (line2, pit2):
            c = _seg_cross(a2, o2 + nrm * far, poly)
            if c is not None:
                far = a_s + c * (far - a_s) - 3.0
        if far - a_s < min_len:
            return None
        b2 = o2 + nrm * far
        _, ha = gnd.at(a2[0], a2[1], y)
        _, hb = gnd.at(b2[0], b2[1], yy)
        return {"a": [round(float(a2[0]), 3), round(float(ha if ha is not None else y), 3), round(float(a2[1]), 3)],
                "b": [round(float(b2[0]), 3), round(float(hb if hb is not None else yy), 3), round(float(b2[1]), 3)],
                "penalty": float(penalty), "auto": True}

    def spaced(run, start=0):
        """indices along run[start:] about `spacing` m apart, centred so entry and exit are both covered"""
        sub = run[start:]
        if not sub:
            return []
        cum = np.concatenate([[0.0], np.cumsum(seg[sub][:-1])])
        n = max(1, int(round(cum[-1] / spacing)) + 1)
        targets = np.linspace(cum[-1] * 0.08, cum[-1] * 0.92, n) if n > 1 else [cum[-1] / 2]
        return [sub[int(np.argmin(np.abs(cum - x)))] for x in targets]

    cs = corners(pts, max_radius)
    # candidates per corner in priority order: (tier, -arc, gate)
    tiers = []
    for (i0, i1, apex, left, arc, run) in cs:
        ai = run.index(apex)
        ins = [gate_at(i, left) for i in spaced(run)]
        ins = [g for g in ins if g]
        g_apex = gate_at(apex, left)
        first = [g_apex] if g_apex else ins[:1]
        rest_in = [g for g in ins if g is not g_apex][:] if g_apex else ins[1:]
        outs = []
        if outside:
            outs = [g for g in (gate_at(i, not left) for i in spaced(run, ai)) if g]
        for g in first:
            tiers.append((0, -arc, g))
        for g in outs[-1:]:                                   # the exit, where running wide gains time
            tiers.append((1, -arc, g))
        # the rest round-robin over the corners (k-th extra gate of every corner before any corner's k+1-th), inside
        # entry / exit first: the 32-gate budget is shared out instead of all going to the longest corner
        extra = rest_in[::2] + rest_in[1::2] + outs[:-1]
        for k, g in enumerate(extra):
            tiers.append((2 + k, -arc, g))
    tiers.sort(key=lambda x: (x[0], x[1]))
    gates = [g for _, _, g in tiers[:MAX_GATES]]
    log(f"track limits (full): {len(gates)} gates (of {len(tiers)} candidates) on {len(cs)} corners, "
        f"inside along each corner{' + outside exits' if outside else ''}")
    return gates
