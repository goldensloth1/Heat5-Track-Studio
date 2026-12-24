"""Where a car really stands in its pit stall, and whether it can: measured with Heat 5's own physics on all its tracks (2026-12-24).

The game takes the stall point and puts the car 2.5 m from it towards the pit lane and 2.75 m behind it (its nose at the point), at the
start of a practice as well as for a stop, and lays the AI's pit lanes 3.83 m (then every 3.2 m) from the point. Which way "towards the
pit lane" is, it takes from ONE number per track, pit_side: +1 = the stalls are left of the lane, -1 = right. On Heat 5's own tracks the
point is 0.2 m in front of the pit wall, the lane side is free for 9.7 m or more and two stalls are 7 m or more apart."""
import numpy as np

SIDE, BACK = 2.5, 2.75               # m from the stall point to the car: towards the lane, back
HALF_L, HALF_W = 2.65, 1.05          # half a car, m
WALL_GAP = 0.2                       # the stall point stands this far in front of a wall
FREE = 9.5                           # m from the stall point to the first wall on the lane's other side
LOW, HIGH = 0.15, 1.3                # m over the ground: what of a wall touches a car
ROOF = 0.6                           # m: a drivable surface this far over the car's ground is a roof; the game would put the car on it
STEP = 0.5                           # m between the ground under two corners of one car


def boxes_hit(T, c, x, z, half):
    """Which of the triangles T (n, 3, 3) touch the box round c with the level axes x, z (y is up) and half sizes (x, y, z)"""
    if not len(T):
        return np.zeros(0, bool)
    A = np.stack([np.asarray(x, float), [0.0, 1.0, 0.0], np.asarray(z, float)])
    P = (T - c) @ A.T
    h = np.asarray(half, float)
    hit = (P.min(1) <= h).all(1) & (P.max(1) >= -h).all(1)
    i = np.where(hit)[0]
    if not len(i):
        return hit
    P = P[i]
    E = np.roll(P, -1, 1) - P
    n = np.cross(E[:, 0], E[:, 1])
    ok = np.abs((n * P[:, 0]).sum(1)) <= np.abs(n) @ h
    for a in np.eye(3):
        for e in range(3):
            ax = np.cross(a, E[:, e])
            d = np.einsum("nij,nj->ni", P, ax)
            r = np.abs(ax) @ h + 1e-9
            ok &= (d.min(1) <= r) & (d.max(1) >= -r)
    hit[i] = ok
    return hit


class Spots:
    """height(x, z, hint) = the highest ground not above hint, or None; walls = (vertices, triangles); near = points the stalls are near"""

    def __init__(self, height, wall_v, wall_t, near, reach=25.0):
        self.height = height
        T = np.asarray(wall_v, np.float64)[np.asarray(wall_t, np.int64)] if len(wall_t) else np.zeros((0, 3, 3))
        n = np.asarray(near, np.float64)[:, [0, 2]]
        lo, hi = n.min(0) - reach, n.max(0) + reach
        q = T[:, :, [0, 2]]
        self.T = T[(q.max(1) >= lo).all(1) & (q.min(1) <= hi).all(1)]
        q = self.T[:, :, [0, 2]]
        self.lo, self.hi = q.min(1) if len(q) else np.zeros((0, 2)), q.max(1) if len(q) else np.zeros((0, 2))

    def walls(self, p, r):
        q = p[[0, 2]]
        return self.T[((self.lo <= q + r) & (self.hi >= q - r)).all(1)]

    def faults(self, point, t, to_lane):
        """What is wrong with a stall: its point, t = the way the car faces, to_lane = level unit vector from the point to the lane
        -> (reasons, the car's place)"""
        t = np.array([t[0], 0.0, t[2]]) / max(np.hypot(t[0], t[2]), 1e-9)
        s = np.array([to_lane[0], 0.0, to_lane[2]]) / max(np.hypot(to_lane[0], to_lane[2]), 1e-9)
        c = np.asarray(point, np.float64) + s * SIDE - t * BACK
        why, hs = [], []
        for a, b in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            q = c + t * HALF_L * 0.9 * a + s * HALF_W * 0.9 * b
            h, top = self.height(q[0], q[2], point[1] + 1.0), self.height(q[0], q[2], 1e5)
            if h is None or abs(h - point[1]) > 1.5:
                why.append("no drivable ground under the car")
                break
            if top is not None and top > h + ROOF:
                why.append(f"a drivable surface {top - h:.1f} m above the car (Heat 5 would put the car on it)")
                break
            hs.append(h)
        c[1] = hs[0] if hs else point[1]
        if not why and max(hs) - min(hs) > STEP:
            why.append(f"a step of {max(hs) - min(hs):.1f} m under the car")
        mid = np.array([0.0, (LOW + HIGH) / 2, 0.0])
        box = lambda at, dl, dw: boxes_hit(self.walls(at, dl + 1.5), at + mid, s, t, (dw, (HIGH - LOW) / 2, dl)).any()
        if box(c, HALF_L, HALF_W):
            why.append("the car stands in a wall")
        else:
            for f, side in ((4.0, 0.8), (8.0, 2.0)):                         # its way out: ahead and over to the lane
                q = c + t * f + s * side
                h = self.height(q[0], q[2], c[1] + 1.0)
                q[1] = c[1] if h is None else h
                if box(q, HALF_L, 0.9):
                    why.append("a wall right in front of the car")
                    break
        return why, c


def check(gp, height, wall_v, wall_t):
    """The finished gameplay data once more, as the game reads it -> [(stall number, reasons)], pit_side the stalls need (+1 / -1)"""
    st = [s for s in gp["stalls"] if s["pref"] != 1000000]
    P = np.array([s["position"] for s in st], np.float64)
    F = np.array([s["forward"] for s in st], np.float64)
    Z = np.array(gp["pit"], np.float64)
    Z = (Z[0::2] + Z[1::2]) / 2
    L = np.stack([-F[:, 2], 0 * F[:, 0], F[:, 0]], 1)
    j = np.argmin(((P[:, None, [0, 2]] - Z[None][:, :, [0, 2]]) ** 2).sum(2), 1)
    side = 1 if np.median(((P - Z[j]) * L).sum(1)) > 0 else -1
    sp = Spots(height, wall_v, wall_t, P)
    out, seen = [], []
    for k in range(len(P)):
        if any(np.linalg.norm(P[k] - q) < 0.5 for q in seen):               # a spare entry shares a real stall
            continue
        why, _ = sp.faults(P[k], F[k], -side * L[k])
        d = min((np.linalg.norm(P[k] - q) for q in seen), default=99.0)
        if d < 5.3:
            why.append(f"only {d:.1f} m from the next stall (cars are 5.2 m)")
        seen.append(P[k])
        if why:
            out.append((k, why))
    return out, side


def lay_out(own, n, lo, hi, good, least=5.6, wish=6.2, most=8.0, along=lambda s: s):
    """Stations (m along the lane) for up to n stalls between lo and hi, every one on a good(s) spot and at least `least` m apart.
    own: the source's own stalls, where they are far enough apart they stay where they are painted and more are added at the same
    spacing, first in the gaps of the row, then at its ends. along(s) = metres along the row of cars at station s (inside a bend
    the cars stand closer together than their stations on the lane). -> (stations, how many of them are the source's own)"""
    own = sorted(float(x) for x in own)
    seen = {}

    def ok(s):
        k = round(s, 3)                # every station its own answer (one of the track's own, good, 10 cm beside a wall once passed for it)
        if k not in seen:
            seen[k] = bool(lo - 1e-6 <= s <= hi + 1e-6 and good(s))
        return seen[k]

    def near_good(s, reach=1.5):
        for d in np.arange(0.0, reach + 0.01, 0.5):
            for x in ((s + d, s - d) if d else (s,)):
                if ok(x):
                    return x
        return None
    row = []
    gap = float(np.median(np.diff([along(s) for s in own]))) if len(own) > 2 else 0.0
    if gap >= least - 0.3:
        for s in own:
            x = near_good(s)
            if x is not None and (not row or along(x) - along(row[-1]) >= min(least, gap) - 0.05):
                row.append(x)
        if len(row) >= n:
            return row[-n:], n                                  # the ones nearest the exit, as Heat 5 fills its own
    kept = len(row)
    if kept >= 2:
        pitch = float(np.clip(gap, wish, most))
        for a, b in zip(list(row), list(row)[1:]):              # gaps in the row (a building's doors, a gate)
            k = int((along(b) - along(a)) // max(pitch, least)) - 1
            for i in range(1, k + 1):
                x = near_good(a + (b - a) * i / (k + 1), 0.0)
                if x is not None and len(row) < n:
                    row.append(x)
        row.sort()
        ends = [row[-1], row[0]]
        while len(row) < n and any(e is not None for e in ends):
            for j, sg in ((0, 1.0), (1, -1.0)):
                if ends[j] is None or len(row) >= n:
                    continue
                x = next((y for y in ends[j] + sg * np.arange(pitch, pitch + 40.0, 0.5)
                          if abs(along(y) - along(ends[j])) >= pitch - 0.5 and ok(y)), None)
                ends[j] = x
                if x is not None:
                    row.append(float(x))
        row.sort()
        if len(row) >= n:
            return row, kept
    # an even row round the same place: the widest spacing at which a full field fits, else as many as do
    mid = (own[0] + own[-1]) / 2 if own else (lo + hi) / 2
    best = row
    grid = [s for s in np.arange(lo, hi + 0.01, 0.5) if ok(s)]
    wide = max(wish, min(most, (own[-1] - own[0]) / max(n - 1, 1))) if own else most
    for pitch in list(np.arange(wide, wish - 0.01, -0.3)) + list(np.arange(min(wish, wide) - 0.1, least, -0.1)) + [least]:
        got, at = [], 0.0
        for s in grid:
            if not got or along(s) - at >= pitch - 1e-6:
                got.append(float(s))
                at = along(s)
        if len(got) > n:
            i = min(range(len(got) - n + 1), key=lambda i: abs((got[i] + got[i + n - 1]) / 2 - mid))
            got = got[i:i + n]
        if len(got) > len(best):
            best, kept = got, 0
        if len(best) >= n:
            break
    return best, kept
