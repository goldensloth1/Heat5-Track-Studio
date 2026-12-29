"""The boxes before pit road that make Heat 5 warn the driver: the PIT ROAD SPEED message, and the spotter's call when the car is more than
5 mph over the limit (pits closed: that warning instead).

The game goes by the box's surface type (1004), not by its name. It warns only while the car still races, so a box behind the entry wall
box does nothing, and once in 10 s per car. Every car that touches a box is warned, so none may reach over the race track."""
import math

import numpy as np

WARN = 1004                                   # PhysType.SurfaceType.ST_SPECIAL_PIT_ENTRY_WARN
NAMES = ("PitEntryWarn1", "PitEntryWarn2")
FAR, NEAR = 100.0, 4.0                        # m before the entry wall box (Heat 5's own tracks: 14 - 126 m)
SECOND = 25.0                                 # m between the two, else one is enough
OFF_TRACK, OFF_LINE = 0.75, 4.0               # m the box keeps from the race track's edge and from the racing lines
HALF, LEAST = 7.0, 3.0                        # m to each side of the lane's middle at most; m wide at least (always over the middle)


def _mid(zig):
    z = np.array(zig, float)
    z = z[:len(z) // 2 * 2]
    return (z[0::2] + z[1::2]) / 2, np.hypot(*(z[0::2] - z[1::2])[:, [0, 2]].T) / 2


def _dense(p, w=None, step=1.0, closed=False):
    q = np.vstack([p, p[:1]]) if closed else p
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q[:, [0, 2]], axis=0).T))]
    t = np.arange(0, s[-1], step)
    out = np.stack([np.interp(t, s, q[:, k]) for k in range(3)], 1)
    return out if w is None else (out, np.interp(t, s, np.r_[w, w[:1]] if closed else w))


def _lines(gp):
    g = [np.array(e["p"], float)[:, :3] for e in gp["ghost"].values() if len(e.get("p") or ()) > 1]
    return np.vstack([_dense(p) for p in g]) if g else np.zeros((0, 3))


def segment(box):
    """The two ends of a box's long side (its own z), for boxes as they are written: scale 1."""
    y, w = box["rot"][1], box["rot"][3]
    z = np.array([2 * y * w, 0.0, 1 - 2 * y * y]) * box["size"]["z"] / 2
    return np.array(box["pos"]) - z, np.array(box["pos"]) + z


def touches(box, gp, off_line=1.5):
    """Does the box come onto the race track or a racing line? -> why, or None"""
    a, b = segment(box)
    p = a + (b - a) * np.linspace(0, 1, 25)[:, None]
    c, hw = _dense(*_mid(gp["center"]), closed=True)
    d = np.hypot(p[:, None, 0] - c[None, :, 0], p[:, None, 2] - c[None, :, 2]) - hw
    d[np.abs(p[:, None, 1] - c[None, :, 1]) > 5] = 1e9
    if d.min() < 0:
        return "reaches over the race track"
    g = _lines(gp)
    if len(g):
        d = np.hypot(p[:, None, 0] - g[None, :, 0], p[:, None, 2] - g[None, :, 2])
        d[np.abs(p[:, None, 1] - g[None, :, 1]) > 5] = 1e9
        if d.min() < off_line:
            return "touches the racing line"
    return None


def place(gp):
    """-> ({name: box}, metres before the entry wall box each); empty where pit road has no stretch of its own before that box."""
    if gp.get("dirt") or len(gp.get("pit") or ()) < 8 or "WallEntry1" not in (gp.get("trig") or {}):
        return {}, []
    lane = _dense(_mid(gp["pit"])[0])
    a, b = segment(dict(gp["trig"]["WallEntry1"], size=dict(z=2 * gp["trig"]["WallEntry1"]["size"]["z"])))
    d, r = (b - a)[[0, 2]], lane[:, [0, 2]] - a[[0, 2]]
    side = d[0] * r[:, 1] - d[1] * r[:, 0]
    t = r @ d / (d @ d)
    cut = np.where((np.sign(side[:-1]) != np.sign(side[1:])) & (t[:-1] > 0) & (t[:-1] < 1))[0]
    if not len(cut):
        return {}, []
    j_wall = int(cut[0])
    c, hw = _dense(*_mid(gp["center"]), closed=True)
    g = _lines(gp)
    off = np.arange(-HALF, HALF + 0.01, 0.5)
    m = len(off) // 2

    def room(j):
        """the free stretch across the lane at its point j -> (from, to) in metres from its middle, or None"""
        k0, k1 = max(j - 4, 0), min(j + 4, len(lane) - 1)
        v = (lane[k1] - lane[k0])[[0, 2]]
        n = math.hypot(*v)
        if n < 1:
            return None
        ac = np.array([-v[1], 0.0, v[0]]) / n
        p = lane[j] + ac * off[:, None]
        d1 = np.hypot(p[:, None, 0] - c[None, :, 0], p[:, None, 2] - c[None, :, 2]) - hw
        d1[:, np.abs(c[:, 1] - lane[j][1]) > 5] = 1e9
        ok = d1.min(1) >= OFF_TRACK
        if len(g):
            d2 = np.hypot(p[:, None, 0] - g[None, :, 0], p[:, None, 2] - g[None, :, 2])
            d2[:, np.abs(g[:, 1] - lane[j][1]) > 5] = 1e9
            ok &= d2.min(1) >= OFF_LINE
        if not ok[m]:
            return None
        lo = hi = m
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        while hi < len(off) - 1 and ok[hi + 1]:
            hi += 1
        return (ac, off[lo], off[hi]) if off[hi] - off[lo] >= LEAST else None

    free = []                                 # back from the wall box, as far as the lane stays on its own
    for back in range(int(NEAR), int(FAR) + 1, 2):
        j = j_wall - back
        if j < 5:
            break
        q = room(j)
        if q is None:
            if free:
                break
            continue
        free.append((back, j, q))
    if not free:
        return {}, []
    pick = [free[-1]] + ([free[0]] if free[-1][0] - free[0][0] >= SECOND else [])
    out = {}
    for name, (back, j, (ac, lo, hi)) in zip(NAMES, pick):
        yaw = math.atan2(ac[0], ac[2])
        pos = lane[j] + ac * (lo + hi) / 2
        out[name] = dict(pos=[float(pos[0]), float(pos[1] + 1.0), float(pos[2])], rot=[0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)],
                         scale=[1.0, 1.0, 1.0], size=dict(x=1.0, y=4.0, z=float(hi - lo)), center=dict(x=0.0, y=0.0, z=0.0))
    return out, [p[0] for p in pick]
