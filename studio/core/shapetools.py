"""Track tools beyond the road shape: terrain brush, pit lane from the racing line, pit levelling, automatic grid, and seam
(gap / overlap) scan + repair between surface meshes. Each returns (label, changes, report) for one operation; anything
that moves ground moves the meshes (= their collision) and the track data together."""
import itertools
import math

import numpy as np
from scipy.spatial import cKDTree

from .. import geometry as G
from . import deform as DF
from . import physics as PH
from . import scene as SC


class ToolError(ValueError):
    pass


def _fade(x, length):
    if length <= 0:
        return (x <= 0).astype(np.float64)
    t = np.clip(x / length, 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * t)


def _zone(tr, key):
    s = (tr.get("surfaces") or {}).get(key) or {}
    if s.get("wall") or key == "WALL":
        return "WALL"
    return s.get("zone") or ("RACING" if key in ("ROAD", "KERB") else "APRON" if key else None)


def _racing(tr, nd):
    return bool(nd.get("collision")) and _zone(tr, nd["collision"]) == "RACING"


def _r3(a):
    return [round(float(x), 3) for x in a]


# ------------------------------------------------------------------------------------------------------------- terrain
def terrain(pr, b):
    """Brush at `center`: mode raise / lower / flatten / smooth, radius (m), strength (m for raise / lower, 0..1 for flatten
    and smooth), falloff 0..1 (share of the radius that fades). The racing surface is left alone unless include_road."""
    tr = pr.track
    c = np.asarray(b.get("center") or [], np.float64)
    if c.shape != (3,):
        raise ToolError("terrain brush needs a center point")
    mode = b.get("mode", "raise")
    R = max(0.5, float(b.get("radius", 15)))
    st = float(b.get("strength", 1.0))
    fo = min(1.0, max(0.0, float(b.get("falloff", 0.6))))
    inc_road = bool(b.get("include_road"))
    vtol = float(b.get("vtol", 25))
    accept = (lambda nd: True) if inc_road else (lambda nd: not _racing(tr, nd))

    def weight(X):
        r = np.hypot(X[:, 0] - c[0], X[:, 2] - c[2])
        return _fade(r - R * (1 - fo), R * fo) * (np.abs(X[:, 1] - c[1]) <= vtol)

    if mode in ("raise", "lower"):
        h = abs(st) * (1 if mode == "raise" else -1)

        def field(X):
            D = np.zeros_like(X); D[:, 1] = h * weight(X); return D
    elif mode == "flatten":
        k = min(1.0, abs(st))

        def field(X):
            D = np.zeros_like(X); D[:, 1] = (c[1] - X[:, 1]) * k * weight(X); return D
    elif mode == "smooth":
        k = min(1.0, abs(st))
        # the ground's own vertices around the brush are the height samples
        sc, W = pr.scene, SC.world_matrices(pr.scene)
        pts = []
        for nid, nd in sc["nodes"].items():
            if nd.get("deleted") or nd["kind"] != "mesh" or not nd.get("mesh") or nd.get("category") in DF.RIGID | DF.SKIP:
                continue
            if DF.placement_of(sc, nid) or not accept(nd):
                continue
            _, X = DF.world_mesh(pr, nd, W[nid])
            near = (np.hypot(X[:, 0] - c[0], X[:, 2] - c[2]) <= R * 1.5) & (np.abs(X[:, 1] - c[1]) <= vtol)
            if near.any():
                pts.append(X[near])
        if not pts:
            raise ToolError("no ground under the brush")
        S = np.unique(np.round(np.concatenate(pts), 3), axis=0)
        tree = cKDTree(S[:, [0, 2]])
        nn = tree.query(S[:, [0, 2]], 2)[0][:, 1] if len(S) > 1 else np.array([1.0])
        rs = max(1.0, R * 0.4, 2.5 * float(np.median(nn)))     # always a few vertices' worth, whatever the mesh density

        def field(X):
            D = np.zeros_like(X)
            w = weight(X)
            idx = np.nonzero(w > 0)[0]
            for i, nb in zip(idx, tree.query_ball_point(X[idx][:, [0, 2]], rs)):
                if nb:
                    D[i, 1] = (S[nb, 1].mean() - X[i, 1]) * k * w[i]
            return D
    else:
        raise ToolError(f"unknown brush mode {mode!r}")
    lo, hi = c - (R + 1), c + (R + 1)
    ch, rep = DF.bend_scene(pr, field, lo, hi, accept=accept)
    if not ch:
        return f"Terrain {mode}", [], rep
    # track items move only where the ground under them moved
    g, view = PH.ground(pr)

    def moved(pts):
        X = np.asarray(pts, np.float64)
        D = field(X)
        if not inc_road:
            for i, p in enumerate(X):
                if D[i, 1] and _zone(tr, g.at(p[0], p[2], p[1])[0]) == "RACING":
                    D[i] = 0
        return [_r3(x) for x in X + D]
    ch += DF.track_changes(tr, moved)
    label = f"Terrain {mode} (radius {R:g} m)"
    return label, ch, rep


# ------------------------------------------------------------------------------------------------------------ pit lane
def _station_frame(P, closed=True):
    seg = np.roll(P, -1, 0) - P if closed else np.vstack([np.diff(P, axis=0), [[0, 0, 0]]])
    ln = np.hypot(seg[:, 0], seg[:, 2])
    cum = np.concatenate([[0.0], np.cumsum(ln)])
    return cum, ln


def pit_from_line(pr, b):
    """A pit lane beside the racing line from point i0 to i1: it leaves the line at i0, runs `offset` metres outside the
    racing-surface edge on the pit side, and rejoins at i1 (cosine tapers of `taper` metres). Stalls refilled along the
    straight part, `stall_gap` metres further out."""
    tr = pr.track
    line = tr.get("line") or {}
    P = np.asarray(line.get("points") or [], np.float64)
    n = len(P)
    if n < 3:
        raise ToolError("no racing line")
    i0, i1 = int(b["i0"]) % n, int(b["i1"]) % n
    if i0 == i1:
        raise ToolError("choose a stretch (two racing line points)")
    side = b.get("side") or (tr.get("pit") or {}).get("side") or "right"
    sgn = 1.0 if side == "left" else -1.0
    offset, taper = float(b.get("offset", 6)), float(b.get("taper", 60))
    spacing, stall_gap = float(b.get("spacing", 4)), float(b.get("stall_gap", 4.5))
    idx = (np.arange(i0, i0 + ((i1 - i0) % n) + 1) % n)
    Q = P[idx]
    lft = G.left_of(G.tangents(P, True))[idx]
    Wd = np.asarray(line.get(side) or [5.0] * n, np.float64)[idx]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(Q[:, [0, 2]], axis=0).T))]
    total = s[-1]
    if total < 2 * taper + 20:
        taper = max(5.0, (total - 20) / 2)
    tw = np.minimum(1 - _fade(s, taper), 1 - _fade(total - s, taper))     # 0 at both ends, 1 in the middle
    lane = Q + sgn * lft * ((Wd + offset) * tw)[:, None]
    lane = np.asarray(G.resample(lane, spacing, closed=False)[0], np.float64)
    lane, _ = PH.drape(pr, lane)
    lane = np.asarray(lane, np.float64)
    pit = tr.get("pit") or {}
    count = max(len(pit.get("stalls") or []), int(b.get("stalls", 0) or 0)) or 40
    ls = np.r_[0, np.cumsum(np.hypot(*np.diff(lane[:, [0, 2]], axis=0).T))]
    a, z = taper * 1.2, ls[-1] - taper * 1.2
    if z <= a:
        a, z = ls[-1] * 0.3, ls[-1] * 0.7
    lt = G.tangents(lane, False)
    ll = G.left_of(lt)
    stalls = []
    for q in np.linspace(a, z, count):
        j = int(np.clip(np.searchsorted(ls, q) - 1, 0, len(lane) - 2))
        f = (q - ls[j]) / max(ls[j + 1] - ls[j], 1e-9)
        p = lane[j] + f * (lane[j + 1] - lane[j]) + sgn * ll[j] * stall_gap
        stalls.append({"p": _r3(p), "yaw": round(float(math.atan2(lt[j][0], lt[j][2])), 6)})
    sp, _ = PH.drape(pr, [st["p"] for st in stalls])
    stalls = [dict(st, p=q) for st, q in zip(stalls, sp)]
    new_pit = dict(pit, lane=[_r3(p) for p in lane], stalls=stalls, side=side)
    ch = [{"doc": "track", "path": ["pit"], "old": pit, "new": new_pit}] if tr.get("pit") is not None else \
        [{"doc": "track", "path": ["pit"], "new": new_pit}]
    return f"Pit lane from the racing line (points {i0}-{i1}, {count} stalls)", ch, {"points": len(lane), "stalls": count}


def _line_frame(tr):
    """The racing line as a closed path: (line dict, points, left vectors, distance of each point, with the lap at [n])."""
    line = tr.get("line") or {}
    P = np.asarray(line.get("points") or [], np.float64).reshape(-1, 3)
    if len(P) < 10:
        raise ToolError("no racing line")
    lft = G.left_of(G.tangents(P, True))
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([P, P[:1]])[:, [0, 2]], axis=0).T))]
    return line, P, lft, s


def _along(P, lft, s, d):
    """Racing line point and left vector at `d` metres along the lap (wraps)."""
    d = np.mod(np.asarray(d, np.float64), s[-1])
    Pc, Lc = np.vstack([P, P[:1]]), np.vstack([lft, lft[:1]])
    Q = np.stack([np.interp(d, s, Pc[:, j]) for j in range(3)], -1)
    L = np.stack([np.interp(d, s, Lc[:, j]) for j in range(3)], -1)
    L[:, 1] = 0.0
    L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-9)
    return Q, L


ON_TRACK = 7.0          # m from the racing line: pit boxes nearer than this stand on the track


def pit_from_stalls(pr, b):
    """A pit lane for a track that came without one (an Assetto Corsa track with pit boxes but no ai/pit_lane.ai): beside the
    pit stalls on the track side, `stall_gap` metres from them, leaving the racing line before the first stall and back on
    it after the last (cosine tapers, 6 m of length per metre of offset, 60 - 200 m). The stalls stay where they are."""
    tr = pr.track
    line, P, lft, s = _line_frame(tr)
    n, lap = len(P), float(s[-1])
    pit = tr.get("pit") or {}
    S = np.asarray([st["p"] for st in pit.get("stalls") or [] if st.get("p")], np.float64).reshape(-1, 3)
    if len(S) < 2:
        raise ToolError("needs at least 2 pit stalls (Pit road step)")
    _, k = cKDTree(P[:, [0, 2]]).query(S[:, [0, 2]])
    lat = np.einsum("ij,ij->i", (S - P[k])[:, [0, 2]], lft[k][:, [0, 2]])
    sgn = 1.0 if np.median(lat) > 0 else -1.0
    side = "left" if sgn > 0 else "right"
    # the stall row's stretch of the lap: everything but the biggest gap between two stalls (the row may wrap S/F)
    sk = np.sort(s[k])
    gaps = np.diff(np.r_[sk, sk[0] + lap])
    start = float(sk[(int(np.argmax(gaps)) + 1) % len(sk)])
    rel = np.mod(s[k] - start, lap)
    row = float(rel.max())
    gap = float(b.get("stall_gap", 4.5))
    Wd = np.asarray(line.get(side) or [], np.float64)
    Wd = Wd[k] if len(Wd) == n else np.full(len(k), 5.0)
    dist = np.abs(lat)
    if float(np.median(dist)) < ON_TRACK and not b.get("stall_gap"):
        # they are start places on the track itself (Autodrom Chayka, a drift layout): no pit road fits between them and the cars
        try:
            text, ch, info = pit_where_free(pr, {})
            return text + f"; the track's own {len(S)} pit boxes stand on the track, {float(np.median(dist)):.0f} m from the racing line", ch, info
        except ToolError:
            pass
    # `gap` from the stalls, but never on the racing surface while the stalls leave room for that
    off = np.maximum(np.maximum(dist - gap, np.minimum(dist - 2.5, Wd + 1.0)), 1.0)
    margin = 15.0
    taper = float(b.get("taper", 0) or np.clip(6.0 * float(np.median(off)), 60.0, 200.0))
    if row + 2 * (margin + taper) > 0.9 * lap:
        taper = (0.9 * lap - row - 2 * margin) / 2
    if taper < 10.0:
        raise ToolError("the pit stalls are spread over most of the lap: draw the pit lane by hand (Pit road step)")
    total = row + 2 * (margin + taper)
    x = np.arange(0.0, total + 1e-6, 2.0)                   # metres from the lane's start
    o = np.argsort(rel)
    prof = np.interp(x - taper - margin, rel[o], off[o])    # constant before the first / after the last stall
    w = 10                                                  # stall-to-stall noise out: 40 m moving average
    prof = np.convolve(np.pad(prof, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), mode="valid")
    tw = np.minimum(1 - _fade(x, taper), 1 - _fade(total - x, taper))
    Q, L = _along(P, lft, s, start - taper - margin + x)
    lane = Q + sgn * L * (prof * tw)[:, None]
    lane = np.asarray(G.resample(lane, float(b.get("spacing", 4)), closed=False)[0], np.float64)
    lane, _ = PH.drape(pr, lane)
    new_pit = dict(pit, lane=[_r3(q) for q in lane], side=side)
    ch = [{"doc": "track", "path": ["pit"], "old": pit, "new": new_pit}] if tr.get("pit") is not None else \
        [{"doc": "track", "path": ["pit"], "new": new_pit}]
    return (f"Pit lane beside the {len(S)} pit stalls ({total:.0f} m, {float(np.median(off)):.0f} m from the racing line; "
            "check it in the Pit road step)"), ch, {"points": len(lane), "length": round(total, 1), "side": side}


def pit_where_free(pr, b):
    """A pit lane for a track whose own is only a copy of the racing line, or that has none: beside the track on the straightest
    stretch near the S/F line with open, drivable ground (paved first), 40 stalls next to it. Nothing is built on the track itself."""
    tr = pr.track
    line, P, lft, s = _line_frame(tr)
    n, lap = len(P), float(s[-1])
    g, view = PH.ground(pr)
    paved = {k for k, v in view.d["surfaces"].items() if (v or {}).get("zone") in ("RACING", "PIT")} or {"ROAD", "PIT"}
    sf = tr.get("sf")
    k0 = 0
    if sf:
        mid = (np.asarray(sf["l"], np.float64) + np.asarray(sf["r"], np.float64)) / 2
        k0 = int(np.hypot(*(P - mid)[:, [0, 2]].T).argmin())
    step, reach = 8.0, min(700.0, lap * 0.45)
    st = np.arange(-reach, reach + 1, step)
    Q, L = _along(P, lft, s, s[k0] + st)
    off = np.arange(0.0, 37.0, 2.0)
    best = None
    for side, sgn in (("right", -1.0), ("left", 1.0)):
        Wd = np.asarray(line.get(side) or [], np.float64)
        Wd = np.interp(np.mod(s[k0] + st, lap), s[:-1], Wd) if len(Wd) == n else np.full(len(st), 5.0)
        ok = np.zeros((len(st), len(off)), bool)            # ground at this offset, level with the metres before it
        road = ok.copy()
        wall = ok.copy()                                    # a wall between this offset and the one before
        for i in range(len(st)):
            y = Q[i, 1]
            for j, o in enumerate(off):
                q = Q[i] + sgn * L[i] * o
                key, yy = g.at(q[0], q[2], y)
                if key is not None and abs(yy - y) < (1.0 if j else 5.0):
                    ok[i, j], road[i, j], y = True, key in paved, yy
                if j:
                    a = Q[i] + sgn * L[i] * off[j - 1]
                    wall[i, j] = g.wall_hit((a[0], a[2]), (q[0], q[2])) is not None
        ang = np.unwrap(np.arctan2(L[:, 2], L[:, 0]))
        for length in (420.0, 340.0, 280.0):
            m = int(length / step)
            tap = int(56.0 / step)
            for j in range(2, len(off) - 4):
                strip = ok[:, j - 1:j + 5].all(1) & ~wall[:, j:j + 5].any(1) & (off[j] >= Wd + 4.0)
                clear = ok[:, :j + 1].all(1) & ~wall[:, 1:j + 1].any(1)
                for a in range(0, len(st) - m, 2):
                    z = a + m
                    if not (strip[a + tap:z - tap].all() and clear[a:a + tap].all() and clear[z - tap:z].all()):
                        continue
                    pv = road[a + tap:z - tap, j - 1:j + 4].mean()
                    score = 3.0 * pv + length / 420.0 - off[j] / 30.0 - abs((st[a] + st[z]) / 2) / 1500.0 - abs(np.ptp(ang[a:z])) * 1.5
                    if best is None or score > best[0]:
                        best = (score, side, a, z, off[j], float(np.median(Wd[a:z])), pv)
    if best is None:
        raise ToolError("no open stretch beside the track near the S/F line for a pit lane: draw it by hand (Pit road step)")
    _, side, a, z, o, wd, pv = best
    i0, i1 = (int(np.searchsorted(s, np.mod(s[k0] + st[x], lap)) % n) for x in (a, z))
    text, ch, info = pit_from_line(pr, {"i0": i0, "i1": i1, "side": side, "offset": max(o - wd, 3.5), "taper": 56, "stalls": 40})
    return (f"Pit lane beside the track where there is room for one ({(z - a) * step:.0f} m, on the {side}, {o:.0f} m from the racing "
            f"line, {pv * 100:.0f}% paved; check it in the Pit road step)"), ch, dict(info, side=side)


def extend_lane(pr, b):
    """Join the pit lane to the racing line: an end lying more than `near` metres from the line gets a run-in / run-out
    that leaves / rejoins the line with a cosine taper (6 m of length per metre of offset, 60 - 250 m, at most a fifth of
    the lap). The lane's own points stay as they are."""
    tr = pr.track
    line, P, lft, s = _line_frame(tr)
    lap = float(s[-1])
    pit = tr.get("pit") or {}
    lane = np.asarray(pit.get("lane") or [], np.float64).reshape(-1, 3)
    if len(lane) < 2:
        raise ToolError("no pit lane")
    near = float(b.get("near", 15.0))
    tree = cKDTree(P[:, [0, 2]])
    parts, told = {}, []
    for end, q in (("entry", lane[0]), ("exit", lane[-1])):
        d0, k = tree.query(q[[0, 2]])
        if d0 <= near:
            continue
        lat = float(np.dot((q - P[k])[[0, 2]], lft[k][[0, 2]]))
        length = float(min(np.clip(6.0 * abs(lat), 60.0, 250.0), 0.2 * lap))
        x = np.arange(0.0, length - 1.5, 3.0)                # the lane's own end point is not repeated
        if end == "entry":
            Q, L = _along(P, lft, s, s[k] - length + x)
            wgt = 1 - _fade(x, length)                       # on the line -> at the lane
        else:
            x = x + 3.0
            Q, L = _along(P, lft, s, s[k] + x)
            wgt = _fade(x, length)                           # at the lane -> on the line
        pts, _ = PH.drape(pr, Q + L * (lat * wgt)[:, None])
        parts[end] = np.asarray(pts, np.float64).reshape(-1, 3)
        told.append(f"{end} +{length:.0f} m")
    if not parts:
        raise ToolError("both ends of the pit lane are at the racing line already")
    new = np.vstack([parts.get("entry", np.zeros((0, 3))), lane, parts.get("exit", np.zeros((0, 3)))])
    return ("Join the pit lane to the racing line (" + ", ".join(told) + ")",
            [{"doc": "track", "path": ["pit", "lane"], "old": pit.get("lane"), "new": [_r3(q) for q in new]}],
            {"points": len(new), "added": {k_: len(v) for k_, v in parts.items()}})


def level_pit(pr, b):
    """Level the ground along the pit lane: a smooth height profile (moving average of the ground under the lane over
    `smooth` metres), `width` metres wide, fading back over `blend`. The racing surface is not touched."""
    tr = pr.track
    lane = np.asarray((tr.get("pit") or {}).get("lane") or [], np.float64)
    if len(lane) < 2:
        raise ToolError("no pit lane")
    half, blend = float(b.get("width", 14)) / 2, float(b.get("blend", 8))
    smooth, vtol = float(b.get("smooth", 30)), float(b.get("vtol", 6))
    dense = np.asarray(G.resample(lane, 0.5, closed=False)[0], np.float64)
    dense = np.asarray(PH.drape(pr, dense)[0], np.float64)
    ds = np.r_[0, np.cumsum(np.hypot(*np.diff(dense[:, [0, 2]], axis=0).T))]
    win = max(1, int(smooth / 0.5))
    ker = np.ones(win) / win
    pad = np.r_[np.full(win, dense[0, 1]), dense[:, 1], np.full(win, dense[-1, 1])]
    target = np.convolve(pad, ker, "same")[win:-win]
    tree = cKDTree(dense[:, [0, 2]])
    accept = lambda nd: not _racing(tr, nd)

    def field(X):
        r, k = tree.query(X[:, [0, 2]])
        w = _fade(r - half, blend) * (np.abs(X[:, 1] - target[k]) <= vtol)
        D = np.zeros_like(X)
        D[:, 1] = (target[k] - X[:, 1]) * w
        return D
    grow = half + blend + 1
    ch, rep = DF.bend_scene(pr, field, lane.min(0) - grow, lane.max(0) + grow, accept=accept)
    pit = tr["pit"]
    mv = DF.field_mover(field)
    if pit.get("lane"):
        new = mv(pit["lane"])
        if new != pit["lane"]:
            ch.append({"doc": "track", "path": ["pit", "lane"], "old": pit["lane"], "new": new})
    if pit.get("stalls"):
        new = [dict(s, p=q) for s, q in zip(pit["stalls"], mv([s["p"] for s in pit["stalls"]]))]
        if new != pit["stalls"]:
            ch.append({"doc": "track", "path": ["pit", "stalls"], "old": pit["stalls"], "new": new})
    rep["profile_m"] = round(float(ds[-1]), 1)
    return f"Level the pit lane ground ({rep['bent']} meshes)", ch, rep


# ---------------------------------------------------------------------------------------------------------------- grid
def auto_grid(pr, b):
    """Starting grid behind start / finish along the racing line: `count` slots, `wide` per row (2 = NASCAR), rows
    `row_gap` metres apart, `lat` metres either side of the line, first row `back` metres behind the line, odd slots
    staggered by `stagger` metres. Pole is on the left (+) unless pole = right."""
    tr = pr.track
    P = np.asarray((tr.get("line") or {}).get("points") or [], np.float64)
    if len(P) < 3:
        raise ToolError("no racing line")
    count, wide = int(b.get("count", 40)), max(1, int(b.get("wide", 2)))
    row_gap, lat = float(b.get("row_gap", 8.0)), float(b.get("lat", 2.4))
    back, stagger = float(b.get("back", 6.0)), float(b.get("stagger", 0.0))
    pole = 1.0 if b.get("pole", "left") == "left" else -1.0
    cum, ln = _station_frame(P, True)
    T = cum[-1]
    sf = tr.get("sf") or {}
    if sf.get("l") and sf.get("r"):
        m = (np.asarray(sf["l"], np.float64) + np.asarray(sf["r"], np.float64)) / 2
    else:
        m = P[0]
    k = int(np.argmin(np.hypot(P[:, 0] - m[0], P[:, 2] - m[2])))
    s0 = cum[k]

    def at(s):
        s %= T
        j = int(np.clip(np.searchsorted(cum, s, "right") - 1, 0, len(P) - 1))
        f = (s - cum[j]) / max(ln[j], 1e-9)
        a, c = P[j], P[(j + 1) % len(P)]
        t = c - a; t[1] = 0; t /= max(np.linalg.norm(t), 1e-9)
        return a + f * (c - a), t
    slots = []
    for i in range(count):
        row, col = divmod(i, wide)
        s = s0 - back - row * row_gap - (stagger if col % 2 else 0.0)
        p, t = at(s)
        l = np.array([t[2], 0.0, -t[0]])
        off = 0.0 if wide == 1 else pole * lat * (1 - 2 * col / (wide - 1))
        slots.append({"p": _r3(p + l * off), "yaw": round(float(math.atan2(t[0], t[2])), 6)})
    pts, _ = PH.drape(pr, [s["p"] for s in slots])
    slots = [dict(s, p=q) for s, q in zip(slots, pts)]
    old = tr.get("grid")
    c = {"doc": "track", "path": ["grid"], "new": slots}
    if old is not None:
        c["old"] = old
    return f"Starting grid ({count} slots)", [c], {"count": count}


# --------------------------------------------------------------------------------------------------------------- seams
def _surface_meshes(pr):
    tr, sc = pr.track, pr.scene
    W = SC.world_matrices(sc)
    out = []
    for nd in PH.collision_nodes(pr):
        z = _zone(tr, nd["collision"])
        if z == "WALL":
            continue
        m, X = DF.world_mesh(pr, nd, W[nd["id"]])
        if not len(X):
            continue
        out.append({"nd": nd, "m": m, "M": W[nd["id"]], "X": X, "pri": 2 if z == "RACING" else 1})
    return out


def _row_runs(A):
    """The rows of a table of whole numbers in dictionary order -> (sorted rows, True at each row that differs from the one
    before, the order). What np.unique(A, axis=0) works out, without its row-by-row sort (3 s of every check of an
    Assetto Corsa track, 2026-12-23)."""
    o = np.lexsort(A.T[::-1])
    S = A[o]
    return S, np.r_[True, (S[1:] != S[:-1]).any(1)][:len(S)], o


def _boundary(m, X):
    """Unique-position ids, boundary vertex ids and boundary edges (edges used by one triangle), all in unique ids."""
    q = np.round(X / 0.001).astype(np.int64)
    _, new, o = _row_runs(q)
    uid = np.empty(len(q), np.int64)
    uid[o] = np.cumsum(new, dtype=np.int64) - 1                 # np.unique(q, axis=0, return_inverse=True)[1]
    T = uid[np.asarray(m.idx, np.int64).reshape(-1, 3)]
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    E = E[E[:, 0] != E[:, 1]]
    E, new, _ = _row_runs(E)
    start = np.flatnonzero(new)
    be = E[start[np.diff(np.r_[start, len(E)]) == 1]]           # the edges that are there once, in dictionary order
    return uid, np.unique(be.ravel()), be


class EdgeIndex:
    """Boundary edges (a, b, owner mesh) sampled every 10 cm for lookup; distances are exact point-segment distances."""

    def __init__(self, EA, EB, EK):
        self.EA, self.EB, self.EK = EA, EB, EK
        L = np.linalg.norm(EB - EA, axis=1)
        ns = np.maximum(1, np.ceil(L / 0.1).astype(int))
        self.eid = np.repeat(np.arange(len(EA)), ns + 1)
        # np.linspace(0, 1, n + 1) of every edge in one go, by linspace's own arithmetic: i * (1 / n), the last exactly 1
        end = np.cumsum(ns + 1)
        tt = (np.arange(len(self.eid)) - np.repeat(end - (ns + 1), ns + 1)) * np.repeat(1.0 / ns, ns + 1)
        tt[end - 1] = 1.0
        self.tree = cKDTree(EA[self.eid] + (EB[self.eid] - EA[self.eid]) * tt[:, None])

    def nearest(self, P, radius, not_k=None):
        """-> per point (distance, closest point, owner) or None, over edges not owned by not_k[i].
        All points at once, with the arithmetic each point had on its own (one point at a time this was 15 of the 20 s the
        seam check took on a small track, 2026-12-23; tests/test_batch_pins holds it to the one-by-one code)."""
        P = np.asarray(P)
        out = [None] * len(P)
        found = self.tree.query_ball_point(P, radius + 0.06)
        for s in range(0, len(P), 100_000):
            cnt = np.fromiter(map(len, found[s:s + 100_000]), np.int64)
            if not cnt.sum():
                continue
            # every (point, edge) with a sample of the edge in reach, once, a point's edges in rising order (np.unique's)
            near = np.fromiter(itertools.chain.from_iterable(found[s:s + 100_000]), np.int64, int(cnt.sum()))
            pe = np.unique(np.repeat(np.arange(s, s + len(cnt), dtype=np.int64), cnt) * len(self.EA) + self.eid[near])
            pt, es = pe // len(self.EA), pe % len(self.EA)
            if not_k is not None:
                keep = self.EK[es] != np.asarray(not_k)[pt]
                pt, es = pt[keep], es[keep]
            if not len(pt):
                continue
            a_, ab = self.EA[es], self.EB[es] - self.EA[es]
            t = np.clip(((P[pt] - a_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
            q = a_ + ab * t[:, None]
            d = np.linalg.norm(q - P[pt], axis=1)
            # the nearest edge of each point, the first of equals and a NaN before any number: np.argmin's rule
            first = np.r_[True, pt[1:] != pt[:-1]]
            run = np.cumsum(first) - 1
            key = np.where(np.isnan(d), -np.inf, d)
            low = np.flatnonzero(key == np.minimum.reduceat(key, np.flatnonzero(first))[run])
            j = low[np.r_[True, run[low][1:] != run[low][:-1]]]
            for i, dj, qj, kj in zip(pt[j].tolist(), d[j].tolist(), q[j], self.EK[es[j]].tolist()):
                out[i] = (dj, qj, kj)
        return out


def seams(pr, b, repair=False):
    """Gaps: boundary vertices of one surface within `gap` metres (but not touching) of another surface's boundary edge,
    with a racing surface on at least one side.
    Overlaps: vertices of a lower-priority surface (apron, grass, pit) lying within `band` metres of a racing surface above
    or below them (z-fighting, two heights for the physics). Repair snaps the lower-priority side of each gap onto the other
    and drops overlapped vertices `drop` metres under the racing surface."""
    gap, band, drop = float(b.get("gap", 0.25)), float(b.get("band", 0.05)), float(b.get("drop", 0.03))
    S = _surface_meshes(pr)
    if not S:
        raise ToolError("no collision surfaces")
    # --- gaps: a boundary vertex near (but not on) another surface's boundary edge
    BV, BE = [], []                               # per mesh: (mesh k, uid, position) / (mesh k, a, b) of its boundary
    for k, s in enumerate(S):
        uid, bu, be = _boundary(s["m"], s["X"])
        s["uid"] = uid
        first = np.full(uid.max() + 1, -1, np.int64)
        first[uid[::-1]] = np.arange(len(uid))[::-1]
        P = s["X"][first]                         # position of each unique id
        BV.append((np.full(len(bu), k), bu, P[bu]))
        BE.append((np.full(len(be), k), P[be[:, 0]], P[be[:, 1]]))
    VK, VU, VP = (np.concatenate(x) for x in zip(*BV))
    EK, EA, EB = (np.concatenate(x) for x in zip(*BE))
    moves = {}                                    # (mesh k, uid) -> new world position
    gaps = []
    EI = None
    if len(VK) and len(EK):
        EI = EdgeIndex(EA, EB, EK)
        for i, hit in enumerate(EI.nearest(VP, gap, VK)):
            if hit is None or hit[0] < 0.002 or hit[0] > gap:
                continue                          # nothing near, touching, or too far to be a seam
            d, q, ko = hit
            if S[VK[i]]["pri"] < 2 and S[ko]["pri"] < 2:
                continue                          # a crack between grass / apron pieces: no wheel drops into it
            if (S[VK[i]]["pri"], -VK[i]) > (S[ko]["pri"], -ko):
                continue                          # the other side moves onto this one (its own vertex is checked too)
            moves[(int(VK[i]), int(VU[i]))] = q
            gaps.append({"p": _r3(VP[i]), "d": round(d, 3), "move": S[VK[i]]["nd"]["name"], "onto": S[ko]["nd"]["name"]})
    # --- overlaps
    racing = [s for s in S if s["pri"] == 2]
    over = []
    drops = {}                                    # mesh k -> {vertex index: new y}
    if racing:
        tris = np.concatenate([s["X"][np.asarray(s["m"].idx, np.int64).reshape(-1, 3)] for s in racing])
        grid = G.SurfaceGrid(tris, 6.0)
        lo = tris.reshape(-1, 3).min(0) - 1
        hi = tris.reshape(-1, 3).max(0) + 1
        for k, s in enumerate(S):
            if s["pri"] == 2:
                continue
            X = s["X"]
            inb = np.nonzero((X[:, 0] >= lo[0]) & (X[:, 0] <= hi[0]) & (X[:, 2] >= lo[2]) & (X[:, 2] <= hi[2]))[0]
            hs = grid.heights(X[inb])                                  # all at once: the same answers as height() one by one
            with np.errstate(invalid="ignore"):
                okv = (np.abs(X[inb, 1] - hs) < band) & (X[inb, 1] > hs - drop + 1e-4)
            hit = {int(v): float(h - drop) for v, h in zip(inb[okv], hs[okv])}
            if hit and EI is not None:
                vs = np.array(list(hit))
                on_seam = EI.nearest(X[vs], 0.002, np.full(len(vs), k))
                for v, e in zip(vs, on_seam):
                    if e is not None and e[0] < 0.002:
                        del hit[int(v)]           # on another surface's edge: a shared seam, it stays where it is
            if hit:
                drops[k] = hit
                over.append({"mesh": s["nd"]["name"], "vertices": len(hit), "p": _r3(X[next(iter(hit))])})
    rep = {"gaps": len(gaps), "gaps_5cm": sum(1 for g_ in gaps if g_["d"] >= 0.05), "overlap_meshes": len(over), "overlap_vertices": sum(len(d) for d in drops.values()),
           "gap_list": gaps[:200], "overlap_list": over[:200]}
    if not repair:
        return "Seam scan", [], rep
    ch = []
    touched = sorted({k for k, _ in moves} | set(drops))
    for k in touched:
        s = S[k]
        Xn = s["X"].copy()
        for (kk, u), p in moves.items():
            if kk == k:
                Xn[s["uid"] == u] = p
        for v, y in drops.get(k, {}).items():
            Xn[s["uid"] == s["uid"][v], 1] = y
        ref = DF.put_bent(pr, s["nd"], s["m"], s["M"], Xn)
        ch.append({"doc": "scene", "path": ["nodes", s["nd"]["id"], "mesh"], "old": s["nd"]["mesh"], "new": ref})
    rep["repaired_meshes"] = len(ch)
    return f"Repair seams ({len(gaps)} gaps closed, {rep['overlap_vertices']} overlapping vertices dropped)", ch, rep


TOOLS = {"terrain": terrain, "pit_from_line": pit_from_line, "pit_from_stalls": pit_from_stalls, "pit_where_free": pit_where_free, "extend_lane": extend_lane, "level_pit": level_pit, "auto_grid": auto_grid,
         "seam_scan": lambda pr, b: seams(pr, b, False), "seam_repair": lambda pr, b: seams(pr, b, True)}
