"""Track tools beyond the road shape: terrain brush, pit lane from the racing line, pit levelling, automatic grid, and seam
(gap / overlap) scan + repair between surface meshes. Each returns (label, changes, report) for one operation; anything
that moves ground moves the meshes (= their collision) and the track data together."""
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


def _boundary(m, X):
    """Unique-position ids, boundary vertex ids and boundary edges (edges used by one triangle), all in unique ids."""
    q = np.round(X / 0.001).astype(np.int64)
    _, uid = np.unique(q, axis=0, return_inverse=True)
    uid = uid.ravel()
    T = uid[np.asarray(m.idx, np.int64).reshape(-1, 3)]
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    E = E[E[:, 0] != E[:, 1]]
    e, cnt = np.unique(E, axis=0, return_counts=True)
    be = e[cnt == 1]
    return uid, np.unique(be.ravel()), be


class EdgeIndex:
    """Boundary edges (a, b, owner mesh) sampled every 10 cm for lookup; distances are exact point-segment distances."""

    def __init__(self, EA, EB, EK):
        self.EA, self.EB, self.EK = EA, EB, EK
        L = np.linalg.norm(EB - EA, axis=1)
        ns = np.maximum(1, np.ceil(L / 0.1).astype(int))
        self.eid = np.repeat(np.arange(len(EA)), ns + 1)
        tt = np.concatenate([np.linspace(0, 1, n + 1) for n in ns])
        self.tree = cKDTree(EA[self.eid] + (EB[self.eid] - EA[self.eid]) * tt[:, None])

    def nearest(self, P, radius, not_k=None):
        """-> per point (distance, closest point, owner) or None, over edges not owned by not_k[i]."""
        out = []
        for i, cand in enumerate(self.tree.query_ball_point(P, radius + 0.06)):
            es = np.unique(self.eid[cand]) if cand else np.array([], int)
            if not_k is not None and len(es):
                es = es[self.EK[es] != not_k[i]]
            if not len(es):
                out.append(None)
                continue
            a_, ab = self.EA[es], self.EB[es] - self.EA[es]
            t = np.clip(((P[i] - a_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
            q = a_ + ab * t[:, None]
            d = np.linalg.norm(q - P[i], axis=1)
            j = int(np.argmin(d))
            out.append((float(d[j]), q[j], int(self.EK[es[j]])))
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
    BV, BE = [], []                               # (mesh k, uid, position) / (mesh k, a, b)
    for k, s in enumerate(S):
        uid, bu, be = _boundary(s["m"], s["X"])
        s["uid"] = uid
        first = np.full(uid.max() + 1, -1, np.int64)
        first[uid[::-1]] = np.arange(len(uid))[::-1]
        P = s["X"][first]                         # position of each unique id
        for u in bu:
            BV.append((k, int(u), P[u]))
        for u, v in be:
            BE.append((k, P[u], P[v]))
    moves = {}                                    # (mesh k, uid) -> new world position
    gaps = []
    EI = None
    if BV and BE:
        EI = EdgeIndex(np.array([e[1] for e in BE]), np.array([e[2] for e in BE]), np.array([e[0] for e in BE]))
        VP = np.array([v[2] for v in BV]); VK = np.array([v[0] for v in BV])
        for i, hit in enumerate(EI.nearest(VP, gap, VK)):
            if hit is None or hit[0] < 0.002 or hit[0] > gap:
                continue                          # nothing near, touching, or too far to be a seam
            d, q, ko = hit
            if S[VK[i]]["pri"] < 2 and S[ko]["pri"] < 2:
                continue                          # a crack between grass / apron pieces: no wheel drops into it
            if (S[VK[i]]["pri"], -VK[i]) > (S[ko]["pri"], -ko):
                continue                          # the other side moves onto this one (its own vertex is checked too)
            moves[(int(VK[i]), BV[i][1])] = q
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
            hit = {}
            for v in inb:
                h = grid.height(X[v, 0], X[v, 2], X[v, 1])
                if h is not None and abs(X[v, 1] - h) < band and X[v, 1] > h - drop + 1e-4:
                    hit[int(v)] = h - drop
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


TOOLS = {"terrain": terrain, "pit_from_line": pit_from_line, "level_pit": level_pit, "auto_grid": auto_grid,
         "seam_scan": lambda pr, b: seams(pr, b, False), "seam_repair": lambda pr, b: seams(pr, b, True)}
