"""Drawn barriers without collision made solid.

NR2003 never collides with its trackside objects (.3do), and some Assetto Corsa tracks draw a barrier without a wall: a car drives
through the tyre stacks, the jersey barriers and the grandstand (Fayetteville: 129 m of barrier 8 m from the line, the solid wall
4 m behind it). Only things that are barriers by their name, that stand on the ground, near the track, clear of the racing line and
the pit lane."""
import re

import numpy as np

YES = re.compile(r"barrier|tire|tyre|jersey|armco|guard_?rail|k_?rail|wall|concrete|hay_?ba|hay_?box|straw_?ba|grandstand|bleacher|building|garage|house|(?<![a-z])(?:shed|hut|cabin|barn|bldg)(?![a-z])|fence|"
                 r"truck|trailer|hauler|bridge|overpass|pagoda|motor_?home|ambulance|school_?bus|"
                 # other makers' languages: rails, walls, tyres and fences in German, French, Italian, Spanish, Portuguese, Dutch
                 r"leit_?planke|vangrail|glissiere|muret|\bmuro|barriera|barrera|barreira|guarda_?rail|guard_?raill|reifen|pneu|gomme|neumatico|"
                 r"mauer|zaun|recinzione|grillage|vallado|tribun[ae]", re.I)
NO = re.compile(r"mark|track(?!mat)|skid|wire|cable|light|lamp|flag|sign(?!_?house)|banner|billboard|tree|bush|shadow|crowd|people|person|crew|car\b|"
                r"smoke|cone|gate", re.I)
REACH, OFF_LINE, OFF_PIT, OFF_STALL = 45.0, 5.0, 3.5, 7.0   # m: how far from the line one counts; clear of the line, pit lane, stalls
TALL, CELL, SLIM, PIECE = 0.55, 0.5, 3.0, 4.0   # m: at least this tall; footprint cells; slim pieces become plain blocks; piece length


def is_barrier(name, material):
    t = f"{name} {str(material or '').split('::')[-1]}"
    return bool(YES.search(t)) and not NO.search(t)


def _hull(q):
    from scipy.spatial import ConvexHull, QhullError
    try:
        return q[ConvexHull(q).vertices]
    except (QhullError, ValueError):
        return None


def _width(h):
    """smallest width of a convex outline"""
    e = np.roll(h, -1, 0) - h
    n = np.c_[-e[:, 1], e[:, 0]] / np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]
    d = h @ n.T
    return float((d.max(0) - d.min(0)).min())


# --- barriers by what is drawn, whatever their name -------------------------------------------------------------------------------------
LEAST, LONG, SEE = 1.8, 12.0, (0.0, 1.0, 2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 15.0)     # m off the line; m of lap; the rays' stations
WAVE = 0.3           # m: the height of one fold of a guard rail
ALONG = 1.5                                                                             # m between two looks


def no_barrier(name, material):
    return bool(NO.search(f"{name} {str(material or '').split('::')[-1]}"))


def missing(P, W, ground, line, lane=(), stalls=(), log=print):
    """What stands along the track like a barrier (drawn from 35 to 70 cm over the ground, 12 m of lap or more), and a car would drive
    through it: a wall is put exactly there. Detroit 1988 has 1.4 km of guard rail 3 to 6 m from the line whose only collision stood
    metres behind it. P: drawn triangles, W: the walls so far -> wall triangles (m, 3, 3)"""
    from scipy.spatial import cKDTree
    from .common import left_of, tangents
    from .gamedata import resample
    from .reach import Walls
    from .seal import Cover
    none = np.zeros((0, 3, 3))
    if not len(P) or ground is None or len(line) < 4:
        return none
    R = resample(np.asarray(line, np.float64)[:, :3], ALONG)[0]
    n = len(R)
    k = cKDTree(R[:, [0, 2]])
    near = lambda X, r: X[k.query(X.mean(1)[:, [0, 2]])[0] < r + np.linalg.norm(X - X.mean(1, keepdims=True), axis=2).max(1)]
    P = near(P, SEE[-1])
    f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    # steeper than 60 degrees, as the collision takes ground: an earth bank of 45 degrees drawn with a shader that does not say
    # grass counted as a barrier, and a wall 1.3 m high stood in the slope cars can run up
    ny = np.abs(f[:, 1]) / np.maximum(np.linalg.norm(f, axis=1), 1e-12)
    # the corrugated steel of a guard rail is all faces of 45 degrees, a few cm high (Laguna Seca, Estoril)
    wavy = P[(ny < 0.5) | ((ny < 0.85) & (np.ptp(P[:, :, 1], axis=1) < WAVE))]
    P = P[ny < 0.5]
    G = near(ground, SEE[-1] + 2)
    if not len(wavy) or not len(G):
        return none
    if not len(P):
        P = np.array([[[1e6, 0, 0], [1e6, 1, 0], [1e6, 0, 1.0]]])                  # nothing upright: only rails to look for
    W = near(np.asarray(W, np.float64).reshape(-1, 3, 3), SEE[-1] + 2) if len(W) else none
    seen, have, rail = (Walls(x.reshape(-1, 3), np.arange(len(x) * 3).reshape(-1, 3)) for x in (P, W, wavy))
    g = Cover(G)
    side = left_of(tangents(R)) * [1.0, 0.0, 1.0]
    side /= np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None]
    kp = cKDTree(np.asarray(lane)[:, [0, 2]]) if len(lane) > 3 else None
    ks = cKDTree(np.asarray(stalls)[:, [0, 2]]) if len(stalls) else None
    out, metres = [], 0.0
    h0 = g.near(R, 2.0)
    for sg in (1.0, -1.0):
        Y = [np.where(np.isnan(h0), R[:, 1], h0)]
        for a in range(1, len(SEE)):                                     # over the ground as it lies; a step up is the top of something
            dx = SEE[a] - SEE[a - 1]
            q = R + side * sg * SEE[a]
            q[:, 1] = Y[-1]
            h = g.near(q, 0.7 * dx + 0.1)
            Y.append(np.where(np.isnan(h), Y[-1], h))

        def first(w, up):
            best = np.full(n, np.inf)
            for a in range(len(SEE) - 1):
                i = np.where(~np.isfinite(best))[0]
                if not len(i):
                    break
                A, B = (R[i] + side[i] * sg * SEE[b] for b in (a, a + 1))
                A[:, 1], B[:, 1] = Y[a][i] + up, Y[a + 1][i] + up
                D = B - A
                ln = np.linalg.norm(D, axis=1)
                r = w.first(A, D / ln[:, None], float(ln.max())) / ln
                best[i] = np.where(r <= 1, SEE[a] + r * (SEE[a + 1] - SEE[a]), np.inf)
            return best
        d = np.minimum(first(have, 0.35), first(have, 0.7))
        v1, v2 = first(seen, 0.35), first(seen, 0.7)
        v = np.maximum(v1, v2)
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(v) & (np.abs(v1 - v2) < 0.6)
            if len(wavy) != len(P) or P[0, 0, 0] == 1e6:                                       # straight up as a whole: a slope of 45 degrees is not
                w1, w2 = first(rail, 0.35), first(rail, 0.7)
                b = ~ok & np.isfinite(w1) & np.isfinite(w2) & (np.abs(w1 - w2) < 0.15)
                v, ok = np.where(b, np.maximum(w1, w2), v), ok | b
            go = ok & (d > v + 1.0) & (v >= LEAST)
        at = R + side * sg * np.where(np.isfinite(v), v, 0.0)[:, None]
        at[:, 1] = [np.interp(x, SEE, y) for x, y in zip(np.where(np.isfinite(v), v, 0.0), np.stack(Y, 1))]
        go &= k.query(at[:, [0, 2]])[0] > LEAST - 0.1                    # another part of the lap
        for t, m in ((kp, OFF_PIT), (ks, OFF_STALL)):
            if t is not None:
                go &= t.query(at[:, [0, 2]])[0] > m
        if go.all():
            starts = [0]
        else:
            starts = np.where(go & ~np.roll(go, 1))[0]
        done = np.zeros(n, bool)
        for i in starts:
            run = [int(i)]
            while len(run) < n:
                j = next((run[-1] + x for x in (1, 2, 3) if go[(run[-1] + x) % n]
                          and np.linalg.norm(at[(run[-1] + x) % n] - at[run[-1] % n]) < 2.0 * ALONG * x), None)   # a post, a joint
                if j is None or j >= i + n:
                    break
                run.append(j)
            if (run[-1] - run[0]) * ALONG < LONG:
                continue
            # only as far as what is already written: a run that starts late in the lap, passes the start line and a post gap behind it
            # ends where the first run ended. It was taken for a double of that one and left out whole (318 m of rail without a wall)
            c = np.where(done[np.array(run[1:]) % n])[0]
            run = run[:int(c[0]) + 2] if len(c) else run
            if len(run) < 2 or done[run[0] % n]:
                continue
            done[np.array(run) % n] = True
            q = at[np.array(run) % n]
            a, b = q[:-1] - [0, 0.2, 0], q[1:] - [0, 0.2, 0]
            up = np.array([0, 1.3, 0])
            out.append(((sg, run[-1] % n), np.concatenate([np.stack([a, b, b + up], 1), np.stack([a, b + up, a + up], 1)])))
            metres += float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
    if not out:
        return none
    log(f"  walls: {metres:.0f} m of drawn barrier by the track could be driven through: made solid")
    return np.concatenate([x for _, x in out])


def groups(c):
    """cells (n, 2 whole numbers), many of them the same -> for each the number (from 1) of the group of cells it touches, corners counted.
    What scipy.ndimage.label gives on a grid of the cells, without the grid: that took 20 bytes for every 0.5 m cell of the track's
    bounding box, 6.8 GB on a 20 x 17 km hill climb for a few thousand cells with a barrier in them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    c = np.asarray(c, np.int64).reshape(-1, 2)
    if not len(c):
        return np.zeros(0, np.int64)
    c = c - c.min(0) + 1
    w = int(c[:, 1].max()) + 3
    u, inv = np.unique(c[:, 0] * w + c[:, 1], return_inverse=True)
    a, b = [], []
    for d in (w, 1, w + 1, w - 1):
        k = np.searchsorted(u, u + d)
        ok = (k < len(u)) & (u[np.minimum(k, len(u) - 1)] == u + d)
        a.append(np.where(ok)[0])
        b.append(k[ok])
    a, b = np.concatenate(a), np.concatenate(b)
    lab = connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(len(u), len(u))), directed=False)[1]
    return lab[inv.reshape(-1)] + 1


def blocks(P, ground, line, lane, stalls=(), log=print):
    """P: drawn triangles (n, 3, 3) of the barriers -> wall triangles (m, 3, 3)"""
    from scipy.spatial import cKDTree
    from .seal import Cover
    from .walls import _split, points_on
    none = np.zeros((0, 3, 3))
    if not len(P) or ground is None or len(line) < 4:
        return none
    kl = cKDTree(np.asarray(line)[:, [0, 2]])
    r = np.linalg.norm(P - P.mean(1, keepdims=True), axis=2).max(1)
    P = P[kl.query(P.mean(1)[:, [0, 2]])[0] < REACH + r]
    u = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    P = P[np.abs(u[:, 1]) < 0.75 * np.linalg.norm(u, axis=1)]                             # upright faces: no floors, roofs, bridge decks
    if not len(P):
        return none
    kp = cKDTree(np.asarray(lane)[:, [0, 2]]) if len(lane) > 3 else None
    ks = cKDTree(np.asarray(stalls)[:, [0, 2]]) if len(stalls) else None

    def clear(x):
        q = x[:, [0, 2]]
        d = kl.query(q)[0]
        k = (d < REACH + 5) & (d > OFF_LINE)
        for t, m in ((kp, OFF_PIT), (ks, OFF_STALL)):
            if t is not None:
                k &= t.query(q)[0] > m
        return k
    S = points_on(P, keep=clear)
    if not len(S):
        return none
    gn = ground[kl.query(ground.mean(1)[:, [0, 2]])[0] < REACH + 10 + np.linalg.norm(ground - ground.mean(1, keepdims=True), axis=2).max(1)]
    g = Cover(gn)
    lab = groups(np.floor(S[:, [0, 2]] / CELL).astype(np.int64))
    # in short pieces: a long barrier follows its bends and the slope of the ground (one outline around a whole curved barrier cut
    # its corners off as an invisible wall beside the road; a long fence on a hill hung in the air / was sunk by its middle's height)
    tile = np.floor(S[:, [0, 2]] / PIECE).astype(np.int64)
    key = np.unique(np.c_[lab, tile], axis=0, return_inverse=True)[1].reshape(-1)
    whole = _split(P, 3.0)[0]
    whole = whole[clear(whole.mean(1))]
    u = np.cross(whole[:, 1] - whole[:, 0], whole[:, 2] - whole[:, 0])
    whole = whole[np.abs(u[:, 1]) < 0.5 * np.linalg.norm(u, axis=1)]
    kw = cKDTree(whole.mean(1)[:, [0, 2]]) if len(whole) else None
    used = np.zeros(len(whole), bool)
    out, done = [], set()
    order = np.argsort(key, kind="stable")
    parts = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
    foot = np.array([[S[x, 0].mean(), S[x, 1].min(), S[x, 2].mean()] for x in parts])
    under = g.near(foot, 4.0)
    for part, y in zip(parts, under):
        s = S[part]
        lo, hi = float(s[:, 1].min()), float(s[:, 1].max())
        if hi - lo < TALL or not y == y or lo > y + 0.6 or hi < y + TALL:                # low / hangs in the air / sunk
            continue
        s = s[s[:, 1] < y + 2.5]                                                         # not the deck above a bridge's posts
        hi = min(hi, float(s[:, 1].max()) + 0.3)
        if float(np.ptp(s[:, 1])) < TALL:                                                # a flat floor below a deck
            continue
        h = _hull(s[:, [0, 2]]) if len(s) > 2 else None
        ring = None
        if h is not None and _width(h) < SLIM:
            e = np.roll(h, -1, 0)
            ring = (h[:, None] + (e - h)[:, None] * np.linspace(0, 1, 9)[None, :, None]).reshape(-1, 2)
            if not clear(np.c_[ring[:, 0], np.zeros(len(ring)), ring[:, 1]]).all():
                ring = None
            # every side of the outline has the drawn thing next to it
            elif (cKDTree(s[:, [0, 2]]).query(ring)[0] > 0.8).any():
                ring = None
        if ring is not None:
            a = np.c_[h[:, 0], np.full(len(h), lo - 0.2), h[:, 1]]
            b = np.c_[h[:, 0], np.full(len(h), max(hi, y + 1.0)), h[:, 1]]
            a2, b2 = np.roll(a, -1, 0), np.roll(b, -1, 0)
            out += [np.stack([a, a2, b2], 1), np.stack([a, b2, b], 1)]
        elif kw is not None:                                                             # large or bent: its own upright faces
            k = np.unique(np.concatenate([np.asarray(x, int) for x in kw.query_ball_point(s[:, [0, 2]], 1.0)]))
            k = k[~used[k]] if len(k) else k
            k = k[whole[k][:, :, 1].min(1) < y + 1.0] if len(k) else k
            if not len(k):
                continue
            used[k] = True
            out.append(whole[k])
        done.add(int(lab[part[0]]))
    n = len(done)
    if not n:
        return none
    log(f"  walls: {n} drawn barriers / stands near the track had no collision: made solid")
    return np.concatenate(out)
