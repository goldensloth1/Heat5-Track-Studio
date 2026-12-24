"""Drawn barriers without collision made solid.

NR2003 never collides with its trackside objects (.3do), and some Assetto Corsa tracks draw a barrier without a wall: a car drives
through the tyre stacks, the jersey barriers and the grandstand (Fayetteville: 129 m of barrier 8 m from the line, the solid wall
4 m behind it). Only things that are barriers by their name, that stand on the ground, near the track, clear of the racing line and
the pit lane."""
import re

import numpy as np

YES = re.compile(r"barrier|tire|tyre|jersey|armco|guard_?rail|k_?rail|wall|concrete|hay_?bale|grandstand|bleacher|building|garage|fence|"
                 r"truck|trailer|hauler|bridge|overpass|pagoda|motor_?home|ambulance|school_?bus", re.I)
NO = re.compile(r"mark|track(?!mat)|skid|wire|cable|light|lamp|flag|sign|banner|billboard|tree|bush|shadow|crowd|people|person|crew|car\b|"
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


def blocks(P, ground, line, lane, stalls=(), log=print):
    """P: drawn triangles (n, 3, 3) of the barriers -> wall triangles (m, 3, 3)"""
    from scipy.ndimage import label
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
    S = points_on(P)
    S = S[clear(S)]
    if not len(S):
        return none
    gn = ground[kl.query(ground.mean(1)[:, [0, 2]])[0] < REACH + 10 + np.linalg.norm(ground - ground.mean(1, keepdims=True), axis=2).max(1)]
    g = Cover(gn)
    c = np.floor(S[:, [0, 2]] / CELL).astype(np.int64)
    o = c.min(0)
    grid = np.zeros(c.max(0) - o + 1, bool)
    grid[tuple((c - o).T)] = True
    lab = label(grid, np.ones((3, 3)))[0][tuple((c - o).T)]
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
