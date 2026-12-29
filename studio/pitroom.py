"""Where along pit road there is room for more pit stalls than the track has: on pavement, clear of walls, and on the same piece of pit
road as the track's own. Montreal (28 boxes): the 12 the studio added went on at both ends in turn, through a barrier and over the grass
at one end, while the pit road had room for 10 more at the other."""
import numpy as np

from .h5.stalls import HALF_L, HALF_W, HIGH, LOW, boxes_hit

GAP = 10                 # m of grass (or whatever a car can't stand on) the row may skip, a wall across it ends it


def spots(row, paved, walls):
    """row: (n, 3) places of a car about 1 m apart along pit road, on the ground; paved(points) -> bools; walls: (m, 3, 3) triangles
    -> ok (n,) a car stands there on pavement, touching no wall; cut (n - 1,) a wall runs across the row there"""
    row = np.asarray(row, np.float64)
    n = len(row)
    d = np.gradient(row, axis=0)
    d[:, 1] = 0
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    s = np.stack([-d[:, 2], 0 * d[:, 0], d[:, 0]], 1)
    ok = np.ones(n, bool)
    for a, b in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        ok &= np.asarray(paved(row + d * (HALF_L * a) + s * (HALF_W * 0.9 * b)), bool)
    road = ok.copy()
    cut = np.zeros(max(n - 1, 0), bool)
    T = np.asarray(walls, np.float64).reshape(-1, 3, 3)
    if len(T) and n > 1:
        q = T[:, :, [0, 2]]
        lo, hi = row[:, [0, 2]].min(0) - 4, row[:, [0, 2]].max(0) + 4
        T = T[(q.max(1) >= lo).all(1) & (q.min(1) <= hi).all(1)]
        t0, t1 = T.min(1), T.max(1)
        up = np.array([0.0, (LOW + HIGH) / 2, 0.0])
        for k in range(n):
            c = row[k] + up
            near = T[(t0[:, 0] <= c[0] + 4) & (t1[:, 0] >= c[0] - 4) & (t0[:, 2] <= c[2] + 4) & (t1[:, 2] >= c[2] - 4)]
            if not len(near):
                continue
            if boxes_hit(near, c, s[k], d[k], (HALF_W, (HIGH - LOW) / 2, HALF_L)).any():
                ok[k] = False
            if k < n - 1:                                            # across the middle of the car's way: the row is over there
                cut[k] = boxes_hit(near, (row[k] + row[k + 1]) / 2 + up, s[k], d[k], (0.5, (HIGH - LOW) / 2, 0.6)).any()
    return ok, cut, road


def stretch(ok, cut, a, b, gap=GAP):
    """The first and last index of the piece of the row round a .. b (the track's own stalls)"""
    n = len(ok)
    hi = last = b
    while hi + 1 < n and not cut[hi] and hi + 1 - last <= gap:
        hi += 1
        last = hi if ok[hi] else last
    lo = first = a
    while lo - 1 >= 0 and not cut[lo - 1] and first - (lo - 1) <= gap:
        lo -= 1
        first = lo if ok[lo] else first
    return first, last


LOOSE = ("GRASS", "SAND", "GRAVEL", "DIRT", "MUD", "WATER")


def of_project(pr):
    """-> (paved(points), wall triangles) of an open project, in the editor's frame; None without collision"""
    from .core import physics as PH
    g, view = PH.ground(pr)
    if not len(g.t):
        return None
    loose = {k: any(w in str(k).upper() for w in LOOSE) or str((view.d["surfaces"].get(k) or {}).get("zone") or "").upper() in ("GRASS", "SAND", "GRAVEL")
             for k in set(g.keys)}
    paved = lambda P: np.array([k is not None and not loose[k] for k, _ in g.at_many(P)], bool)
    W = [p[i] for o in view.d["objects"] if view.is_wall(o["physics"]) for p, i, _, _ in (view.object_world(o),) if len(i)]
    return paved, (np.concatenate(W) if W else np.zeros((0, 3, 3)))


def refill(pr, log=print, count=40):
    """After an import: the stalls the importer added are laid again where there is room for them. -> the new list, or None"""
    from . import geometry as G
    pit = pr.track.get("pit") or {}
    st = [s for s in pit.get("stalls") or [] if s.get("p")]
    own = [{k: v for k, v in s.items() if k != "added"} for s in st if not s.get("added")]
    if len(own) == len(st) or len(own) < 2 or len(pit.get("lane") or []) < 5:
        return None
    room = of_project(pr)
    new = G.fill_stalls(pit["lane"], own, count, pit.get("side"), room=room) if room else st
    if len(new) < 20 or [s["p"] for s in new] == [s["p"] for s in st]:
        return None
    log(f"pit stalls: the {sum(bool(s.get('added')) for s in new)} added ones laid on the paved part of pit road, clear of walls ({len(new)} in all)")
    return new
