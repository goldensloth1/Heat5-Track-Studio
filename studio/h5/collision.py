"""Project physics surfaces -> Heat 5 collision sets (Heat 5 frame) in <project>/build/h5/collision.npz.

Sets: road (racing surface), berm (kerbs), apron (apron, pit road, pit stalls, paved run-off), grass, sand (sand / gravel), wall
(layer 11), plane (catch plane under the lowest road). Each set later goes on one of the base's MeshColliders with the base's
physic material of that name (Track / Berm / Apron / Grass / Sand PhysicMaterial; builder.py falls back where a base lacks one).
Rules from the hand-made ports:
- ground triangles face up (St. Pete), steep ground triangles (|n.y| < 0.5: banks, high ledges) go to the wall set,
  the sides of kerbs a wheel climbs do not (walls.high_steps);
- wall triangles are written double-sided (source walls facing away from the track collide too), without flat tops (walls.py);
- where a source has visual terrain but no physics under it (AC tracks: hills, verges), the visual ground within 60 m of the racing line
  becomes grass 5 cm lower (Laguna Seca: two reachable strips had no ground);
- world y offset: Heat 5's terrain ray starts at y = 100 and reaches 200 m, so the roads must sit well inside (y_off below). A track that
  climbs more than that (TALL) gets its lowest road at y = 5 and its own start of the ray (slot.txt ground_top, the TrackAI plugin).
"""
import json
import os

import numpy as np

from .common import Ground, to_h5

GROUND_SETS = ("road", "berm", "apron", "grass", "sand")


def classify(surf):
    """project surface entry -> collision set"""
    if not surf:
        return None
    if surf.get("wall"):
        return "wall"
    mat, zone = surf.get("material", ""), surf.get("zone", "")
    if mat.startswith("RUMBLE"):
        return "berm"
    if mat.startswith("GRASS") or mat in ("ASTROTURF", "DIRT", "GRASSCRETE"):
        return "grass"
    if mat in ("SAND", "GRAVEL"):
        return "sand"
    if zone == "RACING":
        return "road"
    return "apron"


def _leaves(pr, o):
    """drawn with a tree or grass shader: no barrier a driver would see"""
    m = (pr.d["meshes"].get(o.get("mesh")) or {}).get("material") if isinstance(pr.d.get("meshes"), dict) else None
    sh = str(((pr.d.get("materials") or {}).get(m) or {}).get("shader") or "").lower()
    return "tree" in sh or "grass" in sh


STRAY_DY = 40.0      # drivable physics this far below / above the whole racing line is a leftover (Long Beach: a road 585 m underground);
                     # anything inside that height band stays, however far away (Brands' GP loop around the Indy layout)


def _line_tree(pr):
    L = np.asarray(pr.d["line"].get("points") or [], np.float64)
    if len(L) < 3:
        return None
    return float(L[:, 1].min()), float(L[:, 1].max())


def stray_mask(P, band):
    """P: (n, 3, 3) triangles in the project frame -> True where a triangle lies outside the racing line's height band +- 40 m."""
    if band is None or not len(P):
        return np.zeros(len(P), bool)
    c = P.mean(1)[:, 1]
    return (c < band[0] - STRAY_DY) | (c > band[1] + STRAY_DY)


TALL = 190.0             # m of climb the game's own ray has room for


def y_offset(ys):
    """Metres added to every height: 0 when the drivable surfaces already sit in -60..60 m, else their height range is centred in the
    terrain ray's window (y -100..100; Bathurst's 174 m of climb fits)."""
    if not len(ys):
        return 0.0
    lo, hi = float(np.min(ys)), float(np.max(ys))
    if lo > -60 and hi < 60:
        return 0.0
    if hi - lo > TALL:
        # all of it over 0: the chase camera's own ray is only its height + 10 m long, and the game's fog thickens below a height of its own
        return float(np.round(5.0 - lo, 1))
    return float(-np.round((lo + hi) / 2, 1))


def _normals(P):
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def _up(P):
    n = _normals(P)
    flip = n[:, 1] < 0
    P = P.copy()
    P[flip] = P[flip][:, [0, 2, 1]]
    return P


def _weld(P):
    V = P.reshape(-1, 3)
    if not len(V):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32)
    u, inv = np.unique(np.round(V, 3), axis=0, return_inverse=True)
    T = inv.reshape(-1, 3)
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    return u.astype(np.float32), T.astype(np.int32)


def face_up(V, T):
    """Ground triangles after their corners were moved (rounded to the mm by _weld, clustered by shrink_grass): slivers that
    collapsed to a line or stand upright now are left out, those that tipped over are turned back up. Kerbs modelled in thin strips
    lose enough of them that way to fail the build's own check ("ground collider ... only 94% facing up", a user's track on the
    Charlotte Roval, 1.0.4)."""
    if not len(T):
        return V, T
    P = np.asarray(V, np.float32).astype(np.float64)[T]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ln = np.linalg.norm(n, axis=1)
    keep = (ln > 1e-8) & (np.abs(n[:, 1]) > 0.02 * ln)
    T = np.where((n[:, 1] < 0)[:, None], T[:, [0, 2, 1]], T)[keep]
    used, inv = np.unique(T, return_inverse=True)
    return V[used], inv.reshape(-1, 3).astype(np.int32)


def build(pr, out_dir, log=print):
    from scipy.spatial import cKDTree
    band = _line_tree(pr)
    from . import solid
    pieces, stray, drawn, bars, stands, floors = [], {}, [], [], [], []
    # settings.terrain_fill = False: the source's physics covers every reachable place (rFactor 2 / NASCAR 21 GMTs), no visual fill
    fill = pr.d.get("settings", {}).get("terrain_fill", True) is not False
    for o in pr.d["objects"]:
        if o.get("deleted"):
            continue
        cls = classify(pr.d["surfaces"].get(o["physics"])) if o.get("physics") else None
        if cls is None and not o.get("render", True):
            continue
        p, idx, _, _ = pr.object_world(o)
        if not len(idx):
            continue
        P = p[idx]
        if o.get("render", True) and not _leaves(pr, o):
            drawn.append(P)
            mat = (pr.d["meshes"].get(o["mesh"]) or {}).get("material")
            if cls is None and solid.is_barrier(o.get("name"), mat):
                bars.append(P)
            if ((pr.d.get("materials") or {}).get(mat) or {}).get("alpha") != "blend":
                floors.append(P)
                if not solid.no_barrier(o.get("name"), mat):
                    stands.append(P)
        if cls is None and not fill:
            continue
        if cls is not None:
            far = stray_mask(P, band)
            if far.any():
                stray[o.get("name") or o["id"]] = int(far.sum())
                P = P[~far]
                if not len(P):
                    continue
        pieces.append((cls, P))
    if stray:
        log(f"  ignored {sum(stray.values())} collision triangles more than {STRAY_DY:.0f} m below / above the racing line (leftovers): "
            + ", ".join(f"{k} ({v})" for k, v in sorted(stray.items(), key=lambda x: -x[1])[:6]))
    ys = np.concatenate([P[..., 1].ravel() for c, P in pieces if c in ("road", "apron", "berm")] or [np.zeros(0)])
    y_off = y_offset(ys)
    tall = len(ys) > 0 and float(np.ptp(ys)) > TALL
    if tall:
        log(f"  the road climbs {np.ptp(ys):.0f} m, more than Heat 5 looks for the ground in (y -100..100): the TrackAI plugin starts higher here")
    sets = {k: [] for k in GROUND_SETS + ("wall",)}
    vis, sides = [], []
    for cls, P in pieces:
        P = to_h5(P, y_off)
        if cls is None:
            vis.append(P)
            continue
        if cls == "wall":
            sets["wall"].append(P)
            continue
        steep = np.abs(_normals(P)[:, 1]) < 0.5
        sets[cls].append(_up(P[~steep]))
        if steep.any():
            sides.append(P[steep])
    # visual terrain where the source has no physics (within 60 m of the racing line)
    line = to_h5(np.asarray(pr.d["line"]["points"] or [[0, 0, 0]], np.float64), y_off)
    phys = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
    n_fill = 0
    if vis and phys and len(line) > 3:
        allp = np.concatenate(phys)
        from .seal import Cover
        g = Cover(allp)
        tree = cKDTree(line[:, [0, 2]])
        cand = []
        for P in vis:
            n = _normals(P)
            flat = np.abs(n[:, 1]) > 0.8
            if not flat.any():
                continue
            P = P[flat]
            # one sheet of infield can be a kilometre wide: its middle says nothing about the hole beside the road (Indianapolis)
            big = np.linalg.norm(P - np.roll(P, -1, axis=1), axis=2).max(1) > 12.0
            if big.any():
                P = np.concatenate([P[~big], _near_pieces(P[big], tree, 60.0)])
            c = P.mean(1)
            d, j = tree.query(c[:, [0, 2]])
            dy = c[:, 1] - line[j, 1]
            P = P[(d < 60.0) & (dy < 2.0) & (dy > -15.0)]       # roofs / canopies above the road level never become ground
            if len(P):
                cand.append(P)
        if cand:
            C = np.concatenate(cand)
            keep = np.isnan(g.near(C.mean(1), 3.0))
            C = _up(C[keep]) - np.array([0, 0.05, 0])
            if len(C):
                sets["grass"].append(C)
                n_fill = len(C)
    if floors:
        from . import seal
        lane = ((pr.d.get("pit") or {}).get("lane")) or []
        more = seal.patches({k: np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]}, to_h5(np.concatenate(floors), y_off), line,
                            to_h5(np.asarray(lane, np.float64), y_off) if len(lane) > 3 else [], log)
        for k, P in more.items():
            sets[k].append(_up(P))
    # nothing may hang over the drivable road: Heat 5 finds the ground with a ray straight down from y = 100, so a bridge deck,
    # gantry or banner with collision over the road becomes the "ground" and throws the car up / over; wall pieces hanging above
    # car height flip cars that touch them (Kentucky 0.1.3). Roads over roads (crossovers) are kept and reported (multi-level).
    from . import walls
    lane = ((pr.d.get("pit") or {}).get("lane")) or []
    lane_ = to_h5(np.asarray(lane, np.float64)[:, :3], y_off) if len(lane) > 3 else np.zeros((0, 3))
    walls.prop_tops(sets, GROUND_SETS, np.concatenate([line[:, :3], lane_]), log)
    if sides:
        ground = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
        high = walls.high_steps(np.concatenate(sides), np.concatenate(ground) if ground else None, log)
        if len(high):
            sets["wall"].append(high)
    levels = [] if (pr.d.get("settings") or {}).get("bridge") != "open" else None      # "open" = the gap of 1.0.13 and before
    _clear_overhead(pr, sets, y_off, log, levels)
    add = np.zeros((0, 3, 3))
    if bars:
        lane, stalls = (((pr.d.get("pit") or {}).get(k)) or [] for k in ("lane", "stalls"))
        have = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
        add = solid.blocks(to_h5(np.concatenate(bars), y_off), np.concatenate(have) if have else None, line,
                           to_h5(np.asarray(lane, np.float64), y_off) if len(lane) > 3 else [],
                           to_h5(np.asarray([q["p"] for q in stalls], np.float64), y_off) if stalls else [], log)
    find_missing = bool(stands and (pr.d["line"].get("points") or []))
    if sets["wall"] or len(add) or find_missing:
        from . import walls
        ground = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
        ground = np.concatenate(ground) if ground else None
        lane = ((pr.d.get("pit") or {}).get("lane")) or []
        ways = np.concatenate([line, to_h5(np.asarray(lane, np.float64), y_off)]) if len(lane) > 3 else line
        W = np.concatenate(sets["wall"]) if sets["wall"] else np.zeros((0, 3, 3))
        if len(W):
            W = walls.not_loose(walls.buried(walls.no_tufts(W, ground, log), ground, line, log), line, log)
            if len(lane_):
                W = walls.not_loose(W, lane_, log, walls.PROP_NEAR)
                W = walls.not_loose(W, walls.way_out(lane_, line), log, walls.OUT_NEAR)
            W = walls.unseen(W, to_h5(np.concatenate(drawn), y_off) if drawn else [], ground, ways, log)
        if find_missing:
            # after the invisible walls are out: one of those 1.5 m in front of a drawn rail made the rail count as solid here, then it
            # was taken out as not drawn, and the rail had no collision at all
            stalls = ((pr.d.get("pit") or {}).get("stalls")) or []
            more = solid.missing(to_h5(np.concatenate(stands), y_off), np.concatenate([W, add]), ground, line,
                                 to_h5(np.asarray(lane, np.float64), y_off) if len(lane) > 3 else [],
                                 to_h5(np.asarray([q["p"] for q in stalls], np.float64), y_off) if stalls else [], log)
            add = np.concatenate([add, more])
        if len(add):
            W = np.concatenate([W, walls.not_loose(add, line, log)])
        sets["wall"] = [walls.clean(walls.joints(W, ways, log), log)]           # both sides, no flat tops, no ends inside a wall
        if len(lane) > 3:
            sets["wall"] = [walls.open_lane(sets["wall"][0], to_h5(np.asarray(lane, np.float64), y_off), log)]
            sets["wall"] = [walls.widen_necks(sets["wall"][0], to_h5(np.asarray(lane, np.float64), y_off), log)]
        pit = pr.d.get("pit") or (pr.d.get("track") or {}).get("pit") or {}
        if len(pit.get("lane") or []) > 3 and len(pit.get("stalls") or []) > 3:
            sets["wall"] = [walls.open_pit_counter(sets["wall"][0], to_h5(np.asarray(pit["lane"], np.float64), y_off),
                                                   to_h5(np.asarray([s["p"] for s in pit["stalls"]], np.float64), y_off), log)]
    if sets["wall"]:
        from . import slots
        lane = ((pr.d.get("pit") or {}).get("lane")) or []
        W = np.concatenate(sets["wall"])
        sets["wall"].append(slots.faces(W, line, log))
        if len(lane) > 3:
            sets["wall"].append(slots.faces(np.concatenate(sets["wall"]), to_h5(np.asarray(lane, np.float64)[:, :3], y_off), log, closed=False))
    from . import seal
    have = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
    lane = ((pr.d.get("pit") or {}).get("lane")) or []
    ways = np.concatenate([line, to_h5(np.asarray(lane, np.float64), y_off)]) if len(lane) > 3 else line
    if have:
        sets["apron"].append(seal.strips(np.concatenate(have), ways, log))
        sets["grass"].append(seal.strips(np.concatenate(have + [sets["apron"][-1]]), ways, log, slit=True))
        sets["grass"].append(seal.strips(np.concatenate(have + [sets["apron"][-1], sets["grass"][-1]]), ways, log, ledge=True))
    out = {}
    for k, lst in sets.items():
        P = np.concatenate([x for x in lst if len(x)]) if any(len(x) for x in lst) else np.zeros((0, 3, 3))
        out[k + "_v"], out[k + "_t"] = _weld(P) if k == "wall" else face_up(*_weld(P))
        log(f"  collision {k}: {len(out[k + '_v'])} verts, {len(out[k + '_t'])} tris")
    slim(out, ways, log)
    if not len(out["road_t"]):
        raise RuntimeError("no racing-surface collision: give the road meshes the 'Racing surface' type (Surfaces step)")
    ground_y = np.concatenate([out[k + "_v"][:, 1] for k in ("road", "apron") if len(out[k + "_v"])])
    if not tall and (ground_y.max() > 95 or ground_y.min() < -95):
        raise RuntimeError(f"the drivable surfaces span {ground_y.min():.0f}..{ground_y.max():.0f} m: more than Heat 5's terrain ray "
                           f"reaches (y -100..100)")
    ymin = max(float(ground_y.min()) - 15.0, -98.0)
    allv = np.concatenate([out[k + "_v"] for k in GROUND_SETS if len(out[k + "_v"])])
    lo, hi = allv[:, [0, 2]].min(0) - 300, allv[:, [0, 2]].max(0) + 300
    out["plane_v"] = np.array([[lo[0], ymin, lo[1]], [hi[0], ymin, lo[1]], [hi[0], ymin, hi[1]], [lo[0], ymin, hi[1]]], np.float32)
    out["plane_t"] = np.array([[0, 2, 1], [0, 3, 2]], np.int32)
    if _normals(out["plane_v"][out["plane_t"]])[0, 1] < 0:
        out["plane_t"] = out["plane_t"][:, [0, 2, 1]]
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "collision.npz"), **out)
    meta = dict(y_off=y_off, terrain_fill_tris=int(n_fill), catch_plane_y=round(ymin, 2), stray=stray, levels=levels or [], **({"ground_top": float(np.ceil(allv[:, 1].max() + 10.0))} if tall else {}))
    json.dump(meta, open(os.path.join(out_dir, "collision.json"), "w"), indent=1)
    log(f"  y offset {y_off:+.1f} m, visual-terrain grass {n_fill} tris, catch plane y {ymin:.1f}")
    return meta


SLIM_LONG = 640000                                        # as much as the roomiest base takes besides its grass
SLIM_FROM, SLIM_NEAR, SLIM_WALL = 480000, 18.0, 60.0      # verts of road + walls; m from the racing line / pit lane


WALL_HIGH = 3.0          # m of a wall over its own foot that a car can meet


def low_walls(V, T, ground, high=WALL_HIGH, deep=1.0):
    """Which wall triangles a car can meet: not the ones that start more than `high` m over the ground, nor the ones that end more than
    `deep` m under it. The ground is taken at the wall and up to 2.5 m to either side of it, the highest of it for "over" and the lowest
    for "under": a wall at the foot of a bank stays whole. Where there is no ground at all, a wall keeps the lowest `high` m over the
    foot of its own piece at that place (2 m cells). Assetto Corsa's invisible walls are often 7 m high in 1 m rows, and Le Mans' reach
    77 m into the ground: six of ten of its wall triangles were under it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from . import seal
    P = V[T].astype(np.float64)
    low, top = P[:, :, 1].min(1), P[:, :, 1].max(1)
    hi, lo = np.full(len(T), -np.inf), np.full(len(T), np.inf)
    if len(ground):
        cover = seal.Cover(np.asarray(ground, np.float64))
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        n[:, 1] = 0
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        c = P.mean(1)
        c[:, 1] = (low + top) / 2
        for o in (0.0, 1.0, -1.0, 2.5, -2.5):
            g = cover.near(c + n * o, 1e5)                 # the ground nearest to the triangle's own height there
            hi, lo = np.where(np.isnan(g), hi, np.maximum(hi, g)), np.where(np.isnan(g), lo, np.minimum(lo, g))
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]]])
    piece = connected_components(coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)[1]
    _, at = np.unique(np.c_[piece, np.floor(V[:, [0, 2]] / 2.0).astype(np.int64)], axis=0, return_inverse=True)
    at = at.ravel()
    foot = np.full(at.max() + 1, np.inf)
    np.minimum.at(foot, at, V[:, 1])
    return np.where(np.isfinite(lo), (low <= hi + high) & (top >= lo - deep), low <= foot[at[T]].min(1) + high)


def _axis(at, d, n, off):
    """Per vertex: the one direction its vectors d (rows of `at`) share, whichever way they point -> (unit axis, they do share one)"""
    M = np.zeros((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            M[:, i, j] = M[:, j, i] = np.bincount(at, d[:, i] * d[:, j], n)
    w, E = np.linalg.eigh(M)
    e = E[:, :, 2]
    e *= np.where(np.take_along_axis(e, np.abs(e).argmax(1)[:, None], 1) < 0, -1.0, 1.0)
    return e, w[:, 2] > np.cos(off) ** 2 * np.maximum(w.sum(1), 1e-12)


def planes(V, T, cell):
    """For vertices flat() names: three whole numbers of the plane their triangles lie in (its slope, and its height at the middle of the
    vertex's own cell). Two vertices of one cell with the same numbers lie in one plane and can be joined; without them the level and the
    banked side of a crease in one cell were averaged, 28 cm off beside the racing line."""
    W = V.astype(np.float64)
    n = np.cross(W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]])
    n *= np.where(n[:, 1:2] < 0, -1.0, 1.0)
    N = np.stack([np.bincount(T.ravel(), np.repeat(n[:, a], 3), len(V)) for a in range(3)], 1)
    sx, sz = N[:, 0] / np.maximum(N[:, 1], 1e-9), N[:, 2] / np.maximum(N[:, 1], 1e-9)
    c = (np.floor(W / cell) + 0.5) * cell
    h = W[:, 1] + sx * (W[:, 0] - c[:, 0]) + sz * (W[:, 2] - c[:, 2])
    return np.stack([np.round(sx * 128), np.round(sz * 128), np.round(h / 0.02)], 1).astype(np.int64)


def thin_edges(V, T, size):
    """Vertices on an edge of the surface with a triangle narrower than `size` at them: a kerb 30 cm wide, the strip that closes a crack,
    a low block. On a grid of that size both edges of such a strip fell into one row of cells and the strip was gone."""
    U = T[np.unique(np.sort(T, 1), axis=0, return_index=True)[1]]
    P = V.astype(np.float64)[U]
    long_ = np.linalg.norm(P - np.roll(P, -1, 1), axis=2).max(1)
    thin = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / np.maximum(long_, 1e-9) < size
    e = np.sort(np.concatenate([U[:, [0, 1]], U[:, [1, 2]], U[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    on, out = np.zeros(len(V), bool), np.zeros(len(V), bool)
    on[u[cnt == 1].ravel()] = True
    out[U[thin].ravel()] = True
    return on & out


def pieces(V, T, weld=0.02):
    """For each vertex the number of the connected piece of the mesh it is in; vertices at one place (2 cm) count as one. Two walls in
    one line with an opening between them are two pieces: their ends are never joined across it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    w = np.unique(np.round(V.astype(np.float64) / weld).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    a, b = w[T].ravel(), w[T[:, [1, 2, 0]]].ravel()
    n = int(w.max()) + 1 if len(w) else 0
    return connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)[1][w]


def flat_wall(V, T, off=0.035, block=8.0):
    """As flat(), for walls (upright, every triangle there twice, once each way round) -> (which vertices, 10 whole numbers per vertex:
    its plane, and for one on a straight edge of the wall that edge's line). Vertices with the same numbers can be joined and the wall
    stays where it is, as high and as long: two walls a hand apart, the two faces of one, or its top and its foot never share them. Most
    walls are two rows of triangles, so most of their vertices are on an edge."""
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]
    W = V.astype(np.float64)
    U = T[np.unique(np.sort(T, 1), axis=0, return_index=True)[1]]
    e, ok = _axis(U.ravel(), np.repeat(unit(np.cross(W[U[:, 1]] - W[U[:, 0]], W[U[:, 2]] - W[U[:, 0]])), 3, 0), len(V), off)
    key = np.zeros((len(V), 10), np.int64)
    # directions on a 1/128 grid and places from the corner of the vertex's own block: taken from the map's origin, a hair's
    # difference in direction is metres at 1500 m, and no two vertices of one wall got the same numbers. block = the cell vertices are
    # joined in: with 8 m blocks and 3.5 m cells, two vertices of one cell either side of a block border measured from different
    # corners, and the two faces of a wall 31 cm thick, 2 degrees off the axis, shared numbers there (a 20 cm notch in the wall)
    near = W - np.floor(W / block) * block
    grid = lambda v: (np.round(v * 128), unit(np.round(v * 128)))
    key[:, :3], eq = grid(e)
    key[:, 3] = np.round(np.einsum("ij,ij->i", eq, near) / 0.05)
    edge = np.sort(np.concatenate([U[:, [0, 1]], U[:, [1, 2]], U[:, [2, 0]]]), 1)
    u, cnt = np.unique(edge, axis=0, return_counts=True)
    u = u[cnt == 1]
    if len(u):
        at = u.ravel()
        d, straight = _axis(at, np.repeat(unit(W[u[:, 1]] - W[u[:, 0]]), 2, 0), len(V), off)
        on = np.bincount(at, minlength=len(V))
        ok &= (on == 0) | ((on == 2) & straight)
        b = on == 2
        key[b, 4:7], dq = grid(d[b])
        key[b, 7:] = np.round((near[b] - dq * np.einsum("ij,ij->i", near[b], dq)[:, None]) / 0.05)
        key[b, 4] += 1000                                                     # never the same as a vertex inside the wall
    return ok, key


def flat(V, T, off=0.035):
    """Vertices with only level company: every triangle at them lies within `off` (rad, 2 deg) of the same plane, and none is on an edge
    of the surface"""
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]).astype(np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    n *= np.where(n[:, 1:2] < 0, -1.0, 1.0)
    at, own = T.ravel(), np.repeat(np.arange(len(T)), 3)
    N = np.stack([np.bincount(at, n[own, a], len(V)) for a in range(3)], 1)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    worst = np.ones(len(V))
    np.minimum.at(worst, at, np.einsum("ij,ij->i", n[own], N[at]))
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    ok = worst > np.cos(off)
    ok[u[cnt == 1].ravel()] = False
    return ok


def slim(out, ways, log=print, most=SLIM_FROM):
    """Very detailed road and wall meshes made lighter away from the track, so that they fit a base track (Coronado: 670,000 + 390,000
    vertices, 21 colliders; the roomiest base has 13). Nothing within SLIM_NEAR of the racing line or the pit lane changes; walls
    further than SLIM_WALL away go; the ground between is joined over growing cells."""
    from scipy.spatial import cKDTree
    drive = ("road", "berm", "apron")
    total = lambda: sum(len(out[k + "_v"]) for k in drive + ("wall",))
    n0 = total()
    if n0 <= most or len(ways) < 4:
        return
    tree = cKDTree(np.asarray(ways)[:, [0, 2]])

    def put(k, V, T):
        used, T = np.unique(T, return_inverse=True)
        out[k + "_v"], out[k + "_t"] = V[used].astype(np.float32), T.reshape(-1, 3).astype(np.int32)
    V, T = out["wall_v"], out["wall_t"]
    if len(T):
        P = V[T]
        r = np.linalg.norm(P - P.mean(1, keepdims=True), axis=2).max(1)
        put("wall", V, T[tree.query(P.mean(1)[:, [0, 2]])[0] < SLIM_WALL + r])
    src = {k: (out[k + "_v"], out[k + "_t"]) for k in drive + ("wall",)}
    cell = fine = level = 0.0
    long_, level_at, plane_at, piece_at = False, {}, {}, None
    # then, for a very long and very detailed track only (Le Mans: 1.2 million): what lies in one plane (level road, the inside of a
    # 7 m wall cut into 1 m pieces) on a wide grid, and in the end the rest on one of centimetres
    for cell, level, fine in ((0.5, 0, 0), (1.0, 0, 0), (1.5, 0, 0), (2.0, 0, 0), (3.0, 0, 0), (3.0, 1.5, 0.05), (3.0, 2.5, 0.08), (3.0, 3.5, 0.12),
                              (3.0, 3.5, 0.2), (3.0, 3.5, 0.3), (3.0, 3.5, 0.4)):
        if total() <= (max(most, SLIM_LONG) if fine else most):
            break
        if fine and not long_:
            long_ = True
            level_at = {k: flat(*src[k]) for k in drive if len(src[k][1])}
            if len(src["wall"][1]):
                V, T = src["wall"]
                T = T[low_walls(V, T, np.concatenate([out[k + "_v"][out[k + "_t"]] for k in drive + ("grass", "sand") if k + "_t" in out
                                                      and len(out[k + "_t"])] or [np.zeros((0, 3, 3))]))]
                used, T = np.unique(T, return_inverse=True)
                src["wall"] = V[used], T.reshape(-1, 3)
                piece_at = pieces(*src["wall"])
        if fine and len(src["wall"][1]):
            level_at["wall"], plane_at["wall"] = flat_wall(*src["wall"], block=level)
        for k in src:
            V, T = src[k]
            if not len(T):
                continue
            far = tree.query(V[:, [0, 2]])[0] > SLIM_NEAR
            size = min(cell, 0.6) if k == "wall" else cell                # walls keep their shape: only their small detail is joined
            key = np.zeros((len(V), 15), np.int64)                 # cell, which grid, plane and edge, piece
            key[:, 0], key[:, 3] = np.arange(len(V)), 9            # near the track: every vertex on its own
            key[far, :3], key[far, 3] = np.floor(V[far] / size), 0
            if fine:
                lv = level_at[k] if k in level_at else np.zeros(len(V), bool)
                a, b = ~far & ~lv, lv if k in plane_at else ~far & lv         # a wall's planes also further out
                a &= ~thin_edges(V, T, 1.5 * fine)
                key[a, :3], key[a, 3] = np.floor(V[a] / fine), 1
                key[b, :3], key[b, 3] = np.floor(V[b] / level), 2
                if k in plane_at:
                    key[b, 4:14], key[b, 14] = plane_at[k][b], piece_at[b]
                else:
                    key[b, 4:7] = planes(V, T, level)[b]
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            inv = inv.ravel()
            N = np.stack([np.bincount(inv, V[:, a].astype(np.float64)) for a in range(3)], 1) / cnt[:, None]
            N = N.astype(np.float32)
            U = inv[T]
            U = U[(U[:, 0] != U[:, 1]) & (U[:, 1] != U[:, 2]) & (U[:, 0] != U[:, 2])]
            if k == "wall":                                                # solid from both sides: both windings stay
                a = U.argmin(1)
                U = U[np.unique(np.stack([U[np.arange(len(U)), (a + j) % 3] for j in range(3)], 1), axis=0, return_index=True)[1]]
                put(k, N, U)
                continue
            U = U[np.unique(np.sort(U, 1), axis=0, return_index=True)[1]]
            put(k, *face_up(N, U.astype(np.int32)))
    log(f"  collision: road and walls lighter away from the track, {n0} -> {total()} verts (cells up to {cell:g} m from {SLIM_NEAR:g} m off "
        "the racing line and pit lane on; " + (f"nearer ones on a {fine * 100:.0f} cm grid, {level:g} m where it lies in one plane; no walls under the ground or more than {WALL_HIGH:g} m over it)" if fine else "nothing nearer changed)"))


def _road_edge(col, k, reach=4.0, weld=0.02):
    """Which vertices of set k lie on its open edge, within `reach` m of a road, berm or apron vertex (vertices at one place, 2 cm,
    count as one: many tracks come as loose triangles)"""
    from scipy.spatial import cKDTree
    V, T = col[k + "_v"], col[k + "_t"]
    road = [col[q + "_v"] for q in ("road", "berm", "apron") if len(col.get(q + "_v", ()))]
    out = np.zeros(len(V), bool)
    if not len(T) or not road:
        return out
    w = np.unique(np.round(V.astype(np.float64) / weld).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    W = w[T]
    e = np.sort(np.concatenate([W[:, [0, 1]], W[:, [1, 2]], W[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    on = np.zeros(int(w.max()) + 1, bool)
    on[u[cnt == 1].ravel()] = True
    i = np.where(on[w])[0]
    out[i] = np.isfinite(cKDTree(np.concatenate(road)).query(V[i], distance_upper_bound=reach)[0])
    return out


def _put_back(col, new, edge, room):
    """The lighter grass still leaves gaps beside the road in places: there the original triangles come back, as many as `room` vertices
    allow, nearest to the road first -> vertices added"""
    from scipy.spatial import cKDTree
    from .seal import Cover
    road = [col[q + "_v"] for q in ("road", "berm", "apron") if len(col.get(q + "_v", ()))]
    have = [col[q + "_v"][col[q + "_t"]] for q in ("road", "berm", "apron") if len(col.get(q + "_t", ()))]
    have += [v[t] for v, t in new.values() if len(t)]
    if not road or not have or room < 3:
        return 0
    cover, tree, added = Cover(np.concatenate(have).astype(np.float64)), cKDTree(np.concatenate(road)), 0
    for k, (V, T) in new.items():
        E = col[k + "_t"]
        E = E[edge[k][E].any(1)] if len(E) else E
        if not len(E):
            continue
        P = col[k + "_v"][E].astype(np.float64)
        bare = np.zeros(len(P), bool)
        for w in ((1 / 3, 1 / 3, 1 / 3), (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8)):
            bare |= np.isnan(cover.near(np.einsum("nij,i->nj", P, np.array(w)), 1.5))
        i = np.where(bare)[0]
        i = i[np.argsort(tree.query(P[i].mean(1))[0], kind="stable")]
        # the most triangles whose vertices fit
        order = E[i].ravel()
        first = np.zeros(len(order), bool)
        first[np.unique(order, return_index=True)[1]] = True
        i = i[np.cumsum(first)[2::3] <= room - added]
        if not len(i):
            continue
        used, t = np.unique(E[i], return_inverse=True)
        new[k] = (np.concatenate([V, col[k + "_v"][used].astype(np.float32)]), np.concatenate([T, (t.reshape(-1, 3) + len(V)).astype(np.int32)]))
        added += len(used)
    return added


def ways_of(pr, out_dir):
    """Racing line + pit lane in the game's frame, for a collision already built (its height offset is in collision.json)"""
    with open(os.path.join(out_dir, "collision.json"), encoding="utf-8") as f:
        y_off = float(json.load(f).get("y_off") or 0.0)
    lines = [(pr.d.get("line") or {}).get("points") or [], (pr.d.get("pit") or {}).get("lane") or []]
    lines = [to_h5(np.asarray(q, np.float64)[:, :3], y_off) for q in lines if len(q) > 3]
    return np.concatenate(lines) if lines else None


GRASS_NEAR, GRASS_FAR = 16.0, 60.0       # m from the racing line / pit lane: finer cells up to here, coarser from there on


def _reseal(col, new, ways, room, log=print):
    """Joining the grass over cells opens gaps in the verge beside the track, and the strips that closed the source's own ones
    (seal.strips) are grass themselves and went with it (Nordschleife 24h: 310 m of slits within 12 m of the line again). First the
    original triangles that are bare now, then new strips -> vertices added, at most `room`; where a car gets to first, nearest first."""
    from scipy.spatial import cKDTree
    from . import reach, seal
    L = np.asarray(ways, np.float64)
    tree = cKDTree(L[:, [0, 2]])
    solid = reach.Walls(col["wall_v"], col["wall_t"]) if len(col.get("wall_t", ())) else None
    have = [col[q + "_v"][col[q + "_t"]] for q in ("road", "berm", "apron") if len(col.get(q + "_t", ()))]
    have, added = have + [v[t] for v, t in new.values() if len(t)], 0

    def order(c):
        """nearest to the track first; what lies behind a wall no car gets to: last"""
        far, j = tree.query(c[:, [0, 2]])
        if solid is not None and len(c):
            a = L[j] + [0, 0.5, 0]
            d = c + [0, 0.5, 0] - a
            m = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
            far = far + np.where(solid.first(a, d / m[:, None], float(m.max())) < m, 1000.0, 0.0)
        return np.argsort(far, kind="stable")

    def add(S):
        nonlocal added
        v, t = face_up(*_weld(S))
        V, T = new["grass"]
        new["grass"] = (np.concatenate([np.reshape(V, (-1, 3)), v]).astype(np.float32), np.concatenate([np.reshape(T, (-1, 3)), t + len(V)]).astype(np.int32))
        have.append(S)
        added += len(v)
    old = [col[k + "_v"][col[k + "_t"]].astype(np.float64) for k in ("grass", "sand") if len(col.get(k + "_t", ()))]
    if have and old:
        P = np.concatenate(old)
        P = P[tree.query(P.mean(1)[:, [0, 2]])[0] < GRASS_NEAR]
        cover, bare = seal.Cover(np.concatenate(have).astype(np.float64)), np.zeros(len(P), bool)
        for w in ((1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6)):
            bare |= np.isnan(cover.near(np.einsum("nij,i->nj", P, np.array(w)), 1.5))
        P = P[bare]
        P = P[order(P.mean(1))][:max(room, 0) // 6]             # at most half the room: loose triangles have three corners each
        if len(P):
            add(P)
            log(f"  ground: {len(P)} of the verge's own triangles put back where the lighter grass left it open")
    for kind in ("slit", "crack", "ledge"):
        S = seal.strips(np.concatenate(have).astype(np.float64), ways, log, **({} if kind == "crack" else {kind: True})) if have else []
        fits = max(room - added, 0) // 4 * 2                     # a strip is two triangles on four corners
        if fits < len(S):
            half = len(S) // 2                                   # seal.strips: every first triangle, then every second one
            i = order(S[:half].mean(1))[:fits // 2]
            S = np.concatenate([S[i], S[i + half]])
        if len(S):
            add(S)
    return added


def shrink_grass(out_dir, max_verts, log=print, ways=None):
    """Grass + sand collision cut down to max_verts (together, + the 4 catch-plane verts the builder merges in) by vertex clustering,
    so the collision fits a base track's colliders. Grass is the least exact surface (off the racing line, cars only roll over it);
    road, berms, apron and walls are never touched. The cell grows until it fits (log says how coarse it got). Rewrites collision.npz.
    ways (racing line + pit lane, game frame): six times finer cells beside them, three times coarser ones far away."""
    p = os.path.join(out_dir, "collision.npz")
    col = dict(np.load(p))
    n0 = len(col["grass_v"]) + len(col["sand_v"])
    if n0 + 4 <= max_verts:
        return 0.0
    cell, edge = 0.25, {k: _road_edge(col, k) for k in ("grass", "sand")}
    dist = None
    if ways is not None and len(ways) > 3:
        from scipy.spatial import cKDTree
        kd = cKDTree(np.asarray(ways, np.float64)[:, [0, 2]])
        dist = {k: kd.query(col[k + "_v"][:, [0, 2]])[0] for k in ("grass", "sand") if len(col[k + "_v"])}
    while True:
        new = {}
        for k in ("grass", "sand"):
            V, T = col[k + "_v"], col[k + "_t"]
            if not len(V):
                new[k] = (V, T)
                continue
            # the grass's own edge along the road stays on a finer grid: joined in cells of 3 m it drew back from the road by up to
            # 1.7 m and left a strip without ground beside it (Le Mans: over 3 km of the lap)
            fine = min(cell, max(0.5, cell / 7))
            key = np.c_[np.floor(V / cell), np.zeros(len(V))].astype(np.int64)
            if dist:
                fine = min(fine, max(0.5, cell / 6))
                for tier, use, size in ((2, dist[k] < GRASS_NEAR, min(cell, max(0.5, cell / 6))), (3, dist[k] > GRASS_FAR, cell * 3)):
                    key[use] = np.c_[np.floor(V[use] / size), np.full(int(use.sum()), tier)].astype(np.int64)
            key[edge[k]] = np.c_[np.floor(V[edge[k]] / fine), np.ones(int(edge[k].sum()))].astype(np.int64)
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            inv = inv.ravel()
            NV = np.zeros((len(cnt), 3), np.float64)
            np.add.at(NV, inv, V)
            NV /= cnt[:, None]
            NT = inv[T]
            NT = NT[(NT[:, 0] != NT[:, 1]) & (NT[:, 1] != NT[:, 2]) & (NT[:, 0] != NT[:, 2])]
            NT = np.unique(NT, axis=0)                  # the same triangle twice after clustering: once
            used, NT = np.unique(NT, return_inverse=True)
            new[k] = face_up(NV[used].astype(np.float32), NT.reshape(-1, 3).astype(np.int32))
        n = sum(len(v) for v, _ in new.values())
        if n + 4 <= max_verts * (0.88 if dist else 0.95):                       # the rest is for _put_back
            break
        cell *= 1.15
    n += _put_back(col, new, edge, max_verts - 4 - n - (int(max_verts * 0.07) if dist else 0))
    if dist:
        n += _reseal(col, new, ways, max_verts - 4 - n, log)
    for k, (V, T) in new.items():
        col[k + "_v"], col[k + "_t"] = V, T
    np.savez_compressed(p, **col)
    log(f"  grass collision simplified to fit the base track: {n0} -> {n} verts (cells {cell:.2f} m{", six times finer beside the track" if dist else ""}; road, berms, apron, walls untouched)")
    return cell


OVER_GAP = 1.5          # a surface this far or more above drivable ground under it is overhead
CROSS_GAP = 2.5         # a pass of the lap this far or more below a piece of road drives under it (less: a road beside a higher one)
WALL_CLEAR = 1.8        # a wall piece whose lowest point is this high over the road below it hangs over the cars


def _near_pieces(P, tree, reach, most=6.0):
    """Large triangles cut to pieces no longer than most, only where they are within reach of the line"""
    from .walls import _split
    for size in (400.0, 100.0, 25.0, most):
        P = _split(P, size)[0]
        c = P.mean(1)
        r = np.linalg.norm(P - c[:, None], axis=2).max(1)
        P = P[tree.query(c[:, [0, 2]])[0] < reach + r]
        if not len(P):
            break
    return P


def _clear_overhead(pr, sets, y_off, log=print, levels=None):
    """Takes out collision over the drivable road (road / kerbs / apron under it): ground pieces >= OVER_GAP above it (bridge decks,
    roofs, banners marked as ground) and wall pieces that don't come down to within WALL_CLEAR of it (banners, gantries, bridge
    beams, overhanging walls). Only near the racing line / pit lane. A road piece the racing line itself runs on is kept,
    unless the lap itself passes below it (a crossover): there it is opened, as Heat 5 drives one level only (reported)."""
    from scipy.spatial import cKDTree
    lines = [np.asarray(pr.d["line"]["points"] or [], np.float64)]
    lane = ((pr.d.get("pit") or {}).get("lane")) or []
    if len(lane) > 1:
        lines.append(np.asarray(lane, np.float64))
    L = np.concatenate([to_h5(x, y_off) for x in lines if len(x)]) if any(len(x) for x in lines) else np.zeros((0, 3))
    drive = [np.concatenate(sets[k]) for k in ("road", "berm", "apron") if sets[k]]
    if len(L) < 3 or not drive:
        return {}
    D = np.concatenate(drive)
    g = Ground([(D.reshape(-1, 3), np.arange(len(D) * 3).reshape(-1, 3))], cell=4.0)
    tree = cKDTree(L[:, [0, 2]])
    multi = bool((pr.d.get("settings") or {}).get("h5_multilevel"))
    from .walls import _split
    removed, kept_cross, gap_cross, cut = {}, 0, 0, 0
    two = levels is not None                                  # both roads of a crossing stay; our plugin tells the game which one a car is on
    crossing, raised = [], []
    whole = []

    def beneath(c):
        """any ground 1.5 - 12 m below c"""
        if not whole:
            A = np.concatenate([np.concatenate(sets[x]) for x in GROUND_SETS if sets[x]])
            whole.append(Ground([(A.reshape(-1, 3), np.arange(len(A) * 3).reshape(-1, 3))], cell=4.0))
        h = whole[0].height(c[0], c[2], c[1] - OVER_GAP - 3.0)
        return h is not None and c[1] - 12.0 < h <= c[1] - OVER_GAP

    def under(c):
        """height of drivable ground at least OVER_GAP below c (None if none)"""
        h = g.height(c[0], c[2], c[1] - OVER_GAP - 3.0)
        return h if h is not None and h <= c[1] - OVER_GAP else None

    roof = {}

    def roofed(q):
        """drivable ground at least CROSS_GAP over line point q?"""
        if q not in roof:
            h = g.height(L[q, 0], L[q, 2])
            roof[q] = h is not None and h >= L[q, 1] + CROSS_GAP
        return roof[q]

    def spots(t):
        """points 2 m apart all over a triangle, its middle first: a footbridge can be one piece 20 m long whose middle lies beside the
        road (Road America: it stayed, and every car left of the line was thrown off the road there)"""
        m = int(np.clip(np.ceil(np.ptp(t[:, [0, 2]], axis=0).max() / 2.0), 1, 24))
        if m < 2:
            return t.mean(0)[None]
        a, b = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        use = a + b <= m
        a, b = a[use] / m, b[use] / m
        q = np.outer(a, t[0]) + np.outer(b, t[1]) + np.outer(1 - a - b, t[2])
        mid = t.mean(0)
        return np.r_[mid[None], mid + (q - mid) * 0.98]

    def on_deck(t):
        """does this triangle belong to the upper road of a crossing found so far (its verge, its rails)?"""
        if not (two and crossing):
            return False
        X = np.asarray(crossing)
        low = t[t[:, 1].argmin()]
        near = np.hypot(X[:, 0] - low[0], X[:, 2] - low[2]) < 12.0
        return bool(near.any()) and bool((np.abs(X[near, 1] - low[1]) < 1.2).any())

    for k in sorted(sets, key=lambda s: s not in ("road", "berm", "apron")):      # the roads first: they say where a crossing is
        if not sets[k]:
            continue
        P = np.concatenate(sets[k])
        c = P.mean(1)
        d, j = tree.query(c[:, [0, 2]])
        # near a line and above the height of its NEAREST pass somewhere. At a crossover that leaves the deck pieces nearer to the upper
        # pass alone: its cars keep the ground along their own line, and only the pieces nearer to the lower pass are opened. Opening
        # every piece over the lower road (tried: the lowest pass within 12 m) made a hole right across the banking of Monza 1966 and
        # 33 to 39 of 40 cars ended up on the road below; with this rule 2 / 1 / 4 short stops.
        cand = np.where((d < 40.0) & (P[..., 1].max(1) > L[j, 1] + 1.0))[0]
        if not len(cand):
            continue
        drop, parts = np.zeros(len(P), bool), []
        for i in cand:
            if k == "wall":
                lo = float(P[i, :, 1].min())
                h = g.height(c[i, 0], c[i, 2], lo - WALL_CLEAR - 3.0)
                if h is None or lo - h < WALL_CLEAR or on_deck(P[i]):
                    continue
                n = np.cross(P[i, 1] - P[i, 0], P[i, 2] - P[i, 0])
                n /= max(np.linalg.norm(n), 1e-9)
                if abs(n[1]) < 0.3:
                    # an upright piece: overhead only with road on both sides of it (a banner across the road, not the top of a
                    # roadside fence)
                    s = np.array([n[0], 0.0, n[2]]) * 2.5
                    if not all(g.height(*(c[i] + sg * s)[[0, 2]], lo - WALL_CLEAR - 3.0) is not None for sg in (1, -1)):
                        continue
                drop[i] = True
            else:
                at = spots(P[i])
                over = [q for q in at if under(q) is not None]
                if two:
                    raised += over
                if not over or on_deck(P[i]):
                    continue
                level = lambda: any(abs(L[q, 1] - P[i, :, 1].mean()) < 2.0 for q in tree.query_ball_point(c[i][[0, 2]], 30.0))
                if k in ("grass", "sand") and len(over) < 0.5 * len(at) and level():
                    # a verge whose far edge juts out over a lower road (Laguna Seca: a sand strip 30 m wide, gone as a whole): only
                    # what has other ground close below it goes. A footbridge is no verge: no line runs at its height
                    q = _split(P[i][None], 3.0)[0]
                    rest = q[[not any(beneath(x) for x in (t.mean(0), *t)) for t in q]]
                    if len(rest):
                        parts.append(rest)
                        cut += 1
                # every pass of the line there, not the nearest one from above (where a lap crosses itself the lower road can be the
                # nearer one)
                if k in ("road", "berm", "apron"):
                    near = [(o, q) for o in over for q in tree.query_ball_point(o[[0, 2]], 10.0)]
                    # any part of the piece, not just the part with something below it: banking in pieces 13 m wide has its high edge 2 m
                    # over the line (Mosport's oval lost one at the inside of a corner: a hole in the road, 38 of 40 cars stood there)
                    if any(abs(o[1] - L[q, 1]) < 1.5 for o in at for q in tree.query_ball_point(o[[0, 2]], 10.0)):
                        # the line runs up here: a road over a road. Heat 5 finds the ground from above, on one level: with the deck
                        # in, every car on the road below loses the ground under the bridge (Monza 1966 with the deck kept: 26 of 40
                        # cars stopped there on lap 1; with the gap: none, the banking is crossed at speed). So where the lap itself
                        # passes below, the deck is open over that road, and only there.
                        # "below" = that pass has road over it. A pit lane or another leg of the lap beside a retaining wall, with
                        # the upper road's edge a hand's breadth over the lower ground, is no crossover: the road stays whole
                        below = any(L[q, 1] < o[1] - CROSS_GAP and np.hypot(*(L[q, [0, 2]] - o[[0, 2]])) < 8.0 and roofed(q) for o, q in near)
                        if below and two:
                            gap_cross += 1
                            crossing += [o for o in over if any(abs(o[1] - L[q, 1]) < 1.5 for q in tree.query_ball_point(o[[0, 2]], 14.0))]
                        elif below and not multi:
                            gap_cross += 1
                            drop[i] = True
                        elif not multi:
                            kept_cross += 1
                        continue
                drop[i] = True
        if drop.any():
            removed[k] = int(drop.sum())
            sets[k] = [np.concatenate([P[~drop]] + parts)]
    if cut:
        log(f"  over the road: {cut} pieces of verge only hang over a lower road with one edge; only that edge was taken out")
    if removed:
        log("  over the road (bridges, banners, gantries): took out " + ", ".join(f"{v} {k}" for k, v in removed.items())
            + " collision triangles, so cars can't be thrown up or flipped there")
    if two and crossing:
        X = np.asarray(crossing)
        U = np.asarray(raised)
        while len(X):
            # as far as anything drivable lies over the road below, and a car's length: the game samples the heights across the whole road,
            # also beside the lane (Suzuka's roads cross at an angle: with 14 m a corner of the deck stayed outside, 39 of 40 cars thrown)
            d = np.hypot(U[:, 0] - X[0, 0], U[:, 2] - X[0, 2])
            r = float(np.clip(d[d < 40.0].max() + 8.0, 20.0, 45.0))
            levels.append([round(float(X[0, 0]), 1), round(float(X[0, 2]), 1), round(r, 1)])
            X = X[np.hypot(X[:, 0] - X[0, 0], X[:, 2] - X[0, 2]) > 8.0]
        log(f"  the lap crosses over itself: both roads are kept ({len(levels)} places), and the mod tells Heat 5 which of the two a car is on")
    elif gap_cross:
        log(f"  WARNING: the lap crosses over itself. Heat 5 drives on one level only, so the bridge is open beside the upper racing line "
            f"where the road below passes ({gap_cross} triangles): a car off the line up there, or a slow or spun one, can drop to the "
            "lower road")
    if kept_cross and not multi:
        log(f"  WARNING: {kept_cross} road triangles over another road the line uses (a crossover): Heat 5 drives the upper level "
            "only unless the track is built multi-level")
    return removed
