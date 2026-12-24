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
- world y offset: Heat 5's terrain ray starts at y = 100 and reaches 200 m, so the roads must sit well inside (y_off below).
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


def y_offset(ys):
    """Metres added to every height: 0 when the drivable surfaces already sit in -60..60 m, else their height range is centred in the
    terrain ray's window (y -100..100; Bathurst's 174 m of climb fits)."""
    if not len(ys):
        return 0.0
    lo, hi = float(np.min(ys)), float(np.max(ys))
    if lo > -60 and hi < 60:
        return 0.0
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
    pieces, stray, drawn, bars = [], {}, [], []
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
            if cls is None and solid.is_barrier(o.get("name"), (pr.d["meshes"].get(o["mesh"]) or {}).get("material")):
                bars.append(P)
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
    if len(ys) and float(np.ptp(ys)) > 190.0:
        raise RuntimeError(f"the drivable surfaces climb {np.ptp(ys):.0f} m: more than Heat 5's terrain ray reaches (200 m)")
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
        g = Ground([(allp.reshape(-1, 3), np.arange(len(allp) * 3).reshape(-1, 3))], cell=4.0)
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
            keep = np.zeros(len(C), bool)
            cen = C.mean(1)
            for k, q in enumerate(cen):
                h = g.height(q[0], q[2], q[1] + 1.0)
                keep[k] = h is None or abs(h - q[1]) > 3.0
            C = _up(C[keep]) - np.array([0, 0.05, 0])
            if len(C):
                sets["grass"].append(C)
                n_fill = len(C)
    # nothing may hang over the drivable road: Heat 5 finds the ground with a ray straight down from y = 100, so a bridge deck,
    # gantry or banner with collision over the road becomes the "ground" and throws the car up / over; wall pieces hanging above
    # car height flip cars that touch them (Kentucky 0.1.3). Roads over roads (crossovers) are kept and reported (multi-level).
    if sides:
        from . import walls
        ground = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
        high = walls.high_steps(np.concatenate(sides), np.concatenate(ground) if ground else None, log)
        if len(high):
            sets["wall"].append(high)
    _clear_overhead(pr, sets, y_off, log)
    add = np.zeros((0, 3, 3))
    if bars:
        lane, stalls = (((pr.d.get("pit") or {}).get(k)) or [] for k in ("lane", "stalls"))
        have = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
        add = solid.blocks(to_h5(np.concatenate(bars), y_off), np.concatenate(have) if have else None, line,
                           to_h5(np.asarray(lane, np.float64), y_off) if len(lane) > 3 else [],
                           to_h5(np.asarray([q["p"] for q in stalls], np.float64), y_off) if stalls else [], log)
    if sets["wall"] or len(add):
        from . import walls
        ground = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
        ground = np.concatenate(ground) if ground else None
        lane = ((pr.d.get("pit") or {}).get("lane")) or []
        ways = np.concatenate([line, to_h5(np.asarray(lane, np.float64), y_off)]) if len(lane) > 3 else line
        W = np.concatenate(sets["wall"]) if sets["wall"] else np.zeros((0, 3, 3))
        if len(W):
            W = walls.not_loose(walls.buried(walls.no_tufts(W, ground, log), ground, line, log), line, log)
            W = walls.unseen(W, to_h5(np.concatenate(drawn), y_off) if drawn else [], ground, ways, log)
        if len(add):
            W = np.concatenate([W, walls.not_loose(add, line, log)])
        sets["wall"] = [walls.clean(W, log)]           # both sides, no flat tops
        if len(lane) > 3:
            sets["wall"] = [walls.open_lane(sets["wall"][0], to_h5(np.asarray(lane, np.float64), y_off), log)]
        pit = pr.d.get("pit") or (pr.d.get("track") or {}).get("pit") or {}
        if len(pit.get("lane") or []) > 3 and len(pit.get("stalls") or []) > 3:
            sets["wall"] = [walls.open_pit_counter(sets["wall"][0], to_h5(np.asarray(pit["lane"], np.float64), y_off),
                                                   to_h5(np.asarray([s["p"] for s in pit["stalls"]], np.float64), y_off), log)]
    from . import seal
    have = [np.concatenate(sets[k]) for k in GROUND_SETS if sets[k]]
    lane = ((pr.d.get("pit") or {}).get("lane")) or []
    ways = np.concatenate([line, to_h5(np.asarray(lane, np.float64), y_off)]) if len(lane) > 3 else line
    if have:
        sets["apron"].append(seal.strips(np.concatenate(have), ways, log))
    out = {}
    for k, lst in sets.items():
        P = np.concatenate([x for x in lst if len(x)]) if any(len(x) for x in lst) else np.zeros((0, 3, 3))
        out[k + "_v"], out[k + "_t"] = _weld(P) if k == "wall" else face_up(*_weld(P))
        log(f"  collision {k}: {len(out[k + '_v'])} verts, {len(out[k + '_t'])} tris")
    slim(out, ways, log)
    if not len(out["road_t"]):
        raise RuntimeError("no racing-surface collision: give the road meshes the 'Racing surface' type (Surfaces step)")
    ground_y = np.concatenate([out[k + "_v"][:, 1] for k in ("road", "apron") if len(out[k + "_v"])])
    if ground_y.max() > 95 or ground_y.min() < -95:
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
    meta = dict(y_off=y_off, terrain_fill_tris=int(n_fill), catch_plane_y=round(ymin, 2), stray=stray)
    json.dump(meta, open(os.path.join(out_dir, "collision.json"), "w"), indent=1)
    log(f"  y offset {y_off:+.1f} m, visual-terrain grass {n_fill} tris, catch plane y {ymin:.1f}")
    return meta


SLIM_FROM, SLIM_NEAR, SLIM_WALL = 480000, 18.0, 60.0      # verts of road + walls; m from the racing line / pit lane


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
    cell = 0.0
    for cell in (0.5, 1.0, 1.5, 2.0, 3.0):
        if total() <= most:
            break
        for k in src:
            V, T = src[k]
            if not len(T):
                continue
            far = tree.query(V[:, [0, 2]])[0] > SLIM_NEAR
            size = min(cell, 0.6) if k == "wall" else cell                # walls keep their shape: only their small detail is joined
            key = np.where(far[:, None], np.floor(V / size).astype(np.int64), np.c_[np.arange(len(V)), np.full((len(V), 2), 2 ** 40)])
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
        "the racing line and pit lane on; nothing nearer changed)")


def shrink_grass(out_dir, max_verts, log=print):
    """Grass + sand collision cut down to max_verts (together, + the 4 catch-plane verts the builder merges in) by vertex clustering,
    so the collision fits a base track's colliders. Grass is the least exact surface (off the racing line, cars only roll over it);
    road, berms, apron and walls are never touched. The cell grows until it fits (log says how coarse it got). Rewrites collision.npz."""
    p = os.path.join(out_dir, "collision.npz")
    col = dict(np.load(p))
    n0 = len(col["grass_v"]) + len(col["sand_v"])
    if n0 + 4 <= max_verts:
        return 0.0
    cell = 0.25
    while True:
        new = {}
        for k in ("grass", "sand"):
            V, T = col[k + "_v"], col[k + "_t"]
            if not len(V):
                new[k] = (V, T)
                continue
            key = np.floor(V / cell).astype(np.int64)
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
        if n + 4 <= max_verts:
            break
        cell *= 1.3
    for k, (V, T) in new.items():
        col[k + "_v"], col[k + "_t"] = V, T
    np.savez_compressed(p, **col)
    log(f"  grass collision simplified to fit the base track: {n0} -> {n} verts (cells {cell:.2f} m; road, berms, apron, walls untouched)")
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


def _clear_overhead(pr, sets, y_off, log=print):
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

    for k in list(sets):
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
                if h is None or lo - h < WALL_CLEAR:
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
                if not over:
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
                    if any(abs(o[1] - L[q, 1]) < 1.5 for o, q in near):
                        # the line runs up here: a road over a road. Heat 5 finds the ground from above, on one level: with the deck
                        # in, every car on the road below loses the ground under the bridge (Monza 1966 with the deck kept: 26 of 40
                        # cars stopped there on lap 1; with the gap: none, the banking is crossed at speed). So where the lap itself
                        # passes below, the deck is open over that road, and only there.
                        # "below" = that pass has road over it. A pit lane or another leg of the lap beside a retaining wall, with
                        # the upper road's edge a hand's breadth over the lower ground, is no crossover: the road stays whole
                        below = any(L[q, 1] < o[1] - CROSS_GAP and np.hypot(*(L[q, [0, 2]] - o[[0, 2]])) < 8.0 and roofed(q) for o, q in near)
                        if below and not multi:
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
    if gap_cross:
        log(f"  WARNING: the lap crosses over itself. Heat 5 drives on one level only, so the bridge is open beside the upper racing line "
            f"where the road below passes ({gap_cross} triangles): a car off the line up there, or a slow or spun one, can drop to the "
            "lower road")
    if kept_cross and not multi:
        log(f"  WARNING: {kept_cross} road triangles over another road the line uses (a crossover): Heat 5 drives the upper level "
            "only unless the track is built multi-level")
    return removed
