"""Wall collision: every wall works from both sides (Unity only hits a triangle from its front, and AC wall meshes often face away from
the track: rt_bathurst, 96 % did and cars drove through every wall), but without the walls' flat tops and ledges.

A source wall is a box: front, back, top, often a ledge. A car rubbing along it leans over the edge, gets its roof line or a pillar
under a top that is solid from below, and is held or thrown. Measured with Heat 5's own physics: Atlanta 2022 lost 2 cars of 24 on
lap 1 and laps were 12 % slower than the AI's target, none and 0 % without the tops. Heat 5's own walls have no flat pieces (0 - 3 %)."""
import numpy as np

STEP = 0.25         # m: a side lower than this is a kerb, wheels go up it
SLIVER = 12.0, 2.0, 4.0      # m: a steep ground triangle longer and narrower than this is looked at in pieces this long
FLAT = 0.7          # |normal.y| over this = a top, not a wall


def clean(W, log=print):
    """(n, 3, 3) wall triangles -> the same without flat pieces and exact doubles, both windings"""
    if not len(W):
        return W
    n = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 2e-6
    flat = ok & (np.abs(n[:, 1]) > FLAT * ln)
    P = W[ok & ~flat]
    if len(P):
        corners = np.round(P, 3)
        o = np.lexsort((corners[:, :, 2], corners[:, :, 1], corners[:, :, 0]), axis=1)
        key = np.take_along_axis(corners, o[:, :, None], 1).reshape(len(P), 9)
        P = P[np.sort(np.unique(key, axis=0, return_index=True)[1])]
    if flat.any():
        log(f"  walls: {int(flat.sum())} flat tops / ledges left out (cars get caught under them)")
    return np.concatenate([P, P[:, [0, 2, 1]]])


def joints(W, line, log=print, near=14.0, thick=0.7):
    """The walls (n, 3, 3) without the end faces inside a wall that goes on: NR2003 walls are boxes set end to end, each with both its ends.

    A car that rubs along the wall leans a few cm into it and met the next box's end head-on (Mosport's oval: 55 -> 20 m/s in the middle of
    the straight, 26 of 40 cars out). An end that stands out, or over a lower neighbour, stays."""
    from scipy.spatial import cKDTree
    from . import reach
    if len(W) < 4 or len(line) < 4:
        return W
    L = np.asarray(line, np.float64)[:, :3]
    n = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    d, i = cKDTree(L[:, [0, 2]]).query(W.mean(1)[:, [0, 2]])
    h = n * [1, 0, 1]
    h /= np.maximum(np.linalg.norm(h, axis=1), 1e-9)[:, None]
    t = np.stack([h[:, 2], 0 * h[:, 0], -h[:, 0]], 1)               # along the face, level
    u = np.einsum("nij,nj->ni", W, t)
    cand = np.where((np.abs(n[:, 1]) < 0.2) & (np.ptp(u, axis=1) < thick) & (np.ptp(W[:, :, 1], axis=1) > 0.3) & (d < near + 10.0))[0]
    if not len(cand):
        return W
    rays = reach.Walls(W.reshape(-1, 3), np.arange(len(W) * 3).reshape(-1, 3))
    k = np.arange(len(cand))
    P, T, H, A = W[cand], t[cand], h[cand], L[i[cand]]
    side = np.where(((A - P.mean(1)) * T).sum(1) > 0, 1.0, -1.0)[:, None] * T          # towards the track
    front = P[k, np.einsum("nij,nj->ni", P, side).argmax(1)]                          # its corner on the track's side
    lo, hi = P[:, :, 1].min(1), P[:, :, 1].max(1)
    inside = np.ones(len(cand), bool)
    for s in (0.35, -0.35):
        for y in (lo + 0.3 * (hi - lo), hi - 0.2):
            o = front + H * s + side * 0.2
            o[:, 1] = y
            hit = rays.first(o, -side, 0.4)
            inside &= np.isfinite(hit) & (hit < 0.4)
    if inside.any():
        log(f"  walls: {int(inside.sum())} end faces inside a wall that goes on left out (cars rubbing along it met them head-on)")
    return np.delete(W, cand[inside], axis=0)


def high_steps(P, ground, log=print):
    """The steep pieces of the ground that really are walls: (n, 3, 3) without the sides of kerbs and other steps under STEP.

    As walls those stop the car's body dead at a 5 cm kerb (Gold Coast's chicanes: all 24 cars, 1.0.0 - 1.0.4)."""
    if ground is None or not len(P):
        return P
    from .common import Ground
    g = Ground([(ground.reshape(-1, 3), np.arange(len(ground) * 3).reshape(-1, 3))], cell=2.0)
    # a sheet of grass 140 m wide that is a slope at its far side has slivers between its strips: steep, and nothing of a step where they
    # come to a point, beside the road. Whole, each was a blade standing out across the way (Bathurst V2: 70 -> 46 m/s, and into the air)
    e = np.linalg.norm(P - np.roll(P, -1, axis=1), axis=2).max(1)
    thin = (e > SLIVER[0]) & (np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / np.maximum(e, 1e-9) < SLIVER[1])
    if thin.any():
        P = np.concatenate([P[~thin], _split(P[thin], SLIVER[2])[0]])
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, [0, 2]]
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    c = P.mean(1, keepdims=True)
    V = P + (c - P) * 0.1                                    # just inside each corner
    keep = np.ptp(P[:, :, 1], axis=1) >= 2.0
    for i in np.where(~keep)[0]:
        for x, y, z in V[i]:                                 # corner by corner: a kerb's side on a slope is long and climbs with the road
            around = [g.height(x + s * n[i, 0], z + s * n[i, 1], y + 0.1) for s in (0.15, -0.15, 0.4, -0.4)]
            around = [h for h in around if h is not None]
            if not around or y - min(around) >= STEP:
                keep[i] = True
                break
    if (~keep).any():
        log(f"  kerbs: {int((~keep).sum())} low side faces left out of the walls (cars drive up them)")
    return P[keep]


TUFT_HIGH, TUFT_WIDE, TUFTS = 0.45, 2.6, 300


def no_tufts(W, ground, log=print):
    """The walls (n, 3, 3) without modelled grass: hundreds of small loose strips that stand on the ground, up to 45 cm high. Estoril has
    75000 of them, solid in its physics, some at the very inside of a corner: the field drove into them and stood. A handful of such
    pieces may be blocks somebody placed: they stay."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from .common import Ground
    if ground is None or len(W) < 2 * TUFTS:
        return W
    u, inv = np.unique(np.round(W.reshape(-1, 3), 2), axis=0, return_inverse=True)
    tri = inv.reshape(-1, 3)
    n = len(u)
    a, b = np.r_[tri[:, 0], tri[:, 1]], np.r_[tri[:, 1], tri[:, 2]]
    nc, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), False)
    lo, hi = np.full((nc, 3), 1e9), np.full((nc, 3), -1e9)
    np.minimum.at(lo, lab, u)
    np.maximum.at(hi, lab, u)
    size = hi - lo
    small = np.where((size[:, 1] < TUFT_HIGH + 0.2) & (np.hypot(size[:, 0], size[:, 2]) < TUFT_WIDE))[0]
    if len(small) < TUFTS:
        return W
    g = Ground([(ground.reshape(-1, 3), np.arange(len(ground) * 3).reshape(-1, 3))], cell=4.0)
    out = np.zeros(nc, bool)
    for c in small:
        x, z = (lo[c, 0] + hi[c, 0]) / 2, (lo[c, 2] + hi[c, 2]) / 2
        h = g.height(x, z, hi[c, 1] + 0.5)
        out[c] = h is not None and hi[c, 1] - h < TUFT_HIGH and lo[c, 1] - h < 0.2
    if out.sum() < TUFTS:
        return W
    log(f"  walls: {int(out.sum())} small loose strips up to {TUFT_HIGH * 100:.0f} cm high left out (modelled grass: cars drive over it)")
    return W[~out[lab[tri[:, 0]]]]


def buried(W, ground, line, log=print, near=8.0, low_at=0.35):
    """The walls (n, 3, 3) without the ones by the racing line that end at the road's surface: less than 35 cm above the ground on both sides.

    Estoril's road is laid in slabs 30 cm thick whose sides are walls: a few cm of each stood out of the road, and cars stopped dead on the
    straight (all 40), and on 29 cm blocks beside it, which Heat 5's AI can't see. A wall with lower ground on one side (a drop, a retaining wall) stays."""
    from scipy.spatial import cKDTree
    from .common import Ground
    if ground is None or not len(W) or len(line) < 4:
        return W
    L = np.asarray(line, np.float64)
    d, i = cKDTree(L[:, [0, 2]]).query(W.mean(1)[:, [0, 2]])
    top = W[:, :, 1].max(1)
    cand = np.where((d < near) & (np.abs(top - L[i, 1]) < 1.5))[0]
    if not len(cand):
        return W
    c = cKDTree(W[cand].mean(1)[:, [0, 2]])
    size = np.linalg.norm(np.ptp(ground, axis=1)[:, [0, 2]], axis=1)
    ground = ground[c.query(ground.mean(1)[:, [0, 2]])[0] < size + 8.0]
    if not len(ground):
        return W
    g = Ground([(ground.reshape(-1, 3), np.arange(len(ground) * 3).reshape(-1, 3))], cell=2.0)
    P = W[cand]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, [0, 2]]
    ln = np.linalg.norm(n, axis=1)
    V = P + (P.mean(1, keepdims=True) - P) * 0.1
    out = np.zeros(len(W), bool)
    for k in np.where(ln > 1e-9)[0]:
        m = n[k] / ln[k]
        low = True
        for x, y, z in V[k]:
            for side in (1, -1):                 # ground on both sides, and the wall's corner no step above either
                h = [g.height(x + side * s * m[0], z + side * s * m[1], top[cand[k]] + 1.0) for s in (0.15, 0.4)]
                h = [q for q in h if q is not None]
                if not h or y - min(h) >= low_at:
                    low = False
                    break
            if not low:
                break
        out[cand[k]] = low
    if out.any():
        log(f"  walls: {int(out.sum())} pieces by the racing line that end at the road's surface left out (cars stopped dead on them)")
    return W[~out]


LOOSE_SIZE, LOOSE_NEAR = 2.5, 7.0       # m across at most, m from the racing line at most


def not_loose(W, line, log=print, near_=None):
    """The walls without small things standing on their own by the racing line (tyre stacks, bollards, signs, cones).

    Heat 5's AI has no way around one: at Gold Coast's chicanes a 1 m tyre stack behind the kerb stopped a car on lap 1 even with two
    cars in the race. They stay visible; a wall's own pieces are never taken: anything touching a longer wall belongs to it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if not len(W) or len(line) < 4:
        return W
    V = np.round(W.reshape(-1, 3) / 0.05).astype(np.int64)
    ids = np.unique(V, axis=0, return_inverse=True)[1].reshape(-1, 3)
    m = int(ids.max()) + 1
    e = np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]]])
    part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)), directed=False)[1][ids[:, 0]]
    k = int(part.max()) + 1
    lo, hi = np.full((k, 3), np.inf), np.full((k, 3), -np.inf)
    np.minimum.at(lo, part, W.min(1))
    np.maximum.at(hi, part, W.max(1))
    c, half = (lo + hi) / 2, np.linalg.norm((hi - lo)[:, [0, 2]], axis=1) / 2
    small = np.where(half * 2 < LOOSE_SIZE)[0]
    if not len(small):
        return W
    # a wall made of separate short pieces: small ones standing in a row with others (or against a long wall) are that wall
    big = half * 2 >= LOOSE_SIZE
    solid = np.zeros(k, bool)
    if big.any():
        P = W[big[part]]
        n = np.maximum(np.ceil(np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1) / 0.5).astype(int), 1).clip(1, 60)
        pts = np.concatenate([P[n >= s][:, a] + (P[n >= s][:, b] - P[n >= s][:, a]) * f
                              for s, fs in ((1, (0.0, 0.5)), (4, np.arange(0.1, 1, 0.1)), (20, np.arange(0.02, 1, 0.04))) for f in fs
                              for a, b in ((0, 1), (1, 2), (2, 0))])
        d = cKDTree(pts[:, [0, 2]]).query(c[small][:, [0, 2]])[0]
        # one against a long wall is part of it only when it is as thin as a wall (a panel closing a gap): a tyre stack or a post in
        # front of it can go, the wall behind stays (Gold Coast: two tyres at an apex stopped even a lone car, every lap)
        thin = np.zeros(k, bool)
        for a in small[d < half[small] + 0.4]:
            q = W[part == a].reshape(-1, 3)[:, [0, 2]]
            q = q - q.mean(0)
            ax = np.linalg.svd(q, full_matrices=False)[2]
            thin[a] = np.ptp(q @ ax[1]) < 0.35
        solid |= thin
    near = cKDTree(c[small][:, [0, 2]])
    row = near.query_ball_point(c[small][:, [0, 2]], 2.5)
    for a, lst in zip(small, row):
        reach_ = np.ptp(c[small[lst]][:, [0, 2]], axis=0).max() if len(lst) > 1 else 0.0
        if len(lst) >= 3 and reach_ > LOOSE_SIZE:
            solid[small[lst]] = True                 # the row's end pieces too
    L = np.asarray(line, np.float64)
    d, i = cKDTree(L[:, [0, 2]]).query(c[:, [0, 2]])
    out = (half * 2 < LOOSE_SIZE) & ~solid & (d < (near_ or LOOSE_NEAR)) & (np.abs(lo[:, 1] - L[i, 1]) < 1.5) & (hi[:, 1] - lo[:, 1] < 2.0)
    if out.any():
        log(f"  loose things by the racing line: {int(out.sum())} small ones (tyre stacks, bollards, signs) are seen but not solid: "
            "Heat 5's AI can't drive around them")
    return W[~out[part]]


OUT_NEAR, OUT_BACK, OUT_ON = 28.0, 60.0, 90.0    # m beside the way out of the pits; m of pit road before its end; m round its end


def way_out(lane, line):
    """The end of pit road and the racing line round it: cars out of the pits steer straight for the track there, across the grass where pit
    road ends in a bend (Togliatti: 37 cars against four posts 20 m beside it)"""
    P, L = np.asarray(lane, np.float64)[:, :3], np.asarray(line, np.float64)[:, :3]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, [0, 2]], axis=0), axis=1))]
    return np.concatenate([P[s >= s[-1] - OUT_BACK], L[np.linalg.norm((L - P[-1])[:, [0, 2]], axis=1) < OUT_ON]])


PROP_NEAR, PROP_UP, PROP_SIZE = 4.0, 0.35, 8.0     # m from the pit road's or racing line's middle; m above the ground under it; m across at most


def prop_tops(sets, names, path, log=print):
    """Takes the flat tops of props (crates, scooters, a parked car) out of the ground: sets[k] = lists of (n, 3, 3) triangles.

    Togliatti's pit road has parked ones on it, up to 1.7 m high and in dozens of pieces: their tops were ground, and every car leaving the
    pits pushed against one for up to a minute with the whole field behind it. Pieces standing up from the ground right where the cars
    drive are put together to things; one with lower ground on all sides goes. Tiles of a road lie against each other and stay."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from .common import Ground
    have = {k: np.concatenate(sets[k]) for k in names if sets[k]}
    have = {k: P for k, P in have.items() if len(P)}
    if not have or len(path) < 4:
        return 0
    tree = cKDTree(np.asarray(path, np.float64)[:, [0, 2]])
    A = np.concatenate(list(have.values()))
    of = np.concatenate([np.full(len(P), i) for i, P in enumerate(have.values())])
    at = np.concatenate([np.arange(len(P)) for P in have.values()])
    size = np.linalg.norm(np.ptp(A, axis=1)[:, [0, 2]], axis=1)
    k = np.where(tree.query(A.mean(1)[:, [0, 2]])[0] < PROP_NEAR + 4.0 + size)[0]
    if not len(k):
        return 0
    N, size = A[k], size[k]
    ids = np.unique(np.round(N.reshape(-1, 3) / 0.03).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1, 3)
    m = int(ids.max()) + 1
    e = np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]]])
    part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)), directed=False)[1][ids[:, 0]]
    q = int(part.max()) + 1
    lo, hi = np.full((q, 3), np.inf), np.full((q, 3), -np.inf)
    np.minimum.at(lo, part, N.min(1))
    np.maximum.at(hi, part, N.max(1))
    ext = (hi - lo)[:, [0, 2]].max(1)
    if not (ext > PROP_SIZE).any():
        return 0
    B = N[(ext > PROP_SIZE)[part]]
    g = Ground([(B.reshape(-1, 3), np.arange(len(B) * 3).reshape(-1, 3))], cell=2.0)
    c = (lo + hi) / 2
    under = lambda x, z, y: g.height(x, z, y + 0.1)
    up = np.array([a for a in np.where(ext <= PROP_SIZE)[0]
                   for h in (under(c[a, 0], c[a, 2], hi[a, 1]),) if h is not None and PROP_UP < hi[a, 1] - h < 3.5], int)
    gone = np.zeros(q, bool)
    if len(up):
        a0, a1 = lo[up][:, [0, 2]] - 0.1, hi[up][:, [0, 2]] + 0.1
        pairs = cKDTree(c[up][:, [0, 2]]).query_pairs(PROP_SIZE + 0.5, output_type="ndarray")
        i, j = pairs[:, 0], pairs[:, 1]
        t = ((a0[i] <= a1[j]) & (a0[j] <= a1[i])).all(1)
        things = connected_components(coo_matrix((np.ones(int(t.sum())), (i[t], j[t])), (len(up), len(up))), directed=False)[1]
        Gs = Ground([(N.reshape(-1, 3), np.arange(len(N) * 3).reshape(-1, 3))], cell=2.0)
        for w in range(int(things.max()) + 1):
            m_ = up[things == w]
            l, h = lo[m_].min(0), hi[m_].max(0)
            if (h - l)[[0, 2]].max() > PROP_SIZE + 1.0:
                continue
            xs, zs = np.linspace(l[0], h[0], 5), np.linspace(l[2], h[2], 5)
            if tree.query(np.array([(x, z) for x in xs for z in zs]))[0].min() > PROP_NEAR:
                continue
            ring = [(x, z) for x in xs for z in (l[2] - 0.4, h[2] + 0.4)] + [(x, z) for z in zs for x in (l[0] - 0.4, h[0] + 0.4)]
            low = [y is None or y < h[1] - PROP_UP for x, z in ring for y in (Gs.height(x, z, h[1] + 0.5),)]
            sides_ = [low[0:10:2], low[1:10:2], low[10::2], low[11::2]]
            if all(np.mean(e_) >= 0.6 for e_ in sides_):
                gone[m_] = True
    if gone.any():
        drop = k[gone[part]]
        for i, (name, P) in enumerate(have.items()):
            keep = np.ones(len(P), bool)
            keep[at[drop[of[drop] == i]]] = False
            sets[name] = [P[keep]]
        log(f"  loose things on the road: {int(gone.sum())} pieces of small ones by the racing line or on pit road are no ground (every car pushed against them)")
    return int(gone.sum())


def open_pit_counter(P, lane, stalls, log=print, need=7.7, reach=7.5):
    """The walls (n, 3, 3) without the pit wall on the crew's side of the stalls, where pit road is a corridor too narrow for Heat 5: it
    parks a car 1.5 m off the lane and wants its stall point 4 m further out, in front of any wall, so 6 m from the lane on that side and
    room for a car on the other. Silverstone 1967's pit road is 6 m between two walls: 33 of 43 stalls would have held the car. The wall
    stays to be seen, only its collision beside the stalls goes; cars never drive there. Wider pit roads are not touched."""
    from .common import left_of, tangents
    from .gamedata import resample
    if not len(P) or len(lane) < 4 or len(stalls) < 4:
        return P
    PL = resample(lane, 1.0, closed=False)[0]
    L = left_of(tangents(PL, closed=False))[:, [0, 2]]
    L = L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-9)
    from scipy.spatial import cKDTree
    kd = cKDTree(PL[:, [0, 2]])
    j = kd.query(stalls[:, [0, 2]])[1]
    lat = ((stalls[:, [0, 2]] - PL[j][:, [0, 2]]) * L[j]).sum(1)
    side = 1.0 if np.median(lat) > 0 else -1.0
    a, b = max(int(j.min()) - 8, 0), min(int(j.max()) + 20, len(PL) - 1)
    lo, hi = P.min(1), P.max(1)
    box = PL[a:b + 1]
    near = ((hi[:, 0] > box[:, 0].min() - 15) & (lo[:, 0] < box[:, 0].max() + 15) & (hi[:, 2] > box[:, 2].min() - 15)
            & (lo[:, 2] < box[:, 2].max() + 15))
    if not near.any():
        return P
    T = P[near]
    for _ in range(12):                                          # pieces no longer than 3 m, so a wall of 200 m can end beside the stalls
        e = np.linalg.norm(T - np.roll(T, -1, axis=1), axis=2)
        big = e.max(1) > 3.0
        if not big.any() or len(T) > 400000:
            break
        B, k = T[big], e[big].argmax(1)
        r = np.arange(len(B))
        p, q, s = B[r, k], B[r, (k + 1) % 3], B[r, (k + 2) % 3]
        m = (p + q) / 2
        T = np.concatenate([T[~big], np.stack([p, m, s], 1), np.stack([m, q, s], 1)])
    c = T.mean(1)
    i = kd.query(c[:, [0, 2]])[1]
    d = ((c[:, [0, 2]] - PL[i][:, [0, 2]]) * L[i]).sum(1) * side
    tall = (T[:, :, 1].max(1) > PL[i, 1] + 0.25) & (T[:, :, 1].min(1) < PL[i, 1] + 2.0)
    use = (i >= a) & (i <= b) & tall
    crew, other = np.full(len(PL), 99.0), np.full(len(PL), 99.0)
    np.minimum.at(crew, i[use & (d > 0.5)], d[use & (d > 0.5)])
    np.minimum.at(other, i[use & (d < -0.5)], -d[use & (d < -0.5)])
    from scipy.ndimage import minimum_filter1d
    crew, other = minimum_filter1d(crew, 7), minimum_filter1d(other, 7)
    tight = (crew + other < need) & (crew < 6.0)
    if tight[j].mean() < 0.3:
        return P
    drop = (i >= a) & (i <= b) & (d > 0.5) & (d < reach)
    log(f"  pit road is only {np.median((crew + other)[j][tight[j]]):.1f} m between its walls: the wall on the crew's side of the stalls no longer "
        f"stops cars over {b - a} m (Heat 5 needs 6 m there; it is still drawn)")
    return np.concatenate([P[~near], T[~drop]])


SEEN_NEAR, UNSEEN_REACH, BEHIND = 0.9, 45.0, (1.0, 2.5, 4.0, 6.0, 8.0)     # m


def _split(P, most):
    """triangles cut until no side is longer than most -> (pieces, index of the triangle each came from)"""
    src = np.arange(len(P))
    for _ in range(14):
        e = np.linalg.norm(P - np.roll(P, -1, axis=1), axis=2)
        big = e.max(1) > most
        if not big.any() or len(P) > 1500000:
            break
        B, k, r = P[big], e[big].argmax(1), np.arange(int(big.sum()))
        a, b, c = B[r, k], B[r, (k + 1) % 3], B[r, (k + 2) % 3]
        m = (a + b) / 2
        P = np.concatenate([P[~big], np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
        src = np.concatenate([src[~big], src[big], src[big]])
    return P, src


def _firsts(x):
    """index of one point per 0.3 m cell"""
    c = np.floor(x / 0.3).astype(np.int64)
    c -= c.min(0)
    n = c.max(0) + 1
    return np.unique((c[:, 0] * n[1] + c[:, 1]) * n[2] + c[:, 2], return_index=True)[1]


def points_on(P, step=0.35, pieces=None, keep=None):
    """points all over triangles, step apart, one per 0.3 m cell. pieces(triangles) -> which are of use, keep(points) -> which are: a
    drawn card 10 km long (a backdrop, the side of a sky box) is cut in 32,768 pieces of 3,321 points, 2.4 GB, when a part of it comes
    within reach of the track; with these only that part is ever made."""
    if not len(P):
        return np.zeros((0, 3))
    P = _split(P, 20.0)[0]                                       # so that the step holds on the longest ones too
    if pieces is not None:
        P = P[pieces(P)]
    m = np.clip(np.ceil(np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1) / step), 1, 80).astype(int)
    out = [np.zeros((0, 3))]
    for q in np.unique(m):
        T = P[m == q]
        a, b = np.meshgrid(np.arange(q + 1), np.arange(q + 1), indexing="ij")
        u = a + b <= q
        a, b = (a[u] / q)[None, :, None], (b[u] / q)[None, :, None]
        n = max(1, min(20000, 2000000 // a.shape[1]))             # 2 M points at a time
        for k in range(0, len(T), n):
            t = T[k:k + n]
            x = (t[:, None, 0] * a + t[:, None, 1] * b + t[:, None, 2] * (1 - a - b)).reshape(-1, 3)
            x = x[_firsts(x)]
            out.append(x if keep is None else x[keep(x)])
    out = np.concatenate(out)
    return out[_firsts(out)] if len(out) else out


def unseen(W, drawn, ground, line, log=print):
    """The walls (n, 3, 3) without invisible ones: pieces near the track where nothing upright is drawn, with ground to drive on behind them.

    Many Assetto Corsa tracks have such walls in front of the drawn barrier (Bowman Gray: 6 m high, along 200 m of pit road). Where the
    ground ends within 8 m behind one, it stays: without it a car would fall off the track's edge. drawn: the drawn triangles."""
    from scipy.spatial import cKDTree
    from .seal import Cover
    if ground is None or not len(W) or not len(drawn) or len(line) < 4:
        return W
    L = np.asarray(line, np.float64)[:, [0, 2]]
    kl = cKDTree(L)
    near = lambda P, r: kl.query(P.mean(1)[:, [0, 2]])[0] < r + np.linalg.norm(P - P.mean(1, keepdims=True), axis=2).max(1)
    n = np.cross(drawn[:, 1] - drawn[:, 0], drawn[:, 2] - drawn[:, 0])
    D = drawn[np.abs(n[:, 1]) < 0.75 * (np.linalg.norm(n, axis=1) + 1e-12)]
    D = D[near(D, UNSEEN_REACH + 3)] if len(D) else D
    if not len(D):
        return W
    sq = np.array([1, 0.6, 1])
    kd = cKDTree(np.r_[points_on(D, pieces=lambda q: near(q, UNSEEN_REACH + 3), keep=lambda x: kl.query(x[:, [0, 2]])[0] < UNSEEN_REACH + 6),
                       [[1e9] * 3]] * sq)
    cand = near(W, UNSEEN_REACH)
    n = np.cross(W[:, 1] - W[:, 0], W[:, 2] - W[:, 0])
    cand &= (np.linalg.norm(n, axis=1) > 2e-6) & (np.abs(n[:, 1]) < FLAT * np.linalg.norm(n, axis=1))
    # quick look first: a triangle whose own points all have something drawn close by is a drawn wall
    ids = np.where(cand)[0]
    P, src = _split(W[ids], 1.5)
    far = kd.query(P.mean(1) * sq, distance_upper_bound=SEEN_NEAR)[0] > SEEN_NEAR
    far &= kl.query(P.mean(1)[:, [0, 2]])[0] < UNSEEN_REACH
    if not far.any():
        return W
    g = Cover(ground[near(ground, UNSEEN_REACH + 12)])
    c = P.mean(1)
    i = np.where(far)[0]
    y = g.near(c[i], 6.0)
    low = P[i, :, 1].min(1) < y + 1.6                                          # what a car touches; higher parts go with what is below
    k0 = i[low & (P[i, :, 1].max(1) > y)]
    if not len(k0):
        return W
    # ground behind (away from the line), without a gap
    q = kl.query(c[k0][:, [0, 2]])[1]
    m = np.cross(P[k0, 1] - P[k0, 0], P[k0, 2] - P[k0, 0])[:, [0, 2]]
    m /= np.maximum(np.linalg.norm(m, axis=1), 1e-9)[:, None]
    m *= np.where(((c[k0][:, [0, 2]] - L[q]) * m).sum(1) < 0, -1.0, 1.0)[:, None]
    seen = cKDTree(np.r_[c[~far], [[1e9] * 3]][:, [0, 2]])                      # solid and drawn
    last = g.near(c[k0], 6.0)
    safe, open_ = ~np.isnan(last), ~np.isnan(last)
    for d in BEHIND:
        a = np.where(open_)[0]
        if not len(a):
            break
        X = np.c_[c[k0[a], 0] + d * m[a, 0], last[a], c[k0[a], 2] + d * m[a, 1]]
        real = seen.query(X[:, [0, 2]])[0] < 1.3                                 # the real wall: far enough
        h = g.near(X, 2.0)
        bad = ~real & (np.isnan(h) | (last[a] - h > 1.5))
        safe[a[bad]] = False
        open_[a[real | bad]] = False
        last[a] = np.where(np.isnan(h), last[a], h)
    # neighbours decide together, so that no single pieces stay standing
    # (counted, not listed: 75,000 pieces of a solid hedge with 2,260 neighbours each were 6 GB of lists)
    xz = c[k0][:, [0, 2]]
    vote = (cKDTree(np.r_[xz[safe], [[1e9, 1e9]]]).query_ball_point(xz, 6.0, return_length=True)
            / np.maximum(cKDTree(xz).query_ball_point(xz, 6.0, return_length=True), 1))
    go = k0[vote > 0.7]
    if not len(go):
        return W
    # with everything not drawn over the pieces that go
    up = np.where(far)[0]
    drop = np.zeros(len(P), bool)
    drop[up] = cKDTree(c[go][:, [0, 2]]).query(c[up][:, [0, 2]])[0] < 1.0
    hit = np.unique(src[drop])
    some = np.isin(src, hit)
    keep = np.ones(len(W), bool)
    keep[ids[hit]] = False
    log(f"  walls: {len(hit)} invisible pieces near the track left out (nothing is drawn there and there is ground behind them)"
        + (f"; {int((vote <= 0.7).sum())} stay where the ground ends behind them" if (vote <= 0.7).any() else ""))
    return np.concatenate([W[keep], P[some & ~drop]])


LANE_HALF, LANE_ALONG = 1.9, 40.0      # m
GATE_HALF, GATE_ALONG = 3.4, 8.0       # m, right at the place itself: the field comes through there, not one careful car (Dubai: 183 hits)
NECK_CUT = 3.0                         # m kept clear round the way the cars take through such a gap
SLIM, SLIM_LONG = 5.5, 50               # m: a walled pit road this narrow for this long is said out loud, nothing can be cut away there
MOUTH = 12                             # m of a longer narrow pit road where the wall that begins there is moved back from their way
NECK_FROM, NECK_ROOM, NECK_LONG = 7.2, 8.0, 26.0       # m of room between two wall ends that is too little, over no more than this much of the lane



def open_lane(W, lane, log=print):
    """Walls across the pit lane opened as wide as a car (Syracuse: the source's pit exit runs through a wall at a flat angle; NR2003's
    own cars drive through it, Heat 5's stop there). Walls beside the lane that it does not cross stay as they are."""
    from .reach import Walls
    from scipy.spatial import cKDTree
    lane = np.asarray(lane, np.float64)
    if len(lane) < 8 or not len(W):
        return W
    d = np.diff(lane, axis=0)
    ln = np.linalg.norm(d, axis=1)
    k = ln > 1e-3
    w = Walls(np.asarray(W).reshape(-1, 3), np.arange(len(W) * 3).reshape(-1, 3))
    s = np.r_[0, np.cumsum(ln)]
    a = np.where(k)[0]
    hit = np.zeros(len(a), bool)
    for h in (0.35, 0.8):
        hit |= w.first(lane[a] + [0, h, 0], d[a] / ln[a, None], float(min(ln[a].max(), 60.0))) < ln[a]
    hit &= (s[a] > 8.0) & (s[a] < s[-1] - 8.0)
    if not hit.any():
        return W
    at = s[a[hit]]
    t = np.arange(0, s[-1], 0.5)
    X = np.c_[[np.interp(t, s, lane[:, c]) for c in range(3)]].T
    X = X[np.abs(t[:, None] - at[None]).min(1) < LANE_ALONG]
    half = np.where(np.abs(t[:, None] - at[None]).min(1) < GATE_ALONG, GATE_HALF, LANE_HALF)[np.abs(t[:, None] - at[None]).min(1) < LANE_ALONG]
    kd = cKDTree(X)
    c = W.mean(1)
    near = kd.query(c)[0] < GATE_HALF + 1.0 + np.linalg.norm(W - c[:, None], axis=2).max(1)
    P, src = _split(W[near], 1.0)
    c = P.mean(1)
    i = kd.query(c)[1]
    go = (np.linalg.norm((c - X[i])[:, [0, 2]], axis=1) < half[i]) & (np.abs(c[:, 1] - X[i, 1]) < 3.0)
    if not go.any():
        return W
    cut = np.unique(src[go])
    ids = np.where(near)[0]
    keep = np.ones(len(W), bool)
    keep[ids[cut]] = False
    log(f"  walls: the pit lane runs through a wall at {', '.join(f'{x:.0f} m' for x in at[:4])}{' ...' if len(at) > 4 else ''} from its start: opened there")
    return np.concatenate([W[keep], P[np.isin(src, cut) & ~go]])


def widen_necks(W, lane, log=print):
    """The gap between two wall ends that the pit lane goes through made as wide as Heat 5's field needs: its cars don't line up for a gap
    of 5 m, one touches the end of the wall and the others stand behind it (Nogaro: 189 hits at one gap, 24 of 100 stops served). Only the
    ends of walls: where the pit road is that narrow for longer, it stays."""
    from scipy.spatial import cKDTree
    from ..geometry import resample
    lane = np.asarray(lane, np.float64)
    if len(lane) < 8 or not len(W):
        return W
    L = resample(lane, 1.0, False)[0]
    n = len(L)
    if n < 60:
        return W
    T = L[np.minimum(np.arange(n) + 3, n - 1)] - L[np.maximum(np.arange(n) - 3, 0)]
    T[:, 1] = 0
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-6)[:, None]
    N = np.stack([-T[:, 2], T[:, 0] * 0, T[:, 0]], 1)
    # room to either side from the walls' own points, not from rays: a thin fence square across the lane lies between two of those
    c0, r0 = W.mean(1), np.linalg.norm(W - W.mean(1, keepdims=True), axis=2).max(1)
    kd = cKDTree(L[:, [0, 2]])
    P = _split(W[kd.query(c0[:, [0, 2]])[0] < r0 + 8.0], 0.5)[0]
    c = P.mean(1)
    e, i = kd.query(c[:, [0, 2]])
    up = c[:, 1] - L[i, 1]
    q = (e < 8.0) & (up > 0.1) & (up < 1.6)
    lat = ((c - L[i]) * N[i]).sum(1)
    d = [np.full(n, 12.0), np.full(n, 12.0)]
    for g, x in ((1.0, d[0]), (-1.0, d[1])):
        z = q & (lat * g > 0)
        np.minimum.at(x, i[z], np.abs(lat[z]))
    # the least room within 3 m on either side: the two ends don't stand right across from each other
    lo = [np.min([np.roll(x, k) for k in range(-3, 4)], axis=0) for x in d]
    from scipy.ndimage import gaussian_filter1d
    drive = gaussian_filter1d(L, 8.0, axis=0, mode="nearest")
    k = np.where(lo[0] + lo[1] < NECK_FROM)[0]
    k = k[(k > 15) & (k < n - 15)]
    if not len(k):
        return W
    cut = np.where(np.diff(k) > 4)[0]
    at, drop, add = [], np.zeros(len(W), bool), []
    for a, b in zip(np.r_[k[0], k[cut + 1]], np.r_[k[cut], k[-1]]):
        # a side is the end of a wall where the room there grows by 1.5 m or more within 10 m; a wall that goes on both ways stays whole
        end = [max(d[g][max(a - 10, 0)], d[g][min(b + 10, n - 1)]) > lo[g][a:b + 1].min() + 1.5 for g in (0, 1)]
        long_ = b - a > NECK_LONG
        if b - a > SLIM_LONG and np.median((d[0] + d[1])[a:b + 1]) < SLIM:
            log(f"  WARNING: the pit road is only about {np.median((d[0] + d[1])[a:b + 1]):.1f} m wide between walls for {b - a} m, {a} m from its start: "
                f"Heat 5's cars go in side by side and will queue there (a smaller field helps)")
        if long_:                                                 # a narrow road: only where a wall begins at its mouth
            end = [d[g][max(a - 6, 0)] > lo[g][min(a + 6, n - 1)] + 1.5 for g in (0, 1)]
            b = min(a + MOUTH, b)
        if not any(end):
            continue
        m = np.arange(a, b + 1)
        r = np.full(len(L), NECK_ROOM / 2 + 0.3)
        x = np.minimum(lo, 6.0)
        if long_:                                                 # a funnel: as wide as a gap at the mouth, the road's own width at its end
            t = np.clip((np.arange(len(L)) - a) / max(b - a, 1), 0, 1)
            r = np.maximum(r * (1 - t) + (x[0] + x[1]) / 2 * t - 0.1, (x[0] + x[1]) / 2 - 0.1)
        off = (x[0] - x[1]) / 2 if all(end) else x[0] - r if end[1] else r - x[1]
        mid = L[m] + N[m] * off[m, None]                          # the middle of the gap, or beside the wall that goes on
        near = np.where(~drop & (np.linalg.norm((c0 - mid[len(mid) // 2])[:, [0, 2]], axis=1) < r0 + (b - a) / 2 + 6.0)
                        & (np.abs(c0[:, 1] - mid[len(mid) // 2][1]) < r0 + 4.0))[0]
        if not len(near):
            continue
        P, src = _split(W[near], 0.5)
        c = P.mean(1)
        e = np.linalg.norm((c[:, None] - mid[None])[:, :, [0, 2]], axis=2)
        i = e.argmin(1)
        # and round the way the cars take: they cut the lane's bends, over the end of the wall inside (Nogaro again: 197 hits on one end)
        cut_ = np.linalg.norm((c[:, None] - drive[max(a - 6, 0):b + 7][None])[:, :, [0, 2]], axis=2).min(1)
        side = ((c - mid[i]) * N[m][i]).sum(1)
        go = (((e < r[m][None]).any(1)) | (cut_ < NECK_CUT)) & (np.abs(c[:, 1] - mid[i, 1]) < 3.0) & np.where(side > 0, end[0], end[1])
        if not go.any():
            continue
        hit = np.unique(src[go])
        drop[near[hit]] = True
        add.append(P[np.isin(src, hit) & ~go])
        at.append(f"{a} m")
    if not at:
        return W
    log(f"  walls: the ends of walls at a gap the pit lane goes through moved back ({', '.join(at[:4])}{' ...' if len(at) > 4 else ''} from its start): "
        f"less than {NECK_FROM:.0f} m apart, where Heat 5's cars get stuck")
    return np.concatenate([W[~drop]] + add)
