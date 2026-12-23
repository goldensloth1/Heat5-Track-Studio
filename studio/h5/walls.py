"""Wall collision: every wall works from both sides (Unity only hits a triangle from its front, and AC wall meshes often face away from
the track: rt_bathurst, 96 % did and cars drove through every wall), but without the walls' flat tops and ledges.

A source wall is a box: front, back, top, often a ledge. A car rubbing along it leans over the edge, gets its roof line or a pillar
under a top that is solid from below, and is held or thrown. Measured with Heat 5's own physics: Atlanta 2022 lost 2 cars of 24 on
lap 1 and laps were 12 % slower than the AI's target, none and 0 % without the tops. Heat 5's own walls have no flat pieces (0 - 3 %)."""
import numpy as np

STEP = 0.25         # m: a side lower than this is a kerb, wheels go up it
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


def high_steps(P, ground, log=print):
    """The steep pieces of the ground that really are walls: (n, 3, 3) without the sides of kerbs and other steps under STEP.

    As walls those stop the car's body dead at a 5 cm kerb (Gold Coast's chicanes: all 24 cars, 1.0.0 - 1.0.4)."""
    if ground is None or not len(P):
        return P
    from .common import Ground
    g = Ground([(ground.reshape(-1, 3), np.arange(len(ground) * 3).reshape(-1, 3))], cell=2.0)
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


LOOSE_SIZE, LOOSE_NEAR = 2.5, 7.0       # m across at most, m from the racing line at most


def not_loose(W, line, log=print):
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
    out = (half * 2 < LOOSE_SIZE) & ~solid & (d < LOOSE_NEAR) & (np.abs(lo[:, 1] - L[i, 1]) < 1.5) & (hi[:, 1] - lo[:, 1] < 2.0)
    if out.any():
        log(f"  loose things by the racing line: {int(out.sum())} small ones (tyre stacks, bollards, signs) are seen but not solid: "
            "Heat 5's AI can't drive around them")
    return W[~out[part]]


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
