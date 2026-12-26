"""The open slot between a concrete barrier and the fence on it, closed with a smooth face.

Sochi: concrete up to 0.7 m, then an open slot with a post every 4 m, 0.2 m behind the concrete's face. A car sliding along the wall put
its corner into the slot and caught on the next post: 60 mph to 30 at once, 22 times in one 40-car race."""
import numpy as np

STEP = 0.25                    # m along the way (a post is 10 cm to 30 cm)
LOW, HIGH = 0.4, (0.6, 0.7, 0.8, 0.9, 1.0)
DEEP = (0.06, 0.6)             # m behind the concrete's face: from here a post catches a car, further back it can't reach
FAR = 16.0
POSTS, APART = 3, 14.0         # at least this many posts, no further apart than this


def faces(walls, line, log=print, closed=True):
    """walls (n, 3, 3) triangles, line (m, 3) the way driven -> new wall triangles"""
    from .reach import Walls
    none = np.zeros((0, 3, 3))
    L = np.asarray(line, np.float64)
    if not len(walls) or len(L) < 4:
        return none
    if closed:
        L = np.concatenate([L, L[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    t = np.arange(0, s[-1], STEP)
    P = np.c_[[np.interp(t, s, L[:, k]) for k in range(3)]].T
    f = np.gradient(P, axis=0)
    f[:, 1] = 0
    f /= np.maximum(np.linalg.norm(f, axis=1), 1e-9)[:, None]
    # only what stands beside the way at a car's height
    from scipy.spatial import cKDTree
    T = np.asarray(walls, np.float64)
    c = T.mean(1)
    dist, near = cKDTree(P[::8, [0, 2]]).query(c[:, [0, 2]])
    y = P[::8, 1][near][:, None]
    T = T[(dist < FAR + np.linalg.norm(T - c[:, None], axis=2).max(1)) & ((T[:, :, 1] - y).max(1) > -2.0) & ((T[:, :, 1] - y).min(1) < 3.0)]
    if not len(T):
        return none
    W = Walls(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3))
    out, metres = [], 0.0
    for side in (1.0, -1.0):
        d = side * np.c_[f[:, 2], 0 * t, -f[:, 0]]
        b = W.first(P[::4] + [0, LOW, 0], d[::4], FAR)              # the face is straight over a metre
        i = np.arange(len(t))
        base = np.interp(i, i[::4], np.where(np.isfinite(b), b, 1e6))
        base[base > FAR] = np.inf
        ok = np.isfinite(base)
        R = np.full((len(HIGH), len(t)), np.inf)                  # how far behind (+) or before (-) the concrete's face
        if not ok.any():
            continue
        A = P[ok] + d[ok] * (base[ok] - 0.3)[:, None]
        for j, h in enumerate(HIGH):
            R[j, ok] = W.first(A + [0, h, 0], d[ok], DEEP[1] + 0.35) - 0.3
        post = ok & (R > DEEP[0]) & (R < DEEP[1])                 # something just behind the face at this height
        gap = ok & (R >= DEEP[1])                                 # nothing there
        at = np.zeros(len(t), bool)
        for p, g in zip(post, gap):
            on = np.where(p[1:] & g[:-1])[0] + 1                  # a post begins after a gap
            for q in np.split(on, np.where(np.diff(on) * STEP > APART)[0] + 1) if len(on) else []:
                if len(q) >= POSTS:
                    at[max(q[0] - int(APART / STEP), 0):q[-1] + int(APART / STEP)] = True
        at &= ok
        # only along a face that runs on: a jump of the base is another wall
        jump = np.r_[False, np.abs(np.diff(np.where(ok, base, 0))) > 0.12]
        cut = np.where(~at | jump)[0]
        for run in np.split(np.arange(len(t)), cut):
            run = run[at[run]]
            if len(run) * STEP < 3.0:
                continue
            k = np.unique(np.r_[run[::8], run[-1]])
            A = P[k] + d[k] * (base[k] - 0.01)[:, None]
            lo, hi = A + [0, LOW - 0.1, 0], A + [0, HIGH[-1] + 0.1, 0]
            Q = np.concatenate([np.stack([lo[:-1], lo[1:], hi[1:]], 1), np.stack([lo[:-1], hi[1:], hi[:-1]], 1)])
            out += [Q, Q[:, ::-1]]
            metres += len(run) * STEP
    if not out:
        return none
    log(f"  walls: {metres:.0f} m of barrier have an open slot with posts in it above the concrete: closed level with the concrete (a car "
        "sliding along the wall caught on every post)")
    return np.concatenate(out)
