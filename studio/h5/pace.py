"""The AI's target speeds on a road course, the way Heat 5's own Cup laps drive.

The game's AI brakes where its ghost lap slows down, so the ghost's braking decides whether the AI is brave or timid. Until 1.0.5 ours
braked at a flat 9 - 12 m/s2 from the end of the straight to the corner. Heat 5's laps hit 14 - 18 m/s2 at speed (downforce) and trail
off as the car turns in. This is one grip budget for the whole lap: grip grows with speed, and what the corner takes is not there for
the brakes or the throttle (friction ellipse).

ROAD is one fit to Heat 5's seven road courses (Canadian Tire, Charlotte Roval, Indianapolis road course, Mid-Ohio, Road America,
Sonoma, Watkins Glen; 2026-12-23). Fitted on six and tried on the seventh: lap time within 2.7 % (mean 1.7), speeds within 4.5 % rms (5.5 before),
strong braking 14.2 - 17.5 m/s2 against the real 13.8 - 17.2 (11.4 - 13.6 before).
"""
import math

import numpy as np

G = 9.81
ROAD = dict(mu0=1.2371, mu_v2=1.64e-4, acc0=6.643, power=256.5, drag=2.574e-4, brake=0.862, ellipse=2.306, vmax=87.97)


CREST_G = 0.65          # Heat 5's own tracks: at most 0.55 g over a crest at the AI's speed


def crest_speed(P, seg):
    """The speed (m/s) at which each point of the line would take CREST_G off the cars' weight: over a sharp crest they go light, turn
    round where they land and the field runs into them (Black Cat County: 1.25 g at 64 m/s, cars standing there in 5 races of 6)."""
    from scipy.ndimage import gaussian_filter1d
    ds = max(float(np.median(seg)), 0.1)
    y = gaussian_filter1d(P[:, 1], 6.0 / ds, mode="wrap")
    k = -(np.roll(y, -1) - 2 * y + np.roll(y, 1)) / ds ** 2
    return np.sqrt(CREST_G * G / np.maximum(k, 1e-6))


def road_lap(P, bank=None, prm=ROAD):
    """Speed (m/s) at each point of a closed line sampled about every metre; bank = tan(banking) helping the turn"""
    from ..geometry import curvature_radius
    P = np.asarray(P, np.float64)
    n = len(P)
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    k = 1.0 / np.maximum(curvature_radius(P, True, max(2, int(round(15.0 / max(float(np.median(seg)), 0.1))))), 1.0)
    gr = np.clip((np.roll(P[:, 1], -1) - P[:, 1]) / np.maximum(seg, 1e-6), -0.15, 0.15)
    w = min(10, n // 4)
    gr = np.convolve(np.r_[gr[-w:], gr, gr[:w]], np.ones(2 * w + 1) / (2 * w + 1), "valid")
    tb = np.zeros(n) if bank is None else np.clip(np.asarray(bank, np.float64), -0.1, 0.3)
    mu0, mv, acc0, pw, dr, kb, ex, vmax = (prm[x] for x in ("mu0", "mu_v2", "acc0", "power", "drag", "brake", "ellipse", "vmax"))
    v = np.full(n, 30.0)
    for _ in range(25):
        a = (mu0 + mv * v * v) * G + G * tb
        v = 0.5 * v + 0.5 * np.minimum(vmax, np.sqrt(np.maximum(a, 1.0) / np.maximum(k, 1e-6)))
    v = np.minimum(v, np.maximum(crest_speed(P, seg), 15.0))
    v, k, tb, gr, seg = v.tolist(), k.tolist(), tb.tolist(), gr.tolist(), seg.tolist()

    def left(a, u, grip):
        """share of the grip the corner leaves"""
        r = min(abs(u * u * k[a] - G * tb[a]) / grip, 1.0)
        return max(1.0 - r ** ex, 0.0) ** (1.0 / ex)

    for _ in range(2):
        for q in range(2 * n):
            a, b = q % n, (q + 1) % n
            u = v[a]
            x = min(acc0, pw / max(u, 1.0) - dr * u * u) * left(a, u, (mu0 + mv * u * u) * G) - G * gr[a]
            v[b] = min(v[b], math.sqrt(max(u * u + 2 * x * seg[a], 4.0)))
        for q in range(2 * n, 0, -1):
            a, b = q % n, (q - 1) % n
            u = v[a]
            grip = (mu0 + mv * u * u) * G
            x = max(kb * grip * left(a, u, grip) + G * gr[b], 0.3)
            v[b] = min(v[b], math.sqrt(u * u + 2 * x * seg[b]))
    return np.array(v)


# Ovals: one fit to the Cup laps of Heat 5's 23 ovals, Martinsville to Talladega (2026-12-23). Until 1.0.6 the speeds came from the one
# base track a port is built on, and the lap depended on which one that was (Darlington: 34.7 s on Gateway, Heat 5's own runs 30.0).
# Fitted on 22 and tried on the 23rd: lap time off by 2.0 % on average (14.6 % the old way).
OVAL = dict(grip=13.221, grip_v2=-0.271e-4, acc0=9.732, drag=6.969e-4, brake=11.862, vmax=85.77)


def oval_lap(P, bank=None, prm=OVAL):
    """Speed (m/s) at each point of a closed oval line sampled about every metre; bank = tan(banking) helping the turn"""
    from .gamedata import curvature
    P = np.asarray(P, np.float64)
    n = len(P)
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    k = np.maximum(curvature(P), 1e-6)
    gr = (np.roll(P[:, 1], -1) - P[:, 1]) / np.maximum(seg, 1e-6)
    tb = np.zeros(n) if bank is None else np.clip(np.asarray(bank, np.float64), -0.3, 0.6)
    v = np.full(n, 60.0)
    for _ in range(12):
        mu = (prm["grip"] + prm["grip_v2"] * v * v) / G
        v = 0.5 * v + 0.5 * np.minimum(np.sqrt(np.maximum(G * (mu + tb), 1.0) / np.maximum(1 - mu * tb, 0.2) / k), prm["vmax"])
    v, seg, gr = v.tolist(), seg.tolist(), gr.tolist()
    for _ in range(2):
        for q in range(2 * n):
            a, b = q % n, (q + 1) % n
            x = max(prm["acc0"] - prm["drag"] * v[a] ** 2 - G * gr[a], 0.0)
            v[b] = min(v[b], math.sqrt(v[a] ** 2 + 2 * x * seg[a]))
        for q in range(2 * n, 0, -1):
            a, b = q % n, (q - 1) % n
            v[b] = min(v[b], math.sqrt(v[a] ** 2 + 2 * max(prm["brake"] + G * gr[b], 0.5) * seg[b]))
    return np.array(v)


BREAK = 0.09             # the banking ends where the surface drops this much less per metre than under the line (5 degrees)
LOWER = 1.5              # m lower than the recorded laps ever went


def racing_inside(R, Lv, inside, lefts, rights, height, reach=24):
    """How far the arc may go to the inside of the line, per station: not off the banking onto the apron, which many tracks give the same
    surface as the road, and no nearer to the inside than the recorded laps ever went by the outer edge (aa_North_Wilkesboro: the arc ran a
    whole corner 6 m down on the infield's paving, 11 m from the recorded line). inside = +1 where that is on the left."""
    from scipy.ndimage import median_filter, minimum_filter1d
    n = len(R)
    most = np.where(inside > 0, lefts, rights).astype(float)
    for i in range(0, n, 5):
        h = [height(R[i] + Lv[i] * inside * o, R[i][1] + 1.5) for o in range(-3, reach + 1)]
        if any(x is None for x in h[:5]):
            continue
        bank = (h[0] - h[4]) / 4.0                                   # the drop per metre towards the inside, under the line
        end = reach
        for o in range(0, reach - 1):                                # over 2 m each, from the line on
            a, b = h[o + 3], h[o + 5]
            if a is None or b is None or bank - (a - b) / 2.0 > BREAK:
                end = o
                break
        most[i:i + 5] = np.minimum(most[i:i + 5], end + 2.0)         # oval_arc keeps its 2 m from this edge
    out = np.where(inside > 0, rights, lefts)                        # to the outer edge
    low = float(np.percentile(median_filter(out, 31, mode="wrap"), 98)) + LOWER
    most = np.minimum(most, np.maximum(low - out, 0.0) + 2.0)
    return minimum_filter1d(median_filter(most, 15, mode="wrap"), 11, mode="wrap")


def oval_arc(R, Lv, lefts, rights, room=2.0, step=8):
    """Offset (m, + = left) that makes a closed oval line one steady arc per corner: the smoothest line that keeps `room` from both edges.
    Some recorded AC lines dive in, open up and pinch again (aa_darlington: 88 m radius where Heat 5's own line holds 155)."""
    from scipy.optimize import lsq_linear
    n = len(R)
    m = max(n // step, 12)
    idx = (np.arange(m) * n / m).astype(int)
    P, N = np.asarray(R)[idx][:, [0, 2]], np.asarray(Lv)[idx][:, [0, 2]]
    I = np.arange(m)
    D = np.zeros((m, m))
    D[I, I], D[I, (I + 1) % m], D[I, (I - 1) % m] = -2, 1, 1
    A = np.vstack([D * N[:, 0], D * N[:, 1], 0.002 * np.eye(m)])
    b = -np.r_[D @ P[:, 0], D @ P[:, 1], np.zeros(m)]
    hi = np.maximum(np.asarray(lefts)[idx] - room, 0.0) + 1e-3
    lo = -np.maximum(np.asarray(rights)[idx] - room, 0.0) - 1e-3
    return np.interp(np.arange(n), np.r_[idx, n], np.r_[(x := lsq_linear(A, b, (lo, hi)).x), x[:1]])


ARC_GAIN = 0.055         # Heat 5's, NR2003's and most AC ovals gain 0 - 4 % (left alone), a line that pinches in the corners 6 - 16 %


def lap_time(P, v):
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    return float((seg / np.maximum((v + np.roll(v, -1)) / 2, 0.5)).sum())

