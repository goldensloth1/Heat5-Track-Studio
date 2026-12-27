"""Heat 5's place on the racing line while a car is on pit road.

The game keeps, for every AI car, the point of the racing line it is at, also while the car drives down pit road. There that place only
moves on: from a point to the next while the car is ahead of the next one (seen along that point's own direction), and only while it is
within 200 m. Where the pit road leaves out a corner in which the track turns back (Spa: the Bus Stop; the last corner of Curitiba and
Paul Ricard) the car never gets ahead of the points in it. The place stands there, and once the car is out of the pits it turns round and
drives back up the track to it, against the race (92 - 143 times in 25 minutes). Nothing in a track's data moves that place (the game
makes the points' directions itself, from where they are), so for such a track slot.txt says line_search = 1 and the TrackAI plugin has
the physics look for the place again when a car leaves the pits."""
import math
import numpy as np

REACH = 200.0          # Heat 5 leaves the place alone beyond this
STEPS = 50             # points it goes on in one update at the most
LOST = 60.0            # so far from the car at the pit road's end the place counts as lost


def _unit(a):
    return a / np.maximum(np.hypot(a[:, 0], a[:, 1]), 1e-9)[:, None]


def step(P, T, i, p):
    """one update of the place (a car on pit road)"""
    if math.hypot(*(p - P[i])) > REACH:
        return i
    j, n = i, len(P)
    for _ in range(STEPS):
        if (p - P[j]) @ T[j] <= 0:
            return i
        q = (j + 1) % n
        if (p - P[q]) @ T[q] <= 0:
            return j
        j = q
    return i


def behind(line, lane):
    """line: the racing line's points (n, 3), lane: the pit road's middle (m, 3), a metre apart -> how far that place is from the car at
    the pit road's end, the worst of a car in the middle and 2 m to either side"""
    P, Q = np.asarray(line, float)[:, [0, 2]], np.asarray(lane, float)[:, [0, 2]]
    T = _unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    N = _unit(np.gradient(Q, axis=0))[:, ::-1] * [-1, 1]
    worst = 0.0
    for side in (-2.0, 0.0, 2.0):
        W = Q + N * side
        i = int(np.argmin(((P - W[0]) ** 2).sum(1)))
        for p in W:
            i = step(P, T, i, p)
        worst = max(worst, float(np.hypot(*(P[i] - W[-1]))))
    return worst
