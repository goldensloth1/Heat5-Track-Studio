"""Project racing line / pits / S/F -> Heat 5 gameplay data (Heat 5 frame) in <project>/build/h5/gameplay.json (+ gameplay.png).

The editor's data is the authority (line, edges, speeds, pit lane, stalls, S/F); the base track only supplies its conventions, measured
from its own extract (catalog.py): which side each zig-zag starts on, stall preference set and its order along the lane, banner frame,
ghost lap ratios between the leagues, flag distance. Rules learned in the hand-made ports:
- Centerline = zig-zag of edge points every 4 m from S/F; PitLine1 = zig-zag every 2 m (MGICenterline).
  A real hairpin is not a kink (centre_edges): the racing line's own steady turn may be over 25 deg a node, a single node out of
  line may not; the inside edge stays short of the corner's own centre (half width / radius <= 0.65; stock <= 0.64).
- Ghosts 10 Hz per league, y = surface + 0.244 m; the Cup lap comes from a point-mass model calibrated on the base's own Cup ghost
  (heat5-lagunaseca ls_data / heat5-dover-kart dk_data), the editor's speed shape kept; Xfinity / Truck by the base's ratios.
  settings.line_lap_target (Cup lap, s) and settings.ai_pace override.
- Stall `position` = 4 m beyond the car spot (towards the crew side), forward = lane direction; banners in the base's frame.
- WallEntry1 / WallExit1: boxes from the racing surface out across the pit lane where the lane is clear of the racing surface; no
  ghost sample inside (asserted); each must cut the pit lane (else physimpl panics "Can't find intersection for pit"). They mark
  the pit road itself (speed limit): at the ends of the source's own pit road when the project knows them (pit.zone), which on
  Heat 5's own tracks is 21 - 281 m before the first stall and 7 - 74 m after the last one, never at the ends of the run-in / out.
- The S/F line must cross the centre line. A pit lane that passes S/F must be crossed by it too, the entry wall before the exit wall
  along the lane (the S/F crossing lies between them on 29 of Heat 5's tracks and 83 m after the exit wall on Talladega), and Heat
  5's lonidx check must pass on both sides of that crossing (Kart Dover 0.1.0 / 0.1.1 crashed on load without it): the count starts
  again at the pit node on the S/F line (FUN_180016b00 / FUN_180015d60), so that line has to cross the pit lane where the nearest
  centre node becomes node 0 (sf_wrap_gap).
- A pit lane that never passes S/F (pits outside the track or in the infield away from the line: Chili Bowl, Wall Stadium) needs no
  crossing: physimpl then checks the lonidx over the whole lane, so the lane must lie inside one lap (entry after S/F, exit before it).
  Heat 5's own Bristol is built that way (PitLine2: entry 54 m after S/F, exit 12 m before it, never crossed by its 40 m S/F line).
- Every stall within 18 m of a pit node ("mapping longitude to pit stall fails").
"""
import json
import math
import os

import numpy as np

from . import catalog as CAT
from . import dirt as DIRT
from . import linemark
from . import pitwarn
from . import stalls as STALL
from .. import pitroom as PITROOM
from .common import Ground, game_drops, left_of, lonidx, lonidx_drops, near, seg_cross, seg_hits, tangents, to_h5

GHOST_DY = 0.244
LEAGUES = {0: "Cup", 1: "Xfinity", 2: "Truck"}


class DataError(RuntimeError):
    pass


FLAT_GRIP = 18.0        # m/s2, a Cup car's cornering grip, for the gearing on bases that never leave flat out
GEAR_VMAX = 1.35        # top-speed cap lifted this much for the gearing estimate (both tracks alike)
PACE_CLEAR = 3.0         # m from the edge of the AI's lanes to the middle of the standing pace car
PACE_JOIN = 20.0         # m before the place where the lane is on the track
PACE_LEAST = 2.7         # m, the same when there is no better place
PACE_OUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)      # m deeper in than the stalls the pace car may stand to be out of the way
PACE_PASS = 3.0          # m from the pit lane's middle to the standing pace car: cars leaving their stalls drive past it there
MIN_FIELD = 20           # the field a pit lane should have room for at the least
PADDOCK_FIELD = 16       # and the least on pavement where a paddock's pit lane had to be brought nearer to the track
LEAST_FIELD = 12         # with room for fewer stalls than this the pit lane must be lengthened (Jyllandsringen has 19: a race of 19)

# Heat 5's centre line (MGICenterline.CreateLinePoints + physimpl's centre line loader; the 30 base tracks measured 2026-12-23,
# work/agents/hairpin-kink/NOTES.md). The game makes its own nodes from the zig-zag (3 m or more apart on most bases) and places
# every car between the lines across the track through two neighbouring nodes. On the inside of a bend those lines meet at the
# centre line's own radius: the inside half of the track has to stay well short of it. Nothing in the game limits how tight a
# corner may be. Stock, as the game's own nodes come out: tightest centre line radius 12.8 m (Indianapolis road course), half width
# / radius at most 0.64 (Sonoma's hairpin, Indianapolis road course), widest track 27 m; tightest Cup ghost line 17.8 m radius.
KINK_DEG = 25.0          # centre line turn at one 4 m node the build has always accepted without a second look
EXCESS_DEG = 6.0         # ...more is fine in a real corner: as long as the centre line turns no more than this beyond the racing line
TIGHT_DEG = 36.0         # 4 m of a 6.4 m radius circle: no car turns tighter (wheelbase 2.8 m), so more is a broken line
# half width / centre line radius of a corner: over FIX (more than any stock corner) the inside edge is pulled in to AIM; the build
# stops over MAX (at 1 the inside edge points of the zig-zag stand still or run backwards)
FOLD_AIM, FOLD_FIX, FOLD_MAX = 0.60, 0.65, 0.85
STOCK_WIDEST = 27.0      # m: no stock track is wider (26.8 m, Indianapolis road course); see runoff_road
STEP = 4                 # m between centre zig-zag pairs


def turn_deg(P):
    """Heading change (deg, x/z) at every node of the closed polyline P: between the segment that arrives and the one that leaves."""
    d = (np.roll(P, -1, 0) - P)[:, [0, 2]]
    h = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    return (h - np.roll(h, 1) + 180) % 360 - 180


def centre_check(R, Lv, lefts, rights):
    """What Heat 5 gets from these edges, per zig-zag pair: dict of
    mid = centre line turn at the node (deg, + = to the right), line = the racing line's turn there (deg), radius = the centre
    line's (m),
    fold = half width / centre line radius of the racing line's own corner: with the line's radius r there, a m of track inside the
    line and b m outside, (a + b) / 2 over r + (b - a) / 2. At 1 the inside edge reaches the corner's centre, where the lines across
    the track through the game's nodes meet; 99 = past it,
    kink = the centre line turns more than KINK_DEG there and it is not a real corner. A real corner is one the racing line itself
    takes: the nodes before and after turn the same way at least half as much, the centre line turns no more than EXCESS_DEG beyond
    the line (centre line nodes sit on the line's normals: in a constant corner both turn exactly alike, so any difference comes from
    the edges moving in or out), and nothing turns more than TIGHT_DEG."""
    line = R[::STEP]
    mid = (R + Lv * ((lefts - rights) / 2)[:, None])[::STEP]
    dl, dm = turn_deg(line), turn_deg(mid)
    seg = np.linalg.norm((np.roll(mid, -1, 0) - mid)[:, [0, 2]], axis=1)
    sp = np.maximum((seg + np.roll(seg, 1)) / 2, 1e-3)
    a, b = np.where(dl > 0, rights[::STEP], lefts[::STEP]), np.where(dl > 0, lefts[::STEP], rights[::STEP])
    den = STEP / np.maximum(np.radians(np.abs(dl)), 1e-6) + (b - a) / 2
    fold = np.where(den > 1e-3, (a + b) / 2 / np.maximum(den, 1e-3), 99.0)
    pv, nx = np.roll(dl, 1), np.roll(dl, -1)
    steady = (pv * dl > 0) & (nx * dl > 0) & (np.minimum(np.abs(pv), np.abs(nx)) >= 0.5 * np.abs(dl))
    corner = steady & (np.abs(dm - dl) <= EXCESS_DEG) & (np.abs(dm) <= TIGHT_DEG) & (np.abs(dl) <= TIGHT_DEG)
    return dict(mid=dm, line=dl, fold=fold, radius=sp / np.maximum(np.radians(np.abs(dm)), 1e-6), kink=(np.abs(dm) > KINK_DEG) & ~corner)


def unfold(R, Lv, lefts, rights):
    """Edges pulled in where the track would be wider than its own corner (centre_check's fold over FOLD_FIX):
    (a + b) / 2 <= aim (r + (b - a) / 2)  <=>  a <= (2 aim r - (1 - aim) b) / (1 + aim), with r the tightest of the nodes around.
    Only the inside edge moves; 2 m of it is always left, and if that is still too much for the corner the outside comes in too.
    Gentler corners and the outside of corners are never touched. The cut starts before the corner and ends after it, never steeper
    than 1 m in 2 m of lap (the centre line moves half of that sideways), so it makes no kink of its own."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    n = len(R)
    dl = np.radians(turn_deg(R[::STEP]))
    node = (np.arange(n) + STEP // 2) // STEP % len(dl)                             # nearest node of every 1 m station
    # 1/m, to the right and to the left: the tightest of the nodes around
    right, left = (maximum_filter1d(np.maximum(v, 0)[node], 2 * STEP + 1, mode="wrap") / STEP for v in (dl, -dl))

    def ease(cut, room):
        if not cut.any():
            return cut
        top = maximum_filter1d(cut, 4 * STEP + 1, mode="wrap")
        ramp = top.copy()
        for d in range(1, min(int(top.max() / 0.5) + 1, n // 2)):
            ramp = np.maximum(ramp, np.maximum(np.roll(top, d), np.roll(top, -d)) - 0.5 * d)
        return np.minimum(np.maximum(gaussian_filter1d(ramp, STEP, mode="wrap"), cut), room)
    for aim in (FOLD_AIM, 0.5, 0.4, 0.3):
        l2, r2 = np.array(lefts, np.float64), np.array(rights, np.float64)
        for inside, outside, bend in ((r2, l2, right), (l2, r2, left)):
            r = 1.0 / np.maximum(bend, 1e-4)
            cap = (2 * aim * r - (1 - aim) * outside) / (1 + aim)
            inside -= ease(np.clip(inside - np.maximum(cap, 2.0), 0, None), np.maximum(inside - 2.0, 0))
            cap = (2 * aim * r - (1 + aim) * inside) / (1 - aim)         # the outside, where 2 m inside is still too much
            outside -= ease(np.clip(outside - np.maximum(cap, 2.0), 0, None), np.maximum(outside - 2.0, 0))
        if centre_check(R, Lv, l2, r2)["fold"].max() <= FOLD_FIX:
            break
    return l2, r2


def runoff_road(lefts, rights):
    """The real road's width (m) when a quarter of the lap or more is wider than any stock track (paved run-off counted as racing
    surface: Bahrain, 82 % of the lap over 27 m, 60 m at turn 1), else None. The real road is what is left where there is no
    run-off: the median width of the stretches that are no wider than a track (Bahrain: 15.8 m; the real one is 15 m).
    Only asked when the edges as they are don't work (centre_edges): wide ovals and dirt tracks are wider than 27 m too."""
    tot = lefts + rights
    wide = tot > STOCK_WIDEST
    if wide.mean() < 0.25:
        return None
    return float(np.median(tot[~wide])) if (~wide).mean() >= 0.03 else 16.0


def edge_ladder(R, Lv, lm, rm):
    """The smoothing ladder for spike-free edges lm / rm -> (cap, lefts, rights, check, metres pulled in by unfold, plain).
    plain = the edges worked as the build has always made them: smoothed only, nothing over KINK_DEG, no corner wider than itself."""
    from scipy.ndimage import gaussian_filter1d

    def level(sig, cap=None, fix=True):
        lefts, rights = gaussian_filter1d(lm, sig, mode="wrap"), gaussian_filter1d(rm, sig, mode="wrap")
        if cap:
            lefts, rights = (gaussian_filter1d(np.minimum(w_, cap), 6, mode="wrap") for w_ in (lefts, rights))
        chk = centre_check(R, Lv, lefts, rights)
        if not fix or chk["fold"].max() <= FOLD_FIX:
            return cap, lefts, rights, chk, 0
        l2, r2 = unfold(R, Lv, lefts, rights)
        return cap, l2, r2, centre_check(R, Lv, l2, r2), int(((lefts - l2 > 0.1) | (rights - r2 > 0.1)).sum())

    def fine(t):
        return not t[3]["kink"].any() and t[3]["fold"].max() <= FOLD_MAX
    # as the build has always done it: smoothed harder until nothing is over the old limit
    for sig in (6, 12, 20, 32):
        if np.abs(level(sig, fix=False)[3]["mid"]).max() <= KINK_DEG:
            t = level(sig)
            if np.abs(t[3]["mid"]).max() <= KINK_DEG and fine(t):
                return *t, t[4] == 0
            break
    # real corners over the old limit: the least smoothed edges without a kink; last resort, as before: every edge capped
    tried = [level(sig, cap) for sig, cap in ((6, None), (12, None), (20, None), (32, None), (12, 14.0), (20, 10.0), (32, 8.0), (32, 6.0))]
    return *next((t for t in tried if fine(t)), tried[3]), False


def centre_edges(R, Lv, lefts_raw, rights_raw):
    """Left / right edge distances from the 1 m racing line for the centre zig-zag -> (lefts, rights, check, notes).
    Spikes out (median 15 m), then smoothed, as in the Kart Dover port: a width step of a few metres between two line points kinks
    the centre midline, and Heat 5's AI follows that midline; smoothed harder (6 -> 32 m) while the midline still kinks. A real
    hairpin is not a kink (Monaco's: the racing line itself turns 26 deg in 4 m, 9 m radius; centre_check tells them apart).
    Where the edges would make the track wider than its own corner the inside edge comes in (unfold). When the edges don't work as
    they are and most of the lap is wider than any stock track, they hold paved run-off: then they are narrowed to the real road
    around the line (runoff_road). Last resort, as before: every edge capped at 14 / 10 / 8 / 6 m."""
    from scipy.ndimage import median_filter
    lm, rm = median_filter(lefts_raw, 15, mode="wrap"), median_filter(rights_raw, 15, mode="wrap")
    notes = []
    cap, lefts, rights, chk, n_fold, plain = edge_ladder(R, Lv, lm, rm)
    road = None if plain else runoff_road(lm, rm)
    if road:
        # no telling where the road's own edges are under the run-off: the road's width, from the edge that is nearer than that
        # (a real one), else centred on the racing line
        over = (lm + rm) > 1.25 * road
        full = float(np.ceil(road))
        notes.append(f"track edges: {((lm + rm) > STOCK_WIDEST).mean() * 100:.0f}% of the lap is wider than any stock Heat 5 track "
                     f"({STOCK_WIDEST:.0f} m) and the edges kink the centre line or reach a corner's own centre: paved run-off is "
                     f"counted as track. The road is {road:.1f} m wide where there is none; where the edges are over "
                     f"{1.25 * road:.0f} m apart ({over.mean() * 100:.0f}% of the lap) the track is made {full:.0f} m wide: from "
                     "the nearer edge, or centred on the racing line where both are far")
        cap, lefts, rights, chk, n_fold, plain = edge_ladder(
            R, Lv, np.where(over, np.minimum(lm, np.maximum(full / 2, full - rm)), lm),
            np.where(over, np.minimum(rm, np.maximum(full / 2, full - lm)), rm))
    if n_fold:
        notes.append(f"track edges: pulled in over {n_fold} m on the inside of corners, where the track would be wider than the corner "
                     f"itself (Heat 5 can't place a car on the inside of such a corner)")
    if cap:
        notes.append(f"track edges capped at {cap:.0f} m a side: wide paved run-off kinked the midline")
    k = int(np.argmax(np.abs(chk["mid"])))
    if abs(chk["mid"][k]) > KINK_DEG and not chk["kink"].any():
        notes.append(f"tight corner {k * STEP} m from S/F: the centre line turns {abs(chk['mid'][k]):.0f} deg in {STEP} m ("
                     f"{chk['radius'][k]:.1f} m radius; the racing line {abs(chk['line'][k]):.0f} deg), half width / radius "
                     f"{chk['fold'][k]:.2f}. Tighter than any stock Heat 5 corner (12.8 m, Indianapolis road course): kept as it is")
    return lefts, rights, chk, notes


def centre_problem(chk, wd):
    """What stops the build in centre_edges' result (None = nothing): a kink in the racing line, edges that kink the centre line, or
    a corner tighter than the track is wide."""
    if chk["kink"].any():
        k = int(np.argmax(np.where(chk["kink"], np.abs(chk["mid"]), 0)))
        dm, dl = abs(chk["mid"][k]), abs(chk["line"][k])
        if dl > KINK_DEG or dm - dl <= EXCESS_DEG:
            return (f"the racing line kinks ({max(dm, dl):.0f} deg in {STEP} m near {k * STEP} m from S/F): smooth the line "
                    "(Racing line step)")
        return (f"the track edges jump near {k * STEP} m from S/F and kink Heat 5's centre line ({dm:.0f} deg in {STEP} m, the racing "
                f"line turns {dl:.0f} deg there): even the edges out (Racing line step)")
    if chk["fold"].max() > FOLD_MAX:
        k = int(np.argmax(chk["fold"]))
        return (f"the corner {k * STEP} m from S/F is tighter than the track is wide there ({wd[k * STEP]:.0f} m wide, the racing line "
                f"turns {abs(chk['line'][k]):.0f} deg in {STEP} m): Heat 5 can't place cars on the inside of it. Bring the edges in there "
                "(Racing line step)")
    return None


PORT_PACE = 1.02         # road courses: the AI's target lap this much quicker than the model's (its error is 1.7 %: never a slow AI)
AI_CUT = 40.0             # m2: the AI's cut inside its line in a corner = this / radius (road courses)
TIGHTEST_STOCK = 12.8    # m radius: the tightest corner of any Heat 5 track (Indianapolis road course)
AI_CUT_MAX = 2.5         # m, the most of it that is allowed for
APEX_ROOM = 1.2           # m between lane and wall on the inside of corners under 40 m radius (none over 120 m)
DIRT_INSIDE, DIRT_LANE = 8.0, 2.0         # m inside wall to racing line / to the lane's edge on dirt ovals: Heat 5's own have 8 - 13 / 1.4 - 10
LINE_WALL_ROAD, LINE_WALL_OVAL = 1.5, 1.2     # m from the racing line to the nearest wall: Heat 5's own lines keep 1.3 - 3.9 / 1.2 - 2.1
SF_WRAP_TOL = 1.5        # m along the pit lane between the S/F crossing and Heat 5's lap wrap that is always safe (sf_wrap_gap)


def crossings(P, a, b):
    """Where segment a-b crosses polyline P (x / z): [(k + t, u)] with k + t the place along P (segment k, 0..1 along it) and u = 0..1
    along a-b, sorted by u."""
    P = np.asarray(P, np.float64)
    if len(P) < 2:
        return []
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    p_, r_ = P[:-1][:, [0, 2]], (P[1:] - P[:-1])[:, [0, 2]]
    q_, s_ = a[[0, 2]], (b - a)[[0, 2]]
    den = r_[:, 0] * s_[1] - r_[:, 1] * s_[0]
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    d = q_ - p_
    t = (d[:, 0] * s_[1] - d[:, 1] * s_[0]) / den
    u = (d[:, 0] * r_[:, 1] - d[:, 1] * r_[:, 0]) / den
    sel = ok & (t >= -1e-9) & (t <= 1 + 1e-9) & (u >= 0) & (u <= 1)      # a line through a vertex of P counts (the S/F line runs
    return sorted(((float(k + min(max(t[k], 0.0), 1.0)), float(u[k])) for k in np.where(sel)[0]), key=lambda x: x[1])   # through node 0)


def track_dir(Mc, at=None, back=8.0):
    """Unit x / z direction in which the centre midline (closed, node 0 at S/F) arrives at point `at` near node 0 (node 0 itself by
    default), over the last `back` m: Heat 5 thins the nodes of straights (physimpl FUN_180016010, up to 24 m apart), so the node
    before its node 0 lies about that far back."""
    Mc = np.asarray(Mc, np.float64)
    X = Mc[0] if at is None else np.asarray(at, np.float64)
    ahead = (Mc[1] - Mc[0])[[0, 2]]
    for k in range(1, len(Mc)):
        v = (X - Mc[-k])[[0, 2]]
        if np.linalg.norm(v) >= back and float(v @ ahead) > 0:
            return v / np.linalg.norm(v)
    return ahead / max(np.linalg.norm(ahead), 1e-9)


def sf_span(over_pit, road, cos=1.0):
    """Length of the S/F line from its end at the road's far edge: across the whole pit lane (+ 3 m), and never short of the road's
    other edge. Where the pit lane lies ON the road at the line (pits outside a short oval, the lane merging along the outside wall),
    a line that stopped 3 m past the lane ended in the middle of the road: the inside row of the start never crossed it, and those
    cars swerved into the infield and stopped (Illiana: 18 to 31 of 35 cars, every race)."""
    return max(over_pit + 3.0, road / max(cos, 0.5) + 0.5)


def sf_wrap_gap(Mc, PMp, a, b, back=8.0):
    """Metres along the pit lane from where the S/F line a-b crosses it to where Heat 5's lap count wraps on it (+ = the wrap comes
    later), or None when the line misses the centre line or the pit lane. back = how far behind its node 0 Heat 5's centre node
    before it is taken to lie (track_dir).

    Heat 5 moves a centre node onto the S/F line (its node 0) and gives every pit node the number of its nearest centre node
    (physimpl FUN_180013b60): a pit node counts as past node 0 once it is past the line through node 0 square to the centre line
    arriving there. It checks that the numbers never drop along the pit lane, starting again at the pit node it moved onto the S/F
    line (FUN_180015d60, FUN_180016b00): a pit node between the two lines is on the wrong lap for its side, and the game panics
    ("pitlane lonidx seems to go in reverse") unless that node is the one it moved. Pit nodes end up 4 m or more apart (nodes under
    3 m are merged), so a gap under 2 m can only hold the moved node. An S/F line square to the racing line is not square to the
    track where the line runs across it (Autumn Hill 5.5 deg with the pit lane 36 m away = 3.5 m; Myrtle Beach 5.5 deg, 27 m)."""
    Mc, PMp = np.asarray(Mc, np.float64), np.asarray(PMp, np.float64)
    n = len(Mc)
    k = min(8, n // 3)
    loc = np.vstack([Mc[-k:], Mc[:k + 1]])
    cx = crossings(loc, a, b)
    px = crossings(PMp, a, b)
    if not cx or not px:
        return None
    c = min(cx, key=lambda x: abs(x[0] - k))[0]
    X = loc[int(c)] + (loc[min(int(c) + 1, len(loc) - 1)] - loc[int(c)]) * (c - int(c))
    p = track_dir(Mc, X, back)
    sp = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PMp[:, [0, 2]], axis=0), axis=1))]
    at = lambda f: float(np.interp(f, np.arange(len(sp)), sp))
    s_x = at(px[0][0])
    sd = (PMp[:, [0, 2]] - X[[0, 2]]) @ p
    best = None
    k0 = int(px[0][0])
    for j in range(max(0, k0 - 60), min(len(PMp) - 1, k0 + 60)):
        if (sd[j] < 0) != (sd[j + 1] < 0):
            s_w = at(j + (-sd[j] / (sd[j + 1] - sd[j])))
            if best is None or abs(s_w - s_x) < abs(best - s_x):
                best = s_w
    return None if best is None else best - s_x


def wrap_window(Mc, PMp, a, b, margin=0.5):
    """(from, to) in metres along the pit lane, measured from where the S/F line a-b crosses it, between which Heat 5's lap count
    may wrap; None when sf_wrap_gap has no answer. Heat 5 thins the centre line before it uses it (nodes within 1 deg of straight
    go, up to 24 m apart), so the node before its node 0 lies 3 - 24 m back, and where the centre line bends or wanders near the
    S/F line the direction to it, and with it the wrap, depends on which (Kansas: 1.35 deg, with the pit lane 112 m away 2.6 m;
    Autumn Hill 4.5 deg, 2.8 m)."""
    gaps = [g for g in (sf_wrap_gap(Mc, PMp, a, b, back) for back in (3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 24.0)) if g is not None]
    if not gaps:
        return None
    return min(0.0, min(gaps)) - margin, max(0.0, max(gaps)) + margin


def pit_pairs_at_sf(pitz, a, b, window):
    """The pit pairs to write: (pairs, node on the S/F line, pairs left out). Of the pairs inside `window` (wrap_window) only the
    one nearest to the S/F crossing stays.

    Heat 5 starts the pit lane's lap count again at ONE pit node, the end nearer to the S/F line of the pit segment that line
    crosses (physimpl FUN_180016b00), and panics when another node lies between the S/F line and the place where the count
    wraps. It only ever takes pit nodes away (those under 3 m from the one before), so with no second node of ours inside the
    window none of its own can be there either, wherever inside the window the wrap really is. Nothing is left out while the
    window is under 1 m to either side, which is every track whose S/F line crosses the pit lane where the count wraps."""
    P = np.asarray(pitz, np.float64)
    PM = (P[0::2] + P[1::2]) / 2
    cx = crossings(PM, a, b)
    if not cx or window is None:
        return list(pitz), None, 0
    sp = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PM[:, [0, 2]], axis=0), axis=1))]
    rel = sp - float(np.interp(cx[0][0], np.arange(len(sp)), sp))
    on = int(np.argmin(np.abs(rel)))
    # The game makes its own nodes a quarter and three quarters of the way between two pairs (MGICenterline.CreateLinePoints): the next
    # pair has to stand 4 windows off, or its first quarter still lies inside (Kansas 2019, 1.0.6: pairs 2.6 m off, a node 1 m off =
    # 'pitlane lonidx seems to go in reverse' at race load)
    lo, hi = (4 * w if abs(w) > 1.0 else w for w in window)
    keep = ~((rel >= lo) & (rel <= hi))
    keep[on] = True
    out = [p_ for k in np.where(keep)[0] for p_ in (pitz[2 * k], pitz[2 * k + 1])]
    return out, int(keep[:on].sum()), int((~keep).sum())


def crosses_pit(Mc, PM, nodes, reach=10):
    """The centre node (of `nodes`: where the lap count jumps from and to) round which the track itself runs across the pit lane, or None
    (Chicago's street course bridges its own pit road)."""
    n = len(Mc)
    for c in nodes:
        for k in range(int(c) - reach, int(c) + reach):
            if seg_cross(PM, Mc[k % n], Mc[(k + 1) % n]) is not None:
                return int(c)
    return None


def lap_drops(center, pitz, snap):
    """Heat 5's pit-lane check on both sides of the pit node it moves onto the S/F line (node `snap`, where the count starts again
    from 0): (drops before it, wrong-lap nodes after it). A node after it still numbered from the end of the lap makes the next
    one drop by a whole lap."""
    before = lonidx_drops(center, pitz[:2 * max(snap, 0)])
    lo, n = lonidx(center, pitz[2 * (snap + 1):])
    nd = lo // 65535
    after = [int(j) + snap + 2 for j in np.where(nd[:-1] - nd[1:] > n // 2)[0]]
    if len(nd) and nd[0] > n // 2 and not after:
        after = [snap + 1]
    return before, after


def steps_back(center, pitz, snap):
    """Places after the S/F line (pit node `snap`) where the pit lane steps back along the track: [(pit node, from centre node,
    to centre node)]. Heat 5 panics on more than 5 of its own centre nodes; it thins ours (4 m apart) to as much as 24 m on
    straights and gentle bends, so more than 30 of ours is a certain panic and 6 - 30 may be one."""
    return [(k + snap + 1, a, b) for k, a, b in lonidx_drops(center, pitz[2 * (snap + 1):])]


def pit_zone(pit, PL, y_off, far=15.0):
    """(entry, exit) stations along the 1 m pit lane PL of the pit road's own ends (pit.zone, from the source: NR2003's speed limit
    lines), or None when the project has none or the lane was redrawn away from them."""
    z = (pit or {}).get("zone") or {}
    if not z.get("entry") or not z.get("exit"):
        return None
    out = []
    for q in (z["entry"], z["exit"]):
        q = to_h5(q, y_off)
        j = near(PL, q)
        if np.linalg.norm((PL[j] - q)[[0, 2]]) > far:
            return None
        out.append(j)
    return tuple(out) if out[0] < out[1] else None


# m between the pit entry / exit boxes and the first / last stall. From the entry box on Heat 5 holds everybody to the pit speed limit and
# takes the player's car over, at the exit box it gives it back. Its own tracks have them 46 - 105 m before the first stall (road courses up
# to 286 m) and 15 - 69 m after the last one, with 110 - 880 m of lane left to get up to speed. Right at the stalls (NR2003's speed limit
# lines on many tracks) cars came to the first boxes too fast and the field jammed there (Albacete: 28 of 63 got out, 185 of 186 with it 53 m
# before them); at the lane's very end (Assetto Corsa lanes) they came onto the track at the pit speed limit.
GATE_IN, GATE_OUT, GATE_OUT_MAX = 50.0, 20.0, 70.0
GATE_AWAY = 105.0        # m before the first stall, for a lane without the track's own speed limit lines


def tight_ends(PL, wall_v, wall_t, radius=22.0, near_=6.0):
    """Where the tight bends between walls of the 1 m pit lane end -> [(start, end)]. The entry box doesn't go into or right before one:
    the AI changes from the lane's middle to its line past the stalls there (Magione: 157 of 172 served and 116 s in the lane with the box
    in the bend at the pit entry, 250 of 254 and 46 s with it 20 m after)."""
    from scipy.ndimage import gaussian_filter1d
    from . import reach
    n = len(PL)
    if n < 60 or not len(wall_t):
        return []
    T = tangents(gaussian_filter1d(PL, 2.0, axis=0, mode="nearest"), closed=False)
    a = np.unwrap(np.arctan2(T[:, 2], T[:, 0]))
    k = np.zeros(n)
    k[5:-5] = np.abs(a[10:] - a[:-10]) / 10.0
    solid, N = reach.Walls(wall_v, wall_t), left_of(T)
    d = np.min([solid.first(PL + np.array([0, h, 0]), g * N, 20.0) for h in (0.35, 0.8) for g in (1.0, -1.0)], axis=0)
    j = np.where((k > 1.0 / radius) & (d < near_))[0]
    if not len(j):
        return []
    cut = np.where(np.diff(j) > 15)[0]
    parts = list(zip(np.r_[j[0], j[cut + 1]], np.r_[j[cut], j[-1]]))
    return [(int(x), int(y)) for x, y in parts if abs(a[min(y + 5, n - 1)] - a[max(x - 5, 0)]) > 0.6]


def side_steps(PL, reach_=20, turn=0.3, least=6.0):
    """Where the 1 m pit lane steps to one side and goes on the way it went -> [(start, end)] in stations: a turn of more than `turn` one
    way and back within 2 x `reach_` m, `least` m or more to the side"""
    from scipy.ndimage import gaussian_filter1d
    n = len(PL)
    if n < 4 * reach_:
        return []
    T = tangents(gaussian_filter1d(PL, 3.0, axis=0, mode="nearest"), closed=False)
    a = np.unwrap(np.arctan2(T[:, 2], T[:, 0]))
    j = np.arange(reach_, n - reach_)
    x, y = a[j] - a[j - reach_], a[j + reach_] - a[j]
    v = PL[j + reach_] - PL[j - reach_]
    side = np.abs((v * left_of(T)[j - reach_]).sum(1))
    k = j[(np.minimum(np.abs(x), np.abs(y)) > turn) & (x * y < 0) & (np.abs(x + y) < 0.5 * np.maximum(np.abs(x), np.abs(y))) & (side > least)]
    if not len(k):
        return []
    cut = np.where(np.diff(k) > 15)[0]
    return [(int(p - reach_), int(q + reach_)) for p, q in zip(np.r_[k[0], k[cut + 1]], np.r_[k[cut], k[-1]])]


def after_bends(want, s0, bends):
    """the entry box's place `want`, moved behind the last tight bend that is in its way where that leaves BEND_IN m to the first stall"""
    for x, y in bends:
        if x - 40 < want < y + BEND_OUT and y + BEND_OUT <= s0 - BEND_IN:
            want = y + BEND_OUT
    return want


BEND_OUT, BEND_IN = 20.0, 35.0      # m from the end of a tight bend to the entry box, and from there to the first stall


EXIT_TURN, EXIT_TURN_FAR = 0.6, 170      # radians within 28 m; m after the last stall


def past_turn(PL, last):
    """The station (1 m) after a sharp turn of the pit lane PL behind the last stall's station, or None. Heat 5's AI follows the pit lane to
    the exit box and then drives straight for the track: with the box before such a turn the cars cut across the grass and hit the wall on the
    far side of the track (Togliatti: 71 touches, none with the box after the turn)."""
    P = np.asarray(PL, np.float64)[:, [0, 2]]
    n = len(P)
    j = np.arange(n)
    c = P[np.minimum(j + 6, n - 1)] - P[np.maximum(j - 6, 0)]
    h = np.unwrap(np.arctan2(c[:, 0], c[:, 1]))
    turn = np.abs(h[np.minimum(j + 14, n - 1)] - h[np.maximum(j - 14, 0)])
    sharp = np.flatnonzero((turn > EXIT_TURN) & (j >= last) & (j <= last + EXIT_TURN_FAR) & (j < n - 20))
    if not len(sharp):
        return None
    k = int(sharp[-1])
    while k < n - 20 and turn[k] > EXIT_TURN / 3:
        k += 1
    return k


def wall_order(okk, n, j_sf, stalls_j, zone=None, first=3, bends=(), turn=None):
    """Stations of the 1 m pit lane to try for the entry and the exit wall box, best first: (entry, exit). okk = the stations clear
    of the racing surface, n = lane points, j_sf = the S/F crossing, stalls_j = (first, last) stall, zone = pit_zone().

    Neither right at the stalls nor, for the exit, far past them: GATE_IN ... GATE_AWAY.
    With the pit road's own ends known: the entry box at the clear place before the first stall that is nearest to the pit road's
    start, the exit box at the one after the last stall nearest to its end. NR2003's run-in and run-out are often clear of the
    racing surface for hundreds of metres (aprons): the first / last clear place put Coca Cola's exit box 1.26 km past its last
    stall and Ontario's entry box 444 m before its first, with the pit speed limit all the way. No clear place before the first
    stall (after the last): the first (last) clear place there is, as without the pit road's ends, so that as few stalls as can
    be lie outside the boxes (short tracks whose 43 stalls reach past NR2003's pit road: Chili Bowl, Wall Stadium, Slinger).
    Without them (Assetto Corsa lanes): at the distances Heat 5's own road courses have."""
    last = n - 4
    s0, s1 = stalls_j
    ok = [j for j in okk if first <= j <= last]
    if zone:
        zone = (after_bends(min(zone[0], s0 - GATE_IN), s0, bends), min(max(zone[1], s1 + GATE_OUT), s1 + GATE_OUT_MAX))
        ent = sorted([j for j in ok if j <= s0 - 2], key=lambda j: abs(j - zone[0])) + [j for j in ok if j > s0 - 2]
        ext = sorted([j for j in ok if j >= s1 + 2], key=lambda j: abs(j - zone[1])) + [j for j in reversed(ok) if j < s1 + 2]
    else:
        ent = sorted([j for j in ok if j <= s0 - 2], key=lambda j: abs(j - after_bends(s0 - GATE_AWAY, s0, bends))) + [j for j in ok if j > s0 - 2]
        ext = sorted([j for j in ok if j >= s1 + 2], key=lambda j: abs(j - (s1 + 2 * GATE_OUT))) + [j for j in reversed(ok) if j < s1 + 2]
    if turn is not None and any(j >= turn - 10 for j in ext):             # after a sharp turn behind the stalls (past_turn)
        after_ = sorted([j for j in ext if j >= turn - 10], key=lambda j: abs(j - turn))
        ext = after_ + [j for j in ext if j < turn - 10]
    return ent[:400], ext[:400]


# m from the track's edge to the lane's middle, and from the racing line to it, a pit box asks for: first as everywhere, then, where it would
# otherwise stand among the stalls, less and less (Heat 5's own go down to 3.1 m; the game only takes the point where the box cuts the pit lane)
GATE_ROOM = ((3.0, 0.0), (2.0, 0.0), (1.0, 4.0), (-99.0, 5.0), (-99.0, 4.0), (-99.0, 3.0))


def gate_places(gap, line, before=0, after=0, stalls_j=(0, 0)):
    """The 1 m lane stations a pit box may stand at: 3 m clear of the track, and before the first / after the last stall those with the
    room of step `before` / `after` of GATE_ROOM. gap / line = m from the lane's middle to the track's edge / the racing line."""
    def ok(j, k):
        return any(gap[j] >= g and line[j] >= l for g, l in GATE_ROOM[:k + 1])
    return [j for j in range(len(gap)) if ok(j, before if j <= stalls_j[0] - 2 else after if j >= stalls_j[1] + 2 else 0)]


def widen_gates(place, stalls_j):
    """place(before, after) -> (entry, exit) stations or None, tried with less and less room on the side where a stall lies outside the
    boxes. -> the (before, after) that leaves the fewest metres of stalls outside"""
    b = a = 0
    best = None
    while True:
        got = place(b, a)
        ent, ext = got if got else (stalls_j[1], stalls_j[0])
        out = (max(0, ent - stalls_j[0]), max(0, stalls_j[1] - ext))
        if best is None or sum(out) < best[0]:
            best = (sum(out), b, a)
        b2, a2 = b + (out[0] > 0), a + (out[1] > 0)
        top = len(GATE_ROOM) - 1
        b2, a2 = min(b2, top), min(a2, top)
        if (b2, a2) == (b, a):
            return best[1:]
        b, a = b2, a2


SF_GAP = 10.0            # m between the S/F line and the ends of a pit lane that stays inside one lap (Heat 5's Bristol PitLine2: 12 m)
SF_START = 30.0          # m from the S/F line to the start of such a lane: one starting 6 - 19 m after the line crashed Heat 5's physics
                         # at race start (it finds no track point the lane forks off from: Mount Panorama, Watkins Glen)
MERGE_OFF = 6.0          # m outside the racing surface a pit lane may be where it is cut short of the S/F line


def lane_lon(Mc, P, step=4.0):
    """Metres from S/F along the lap for every point of P, the way Heat 5 places pit nodes (physimpl FUN_180013b60): the 2D-nearest centre
    node (Mc, node 0 = S/F, `step` m apart) plus the fraction towards its neighbour."""
    Mc, P = np.asarray(Mc, np.float64)[:, [0, 2]], np.asarray(P, np.float64)[:, [0, 2]]
    n = len(Mc)
    out = np.zeros(len(P))
    for k, q in enumerate(P):
        i = int(np.argmin(((Mc - q) ** 2).sum(1)))
        a = q - Mc[i]
        seg = Mc[(i + 1) % n] - Mc[i]
        if np.dot(a, seg) > 0:
            out[k] = i + min(np.dot(a, seg) / max(np.dot(seg, seg), 1e-9), 1.0)
        else:
            seg = Mc[i] - Mc[i - 1]
            out[k] = (i - min(np.dot(-a, seg) / max(np.dot(seg, seg), 1e-9), 1.0)) % n
    return out * step


def one_lap_lane(Mc, chw, PL, j_first, j_last, gap=SF_GAP, step=4.0):
    """A pit lane the S/F line cannot cross properly (it never passes S/F, or only its merge onto the track does) as a lane inside one
    lap, which Heat 5 accepts without a crossing (its Bristol PitLine2): -> (j0, j1, None) = the part of the 1 m lane PL to keep, or
    (None, None, why not). Mc / chw = centre nodes from S/F and the track's half width there, j_first / j_last = lane points of the
    first / last stall. The lane ends `gap` m short of the S/F line; where that cuts it, it must be on / beside the racing surface
    there (the cars leave or join the track at that point)."""
    lap = len(Mc) * step
    lon = lane_lon(Mc, PL, step)
    d = np.diff(lon)
    if (d > lap / 2).any():
        return None, None, "it runs backwards over the S/F line"
    wraps = [int(j) + 1 for j in np.where(d < -lap / 2)[0]]          # first lane point past the S/F line
    j0, j1 = 0, len(PL) - 1
    cut0 = cut1 = False
    if len(wraps) > 1:
        return None, None, "it passes the S/F line more than once"
    if wraps:
        if j_last < wraps[0]:
            j1, cut1 = wraps[0] - 1, True
        elif j_first >= wraps[0]:
            j0, cut0 = wraps[0], True
        else:
            return None, None, "it has pit stalls on both sides of the S/F line"
    while j1 > j0 and lon[j1] > lap - gap:
        j1 -= 1
    while j0 < j1 and lon[j0] < max(gap, SF_START):
        j0 += 1
    j0 += j0 % 2                                          # PitLine1 pairs sit on every second lane point
    if j_first - j0 < 10 or j1 - j_last < 10:
        return None, None, "its pit stalls reach the S/F line"
    Mc2 = np.asarray(Mc, np.float64)[:, [0, 2]]
    for j, cut in ((j0, cut0), (j1, cut1)):
        q = np.asarray(PL[j], np.float64)[[0, 2]]
        i = int(np.argmin(((Mc2 - q) ** 2).sum(1)))
        off = float(np.linalg.norm(Mc2[i] - q)) - float(chw[i])
        if cut and off > MERGE_OFF:
            return None, None, f"it passes the S/F line {off:.0f} m off the racing surface"
    return j0, j1, None


def pit_ai_side(Mc, PL, j, base_side):
    """(side of the track pit road is on, side Heat 5's AI expects) when they differ, else None. Mc = centre nodes in lap order,
    PL[j] = a lane point beside the stalls, base_side = "left" / "right" from the base's facts (the side of its stalls, which on
    Heat 5's own tracks is also the side of its pit road)."""
    if base_side not in ("left", "right") or not len(PL):
        return None
    M = np.asarray(Mc, np.float64)
    q = np.asarray(PL[int(np.clip(j, 0, len(PL) - 1))], np.float64)
    i = int(np.argmin(((M[:, [0, 2]] - q[[0, 2]]) ** 2).sum(1)))
    t = M[(i + 1) % len(M)] - M[i - 1]
    lat = float(np.dot(q - M[i], left_of(np.array([t / max(np.linalg.norm(t), 1e-9)]))[0]))
    here = "left" if lat > 0 else "right"
    return None if here == base_side else (here, base_side)


def stall_side_differs(side, base_side):
    """(side of the pit lane the stalls are on, side the base's are on) when they differ, else None. The game's one number for it
    (AI table pit_side) says on which side of its stall point every car stands and the AI's pit lanes run (physimpl FUN_18003e230), so it
    goes by the pit lane, not by where on the track pit road is: with boxes between the track and the lane the two are opposite."""
    here = "left" if side > 0 else "right"
    return None if base_side not in ("left", "right") or here == base_side else (here, base_side)


def banner_forward(t, side, bf):
    """The z axis of a stall's pit wall banner. Heat 5 puts the crew's pit box 3 m to the banner's RIGHT and the player's pit crew to its left
    (MGIPitboxController.Start), so its x axis has to point to the crew's side whatever side the base's stalls are on: left stalls = z against
    the lane, right stalls = z along it, as on all 30 of the game's tracks. Copied from a base with the pits on the other side, the pit
    boxes stood on the cars (Nordschleife on Mid-Ohio, seen in the game 2026-12-26)."""
    x = left_of(np.asarray(t, np.float64)[None])[0] * side * (1.0 if bf[4] >= 0 else -1.0)
    return np.cross(x, [0.0, 1.0, 0.0])


# The crew's pit box at car height, measured on the game's own models (pitscene.rab): m to the banner's right (MGIPitboxController puts it
# 2.75 - 3 m out), m along the pit wall. Its arm, over 2.2 m up, reaches out over the car, as on the game's own tracks.
CREW_BOX, CREW_ALONG = (0.95, 6.8), 5.0


def crew_boxes(stalls, banners):
    """The real stalls and where the game puts their pit boxes, worked out from the finished banners: [index], corners (n, 4, 2) in x, z"""
    real = [(k, s, b) for k, (s, b) in enumerate(zip(stalls, banners)) if s and b and s.get("car") and b["pos"][1] > s["position"][1] - 3.0]
    C = np.zeros((len(real), 4, 2))
    for i, (_, _, b) in enumerate(real):
        yaw = 2.0 * math.atan2(b["rot"][1], b["rot"][3])
        x, z = np.array([math.cos(yaw), -math.sin(yaw)]), np.array([math.sin(yaw), math.cos(yaw)])
        p = np.array(b["pos"])[[0, 2]]
        C[i] = [p + x * u + z * v for u, v in ((CREW_BOX[0], -CREW_ALONG), (CREW_BOX[1], -CREW_ALONG), (CREW_BOX[1], CREW_ALONG), (CREW_BOX[0], CREW_ALONG))]
    return [k for k, _, _ in real], C


def rects_touch(A, B):
    """(n, m) which rectangles of A (n, 4, 2) and B (m, 4, 2) overlap (separating axes)"""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    hit = np.ones((len(A), len(B)), bool)
    for own in (True, False):
        for e in (0, 1):
            R = A if own else B
            ax = R[:, e + 1] - R[:, e]
            ax = ax / np.maximum(np.linalg.norm(ax, axis=1), 1e-9)[:, None]
            a = np.einsum("nkc,nc->nk", A, ax)[:, None] if own else np.einsum("nkc,mc->nmk", A, ax)
            b = np.einsum("mkc,nc->nmk", B, ax) if own else np.einsum("mkc,mc->mk", B, ax)[None]
            hit &= (a.max(2) > b.min(2)) & (b.max(2) > a.min(2))
    return hit


def boxes_on_cars(stalls, banners):
    """The stalls whose pit box would touch a parked car, its own or another: [index]"""
    idx, C = crew_boxes(stalls, banners)
    if not idx:
        return []
    cars = np.zeros((len(idx), 4, 2))
    for i, k in enumerate(idx):
        c, f = np.array(stalls[k]["car"])[[0, 2]], np.array(stalls[k]["forward"])[[0, 2]]
        f = f / max(np.linalg.norm(f), 1e-9)
        s = np.array([-f[1], f[0]])
        cars[i] = [c + f * STALL.HALF_L * a + s * STALL.HALF_W * b for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return [k for k, h in zip(idx, rects_touch(C, cars).any(1)) if h]


def crew_centres(stalls, banners):
    """Where the game puts the middle of each real stall's pit box: {index: (x, z)}"""
    idx, C = crew_boxes(stalls, banners)
    return {k: (C[i, 0] + C[i, 3]) / 2 + (C[i, 1] - C[i, 0]) / (CREW_BOX[1] - CREW_BOX[0]) * (2.875 - CREW_BOX[0]) for i, k in enumerate(idx)}


def car_corners(stall):
    c, f = np.array(stall["car"], np.float64), np.array(stall["forward"], np.float64)
    f[1] = 0
    f /= max(np.linalg.norm(f), 1e-9)
    s = np.array([-f[2], 0.0, f[0]])
    return np.array([c + f * STALL.HALF_L * a + s * STALL.HALF_W * b for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1), (0, 0))])


def points_on_road(P, R, Lv, road_l, road_r):
    P = np.asarray(P, np.float64)
    i = np.argmin(((P[:, None, [0, 2]] - R[None][:, :, [0, 2]]) ** 2).sum(2), 1)
    lat = ((P - R[i]) * Lv[i]).sum(1)
    lon = np.linalg.norm((P - R[i])[:, [0, 2]] - lat[:, None] * Lv[i][:, [0, 2]], axis=1)
    return (np.abs(P[:, 1] - R[i, 1]) < 4.0) & (lon < 3.0) & (lat < road_l[i]) & (-lat < road_r[i])


def car_on_road(stall, R, Lv, road_l, road_r):
    """Whether a car in this stall stands on the race track, even with one corner"""
    return bool(points_on_road(car_corners(stall), R, Lv, road_l, road_r).any())


def from_crew_side(p, to_crew, R):
    """Whether the race track lies on the side of pit road the stalls are on, here where the cars come in"""
    i = int(np.argmin(((R - p)[:, [0, 2]] ** 2).sum(1)))
    return float((R[i] - p)[[0, 2]] @ np.asarray(to_crew)[[0, 2]]) > 2.0


MOUTH = 6.0              # m from a stall point to the race track behind it


def in_the_mouth(row, R, Lv, road_l, road_r, least):
    """How many stalls at the start of the row stand in the way in: pit roads with the stalls between them and the race track (short ovals with
    outside pits) split from it slowly, and the whole field cuts across the first stalls there (Galesburg, Catamount, Citrus County)."""
    n = 0
    for s in row:
        q, c = np.array(s["position"], np.float64), np.array(s["car"], np.float64)
        f = np.array(s["forward"], np.float64)
        i = int(np.argmin(((R - q)[:, [0, 2]] ** 2).sum(1)))
        lat = float((q - R[i]) @ Lv[i])
        gap = lat - road_l[i] if lat > 0 else -lat - road_r[i]
        out = q - c
        out -= f * float(out @ f)                                          # from the car to its crew
        behind = float(out[[0, 2]] @ (R[i] - q)[[0, 2]]) > 0
        if not (behind and gap < MOUTH and abs(q[1] - R[i, 1]) < 4.0) or len(row) - n <= least:
            break
        n += 1
    return n


EXIT_LINE = 2.3          # m from the racing line to a wall in that stretch (Laird: the line itself ran 1.5 m from it, half a metre beside the car)
EXIT_WALL, EXIT_FROM, EXIT_TO = 0.9, 100, 300       # m off the wall; from so far before the pit road's end to so far after it


def out_of_the_pits(n, end):
    """(n,) the metres of the lap where cars out of the pits run along the edge of the AI's lanes, until they are up to speed"""
    z = np.zeros(n, bool)
    z[np.arange(end - EXIT_FROM, end + min(EXIT_TO, n // 2)) % n] = True
    return z


def still_a_lane(l0, r0, l, r, least=4.6):
    """Edges l, r brought in from l0, r0: given back where less than `least` m is left between them (Heat 5 needs 4 m; Hong Kong)"""
    lack = np.maximum(np.minimum(l0 + r0, least) - l - r, 0.0)
    took = np.maximum(l0 - l, 0) + np.maximum(r0 - r, 0)
    back = np.minimum(lack / np.maximum(took, 1e-9), 1.0)
    return l + np.maximum(l0 - l, 0) * back, r + np.maximum(r0 - r, 0) * back


def exit_room(edge, room, zone):
    """A car just out of the pits drives with its side 25 cm over the lane's edge (81 touches of 37 cars at Laird, 22 cars at Citrus County):
    there the edge stays EXIT_WALL off the wall, but no nearer than 2 m to the racing line"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    drop = np.where(zone, np.maximum(edge - np.maximum(room - EXIT_WALL, np.minimum(edge, 2.0)), 0.0), 0.0)
    if not (drop > 0.05).any():
        return edge
    give = np.maximum(gaussian_filter1d(maximum_filter1d(drop, 25, mode="wrap"), 6.0, mode="wrap"), drop)
    return np.maximum(edge - give, np.minimum(edge, 2.0))


CAR_GAP = 0.5            # m a parked car should have to any wall


def tidy_row(row, make, spots, fits, along, on_road):
    """Stalls with something wrong round them moved up to 3 m along the row to where it is better: (row, how many moved, how many still wrong).
    Wrong: a wall within CAR_GAP of the car, the car on the race track, a pit box on a parked car (its own or a neighbour's)"""
    row, single = list(row), {}

    def alone(x):
        k = round(x, 3)
        if k not in single:
            s, b = make(x)[:2]
            t = np.array(s["forward"])
            t[1] = 0
            t /= max(np.linalg.norm(t), 1e-9)
            c = np.array(s["car"]) + [0.0, (STALL.LOW + STALL.HIGH) / 2, 0.0]
            T = spots.walls(c, STALL.HALF_L + 2.0)
            hit = STALL.boxes_hit(T, c, np.array([-t[2], 0, t[0]]), t, (STALL.HALF_W + CAR_GAP, (STALL.HIGH - STALL.LOW) / 2, STALL.HALF_L + CAR_GAP)).any()
            single[k] = (s, b, 1.0 * bool(hit) + 4.0 * bool(on_road(s)))
        return single[k]

    def cost(r, k):
        w = [alone(x) for x in r[max(k - 2, 0):k + 3]]
        return alone(r[k])[2] + 2.0 * len(boxes_on_cars([x[0] for x in w], [x[1] for x in w]))
    moved = set()
    for _ in range(2):
        for k in range(len(row)):
            now = cost(row, k)
            if not now:
                continue
            best = None
            for d in np.arange(0.5, 3.01, 0.5):
                for x in (row[k] - d, row[k] + d):
                    a = along(x)
                    if (k and a - along(row[k - 1]) < min(5.6, along(row[k]) - along(row[k - 1])) - 1e-3) or \
                            (k + 1 < len(row) and along(row[k + 1]) - a < min(5.6, along(row[k + 1]) - along(row[k])) - 1e-3) or not fits(x):
                        continue
                    c = cost(row[:k] + [x] + row[k + 1:], k)
                    if c < now and (best is None or c < best[0]):
                        best = (c, x)
                if best and best[0] == 0:
                    break
            if best:
                row[k] = best[1]
                moved.add(k)
    return row, len(moved), sum(cost(row, k) > 0 for k in range(len(row)))


def boxes_off(stalls, banners, R, Lv, road_l, road_r, pit, wall_v, wall_t):
    """Pit boxes that can't stand where the game puts them: {what is wrong: [[x, z] of their middles]}"""
    idx, C = crew_boxes(stalls, banners)
    out = {"would touch a parked car": [], "would stand on the race track": [], "would stand in the pit lane": [], "would stand in a building": []}
    if not idx:
        return out
    mid, on = crew_centres(stalls, banners), set(boxes_on_cars(stalls, banners))
    Z = np.asarray(pit, np.float64)[:, :3]
    Q = resample((Z[0::2] + Z[1::2]) / 2, 1.0, closed=False)[0]
    sq = np.stack([Q[:, [0, 2]] + d for d in ((1.2, 1.2), (1.2, -1.2), (-1.2, -1.2), (-1.2, 1.2))], 1)
    T = np.asarray(wall_v, np.float64)[np.asarray(wall_t, np.int64)] if len(wall_t) else np.zeros((0, 3, 3))
    lo, hi = T.min(1), T.max(1)
    w = np.linspace(0, 1, 9)[:, None]
    for i, k in enumerate(idx):
        y = stalls[k]["position"][1]
        edge = np.concatenate([C[i, a] * (1 - w) + C[i, (a + 1) % 4] * w for a in range(4)])
        near_ = (np.abs(Q[:, [0, 2]] - mid[k]).max(1) < 10) & (np.abs(Q[:, 1] - y) < 3.0)
        # its main body: 3.2 m deep and 2.6 m along, cut by something over 2.2 m tall
        u = (C[i, 1] - C[i, 0]) / (CREW_BOX[1] - CREW_BOX[0])
        m = (lo[:, [0, 2]] <= mid[k] + 2.5).all(1) & (hi[:, [0, 2]] >= mid[k] - 2.5).all(1) & (hi[:, 1] > y + 2.2) & (lo[:, 1] < y + 1.8)
        c3 = np.array([mid[k][0], y + 2.0, mid[k][1]])
        why = ("would touch a parked car" if k in on else
               "would stand on the race track" if points_on_road(np.c_[edge[:, 0], np.full(len(edge), y), edge[:, 1]], R, Lv, road_l, road_r).any() else
               "would stand in the pit lane" if near_.any() and rects_touch(C[i:i + 1], sq[near_]).any() else
               "would stand in a building" if m.any() and STALL.boxes_hit(T[m], c3, [u[0], 0.0, u[1]], [-u[1], 0.0, u[0]], (1.45, 0.3, 1.3)).any() else None)
        if why:
            out[why].append([round(float(mid[k][0]), 2), round(float(mid[k][1]), 2)])
    return out


def stall_pitch(P):
    """Median distance (m) from each pit stall to its nearest neighbour; 8.0 for fewer than 3 stalls."""
    P = np.asarray(P, np.float64).reshape(-1, 3)[:, [0, 2]]
    if len(P) < 3:
        return 8.0
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)))


def stall_zone(Mc, chw, PL, PLv, side, car_lat, j_mid, car_half=1.0):
    """(j_lo, j_hi): the stretch of the 1 m pit lane round lane point j_mid where a car in a stall beside it (car_lat m to `side`)
    stands clear of the racing surface, or None when the spot at j_mid itself is on it. Pits outside a short track reach their
    stalls along the track's own edge, with the track on the stall side (Chili Bowl's lane runs 100 m down the backstretch first):
    stalls the build adds must not be laid out there."""
    Mc2 = np.asarray(Mc, np.float64)[:, [0, 2]]
    PL, PLv = np.asarray(PL, np.float64), np.asarray(PLv, np.float64)

    def off(P):
        dd = np.linalg.norm(P[:, None, [0, 2]] - Mc2[None], axis=2)
        i = dd.argmin(1)
        return dd[np.arange(len(P)), i] - np.asarray(chw)[i]
    ok = off(PL + PLv * side * car_lat) >= car_half
    j_mid = int(np.clip(j_mid, 0, len(PL) - 1))
    if not ok[j_mid]:
        return None
    lo = hi = j_mid
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(PL) - 1 and ok[hi + 1]:
        hi += 1
    return lo, hi


def resample(P, step, closed=True):
    P = np.asarray(P, np.float64)
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    u = np.arange(0, s[-1] - (step * 0.5 if closed else 0), step)
    if not closed and u[-1] < s[-1] - 1e-6:
        u = np.r_[u, s[-1]]
    return np.stack([np.interp(u, s, Q[:, j]) for j in range(3)], 1), u, s


def smooth(a, sigma, closed=True):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(a, np.float64), sigma, axis=0, mode="wrap" if closed else "nearest")


# ------------------------------------------------------------------------------------------------ point-mass lap model
def curvature(P, sigma=6):
    from scipy.ndimage import gaussian_filter1d
    Q = P[:, [0, 2]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([Q, Q[:1]]), axis=0), axis=1))]
    Lp = s[-1]
    s = s[:-1]
    n = max(int(Lp), 8)
    u = np.linspace(0, Lp, n, endpoint=False)
    X = gaussian_filter1d(np.interp(u, s, Q[:, 0], period=Lp), sigma, mode="wrap")
    Z = gaussian_filter1d(np.interp(u, s, Q[:, 1], period=Lp), sigma, mode="wrap")
    dx, dz = np.gradient(X), np.gradient(Z)
    ddx, ddz = np.gradient(dx), np.gradient(dz)
    k = np.abs(dx * ddz - dz * ddx) / np.maximum((dx * dx + dz * dz) ** 1.5, 1e-9)
    return np.interp(s, u, k, period=Lp)


def bank_along(P, zig, first_left):
    """tan(bank) helping the turn at each sample of P; zig = zig-zag pairs (first point left when first_left)."""
    from scipy.spatial import cKDTree
    Z = np.asarray(zig)
    A, B = Z[0::2], Z[1::2]
    n = min(len(A), len(B))
    L_, R_ = (A[:n], B[:n]) if first_left else (B[:n], A[:n])
    M = (L_ + R_) / 2
    w = np.maximum(np.linalg.norm((L_ - R_)[:, [0, 2]], axis=1), 1.0)
    slope_rl = (R_[:, 1] - L_[:, 1]) / w
    t = tangents(P)
    # which way it turns, over 30 m each side: over 3 m the noise of a ghost's points turned single metres of Daytona's 30 deg corners the
    # wrong way (77 of 1712), a false slow corner that sent the fitted grip to 65 m/s2 (12-15 is what the cars have)
    k = max(3, min(int(round(30.0 / max(float(np.linalg.norm(P[1] - P[0])), 1e-3))), len(P) // 20))
    turn_left = np.einsum("ij,ij->i", np.roll(t, -k, 0) - np.roll(t, k, 0), left_of(t)) > 0
    sl = slope_rl[cKDTree(M).query(P)[1]]
    return np.where(turn_left, sl, -sl)


def slow_spots(v, seg, spots, brake=9.0, acc=3.5):
    """settings.ai_slow = [[from m, to m, factor], ...] (metres from S/F along the racing line): the AI's speed there times the factor,
    braked for before it and picked up again after it like any corner. For a bend where the cars run wide although the model says it
    goes (Nordschleife, 10.2 km: a fast bend over uneven ground, 4 of 10 cars 5 m off the road)."""
    v = np.array(v, np.float64)
    n, s = len(v), np.r_[0.0, np.cumsum(seg)][:-1]
    lap = float(np.sum(seg))
    low = v.copy()
    for a, b, f in spots:
        k = (s - a) % lap <= (b - a) % lap
        low[k] = np.minimum(low[k], v[k] * float(np.clip(f, 0.5, 1.0)))
    changed = low < v
    for q in range(2 * n, 0, -1):
        i, j = q % n, (q - 1) % n
        if changed[i]:
            m = math.sqrt(low[i] ** 2 + 2 * brake * seg[j])
            if m < low[j]:
                low[j], changed[j] = m, True
    changed = low < v
    for q in range(2 * n):
        i, j = q % n, (q + 1) % n
        if changed[i]:
            m = math.sqrt(low[i] ** 2 + 2 * acc * seg[i])
            if m < low[j]:
                low[j], changed[j] = m, True
    return low


def lap_model(P, prm, bank=None):
    a_lat, acc, brk, vmax = prm
    k = curvature(P)
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
    grade = np.diff(np.r_[P[:, 1], P[0, 1]]) / np.maximum(seg, 1e-6)
    mu = a_lat / 9.81
    tb = np.zeros(len(P)) if bank is None else np.clip(bank, -0.3, 0.6)
    a_eff = 9.81 * (mu + tb) / np.maximum(1 - mu * tb, 0.2)
    v_ = np.minimum(np.sqrt(np.maximum(a_eff, 1.0) / np.maximum(k, 1e-6)), vmax)
    n = len(P)
    for _ in range(2):
        for i in range(2 * n):
            a, b = i % n, (i + 1) % n
            av = max(max(np.polyval(acc, v_[a]), 0.4) - 9.81 * grade[a], 0.0)     # floor: the fitted curve runs out above its data
            v_[b] = min(v_[b], math.sqrt(v_[a] ** 2 + 2 * av * seg[a]))
        for i in range(2 * n, 0, -1):
            a, b = i % n, (i - 1) % n
            bv = max(np.polyval(brk, v_[a]) + 9.81 * grade[b], 0.5)
            v_[b] = min(v_[b], math.sqrt(v_[a] ** 2 + 2 * bv * seg[b]))
    t = float((seg / np.maximum((v_ + np.roll(v_, -1)) / 2, 0.5)).sum())
    return v_, t


def envelope(vs, a, q):
    bins = np.arange(np.floor(vs.min()), vs.max() + 4, 4)
    xs, ys = [], []
    for lo in bins:
        m = (vs >= lo) & (vs < lo + 4)
        if m.sum() >= 8:
            xs.append(lo + 2)
            ys.append(np.percentile(a[m], q))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.polyfit(xs, ys, 2 if len(xs) > 3 else 1)


GHOST_MAX = 1500         # points of an AI line Heat 5 has room for (physimpl FUN_18002c680: temp[] of 1500, no check); more = it writes over
                         # other memory: Sebring 1970 (162 s a lap, 1623 points) crashed at race start


def ghost_points(lap):
    """10 a second as in Heat 5's own ghosts; on laps over 149 s as many as fit, further apart"""
    return min(int(round(lap * 10)), GHOST_MAX - 10)


def ghost_trace(bundle, league=0):
    g = {x["m_league"]: x for x in CAT.mb_world(bundle, "MGIGhostData")}[league]
    G = np.array([CAT.wpt(g, s["p"]) for s in g["m_p"]])
    V = np.linalg.norm(np.array([g["_M"] @ np.array([s["v"]["x"], s["v"]["y"], s["v"]["z"]]) for s in g["m_p"]]), axis=1)
    return G, V, float(g["m_laptime"])


def calibrate(bundle, log=print):
    """Model parameters reproducing the base's Cup ghost lap (lateral grip fitted with banking; accel / brake envelopes from the ghost,
    or from Charlotte Roval's road-course ghost when the base is flat out)."""
    t = CAT.json.load(open(os.path.join(CAT.donor_dir(bundle), "facts.json")))
    G0, V0, lap0 = ghost_trace(bundle)
    dt0 = lap0 / len(G0)
    seg0 = np.linalg.norm(np.diff(np.vstack([G0, G0[:1]]), axis=0), axis=1)
    grade0 = np.diff(np.r_[G0[:, 1], G0[0, 1]]) / np.maximum(seg0, 1e-6)
    dv = (np.roll(V0, -1) - np.roll(V0, 1)) / (2 * dt0)
    src = (V0, dv, grade0)
    if (dv > 0.2).sum() < 60 or (dv < -0.2).sum() < 60:
        ref = "charlotte_roval"
        if not CAT.extracted(ref):
            CAT.extract(ref, log=log)
        Gc, Vc, lapc = ghost_trace(ref)
        segc = np.linalg.norm(np.diff(np.vstack([Gc, Gc[:1]]), axis=0), axis=1)
        src = (Vc, (np.roll(Vc, -1) - np.roll(Vc, 1)) / (2 * lapc / len(Gc)), np.diff(np.r_[Gc[:, 1], Gc[0, 1]]) / np.maximum(segc, 1e-6))
    Vs, dvs, gs = src
    acc = envelope(Vs[dvs > 0.2], dvs[dvs > 0.2] + 9.81 * gs[dvs > 0.2], 90)
    brk = envelope(Vs[dvs < -0.2], -dvs[dvs < -0.2] - 9.81 * gs[dvs < -0.2], 90)
    vmax = float(max(V0.max(), Vs.max()))
    s0 = np.r_[0, np.cumsum(seg0)]
    u0 = np.arange(0, s0[-1], 1.0)
    G0r = np.stack([np.interp(u0, s0, np.r_[G0[:, j], G0[0, j]]) for j in range(3)], 1)
    cz = [c for c in CAT.mb_world(bundle, "MGICenterline") if c["_go_name"] == "Centerline"][0]
    zig = [CAT.wpt(cz, p) for p in cz["m_p"]]
    zig = zig[:len(zig) // 2 * 2]
    bank0 = bank_along(G0r, zig, t["centre_first_left"])
    k0 = curvature(G0)
    a_lat0 = float(np.percentile((V0 ** 2 * k0)[k0 > 1 / 400], 90)) if (k0 > 1 / 400).sum() > 10 else 12.0
    lo, hi = 0.3 * a_lat0, 2.5 * a_lat0
    for _ in range(30):
        mid = (lo + hi) / 2
        _, tm = lap_model(G0r, (mid, acc, brk, vmax), bank0)
        lo, hi = (mid, hi) if tm > lap0 else (lo, mid)
    a_lat = (lo + hi) / 2
    _, tm0 = lap_model(G0r, (a_lat, acc, brk, vmax), bank0)
    log(f"  lap model calibrated on {t['display']}'s Cup ghost: {tm0:.2f} s vs {lap0:.2f} s (grip {a_lat:.1f} m/s2, top {vmax * 2.237:.0f} mph)")
    # flat-out bases (Daytona, Talladega): grip saturates before the model reaches the ghost lap -> keep the ratio, and never lap faster
    # than the base's own average ghost speed (calibration ratio + speed cap used in build())
    v_avg = float(seg0.sum() / lap0)
    # gearing: the base's fastest point with no top-speed cap, from the same model the port's line runs through (gear_scale in build())
    top_free = float(lap_model(G0r, (a_lat, acc, brk, vmax * GEAR_VMAX), bank0)[0].max())
    return dict(a_lat=a_lat, acc=acc, brk=brk, vmax=vmax, base_lap=lap0, ratio=lap0 / tm0, v_avg=v_avg, saturated=tm0 > lap0 * 1.01,
                top_free=top_free)


def gearing(R, bank, cal):
    """(this track's top speed, final drive scale) for the base track's setups."""
    if cal["saturated"]:
        # a base that is flat out all lap (Daytona, Talladega) tells nothing about grip: its fitted grip (65 m/s2) and uncapped top
        # speeds are fantasy (262 against 181 mph for Daytona on Daytona = final drive x0.75, 1.0.0 - 1.0.3). A real car's grip, and the
        # base's real top speed as the cap: x1 when this track is flat out too, shorter gears when it never gets there.
        top = float(lap_model(R, (min(cal["a_lat"], FLAT_GRIP), cal["acc"], cal["brk"], cal["vmax"]), bank)[0].max())
        base = cal["vmax"]
    else:
        top = float(lap_model(R, (cal["a_lat"], cal["acc"], cal["brk"], cal["vmax"] * GEAR_VMAX), bank)[0].max())
        base = cal["top_free"]
    return top, float(np.clip(base / max(top, 1.0), 0.75, 1.3))


class WallGrid:
    """Where the walls are, in 0.5 m cells (x / z) with each cell's height range: the edge scan stops at a wall (Long Beach's physics
    marks the paved run-off and sidewalks behind its barriers as road)."""

    def __init__(self, V, T, cell=0.5):
        self.cell, self.cells = cell, {}
        if not len(T):
            return
        P = np.asarray(V, np.float64)[np.asarray(T)]
        lo, hi = P[:, :, 1].min(1), P[:, :, 1].max(1)
        A, B = P.reshape(-1, 3), P[:, [1, 2, 0]].reshape(-1, 3)
        own = np.repeat(np.arange(len(P)), 3)
        n = np.maximum(1, (np.linalg.norm((B - A)[:, [0, 2]], axis=1) / (cell * 0.5)).astype(np.int64))
        cells = []
        for m in np.unique(n):                                                 # sides cut into the same number of pieces together
            i = np.where(n == m)[0]
            for part in np.array_split(i, max(1, len(i) * int(m + 1) // 2_000_000 + 1)):
                f = np.linspace(0, 1, m + 1)[None, :, None]
                q = np.floor((A[part, None][:, :, [0, 2]] + (B - A)[part, None][:, :, [0, 2]] * f) / cell).astype(np.int64)
                k = np.unique(np.c_[q.reshape(-1, 2), np.repeat(own[part], m + 1)], axis=0)
                cells.append(k)
        K = np.concatenate(cells)
        o = np.lexsort((K[:, 1], K[:, 0]))
        K = K[o]
        at = np.r_[0, np.where((K[1:, :2] != K[:-1, :2]).any(1))[0] + 1]
        self.cells = dict(zip(map(tuple, K[at, :2].tolist()),
                              zip(np.minimum.reduceat(lo[K[:, 2]], at).tolist(), np.maximum.reduceat(hi[K[:, 2]], at).tolist())))

    def blocks(self, q, h):
        r = self.cells.get((int(np.floor(q[0] / self.cell)), int(np.floor(q[2] / self.cell))))
        return r is not None and r[0] < h + 2.0 and r[1] > h + 0.25


def measure_edges(R, Lv, g, hgt, walls=None, every=4, maxw=30.0, step=0.5):
    """Left / right distance from the line to where the racing surface (road + kerbs) ends, steps (> 0.35 m) or meets a wall, every
    `every` m, interpolated to every station. 0 where the line point itself is off the surface."""
    n = len(R)
    idx = np.arange(0, n, every)
    out = np.zeros((2, len(idx)))
    for a, i in enumerate(idx):
        p = R[i]
        h0 = hgt(g, p, p[1] + 0.5)
        if h0 is None or abs(h0 - p[1]) > 1.0:
            continue
        for b, side in enumerate((1.0, -1.0)):
            prev, o, last, miss = h0, 0.0, 0.0, 0.0
            while o < maxw:
                o += step
                q = p + Lv[i] * side * o
                if walls is not None and walls.blocks(q, prev):
                    break
                hh = hgt(g, q, prev + 0.5)
                if hh is None or abs(hh - prev) > 0.35:
                    miss += step
                    if miss > 1.0:
                        break
                    continue
                miss, prev, last = 0.0, hh, o
            out[b, a] = last
    st = np.arange(n)
    return (np.interp(st, idx, out[0], period=n), np.interp(st, idx, out[1], period=n))


def round_tight(R, room_at, reach_m=40, margin=1.5, outer=2.2, cut=2.8, move_off=True):
    """Corners of the racing line tighter than any of Heat 5's own, taken on the widest arc the road has (Long Beach's hairpin: 9 m
    radius with 17 m of road outside; the AI cut 2.5 m inside it into the wall and the field stood behind). The least sharp line
    over the corner and `reach_m` before and after it, `outer` from the wall outside, `margin` from the inside one and `cut` more in the corner itself. room_at(stations) -> ((left road, left
    wall), (right road, right wall)). -> (metres to the left per station, [(station, radius before, after)]); a corner that gets
    less than a fifth rounder stays as it was, unless its inside wall stands in the AI's way and no sharper line clears it."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize
    from ..geometry import signed_curvature

    def bend(Q):
        return signed_curvature(Q * np.array([1.0, 1.0, -1.0]), True, 3)
    n = len(R)
    off, done = np.zeros(n), []
    k = bend(R)
    hot = np.where(np.abs(k) > 1.0 / (TIGHTEST_STOCK + 0.5))[0]
    if not len(hot):
        return off, done
    Lv = left_of(tangents(R))
    for run in np.split(hot, np.where(np.diff(hot) > 80)[0] + 1):
        a, b = run[0] - reach_m, run[-1] + reach_m
        if a < 5 or b > n - 5 or b - a > 260:              # over the S/F line, or a whole twisty section: left alone
            continue
        ix = np.arange(a, b + 1)
        (rl, wl), (rr, wr) = room_at(ix)
        kk = k[ix]
        near = np.array([np.abs(kk[max(0, j - 12):j + 13]).max() for j in range(len(ix))]) > 1 / 25.0
        left = np.sign(k[run[np.argmax(np.abs(k[run]))]]) > 0       # turns left: the inside is on the left
        scrapes = bool(((wl if left else wr)[near] < margin + cut - 0.5).any())         # the AI's cut ends in the inside wall
        hi = np.minimum(rl - 1.0, wl - (margin + cut * near if left else outer))
        lo = -np.minimum(rr - 1.0, wr - (outer if left else margin + cut * near))
        mid = (hi + lo) / 2
        lo, hi = np.where(hi - lo < 0.2, mid - 0.1, lo), np.where(hi - lo < 0.2, mid + 0.1, hi)
        ends = np.minimum(np.arange(len(ix)), np.arange(len(ix))[::-1])
        soft = np.clip(ends / 8.0, 0.02, 1.0)                       # leaves and joins the old line where it was
        lo, hi = lo * soft - 0.01, hi * soft + 0.01
        if not move_off:                                            # where the old line is closer to a wall than that, it may stay
            lo, hi = np.minimum(lo, -0.01), np.maximum(hi, 0.01)
        # the sideways move every 4 m, a smooth curve through them; what counts is the real bend of the moved line, the sharpest most
        m = len(ix)
        knots = np.unique(np.r_[np.arange(0, m, 4), m - 1])
        lo_k, hi_k = lo[knots], hi[knots]
        basis = CubicSpline(knots, np.eye(len(knots)), bc_type="clamped")(np.arange(m))
        C_, N_ = R[ix][:, [0, 2]], Lv[ix][:, [0, 2]]

        def cost(v):
            q = C_ + N_ * (basis @ v)[:, None]
            a_, b_ = q[1:-1] - q[:-2], q[2:] - q[1:-1]
            la, lb = np.linalg.norm(a_, axis=1), np.linalg.norm(b_, axis=1)
            turn = np.arctan2(a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0], (a_ * b_).sum(1))
            ds = np.maximum((la + lb) / 2, 0.05)
            kq = np.convolve(turn, np.ones(5) / 5, "same") / np.maximum(np.convolve(ds, np.ones(5) / 5, "same"), 0.05)
            return float(((kq * 12) ** 6 * ds).sum() + 1e-3 * (kq ** 2 * 144 * ds).sum())
        best = min((minimize(cost, np.clip(v0, lo_k, hi_k), method="L-BFGS-B", bounds=list(zip(lo_k, hi_k)), options=dict(maxiter=150))
                    for v0 in (np.zeros(len(knots)), (lo_k + hi_k) / 2)), key=lambda r: r.fun)
        x = np.clip(basis @ best.x, lo, hi)
        trial = off.copy()
        trial[ix] = x
        # inside its own hairpin's middle the stations would bunch up: judged on an even 1 m line
        Q = resample(R + Lv * trial[:, None], 1.0)[0]
        near_q = np.linalg.norm((Q[:, None] - R[run][None])[:, :, [0, 2]], axis=2).min(1) < 15.0
        was, now = 1 / np.abs(k[run]).max(), 1 / max(np.abs(bend(Q)[near_q]).max(), 1e-6)
        if now >= 1.2 * was or (scrapes and now >= 0.97 * was):
            off = trial
            done.append((int(run[np.argmax(np.abs(k[run]))]), was, now))
    return off, done


def line_speed(R, lat=15.0, top=85.0, acc=7.0, brake=13.0):
    """A plain estimate of the speed on the racing line per 1 m station (m/s): what its bends allow, then braking and pulling away."""
    from ..geometry import signed_curvature
    k = np.abs(signed_curvature(R * np.array([1.0, 1.0, -1.0]), True, 6))
    v2 = np.minimum(lat / np.maximum(k, 1e-6), top * top)
    for _ in range(2):
        for i in range(len(v2)):
            v2[i] = min(v2[i], v2[i - 1] + 2 * acc)
        for i in range(len(v2) - 1, -1, -1):
            v2[i] = min(v2[i], v2[(i + 1) % len(v2)] + 2 * brake)
    return np.sqrt(v2)


def middle_pace(R, Lv, lefts, rights, v):
    """The speed the bends of the lane's middle allow over the speed on the racing line, per station (1 = no slower)."""
    from ..geometry import signed_curvature
    M_ = R + Lv * ((lefts - rights) / 2)[:, None]
    seg = np.maximum(np.linalg.norm(np.roll(M_, -1, 0) - M_, axis=1), 0.2)
    k = np.abs(signed_curvature(M_ * np.array([1.0, 1.0, -1.0]), True, 5)) if seg.min() > 0.3 else None
    if k is None:
        from scipy.ndimage import gaussian_filter1d
        x, z = (gaussian_filter1d(M_[:, c], 5, mode="wrap") for c in (0, 2))
        dx, dz = np.gradient(x), np.gradient(z)
        k = np.abs(dx * np.gradient(dz) - dz * np.gradient(dx)) / np.maximum((dx * dx + dz * dz) ** 1.5, 1e-6)
    return np.sqrt(15.0 / np.maximum(k, 1e-6)) / v


def calm_middle(R, Lv, lefts, rights, least=(0.93, 0.72), width=9.0):
    """Heat 5's AI drives beside the racing line by the lane's middle, and brakes for its bends. A pit exit, a paved run-off or an escape
    road measured as part of the track swings the middle several metres to the side and back: every car beside the line braked from 60 to
    25 mph in the open at Fuji, and the field stood still. Heat 5's own road courses keep the middle good for 0.5 - 0.7 of the line's
    speed, imports went down to 0.2. In slow corners more is needed (`least`: at 20 m/s and below, at 45 and above): a queue closes up there
    until a car stands, and a car that stood waits most of a minute. The edges come in there, never out and no nearer together than `width` (or than they were).
    -> (lefts, rights, metres calmed)"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
    v = line_speed(R)
    need = np.interp(v, [20.0, 45.0], least)
    a, b = lefts.copy(), rights.copy()
    for sig in (6.0, 10.0, 16.0, 24.0, 34.0, 46.0, 60.0):
        bad = middle_pace(R, Lv, a, b, v) < need
        if not bad.any():
            break
        w = gaussian_filter1d(maximum_filter1d(bad.astype(float), int(5 * sig) + 1, mode="wrap"), sig, mode="wrap")
        new = []
        for e, o in ((a, b), (b, a)):
            calm = gaussian_filter1d(minimum_filter1d(e, int(4 * sig) + 1, mode="wrap"), sig, mode="wrap")
            new.append(np.minimum(e, e * (1 - w) + calm * w))
        lack = np.maximum(np.minimum(width, a + b) - new[0] - new[1], 0.0)
        room = np.maximum(a - new[0], 0) + np.maximum(b - new[1], 0) + 1e-9
        a, b = (n_ + np.maximum(e - n_, 0) * np.minimum(lack / room, 1.0) for n_, e in zip(new, (a, b)))
    return a, b, int(((lefts - a > 0.3) | (rights - b > 0.3)).sum())


def oval_width(lefts, rights, dirt=False):
    """An oval's lanes no wider than Heat 5's own have them (asphalt 21 m, dirt 28 m) and no wider than 1.3 x its usual width: open dirt or
    an apron beside the corners made them 40 - 50 m, the AI ran up there, left the road and the field stood (Fayetteville: 12 of 24 cars).
    -> (lefts, rights)"""
    tot = lefts + rights
    most = min(28.0 if dirt else 21.0, 1.3 * float(np.median(tot)))
    from scipy.ndimage import gaussian_filter1d
    out = [np.where(tot > most, np.minimum(e, np.maximum(most - o, most / 2)), e) for e, o in ((lefts, rights), (rights, lefts))]
    return tuple(np.minimum(e, gaussian_filter1d(n, 10, mode="wrap")) for e, n in zip((lefts, rights), out))


def over_gaps(y, step=1, drop=1.2, most=45.0):
    """Heights along the lap, straight across where they fall into a gap and come back up: over a short stretch between two jumps of more
    than `drop` m a metre. Where the lap crosses over itself the bridge is open over the road below, and the upper line took that road's
    height: the AI braked for the 5 m hole from 48 to 28 m/s and dropped into it (Suzuka 1988)."""
    y = np.array(y, np.float64)
    n, d = len(y), np.roll(y, -1) - y                   # d[i]: from i to i + 1
    jump = drop * max(step / 2.0, 1.0)
    for i in np.where(d < -jump)[0]:
        for k in range(1, int(most / step) + 1):
            j = (i + k) % n
            if d[j] > jump and abs(y[(j + 1) % n] - y[i]) < 2.0:
                m = k + 1
                y[(i + np.arange(1, m)) % n] = y[i] + (y[(j + 1) % n] - y[i]) * np.arange(1, m) / m
                break
    return y


def funnel(edge, rate=0.08, ahead=300):
    """An oval's lane edge (per metre, in the driving direction) never comes in faster than a car running beside it can follow: 8 cm a
    metre. Where an outside wall starts at a corner's exit, the lane ended 15 m further in within a car's length and the cars up there
    ran into the wall's end (Fayetteville)."""
    out = np.array(edge, np.float64)
    for k in range(1, min(ahead, len(out) - 1)):
        out = np.minimum(out, np.roll(edge, -k) + rate * k)
    return out


def lane_width(lefts, rights, v, slow=12.0, fast=16.0):
    """The lane no wider than Heat 5's own road courses have it (12 m in the corners, 16 m on straights): on the 16 m and more of an
    airfield track the AI goes three abreast into a corner and one of them out of it backwards (Silverstone National: cars stood there in
    every race, up to the whole field). The wider side gives. -> (lefts, rights)"""
    from scipy.ndimage import gaussian_filter1d
    over = np.maximum(lefts + rights - np.interp(v, [30.0, 60.0], [slow, fast]), 0.0)
    out = []
    for e, o in ((lefts, rights), (rights, lefts)):
        n = np.where(e >= o, np.maximum(e - over, np.minimum(e, o)), e)
        out.append(np.minimum(e, gaussian_filter1d(n, 5, mode="wrap")))
    return out[0], out[1]


def no_pocket(room, edge, other, k, tight=25.0, single=16.0, before=70, after=30):
    """The lane on the inside of a tight corner (k > 0 there) must lead round it: before the corner it may only be a little wider than
    at the corner itself. Long Beach has 15 m of road beside the line 20 m before its hairpin and 4 m at it; cars passing there ended
    nose on against the end of the wall and all 24 stood behind them. -> (room, metres brought in)"""
    n, new = len(room), room.copy()
    have = np.minimum(room, edge)
    at = np.where(k > 1.0 / single, np.minimum(have, 2.4), have)           # a hairpin is taken one behind the other, on the line
    for i in np.where(k > 1.0 / tight)[0]:
        new[i] = min(new[i], at[i])
        d = np.arange(1, before + 1)
        new[(i - d) % n] = np.minimum(new[(i - d) % n], at[i] + 0.3 + (0.1 * np.maximum(d - 40, 0) if k[i] > 1.0 / single else 0.06 * d))
        d = np.arange(1, after + 1)
        new[(i + d) % n] = np.minimum(new[(i + d) % n], at[i] + 0.3 + 0.2 * d)
    new = np.minimum(room, np.maximum(new, 7.0 - other))                  # Heat 5 needs a lane: `other` = its other side
    return new, int((np.minimum(new, edge) < have - 0.5).sum())


def no_pinch(lefts, rights, least=4.4, longest=80, deepest=1.5):
    """Short pinches of the measured track (a seam or a painted edge beside the line: Dover 3.6 m, Macau 3.6 m) opened to the lane Heat 5
    needs, both sides alike. A long or much narrower one stays for the user
    (Macau itself is 4.5 m wide for 85 m). -> (lefts, rights, metres opened)"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    lack = np.maximum(least - lefts - rights, 0.0)
    bad = lefts + rights < 4.0
    if not bad.any() or not (bad.sum() <= longest and lack.max() <= deepest or bad.sum() <= 200 and lack.max() <= 0.9):
        return lefts, rights, 0
    add = np.maximum(gaussian_filter1d(maximum_filter1d(lack, 15, mode="wrap"), 3, mode="wrap"), lack)
    return lefts + add / 2, rights + add / 2, int(bad.sum())


# ------------------------------------------------------------------------------------------------ main
def build(pr, did, out_dir, log=print):
    """The racing data. Moving the pit lane further from the stalls than Heat 5 must have is a wish: where it leaves no place for something
    that has to be there (Coronado: the pit entry wall), the build goes on with what it must have only."""
    global STALL_WISH
    try:
        return _build_lanes(pr, did, out_dir, log)
    except DataError as e:
        if "pit" not in str(e) or STALL_WISH <= STALL_ROOM:
            raise
        first, wish = e, STALL_WISH
    log("  pit lane: no room to move it further from the stalls: once more with the least Heat 5 needs")
    STALL_WISH = STALL_ROOM
    try:
        return _build_lanes(pr, did, out_dir, log)
    except DataError:
        raise first from None
    finally:
        STALL_WISH = wish


def _build_lanes(pr, did, out_dir, log=print):
    """The racing data; once more with gentler AI lanes when they make the pit lane count backwards: a quick sideways step of the centre
    line turns its normals, and a pit lane 30 m away then jumps back along the lap (Kentucky 2020)."""
    try:
        return _build(pr, did, out_dir, log, 0)
    except DataError as e:
        if "never gets clear" in str(e) or "no clear stretch of pit lane" in str(e):
            log("  the track's edges reach across the pit road (open tarmac between them): once more with the edges in front of the pit road")
            try:
                return _build(pr, did, out_dir, log, 0, pit_apart=True)
            except DataError as e2:
                gone = any(x in str(e2) for x in ("never gets clear", "no clear stretch of pit lane"))
                if "lonidx goes in reverse" not in str(e2):
                    raise (e if gone else e2) from None         # what is in the way now, once the pit road is clear
                for how in (dict(gentle=1), dict(gentle=0, hairpins=False), dict(gentle=1, hairpins=False)):
                    try:
                        return _build(pr, did, out_dir, log, pit_apart=True, **how)
                    except DataError:
                        continue
                raise e2 from None
        if "lonidx goes in reverse" not in str(e):
            if not any(x in str(e) for x in ("narrower than", "track edges jump", "racing line kinks", "tighter than the track is wide")):
                raise
            log("  the wider line and lanes for tight corners don't fit this track: once more without them")
            for gentle in (0, 1):                  # and with the gentler lanes when the pit lane then counts backwards
                try:
                    return _build(pr, did, out_dir, log, gentle, hairpins=False)
                except DataError as e2:
                    if "lonidx goes in reverse" not in str(e2):
                        break
            raise e from None
        log("  the pit lane would count backwards beside these AI lanes: once more with lanes that narrow more gently")
        for how in (dict(gentle=1), dict(gentle=0, hairpins=False), dict(gentle=1, hairpins=False)):
            try:
                return _build(pr, did, out_dir, log, **how)
            except DataError:
                continue
        log("  still: once more with a coarser centre line (Heat 5 allows a step back of 5 of its points, however far apart they are)")
        try:
            return _build(pr, did, out_dir, log, 0, step=2 * STEP)
        except DataError:
            pass
        for within in PIT_WITHIN:
            log(f"  still: once more with the pit lane at most {within} m from the track (Heat 5's count jitters more the further out it is)")
            try:
                return _build(pr, did, out_dir, log, 0, pit_within=within)
            except DataError:
                continue
        raise e from None


PIT_WITHIN = (110, 95, 80, 65, 50)   # m from the track a paddock's pit lane is brought to, one after the other, when Heat 5 finds it running backwards
PIT_APART = 4.2            # m from the middle of the pit lane to the track's edge where nothing stands between the two


def before_pit_road(R, Lv, lefts, rights, lane, at, reach=40, least=3.0, ramp=0.1):
    """The track's edges brought in where they reach across the pit road beside the stalls: with open tarmac between the two the measured
    racing surface goes on to the pit wall, and Heat 5 then finds no pit road beside the track. lane: 1 m points, at: the stalls'
    points on it. -> (lefts, rights, metres of track changed)"""
    from scipy.spatial import cKDTree
    n, two = len(R), [np.full(len(R), np.inf), np.full(len(R), np.inf)]
    a, b = max(min(at) - reach, 0), min(max(at) + reach + 1, len(lane))
    _, j = cKDTree(R[:, [0, 2]]).query(lane[a:b][:, [0, 2]])
    o = np.einsum("ij,ij->i", (lane[a:b] - R[j])[:, [0, 2]], Lv[j][:, [0, 2]])
    for i, x in zip(j, o):
        k = 0 if x > 0 else 1
        for q in (i - 1, i, i + 1):
            two[k][q % n] = min(two[k][q % n], max(abs(x) - PIT_APART, least))
    out, m = [], np.zeros(n, bool)
    for e, cap in zip((lefts, rights), two):
        if np.isfinite(cap).any():                            # in and out again gently: 1 m in 10
            i = np.where(np.isfinite(cap))[0]
            far = np.abs((np.arange(n)[:, None] - i[None] + n // 2) % n - n // 2)
            cap = (far * ramp + cap[i][None]).min(1)
        m |= e > cap + 0.05
        out.append(np.minimum(e, cap))
    return out[0], out[1], int(m.sum())


def _build(pr, did, out_dir, log, gentle, hairpins=True, step=STEP, pit_apart=False, pit_within=None):
    d = pr.d
    fx = json.load(open(os.path.join(CAT.donor_dir(did), "facts.json")))
    meta = json.load(open(os.path.join(out_dir, "collision.json")))
    y_off = meta["y_off"]
    col = np.load(os.path.join(out_dir, "collision.npz"))
    g_drive = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm")], cell=2.0)
    g_full = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm", "apron")], cell=2.0)
    g_all = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm", "apron", "grass", "sand")], cell=2.0)

    # Where the lap crosses over itself both roads are there: the one near the line's own height counts. Ground.height takes ground up to
    # 3 m over the hint and the hints lie up to 2 m over the line: Oran Park's deck, 4.4 m up, pulled the game's centre line of the road
    # below onto it, and the cars went up after it (all 40 were thrown there).
    levels = np.asarray(meta.get("levels") or np.zeros((0, 3)), np.float64)

    def hgt(g, q, hint):
        if len(levels) and (np.hypot(levels[:, 0] - q[0], levels[:, 1] - q[2]) < levels[:, 2] + 8.0).any():
            hint -= 2.5
            h = g.height(q[0], q[2], hint)
            return h if h is None or h <= hint + 3.0 else None        # no ground at this level (beside the road under a bridge): never the deck
        return g.height(q[0], q[2], hint)

    def on_ground(R):
        """the line's heights from the racing surface (where there is none it keeps its own)"""
        h = [hgt(g_full, q, q[1] + 1.0) for q in R]
        R[:, 1] = over_gaps([q[1] if x is None else x for x, q in zip(h, R)])

    # ---------------------------------------------------------------- racing line, from S/F, 1 m
    L = d["line"]
    if len(L.get("points") or []) < 20:
        raise DataError("no racing line (Racing line step)")
    P0 = to_h5(L["points"], y_off)
    n0 = len(P0)
    lefts0 = np.asarray(L.get("left") or [6.0] * n0, np.float64)
    rights0 = np.asarray(L.get("right") or [6.0] * n0, np.float64)
    spd0 = np.asarray(L.get("speed") or [0.0] * n0, np.float64)
    if not d.get("sf"):
        raise DataError("no start / finish line (Start & grid step)")
    sfl0, sfr0 = to_h5(d["sf"]["l"], y_off), to_h5(d["sf"]["r"], y_off)
    sfm = (sfl0 + sfr0) / 2
    i_sf = near(P0, sfm)
    order = np.roll(np.arange(n0), -i_sf)
    P0, lefts0, rights0, spd0 = P0[order], lefts0[order], rights0[order], spd0[order]
    R, u, s0 = resample(P0, 1.0)
    st0 = s0[:-1]
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter, minimum_filter1d
    lefts_p = np.interp(u, st0, lefts0, period=s0[-1])
    rights_p = np.interp(u, st0, rights0, period=s0[-1])
    spd = np.interp(u, st0, spd0, period=s0[-1])
    if hairpins and (d.get("info") or {}).get("kind") == "road" and not (d.get("settings") or {}).get("taught_laps"):
        from . import reach
        solid_ = reach.Walls(col["wall_v"], col["wall_t"])

        def room_at(ix):
            """(left, right) at these stations: metres of drivable ground without a gap, and to the first wall"""
            L_ = left_of(tangents(R))[ix]
            for i in ix:                                        # the source's line may float: onto the road first
                h = hgt(g_full, R[i], R[i, 1] + 1.0)
                if h is not None:
                    R[i, 1] = h
            out_ = []
            for s in (1.0, -1.0):
                e = np.zeros(len(ix))
                for j, i in enumerate(ix):
                    y = R[i, 1]
                    while e[j] < 14.0:
                        q = R[i] + L_[j] * s * (e[j] + 0.5)
                        h = hgt(g_drive, q, y + 0.6)
                        if h is None or abs(h - y) > 0.35:
                            break
                        e[j], y = e[j] + 0.5, h
                w = np.min([solid_.first(R[ix] + [0, h, 0], s * L_, 20.0) for h in (0.35, 0.8)], axis=0)
                out_.append((e, np.minimum(w, 20.0)))
            return out_
        off, turns = round_tight(R, room_at)
        if not turns:                                           # a narrow street: closer to the wall outside
            off, turns = round_tight(R, room_at, outer=1.5, move_off=False)
        if turns:
            R2 = R + left_of(tangents(R)) * off[:, None]
            lefts_p, rights_p = np.maximum(lefts_p - off, 0.5), np.maximum(rights_p + off, 0.5)
            R, u, s0 = resample(R2, 1.0)
            lefts_p, rights_p, spd = (np.interp(u, s0[:-1], x, period=s0[-1]) for x in (lefts_p, rights_p, spd))
            for i, was, now in turns:
                log(f"  racing line: wider through the tight corner {i} m from S/F, up to {np.abs(off).max():.1f} m, radius {was:.0f} -> {now:.0f} m "
                    f"(Heat 5's own tightest corner has {TIGHTEST_STOCK:.0f} m; the AI cut it into the inside wall)")
                if now < TOO_TIGHT:
                    log(f"  WARN racing line: the hairpin {i} m from S/F has {now:.0f} m radius and no room between its walls for a wider line: Heat 5's "
                        "AI gets round it one car at a time and a full field queues there. Race fewer cars, or open the inside wall's collision")
    from ..geometry import ease_kinks
    for limit, most in ((20.0, 2.5), (28.0, 4.5)):           # real hairpins of 8 m radius (Mexico 1967) would move too far at 20
        eased, n_kink, far = ease_kinks(R, limit=limit, most=most)
        if n_kink:
            o = np.einsum("ij,ij->i", eased - R, left_of(tangents(R)))
            R, lefts_p, rights_p = eased, np.maximum(lefts_p - o, 0.5), np.maximum(rights_p + o, 0.5)
            log(f"  racing line: {n_kink} kink{'s' if n_kink != 1 else ''} smoothed, the line moved {far:.1f} m at most there (Heat 5's AI "
                f"can't follow a line that turns more than about {limit:.0f} degrees in 4 m)")
            break
    on_ground(R)
    T = tangents(R)
    Lv = left_of(T)
    lap_m = len(R)
    # edges: the editor's, except where they disagree with the racing surface measured on the collision (imports can count run-off as
    # track, Bathurst's Hell Corner 65 m, or pinch it, Long Beach's AC side distances ~3 m in the fountain section)
    walls = WallGrid(col["wall_v"], col["wall_t"])
    ml, mr = measure_edges(R, Lv, g_drive, hgt, walls)
    fix_l = (ml > 1.0) & (np.abs(lefts_p - ml) > np.maximum(2.0, 0.25 * ml))
    fix_r = (mr > 1.0) & (np.abs(rights_p - mr) > np.maximum(2.0, 0.25 * mr))
    if (d.get("settings") or {}).get("edges_shrink_only"):
        # the source's own AI corridor is authoritative (rFactor 2 AIW widths, NASCAR 21 port): only pulled in where a wall or the
        # end of the surface is closer; never widened onto aprons / paved run-off (Daytona RC: 30 m of oval apron at the infield
        # exit moved Heat 5's midline off the line, AI wrecked there, 2026-12-04)
        fix_l = (ml > 1.0) & (ml < lefts_p - np.maximum(1.0, 0.15 * lefts_p))
        fix_r = (mr > 1.0) & (mr < rights_p - np.maximum(1.0, 0.15 * rights_p))
    lefts_raw, rights_raw = np.where(fix_l, ml, lefts_p), np.where(fix_r, mr, rights_p)
    n_fix = int((fix_l | fix_r).sum())
    if n_fix:
        log(f"  track edges: {n_fix} of {lap_m} m taken from the measured racing surface (the editor's edges disagreed there)")
    pit_ = d.get("pit") or {}
    if pit_apart and pit_.get("stalls") and len(pit_.get("lane") or []) > 4:
        A_ = resample(to_h5(pit_["lane"], y_off), 1.0, closed=False)[0]
        lefts_raw, rights_raw, n_in = before_pit_road(R, Lv, lefts_raw, rights_raw, A_, [near(A_, to_h5(s_["p"], y_off)) for s_ in pit_["stalls"]])
        ml, mr = np.minimum(ml, lefts_raw), np.minimum(mr, rights_raw)
        if n_in:
            log(f"  track edges: brought in over {n_in} m so that they end in front of the pit road")
    if (d.get("info") or {}).get("kind") != "road" and not (d.get("settings") or {}).get("taught_laps"):
        from . import pace as pace_
        el, er = (median_filter(e, 15, mode="wrap") for e in (lefts_raw, rights_raw))
        el, er = (np.minimum(e, np.where(m_ > 1.0, m_, e)) for e, m_ in ((el, ml), (er, mr)))
        tb = np.zeros(len(R))
        for i in range(0, len(R), 5):
            a, b = (hgt(g_full, R[i] + Lv[i] * s * 2.5, R[i][1] + 1.5) for s in (1.0, -1.0))
            tb[i:i + 5] = (b - a) / 5.0 if a is not None and b is not None else 0.0
        inside_left = np.einsum("ij,ij->", np.roll(T, -20, 0) - T, Lv) > 0
        tb = gaussian_filter1d(tb if inside_left else -tb, 10, mode="wrap")
        turn_ = 1 if inside_left else -1
        in_ = pace_.racing_inside(R, Lv, turn_, el, er, lambda q, y: hgt(g_full, q, y))
        el, er = (np.minimum(el, in_), er) if turn_ > 0 else (el, np.minimum(er, in_))
        off = pace_.oval_arc(R, Lv, el, er)
        A_ = R + Lv * off[:, None]
        was, now = (pace_.lap_time(Q, pace_.oval_lap(Q, tb)) for Q in (R, A_))
        if now < was * (1 - pace_.ARC_GAIN):
            R = A_
            lefts_raw, rights_raw = lefts_raw - off, rights_raw + off
            on_ground(R)
            T = tangents(R)
            Lv = left_of(T)
            log(f"  racing line: it pinches in the corners; made one steady arc each, inside the track edges (moved {np.abs(off).max():.1f} m at "
                f"most, {np.abs(off).mean():.1f} m on average; {was:.1f} s -> {now:.1f} s a lap)")
    # AI step: line kept further from walls / edges, wobbles smoothed (aitune.py)
    from . import aitune
    tune = aitune.settings(d)
    if tune["wall_gap"] > 0 or tune["smooth"] > 0:
        off = shape_offsets(R, Lv, median_filter(lefts_raw, 15, mode="wrap"), median_filter(rights_raw, 15, mode="wrap"), tune)
        R = R + Lv * off[:, None]
        lefts_raw, rights_raw = lefts_raw - off, rights_raw + off
        on_ground(R)
        T = tangents(R)
        Lv = left_of(T)
        log(f"  AI line: {tune['wall_gap']:.1f} m extra from walls / edges, smoothing {tune['smooth'] * 100:.0f}%: moved up to "
            f"{np.abs(off).max():.1f} m (mean {np.abs(off).mean():.2f} m)")
    # walls: the line keeps the room Heat 5's own lines have, and no lane reaches past a wall (reach.py)
    from . import reach
    from ..geometry import signed_curvature
    solid = reach.Walls(col["wall_v"], col["wall_t"])

    def rooms():
        return reach.sides(solid, R, Lv, g_all.height)
    def cut_in():
        # Heat 5's AI cuts inside its line in slow corners, the more the tighter (about 2 m at 20 m radius, up to
        # 2.9 m in the hairpins of Long Beach and Macau, 9 m radius: the inside wall stopped it at 2 m): that much more room there
        k = signed_curvature(R * np.array([1.0, 1.0, -1.0]), True, 8)
        return (gaussian_filter1d(maximum_filter1d(np.clip(AI_CUT * np.maximum(s * k, 0) - 0.3, 0, AI_CUT_MAX if hairpins else 2.0), 15, mode="wrap"), 5, mode="wrap")
                for s in (1, -1))
    is_road = (d.get("info") or {}).get("kind") == "road"
    room_l, room_r = rooms()
    cut_l, cut_r = cut_in() if is_road else (0.0, 0.0)
    need = LINE_WALL_ROAD if (d.get("info") or {}).get("kind") == "road" else LINE_WALL_OVAL
    dirt_oval = DIRT.is_dirt(d) and not is_road
    turns_left = float(signed_curvature(R * np.array([1.0, 1.0, -1.0]), True, 8).sum()) > 0
    if dirt_oval:
        # cars slide on dirt, inwards too: Heat 5's own dirt ovals keep their line 8 - 13 m off the inside wall (2 - 3 m outside), and
        # one 3 m from it stood its field against the point of a pit wall (Eldora, NR2003). As much of that as the road has
        in_, out_ = (room_l, np.minimum(room_r, rights_raw)) if turns_left else (room_r, np.minimum(room_l, lefts_raw))
        more = np.clip(np.minimum(DIRT_INSIDE, 0.5 * (np.minimum(in_, 40.0) + np.minimum(out_, 40.0))) - need - 0.1, 0.0, None)
        cut_l, cut_r = (more, 0.0) if turns_left else (0.0, more)
    if is_road or DIRT.is_dirt(d):
        end_l, end_r = wall_ends(room_l), wall_ends(room_r)
        cut_l, cut_r = np.maximum(cut_l, end_l), np.maximum(cut_r, end_r)
        n_e = int(((end_l > 0.5) | (end_r > 0.5)).sum())
        if n_e:
            log(f"  racing line: kept further from the end of a wall over {n_e} m (cars ran into it head on)")
    lane_ = (d.get("pit") or {}).get("lane") or []
    if len(lane_) >= 5 and not dirt_oval:
        z_ = out_of_the_pits(len(R), near(R, np.asarray(to_h5(lane_[-1:], y_off), np.float64)[0]))
        z_ = gaussian_filter1d(z_.astype(np.float64), 12, mode="wrap") * max(EXIT_LINE - need, 0.0)
        n_e = int((np.minimum(room_l, room_r) < need + z_).sum())
        if n_e:
            cut_l, cut_r = np.maximum(cut_l, z_), np.maximum(cut_r, z_)
            log(f"  racing line: kept {EXIT_LINE:.1f} m off the wall over {n_e} m by the pit exit (cars out of the pits rubbed along it there)")
    wide_ = more_room(len(R), (d.get("settings") or {}).get("line_room"), need)
    if wide_.any():
        cut_l, cut_r = np.maximum(cut_l, wide_), np.maximum(cut_r, wide_)
        log(f"  racing line: kept further from the walls at {len(d['settings']['line_room'])} places (settings.line_room)")
    tight = np.minimum(room_l - cut_l, room_r - cut_r) < need
    if tight.any():
        near_l, near_r = (room_l - cut_l, room_r - cut_r)
        if dirt_oval:                                            # moved out, but never off the racing surface
            near_l, near_r = (near_l, np.minimum(near_r, rights_raw)) if turns_left else (np.minimum(near_l, lefts_raw), near_r)
        near_l, near_r = (minimum_filter1d(np.minimum(x, 40.0), 9, mode="wrap") for x in (near_l, near_r))
        off = shape_offsets(R, Lv, near_l, near_r, dict(smooth=0.0, wall_gap=need + 0.1 - 1.0))
        if dirt_oval:                                            # out and back in over 60 m and more: an opening in that wall is no way back in
            free = np.minimum(minimum_filter1d(np.minimum(near_r if turns_left else near_l, 40.0), 41, mode="wrap") - need, 40.0)
            out = gaussian_filter1d(maximum_filter1d(np.maximum(-off if turns_left else off, 0.0), 61, mode="wrap"), 20, mode="wrap")
            out = gaussian_filter1d(np.minimum(out, np.maximum(free, 0.0)), 8, mode="wrap")
            off = -out if turns_left else out
        R = R + Lv * off[:, None]
        lefts_raw, rights_raw = lefts_raw - off, rights_raw + off
        on_ground(R)
        T = tangents(R)
        Lv = left_of(T)
        room_l, room_r = rooms()
        log(f"  racing line: moved up to {np.abs(off).max():.1f} m out, away from the inside wall, as Heat 5's own dirt ovals have it (cars slide into it)"
            if dirt_oval else f"  racing line: closer than {need:.1f} m to a wall over {int(tight.sum())} m, moved up to {np.abs(off).max():.1f} m away from it"
            " (cars scraped along it)")
    n_past = int(((lefts_raw > room_l) | (rights_raw > room_r)).sum())
    # inside of a slow corner: a car follows the lane's edge with its middle, so there the lane ends half a car before the wall (two
    # abreast into Gold Coast's hairpin: the inside one hit the apex wall and all 24 stood behind it)
    k_s = signed_curvature(R * np.array([1.0, 1.0, -1.0]), True, 8)
    k_s = gaussian_filter1d(maximum_filter1d(np.maximum(k_s, 0), 15, mode="wrap") - maximum_filter1d(np.maximum(-k_s, 0), 15, mode="wrap"), 4, mode="wrap")
    slow = np.clip((np.abs(k_s) - 1 / 120.0) / (1 / 40.0 - 1 / 120.0), 0, 1) * APEX_ROOM
    room_l = np.where(k_s > 0, np.maximum(room_l - slow, np.minimum(room_l, 1.6)), room_l)
    room_r = np.where(k_s < 0, np.maximum(room_r - slow, np.minimum(room_r, 1.6)), room_r)
    if dirt_oval:                                                # a car slides past the lane's inside edge: it ends that much before the wall
        room_l, room_r = ((np.maximum(room_l - DIRT_LANE, np.minimum(room_l, 1.6)), room_r) if turns_left else
                          (room_l, np.maximum(room_r - DIRT_LANE, np.minimum(room_r, 1.6))))
    if is_road or dirt_oval:
        room_l, room_r = (np.maximum(x - np.minimum(wall_ends(x), 1.2), np.minimum(x, 1.6)) for x in (room_l, room_r))
    if wide_.any():                                              # the lanes as well: the car beside the line meets the same wall
        room_l, room_r = (np.maximum(x - np.minimum(wide_, 1.2), np.minimum(x, 1.6)) for x in (room_l, room_r))
    if is_road and hairpins:
        room_l, n_a = no_pocket(room_l, lefts_raw, np.minimum(room_r, rights_raw), k_s)
        room_r, n_b = no_pocket(room_r, rights_raw, np.minimum(room_l, lefts_raw), -k_s)
        if n_a + n_b:
            log(f"  lanes: brought in over {n_a + n_b} m before tight corners, where the inside led into a pocket behind the corner's own wall "
                "(the AI passed into it and stood there)")
    lefts_raw, rights_raw = (np.minimum(e, np.maximum(x - 0.1, 0.5)) for e, x in ((lefts_raw, room_l), (rights_raw, room_r)))
    lefts, rights, chk, notes = centre_edges(R, Lv, lefts_raw, rights_raw)
    # a chicane block in the road takes the lane from 8 m to 1.5 m at once: as gently as it needs to not kink the centre line
    for sig in (2.0, 4.0, 8.0, 14.0, 22.0, 32.0)[(0 if is_road else 2) + 2 * gentle:]:
        held = [reach.hold_in(e, np.maximum(x, 1.0), sig) for e, x in ((lefts, room_l), (rights, room_r))]
        lack = np.maximum(4.4 - held[0] - held[1], 0.0)             # Heat 5 needs a lane: 4 m at least, shared by both sides
        if lack.any():
            lack = gaussian_filter1d(maximum_filter1d(lack, 15, mode="wrap"), 3, mode="wrap")
            held = [np.minimum(h + lack / 2, np.maximum(h, e)) for h, e in zip(held, (lefts, rights))]
        chk2 = centre_check(R, Lv, *held)
        if (chk["kink"].any() or not chk2["kink"].any()) and chk2["fold"].max() <= max(FOLD_MAX, chk["fold"].max()):
            lefts, rights, chk = held[0], held[1], chk2
            break
    if chk["kink"].any():
        # a hairpin whose edges move in and out: as wide to the left as to the right there, the centre line is the racing line itself
        for reach_m in (12, 24, 40):
            z = np.zeros(len(R))
            z[np.where(chk["kink"])[0] * STEP] = 1.0
            z = np.clip(gaussian_filter1d(maximum_filter1d(z, 2 * reach_m + 1, mode="wrap"), 6, mode="wrap") * 1.2, 0, 1)
            even = np.maximum(minimum_filter1d(np.minimum(lefts, rights), 9, mode="wrap"), 2.1)
            two = [e * (1 - z) + even * z for e in (lefts, rights)]
            chk2 = centre_check(R, Lv, *two)
            if not chk2["kink"].any() and chk2["fold"].max() <= FOLD_MAX:
                log(f"  track edges: as wide to the left as to the right of the racing line over {int((z > 0.5).sum())} m of tight corner "
                    "(they kinked Heat 5's centre line)")
                lefts, rights, chk = two[0], two[1], chk2
                break
    road_l, road_r = lefts, rights           # the road itself: where the pit lane is on it does not change with the AI's lane
    if is_road and hairpins:
        from ..geometry import signed_curvature
        # 11 m as on Heat 5's own road courses (11 - 14 m in the corners): two rows fit. 9 m squeezed the inside row against the lane's edge
        # until it stood (Zandvoort's first corner: the whole field in 4 races of 6, none in 9 with 10.5 m and more). Street circuits with corners under 16 m,
        # as tight as Heat 5's tightest, run better in single file (Long Beach, Macau; Montreal the same either way)
        street = np.abs(signed_curvature(R * np.array([1.0, 1.0, -1.0]), True, 5)).max() > 1.0 / 16.0
        narrower = lane_width(lefts, rights, line_speed(R))
        a_, b_, calmed = calm_middle(R, Lv, *narrower, width=7.0 if street else 11.0)
        calmed = max(calmed, int((lefts + rights - sum(narrower) > 0.5).sum()))
        chk2 = centre_check(R, Lv, a_, b_)
        if calmed and (chk["kink"].any() or not chk2["kink"].any()) and chk2["fold"].max() <= max(FOLD_MAX, chk["fold"].max()):
            lefts, rights, chk = a_, b_, chk2
            log(f"  lanes: the middle calmed over {calmed} m where run-off or a side road swung it about (the AI beside the racing line drives by "
                "it and braked for bends that are not there)")
    if not is_road:
        a_, b_ = oval_width(lefts, rights, DIRT.is_dirt(d))
        a_, b_ = funnel(a_), funnel(b_)
        n_w = int((lefts + rights - a_ - b_ > 0.5).sum())
        chk2 = centre_check(R, Lv, a_, b_)
        if n_w and (chk["kink"].any() or not chk2["kink"].any()) and chk2["fold"].max() <= max(FOLD_MAX, chk["fold"].max()):
            log(f"  lanes: {float((lefts + rights).max()):.0f} m wide at most, brought in to {float((a_ + b_).max()):.0f} m and led in gently "
                f"where the road narrows, over {n_w} m (the AI ran off wider or faster narrowing roads)")
            lefts, rights, chk = a_, b_, chk2
    lefts, rights, thin = no_pinch(lefts, rights)
    if thin:
        log(f"  track edges: a pinch under 4 m over {thin} m opened to 4.4 m (Heat 5 needs a lane there)")
    lane_ = (d.get("pit") or {}).get("lane") or []
    if len(lane_) >= 5:
        z_ = out_of_the_pits(len(R), near(R, np.asarray(to_h5(lane_[-1:], y_off), np.float64)[0]))
        a_, b_ = (exit_room(e, x, z_) for e, x in ((lefts, room_l), (rights, room_r)))
        a_, b_ = still_a_lane(lefts, rights, a_, b_)
        chk2 = centre_check(R, Lv, a_, b_)
        n_ex = int(((lefts - a_ > 0.05) | (rights - b_ > 0.05)).sum())
        if n_ex and (chk["kink"].any() or not chk2["kink"].any()) and chk2["fold"].max() <= max(FOLD_MAX, chk["fold"].max()):
            lefts, rights, chk = a_, b_, chk2
            log(f"  lanes: kept {EXIT_WALL:.1f} m off the wall over {n_ex} m after the pit exit (the AI drives along the lane's edge there)")
    n_out = int(((lefts > room_l + 0.05) | (rights > room_r + 0.05)).sum())
    if n_out:
        log(f"  WARNING: over {n_out} m the AI's lanes still reach past a wall: look at the track edges there (Racing line step)")
    if n_past:
        log(f"  lanes: the track edges reached past a wall over {n_past} m, brought in (the AI drove into it)")
    for note in notes:
        log("  " + note)
    center = []
    for i in range(0, len(R), step):
        l = R[i] + Lv[i] * lefts[i]
        r = R[i] - Lv[i] * rights[i]
        for q in (l, r):
            h = hgt(g_full, q, R[i][1] + 2.0)
            q[1] = h if h is not None else R[i][1]
        center += [l, r] if fx["centre_first_left"] else [r, l]
    C = np.array(center)
    for side in (0, 1):
        C[side::2, 1] = over_gaps(C[side::2, 1], step=step)
    # only once nothing else worked (pit_within): a lane past the S/F line looks like one that counts backwards here, and is not (Capital City)
    C, even = even_edges(C, to_h5((d.get("pit") or {}).get("lane") or [], y_off)) if pit_within else (C, 0.0)
    if even:
        log(f"  track edges: evened out by up to {even:.1f} m where the pit lane lies far from them (Heat 5 numbers the lane by the nearest "
            "piece of track, and from that far every unevenness makes the numbers jump back)")
    center = list(C)
    Mc = (C[0::2] + C[1::2]) / 2
    wd = lefts + rights
    log(f"  racing line {lap_m} m, width min / median {wd.min():.1f} / {np.median(wd):.1f} m")
    if wd.min() < 4.0:
        raise DataError(f"the track is narrower than 4 m at {int(np.argmin(wd))} m from S/F: widen the edges (Racing line step). If the racing line runs "
                        "through walls or buildings there, the one in the download was recorded off the track: draw it along the road")
    bad = centre_problem(chk, wd)
    if bad:
        raise DataError(bad)

    # ---------------------------------------------------------------- ghosts
    cal = calibrate(did, log=log)
    bank = bank_along(R, center, fx["centre_first_left"])
    # gearing ("proper gearing"): the base track's setups are geared for its own top speed; the final drive is scaled by
    # base top / this track's top (same model, no cap) so top gear runs out at the end of this track's longest straight like it does
    # on the base. Applied by H5TrackStudio.TrackAI.dll to the setups the game gives (player's base setup + AI), all series.
    top_free, gear_scale = gearing(R, bank, cal)
    if abs(gear_scale - 1.0) < 0.015:
        gear_scale = 1.0
    log(f"  gearing: top speed {top_free * 2.237:.0f} mph here vs {(cal['vmax'] if cal['saturated'] else cal['top_free']) * 2.237:.0f} mph on {fx['display']} -> final drive "
        f"x{gear_scale:.3f}{' (base gearing kept)' if gear_scale == 1.0 else ''}")
    kind = (d.get("info") or {}).get("kind") or "oval"
    from . import pace as pace_
    dirt_on = DIRT.is_dirt(d)
    if dirt_on:
        v_oval = DIRT.lap(R, bank)
        t_model = pace_.lap_time(R, v_oval)
        gear_scale = 1.0                                       # the Dirt series brings its own setups, geared for its own tracks
    elif kind == "road":
        v_road = pace_.road_lap(R, bank)
        t_model = pace_.lap_time(R, v_road) / PORT_PACE
    else:
        v_oval = pace_.oval_lap(R, bank)
        t_model = pace_.lap_time(R, v_oval)
    st = d.get("settings") or {}
    target = st.get("cup_lap_target") or st.get("line_lap_target")
    taught = st.get("taught_laps")
    if taught and ((taught.get("surface") if isinstance(taught, dict) else None) == "dirt") != dirt_on:
        log("  your laps were driven on " + ("asphalt" if dirt_on else "dirt") + ": the line stays, their speeds and lap time do not count here "
            "(teach the AI again with laps on this surface)")
        target = taught = None
    pace = float(st.get("ai_pace") or 1.0) * tune["speed"]
    cup = float(target) / tune["speed"] if target else t_model / max(pace, 0.5)
    seg = np.linalg.norm(np.diff(np.vstack([R, R[:1]]), axis=0), axis=1)
    if taught and spd.max() > 5 and np.ptp(spd) > 1.0:
        use, shape = spd, "your laps"
    else:               # the project's speeds are the import's first guess (the editor has no way to change them)
        use, shape = (v_oval, "Heat 5's own dirt laps") if dirt_on else (v_road, "Heat 5's own road laps") if kind == "road" else \
            (v_oval, "Heat 5's own oval laps")
    v_cup = use * (float((seg / np.maximum((use + np.roll(use, -1)) / 2, 0.5)).sum()) / cup)
    if abs(tune["corner"] - 1.0) > 1e-3:
        # corner speed: the slow parts of the lap (1 = slowest corner, 0 = fastest straight) scaled, straights untouched
        w = np.clip((v_cup.max() - v_cup) / max(float(np.ptp(v_cup)), 1e-6), 0, 1)
        w = gaussian_filter1d(w, 8, mode="wrap")
        v_cup = v_cup * (1.0 + (tune["corner"] - 1.0) * w)
        cup = float((seg / np.maximum((v_cup + np.roll(v_cup, -1)) / 2, 0.5)).sum())
        log(f"  AI corner speed x{tune['corner']:.2f}: Cup ghost lap now {cup:.2f} s")
    if st.get("ai_slow") and not dirt_on:
        v_cup = slow_spots(v_cup, seg, st["ai_slow"])
        cup = float((seg / np.maximum((v_cup + np.roll(v_cup, -1)) / 2, 0.5)).sum())
        log(f"  AI slower at {len(st['ai_slow'])} places (settings.ai_slow): Cup ghost lap now {cup:.2f} s")
    if st.get("ai_corners"):
        from . import corners as CORNERS
        ch_ = CORNERS.factors(d, st["ai_corners"])
        if ch_:
            v_cup = CORNERS.apply(v_cup, seg, ch_, slow_spots)
            cup = float((seg / np.maximum((v_cup + np.roll(v_cup, -1)) / 2, 0.5)).sum())
            log("  AI speed corner by corner: " + ", ".join(f"{c['name']} {(f - 1) * 100:+.0f}%" for c, f in ch_) + f": Cup ghost lap now {cup:.2f} s")
    log(f"  Cup ghost lap {cup:.2f} s (model {t_model:.2f} s{', editor target' if target else ''}; speed shape from "
        f"{shape}), top {v_cup.max() * 2.237:.0f} mph, slowest {v_cup.min() * 2.237:.0f} mph")
    gl = {LEAGUES[k]: v for k, v in ((0, fx["ghosts"].get("Cup")), (1, fx["ghosts"].get("Xfinity")), (2, fx["ghosts"].get("Truck")))}
    ratios = {lg: (t / gl["Cup"]) for lg, t in gl.items() if t}
    dirt = DIRT.plan(d, float(target) if target else t_model, DIRT.corner_bank(curvature(R), bank)) if dirt_on else None
    if dirt:                                                   # the Cup slot carries the late models' lap (builder: league 3)
        ratios["Truck"] = DIRT.TRUCK[2]
        log(f"  dirt track: races in Heat 5's Dirt series on {dirt['table']}'s tables, and in Cup, Xfinity and Trucks on the game's dirt truck")

    def make_ghost(scale):
        sp = v_cup / scale
        dt = seg / ((sp + np.roll(sp, -1)) / 2)
        tc = np.r_[0, np.cumsum(dt)]
        lap = float(tc[-1])
        n = ghost_points(lap)
        loop = np.vstack([R, R[:1]])
        sl = np.r_[sp, sp[:1]]
        Pp, Vv = [], []
        for k in range(n):
            t_ = k * lap / n
            j = min(int(np.searchsorted(tc, t_, side="right") - 1), len(seg) - 1)
            f = (t_ - tc[j]) / dt[j]
            p = loop[j] + (loop[j + 1] - loop[j]) * f
            dd = loop[j + 1] - loop[j]
            dd /= max(np.linalg.norm(dd), 1e-9)
            Pp.append((p + [0, GHOST_DY, 0]).tolist())
            Vv.append((dd * (sl[j] + (sl[j + 1] - sl[j]) * f)).tolist())
        return dict(p=Pp, v=Vv, laptime=lap)

    ghost = {lg: make_ghost(r) for lg, r in ratios.items()}
    G = np.array(ghost["Cup"]["p"])

    # ---------------------------------------------------------------- pit lane
    pit = d.get("pit") or {}
    if len(pit.get("lane") or []) < 5:
        raise DataError("no pit lane (Pit road step)")
    PL, s_pl, _ = resample(to_h5(pit["lane"], y_off), 1.0, closed=False)
    if pit.get("stalls"):
        # by the track's own stalls: with the ones the studio added, the row reached over the place where the lane has to be cut (Zolder)
        own_ = [s_ for s_ in pit["stalls"] if not s_.get("added")]
        own_ = own_ if len(own_) >= 2 else pit["stalls"]
        PL, lean = lean_lane(PL, Mc)
        if lean > 0.05:
            log(f"  pit lane: moved up to {lean:.1f} m where another part of the track was a little nearer to it than its own (Heat 5 numbers "
                "the lane by the nearest piece of track)")
        PL, cut = one_way_lane(PL, Mc, np.linalg.norm((C[0::2] - C[1::2])[:, [0, 2]], axis=1) / 2
                               + np.maximum(np.maximum(road_l - lefts, road_r - rights), 0)[::step],
                               [to_h5(s_["p"], y_off) for s_ in own_], step=step)
        if cut:
            log(f"  pit lane: {' and '.join(cut)} left out: it counts as another part of the lap there (Heat 5 numbers the lane by the "
                "nearest piece of track and stops at the loading screen when the numbers run backwards)")
    def open_between(A, B, reach_=15.0):
        v = B - A
        w = np.linalg.norm(v, axis=1)
        return np.min([solid.first(A + [0, h, 0], v / np.maximum(w, 1e-6)[:, None], reach_) for h in (0.35, 0.8)], axis=0) > w

    def walled(A, B):
        return ~open_between(A, B, 60.0)
    PL, cut = trim_leads(PL, R, Lv, np.maximum(lefts, road_l), np.maximum(rights, road_r), [near(PL, to_h5(s_["p"], y_off)) for s_ in pit.get("stalls") or []], walled=walled, track=(lefts, rights))
    if cut:
        log(f"  pit lane: it lies on the racing road for longer than on any stock track, {' and '.join(cut)} left out (cars that pit slow "
            "down from its first point on)")
    PL, more = join_track(PL, R, Lv, lefts, rights, walled, g_all.height)
    if more:
        log(f"  pit lane: led onto the track over {more:.0f} m more at its exit, it ended beside it (cars leaving the pits swerved across "
            "to the track there, into the end of a wall or each other)")
    if is_road and hairpins:
        PL, cut = trim_hairpin(PL, R, [near(PL, to_h5(s_["p"], y_off)) for s_ in pit.get("stalls") or []], open_between)
        if cut:
            log(f"  pit lane: it runs beside the racing line through a tight corner, {' and '.join(cut)} left out (cars on their way to the "
                "pits cut that corner into its wall and the field stood behind them)")
    PL, off, _ = steady_lane(PL, Mc)
    if off:
        log(f"  pit lane: smoothed by up to {off:.1f} m where it looped back along the track (the game stops at the loading screen when the "
            "lane's lap count runs backwards)")
    if pit_within and len(pit.get("stalls") or []) > 1:
        at_, V_ = [near(PL, to_h5(s_["p"], y_off)) for s_ in pit["stalls"]], left_of(tangents(PL, closed=False))
        lat_ = np.median([float(np.dot(to_h5(s_["p"], y_off) - PL[k], V_[k])) for s_, k in zip(pit["stalls"], at_)])
        PL, cut, new_ = bridge_loop(PL, Mc, at_, 1.0 if lat_ > 0 else -1.0,
                                    lambda x, z, y: hgt(g_all, np.array([x, y, z]), y), open_between, within=pit_within)
        if cut:
            log(f"  pit lane: {cut:.0f} m where it hooks back or lies more than {pit_within} m from the track replaced by a curve of {new_:.0f} m over the open ground there "
                "(the game stops at the loading screen when the lane's lap count runs backwards)")
    s_pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PL, axis=0), axis=1))]
    for k in range(len(PL)):
        h = hgt(g_all, PL[k], PL[k][1] + 1.5)
        if h is not None:
            PL[k, 1] = h
    stalls_in = [dict(p=to_h5(s_["p"], y_off)) for s_ in (pit.get("stalls") or [])]
    PT = tangents(PL, closed=False)
    PLv = left_of(PT)
    # stall side: where the editor's stalls are, else the project's setting
    if stalls_in:
        lat = [float(np.dot(s_["p"] - PL[near(PL, s_["p"])], PLv[near(PL, s_["p"])])) for s_ in stalls_in]
        side = 1.0 if np.median(lat) > 0 else -1.0
        car_lat = float(np.median(np.abs(lat)))
    else:
        side = 1.0 if pit.get("side") == "left" else -1.0
        car_lat = 5.0
    car_lat = float(np.clip(car_lat, 3.0, 9.0))
    ks = [near(PL, s_["p"]) for s_ in stalls_in]
    PL, far = off_the_walls(PL, col["wall_v"], col["wall_t"], g_all.height, (min(ks), max(ks)) if ks else None)
    if far > 0.05:
        PLv = left_of(tangents(PL, closed=False))
        s_pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PL, axis=0), axis=1))]
        log(f"  pit lane: moved up to {far:.1f} m off a wall it ran along with open road on its other side (cars turning in round the end of "
            "a pit wall scraped along it and the field stood behind them)")
    if stalls_in:
        ks = [near(PL, s_["p"]) for s_ in stalls_in]
        PL, far = room_for_stalls(PL, PLv, side, min(ks), max(ks), col["wall_v"], col["wall_t"])
        if far > 0.05:
            PLv = left_of(tangents(PL, closed=False))
            s_pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PL, axis=0), axis=1))]
            log(f"  pit lane: moved up to {far:.1f} m away from the pit buildings beside the stalls (Heat 5 needs {STALL_ROOM:.0f} m between "
                "the lane and the wall for a car in its stall)")
            ks = [near(PL, s_["p"]) for s_ in stalls_in]              # and off the wall across the lane again before and after them
            PL, far = off_the_walls(PL, col["wall_v"], col["wall_t"], g_all.height, (min(ks), max(ks)))
            if far > 0.05:
                PLv = left_of(tangents(PL, closed=False))
                s_pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PL, axis=0), axis=1))]
    ks = [near(PL, s_["p"]) for s_ in stalls_in]
    if ks and len(PL) > 40:                                          # the row that counts is the one on this side of a hairpin (one_arm)
        b_ = np.interp(s_pl, s_pl[::2], np.abs(np.nan_to_num(curvature(PL[::2], 4))))
        arm = one_arm(PL, s_pl, b_, float(s_pl[min(ks)]) - 1.0, float(s_pl[max(ks)]) + 1.0, 5.0, 20.0)
        ks = [k for k in ks if arm is None or arm[0] <= s_pl[k] <= arm[1]] or ks
    PL, far = wide_round(PL, col["wall_v"], col["wall_t"], g_all.height, (min(ks), max(ks)) if ks else None)
    if far > 0.05:
        PLv = left_of(tangents(PL, closed=False))
        s_pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PL, axis=0), axis=1))]
        log(f"  pit lane: taken up to {far:.1f} m wider round its tight bends (Heat 5's cars cut them, and scraped along the wall inside with "
            "the field behind them)")
    PL, far = ease_jogs(PL, col["wall_v"], col["wall_t"], g_all.height)
    if far > 0.05:
        PLv = left_of(tangents(PL, closed=False))
        s_pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PL, axis=0), axis=1))]
        log(f"  pit lane: a short sideways jog in it drawn out, up to {far:.1f} m (one car that didn't make it stood across the lane there and "
            "nobody else got out)")

    def at_s(sv):
        sv = float(np.clip(sv, 0, s_pl[-1]))
        j = min(int(np.searchsorted(s_pl, sv, side="right") - 1), len(s_pl) - 2)
        f = (sv - s_pl[j]) / max(s_pl[j + 1] - s_pl[j], 1e-9)
        p = PL[j] + (PL[j + 1] - PL[j]) * f
        t_ = PL[min(j + 3, len(PL) - 1)] - PL[max(j - 2, 0)]    # over 5 m: one segment of a lane that was moved sideways can point anywhere
        t_[1] = 0
        return p, t_ / max(np.linalg.norm(t_), 1e-9)

    # base's stall set: preference values in the base's order along its own lane (entry -> exit) + pace stall
    bst = CAT.mb_world(did, "MGIPitStalls")[0]
    bpz = [c for c in CAT.mb_world(did, "MGICenterline") if c["_go_name"] == "PitLine1"][0]
    BP = np.array([CAT.wpt(bpz, p) for p in bpz["m_p"]])
    BP = BP[:len(BP) // 2 * 2]
    BPM = (BP[0::2] + BP[1::2]) / 2
    bs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(BPM[:, [0, 2]], axis=0), axis=1))]
    real = [(bs[near(BPM, CAT.wpt(bst, e["position"]))], e["preference_order"]) for e in bst["m_l"] if e["preference_order"] != 1000000]
    real.sort()
    prefs_in_order = [p for _, p in real]
    n_st = len(prefs_in_order)
    # closest the stalls may stand: 5.6 m (cars are 5.2 m), or the base's own spacing when that is tighter. Taken from the stalls' own
    # distances: the stations above tie where the base's pit line is thinned on its straights (bsp = 0.0 on 29 of the 30 asphalt bases),
    # which switched this floor off: a short pit lane got the full field 2.8 m apart instead of a capped field
    min_gap = min(5.6, 0.95 * stall_pitch([CAT.wpt(bst, e["position"]) for e in bst["m_l"] if e["preference_order"] != 1000000]))
    min_gap = max(min_gap, STALL.HALF_L * 2 + 0.1)
    # our stall stations along the lane: the car stands where the source's stall is, its stall point BACK m further on
    def station(p):
        k = near(PL, p)
        return float(s_pl[k] + np.clip(np.dot(p - PL[k], tangents(PL[max(k - 1, 0):k + 2], closed=False)[1 if k else 0]), -0.75, 0.75))
    ss = sorted(station(s_["p"]) + STALL.BACK for s_ in stalls_in)
    own = sorted(station(to_h5(s_["p"], y_off)) + STALL.BACK for s_ in pit.get("stalls") or [] if not s_.get("added"))
    lo_lim, hi_lim = 10.0, s_pl[-1] - 10.0 - (15.0 if fx.get("pace_stall") else 0.0)
    lon = lane_lon(Mc, PL, float(step))
    past = np.where(np.diff(lon) < -len(Mc) * step / 2)[0]
    sx = float(s_pl[past[0] + 1]) if len(past) else (0.0 if lon[0] < SF_START else None)      # lane metres where it passes S/F
    if sx is not None and ss and sx < ss[0] < sx + 80.0 and hi_lim - (sx + SF_START + 12.0) > min_gap * (MIN_FIELD + 8):
        # pit road starts just after the S/F line (Mount Panorama): no stall in its first metres, a lane inside one lap may have to start
        # behind them (SF_START)
        lo_lim = sx + SF_START + 12.0
    # the stalls the build adds stay on the stretch of pit road that is off the racing surface (pits outside a short track: the lane to
    # them runs along the track's edge, and the filled row put cars on the track there), when a field fits on it
    lo_all, hi_all = lo_lim, hi_lim
    zone = stall_zone(Mc, np.linalg.norm((C[0::2] - C[1::2])[:, [0, 2]], axis=1) / 2, PL, PLv, side, car_lat,
                      np.searchsorted(s_pl, (ss[0] + ss[-1]) / 2)) if ss else None
    if zone:
        z_lo, z_hi = max(lo_lim, float(s_pl[zone[0]])), min(hi_lim, float(s_pl[zone[1]]) - (15.0 if fx.get("pace_stall") else 0.0))
        if z_hi - z_lo >= min_gap * (MIN_FIELD - 1):
            lo_lim, hi_lim = z_lo, z_hi
    stalls, banners = [], []
    bf = fx.get("banner") or [-4.0, 0.2, 0.32, -1.0, 1.0]

    from scipy.ndimage import median_filter
    # how far beside the lane the source's stalls are, along the lane (the row need not run parallel to it)
    if stalls_in:
        k_ = np.argsort([near(PL, s_["p"]) for s_ in stalls_in])
        lat_s = np.array([s_pl[near(PL, stalls_in[k]["p"])] for k in k_])
        lat_v = np.array([float(np.dot(stalls_in[k]["p"] - PL[near(PL, stalls_in[k]["p"])], PLv[near(PL, stalls_in[k]["p"])])) * side for k in k_])
        lat_v = np.clip(median_filter(lat_v, 5, mode="nearest"), car_lat - 2.5, car_lat + 2.5)
    lat_of = lambda sv: float(np.clip(np.interp(sv - STALL.BACK, lat_s, lat_v), 2.0, 9.0)) if stalls_in else car_lat

    def room(p, dv, most=14.0):
        """m from p along dv to the first wall, over the ground"""
        return float(np.min([solid.first(p[None] + np.array([0, h, 0]), dv[None] * [1.0, 0.0, 1.0], most)[0] for h in (0.35, 0.8)]))

    def point_lat(p, dv, sv):
        """How far beside the lane the stall point goes: the car stands SIDE m nearer to the lane (stalls.py). In front of any wall
        there (Bathurst 2026-11-30: every stall point was 1 m inside the garages and the car never moved), and with the room Heat 5's own
        tracks have on its other side where the pit road is wide enough for that. And LANE_LAT from the lane's middle where the wall on
        the stall side lets it: Heat 5's AI passes the stalls 7 m out from the stall points, and for some 50 m after the last one. On its
        own tracks the points are 6.4 - 12.7 m from the middle, so that is at the middle or between it and the stalls. Ours were 3.5 -
        5.7 m from it, as the source's stalls are: the cars left the middle for a line up to 3.5 m on its far side just before the first
        stall and held it past the last one, into the wall wherever the pit road narrows there (Magione: 19 of 39 cars never got back out
        of the pits, Highlands: 200 s a stop)."""
        want = max(lat_of(sv) + STALL.SIDE, LANE_LAT)
        crew, over = room(p, dv), room(p, -dv)
        most = crew - STALL.WALL_GAP
        if want + over < STALL.FREE:
            want = min(STALL.FREE - over, want + 2.5)
        return max(min(want, most), STALL.SIDE + 1.0), want > most + 1e-6

    spots = STALL.Spots(g_all.height, col["wall_v"], col["wall_t"], PL)

    def make_stall(sv):
        """One stall at lane station sv -> (stall, banner, problems, stall point moved)."""
        p, t_ = at_s(sv)
        Lp = left_of(t_)
        p_lat, moved = point_lat(p, Lp * side, sv)
        q = p + Lp * side * p_lat
        h = hgt(g_all, q, p[1] + 1.5)
        q[1] = h if h is not None else p[1]
        # what made the first in-game studio test fail (Bathurst 2026-11-30) and cars stuck at the start of a practice, checked on every
        # stall of every track where the game really puts the car: ground under it, nothing drivable over it, no wall touching it, a way out
        why, car = spots.faults(q, t_, -Lp * side)
        bpos = q + t_ * bf[0] + Lp * side * bf[1] + np.array([0, bf[2], 0])
        zax = banner_forward(t_, side, bf)
        yaw = math.atan2(zax[0], zax[2])
        return (dict(position=q.tolist(), forward=t_.tolist(), car=car.tolist()),
                dict(pos=bpos.tolist(), rot=[0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]), why, moved)

    row_ = PL + PLv * side * np.array([lat_of(x) for x in s_pl])[:, None]                   # where the cars would stand, along the lane
    # and where the stall points stand, further out: on the inside of a bend they are closer together still. Measured along the cars only,
    # every two neighbours in a bend of 60 m radius clashed, one of each pair was shut, again and again: 4 stalls where 35 fit
    k2_ = np.arange(0, len(PL), 2)
    pl_ = np.interp(np.arange(len(PL)), k2_, [point_lat(PL[k], PLv[k] * side, s_pl[k])[0] for k in k2_])
    rows_ = [row_, PL + PLv * side * pl_[:, None], PL + PLv * side * (pl_ - STALL.SIDE)[:, None]]
    along_ = np.r_[0, np.cumsum(np.min([np.diff(s_pl)] + [np.linalg.norm(np.diff(r_[:, [0, 2]], axis=0), axis=1) for r_ in rows_], axis=0))]
    along = lambda sv: float(np.interp(sv, s_pl, along_))
    made = {}

    # stalls the build adds or moves: on pavement and on the same piece of pit road as the track's own, not beyond a barrier across the row
    # nor in the grass (Montreal: one squeezed in front of a barrier, three behind it, and room for ten at the row's other end)
    paved_ = np.ones(len(PL), bool)
    base_ = own if len(own) > 1 else ss
    if len(base_) > 1:
        def on_road(P_):
            out = []
            for q in P_:
                f, h = g_full.height(q[0], q[2], q[1] + 1.0), g_all.height(q[0], q[2], q[1] + 1.0)
                out.append(f is not None and (h is None or f >= h - 0.05))
            return np.array(out, bool)
        ok_, cut_, road_ = PITROOM.spots(row_, on_road, col["wall_v"][col["wall_t"]] if len(col["wall_t"]) else np.zeros((0, 3, 3)))
        a_, b_ = (int(np.clip(np.searchsorted(s_pl, x - STALL.BACK), 0, len(PL) - 1)) for x in (base_[0], base_[-1]))
        if road_[a_:b_ + 1].mean() >= 0.6:                       # else the track's own stand on grass or dirt too
            i_, j_ = PITROOM.stretch(ok_, cut_, a_, b_)
            z_lo, z_hi = max(lo_lim, float(s_pl[i_]) + STALL.BACK), min(hi_lim, float(s_pl[j_]) + STALL.BACK)
            # a paddock's pit road brought nearer to the track: the field a little smaller, but none in the grass by the way out of the track
            if (z_hi - z_lo) / min_gap + 1 >= min(PADDOCK_FIELD if pit_within else MIN_FIELD, n_st):
                paved_ = road_
                lo_lim, hi_lim = z_lo, z_hi
                lo_all, hi_all = max(lo_all, z_lo), min(hi_all, z_hi)

    def good(sv):
        made[round(sv, 3)] = r = make_stall(sv)
        return not r[2] and bool(paved_[int(np.clip(np.searchsorted(s_pl, sv - STALL.BACK), 0, len(PL) - 1))])
    # no stalls round a tight bend of a narrow pit road when the field fits on the rest of it: a car in its stall there leaves no way
    # past (Highlands short: the whole field stood behind one car)
    bend_ = curvature(PL[::2], 4) if len(PL) > 40 else np.zeros(len(PL[::2]))
    bend_ = np.interp(s_pl, s_pl[::2], np.abs(np.nan_to_num(bend_)))
    across_ = {}

    neck_ = {}

    def width_at(sv):
        k = int(sv // 2)
        if k not in across_:
            p, t_ = at_s(min(max(k * 2.0, 0.0), float(s_pl[-1])))
            across_[k] = room(p, left_of(t_)) + room(p, -left_of(t_))
        return across_[k]

    def width_near(sv):
        """the same without the gaps in a wall: a hole of 2 or 4 m gives nobody room (Laguna Seca's way in read as open)"""
        return min(width_at(max(sv + d, 0.0)) for d in (-4.0, -2.0, 0.0, 2.0, 4.0))

    def neck_at(sv):
        """the same between two wall ends that don't stand right across from each other: the least room on either side within 3 m (Nogaro: a
        gap of 6 m, one end 2 m further on than the other, with stalls before and after it: 55 % served, 268 s in the lane)"""
        k = int(sv // 2)
        if k not in neck_:
            side_ = []
            for g in (1.0, -1.0):
                side_.append(min(room(p, left_of(t_) * g) for d in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
                                 for p, t_ in (at_s(min(max(k * 2.0 + d, 0.0), float(s_pl[-1]))),)))
            neck_[k] = min(sum(side_), width_at(sv))
        return neck_[k]

    def tight(sv):
        """no stall here: the road is too narrow for a car in its stall and one passing it, here or over the next 14 m, where the car pulls
        out and the others come back in line (Magione had one at the mouth of a 6 m wide bend between two walls: the passing lane the AI
        lays 7 m off a stall ended in the end of the pit wall, and the whole field stood behind the first car there)"""
        bent = max(np.interp(sv + d, s_pl, bend_) for d in (-10.0, -5.0, 0.0, 5.0, 10.0)) > 1 / 45.0
        return (width_near(sv) if bent else width_at(sv)) < (14.0 if bent else 8.4) or min(width_at(x) for x in np.arange(sv - 4.0, sv + STALL_AHEAD + 0.1, 2.0)) < 8.4

    ew = {sg: pit_edge(PL, PLv, sg, col["wall_v"], col["wall_t"]) for sg in (side, -side)}      # how far the lane may reach on each side

    def shut_in(sv):
        """no stall here either: the line the AI passes it on, LANE_LAT out from the stall point, is in the wall across the lane. Laguna Seca:
        five stalls in the curved way in, 3.4 m either side of the lane, and the whole field stood behind the first car in one of them"""
        q = (made.get(round(sv, 3)) or make_stall(sv))[0]["position"]
        return LANE_LAT - float(np.linalg.norm((np.array(q) - at_s(sv)[0])[[0, 2]])) > float(np.interp(sv, s_pl, ew[-side])) - DRIVE_LEAST

    def lay(first, lo, hi, ok):
        """STALL.lay_out, and again without the worse one of any two whose stall points or cars come too close to each other: where the row
        steps sideways (the end of a building) that is not seen along the lane"""
        shut = []
        for _ in range(9):
            free = lambda sv: all(abs(sv - x) > 1.0 for x in shut) and ok(sv)
            got, own_ = STALL.lay_out([x for x in first if all(abs(x - y) > 1.0 for y in shut)], n_st, lo, hi, free, min_gap, along=along)
            S_ = [(made.get(round(x, 3)) or make_stall(x)) for x in got]
            near_ = lambda a, b: min(np.linalg.norm(np.subtract(a[0][k], b[0][k])[[0, 2]]) for k in ("position", "car")) < STALL.HALF_L * 2 + 0.1
            clash = [k for k in range(1, len(got)) if near_(S_[k - 1], S_[k])]
            if not clash:
                break
            shut += [got[k] if S_[k][3] or not S_[k - 1][3] else got[k - 1] for k in clash]
        return got, own_
    first = own if len(own) > 1 else ss
    # a hairpin in the pit road (Laguna Seca, round the last corner): stalls on one side of it only. The AI lays its line by the stalls 40 m
    # before the first one and past them all, so with stalls on both arms it cut across the hairpin and the field locked up there
    arm = one_arm(PL, s_pl, bend_, lo_lim, hi_lim)
    if arm and STALL.lay_out([], n_st, *arm, lambda sv: not tight(sv) and good(sv), min_gap, along=along)[0][MIN_FIELD - 1:]:
        log(f"  pit stalls: all on one side of the hairpin in the pit road ({arm[0]:.0f} .. {arm[1]:.0f} m of the lane)")
        lo_lim, hi_lim = arm
        lo_all, hi_all = arm
        first = [x for x in first if arm[0] <= x <= arm[1]]
    chosen, n_own = lay([x for x in first if not tight(x)], lo_lim, hi_lim, lambda sv: not tight(sv) and good(sv))
    n_shut = sum(shut_in(x) for x in chosen)
    if 0 < n_shut < 0.5 * len(chosen):                               # on a pit road that is as narrow all along, the row stays
        free_ = lambda sv: not tight(sv) and good(sv) and not shut_in(sv)
        got = lay([x for x in first if not tight(x) and not shut_in(x)], lo_lim, hi_lim, free_)
        if len(got[0]) >= max(0.8 * len(chosen), MIN_FIELD):
            log(f"  pit stalls: none in the {n_shut} places where the pit road is too narrow to pass a car in its stall")
            chosen, n_own = got
        else:
            n_shut = 0
    else:
        n_shut = 0
    if len(chosen) < n_st and not n_shut:
        chosen, n_own = lay(first, lo_lim, hi_lim, good)
    elif sum(tight(x) for x in first):
        log(f"  pit stalls: none in the tight, narrow bend of the pit road ({sum(tight(x) for x in first)} of the track's were): one car "
            "in its stall there closes the road")
    if len(chosen) < n_st and (lo_lim, hi_lim) != (lo_all, hi_all):
        more, k_ = lay(first, lo_all, hi_all, good)
        if len(chosen) < MIN_FIELD and len(more) > len(chosen):
            chosen, n_own = more, k_
    elif lo_lim > lo_all + 1 or hi_lim < hi_all - 1:
        log(f"  pit stalls: kept to the {hi_lim - lo_lim:.0f} m of pit road that is off the racing surface ({lo_lim:.0f} .. {hi_lim:.0f} m "
            f"of the {s_pl[-1]:.0f} m lane)")
    # one row: no stall alone beyond a part of the pit road too narrow to pass a car in its stall. The AI lays its pit lanes by the stalls
    # all along the pit road; with one stall before the 6 m wide bend at Magione's pit entry they ran into the end of the pit wall there
    cuts = [k for k in range(1, len(chosen)) if min(width_at(x) for x in np.arange(chosen[k - 1], chosen[k] + 0.1, 2.0)) < 8.4
            or min(neck_at(x) for x in np.arange(chosen[k - 1], chosen[k] + 0.1, 2.0)) < 7.0]
    row = max(np.split(np.arange(len(chosen)), cuts), key=len) if len(chosen) else []
    if MIN_FIELD <= len(row) < len(chosen):
        log(f"  pit stalls: {len(chosen) - len(row)} beyond a narrow part of the pit road left out (the cars passing a stall there would "
            "meet the wall where the road narrows): all stalls are in one row")
        chosen = [chosen[k] for k in row]
        n_own = sum(1 for x in chosen if any(abs(x - y) < 0.01 for y in own))
    # Heat 5's AI passes the stalls LANE_LAT out from the stall points, whatever the lane does: it leaves the middle between the lane's
    # edges some 40 m before the first stall and is back on it 60 - 100 m after the last. Our stall points are nearer than that to the
    # middle on a narrow pit road, so its line is on the far side of the middle, and where the pit road narrows before or after the
    # stalls, in the wall (Highlands: 1.1 m from the wall 45 m after the last stall, every car crept along it; Magione: the end of the
    # pit wall in the bend at the entry, 19 of 39 cars never got out of the pits). There the edges are laid so that their middle is that
    # much nearer to the stalls, and a stall right after or before such a place is left out.
    jz = np.arange(0, len(PL), 2)

    lead, offs = [0], []
    # the pit entry box (wall_order): the AI leaves the lane's middle for its line past the stalls from 20 m before it on. Taken for the
    # first place clear of the track, the lane was laid out wrong for it wherever the box stands further on (AVUS: the cars went over
    # towards the stalls right before the end of a wall on that side, and the field stood behind the one that hit it)
    chw_ = np.linalg.norm((C[0::2] - C[1::2])[:, [0, 2]], axis=1) / 2
    ok_w = [j for j in range(len(PL)) for i in (near(Mc, PL[j]),) if np.linalg.norm((PL[j] - Mc[i])[[0, 2]]) - 3.0 >= chw_[i]]
    gap_w = [float(np.linalg.norm((PL[j] - Mc[i])[[0, 2]]) - chw_[i]) for j in range(len(PL)) for i in (near(Mc, PL[j]),)]
    line_w = [float(np.linalg.norm((PL[j] - R[near(R, PL[j])])[[0, 2]])) for j in range(len(PL))]
    zone_w = pit_zone(pit, PL, y_off)
    bends_w = tight_ends(PL, col["wall_v"], col["wall_t"])

    def gate_at(s0, s1):
        sj = (int(round(s0)), int(round(s1)))
        for k in range(len(GATE_ROOM)):                       # as the box itself is placed below
            got = wall_order(gate_places(gap_w, line_w, k, 0, sj), len(PL), 0, sj, zone_w, bends=bends_w)[0]
            if got and got[0] <= sj[0]:
                break
        return float(s_pl[got[0]]) if got else 0.0

    def edges(chosen):
        """-> (stall-side and far-side reach of the edges at every second lane point, the AI's line to the far wall before / after the stalls)"""
        sv, s0, s1 = s_pl[jz], chosen[0], chosen[-1]
        s_wall = gate_at(s0, s1)
        wz = np.clip(1 - np.maximum(0.0, np.maximum(s0 - 20 - sv, sv - (s1 + 20))) / 20.0, 0, 1)
        near_, far_ = ew[side][jz], ew[-side][jz]
        pts_ = [float(np.linalg.norm((np.array((made.get(round(v, 3)) or make_stall(v))[0]["position"]) - at_s(v)[0])[[0, 2]])) for v in chosen]
        row_out = car_lat + STALL.SIDE
        a = np.minimum(np.where(wz > 0, np.maximum(3.5, wz * row_out), 3.5), near_)
        b = np.minimum(3.4, far_)
        n_in = int(((b < 3.3) | (near_ < np.where(wz > 0, np.maximum(3.5, wz * row_out), 3.5) - 0.1)).sum())
        if np.median(np.array(pts_) - np.interp(chosen, sv, (a - b) / 2)) < NARROW_ROW:
            a = np.where(wz > 0, np.minimum(a, np.maximum(a - EDGE_IN * wz, 3.0)), a)
        mid = (a - b) / 2                                          # the edges' middle, m from the lane towards the stalls
        # one stall sets that line for the whole lane: the one with the lowest number (lead_stall)
        off = [float(np.linalg.norm((np.array((made.get(round(v, 3)) or make_stall(v))[0]["position"]) - at_s(v)[0])[[0, 2]]))
               - float(np.interp(v, sv, mid)) for v in chosen]
        lead[0] = lead_stall(off, kept_prefs(prefs_in_order, len(chosen)), [turn_at(PLv, s_pl, v) for v in chosen])
        by_ = (sv > s0 - 40.0) & (sv < s1 + DRIVE_OUT[0])
        lead[0] = roomier_lead(off, lead[0], [turn_at(PLv, s_pl, v) for v in chosen], float((far_ + mid)[by_].min()) if by_.any() else 0.0)
        lat = [off[lead[0]]] * 2
        offs[:] = off
        w = np.where(sv < s0, max(LANE_LAT - lat[0], 0.0) * np.clip((sv - (min(s_wall, s0 - DRIVE_IN[1]) - DRIVE_IN[0])) / DRIVE_IN[0], 0, 1),
                     np.where(sv > s1, max(LANE_LAT - lat[1], 0.0) * np.clip((s1 + DRIVE_OUT[1] - sv) / (DRIVE_OUT[1] - DRIVE_OUT[0]), 0, 1), 0.0))
        out_ = (sv < s0 - 2.0) | (sv > s1 + 2.0)
        clear = lambda m: far_ + m - w                             # the AI's line to the wall across the lane
        g = np.clip(np.minimum(DRIVE_CLEAR - clear(mid), (near_ - far_) / 2 - (mid - w)), 0, None) * out_ * (w > 0.05)
        if (g > 0.05).any():
            from scipy.ndimage import gaussian_filter1d, maximum_filter1d
            g = gaussian_filter1d(maximum_filter1d(g, 5), 2, mode="nearest") * out_
            a2 = np.minimum(a + g, near_)
            b2 = np.clip(a2 - 2 * (mid + g), np.minimum(b, np.where(near_ + far_ < TIGHT, TIGHT_EDGES - a2, np.maximum(LANE_NARROW - a2, 1.2))), b)
            a, b = np.where(g > 0.05, a2, a), np.where(g > 0.05, b2, b)
            mid = (a - b) / 2
        a, b, mid = off_line(PL[jz], PLv[jz] * side, a, b, near_, far_, np.where(out_, w, 0.0),
                             out_ | (sv < s_wall - DRIVE_IN[0]))        # before the entry box it drives the middle past stalls too
        c = clear(mid)
        return a, b, n_in, [float(c[k & (w > 0.05)].min()) if (k & (w > 0.05)).any() else 99.0 for k in ((sv < s0 - 2.0) & (sv > s0 - 40.0), sv > s1 + 2.0)], float(g.max())
    # stalls we added past the last place the exit box can stand (the lane is on the track from there on): their cars come back into a pit road
    # that is over (Croft: at the tip of the pit wall, 32 cars against it, 0 without those stalls)
    last_ok = max((j for j in ok_w if j <= len(PL) - 4), default=None)
    if last_ok is not None and s_pl[last_ok] < chosen[-1]:
        keep = [x for x in chosen if x < s_pl[last_ok] - 8.0]
        if len(keep) >= max(MIN_FIELD, 0.75 * len(chosen)):
            log(f"  pit stalls: the last {len(chosen) - len(keep)} left out: past the pit road's end, where it is on the track already")
            chosen = keep
            n_own = sum(1 for x in chosen if any(abs(x - y) < 0.01 for y in own))
    # nor at the first place the entry box can stand: a car has to be on pit road before it can turn in (Bridge City: the car with the stall
    # 10 m behind the box missed it every lap and came back in, 96 of 151 stops served, 98 of 108 without the first two stalls)
    first_ok = min((j for j in ok_w if j >= 2), default=None)
    first_m = FIRST_STALL
    if first_ok is not None and from_crew_side(PL[first_ok], PLv[first_ok] * side, R):
        first_m += ACROSS                                    # they come in over the stall side and are across the lane only 20 m after the box (Galesburg)
    if first_ok is not None and chosen[0] < s_pl[first_ok] + first_m:
        keep = [x for x in chosen if x >= s_pl[first_ok] + first_m]
        if len(keep) >= max(MIN_FIELD, 0.75 * len(chosen)):
            log(f"  pit stalls: the first {len(chosen) - len(keep)} left out: within {first_m:.0f} m of the pit road's start, the cars drove past them")
            chosen = keep
            n_own = sum(1 for x in chosen if any(abs(x - y) < 0.01 for y in own))
    # nor right behind a gap between walls: the AI goes over to its line past the stalls in the last 40 m before them, and that swing ended
    # at the wall (Nogaro: the first stall 18 m behind a 6 m gap, 184 times against its corner, 144 s in the lane)
    necks = [x for x in np.arange(max(chosen[0] - NECK_CLEAR, 0.0), chosen[0], 1.0) if neck_at(x) < 7.5]
    if necks and necks[-1] > s_pl[first_ok if first_ok is not None else 0]:
        keep = [v for v in chosen if v >= necks[-1] + NECK_CLEAR]
        if len(keep) >= max(MIN_FIELD, 0.75 * len(chosen)):
            log(f"  pit stalls: the first {len(chosen) - len(keep)} left out: within {NECK_CLEAR:.0f} m behind a narrow gap between walls, where the "
                "cars still swing out to pass them")
            chosen = keep
            n_own = sum(1 for x in chosen if any(abs(x - y) < 0.01 for y in own))
    # nor right behind a tight bend between walls at the pit entry: the entry box needs its place between the two (Adelaide: 31 m, 40 of 67
    # stops served and 255 s in the lane)
    for x, y in bends_w:
        need = s_pl[min(y, len(s_pl) - 1)] + BEND_OUT + BEND_IN
        if s_pl[x] < chosen[0] < need:
            keep = [v for v in chosen if v >= need]
            if len(keep) >= max(MIN_FIELD, 0.75 * len(chosen)):
                log(f"  pit stalls: the first {len(chosen) - len(keep)} left out: right behind the tight bend at the pit entry, where the cars "
                    "sort themselves out")
                chosen = keep
                n_own = sum(1 for x_ in chosen if any(abs(x_ - y_) < 0.01 for y_ in own))
    # nor on both sides of a step to the side in the pit road: the AI's line past the stalls keeps one distance from them, so it can't follow
    # the step (Dijon: 4 stalls before the lane goes in round the tip of the pit wall, the car in the third hit 42 times, 106 s in the lane)
    for x, y in side_steps(PL):
        mid_ = (s_pl[x] + s_pl[min(y, len(s_pl) - 1)]) / 2
        a_, b_ = [v for v in chosen if v < mid_], [v for v in chosen if v >= mid_]
        if not a_ or not b_ or min(len(a_), len(b_)) > 0.25 * len(chosen):
            continue
        keep = [v for v in b_ if v >= s_pl[min(y, len(s_pl) - 1)]] if len(b_) > len(a_) else [v for v in a_ if v <= s_pl[x]]
        if len(keep) >= max(MIN_FIELD, 0.7 * len(chosen)):
            log(f"  pit stalls: the {'first' if len(b_) > len(a_) else 'last'} {len(chosen) - len(keep)} left out: on the other side of a step to the "
                "side in the pit road from the rest")
            chosen = keep
            n_own = sum(1 for x_ in chosen if any(abs(x_ - y_) < 0.01 for y_ in own))
    n_cut = [0, 0]
    while len(chosen) > max(MIN_FIELD, 0.8 * n_st):
        clr = edges(chosen)[3]
        if min(clr) >= DRIVE_LEAST:
            break
        k = int(np.argmin(clr))
        chosen = chosen[1:] if k == 0 else chosen[:-1]
        n_cut[k] += 1
    if sum(n_cut):
        n_own = sum(1 for x in chosen if any(abs(x - y) < 0.01 for y in own))
        log(f"  pit stalls: {' and '.join(f'the {w_} {n}' for n, w_ in zip(n_cut, ('first', 'last')) if n)} left out: Heat 5's AI drives "
            f"{LANE_LAT:.1f} m out from the stall points from the end of the pit entry to 60 m after the last, and the pit road is too "
            "narrow for that so close to them")
    # and no stall where the car in it stands in that line itself: at the narrow ends of a pit road the first or last one was hit by nearly
    # everybody going by at the pit speed limit (Martinsville 1998, Magione, Citrus County)
    n_hit = 0
    for _ in range(6):
        edges(chosen)
        gone = in_the_line(offs, lead[0])
        if not gone or len(chosen) - len(gone) < max(MIN_FIELD, 0.8 * n_st):
            break
        chosen = [x for k, x in enumerate(chosen) if k not in gone]
        n_hit += len(gone)
    if n_hit:
        n_own = sum(1 for x in chosen if any(abs(x - y) < 0.01 for y in own))
        log(f"  pit stalls: {n_hit} left out where the pit road is so narrow that the cars going by would hit the one in its stall")
    if len(chosen) < LEAST_FIELD:
        why = [make_stall(sv)[2] for sv in ss]
        why = [f"stall {k + 1}: " + ", ".join(w) for k, w in enumerate(why) if w]
        raise DataError(f"the pit lane only has room for {len(chosen)} stalls ({min_gap:.1f} m apart; cars are 5.2 m), fewer than {LEAST_FIELD} "
                        f"cars: lengthen the pit lane or move the stalls onto open pit road (Pit road step)"
                        + (f". {len(why)} of the track's own {len(ss)} would hold the car in the game ({'; '.join(why[:3])}"
                           f"{'; ...' if len(why) > 3 else ''})" if why else ""))
    # a stall whose car nearly touches a wall, stands on the race track or is reached by a neighbour's pit box goes up to 3 m along the row
    chosen, n_tidy, left_ = tidy_row(chosen, make_stall, spots, lambda x: not tight(x) and lo_lim <= x <= hi_lim and good(x), along,
                                     lambda q: car_on_road(q, R, Lv, road_l, road_r))
    if n_tidy:
        log(f"  pit stalls: {n_tidy} moved up to 3 m along the row, clear of a wall, the race track or the next pit box")
    on_road_ = [x for x in chosen if car_on_road(make_stall(x)[0], R, Lv, road_l, road_r)]
    if on_road_ and len(chosen) - len(on_road_) >= MIN_FIELD:
        chosen = [x for x in chosen if x not in on_road_]
        log(f"  pit stalls: {len(on_road_)} left out where the car would stand on the race track")
    n_mouth = in_the_mouth([make_stall(x)[0] for x in chosen], R, Lv, road_l, road_r, max(MIN_FIELD, int(0.75 * len(chosen))))
    if n_mouth:
        chosen = chosen[n_mouth:]
        log(f"  pit stalls: the first {n_mouth} left out: the race track is right behind them there, and the cars come off it across these stalls")
    # the pace car stands in its stall all race, and the field drives into it where that is on the road (All American and Barberton, 2026-12:
    # 15 m past the last stall was the pit exit, 5 and 3 m from the racing line, and 36 of 40 cars piled up)
    s_pace = None

    out_more = [0.0]                       # m further from the lane than a car's stall there, for the pace car

    def pace_stall(sv):
        p, t_ = at_s(sv)
        q = p + left_of(t_) * side * (point_lat(p, left_of(t_) * side, sv)[0] + out_more[0])
        h = hgt(g_all, q, p[1] + 1.5)
        q[1] = h if h is not None else p[1]
        return dict(pref=1000000, position=q.tolist(), forward=t_.tolist())

    def off_road(q, by=PACE_CLEAR):
        i = near(R, np.array(q))
        lat = float((np.array(q) - R[i]) @ Lv[i])
        return abs(np.array(q)[1] - R[i][1]) > 4.0 or (lat - road_l[i] if lat > 0 else -lat - road_r[i]) >= by
    if fx.get("pace_stall"):
        # CMP, 2026-12: it stood 1.3 m from the middle of a pit exit 8 m wide, and everybody who had stopped queued behind it (233 s in the lane)
        e_ = edges(chosen)
        mid_, past = (e_[0] - e_[1]) / 2, offs[lead[0]] - LANE_LAT      # the AI's line past the stalls: that far from the edges' middle
        way_ = PL[jz] + PLv[jz] * side * mid_[:, None]                  # the middle of the lane's edges, which move over where walls come in

        def aside(q, sv):
            """m from the standing car to the lane's middle, or to the line the cars leaving their stalls keep to where that is nearer
            (Golden Gate: 2.7 m from the middle, in that line, hit 113 times)"""
            off = float(np.linalg.norm((np.array(q) - at_s(sv)[0])[[0, 2]])) - STALL.SIDE       # the car, not its stall point
            out = max(chosen0[0] - 20.0 - sv, sv - chosen0[1] - DRIVE_OUT[0])
            line = float(np.interp(sv, s_pl[jz], mid_)) + past * float(np.clip(1 - out / 20.0, 0, 1))
            return min(off, abs(off - line))

        chosen0 = chosen[0], chosen[-1]
        pass_ = min(PACE_PASS, float(np.median([aside((made.get(round(v, 3)) or make_stall(v))[0]["position"], v) for v in chosen])) - 0.3)

        def pit_side(q, x):
            """not across the race track from the pit lane, and the car itself, STALL.SIDE nearer to the lane than its stall point, off it too:
            by an oval with its pits outside it stood on the infield's edge, and the field hit it all race (Citrus County, Unity)"""
            p = at_s(x)[0]
            i, k_ = near(R, p), near(R, q)
            lp, lq = float((p - R[i]) @ Lv[i]), float((q - R[k_]) @ Lv[k_])
            v = (p - q) * [1, 0, 1]
            car = q + v * min(STALL.SIDE / max(float(np.linalg.norm(v)), 1e-6), 1.0)
            return lp * lq > 0 and off_road(car, 1.5)

        def joining(x):
            """the lane is on the race track within PACE_JOIN m: everybody turns out past there (Speedrome: it stood in the gap in the wall)"""
            if x + PACE_JOIN > float(s_pl[-1]):                    # or ends: the AI goes for its racing line from there (Golden Gate)
                return True
            for v in np.arange(x, x + PACE_JOIN + 0.1, 2.0):
                q = at_s(v)[0]
                i = near(R, q)
                lat = float((q - R[i]) @ Lv[i])
                if abs(q[1] - R[i][1]) < 4.0 and (lat - road_l[i] if lat > 0 else -lat - road_r[i]) < 1.0:
                    return True
            return False

        def inside(x):
            """on the inside of a bend of the lane: the cars pulling out of the last stalls cut across it (Golden Gate)"""
            t0, t1 = at_s(max(x - 10.0, 0.0))[1], at_s(min(x + 15.0, float(s_pl[-1])))[1]
            return float(t1 @ (left_of(t0) * side)) > 0.2 or sharp_near(way_, s_pl[jz], x)

        def fits_at(x):
            if tight(x) or not good(x) or (beside and (joining(x) or inside(x))):
                return False
            for more in PACE_OUT if beside else (0.0,):             # on a narrow pit road it stands deeper in than the stalls where there is room
                out_more[0] = more
                q = np.array(pace_stall(x)["position"])
                if more and (spots.faults(q, at_s(x)[1], -left_of(at_s(x)[1]) * side)[0]):
                    break
                if off_road(q) and pit_side(q, x) and (not beside or aside(q, x) >= beside):
                    return True
            out_more[0] = 0.0
            return False

        def pace_at(lo, hi, back=False):
            xs = np.arange(lo, hi, 1.0)
            return next((float(x) for x in (xs[::-1] if back else xs) if fits_at(float(x))), None)
        end_ = s_pl[-1] - 1.0
        n_was, row = len(chosen), list(chosen)
        # out of the way of pit road traffic too, for up to three stalls less if need be (Golden Gate: it stood 2.5 m from the middle of the
        # way out all race, with everybody who had stopped behind it), else off the road at least
        for beside, spare in ((pass_, 40), (min(pass_, PACE_LEAST), 40), ("row", 0), (pass_, 41), (min(pass_, PACE_LEAST), n_was - 3), (0.0, 40)):
            chosen = list(row)
            if beside == "row":
                # in one of the stalls' own places, the last one of the row that is far enough from the cars going by: at a narrow end of the
                # pit road the field pushed it into the way out, and nobody got past it (Martinsville 1998: 180 s in the lane)
                beside = min(pass_, PACE_LEAST)
                k = next((k for k in range(n_was - 1, -1, -1) if beside > 1.0 and fits_at(chosen[k])), None)
                if k is not None and n_was - 1 >= MIN_FIELD:
                    s_pace = chosen.pop(k)
                    break
                continue
            s_pace = pace_at(chosen[-1] + 15.0, min(chosen[-1] + 80.0, end_))
            while s_pace is None and len(chosen) > max(min(n_was, spare), MIN_FIELD):    # spare stalls make room for it first, then the stretch before the row
                chosen = chosen[:-1]
                s_pace = pace_at(chosen[-1] + 8.0, chosen[-1] + 40.0)
            if s_pace is None and (spare != 40 or not beside):                     # before the first stall the whole field comes in past it: after a place in the row
                s_pace = pace_at(max(chosen[0] - 60.0, 2.0), chosen[0] - 8.0, back=True)
            if s_pace is not None:
                break
        while s_pace is None and len(chosen) > MIN_FIELD:
            chosen = chosen[:-1]
            s_pace = pace_at(chosen[-1] + 8.0, chosen[-1] + 40.0)
        if s_pace is None:
            s_pace = min(chosen[-1] + 15.0, end_)
            log("  WARNING: no place off the road for the pace car by this pit road: cars may run into it where it stands (Pit road step: a longer pit lane)")
        elif len(chosen) < n_was or s_pace < chosen[0]:
            log(f"  pace car: 15 m past the last stall it would stand in the way; it gets a place {'before the first stall' if s_pace < chosen[0] else 'in the row' if s_pace < chosen[-1] else 'at the end of the row'}"
                + (f", {n_was - len(chosen)} stalls make room" if len(chosen) < n_was else ""))
    sp_ = np.diff([along(x) for x in chosen])
    log(f"  pit stalls: {len(chosen)} of the {n_st} {fx['display']} has, {n_own} where the track's own {len(own)} are, "
        f"{sp_.min():.1f} m apart at the least ({np.median(sp_):.1f} m mostly)"
        + (f": races here are capped to {len(chosen)} cars" if len(chosen) < n_st else ""))
    # fewer stalls: the lowest preference numbers, in the base's order along the lane
    prefs_in_order = kept_prefs(prefs_in_order, len(chosen))
    edges(chosen)
    k0 = int(np.argmin(prefs_in_order))
    if lead[0] != k0:
        prefs_in_order[k0], prefs_in_order[lead[0]] = prefs_in_order[lead[0]], prefs_in_order[k0]
        log(f"  pit stalls: stall {lead[0] + 1} of the row got the lowest number instead of stall {k0 + 1}, which stands nearer to or further "
            "from the lane than the row: Heat 5's AI lays its line past all stalls from that one (the whole field drove against a wall)")
    n_moved, lat_ = 0, []
    for k, sv in enumerate(chosen):
        st_, bn_, why, moved = made.get(round(sv, 3)) or make_stall(sv)
        n_moved += moved
        lat_.append(float(np.linalg.norm((np.array(st_["position"]) - at_s(sv)[0])[[0, 2]])))
        st_["pref"] = prefs_in_order[k]
        stalls.append(st_)
        banners.append(bn_)
    if fx.get("pace_stall"):
        stalls.append(pace_stall(s_pace))
        banners.append(None)
    if n_moved:
        log(f"  pit stalls: {n_moved} of {len(chosen)} stall points were behind a wall (garages) or too near the wall across the lane: moved")
    log("  pit stalls checked: ground under every car, nothing above, no wall touching a car or in its way out")
    if len(chosen) < n_st:
        stalls, banners = fill_stalls(stalls, banners, [p for _, p in real])
        log(f"  pit stalls: {n_st - len(chosen)} spare entries share the real stalls, so the game always finds one for every car")
    s_first, s_last = chosen[0], chosen[-1]
    # PitLine1 zig-zag every 2 m: lane +- 3.5 m, stall side widened to the car spot in the stall zone
    pitz = []
    ea, eb, n_in, clr, moved_ = edges(chosen)
    if moved_ > 0.05:
        log(f"  pit lane: its edges laid up to {moved_:.1f} m nearer to the stall side before the first or after the last stall: Heat 5's AI "
            f"drives {LANE_LAT:.1f} m out from the stall points there, which was closer than {DRIVE_CLEAR:.1f} m to the wall across the lane "
            f"(now {min(clr):.1f} m at the least)")
    if min(clr) < DRIVE_LEAST - 0.05:
        log(f"  WARN pit lane: the line Heat 5's AI drives {'before the first' if clr[0] < clr[1] else 'after the last'} stall comes within "
            f"{min(clr):.1f} m of the wall across the lane: cars may scrape along it there and hold the others up (widen the pit road's "
            "collision there, or move the stalls away from the narrow part in the Pit road step)")
    # a pit lane that starts or ends behind a wall: the cars steer straight for the track from its end (Daytona's road course)
    for at_, what in ((0, "starts"), (len(PL) - 1, "ends")):
        q_ = PL[at_]
        r_ = R[near(R, q_)]
        if walled(np.array([[r_[0], q_[1], r_[2]]]), q_[None])[0]:
            log(f"  WARN pit lane: it {what} behind a wall, {np.linalg.norm((r_ - q_)[[0, 2]]):.0f} m from the racing line: cars "
                f"{'coming in' if at_ == 0 else 'leaving the pits'} drive into that wall. Draw the lane on to where the wall ends (Pit road step)")
    # a hairpin between walls on the way in or out (Magione: 110 degrees round the end of the pit wall, 10 m radius, 6 m between the walls):
    # Heat 5's cars don't get round it in one go, each takes half a minute and the field stands behind it
    hp = [(float(x), 1 / float(np.interp(x, s_pl, bend_)), min(width_at(float(y)) for y in np.arange(x - 8.0, x + 8.1, 2.0)))
          for x in np.arange(10.0, s_pl[-1] - 10.0, 2.0)
          if (x < s_first - 5 or x > s_last + 5) and np.interp(x, s_pl, bend_) > 1 / HAIRPIN[0]]
    hp = [h for h in hp if h[2] < HAIRPIN[1]]
    if hp:
        x_, r_, w_ = min(hp, key=lambda h: h[1])
        log(f"  WARN pit lane: a bend of {r_:.0f} m radius with {w_:.0f} m between the walls, {x_:.0f} m along the pit lane "
            f"({'before' if x_ < s_first else 'after'} the stalls): Heat 5's cars need several goes to get round it, and in a race with "
            "pit stops the field queues there. If the track has another way into the pits, draw the pit lane along it (Pit road step)")
    for i_, j in enumerate(range(0, len(PL), 2)):
        c = PL[j].copy()
        Lp = PLv[j]
        sv = s_pl[j]
        stall_side, out_side = float(ea[i_]), float(eb[i_])
        sp_ = c + Lp * side * stall_side
        op_ = c - Lp * side * out_side
        for q in (sp_, op_):
            h = hgt(g_all, q, c[1] + 1.5)
            if h is not None:
                q[1] = h
        lp_, rp_ = (sp_, op_) if side > 0 else (op_, sp_)
        pitz += [lp_, rp_] if fx.get("pit_first_left") else [rp_, lp_]
    if n_in:
        log(f"  pit lane: its edges reached past a wall over {n_in * 2} m, brought in (the AI drove against the wall two and three wide, and "
            "nobody got to the stalls)")
    PZ = np.array(pitz)
    PT2 = tangents(PL, closed=False)[::2]
    PZ[0::2], PZ[1::2] = no_fold(PZ[0::2], PT2), no_fold(PZ[1::2], PT2)
    pitz = list(PZ)                                    # what is written is what was straightened
    PMp = (PZ[0::2] + PZ[1::2]) / 2

    # ---------------------------------------------------------------- pit wall triggers
    if os.environ.get("H5STUDIO_DUMP"):                # developer aid: the arrays of this step, to look at a failing track
        np.savez(os.environ["H5STUDIO_DUMP"], PL=PL, C=C, R=R, PZ=PZ, G=G, stalls=np.array([s_["p"] for s_ in stalls_in]))
    cmid = Mc
    chw = np.linalg.norm((C[0::2] - C[1::2])[:, [0, 2]], axis=1) / 2
    clear = []
    for j in range(len(PL)):
        i = near(cmid, PL[j])
        Dd = float(np.linalg.norm((PL[j] - cmid[i])[[0, 2]]))
        clear.append((Dd - 3.0 >= chw[i], i, Dd))
    okk = [j for j, c in enumerate(clear) if c[0]]
    if len(okk) < 10:
        raise DataError("the pit lane never gets clear of the racing surface (3 m): move it off the track (Pit road step). If it is a street circuit with the pits between two parts of the track (Monaco), Heat 5 can't tell which part the pit lane belongs to")
    def wall_box(j):
        _, i, Dd = clear[j]
        c = cmid[i].copy()
        dirv = PL[j] - c
        dirv[1] = 0
        dirv /= np.linalg.norm(dirv)
        Lseg = max(4 * (chw[i] + 0.5), (Dd + 3.5) * 4 / 3)
        midp = c + dirv * (Lseg / 2)
        midp[1] = c[1]
        yaw = math.atan2(dirv[0], dirv[2])
        half = Lseg / 2
        box = dict(pos=midp.tolist(), rot=[0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)], scale=[1.0, 1.0, 1.0],
                   size=dict(x=1.0, y=4.0, z=half), center=dict(x=0.0, y=0.0, z=0.0))
        rel = G[:, [0, 2]] - midp[[0, 2]]
        al = rel @ dirv[[0, 2]]
        sd = rel @ np.array([dirv[2], -dirv[0]])
        if int(((np.abs(al) <= half / 2) & (np.abs(sd) <= 0.5) & (np.abs(G[:, 1] - midp[1]) < 6)).sum()):
            return None, "touches the racing line"
        # the game intersects the box's z segment with the pit lane: it must cut a pit-lane segment, not just touch its end point
        # (Daytona RC: the lane starts already clear of the track, so the first clear sample is the lane's own end)
        if seg_cross(PMp, midp + dirv * half, midp - dirv * half) is None:
            return None, "does not cut the pit lane"
        return box, None

    # ---------------------------------------------------------------- S/F across the pit lane
    sfl = R[0] + Lv[0] * lefts[0]
    sfr = R[0] - Lv[0] * rights[0]
    # the line runs from the track edge on the far side, across the track, on across the whole pit lane (Dover's runs 34.5 m; Daytona
    # RC's pit lane passes 77 m from its S/F): square to the track, or aimed at the nearest pit-lane point when square misses (<= 45 deg),
    # at most 200 m, and it must not cross the racing line anywhere else (cars there would count a lap)
    jn = int(np.argmin(np.linalg.norm((PMp - R[0])[:, [0, 2]], axis=1)))
    pit_left = float(np.dot(PMp[jn] - R[0], Lv[0])) > 0
    a_end, b_far = (sfr.copy(), sfl.copy()) if pit_left else (sfl.copy(), sfr.copy())
    perp = (b_far - a_end) * [1, 0, 1]
    perp /= np.linalg.norm(perp)
    cands = [("square to the racing line", a_end, perp)]
    to_pit = (PMp[jn] - a_end) * [1, 0, 1]
    if np.linalg.norm(to_pit) > 1e-6:
        to_pit /= np.linalg.norm(to_pit)
        if float(np.dot(to_pit, perp)) > math.cos(math.radians(45)):
            cands.append(("aimed at the pit lane", a_end, to_pit))
    # square to the track itself: the line Heat 5 counts the pit lane's laps against (sf_wrap_gap). Through the racing line's own S/F
    # point, as far out on the far side as the track edge.
    tdir = track_dir(Mc)
    across = np.array([-tdir[1], 0.0, tdir[0]]) * (1.0 if pit_left else -1.0)
    a_sq = R[0] - across * float(np.linalg.norm((a_end - R[0])[[0, 2]]))
    cands.append(("square to the track", a_sq, across))
    edges = [PZ[0::2], PZ[1::2]]
    nC = len(Mc)
    why = "it never reaches the pit lane within 200 m"
    found = []
    for label, a_try, dirsf in cands:
        b_try = a_try + dirsf * 200.0
        hits = seg_hits(PMp, a_try, b_try)
        if not hits:
            continue
        # across the FIRST pass of the pit lane only (New Smyrna's lane runs round the whole infield: the far side must not count)
        t0 = hits[0][1]
        ts = [t for E in edges for (_, t) in seg_hits(E, a_try, b_try) if t <= t0 + 15.0 / 200.0]
        length = sf_span(max([t0] + ts) * 200.0, float(np.linalg.norm((b_far - a_end)[[0, 2]])), float(np.dot(dirsf, perp)))
        b_try = a_try + dirsf * length
        other = [k for k, _ in seg_hits(np.vstack([Mc, Mc[:1]]), a_try, b_try) if 3 <= k <= nC - 4]
        if other:
            why = f"it would cross the racing line again {other[0] * step} m from S/F"
            continue
        gap = sf_wrap_gap(Mc, PMp, a_try, b_try)
        found.append((label, a_try.copy(), b_try, seg_cross(PMp, a_try, b_try), gap))
        if label == cands[0][0] and gap is not None and abs(gap) <= SF_WRAP_TOL:
            break                              # the line as it always was
    first_j, last_j = 3, len(PL) - 4

    def find_walls(entry_js, exit_js):
        got = walls_at(entry_js, exit_js, True)
        return got if not got[2] else walls_at(entry_js, exit_js, False)

    def walls_at(entry_js, exit_js, own):
        """WallEntry1 / WallExit1 at the first usable lane point of each list -> (boxes, their pit nodes, None) or (None, None, why)."""
        trig, kw, j_ent = {}, {}, None
        for name, order in (("WallEntry1", entry_js[:400]), ("WallExit1", exit_js[:400])):
            why = "no clear stretch of pit lane"
            whys = {}
            for j in order:
                if name == "WallExit1" and j < j_ent + 20:       # the exit box after the entry box
                    continue
                box, why = wall_box(j)
                if box and own:
                    # the game takes the first place the box cuts the lane: on a lane longer than the lap that can be its other pass
                    # (Albany-Saratoga's dirt oval: the exit box landed on the entry's place)
                    z2 = np.array([box["rot"][1] * box["rot"][3] * 2, 0.0, 1 - 2 * box["rot"][1] ** 2]) * box["size"]["z"]
                    at = seg_cross(PMp, np.array(box["pos"]) + z2, np.array(box["pos"]) - z2)
                    if at is None or abs(at * 2 - j) > 40:
                        box, why = None, "cuts another part of the pit lane"
                if box:
                    trig[name] = box
                    if name == "WallEntry1":
                        j_ent = j
                    break
                whys[why] = whys.get(why, 0) + 1
            if name not in trig and whys:
                why = max(whys, key=whys.get)
            if name not in trig:
                return None, None, (f"{name}: no place for Heat 5's pit wall box ({why}): start / end the pit lane further from the track "
                                    "(Pit road step)")
            t_ = trig[name]
            yaw_ = 2 * math.atan2(t_["rot"][1], t_["rot"][3])
            zax_ = np.array([math.sin(yaw_), 0, math.cos(yaw_)])
            kw[name] = seg_cross(PMp, np.array(t_["pos"]) + zax_ * t_["size"]["z"], np.array(t_["pos"]) - zax_ * t_["size"]["z"])
            if kw[name] is None:
                return None, None, f"{name}: the pit wall box does not cut the pit lane (physimpl: 'Can't find intersection for pit')"
        return trig, kw, None

    def crossing_way():
        """The lane passes S/F: the line runs across it where Heat 5's lap count starts again."""
        notes = []
        log = notes.append                         # said only when this way is the one taken
        if not found:
            raise DataError(f"Heat 5 needs the start / finish line to run across the pit lane (the game panics on load otherwise), but {why}: "
                            "move the S/F line next to pit road, or run the pit lane past the S/F line (Start & grid / Pit road steps)")
        # square to the racing line while that crosses the pit lane where Heat 5's lap count wraps, else the line that comes nearest to
        # that place (the check below decides whether it is near enough)
        sf_label, a_end, b_end, kx, sf_gap = found[-1] if found[-1][0] == cands[0][0] else \
            min(found, key=lambda f_: abs(f_[4]) if f_[4] is not None else 1e9)
        if sf_label != cands[0][0] or (found[0][4] is not None and abs(found[0][4]) > SF_WRAP_TOL):
            g0 = found[0][4] if found[0][0] == cands[0][0] else None
            log(f"  S/F line {sf_label}" + (f": square to the racing line it crosses the pit lane {abs(g0):.1f} m "
                                             f"{'before' if g0 > 0 else 'after'} the place where Heat 5 starts the lap count again "
                                             "(its pit-lane check allows under 2 m)" if g0 is not None else "")
                + (f"; now {abs(sf_gap):.1f} m" if sf_gap is not None else ""))
        # the pit pairs as written: none but the one on the S/F line where the lap count may wrap (pit_pairs_at_sf); the rest of this
        # step keeps working on all of them, 2 m apart
        window = wrap_window(Mc, PMp, a_end, b_end)
        pit_out, snap, n_out = pit_pairs_at_sf(pitz, a_end, b_end, window)
        if snap is None:
            pit_out, snap = pitz, kx
        if n_out:
            log(f"  pit lane: {n_out} of its points by the S/F line left out (Heat 5 may start the lap count again anywhere from "
                f"{-window[0]:.1f} m before to {window[1]:.1f} m after the line there; only the point on the line may lie in that stretch)")
        drops, late = lap_drops(center, pit_out, snap)
        over = crosses_pit(Mc, PMp, drops[0][1:] if drops else ())
        if over is not None:
            raise DataError(f"another part of the track (about {over * step} m into the lap) crosses pit road. Heat 5 numbers pit road by the nearest "
                            "piece of track and stops at the loading screen ('lonidx goes in reverse') where that piece belongs to another part "
                            "of the lap: this layout needs a pit road elsewhere (Pit road step), or another layout of the track")
        if drops:
            back_at.append(PMp[min(max(x[0] for x in drops), len(PMp) - 1)])
            raise DataError(f"Heat 5's pit-lane check would fail ('lonidx goes in reverse' at pit node {drops[0][0]} of {len(pit_out) // 2}, "
                            f"S/F line at {snap}): about {(snap - drops[0][0]) * 2} m before the S/F line the pit lane is nearer to another "
                            "part of the track than to the part it runs along, or doubles back; move or smooth it there (Pit road step)")
        if late:
            raise DataError(f"Heat 5's pit-lane check would fail ('lonidx goes in reverse' at pit node {late[0]} of {len(pit_out) // 2}, "
                            f"S/F line at {snap}): about {(late[0] - snap) * 2} m after the S/F line the pit lane still counts as before it "
                            "(the track bends at the S/F line, or the pit lane lies far from it); move the S/F line to a straight part "
                            "beside pit road (Start & grid step)")
        own = game_drops(center, pit_out, (a_end, b_end))
        if own:
            raise DataError(f"Heat 5's pit-lane check would fail ('lonidx goes in reverse' {own[0][0]} m along the pit lane, where the lane is "
                            f"nearer to a part of the track {own[0][1] - own[0][2]} of Heat 5's points further back): the pit lane is far from "
                            "the track there or bends sharply; move or smooth it there (Pit road step)")
        back = steps_back(center, pit_out, snap)
        sure = [b_ for b_ in back if b_[1] - b_[2] > 30]
        if sure:
            raise DataError(f"Heat 5's pit-lane check would fail ('lonidx goes in reverse' at pit node {sure[0][0]} of {len(pit_out) // 2}, "
                            f"S/F line at {snap}): about {(sure[0][0] - snap) * 2} m after the S/F line the pit lane is nearer to a part of "
                            f"the track {(sure[0][1] - sure[0][2]) * step} m further back than to the part it runs along; move or smooth it there "
                            "(Pit road step)")
        if back:
            log(f"  note: about {(back[0][0] - snap) * 2} m after the S/F line the pit lane steps back {(back[0][1] - back[0][2]) * step} m along "
                f"the track (pit node {back[0][0]}{', and at ' + str(len(back) - 1) + ' more places' if len(back) > 1 else ''}); Heat 5 "
                "allows 5 of its own centre nodes, which are 4 - 24 m apart: not seen in the game yet")
        # the pit road's own ends when the project has them, else the first / last clear place either side of the S/F crossing
        # (Bristol's lane runs most of the lap round the infield: the first clear place from the end lay before S/F)
        zone = pit_zone(pit, PL, y_off)
        stalls_j = (int(round(s_first)), int(round(s_last)))
        turn_x = past_turn(PL, stalls_j[1])
        def placed(before, after):
            t_ = find_walls(*wall_order(gate_places(gap_w, line_w, before, after, stalls_j), len(PL), 2 * kx, stalls_j, zone, bends=bends_w, turn=turn_x))
            return None if t_[2] or not t_[1]["WallEntry1"] < t_[1]["WallExit1"] else (2 * t_[1]["WallEntry1"], 2 * t_[1]["WallExit1"])
        room = widen_gates(placed, stalls_j)
        if any(room):
            log("  pit wall boxes: no place 3 m clear of the track " + " and ".join(
                w for w, k in (("before the first stall", room[0]), ("after the last stall", room[1])) if k)
                + ": put where pit road is closer to it, so that the stalls lie between them")
        ent, ext = wall_order(gate_places(gap_w, line_w, *room, stalls_j), len(PL), 2 * kx, stalls_j, zone, bends=bends_w, turn=turn_x)
        trig, kw, bad = find_walls(ent, ext)
        if turn_x is not None and not bad and 2 * kw["WallExit1"] >= turn_x - 12:
            log(f"  pit wall boxes: the one after the stalls stands behind the sharp turn there, {2 * kw['WallExit1'] - stalls_j[1]:.0f} m after the last stall (the cars cut across the grass before it)")
        if bad:
            raise DataError(bad)
        if not kw["WallEntry1"] < kw["WallExit1"]:
            raise DataError(f"the pit entry wall must come before the exit wall along the pit lane (got pit nodes {kw['WallEntry1']}, "
                            f"{kw['WallExit1']}; S/F crossing {kx}): the pit lane needs a stretch clear of the track on both sides of the "
                            "stalls (Pit road step)")
        if zone:
            def beside(d, way, other, which):
                return (f"{d:.0f} m {way} the {which} stall" if d >= 0.5 else f"at the {which} stall" if d > -0.5 else
                        f"{-d:.0f} m {other} the {which} stall (no clear place {way} it)")
            log(f"  pit wall boxes at the pit road's own ends: entry {abs(kw['WallEntry1'] * 2 - zone[0]):.0f} m from its start, "
                f"{beside(s_first - kw['WallEntry1'] * 2, 'before', 'after', 'first')}; exit {abs(kw['WallExit1'] * 2 - zone[1]):.0f} m "
                f"from its end, {beside(kw['WallExit1'] * 2 - s_last, 'after', 'before', 'last')}")
        if kx > kw["WallExit1"]:
            log(f"  the S/F line crosses the pit lane {(kx - kw['WallExit1']) * 2} m after the exit wall (the pit road ends before the "
                "line, as on Heat 5's own Talladega)")
        elif kx < kw["WallEntry1"]:
            log(f"  the S/F line crosses the pit lane {(kw['WallEntry1'] - kx) * 2} m before the entry wall (the pit road starts after the "
                "line: no Heat 5 track of its own is laid out like this, not seen in the game yet)")
        return a_end, b_end, kx, trig, kw, pit_out, snap, n_out, window, sf_label, sf_gap, notes

    why_sf = why
    one_lap, fail, back_at = False, None, []
    try:
        a_end, b_end, kx, trig, kw, pit_out, snap, n_out, window, sf_label, sf_gap, notes = crossing_way()
        for s_ in notes:
            log(s_)
    except DataError as e:
        fail = str(e)
    if fail:
        # pits outside the track or away from the S/F line (Chili Bowl, Wall Stadium), or a lane that only merges onto the track past
        # S/F (Slinger): no crossing. physimpl then checks the lonidx over the WHOLE lane (FUN_180015d60), so the lane has to lie inside
        # one lap, the way Heat 5's Bristol has its second pit road. The S/F line stays where the track has it, across the track only.
        j_a = int(np.searchsorted(s_pl, min(s_first, s_first if s_pace is None else s_pace)))
        j_b = int(np.searchsorted(s_pl, min(max(s_last + (15.0 if fx.get("pace_stall") else 0.0), s_pace or 0.0), s_pl[-1])))
        j0, j1, why_not = one_lap_lane(Mc, chw, PL, j_a, j_b, step=step)
        if why_not is not None and s_pace is not None and s_pace > s_last + 15.5:
            # the pace car's stall was put further on, clear of a narrow part: when the lane cannot be kept that far, it stands where
            # it always stood, 15 m past the last stall
            jb2 = int(np.searchsorted(s_pl, min(s_last + 15.0, s_pl[-1])))
            j0b, j1b, why2 = one_lap_lane(Mc, chw, PL, j_a, jb2, step=step)
            if why2 is None:
                j0, j1, j_b, why_not = j0b, j1b, jb2, None
                k_pace = next(k for k, s_ in enumerate(stalls) if s_.get("pref") == 1000000)
                out_more[0] = 0.0
                stalls[k_pace] = pace_stall(min(s_last + 15.0, s_pl[-1] - 1.0))
        if why_not is None:
            PL1, pitz1, clear1 = PL[j0:j1 + 1], pitz[j0:2 * (j1 // 2) + 2], clear[j0:j1 + 1]
            PM1 = (np.array(pitz1)[0::2] + np.array(pitz1)[1::2]) / 2
            sf_a, sf_b = sfl + Lv[0] * 2.0, sfr - Lv[0] * 2.0
            if seg_hits(PM1, sf_a, sf_b):
                sf_a, sf_b = sfl.copy(), sfr.copy()
            drops = lonidx_drops(center, pitz1) or game_drops(center, pitz1)
            if seg_hits(PM1, sf_a, sf_b):
                why_not = "it still touches the S/F line"
            elif drops:
                why_not = f"it runs backwards along the track at pit node {drops[0][0]} ('lonidx goes in reverse')"
        if why_not is None:
            whole = (PL, pitz, PZ, PMp, clear, okk)
            PL, pitz, clear = PL1, pitz1, clear1
            PZ = np.array(pitz)
            PMp = PM1
            okk = [j for j, c in enumerate(clear) if c[0]]
            last_j = len(PL) - 4
            ja, jb = j_a - j0, j_b - j0
            # the boxes round the stalls when there is room (pit road = between them), else anywhere clear, entry first
            sj1 = (ja, jb)
            gl = (gap_w[j0:j1 + 1], line_w[j0:j1 + 1])
            def around(before, after):
                g_ = gate_places(*gl, before, after, sj1)
                return [j for j in g_ if first_j <= j <= ja], [j for j in reversed(g_) if jb <= j <= last_j]
            def placed1(before, after):
                t_ = find_walls(*around(before, after))
                return None if t_[2] or not t_[1]["WallEntry1"] < t_[1]["WallExit1"] else (2 * t_[1]["WallEntry1"], 2 * t_[1]["WallExit1"])
            room = widen_gates(placed1, sj1)
            for ent, ext in (around(*room), ([j for j in okk if first_j <= j], [j for j in reversed(okk) if j <= last_j])):
                trig, kw, why_not = find_walls(ent, ext)
                if not why_not and not kw["WallEntry1"] < kw["WallExit1"]:
                    why_not = f"the entry wall box would come after the exit one (pit nodes {kw['WallEntry1']}, {kw['WallExit1']})"
                if not why_not:
                    break
            if why_not:
                PL, pitz, PZ, PMp, clear, okk = whole
        if why_not and not found:
            raise DataError("Heat 5 needs the pit lane either crossed by the start / finish line or wholly inside one lap (entry after the "
                            f"line, exit before it; the game panics on load otherwise). Here the line cannot cross it ({why_sf}), and as a "
                            f"lane inside one lap it does not work because {why_not}: move the S/F line next to pit road, or keep the whole "
                            "pit lane on one side of it (Start & grid / Pit road steps)")
        if why_not:
            raise DataError(f"{fail} [as a pit lane inside one lap, with no S/F crossing, it does not work either: {why_not}]")
        if back_at and j0 > 60 and j_a - j0 < 60:                         # Shanghai: 6 of 17 stops served, 10 cars stood on the track
            log(f"  WARNING: {j0} m of the pit lane before the S/F line can't be used (it runs close to another corner there), so it starts only "
                f"{j_a - j0} m before the first stall. AI cars will queue there or miss their stalls: move the pit lane away from that corner "
                "(Pit road step), or the S/F line to the other side of pit road (Start & grid step)")
        one_lap, kx = True, None
        pit_out, snap, n_out, window, sf_label, sf_gap = pitz, None, 0, None, "across the track only", None
        a_end, b_end = (sf_b, sf_a) if pit_left else (sf_a, sf_b)
        if j0 or j1 < len(whole[0]) - 1:
            log(f"  pit lane: {j0} m at its start and {len(whole[0]) - 1 - j1} m at its end left out, so it stays {SF_GAP:.0f} m clear of the "
                "S/F line")
        log("  pit lane: it does not pass the start / finish line (or only merges there), so it is built as a lane inside one lap, "
            "like the second pit road of Heat 5's own Bristol: the S/F line stays across the track only")
        log(f"    (crossed by the line it did not work: {fail})")
    for q in (a_end, b_end):
        h = hgt(g_all, q, R[0][1] + 2.0)
        q[1] = h if h is not None else R[0][1]
    sf = [b_end.tolist(), a_end.tolist()] if pit_left else [a_end.tolist(), b_end.tolist()]
    # Heat 5's AI has ONE side per track for pit road (AI table pit_side, the base's): a driver who wants to pit first moves to that
    # edge of the track (physimpl FUN_18000e990), and the stalls are taken to be on that side of the lane too (FUN_18003e230)
    ai_side = stall_side_differs(side, fx.get("pit_side"))
    if ai_side:
        log(f"  pit road: its stalls are on the {ai_side[0]} of the lane and on {fx['display']} on the {ai_side[1]}: the mod tells Heat 5's AI drivers "
            "to look for it here (aitune.pit_lines)")
    dmax = max(float(np.min(np.linalg.norm((PMp - np.array(s_["position"]))[:, [0, 2]], axis=1))) for s_ in stalls)
    if dmax > 18.0:
        raise DataError(f"a pit stall is {dmax:.0f} m from the pit lane (Heat 5 limit ~20 m): move the stalls closer (Pit road step)")

    # ---------------------------------------------------------------- flag offset (the base's distance before S/F, scaled to this lap)
    rows = {r["name"]: r for r in CAT.rows_of(did)}
    sfd = CAT.mb_world(did, "MGISFLine")[0]
    sfd_mid = (CAT.wpt(sfd, sfd["m_a"]) + CAT.wpt(sfd, sfd["m_b"])) / 2
    G0, _, base_lap = ghost_trace(did)
    sG = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G0, axis=0), axis=1))]
    lapG = sG[-1] + np.linalg.norm(G0[0] - G0[-1])
    d_flag = (sG[near(G0, np.array(rows["FlagOffset"]["pos"]))] - sG[near(G0, sfd_mid)]) % lapG
    if d_flag > lapG / 2:
        d_flag -= lapG
    d_new = float(np.clip(d_flag * lap_m / lapG, -250.0, -40.0)) if d_flag < 0 else float(np.clip(d_flag * lap_m / lapG, 40.0, 250.0))
    n_cars = min(len(chosen), DIRT.FIELD if dirt else 40)
    if is_road:
        d_abs, n_grid, back = grid_room(R, abs(d_new), n_cars)
        if d_abs < abs(d_new) - 1 or n_grid < n_cars:
            log(f"  start: the field lined up round the tight corner {back:.0f} m before the S/F line (cars stood in it before the green flag): "
                f"flag {abs(d_new):.0f} -> {d_abs:.0f} m from the line" + (f", races here are capped to {n_grid} cars" if n_grid < n_cars else ""))
            d_new, n_cars = math.copysign(d_abs, d_new), n_grid
    flag = R[int(round(d_new)) % len(R)] + [0, 0.3, 0]

    gp = dict(center=[p.tolist() for p in center], pit=[p.tolist() for p in pit_out], ghost=ghost, sf=sf, stalls=stalls, banners=banners,
              trig=trig, flag=flag.tolist(), lap_m=float(lap_m), y_off=y_off, route=R[::4].tolist(),
              checks=dict(sf_cross_pit_node=kx, entry=kw["WallEntry1"], exit=kw["WallExit1"], stall_max_m=round(dmax, 1),
                          lonidx_drops=0, pit_one_lap=one_lap, pit_ai_other_side=bool(ai_side),
                          sf_line=sf_label, sf_wrap_gap_m=None if sf_gap is None else round(sf_gap, 2),
                          sf_wrap_window_m=None if window is None else [round(window[0], 2), round(window[1], 2)],
                          sf_pit_node=snap, pit_pairs_left_out=n_out,
                          pit_m=round(float(s_pl[-1]), 1), field_max=n_cars if n_cars < min(n_st, 40) else 0, gear_scale=round(gear_scale, 4), base_lap_m=round(float(lapG), 1), base_cup_lap=round(float(base_lap), 3), cup_lap=round(cup, 2), model_lap=round(t_model, 2), flag_m=round(d_new, 1)),
              ai=tune, dirt=dirt,
              model=dict(a_lat=cal["a_lat"], vmax=cal["vmax"], acc=list(map(float, cal["acc"])), brk=list(map(float, cal["brk"]))))
    if dirt:                    # laps per tank, tire wear and driver ratings are scaled from the tables' own track, not from the base
        gp["checks"].update(base_lap_m=dirt["lap_m"], base_cup_lap=dirt["lap_s"])
    pm_ = np.array(pit_out, float)
    lost_ = max(linemark.behind(g_["p"], resample((pm_[0::2] + pm_[1::2]) / 2, 1.0, closed=False)[0]) for g_ in ghost.values()) if len(pm_) > 8 else 0.0
    if lost_ > linemark.LOST:
        gp["checks"]["line_lost_m"] = round(lost_)
        log(f"  pit lane: it leaves out a corner where the track turns back; Heat 5's AI cars would turn round after the pits and drive back to it "
            f"({lost_:.0f} m): the TrackAI plugin has them look for the racing line again there")
    off_ = boxes_off(stalls, banners, R, Lv, road_l, road_r, pit_out, col["wall_v"], col["wall_t"])
    gp["checks"]["pit_box_off"] = [p for v in off_.values() for p in v]
    if gp["checks"]["pit_box_off"]:
        log("  pit boxes: " + ", ".join(f"{len(v)} {k}" for k, v in off_.items() if v) + ": the mod leaves these out (the crew still works there)")
    gp["warn"], w_at = pitwarn.place(gp)
    if w_at:
        log(f"  pit road warning: the PIT ROAD SPEED message and the spotter's call come {' and '.join(str(w) for w in w_at)} m before the pit entry")
    elif not dirt:
        log("  pit road warning: none on this track (the pit lane runs on the race track right up to the pit entry, so every car would be warned)")
    json.dump(gp, open(os.path.join(out_dir, "gameplay.json"), "w"))
    log(f"  gameplay: {len(center) // 2} centre pairs, {len(pit_out) // 2} pit pairs, {n_st} stalls"
        f"{' + pace stall' if fx.get('pace_stall') else ''}, "
        + (f"pit lane inside one lap, S/F not crossed (walls at nodes {kw['WallEntry1']} / {kw['WallExit1']} of {len(pitz) // 2}), "
           if one_lap else f"S/F crosses the pit lane at node {kx} (walls {kw['WallEntry1']} / {kw['WallExit1']}), ")
        + f"flag {d_new:+.0f} m")
    try:
        plot(gp, col, os.path.join(out_dir, "gameplay.png"), v_cup)
    except Exception as e:      # the picture is a convenience
        log(f"  (gameplay.png skipped: {e})")
    return gp


GRID_ROW, GRID_FRONT = 12.0, 134.0       # m a row of two takes; m from the flag's distance to the front row (5.5 s at 55 mph pit speed)


def grid_room(R, flag, cars, tight=18.0, least=40.0):
    """Heat 5 lines the field up before the S/F line: the first row at the flag's distance + 5.5 s of pit speed, then 12 m a row. 40 cars on
    a street circuit reach back round the last hairpin (Long Beach: 360 m before the line) and stand in it. -> (flag distance, cars
    that fit, metres from the line back to the last tight corner)"""
    k = np.abs(curvature(R))
    at = np.where(k > 1.0 / tight)[0]
    back = float(len(R) - at[-1]) if len(at) else 1e9
    free = back - 10.0 - GRID_FRONT
    rows = (cars + 1) // 2
    flag = float(np.clip(free - rows * GRID_ROW, least, max(flag, least)))
    return flag, max(min(cars, 2 * int((free - flag) // GRID_ROW)), min(MIN_FIELD, cars)), back


def wall_ends(room, ahead=6, near=4.0, step=1.5, room_for=3.3):
    """How much more than usual (m, every station) the line needs beside a wall that begins all at once next to it: cars run up to 2 m
    beside the line and meet the end of the wall head on, not along its side (Nuerburgring sprint: the divider at the hairpin begins
    2.3 m from the line, one car after another stopped dead against it and the field queued behind). room = to the first wall, 1 m."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    r = np.minimum(np.where(np.isfinite(room), room, 40.0), 40.0)
    then = np.roll(r, -ahead)
    m = (r - then > step) & (then < near)
    out = np.zeros(len(r))
    out[np.where(m)[0]] = 1.0
    out = np.roll(maximum_filter1d(out, 2 * ahead + 13, mode="wrap"), ahead // 2)
    return np.clip(gaussian_filter1d(out, 5.0, mode="wrap") * 1.15, 0, 1) * (room_for - LINE_WALL_ROAD)


def more_room(n, spots, need):
    """settings.line_room = [[from m, to m, room], ...] (metres from S/F along the racing line): the line stays at least `room` m from
    the walls there -> how much more than usual (m, n stations). For a wall that comes in at a slant and just ends beside the line:
    wall_ends sees no step there (Nordschleife 24h, chicane before the line: every car hit the end of that rail and pitted each lap)."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    out = np.zeros(n)
    for a, b, room in spots or []:
        i = np.arange(int(a), int(b) + (n if b < a else 0) + 1) % n
        out[i] = np.maximum(out[i], max(float(room) - need, 0.0))
    return gaussian_filter1d(maximum_filter1d(out, 25, mode="wrap"), 6.0, mode="wrap") if out.any() else out


def shape_offsets(R, Lv, lefts, rights, tune):
    """Lateral move of the racing line (+ = to the left) for the AI step: smoothing pulls it toward a gaussian-smoothed copy of itself
    (4..30 m), then every point keeps at least 1 m (half a car) + wall_gap from both edges (centred where the track is narrower
    than that). The result is smoothed again and re-clipped, so the line never kinks and never leaves the road."""
    from scipy.ndimage import gaussian_filter1d
    n = len(R)
    off = np.zeros(n)
    if tune["smooth"] > 0:
        Rs = gaussian_filter1d(R, 4.0 + 26.0 * tune["smooth"], axis=0, mode="wrap")
        off = np.einsum("ij,ij->i", Rs - R, Lv)
    want = 1.0 + tune["wall_gap"] if tune["wall_gap"] > 0 else 0.5
    ls = gaussian_filter1d(lefts, 4.0, mode="wrap")         # smooth bounds: the clipped line follows them without steps
    rs = gaussian_filter1d(rights, 4.0, mode="wrap")
    m = np.minimum(want, np.maximum((ls + rs) / 2 - 0.3, 0.0))   # narrow places: as much room as there is, never infeasible
    hi = ls - m                       # most it may move left
    lo = m - rs                       # least (most to the right)
    for _ in range(4):
        off = gaussian_filter1d(np.clip(off, lo, hi), 4.0, mode="wrap")
    return np.clip(off, lo, hi)


STALL_ROOM = 6.0         # m from the lane to the first wall on the stall side: stall point = 4 m past a car that stands 1.5 m off the lane
STALL_WISH = 8.6         # m there, so that a car being served leaves the lane free for the others (Heat 5's own: 6.4 m at the least, 9 - 11 m
#                          mostly): the lane moves away from the stalls as far as the other side allows
STALL_PITCH = 6.2        # m between two stalls at the least (a car is 5.2 m). Heat 5's own have 7.1 - 14 m, but wider ones make the row longer, and
#                          one that reaches back into the pit entry's bend put the AI's lanes into the wall there (Imola: 7.0 jammed)


def room_for_stalls(PL, PLv, side, k0, k1, wall_v, wall_t, ends=45):
    """The 1 m pit lane moved off the pit buildings where the stalls are, as far as the wall on its other side allows (FAR_KEEP from it:
    the AI drives the lane's middle there, see LANE_LAT; it was 1.7 m and the cars scraped along that wall after the last stall).
    -> (lane, most m moved). 1960s tracks have the boxes right on the lane: Monaco 1966 has 2.5 m there, Kyalami 1967 4.9 m; all their
    stall points came out behind the wall and the build stopped."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
    from . import reach
    a, b = max(0, k0 - 25), min(len(PL), k1 + 40)
    if b - a < 20 or not len(wall_t):
        return PL, 0.0
    solid = reach.Walls(wall_v, wall_t)
    q, d = PL[a:b], PLv[a:b] * side
    in_, out = (np.min([solid.first(q + np.array([0, h, 0]), s * d, 30.0) for h in (0.35, 0.8)], axis=0) for s in (1.0, -1.0))
    in_, out = (np.where(np.isfinite(v), v, 30.0) for v in (in_, out))
    want = np.zeros(len(PL))
    want[a:b] = np.clip(np.minimum(STALL_WISH - in_, out - FAR_KEEP), 0.0, 5.0)
    want = gaussian_filter1d(maximum_filter1d(want, 25), 10, mode="nearest")
    cap = np.full(len(PL), 5.0)
    cap[a:b] = np.maximum(out - FAR_KEEP + 0.2, 0.0)
    # the limit comes in and goes out over some metres too: where the wall across the lane ends, the lane stepped 2 - 3 m sideways within
    # one metre (Magione: the stall there stood 60 degrees across the lane)
    cap = np.minimum(gaussian_filter1d(minimum_filter1d(cap, 31, mode="nearest"), 8, mode="nearest"), cap)
    want = np.minimum(want, cap)
    x = np.arange(len(PL))
    want *= np.clip(np.minimum(x, len(PL) - 1 - x) / ends, 0, 1)          # the lane still leaves and joins the track where it did
    return PL - PLv * side * want[:, None], float(want.max())


FAR_KEEP = 2.4                 # m the lane's middle keeps from the wall across the lane when it makes room for the stalls
STALL_AHEAD = 14.0             # m of road at least 8.4 m wide after a stall (and 4 m before it)
LANE_LAT = 6.9                 # m from a stall point to the line Heat 5's AI drives past the stalls (measured: 6.6 - 7.4)
WALL_OFF = 3.8            # m the middle of the pit lane keeps from a wall where the road is wide enough
LEAD_ROOM = 2.2           # m more than that on the way in and out: Capital City's cars scraped along the wall two abreast (153 touches, 20 with it)


LINE_SMOOTH = 8.0              # m: before the entry box Heat 5's AI drives the lane's middle smoothed this much (fits 76 raced tracks to 0.3 m)
LINE_TWO = 1.8                 # m more where the road is open on its other side
LINE_CLEAR = 2.7               # m that line keeps from the walls beside it where there is the room


def off_line(P, N, a, b, near_, far_, w, out, step=2.0):
    """The lane's edges (a m towards the stalls, b m the other way from the lane points P, `step` m apart) laid so that the line the AI
    really drives, their middle smoothed, w m further from the stalls, keeps LINE_CLEAR from the walls (near_ / far_ m off P), or runs
    midway between them where that is less. Only where `out`. It cuts every bend, and round the end of a wall that was the wall (AVUS: 40 of 40
    cars touched it, 232 s in the lane). -> (a, b, middle)"""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d
    mid = m0 = (a - b) / 2
    more = lambda other: LINE_CLEAR + LINE_TWO * np.clip((other - 8.0) / 3.0, 0, 1)      # room for two abreast where the other side is open
    lo, hi = -minimum_filter1d(far_, 5) + more(near_), minimum_filter1d(near_, 5) - more(far_)
    c = (lo + hi) / 2
    lo, hi = np.where(lo > hi, c, lo), np.where(lo > hi, c, hi)
    for _ in range(12):
        L = gaussian_filter1d(P + N * (mid - w)[:, None], LINE_SMOOTH / step, axis=0, mode="nearest")
        o = np.einsum("ij,ij->i", (L - P)[:, [0, 2]], N[:, [0, 2]])
        go = gaussian_filter1d((np.clip(o, lo, hi) - o) * out, 1.5, mode="nearest") * out
        if np.abs(go).max() < 0.05:
            break
        mid = np.clip(mid + go, np.minimum(m0, 1.5 - far_), np.maximum(m0, near_ - 1.5))
    ch = np.abs(mid - m0) > 0.05
    half = np.minimum((a + b) / 2, np.maximum(np.minimum(near_ - mid, far_ + mid), TIGHT_EDGES / 2))
    return np.where(ch, mid + half, a), np.where(ch, half - mid, b), np.where(ch, mid, m0)


def off_the_walls(PL, wall_v, wall_t, height, stalls=None, most=5.0):
    """The 1 m pit lane moved off a wall it runs along (nearer than WALL_OFF) towards the open side, to the middle at the most. Many AC pit
    lanes cut round the end of the pit wall at a metre: Magione's edges were 3.2 m apart there with 10 m of open road. Between the first
    and the last stall it stays (room_for_stalls). -> (lane, most m moved)"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
    from . import reach
    if len(PL) < 60 or not len(wall_t):
        return PL, 0.0
    solid, P0 = reach.Walls(wall_v, wall_t), PL
    x = np.arange(len(PL))
    keep, lead = np.clip((np.minimum(x, len(PL) - 1 - x) + 10) / 30.0, 0, 1), np.zeros(len(PL))
    if stalls:
        d = np.maximum(stalls[0] - x, x - stalls[1])
        keep = np.minimum(keep, np.clip(d / 12.0, 0, 1))
        lead = np.clip((d - 50.0) / 30.0, 0, 1)
    for _ in range(4):
        N = left_of(tangents(gaussian_filter1d(PL, 3, axis=0, mode="nearest"), closed=False))
        a, b = (np.min([solid.first(PL + np.array([0, h, 0]), g * N, 20.0) for h in (0.35, 0.8)], axis=0) for g in (1.0, -1.0))
        a, b = (minimum_filter1d(np.where(np.isfinite(v), v, 20.0), 5, mode="nearest") for v in (a, b))
        # far from the stalls with open road on the other side (the lane shares it with the track there): room for two abreast
        off = lambda far_: WALL_OFF + LEAD_ROOM * lead * np.clip((far_ - 9.0) / 4.0, 0, 1)
        push = lambda near_, far_: np.clip(np.minimum(off(far_) - near_, (far_ - near_) / 2), 0, most)
        go = push(b, a) - push(a, b)                                          # + = to the left
        go = (gaussian_filter1d(maximum_filter1d(np.maximum(go, 0), 7), 4, mode="nearest")
              - gaussian_filter1d(maximum_filter1d(np.maximum(-go, 0), 7), 4, mode="nearest")) * keep
        Q = PL + N * go[:, None]
        for k in np.where(np.abs(go) > 0.05)[0]:                               # only onto ground level with the lane
            h = height(Q[k][0], Q[k][2], PL[k][1] + 1.5)
            if h is None or abs(h - PL[k][1]) > 0.35:
                go[k] = 0.0
        go = np.sign(go) * minimum_filter1d(np.abs(go), 3)
        if np.abs(go).max() < 0.1:
            break
        PL = PL + N * go[:, None]
        w = np.clip(gaussian_filter1d((np.abs(go) > 0.05).astype(float), 4) * 3, 0, 1)[:, None]
        PL = PL * (1 - w) + gaussian_filter1d(PL, 2.5, axis=0, mode="nearest") * w
    far = float(np.linalg.norm((PL - P0)[:, [0, 2]], axis=1).max())
    return (resample(PL, 1.0, closed=False)[0], far) if far > 0.05 else (P0, 0.0)


def wide_round(PL, wall_v, wall_t, height, stalls=None, tight=22.0, most=2.0, room=2.4, within=3.2):
    """The 1 m pit lane moved to the outside of its tight bends: Heat 5's cars cut them by about 30 / radius m (Sochi: 2.1 m in a bend of
    14 m, Shanghai 2.0 m in one of 15 m) and scraped along the wall inside with the field behind them. Only where a wall stands within
    `within` + the cut inside, and never nearer than `room` to the wall outside. -> (lane, most m moved)"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
    from . import reach
    n = len(PL)
    if n < 60 or not len(wall_t):
        return PL, 0.0
    S = gaussian_filter1d(PL, 2.0, axis=0, mode="nearest")
    T = tangents(S, closed=False)
    a = np.unwrap(np.arctan2(T[:, 2], T[:, 0]))
    k = np.zeros(n)
    k[5:-5] = (a[10:] - a[:-10]) / 10.0                                  # 1 / radius; + = the lane turns from +x to +z
    N = left_of(T)
    turn = np.sign(np.einsum("ij,ij->i", np.gradient(T, axis=0), N))      # + = it bends to the left
    turn = np.sign(gaussian_filter1d(turn * np.abs(k), 4))
    cut = np.where(np.abs(k) > 1.0 / tight, 30.0 * np.abs(k), 0.0)
    solid = reach.Walls(wall_v, wall_t)
    a, b = (np.min([solid.first(PL + np.array([0, h, 0]), g * N, 20.0) for h in (0.35, 0.8)], axis=0) for g in (1.0, -1.0))
    inside, outside = np.where(turn > 0, a, b), np.where(turn > 0, b, a)
    outside = -maximum_filter1d(-outside, 7)
    # round the end of a wall with open road beside it there is room for more: SAS 2009, 3.8 m off it, and every car still clipped it and
    # stood 10 s, the first one with nobody ahead (30 of 40 stood on the track behind them)
    free = outside > 10.0
    within, most = np.where(free, within + 2.0, within), np.where(free, most + 1.5, most)
    # a hairpin: they cut it by 4 m and more, and the first one that touches the corner inside stops everybody (Laguna Seca, 10 m;
    # Autodromo di Mores, 15 m)
    sharp = np.clip((HAIRPIN_R + 4.0 - 1.0 / np.maximum(gaussian_filter1d(np.abs(k), 4), 1e-6)) / 4.0, 0, 1)
    sharp = sharp * (np.abs(uniform_filter1d(k, 41) * 41) > HAIRPIN_TURN)
    within, most = within + 2.5 * sharp, most + 2.5 * sharp
    go = np.clip(np.minimum(within + cut - inside, outside - room), 0, most) * (cut > 0)
    x = np.arange(n)
    keep = np.clip(np.minimum(x, n - 1 - x) / 30.0, 0, 1)
    if stalls:
        keep = np.minimum(keep, np.clip(np.maximum(stalls[0] - x, x - stalls[1]) / 12.0, 0, 1))
    go = np.minimum(gaussian_filter1d(maximum_filter1d(go, 9), 4, mode="nearest"), np.clip(outside - room, 0, most)) * keep * -turn
    if np.abs(go).max() < 0.2:
        return PL, 0.0
    Q = PL + N * go[:, None]
    for i in np.where(np.abs(go) > 0.05)[0]:
        h = height(Q[i][0], Q[i][2], PL[i][1] + 1.5)
        if h is None or abs(h - PL[i][1]) > 0.35:
            go[i] = 0.0
    Q = PL + N * gaussian_filter1d(go, 2.0, mode="nearest")[:, None]
    return resample(Q, 1.0, closed=False)[0], float(np.abs(go).max())


def ease_jogs(PL, wall_v, wall_t, height, tight=25.0, turn=0.6, smooth=14.0, room=2.6):
    """The 1 m pit lane without short jogs: places bent tighter than `tight` m where it goes on in much the same direction (less than `turn`
    rad between 25 m before and after), so no real corner. They come from leading the lane round the end of a wall. Bikernieki's, 3 m sideways
    in 15 m: 51 of 90 cars got out again, 142 of 143 with it drawn out. Never nearer to a wall than it was, or than `room`. -> (lane, m)"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from . import reach
    n = len(PL)
    if n < 80:
        return PL, 0.0
    T = tangents(gaussian_filter1d(PL, 1.5, axis=0, mode="nearest"), closed=False)
    a = np.unwrap(np.arctan2(T[:, 2], T[:, 0]))
    k = np.zeros(n)
    k[3:-3] = np.abs(a[6:] - a[:-6]) / 6.0
    x = np.arange(n)
    way = np.abs(a[np.minimum(x + 25, n - 1)] - a[np.maximum(x - 25, 0)])
    at = (k > 1.0 / tight) & (way < turn) & (x > 25) & (x < n - 26)
    if not at.any():
        return PL, 0.0
    w = np.clip(gaussian_filter1d(maximum_filter1d(at.astype(float), 61), 8.0, mode="nearest"), 0, 1)
    w *= np.clip(np.minimum(x, n - 1 - x) / 25.0, 0, 1)
    solid = reach.Walls(wall_v, wall_t) if len(wall_t) else None

    def clear(P):
        if solid is None:
            return np.full(n, 20.0)
        N = left_of(tangents(gaussian_filter1d(P, 2.0, axis=0, mode="nearest"), closed=False))
        return np.min([solid.first(P + np.array([0, h, 0]), g * N, 20.0) for h in (0.35, 0.8) for g in (1.0, -1.0)], axis=0)
    c0 = np.minimum(clear(PL), room)
    for sig in (smooth, 10.0, 7.0, 5.0):
        Q = PL + (gaussian_filter1d(PL, sig, axis=0, mode="nearest") - PL) * w[:, None]
        ok = (clear(Q) >= c0 - 0.05).all()
        for i in np.where(np.linalg.norm((Q - PL)[:, [0, 2]], axis=1) > 0.05)[0] if ok else ():
            h = height(Q[i][0], Q[i][2], PL[i][1] + 1.5)
            if h is None or abs(h - PL[i][1]) > 0.5:
                ok = False
                break
            Q[i][1] = h
        if ok:
            far = float(np.linalg.norm((Q - PL)[:, [0, 2]], axis=1).max())
            return (resample(Q, 1.0, closed=False)[0], far) if far > 0.05 else (PL, 0.0)
    return PL, 0.0


STALL_GAP = 2.2                # m from the middle of a parked car to the line the others drive past it (under 2.0 every second one hit it)


def in_the_line(offs, lead, gap=None):
    """Which stalls hold their car in the AI's line past the stalls. offs = how far each stall point is from the middle of the lane's edges,
    lead = the stall the AI lays that line by, LANE_LAT out from it -> set of indices (never the lead itself)"""
    return {k for k, o in enumerate(offs) if k != lead and o - STALL.SIDE - (offs[lead] - LANE_LAT) < (gap or STALL_GAP)}


TOO_TIGHT = 12.0               # m radius (Macau's Melco hairpin: 9 m, the field stood there; 15 m is driven without trouble)
DRIVE_CLEAR, DRIVE_LEAST = 2.6, 2.0   # m the line the AI drives keeps from a wall before the first and after the last stall; else a stall goes
LANE_NARROW = 5.0              # m between the pit lane's edges at the least where they are brought in for that
HAIRPIN = (14.0, 7.5)          # m: a bend of the pit lane tighter than this, between walls closer than this, is one Heat 5's cars can't take
TIGHT, TIGHT_EDGES = 7.0, 3.0  # m between the walls: here only the middle of the edges counts, and they may be this close together
# m before the pit wall trigger the AI starts to leave the lane's middle, and before the first stall it does at the latest (measured on 9
# tracks: 10 m into the lane at Macau, 158 m at Autopolis; it had been taken for 40 m before the first stall); after the last stall
ACROSS = 12.0                   # m more than that where the race track is on the side the stalls are on
FIRST_STALL = 14.0              # m from the first place the entry box can stand to the first stall
NECK_CLEAR = 40.0       # m from a narrow gap between walls to the first stall
DRIVE_IN, DRIVE_OUT = (20.0, 8.0), (60.0, 100.0)


def no_fold(E, T):
    """An edge of the pit lane whose points run backwards along the lane somewhere (round the end of a wall): those points put on the
    straight line between their neighbours"""
    E, ok = E.copy(), np.ones(len(E), bool)
    last = 0
    for k in range(1, len(E)):
        if (E[k] - E[last])[[0, 2]] @ T[k][[0, 2]] < 0.25 * (k - last):
            ok[k] = False
        else:
            last = k
    if ok.all() or ok.sum() < 2:
        return E
    x = np.arange(len(E))
    return np.stack([np.interp(x, x[ok], E[ok, a]) for a in range(3)], 1)


PIT_EDGE_WALLS = 1.0
PIT_FUNNEL, PIT_FUNNEL_M = 0.1, 60          # m the lane's edge comes in per metre driven, and how far ahead of a wall that starts


LEAD_TOL = 0.6                 # m the stall that sets the AI's line may be off LANE_LAT


def kept_prefs(prefs, n):
    """the n lowest preference numbers, in the base's order along the lane"""
    keep = set(sorted(prefs)[:n])
    return [p for p in prefs if p in keep]


def turn_at(PLv, s_pl, x, reach=8.0):
    """radians the pit lane turns from `reach` m before to `reach` m after station x"""
    a, b = (np.array([np.interp(min(max(v, 0.0), float(s_pl[-1])), s_pl, PLv[:, k]) for k in (0, 2)]) for v in (x - reach, x + reach))
    return abs(math.atan2(float(a[0] * b[1] - a[1] * b[0]), float(a @ b)))


LEAD_TURN = 0.1                # radians


def lead_stall(off, prefs, turn=None):
    """Which stall of the row gets the lowest number. off: m from each stall point to the middle of the pit lane; prefs: the numbers as the
    base has them. Heat 5's AI drives LANE_LAT out from the stall with the lowest number, along the whole pit lane (measured on 7 tracks
    and by swapping two numbers, 2026-12-25). Autopolis' last stall stood 2.9 m nearer to the lane than the rest: everybody drove 3 m
    beside the lane's middle, into the wall at the pit entry, and 12 of 53 stops were served; with another stall leading, all.
    turn: radians the lane turns at each stall: one on a kink puts the line somewhere else (Barrie: 5.1 m out, 10 cm from the parked cars).
    -> the base's own one where it is within LEAD_TOL, else the nearest to it that is, else the one closest to LANE_LAT"""
    d = np.abs(np.asarray(off, np.float64) - LANE_LAT)
    if turn is not None:
        t = np.asarray(turn, np.float64)
        if (t <= LEAD_TURN).any():
            d = d + np.where(t > LEAD_TURN, 1e3, 0.0)
    k0 = int(np.argmin(prefs[:len(d)]))
    ok = np.flatnonzero(d <= LEAD_TOL)
    if d[k0] <= LEAD_TOL:
        return k0
    return int(ok[np.argmin(np.abs(ok - k0))]) if len(ok) else int(np.argmin(d))


def sharp_near(PL, s_pl, x, before=12.0, after=20.0, most=0.45):
    """The lane turns sharply round here, to either side or to one and back: the cars swing wide in it, into whatever stands beside it
    (Togliatti: a step to the side in the pit road, the pace car on its outer side hit 29 times and 22 of 54 cars back out)"""
    v = np.arange(max(x - before, 0.0), min(x + after, float(s_pl[-1])) + 0.1, 2.0)
    a, b = (np.stack([np.interp(np.clip(v + d, 0, s_pl[-1]), s_pl, PL[:, k]) for k in (0, 2)], 1) for d in (-3.0, 3.0))
    h = np.unwrap(np.arctan2((b - a)[:, 0], (b - a)[:, 1]))             # the lane's own way, 6 m at a time: its smoothed direction hides a step
    return bool(len(h) > 1 and h.max() - h.min() > most)


# m: on a narrow pit road, with the stall points nearer than this to the lane's middle, the lane's edge ends that much short of them. With the
# edge at the points the AI kept to the middle of the lane there and not to its line past the stalls (Barrie: 78 parked cars hit; 1.7 m further out with it)
NARROW_ROW, EDGE_IN = 5.35, 1.5
ROOMY = 3.2                    # m from the middle of a parked car to that line where there is a choice: 1.2 m between the two (Heat 5's own: 2.4)


def roomier_lead(off, lead, turn, far):
    """Another stall to lead the row where the line from this one brushes the parked cars at more than a fifth of the stalls (Paris: the one in
    a recess 1.8 m further out led, and the field went by 19 of 43 cars 40 cm away). far: m from the lane's middle to the nearest wall across
    it; the line keeps DRIVE_CLEAR from that. -> the stall with the fewest cars in the line, the one furthest out of those"""
    now = len(in_the_line(off, lead, ROOMY))
    if now <= 0.2 * len(off):
        return lead
    t = np.asarray(turn, np.float64)
    can = [k for k in range(len(off)) if off[k] < off[lead] and (t[k] <= LEAD_TURN or not (t <= LEAD_TURN).any()) and far - (LANE_LAT - off[k]) >= DRIVE_CLEAR]
    return min(can + [lead], key=lambda k: (len(in_the_line(off, k, ROOMY)), -off[k]))


HAIRPIN_TURN = 1.05      # radians it turns, at the least: a kink of 14 degrees is none (Barbagallo: 231 stops done, 96 when it counted as one)
HAIRPIN_R = 16.0         # m: a bend of the pit road tighter than this between the stalls


def one_arm(lane, s, bend, lo, hi, before=15.0, after=45.0):
    """The longest part of the pit road between lo and hi m without a hairpin -> (lo, hi), None without one. bend: 1/m at the stations s."""
    h = s[(bend > 1 / HAIRPIN_R) & (s > lo) & (s < hi)]
    if not len(h):
        return None
    k = np.where(np.diff(h) > 20.0)[0]
    a, b = np.r_[h[0], h[k + 1]], np.r_[h[k], h[-1]]
    at = lambda v: lane[np.clip(np.searchsorted(s, v), 0, len(lane) - 1)][:, [0, 2]]
    d0, d1 = at(a - 5.0) - at(a - 15.0), at(b + 15.0) - at(b + 5.0)              # which way it runs before and after
    real = np.abs(np.arctan2(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0], (d0 * d1).sum(1))) > HAIRPIN_TURN
    if not real.any():
        return None
    a, b = a[real], b[real]
    arms = list(zip(np.r_[lo, b + after], np.r_[a - before, hi]))
    x, y = max(arms, key=lambda q: q[1] - q[0])
    return (float(x), float(y)) if y - x > 60.0 else None


def pit_edge(PL, PLv, sg, wall_v, wall_t, least=1.6, most=12.0):
    """How far (m) the pit lane may reach to one side at every point of the 1 m lane: to the first wall there. On Heat 5's own tracks the
    lane's edge ends at the wall (0.6 m past it at the very most); the AI takes everything between the edges for free road."""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d
    from . import reach
    if not len(wall_t) or not PIT_EDGE_WALLS:
        return np.full(len(PL), most)
    solid = reach.Walls(wall_v, wall_t)
    d = np.min([solid.first(PL + np.array([0, h, 0]), PLv * sg, most + 1.0) for h in (0.35, 0.8)], axis=0)
    d = np.minimum(np.where(np.isfinite(d), d, most), most)
    lo = minimum_filter1d(d, 7, mode="nearest")
    lo = np.minimum(gaussian_filter1d(lo, 4, mode="nearest"), lo)
    # the end of a wall that points at the cars (the pit wall's, at the way in): rays across the lane see it only beside it. The edge
    # comes in ahead of it no faster than a car beside it can follow (Magione: the AI's right-hand pit lane ended in the wall's end, a
    # car stood there turning to and fro and the field behind it)
    for k in range(1, min(PIT_FUNNEL_M, len(lo) - 1)):
        lo[:-k] = np.minimum(lo[:-k], lo[k:] + PIT_FUNNEL * k)
    return np.maximum(lo, least)


AHEAD = 200.0                 # m the pit lane may skip along the lap at once: past a chicane or a hairpin the track goes round (Zolder's entry: 120)


def lean_lane(PL, Mc, step=4.0, longest=60, most=5.0):
    """The 1 m pit lane moved over where, for a few metres, another part of the track is the nearest one (Shanghai: 9 m of the pit entry
    lie 1 m nearer to the hairpin than to the last corner; everything before that was cut off, and the lane began behind the pit wall)
    -> (lane, metres it moved). Unchanged where that takes more than `most`"""
    from scipy.ndimage import gaussian_filter1d
    M2, lap, n = np.asarray(Mc, np.float64)[:, [0, 2]], len(Mc) * step, len(PL)
    node = lambda P: np.array([int(np.argmin(((M2 - p) ** 2).sum(1))) for p in P])
    P2 = PL[:, [0, 2]].astype(np.float64)
    k = node(P2)
    wrap = lambda x: (x + lap / 2) % lap - lap / 2
    jump = [int(j) for j in np.where(np.abs(wrap(np.diff(k) * step)) > 100.0)[0]]
    out, moved = P2.copy(), 0.0
    for a, b in zip(jump, jump[1:]):                                 # lane[a + 1 .. b] is numbered by the other part
        if b - a > longest or a < 1 or b + 1 >= n or not -25.0 < wrap((k[b + 1] - k[a]) * step) <= AHEAD:
            continue
        lon = np.arange(len(M2))
        own = np.abs(wrap((lon - (k[a] + wrap((k[b + 1] - k[a]) * step) / step / 2)) * step)) < abs(wrap((k[b + 1] - k[a]) * step)) / 2 + 60.0
        need, way = 0.0, None
        for p in P2[a + 1:b + 1]:
            u, v = (M2[m][np.argmin(((M2[m] - p) ** 2).sum(1))] - p for m in (own, ~own))
            du, dv = np.linalg.norm(u), np.linalg.norm(v)
            g = u / du - v / dv
            q = (du - dv + 0.8) / max(np.linalg.norm(g), 1e-6)
            if q > need:
                need, way = float(q), g / np.linalg.norm(g)
        if way is None or need > most:
            continue
        w = np.zeros(n)
        w[max(a - 12, 0):b + 14] = 1.0
        w = np.clip(gaussian_filter1d(w, 6), 0, 1) * np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / 10.0, 0, 1)
        Q = out + way * need * w[:, None]
        kq = node(Q[max(a - 40, 0):b + 42])
        if (np.abs(wrap(np.diff(kq) * step)) > AHEAD).any() or (wrap(np.diff(kq) * step) < -25.0).any():
            continue
        out, moved = Q, max(moved, need)
    if not moved:
        return PL, 0.0
    PL = PL.copy()
    PL[:, 0], PL[:, 2] = out[:, 0], out[:, 1]
    return resample(PL, 1.0, closed=False)[0], moved


def one_way_lane(PL, Mc, chw, stalls, step=4.0, spare=40):
    """The 1 m pit lane cut where its place along the lap jumps or a second lap starts, before the first or after the last stall
    -> (lane, what was cut). Nashville's AC pit lane is 1.2 laps long and passes its stalls twice. Only cut where the lane is on or
    beside the racing surface (MERGE_OFF): the cars join the lane there."""
    M2, lap = np.asarray(Mc, np.float64)[:, [0, 2]], len(Mc) * step
    P2, S2 = PL[:, [0, 2]], np.asarray(stalls, np.float64).reshape(-1, 3)[:, [0, 2]]
    lon = lane_lon(np.asarray(Mc, np.float64), PL, step)
    d = (np.diff(lon) + lap / 2) % lap - lap / 2                     # metres along the lap per metre of lane, S/F taken out
    run, n = np.r_[0, np.cumsum(d)], len(PL)

    def place(a, b):                                                 # (first, last stall's lane point, farthest stall) on lane[a:b]
        D = np.hypot(*(P2[None, a:b] - S2[:, None]).transpose(2, 0, 1))
        k = D.argmin(1) + a
        return int(k.min()), int(k.max()), float(D.min(1).max())

    def off(j):
        D = np.hypot(*(M2 - P2[j]).T)
        i = int(D.argmin())
        return float(D[i]) - float(chw[i])
    ways = [(0, n)]
    most = lap - 2 * SF_START
    if run[-1] - run[0] > most:                                      # more than a lap: its end or its start goes, whichever keeps the stalls
        ways = [(0, int(np.argmax(run > run[0] + most))), (int(n - np.argmax(run[::-1] < run[-1] - most)), n)]
    best = None
    for a, b in ways:
        if b - a < 100:
            continue
        k0, k1, far = place(a, b)
        jump = [int(j) for j in np.where((d[a:b - 1] < -25.0) | (d[a:b - 1] > AHEAD))[0] + a]
        lo = max([j + 1 for j in jump if j < k0 - spare] or [a])
        hi = min([j for j in jump if j > k1 + spare] or [b - 1])
        lo = next((j for j in range(lo, k0 - spare) if off(j) <= MERGE_OFF), None) if lo else 0
        hi = next((j for j in range(hi, k1 + spare, -1) if off(j) <= MERGE_OFF), None) if hi < n - 1 else n - 1
        if lo is not None and hi is not None and (best is None or far < best[2] - 1.0):
            best = (lo, hi, far)
    if best is None or (best[0] == 0 and best[1] == n - 1):
        return PL, []
    lo, hi, _ = best
    return PL[lo:hi + 1], [f"{m} m at its {w}" for m, w in ((lo, "start"), (n - 1 - hi, "end")) if m]


def steady_lane(PL, Mc, reach=70, most=7.0):
    """The 1 m pit lane, smoothed where Heat 5 would find it running backwards along the lap (game_drops): pits outside a short track whose
    lane loops away from it (Bowman Gray). -> (lane, metres it moved, drops left)"""
    from scipy.ndimage import gaussian_filter1d
    center = np.repeat(np.asarray(Mc, np.float64), 2, 0)
    pairs = lambda Q: np.repeat(Q[::2], 2, 0)
    drops = game_drops(center, pairs(PL))
    if not drops or len(PL) < 40:
        return PL, 0.0, drops
    best = None
    for sig in (4, 7, 10, 14, 19, 25, 32, 40):
        w = np.zeros(len(PL))
        for d in drops:
            w = np.maximum(w, np.clip(1.6 - np.abs(np.arange(len(PL)) - d[0]) / reach, 0, 1))
        w = np.minimum(w, np.clip(np.minimum(np.arange(len(PL)), np.arange(len(PL))[::-1]) / 30.0, 0, 1))[:, None]
        Q = PL * (1 - w) + gaussian_filter1d(PL, sig, axis=0, mode="nearest") * w
        off = float(np.linalg.norm((Q - PL)[:, [0, 2]], axis=1).max())
        if off > most:
            break
        left = game_drops(center, pairs(Q))
        if best is None or len(left) < len(best[2]):
            best = (Q, off, left)
        if not left:
            break
    if best is None or best[2]:
        return PL, 0.0, drops
    return resample(best[0], 1.0, closed=False)[0], best[1], []


def even_edges(C, lane, far=50.0, sig=2.0, most=0.6):
    """The zig-zag pairs C with both edges evened out where they face a pit lane that lies more than `far` m away and that Heat 5 would
    find running backwards: its count goes along the piece of track at the nearest node, so 110 m out one uneven step of the edges is
    several nodes (Wall Stadium: 1 - 13 deg a step in an even turn). -> (C, m the edges moved at most)"""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    n, lane = len(C) // 2, np.asarray(lane, np.float64).reshape(-1, 3)
    if len(lane) < 5 or n < 30:
        return C, 0.0
    L = resample(lane, 1.0, closed=False)[0]
    D, j = cKDTree(((C[0::2] + C[1::2]) / 2)[:, [0, 2]]).query(L[:, [0, 2]])
    if D.max() < far or not game_drops(C, np.repeat(L[::2], 2, 0)):
        return C, 0.0
    away = np.abs((np.arange(n)[:, None] - np.unique(j[D > far])[None] + n // 2) % n - n // 2).min(1)
    w, C, moved = np.clip(1.5 - away / 8.0, 0, 1)[:, None], C.copy(), 0.0
    for k in (0, 1):
        E = C[k::2][:, [0, 2]]
        S = gaussian_filter1d(E, sig, axis=0, mode="wrap")
        v = (2 * S - gaussian_filter1d(S, sig, axis=0, mode="wrap") - E) * w          # the shape kept, only the unevenness taken out
        v *= np.minimum(1.0, most / np.maximum(np.linalg.norm(v, axis=1), 1e-9))[:, None]
        C[k::2, 0] += v[:, 0]
        C[k::2, 2] += v[:, 1]
        moved = max(moved, float(np.linalg.norm(v, axis=1).max()))
    return C, moved


def bridge_loop(PL, Mc, stalls, side, height, open_between, reach=140, tight=11.0, room=2.0, most_back=(0.5, 1.0, 2.0), within=None):
    """The 1 m pit lane with the piece where it hooks back along the lap (game_drops) replaced by the smallest curve that does not: a
    paddock outside a short track whose way out turns back on itself (Wall Stadium), too far for steady_lane to smooth. Only over level
    ground, with no wall within `room` m, no bend tighter than `tight` m and no nearer to the track than the lane is at the curve's ends;
    a curve that leaves out stalls (lane points, on the side `side`: 1 left, -1 right) counts as longer. It may go back `most_back` centre nodes (the first that works), well
    inside Heat 5's 5: its numbers jitter by the distance over the bend's radius (3 nodes, 115 m out from Wall's 40 m turn), and the lane is
    still moved off walls and away from its stalls after this. within = m from the track the lane may be at most. -> (lane, metres replaced, metres of the new curve) or (PL, 0, 0)"""
    from scipy.spatial import cKDTree
    pairs = lambda Q: np.repeat(Q[::2], 2, 0)
    center, tree = np.repeat(np.asarray(Mc, np.float64), 2, 0), cKDTree(np.asarray(Mc)[:, [0, 2]])
    drops, n = game_drops(center, pairs(PL)), len(PL)
    if within:                                      # the whole lane at most so far from the track
        drops = drops + [(int(x),) for x in np.where(tree.query(PL[:, [0, 2]])[0] > within)[0]]
        drops, reach = sorted(drops, key=lambda x: x[0]), 60
    if not drops or n < 60:
        return PL, 0, 0
    T, at = tangents(PL, closed=False), np.array(sorted(stalls), int)
    first, last = int(drops[0][0]), int(drops[-1][0])
    t = np.linspace(0, 1, 60)[:, None]
    m = len(Mc)

    def back(Q):                                    # centre nodes the lane goes back at most
        j = np.unwrap(tree.query(Q[:, [0, 2]])[1] * (2 * np.pi / m)) * (m / (2 * np.pi))
        return float((np.maximum.accumulate(j) - j).max())
    ways, fits = [], []
    step = max(4, int(np.ceil((last - first + reach) / 90)))          # a long lane in bigger steps: every pair of ends is tried
    for a in range(max(10, first - reach), min(last, n - 12), step):
        for b in range(max(a + 12, first), min(last + reach, n - 10), step):
            ways.append((b - a + 8 * int(((at > a) & (at < b)).sum()), a, b))
    for _, a, b in sorted(ways):
        A, B = PL[a], PL[b]
        gap = float(np.linalg.norm((B - A)[[0, 2]]))
        if gap < 10 or gap > b - a:
            continue
        for pull in (1.0, 0.6, 1.5) + ((2.2, 3.0, 4.0) if within else ()):
            Q = (A * (2 * t**3 - 3 * t**2 + 1) + T[a] * gap * pull * (t**3 - 2 * t**2 + t)
                 + B * (3 * t**2 - 2 * t**3) + T[b] * gap * pull * (t**3 - t**2))
            k = np.abs(np.nan_to_num(np.gradient(np.unwrap(np.arctan2(*np.gradient(Q[:, [0, 2]], axis=0).T)))
                                     / np.maximum(np.hypot(*np.gradient(Q[:, [0, 2]], axis=0).T), 1e-6)))
            if k.max() > 1.0 / tight:
                continue
            off, _ = tree.query(Q[:, [0, 2]])
            if off.min() < min(off[0], off[-1]) - 1.0:
                continue
            if within and max(off.max(), tree.query(np.vstack([PL[:a], PL[b + 1:]])[:, [0, 2]])[0].max()) > within:
                continue
            N = resample(np.vstack([PL[:a], Q, PL[b + 1:]]), 1.0, closed=False)[0]
            b_ = back(N)
            if b_ <= most_back[-1]:
                fits.append((b_, Q, a, b, len(N)))
    if within:                                              # the longest pit road there is room for: the stalls stand along it
        fits.sort(key=lambda f: -f[4])
    for hand, lim in ((h, x) for h in (3, 3.5, 4, 5) for x in most_back):          # some of Heat 5's 5 kept in hand if it can be
        for b_, Q, a, b, _ in fits:
            if b_ > lim:
                continue
            A, B = PL[a], PL[b]
            N = resample(np.vstack([PL[:a], Q, PL[b + 1:]]), 1.0, closed=False)[0]
            # pit road is wider on the side of the stalls, and Heat 5 counts along its middle: that line has to hold as well
            aside = left_of(tangents(N, closed=False)) * np.interp(np.arange(len(N)), (15, 45, len(N) - 46, len(N) - 16), (0, 1, 1, 0))[:, None]
            if any(game_drops(center, pairs(N + aside * o), limit=hand) for o in (0.0, 1.7 * side, 3.4 * side)):
                continue
            new, y, ok = resample(Q, 1.0, closed=False)[0], A[1], True
            for q in new:
                h = height(q[0], q[2], y + 1.0)
                if h is None or abs(h - y) > 0.3:
                    ok = False
                    break
                q[1] = y = h
            if not ok or abs(y - B[1]) > 0.5:
                continue
            S = left_of(tangents(new, closed=False))
            if all(open_between(new[:-1] + S[:-1] * o, new[1:] + S[1:] * o).all() for o in (-room, 0.0, room)) \
                    and open_between(new - S * room, new + S * room).all():
                return resample(np.vstack([PL[:a], new, PL[b + 1:]]), 1.0, closed=False)[0], b - a, len(new)
    return PL, 0, 0


JOIN_OFF, JOIN_IN, JOIN_SLOPE = 1.0, 2.0, 12.0   # m outside the track an exit may end; m inside its edge it is led to; m along for one across


def join_track(PL, R, Lv, lefts, rights, walled, height, most=260, full=0.85):
    """The pit lane (1 m points) led onto the track where it ends beside it -> (lane, m added). Past its last point Heat 5's AI turns for
    the racing line at once: Spa's exit road ended 12 m beside the track, cars came at 35 m/s and stood across it, 39 of 40 of them in the
    walls. Beside the track first for as long as a wall is between the two, then across, 1 m in JOIN_SLOPE. Only over level ground."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree
    n = len(R)
    if len(PL) < 30:
        return PL, 0.0
    _, j = cKDTree(R[:, [0, 2]]).query(PL[-30:][:, [0, 2]])
    way = (int(j[-1]) - int(j[0]) + n // 2) % n - n // 2
    if way < 10:                                                     # not running along with the track there
        return PL, 0.0
    j = int(j[-1])
    o = float((PL[-1] - R[j]) @ Lv[j])
    side = 1.0 if o > 0 else -1.0
    edge = float(lefts[j] if o > 0 else rights[j])
    if abs(o) - edge < JOIN_OFF or abs(o) > edge + 25.0:
        return PL, 0.0
    most = min(most, int(full * n) - len(PL))
    for wait in range(0, 161, 10):
        k = np.arange(1, 400)
        i = (j + k) % n
        to = np.where(side > 0, lefts[i], rights[i]) - JOIN_IN
        long_ = int(np.clip(JOIN_SLOPE * (abs(o) - to[0]), 40, 160))
        end = wait + long_
        if end > most:
            break
        f = np.clip((k - wait) / long_, 0, 1)
        f = f * f * (3 - 2 * f)
        lat = abs(o) * (1 - f) + np.minimum(to, abs(o)) * f
        P = (R[i] + Lv[i] * (side * lat)[:, None])[:end]
        y, ok = PL[-1][1], True
        for q in P:
            h = height(q[0], q[2], y + 1.0)
            if h is None or abs(h - y) > 0.3:
                ok = False
                break
            q[1] = y = h
        if not ok:
            break
        L = np.vstack([PL, P])
        L[:, [0, 2]] = np.where((np.arange(len(L)) > len(PL) - 25)[:, None], gaussian_filter1d(L[:, [0, 2]], 4.0, axis=0, mode="nearest"), L[:, [0, 2]])
        P = L[len(PL):]
        ahead = P[np.minimum(np.arange(len(P)) + 25, len(P) - 1)]
        if walled(P[:-1], P[1:]).any() or walled(P[:-1], ahead[:-1]).any() or walled(P[wait:], R[i[wait:end]]).any():
            continue
        return resample(L, 1.0, closed=False)[0], float(end)
    return PL, 0.0


WALL_REACH = 600                # m from the stalls a wall between the pit road and the track still belongs to the pits


def trim_leads(PL, R, Lv, lefts, rights, at=(), most=165, keep=100, walled=None, track=None):
    """The pit lane (1 m points) without the metres it shares with the racing road beyond `keep` before it leaves / after it joins.
    AC's pit_lane.ai often starts far up the straight (Gold Coast 350 m, Daytona's road course 297 m): Heat 5's AI drives pit speed
    from the lane's first point and stood in the way there. Stock tracks: 0 - 167 m at the entry, 0 - 196 m at the exit.
    walled(A, B) -> True where a wall stands between A and B: there it is a road of its own, however near to the track. Cut before the end
    of that wall, everybody leaving the pits steered into it (Daytona's road course: 39 of 40 cars stood there).
    track = (left, right) half widths of the racing surface alone where lefts / rights take in paved run-off: the lane is never cut
    before it is JOIN_IN m inside that (Spa 24h: cut on the run-off, 12 m beside the track)."""
    from scipy.spatial import cKDTree
    _, j = cKDTree(R[:, [0, 2]]).query(PL[:, [0, 2]])
    o = np.einsum("ij,ij->i", PL - R[j], Lv[j])
    shared = (o <= lefts[j]) & (o >= -rights[j])
    own_ = np.zeros(len(PL), bool)
    if walled is not None and shared.any():
        k_ = np.where(shared)[0]
        own_[k_] = walled(np.c_[R[j[k_], 0], PL[k_, 1], R[j[k_], 2]], PL[k_])
        shared &= ~own_
    out = np.where(~shared)[0]
    if len(out) < 20:
        return PL, []
    a, b, n, cut = int(out[0]), int(out[-1]), len(PL), []
    if len(at):
        # the stalls' own piece of it: a lane drawn round the whole lap (Monaco: 2 km) wanders over the track's edge all the way
        on = np.convolve(shared.astype(int), np.ones(30, int), "valid") == 30       # 30 m on the road from here
        before, after = np.where(on[:max(min(at) - 29, 0)])[0], np.where(on[max(at):])[0]
        a = max(a, int(before[-1]) + 30) if len(before) else a
        b = min(b, max(at) + int(after[0]) - 1) if len(after) else b
        # a wall between the two again further on (grass or an open part of the wall comes first at Daytona's): the lane goes on past it
        o0, o1 = np.where(own_[:min(at)])[0], max(at) + np.where(own_[max(at):])[0]
        o0, o1 = o0[o0 > min(at) - WALL_REACH], o1[o1 < max(at) + WALL_REACH]
        a, b = min(a, int(o0[0])) if len(o0) else a, max(b, int(o1[-1])) if len(o1) else b
    lo, hi = 0, n
    if a > most:
        lo = a - keep
    if n - 1 - b > most + 30:
        hi = b + keep
    if track is not None:
        on = np.where((o <= track[0][j] - JOIN_IN) & (o >= JOIN_IN - track[1][j]) & ~own_)[0]
        i0, i1 = on[on <= lo], on[on >= hi - 1]
        if lo and lo not in on:
            lo = int(i0[-1]) if len(i0) else 0
        if hi < n and hi - 1 not in on:
            hi = int(i1[0]) + 1 if len(i1) else n
    if lo > 0:
        cut.append(f"{lo} m at the entry")
    if hi < n:
        cut.append(f"{n - hi} m at the exit")
    return PL[lo:hi], cut


def trim_hairpin(PL, R, at, open_between, tight=20.0, wide=12.0, keep=60):
    """The pit lane (1 m points) without a tight corner it shares with the racing road before the stalls or after them. Heat 5 drives the
    lane's own points from its first one on, and the source's hugs the inside: at Long Beach every car that pitted stopped at the end
    of the hairpin's inside wall. `keep` m always stay before the first and after the last stall. open_between(A, B) -> no wall there."""
    from scipy.spatial import cKDTree
    from ..geometry import signed_curvature
    if not len(at):
        return PL, []
    k = np.abs(signed_curvature(R * np.array([1.0, 1.0, -1.0]), True, 5))
    d, j = cKDTree(R[:, [0, 2]]).query(PL[:, [0, 2]])
    shared = np.where((k[j] > 1.0 / tight) & (d < wide))[0]
    shared = shared[open_between(R[j[shared]], np.c_[PL[shared, 0], R[j[shared], 1], PL[shared, 2]])] if len(shared) else shared
    lo, hi, cut = 0, len(PL), []
    before, after = shared[shared < min(at) - keep - 12], shared[shared > max(at) + keep + 12]
    if len(before):
        lo = int(before[-1]) + 12
        cut.append(f"{lo} m at the entry")
    if len(after):
        hi = int(after[0]) - 12
        cut.append(f"{len(PL) - hi} m at the exit")
    return PL[lo:hi], cut


def fill_stalls(stalls, banners, base_prefs):
    """The base's full stall list, whatever fits: the game looks every car's stall up by its number in the list, so a shorter list
    stops the race load for the cars past its end (online fields are not capped, and the plugin that caps the others can be missing).
    The spare entries (the highest preference numbers) share the real stalls; their pit wall banners go under the ground."""
    real = sorted((k for k, s in enumerate(stalls) if s["pref"] != 1000000), key=lambda k: stalls[k]["pref"])
    have = {stalls[k]["pref"] for k in real}
    out_s, out_b = list(stalls), list(banners)
    for n, pf in enumerate(sorted(p for p in base_prefs if p not in have)):
        k = real[n % len(real)]
        b = banners[k]
        out_s.append(dict(stalls[k], pref=pf))
        out_b.append(dict(b, pos=[b["pos"][0], b["pos"][1] - 60.0, b["pos"][2]]) if b else None)
    return out_s, out_b


def plot(gp, col, path, v_cup):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(22, 11), gridspec_kw=dict(width_ratios=[1.3, 1]))
    a0 = ax[0]
    wv = col["wall_v"]
    if len(wv):
        a0.plot(wv[:, 0], wv[:, 2], ",", color="0.6")
    C = np.array(gp["center"])
    a0.plot(C[0::2, 0], C[0::2, 2], "b-", lw=0.6)
    a0.plot(C[1::2, 0], C[1::2, 2], "r-", lw=0.6)
    Pp = np.array(gp["pit"])
    a0.plot(Pp[0::2, 0], Pp[0::2, 2], "m-", lw=0.6)
    a0.plot(Pp[1::2, 0], Pp[1::2, 2], "c-", lw=0.6)
    G = np.array(gp["ghost"]["Cup"]["p"])
    a0.plot(G[:, 0], G[:, 2], "g-", lw=0.5)
    a0.plot(G[:30, 0], G[:30, 2], "g-", lw=4)
    S = np.array([s["position"] for s in gp["stalls"]])
    a0.plot(S[:, 0], S[:, 2], "ko", ms=3)
    sf = np.array(gp["sf"])
    a0.plot(sf[:, 0], sf[:, 2], "y-", lw=3)
    for t_ in gp["trig"].values():
        a0.plot(t_["pos"][0], t_["pos"][2], "rx", ms=12)
    a0.plot(gp["flag"][0], gp["flag"][2], "g*", ms=14)
    a0.set_aspect("equal")
    a0.set_title("Heat 5 frame: blue / red = centre line edges, magenta / cyan = pit line, green = Cup ghost (thick = start), "
                 "black = stalls, yellow = S/F, x = pit wall boxes, star = flag", fontsize=9)
    ax[1].plot(np.arange(len(v_cup)), v_cup * 2.237, "g-", lw=0.8)
    ax[1].set_xlabel("m from S/F")
    ax[1].set_title(f"Cup ghost speed (mph), lap {gp['ghost']['Cup']['laptime']:.2f} s")
    fig.savefig(path, dpi=70)
    plt.close(fig)
