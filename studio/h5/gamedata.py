"""Project racing line / pits / S/F -> Heat 5 gameplay data (Heat 5 frame) in <project>/build/h5/gameplay.json (+ gameplay.png).

The editor's data is the authority (line, edges, speeds, pit lane, stalls, S/F); the base track only supplies its conventions, measured
from its own extract (catalog.py): which side each zig-zag starts on, stall preference set and its order along the lane, banner frame,
ghost lap ratios between the leagues, flag distance. Rules learned in the hand-made ports:
- Centerline = zig-zag of edge points every 4 m from S/F; PitLine1 = zig-zag every 2 m (MGICenterline).
- Ghosts 10 Hz per league, y = surface + 0.244 m; the Cup lap comes from a point-mass model calibrated on the base's own Cup ghost
  (heat5-lagunaseca ls_data / heat5-dover-kart dk_data), the editor's speed shape kept; Xfinity / Truck by the base's ratios.
  settings.line_lap_target (Cup lap, s) and settings.ai_pace override.
- Stall `position` = 4 m beyond the car spot (towards the crew side), forward = lane direction; banners in the base's frame.
- WallEntry1 / WallExit1: boxes from the racing surface out across the pit lane where the lane is clear of the racing surface; no
  ghost sample inside (asserted); each must cut the pit lane (else physimpl panics "Can't find intersection for pit").
- The S/F line must cross the pit lane, with entry wall < S/F crossing < exit wall along the lane, and Heat 5's lonidx check must
  pass up to that crossing (Kart Dover 0.1.0 / 0.1.1 crashed on load without it).
- Every stall within 18 m of a pit node ("mapping longitude to pit stall fails").
"""
import json
import math
import os

import numpy as np

from . import catalog as CAT
from .common import Ground, left_of, lonidx_drops, near, seg_cross, seg_hits, tangents, to_h5

GHOST_DY = 0.244
CAR_OFF = 4.0
LEAGUES = {0: "Cup", 1: "Xfinity", 2: "Truck"}


class DataError(RuntimeError):
    pass


FLAT_GRIP = 18.0        # m/s2, a Cup car's cornering grip, for the gearing on bases that never leave flat out
GEAR_VMAX = 1.35        # top-speed cap lifted this much for the gearing estimate (both tracks alike)
MIN_FIELD = 20           # fewest cars a capped field may have (a pit lane fitting fewer stalls must be lengthened)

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
    turn_left = np.einsum("ij,ij->i", np.roll(t, -3, 0) - np.roll(t, 3, 0), left_of(t)) > 0
    sl = slope_rl[cKDTree(M).query(P)[1]]
    return np.where(turn_left, sl, -sl)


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
        V = np.asarray(V, np.float64)
        for tri in np.asarray(T):
            P = V[tri]
            for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                A, B = P[a_], P[b_]
                n = max(1, int(np.linalg.norm((B - A)[[0, 2]]) / (cell * 0.5)))
                for f in np.linspace(0, 1, n + 1):
                    q = A + (B - A) * f
                    k = (int(np.floor(q[0] / cell)), int(np.floor(q[2] / cell)))
                    lo, hi = self.cells.get(k, (1e9, -1e9))
                    self.cells[k] = (min(lo, P[:, 1].min()), max(hi, P[:, 1].max()))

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


# ------------------------------------------------------------------------------------------------ main
def build(pr, did, out_dir, log=print):
    d = pr.d
    fx = json.load(open(os.path.join(CAT.donor_dir(did), "facts.json")))
    meta = json.load(open(os.path.join(out_dir, "collision.json")))
    y_off = meta["y_off"]
    col = np.load(os.path.join(out_dir, "collision.npz"))
    g_drive = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm")], cell=2.0)
    g_full = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm", "apron")], cell=2.0)
    g_all = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm", "apron", "grass", "sand")], cell=2.0)

    def hgt(g, q, hint):
        return g.height(q[0], q[2], hint)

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
    from scipy.ndimage import gaussian_filter1d, median_filter
    lefts_p = np.interp(u, st0, lefts0, period=s0[-1])
    rights_p = np.interp(u, st0, rights0, period=s0[-1])
    spd = np.interp(u, st0, spd0, period=s0[-1])
    for i in range(len(R)):
        h = hgt(g_full, R[i], R[i][1] + 1.0)
        if h is not None:
            R[i, 1] = h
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
    # AI step: line kept further from walls / edges, wobbles smoothed (aitune.py)
    from . import aitune
    tune = aitune.settings(d)
    if tune["wall_gap"] > 0 or tune["smooth"] > 0:
        off = shape_offsets(R, Lv, median_filter(lefts_raw, 15, mode="wrap"), median_filter(rights_raw, 15, mode="wrap"), tune)
        R = R + Lv * off[:, None]
        lefts_raw, rights_raw = lefts_raw - off, rights_raw + off
        for i in range(len(R)):
            h = hgt(g_full, R[i], R[i][1] + 1.0)
            if h is not None:
                R[i, 1] = h
        T = tangents(R)
        Lv = left_of(T)
        log(f"  AI line: {tune['wall_gap']:.1f} m extra from walls / edges, smoothing {tune['smooth'] * 100:.0f}%: moved up to "
            f"{np.abs(off).max():.1f} m (mean {np.abs(off).mean():.2f} m)")
    # spikes out (median 15 m), then smoothed, as in the Kart Dover port: a width step of a few metres between two line points kinks
    # the centre midline, and Heat 5's AI follows that midline; smoothed harder when the midline still kinks
    for sig in (6, 12, 20, 32):
        lefts = gaussian_filter1d(median_filter(lefts_raw, 15, mode="wrap"), sig, mode="wrap")
        rights = gaussian_filter1d(median_filter(rights_raw, 15, mode="wrap"), sig, mode="wrap")
        center = []
        for i in range(0, len(R), 4):
            l = R[i] + Lv[i] * lefts[i]
            r = R[i] - Lv[i] * rights[i]
            for q in (l, r):
                h = hgt(g_full, q, R[i][1] + 2.0)
                q[1] = h if h is not None else R[i][1]
            center += [l, r] if fx["centre_first_left"] else [r, l]
        C = np.array(center)
        Mc = (C[0::2] + C[1::2]) / 2
        hdg = np.degrees(np.arctan2(*(np.roll(Mc, -1, 0) - Mc)[:, [0, 2]].T))
        dh = (np.diff(np.r_[hdg, hdg[0]]) + 180) % 360 - 180
        if np.abs(dh).max() <= 25.0:
            break
    wd = lefts + rights
    log(f"  racing line {lap_m} m, width min / median {wd.min():.1f} / {np.median(wd):.1f} m")
    if wd.min() < 4.0:
        raise DataError(f"the track is narrower than 4 m at {int(np.argmin(wd))} m from S/F: widen the edges (Racing line step)")
    if np.abs(dh).max() > 25.0:
        raise DataError(f"the racing line kinks ({np.abs(dh).max():.0f} deg in 4 m near {int(np.argmax(np.abs(dh))) * 4} m from S/F): "
                        "smooth the line (Racing line step)")

    # ---------------------------------------------------------------- ghosts
    cal = calibrate(did, log=log)
    bank = bank_along(R, center, fx["centre_first_left"])
    vm, t_model = lap_model(R, (cal["a_lat"], cal["acc"], cal["brk"], cal["vmax"]), bank)
    # gearing ("proper gearing"): the base track's setups are geared for its own top speed; the final drive is scaled by
    # base top / this track's top (same model, no cap) so top gear runs out at the end of this track's longest straight like it does
    # on the base. Applied by H5TrackStudio.TrackAI.dll to the setups the game gives (player's base setup + AI), all series.
    top_free, gear_scale = gearing(R, bank, cal)
    if abs(gear_scale - 1.0) < 0.015:
        gear_scale = 1.0
    log(f"  gearing: top speed {top_free * 2.237:.0f} mph here vs {(cal['vmax'] if cal['saturated'] else cal['top_free']) * 2.237:.0f} mph on {fx['display']} -> final drive "
        f"x{gear_scale:.3f}{' (base gearing kept)' if gear_scale == 1.0 else ''}")
    st = d.get("settings") or {}
    target = st.get("cup_lap_target") or st.get("line_lap_target")
    pace = float(st.get("ai_pace") or 1.0) * tune["speed"]
    if cal["saturated"]:
        t_model = max(t_model * cal["ratio"], len(R) / cal["v_avg"])
        log(f"  {fx['display']} runs flat out: lap from the model ratio, capped at its own average ghost speed ({cal['v_avg'] * 2.237:.0f} mph)")
    cup = float(target) / tune["speed"] if target else t_model / max(pace, 0.5)
    seg = np.linalg.norm(np.diff(np.vstack([R, R[:1]]), axis=0), axis=1)
    use = spd if (spd.max() > 5 and np.ptp(spd) > 1.0) else vm
    v_cup = use * (float((seg / np.maximum((use + np.roll(use, -1)) / 2, 0.5)).sum()) / cup)
    if abs(tune["corner"] - 1.0) > 1e-3:
        # corner speed: the slow parts of the lap (1 = slowest corner, 0 = fastest straight) scaled, straights untouched
        w = np.clip((v_cup.max() - v_cup) / max(float(np.ptp(v_cup)), 1e-6), 0, 1)
        w = gaussian_filter1d(w, 8, mode="wrap")
        v_cup = v_cup * (1.0 + (tune["corner"] - 1.0) * w)
        cup = float((seg / np.maximum((v_cup + np.roll(v_cup, -1)) / 2, 0.5)).sum())
        log(f"  AI corner speed x{tune['corner']:.2f}: Cup ghost lap now {cup:.2f} s")
    log(f"  Cup ghost lap {cup:.2f} s (model {t_model:.2f} s{', editor target' if target else ''}; speed shape from "
        f"{'the editor' if use is spd else 'the model'}), top {v_cup.max() * 2.237:.0f} mph, slowest {v_cup.min() * 2.237:.0f} mph")
    gl = {LEAGUES[k]: v for k, v in ((0, fx["ghosts"].get("Cup")), (1, fx["ghosts"].get("Xfinity")), (2, fx["ghosts"].get("Truck")))}
    ratios = {lg: (t / gl["Cup"]) for lg, t in gl.items() if t}

    def make_ghost(scale):
        sp = v_cup / scale
        dt = seg / ((sp + np.roll(sp, -1)) / 2)
        tc = np.r_[0, np.cumsum(dt)]
        lap = float(tc[-1])
        n = int(round(lap * 10))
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
    s_pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PL, axis=0), axis=1))]
    for k in range(len(PL)):
        h = hgt(g_all, PL[k], PL[k][1] + 1.5)
        if h is not None:
            PL[k, 1] = h
    PT = tangents(PL, closed=False)
    PLv = left_of(PT)
    stalls_in = [dict(p=to_h5(s_["p"], y_off)) for s_ in (pit.get("stalls") or [])]
    # stall side: where the editor's stalls are, else the project's setting
    if stalls_in:
        lat = [float(np.dot(s_["p"] - PL[near(PL, s_["p"])], PLv[near(PL, s_["p"])])) for s_ in stalls_in]
        side = 1.0 if np.median(lat) > 0 else -1.0
        car_lat = float(np.median(np.abs(lat)))
    else:
        side = 1.0 if pit.get("side") == "left" else -1.0
        car_lat = 5.0
    car_lat = float(np.clip(car_lat, 3.0, 9.0))

    def at_s(sv):
        sv = float(np.clip(sv, 0, s_pl[-1]))
        j = min(int(np.searchsorted(s_pl, sv, side="right") - 1), len(s_pl) - 2)
        f = (sv - s_pl[j]) / max(s_pl[j + 1] - s_pl[j], 1e-9)
        p = PL[j] + (PL[j + 1] - PL[j]) * f
        t_ = PL[j + 1] - PL[j]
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
    bsp = np.median(np.diff([s for s, _ in real])) if n_st > 2 else 8.0
    # our stall stations along the lane
    ss = sorted(float(s_pl[near(PL, s_["p"])]) for s_ in stalls_in)
    lo_lim, hi_lim = 10.0, s_pl[-1] - 10.0 - (15.0 if fx.get("pace_stall") else 0.0)
    if len(ss) >= n_st:
        # the n_st stalls nearest the exit (the ones a full field uses), editor spacing kept
        chosen = ss[-n_st:]
    else:
        a_ = ss[0] if ss else lo_lim
        b_ = ss[-1] if ss else hi_lim
        spacing = max(float(np.clip(bsp, 6.0, 7.0)), (b_ - a_) / max(n_st - 1, 1))
        span = spacing * (n_st - 1)
        if span > hi_lim - lo_lim:
            spacing = (hi_lim - lo_lim) / max(n_st - 1, 1)
            span = spacing * (n_st - 1)
        mid = (a_ + b_) / 2
        first = float(np.clip(mid - span / 2, lo_lim, hi_lim - span))
        chosen = [first + k * spacing for k in range(n_st)]
        log(f"  pit stalls: the editor has {len(ss)}, {fx['display']} needs {n_st}: filled along the lane at {spacing:.2f} m")
        min_sp = min(5.6, 0.95 * bsp)                 # the base's own spacing is fine (Martinsville: 5.3 m)
        if spacing < min_sp:
            # a pit lane too short for a full field: as many stalls as fit, and the race field is capped to them (field_max in slot.txt,
            # H5TrackStudio.TrackAI.dll takes AI cars off the end of the car list)
            n_fit = int((hi_lim - lo_lim) // min_sp) + 1
            if n_fit < MIN_FIELD:
                raise DataError(f"the pit lane only fits {n_fit} stalls ({min_sp:.1f} m apart; cars are 5.2 m), fewer than {MIN_FIELD} cars: "
                                "lengthen the pit lane (Pit road step)")
            spacing = min_sp
            span = spacing * (n_fit - 1)
            first = float(np.clip(mid - span / 2, lo_lim, hi_lim - span))
            chosen = [first + k * spacing for k in range(n_fit)]
            log(f"  pit stalls: the pit lane fits {n_fit} of {n_st} stalls at {spacing:.2f} m: races here are capped to {n_fit} cars")
    if len(chosen) < n_st:                            # fewer stalls: the lowest preference numbers, in the base's order along the lane
        keep = set(sorted(prefs_in_order)[:len(chosen)])
        prefs_in_order = [p for p in prefs_in_order if p in keep]
    stalls, banners = [], []
    bf = fx.get("banner") or [-4.0, 0.2, 0.32, -1.0, 1.0]

    def wall_dist(p, dv, maxd):
        # first wall out from the lane along dv (AC garages: the pit boxes sit right in front of the garage wall)
        o, h0 = 0.0, p[1]
        while o < maxd:
            o += 0.25
            q = p + dv * o
            hh = hgt(g_all, q, h0 + 1.0)
            if hh is not None and abs(hh - h0) < 1.0:
                h0 = hh
            if walls.blocks(q, h0):
                return o
        return None

    def stall_dists(p, dv):
        # Heat 5 puts the stall point ON the crew-side boundary and parks the car CAR_OFF m into the lane from it: the stall point
        # must stay in front of any wall (Bathurst 2026-11-30: every stall point was 1 m inside the garages and the car never moved)
        pd = car_lat + CAR_OFF
        w = wall_dist(p, dv, pd + 1.0)
        if w is not None and w - 0.3 < pd:
            pd = max(w - 0.3, CAR_OFF + 1.5)
        return pd - CAR_OFF, pd

    def make_stall(sv):
        """One stall at lane station sv -> (stall, banner, problems, stall point moved)."""
        p, t_ = at_s(sv)
        Lp = left_of(t_)
        c_lat, p_lat = stall_dists(p, Lp * side)
        car = p + Lp * side * c_lat
        h = hgt(g_all, car, p[1] + 1.5)
        car[1] = h if h is not None else p[1]
        q = p + Lp * side * p_lat
        h = hgt(g_all, q, p[1] + 1.5)
        q[1] = h if h is not None else car[1]
        # what made the first in-game studio test fail (Bathurst 2026-11-30), checked on every stall of every track:
        # drivable ground right under the car, nothing drivable over it, no wall between the lane and the car or the car and its stall point
        why = []
        h_top = hgt(g_all, car, 1e5)                  # Heat 5's terrain ray comes from high above: the top surface wins
        h_car = hgt(g_all, car, car[1] + 0.5)
        if h_top is not None and h_top > car[1] + 0.8:
            why.append(f"a drivable surface {h_top - car[1]:.1f} m above the car (Heat 5 would put the car on it)")
        elif h_car is None or abs(h_car - car[1]) > 0.3:
            why.append("no drivable ground under the car")
        if wall_dist(p, Lp * side, max(c_lat - 1.0, 0.5)) is not None:
            why.append("a wall between the pit lane and the car")
        if wall_dist(car, Lp * side, p_lat - c_lat) is not None:
            why.append("its stall point is behind a wall")
        bpos = q + t_ * bf[0] + Lp * side * bf[1] + np.array([0, bf[2], 0])
        zax = t_ * (1.0 if bf[3] >= 0 else -1.0) if abs(bf[3]) > 0.5 else Lp * side * (1.0 if bf[4] >= 0 else -1.0)
        if abs(bf[3]) <= 0.5:          # banner faces across the lane: its z axis is the lane-normal
            zax = np.cross([0, 1, 0], Lp * side * (1.0 if bf[4] >= 0 else -1.0))
        yaw = math.atan2(zax[0], zax[2])
        return (dict(position=q.tolist(), forward=t_.tolist(), car=car.tolist()),
                dict(pos=bpos.tolist(), rot=[0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]), why, p_lat < car_lat + CAR_OFF - 1e-6)

    # a stall that would hold the car slides along the lane (up to 15 m either way, never closer than a car length to its neighbours)
    gap = min(5.6, 0.95 * bsp)
    n_moved, n_slid, stall_bad, prev, bad_idx = 0, 0, [], -1e9, []
    for k, sv in enumerate(chosen):
        nxt = chosen[k + 1] if k + 1 < len(chosen) else 1e9
        best = None
        for off in [0.0] + [d * sg for d in np.arange(0.5, 15.01, 0.5) for sg in (1, -1)]:
            sv2 = sv + off
            if not (lo_lim <= sv2 <= s_pl[-1] - 2.0) or sv2 - prev < gap or (off > 0 and nxt - sv2 < gap * 0.5):
                continue
            r = make_stall(sv2)
            if best is None:
                best = (sv2, r)
            if not r[2]:
                best = (sv2, r)
                break
        if best is None:
            best = (sv, make_stall(sv))
        sv2, (st_, bn_, why, moved) = best
        if why:
            stall_bad.append(f"stall {k + 1}: " + ", ".join(why))
            bad_idx.append(len(stalls))
        n_moved += moved
        n_slid += sv2 != sv
        chosen[k] = prev = sv2
        st_["pref"] = prefs_in_order[k]
        stalls.append(st_)
        banners.append(bn_)
    if fx.get("pace_stall"):
        p, t_ = at_s(min(chosen[-1] + 15.0, s_pl[-1] - 1.0))
        q = p + left_of(t_) * side * stall_dists(p, left_of(t_) * side)[1]
        h = hgt(g_all, q, p[1] + 1.5)
        q[1] = h if h is not None else p[1]
        stalls.append(dict(pref=1000000, position=q.tolist(), forward=t_.tolist()))
        banners.append(None)
    if n_moved:
        log(f"  pit stalls: {n_moved} of {len(chosen)} stall points were behind a wall (garages): moved in front of it")
    if n_slid:
        log(f"  pit stalls: {n_slid} slid along the pit lane to a clear spot (walls / ground at their first place)")
    if stall_bad and len(chosen) - len(bad_idx) >= MIN_FIELD:
        # stalls that would hold the car are left out and the field capped to the good ones (lowest preference numbers re-used)
        good = [k for k in range(len(chosen)) if k not in set(bad_idx)]
        prefs = sorted(st_["pref"] for st_ in stalls[:len(chosen)])[:len(good)]
        order = sorted(good, key=lambda k: stalls[k]["pref"])
        for k, pf in zip(order, prefs):
            stalls[k]["pref"] = pf
        pace = stalls[len(chosen):]
        stalls = [stalls[k] for k in good] + pace
        banners = [banners[k] for k in good] + banners[len(chosen):]
        chosen = [chosen[k] for k in good]
        log(f"  pit stalls: left out {len(stall_bad)} that would hold the car ({'; '.join(stall_bad[:3])}"
            f"{'; ...' if len(stall_bad) > 3 else ''}): races here are capped to {len(chosen)} cars")
        stall_bad = []
    if stall_bad:
        raise DataError(f"{len(stall_bad)} of {len(chosen)} pit stalls would hold the car in the game ({'; '.join(stall_bad[:3])}"
                        f"{'; ...' if len(stall_bad) > 3 else ''}): move the stalls onto open pit road (Pit road step)")
    log(f"  pit stalls checked: ground under every car, nothing above, no wall between lane, car and stall point")
    if len(chosen) < n_st:
        stalls, banners = fill_stalls(stalls, banners, [p for _, p in real])
        log(f"  pit stalls: {n_st - len(chosen)} spare entries share the real stalls, so the game always finds one for every car")
    s_first, s_last = chosen[0], chosen[-1]
    # PitLine1 zig-zag every 2 m: lane +- 3.5 m, stall side widened to the car spot in the stall zone
    pitz = []
    for j in range(0, len(PL), 2):
        c = PL[j].copy()
        Lp = PLv[j]
        sv = s_pl[j]
        wz = float(np.clip(1 - max(0.0, s_first - 20 - sv, sv - (s_last + 20)) / 20.0, 0, 1))
        stall_side = max(3.5, wz * (car_lat + 0.5)) if wz > 0 else 3.5
        sp_ = c + Lp * side * stall_side
        op_ = c - Lp * side * 3.4
        for q in (sp_, op_):
            h = hgt(g_all, q, c[1] + 1.5)
            if h is not None:
                q[1] = h
        lp_, rp_ = (sp_, op_) if side > 0 else (op_, sp_)
        pitz += [lp_, rp_] if fx.get("pit_first_left") else [rp_, lp_]
    PZ = np.array(pitz)
    PMp = (PZ[0::2] + PZ[1::2]) / 2

    # ---------------------------------------------------------------- pit wall triggers
    cmid = Mc
    chw = np.linalg.norm((C[0::2] - C[1::2])[:, [0, 2]], axis=1) / 2
    clear = []
    for j in range(len(PL)):
        i = near(cmid, PL[j])
        Dd = float(np.linalg.norm((PL[j] - cmid[i])[[0, 2]]))
        clear.append((Dd - 3.0 >= chw[i], i, Dd))
    okk = [j for j, c in enumerate(clear) if c[0]]
    if len(okk) < 10:
        raise DataError("the pit lane never gets clear of the racing surface (3 m): move it off the track (Pit road step)")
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

    trig = {}
    first_j, last_j = 3, len(PL) - 4
    for name, order in (("WallEntry1", [j for j in okk if j >= first_j][:80]), ("WallExit1", [j for j in reversed(okk) if j <= last_j][:80])):
        why = "no clear stretch of pit lane"
        for j in order:
            box, why = wall_box(j)
            if box:
                trig[name] = box
                break
        if name not in trig:
            raise DataError(f"{name}: no place for Heat 5's pit wall box ({why}): start / end the pit lane further from the track "
                            "(Pit road step)")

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
    cands = [perp]
    to_pit = (PMp[jn] - a_end) * [1, 0, 1]
    if np.linalg.norm(to_pit) > 1e-6:
        to_pit /= np.linalg.norm(to_pit)
        if float(np.dot(to_pit, perp)) > math.cos(math.radians(45)):
            cands.append(to_pit)
    edges = [PZ[0::2], PZ[1::2]]
    nC = len(Mc)
    kx = b_end = None
    why = "it never reaches the pit lane within 200 m"
    for dirsf in cands:
        b_try = a_end + dirsf * 200.0
        hits = seg_hits(PMp, a_end, b_try)
        if not hits:
            continue
        # across the FIRST pass of the pit lane only (New Smyrna's lane runs round the whole infield: the far side must not count)
        t0 = hits[0][1]
        ts = [t for E in edges for (_, t) in seg_hits(E, a_end, b_try) if t <= t0 + 15.0 / 200.0]
        length = max([t0] + ts) * 200.0 + 3.0
        b_try = a_end + dirsf * length
        other = [k for k, _ in seg_hits(np.vstack([Mc, Mc[:1]]), a_end, b_try) if 3 <= k <= nC - 4]
        if other:
            why = f"it would cross the racing line again {other[0] * 4} m from S/F"
            continue
        b_end, kx = b_try, seg_cross(PMp, a_end, b_try)
        break
    if kx is None:
        raise DataError(f"Heat 5 needs the start / finish line to run across the pit lane (the game panics on load otherwise), but {why}: "
                        "move the S/F line next to pit road, or run the pit lane past the S/F line (Start & grid / Pit road steps)")
    for q in (a_end, b_end):
        h = hgt(g_all, q, R[0][1] + 2.0)
        q[1] = h if h is not None else R[0][1]
    sf = [b_end.tolist(), a_end.tolist()] if pit_left else [a_end.tolist(), b_end.tolist()]
    drops = lonidx_drops(center, pitz[:2 * (kx + 1)])
    if drops:
        raise DataError(f"Heat 5's pit-lane check would fail ('lonidx goes in reverse' at pit node {drops[0][0]}): the pit lane runs "
                        "backwards along the track before S/F; smooth or shift it (Pit road step)")
    kw = {}
    for nm, t_ in trig.items():
        yaw_ = 2 * math.atan2(t_["rot"][1], t_["rot"][3])
        zax_ = np.array([math.sin(yaw_), 0, math.cos(yaw_)])
        kw[nm] = seg_cross(PMp, np.array(t_["pos"]) + zax_ * t_["size"]["z"], np.array(t_["pos"]) - zax_ * t_["size"]["z"])
        if kw[nm] is None:
            raise DataError(f"{nm}: the pit wall box does not cut the pit lane (physimpl: 'Can't find intersection for pit')")
    if not (kw["WallEntry1"] < kx < kw["WallExit1"]):
        raise DataError(f"pit lane order must be entry wall < S/F crossing < exit wall (got {kw['WallEntry1']}, {kx}, {kw['WallExit1']}): "
                        "the pit entry must come before the S/F line")
    dmax = max(float(np.min(np.linalg.norm((PMp - np.array(s_["position"]))[:, [0, 2]], axis=1))) for s_ in stalls)
    if dmax > 18.0:
        raise DataError(f"a pit stall is {dmax:.0f} m from the pit lane (Heat 5 limit ~20 m): move the stalls closer (Pit road step)")

    # ---------------------------------------------------------------- flag offset (the base's distance before S/F, scaled to this lap)
    rows = {r["name"]: r for r in CAT.rows_of(did)}
    sfd = CAT.mb_world(did, "MGISFLine")[0]
    sfd_mid = (CAT.wpt(sfd, sfd["m_a"]) + CAT.wpt(sfd, sfd["m_b"])) / 2
    G0, _, _ = ghost_trace(did)
    sG = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G0, axis=0), axis=1))]
    lapG = sG[-1] + np.linalg.norm(G0[0] - G0[-1])
    d_flag = (sG[near(G0, np.array(rows["FlagOffset"]["pos"]))] - sG[near(G0, sfd_mid)]) % lapG
    if d_flag > lapG / 2:
        d_flag -= lapG
    d_new = float(np.clip(d_flag * lap_m / lapG, -250.0, -40.0)) if d_flag < 0 else float(np.clip(d_flag * lap_m / lapG, 40.0, 250.0))
    flag = R[int(round(d_new)) % len(R)] + [0, 0.3, 0]

    gp = dict(center=[p.tolist() for p in center], pit=[p.tolist() for p in pitz], ghost=ghost, sf=sf, stalls=stalls, banners=banners,
              trig=trig, flag=flag.tolist(), lap_m=float(lap_m), y_off=y_off, route=R[::4].tolist(),
              checks=dict(sf_cross_pit_node=kx, entry=kw["WallEntry1"], exit=kw["WallExit1"], stall_max_m=round(dmax, 1),
                          lonidx_drops=0, field_max=len(chosen) if len(chosen) < n_st else 0, gear_scale=round(gear_scale, 4), cup_lap=round(cup, 2), model_lap=round(t_model, 2), flag_m=round(d_new, 1)),
              ai=tune,
              model=dict(a_lat=cal["a_lat"], vmax=cal["vmax"], acc=list(map(float, cal["acc"])), brk=list(map(float, cal["brk"]))))
    json.dump(gp, open(os.path.join(out_dir, "gameplay.json"), "w"))
    log(f"  gameplay: {len(center) // 2} centre pairs, {len(pitz) // 2} pit pairs, {n_st} stalls"
        f"{' + pace stall' if fx.get('pace_stall') else ''}, S/F crosses the pit lane at node {kx} (walls {kw['WallEntry1']} / {kw['WallExit1']}), "
        f"flag {d_new:+.0f} m")
    try:
        plot(gp, col, os.path.join(out_dir, "gameplay.png"), v_cup)
    except Exception as e:      # the picture is a convenience
        log(f"  (gameplay.png skipped: {e})")
    return gp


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
