"""Checks P-xx: everything the Road America / Sebring / Spa / Nordschleife / Kentucky ports needed by hand (2026-12-08..13),
caught before the build with a Fix button where a fix can be made for you (studio/lessons.py has the numbers and why).

Severity rule ("every track to have no issues on the left hand tabs"): a check is "bad" / "warn" only when it
is a real fault with a Fix button or a field to fill in; advice the build can't act on by itself is "info" (shown under the
step, never colours the rail). Decisions the user reverted are never offered as fixes (Spa La Source 2-wide cap,
starter zone [45, 25]).
"""
import os
import re

import numpy as np

from .. import lessons as LS
from . import scene as SC
from .validate import RULES, _f, rule

R = {}


def _reg(rid, title, sev, stage="pre-build", blocks=False):
    def deco(fn):
        R[rid] = {"id": rid, "title": title, "severity": sev, "blocks": blocks}
        return rule(rid, title, sev, stage, blocks)(fn)
    return deco


def _line(c):
    if "ls_line" not in c._c:
        c._c["ls_line"] = LS.Line(c.track)
    return c._c["ls_line"]


def _kind(c):
    return LS.kind(c.track)


def _set_fix(label, values):
    return {"kind": "auto", "op": "set_settings", "values": values, "label": label}


# ------------------------------------------------------------------------------------------------ start / green zone
@_reg("P-01", "Green-flag zone crashes the race start", "bad", blocks=True)
def p01(c):
    ln = _line(c)
    if not ln.ok or not c.track.get("sf"):
        return
    z = LS.starter_zone(ln, c.settings, _kind(c))
    why = None
    if z["begin"] <= z["end"]:
        why = f"the zone begins {z['begin']:.0f} m and ends {z['end']:.0f} m before the line: it must begin further back than it ends"
    elif z["wraps"] or z["to_ring_end"] < LS.ZONE_RING_END_MIN:
        why = (f"the zone ends {max(z['to_ring_end'], 0):.0f} m before the end of the game's lap ring: the start spot falls past the "
               f"ring's last sample = FATAL on race load (Road America [12, 2], 2026-12-10). Needs >= {LS.ZONE_RING_END_MIN:.0f} m")
    if why:
        fz = LS.fix_zone(ln, c.settings, _kind(c))
        return [_f(R["P-01"], why, target="start", where=ln.P[ln.at(z["green_s"])],
                   fix=_set_fix(f"green zone {fz['starter_decision'][0]:.0f}..{fz['starter_decision'][1]:.0f} m before the line", fz))]


@_reg("P-02", "No room for the rolling-start pack", "bad", blocks=True)
def p02(c):
    ln = _line(c)
    if not ln.ok or not c.track.get("sf"):
        return
    z = LS.starter_zone(ln, c.settings, _kind(c))
    if z["begin"] <= z["end"] or z["room"] >= LS.PACK_ROOM_OK:
        return
    fz = LS.fix_zone(ln, c.settings, _kind(c))
    sev = "bad" if z["room"] < LS.PACK_ROOM_BAD else "warn"
    return [_f(R["P-02"], f"the game fits the whole field between the start of its lap ring and the green zone: {z['room']:.0f} m "
               f"here (Spa +101..121 m crammed 20 rows into 0.6 m gaps). Wants {LS.PACK_ROOM_OK:.0f} m or more",
               severity=sev, target="start", where=ln.P[ln.at(z["begin_s"])],
               fix=_set_fix("move the zone / ring start so the pack fits", fz))]


@_reg("P-03", "Green-flag zone too close to the line", "warn")
def p03(c):
    ln = _line(c)
    if not ln.ok or not c.track.get("sf"):
        return
    z = LS.starter_zone(ln, c.settings, _kind(c))
    if 0 <= z["end"] < LS.ZONE_END_MIN and z["begin"] > z["end"] and not z["wraps"] and z["to_ring_end"] >= LS.ZONE_RING_END_MIN:
        fz = LS.fix_zone(ln, c.settings, _kind(c))
        return [_f(R["P-03"], f"the zone ends {z['end']:.0f} m before the S/F line; with 25 m (Spa [45, 25]) the game waved the start off "
                   f"twice. The default 80..30 goes green first time", target="start",
                   fix=_set_fix("back to the default green zone", fz))]


@_reg("P-04", "Back of the pack in a corner at the green", "info")
def p04(c):
    ln = _line(c)
    if not ln.ok or not c.track.get("sf"):
        return
    z = LS.starter_zone(ln, c.settings, _kind(c))
    Rm, s = LS.pack_corner(ln, z)
    if Rm is not None and Rm < LS.PACK_MIN_RADIUS:
        return [_f(R["P-04"], f"the last ~{LS.PACK_LEN:.0f} m of the two-wide field sits through a {Rm:.0f} m radius corner "
                   f"({abs(s - ln.L if s > ln.L / 2 else s):.0f} m before the line) when it goes green (Spa Bus Stop wrecks). If the "
                   f"tail acts up there in game: AI width 2-wide there (ai_width_at) or the zone further on (line_start_before_sf)",
                   where=ln.P[ln.at(s)])]


@_reg("P-05", "First hard corner close to the green", "info")
def p05(c):
    ln = _line(c)
    if not ln.ok or not c.track.get("sf"):
        return
    z = LS.starter_zone(ln, c.settings, _kind(c))
    fc = LS.first_hard_corner(ln, z["green_s"])
    if fc and fc[0] < LS.GREEN_TO_CORNER_MIN:
        return [_f(R["P-05"], f"a {fc[1]:.0f} m radius corner {fc[0]:.0f} m after the green spot: the field reaches it three-wide "
                   f"(Spa La Source at 266 m jammed 35 cars). Stock COTA bunches at T1 too, so this is a note, not a fault",
                   where=ln.P[fc[2]])]


# ------------------------------------------------------------------------------------------------ AI line + pace
@_reg("P-10", "AI line speeds ask for more grip than the car has", "warn")
def p10(c):
    ln = _line(c)
    if not ln.ok or LS.speeds_rebuilt(c.settings, _kind(c)):
        return
    g = LS.lateral_g(ln)
    if g is None:
        return
    p95, k = float(np.percentile(g, 95)), int(np.argmax(g))
    if p95 > LS.LAT_G_P95_MAX:
        fix = (_set_fix("work the speeds out on the final line (AI profile)", {"ai.profile": {}}) if _kind(c) == "road" else
               {"kind": "auto", "op": "work_out_speeds", "label": "work the speeds out again at build"})
        return [_f(R["P-10"], f"the racing-line speeds ask {p95:.2f} g in the corners (p95, max {g[k]:.2f} g); stock lines ask "
                   f"1.37-1.65 g. The AI overdrive, slide and pile up (Road America / Spa 2026-12-10)", where=ln.P[k], fix=fix)]


@_reg("P-11", "AI lap target not set", "info")
def p11(c):
    if not (c.settings or {}).get("cup_lap_target") and _line(c).ok:
        return [_f(R["P-11"], "the AI pace comes from the car model alone. For iRacing-like pace at difficulty 105 set the Cup lap "
                   "target (AI step) = the iRacing Next Gen lap x 1.05")]


@_reg("P-12", "Your-laps AI line file is missing", "bad", blocks=True)
def p12(c):
    p = (c.settings or {}).get("driven_line")
    if p and not os.path.exists(p):
        return [_f(R["P-12"], f"settings point at {p}, which is gone: the track-data step would fail",
                   fix={"kind": "auto", "op": "remove_settings", "keys": ["driven_line", "driven_mode", "driven_k", "driven_report"],
                        "label": "use the line without your laps"})]


# ------------------------------------------------------------------------------------------------ location + sun
@_reg("P-20", "Track location not set (the race runs at night)", "warn")
def p20(c):
    info = c.track.get("info") or {}
    try:
        lat, lon = float(info.get("latitude") or 0), float(info.get("longitude") or 0)
    except (TypeError, ValueError):
        lat = lon = 0.0
    if abs(lat) < 1e-6 or abs(lon) < 1e-6:
        return [_f(R["P-20"], f"latitude {lat}, longitude {lon}: the game's sun is placed from these + the time zone (Spa had 0 / 0 from "
                   f"AC's literal \"lat\" / \"lon\" geotags = a night race). Fill them in under Track details", target="info")]


@_reg("P-21", "Time zone doesn't fit the longitude", "warn")
def p21(c):
    info = c.track.get("info") or {}
    try:
        lon, tz = float(info.get("longitude") or 0), float(info.get("timezone") if info.get("timezone") is not None else -5)
    except (TypeError, ValueError):
        return
    if abs(lon) > 1e-6 and abs(tz - lon / 15.0) > 3.0:
        return [_f(R["P-21"], f"time zone {tz:+g} h at longitude {lon:.2f} (solar zone {lon / 15:+.1f} h): the race clock would put the sun "
                   f"hours off. Use the local summer-time offset (the game bakes DST in: COTA -5, Spa +2)", target="info")]


@_reg("P-22", "Sun direction not set", "info")
def p22(c):
    s = c.settings or {}
    if s.get("north_heading") is None and s.get("sf_bearing") is None:
        return [_f(R["P-22"], "the sun stands where it would if the main straight ran due east. Type the real compass heading of the "
                   "S/F straight (direction of travel, from any map) under Track details: the build works out the game's North "
                   "heading from it (Sebring: sun at the end of the Ulmann straight)")]


@_reg("P-23", "A race ends in the dark", "warn")
def p23(c):
    """The game's sun follows the race clock (session start + TimeOfDayLength per stage). A port has no track lights, so a race
    that runs past sunset turns black (Spa 2026-12-10 with COTA's time zone)."""
    info = c.track.get("info") or {}
    try:
        lat, lon = float(info.get("latitude") or 0), float(info.get("longitude") or 0)
        tz = float(info.get("timezone") if info.get("timezone") is not None else -5)
    except (TypeError, ValueError):
        return
    if abs(lat) < 1e-6 and abs(lon) < 1e-6:
        return                                       # P-20 says it
    dark, vals = [], {}
    for key, ev in (c.track.get("events") or {}).items():
        if not isinstance(ev, dict) or ev.get("enabled") is False or not ev.get("times"):
            continue                                 # no times set = the base track's own event times
        date = ev.get("race_date") or LS.DEFAULT_DATE
        a, b = LS.race_window(ev)
        el_a = LS.sun_position(lat, lon, tz, date, a)[0]
        el_b = LS.sun_position(lat, lon, tz, date, b)[0]
        if min(el_a, el_b) < -2.0:
            dark.append(f"{key} {int(a):02d}:{int(a % 1 * 60):02d}-{int(b % 24):02d}:{int(b % 1 * 60):02d} (sun {min(el_a, el_b):.0f} deg)")
            vals[key] = {"times": LS.DEFAULT_TIMES, "race_date": date}
    if dark:
        return [_f(R["P-23"], "the track has no lights of its own: " + ", ".join(dark) + ". Fix = practice 11:00, qualifying 12:00, race 14:00 "
                   "(change them under Sky and time)", target="sky",
                   fix={"kind": "auto", "op": "set_events", "values": vals, "label": "Race times in daylight"})]


# ------------------------------------------------------------------------------------------------ track limits
@_reg("P-30", "Cut gate on the track or the pit lane", "bad", blocks=True)
def p30(c):
    ln = _line(c)
    gates = c.track.get("gates") or []
    if not ln.ok or not gates:
        return
    lane = np.asarray((c.track.get("pit") or {}).get("lane") or [], np.float64).reshape(-1, 3)
    bad, first = [], None
    from ..limits import _seg_cross
    lane2 = lane[:, [0, 2]] if len(lane) >= 2 else None
    for gi, g in enumerate(gates[:32]):
        a, b = np.asarray(g["a"], float), np.asarray(g["b"], float)
        q = a[None, [0, 2]] + np.linspace(0.0, 1.0, 41)[:, None] * (b - a)[None, [0, 2]]
        i, lat, _ = ln.lateral(q)
        # certain faults only (RA's released gates end 1-2 m inside the AC-measured widths and 3 m from the pit lane's centre
        # line, and penalised only cutters in game): the gate crosses the racing line itself, or the pit lane
        inside = (lat < ln.left[i]) & (lat > -ln.right[i])
        sgn = np.sign(lat)
        cross_line = bool(np.any((sgn[:-1] * sgn[1:] < 0) & inside[:-1] & inside[1:]))
        on_pit = lane2 is not None and _seg_cross(a[[0, 2]], b[[0, 2]], lane2) is not None
        if cross_line or on_pit:
            bad.append(gi)
            if first is None:
                k = int(np.argmin(np.abs(lat))) if cross_line else 0
                first = q[k]
    if bad:
        return [_f(R["P-30"], f"{len(bad)} gate(s) cross the racing surface or the pit lane: every car crossing them gets a penalty "
                   f"(Mexico's phantom penalty). Gates {', '.join(str(x + 1) for x in bad[:8])}",
                   target=f"gate:{bad[0]}", where=[first[0], 0.0, first[1]],
                   fix={"kind": "auto", "op": "drop_gates", "idx": bad, "label": f"remove those {len(bad)} gate(s)"})]


# ------------------------------------------------------------------------------------------------ pit
@_reg("P-41", "Pit speed limit starts at the pit-wall nose", "info")
def p41(c):
    s = c.settings or {}
    if s.get("pit_limit_in_m") is not None or _kind(c) != "road":
        return
    v = auto_pit_limit(c.pr)
    if v:
        return [_f(R["P-41"], f"the pit wall begins {v - 20:.0f} m before the first stall: the build starts the speed limit {v:.0f} m before "
                   f"it (default 60 m = cars hit the nose at 160 km/h, Road America)")]


def auto_pit_limit(pr):
    """pit_limit_in_m the build uses when the project has none: the first point (entry -> first stall) where a wall stands between
    the pit lane and the racing line for 4 points running, + 20 m (RA 255 -> 275, Spa 164 -> 185). None = keep the 60 m default."""
    from . import physics as PH
    tr = pr.track
    ln = LS.Line(tr)
    pit = tr.get("pit") or {}
    lane = np.asarray(pit.get("lane") or [], np.float64).reshape(-1, 3)
    st = [s["p"] for s in pit.get("stalls") or [] if s.get("p")]
    if not ln.ok or len(lane) < 4 or not st:
        return None
    try:
        g, _ = PH.ground(pr)
    except Exception:
        return None
    kf = min(int(np.argmin(np.linalg.norm(lane[:, [0, 2]] - np.asarray(p)[[0, 2]], axis=1))) for p in st)
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(lane[:, [0, 2]], axis=0), axis=1))]
    i, _, _ = ln.lateral(lane[:, [0, 2]])

    def walled(j):
        p_, q_ = lane[j][[0, 2]], ln.P[i[j]][[0, 2]]
        return np.linalg.norm(q_ - p_) >= 1.0 and g.wall_hit(p_, q_) is not None
    for j in range(kf + 1):
        if walled(j) and all(walled(jj) for jj in range(j + 1, min(j + 4, kf + 1))):
            d = float(cum[kf] - cum[j])
            return round(d + 20.0) if d > 60.0 else None
    return None


# ------------------------------------------------------------------------------------------------ look
SKY_RE = re.compile(r"(^|[^a-z])(sky ?(sphere|dome|box)|ultra_?dynamic_?sky|skydome)|mat_physics|basicshapematerial|mi_trackmap|"
                    r"invisible_?wall|(^|[^a-z])collider", re.I)
HUGE_M = 3000.0
SKYBOX = re.compile(r"sky ?box", re.I)           # a sky, or a luxury suite over a grandstand: its size tells
SUITE_M = 600.0


def _aabb(pr, ref, cache):
    if ref in cache:
        return cache[ref]
    try:
        bb = pr.store.aabb(ref)                # from the file's header, read once per mesh (store.py)
    except Exception:
        bb = None
    cache[ref] = bb
    return bb


def world_boxes(pr, nodes):
    """{node id: (min xyz, max xyz)} in world space (mesh aabb corners through the node's world matrix)."""
    W = SC.world_matrices(pr.scene)
    cache, out = {}, {}
    for n in nodes:
        bb = _aabb(pr, n["mesh"], cache)
        if bb is None:
            continue
        cs = np.array([[bb[i][0], bb[j][1], bb[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        M = W[n["id"]]
        w = cs @ M[:3, :3].T + M[:3, 3]
        out[n["id"]] = (w.min(0), w.max(0))
    return out


def _drawn(pr):
    return [n for n in pr.scene["nodes"].values() if n["kind"] == "mesh" and n.get("mesh") and n.get("in_game")
            and not n.get("deleted") and not (n.get("tags") or {}).get("skinned")]


@_reg("P-50", "Helper / sky objects drawn in game", "bad", blocks=True)
def p50(c):
    pr = c.pr
    mats = pr.scene.get("materials") or {}
    nodes = _drawn(pr)
    boxes = world_boxes(pr, nodes)
    huge, named = [], []
    for n in nodes:
        mname = (mats.get(n.get("material")) or {}).get("name", "")
        b = boxes.get(n["id"])
        ext = (b[1] - b[0]) if b is not None else None
        # a sky SHELL is about as tall as it is wide (ACC: a 37 km sphere); the studio's own ground plane / horizon ring and
        # NR2003 horizons are flat or low (Detroit "horizon", Spa / Laguna Seca ground planes): those stay
        if ext is not None and float(np.linalg.norm(ext)) > HUGE_M and ext[1] > 0.3 * max(ext[0], ext[2]) and not n.get("collision"):
            huge.append(n)
        elif ext is not None and max(ext[0], ext[2]) < SUITE_M and SKYBOX.search(n.get("name", "") + " " + mname):
            continue
        elif SKY_RE.search(n.get("name", "")) or SKY_RE.search(mname):
            named.append(n)
    out = []
    if huge:
        out.append(_f(R["P-50"], f"{len(huge)} object(s) over {HUGE_M / 1000:.0f} km across with no collision, e.g. {huge[0]['name']}: a source "
                      f"sky sphere hides Heat 5's own sky behind an opaque shell", target=huge[0]["id"],
                      fix={"kind": "auto", "op": "hide_objects", "ids": [n["id"] for n in huge], "label": "leave them out of the game"}))
    if named:
        out.append(_f(R["P-50"], f"{len(named)} helper object(s) (sky / physics / basic-shape / track-map materials), e.g. {named[0]['name']}: "
                      f"invisible in the source game, drawn in Heat 5 (grey walls, decal sheets on the road)", severity="warn",
                      target=named[0]["id"],
                      fix={"kind": "auto", "op": "hide_objects", "ids": [n["id"] for n in named], "label": "leave them out of the game"}))
    return out


@_reg("P-51", "NASCAR 26 art instead of the source track's", "warn")
def p51(c):
    s = c.settings or {}
    keys = [k for k in LS.GAME_ART_KEYS if s.get(k)]
    if keys:
        return [_f(R["P-51"], f"set: {', '.join(keys)}. Your rule: grass, trees, everything from the original game, never NASCAR 26's "
                   f"own textures / SpeedTrees / grass", fix={"kind": "auto", "op": "remove_settings", "keys": keys,
                                                              "label": "use the source track's own art"})]


# ------------------------------------------------------------------------------------------------ collision
def collision_soup(pr):
    """[(node, world pos (n,3), tris (m,3))] of every collision node."""
    W = SC.world_matrices(pr.scene)
    out = []
    for n in pr.scene["nodes"].values():
        if not n.get("collision") or not n.get("mesh") or n.get("deleted"):
            continue
        m = pr.store.mesh(n["mesh"])
        M = W[n["id"]]
        p = m.pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
        out.append((n, p, np.asarray(m.idx, np.int64).reshape(-1, 3)))
    return out


def _soup(c):
    """collision_soup once per run of the checks (P-60, P-61 and P-62 each built it again: every collision mesh read 3 times)."""
    if "soup" not in c._c:
        c._c["soup"] = collision_soup(c.pr)
    return c._c["soup"]


def _is_wall(tr, key):
    return bool(((tr.get("surfaces") or {}).get(key) or {}).get("wall")) or key == "WALL"


def _zone(tr, key):
    return ((tr.get("surfaces") or {}).get(key) or {}).get("zone")


def surface_below(q, tris, lo=2.0, hi=9.0):
    """For each point (x, y, z): does one of the triangles (n, 3, 3) lie lo..hi metres straight below it?"""
    out = np.zeros(len(q), bool)
    if not len(q) or not len(tris):
        return out
    order = np.argsort(q[:, 0])
    qs = q[order]
    a, b = tris.min(1), tris.max(1)
    i0, i1 = np.searchsorted(qs[:, 0], a[:, 0]), np.searchsorted(qs[:, 0], b[:, 0], "right")
    use = np.where((i1 > i0) & (b[:, 2] >= qs[:, 2].min()) & (a[:, 2] <= qs[:, 2].max()))[0]
    for part in np.array_split(use, max(1, int((i1 - i0)[use].sum() // 3_000_000) + 1)):
        cnt = (i1 - i0)[part]
        if not cnt.sum():
            continue
        t = np.repeat(part, cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(i0[part], cnt)
        ok = (qs[k, 2] >= a[t, 2]) & (qs[k, 2] <= b[t, 2])
        t, k = t[ok], k[ok]
        A, B, C = tris[t, 0], tris[t, 1], tris[t, 2]
        d = (B[:, 0] - A[:, 0]) * (C[:, 2] - A[:, 2]) - (C[:, 0] - A[:, 0]) * (B[:, 2] - A[:, 2])
        with np.errstate(divide="ignore", invalid="ignore"):
            u = ((qs[k, 0] - A[:, 0]) * (C[:, 2] - A[:, 2]) - (C[:, 0] - A[:, 0]) * (qs[k, 2] - A[:, 2])) / d
            v = ((B[:, 0] - A[:, 0]) * (qs[k, 2] - A[:, 2]) - (qs[k, 0] - A[:, 0]) * (B[:, 2] - A[:, 2])) / d
            gap = qs[k, 1] - (A[:, 1] + u * (B[:, 1] - A[:, 1]) + v * (C[:, 1] - A[:, 1]))
            hit = (np.abs(d) > 1e-9) & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (gap > lo) & (gap < hi)
        out[order[k[hit]]] = True
    return out


@_reg("P-60", "Drivable surface over the racing line (overpass deck)", "bad", blocks=True)
def p60(c):
    """Road America flips 2026-12-08: AC service-road decks 4-5 m over the track; the physics keeps only the TOP drivable
    surface per 1 m cell, so the track under the deck had no physics. A real crossing of the track itself is not flagged, and
    neither is the top of a steep banking (Daytona's top lane is 5 m over the line): there must be a drivable surface UNDER it."""
    ln = _line(c)
    if not ln.ok:
        return
    soup = _soup(c)
    hits = {}
    from scipy.spatial import cKDTree
    kd = cKDTree(ln.P[:, [0, 2]])
    wmax = float(np.max(np.maximum(ln.left, ln.right)))
    for n, p, tri in soup:
        if _is_wall(c.track, n["collision"]) or not len(tri):
            continue
        cen = p[tri].mean(1)
        d, i = kd.query(cen[:, [0, 2]])
        near = d < wmax + 1.0
        if not near.any():
            continue
        cand = np.where(near)[0]
        ii, lat, _ = ln.lateral(cen[cand][:, [0, 2]])
        inside = (lat < ln.left[ii] + 0.5) & (lat > -ln.right[ii] - 0.5)
        dy = cen[cand, 1] - ln.P[ii, 1]
        over = inside & (dy > 2.0) & (dy < 9.0)
        if not over.any():
            continue
        # the track's own other level (a crossing): a line point within 1.5 m in height under the triangle's footprint
        oc = cand[over]
        own = kd.query_ball_point(cen[oc][:, [0, 2]], r=max(4.0, wmax))
        keep = [t for t, js in zip(oc, own) if not any(abs(cen[t, 1] - ln.P[j, 1]) < 1.5 for j in js)]
        if keep:
            hits[n["id"]] = np.array(keep)
    if hits:
        tris = np.concatenate([p[tri] for n, p, tri in soup if len(tri) and not _is_wall(c.track, n["collision"])])
        for n, p, tri in soup:
            if n["id"] in hits:
                h = hits.pop(n["id"])
                h = h[surface_below(p[tri[h]].mean(1), tris)]
                if len(h):
                    hits[n["id"]] = h
    if hits:
        nn = sum(len(v) for v in hits.values())
        first = next(iter(hits))
        drawn = [i for i in hits if c.pr.scene["nodes"][i].get("in_game")]
        fix = ({"kind": "auto", "op": "delete_faces", "faces": {k: [int(x) for x in v] for k, v in hits.items()},
                "label": f"take the {nn} deck triangle(s) out of the physics"} if not drawn else
               {"kind": "manual", "label": "split the deck off the drawn mesh (All objects > Edit mesh), then take its collision off"})
        n0 = c.pr.scene["nodes"][first]
        out = [_f(R["P-60"], f"{nn} drivable triangle(s) 2-9 m over the racing line in {len(hits)} object(s), e.g. {n0['name']}: the game "
                   f"keeps only the top surface, the road under it loses its physics = cars flip there (Road America bridges)",
                   target=first, fix=fix)]
        if drawn:
            # the collision step takes them out by itself and the picture stays: nothing to stop a build for (aa_atlanta's 3 m mat on
            # the flag stand, 2026-12-23)
            out[0].update(severity="info", blocks=False)
            out[0]["text"] += ". The build takes them out of the physics by itself; the picture stays"
        return out


@_reg("P-61", "Wall leaning over the road", "warn", stage="compare")
def p61(c):
    """Kentucky 2026-12-08: Heat 5's walls leaned 0.4-1.2 m over the top lane; the AI flipped along the wall. No wall triangle
    may hang over drivable road (stock walls are vertical)."""
    ln = _line(c)
    if not ln.ok:
        return
    soup = _soup(c)
    hits = {}
    for n, p, tri in soup:
        if not _is_wall(c.track, n["collision"]) or not len(tri):
            continue
        cen = p[tri].mean(1)
        d, i = ln.nearest(cen[:, [0, 2]])
        cand = np.where(d < float(np.max(np.maximum(ln.left, ln.right))))[0]
        if not len(cand):
            continue
        ii, lat, _ = ln.lateral(cen[cand][:, [0, 2]])
        dy = cen[cand, 1] - ln.P[ii, 1]
        over = (lat < ln.left[ii] - 0.6) & (lat > -ln.right[ii] + 0.6) & (dy > 0.3) & (dy < 8.0)
        if over.any():
            hits[n["id"]] = [int(x) for x in cand[over]]
    if hits:
        nn = sum(len(v) for v in hits.values())
        drawn = [i for i in hits if c.pr.scene["nodes"][i].get("in_game")]
        fix = ({"kind": "auto", "op": "delete_faces", "faces": hits, "label": f"take the {nn} overhanging wall triangle(s) out"}
               if not drawn else None)
        # Kentucky leaned over the road all the way round (thousands); a few posts / sign legs near an edge are a note
        sev = "warn" if nn >= 50 and fix else "info"
        return [_f(R["P-61"], f"{nn} wall triangle(s) stand over the drivable road (inside the track edges, 0.3-8 m up) in {len(hits)} "
                   f"object(s): the AI flip along a wall that leans over the road (Kentucky)", target=next(iter(hits)), fix=fix,
                   severity=sev)]


@_reg("P-62", "Racing surface far from the racing line", "warn", stage="compare")
def p62(c):
    """Road America: AC's ROAD physics carried service roads / paddock (and 'OUT' meshes) -> racing-zone code far off the track
    (AI / penalties / pit logic treat it as track). Whole objects far away get the apron zone."""
    ln = _line(c)
    if not ln.ok:
        return
    soup = _soup(c)
    lane = np.asarray((c.track.get("pit") or {}).get("lane") or [], np.float64).reshape(-1, 3)
    from scipy.spatial import cKDTree
    kl = cKDTree(lane[:, [0, 2]]) if len(lane) >= 2 else None
    far_obj = []
    for n, p, tri in soup:
        if _is_wall(c.track, n["collision"]) or _zone(c.track, n["collision"]) != "RACING" or not len(tri):
            continue
        cen = p[tri].mean(1)
        ii, lat, _ = ln.lateral(cen[:, [0, 2]])
        out = np.where(lat > 0, lat - ln.left[ii], -lat - ln.right[ii])
        far = out > 25.0
        if kl is not None:
            far &= kl.query(cen[:, [0, 2]])[0] > 15.0
        if far.all():
            far_obj.append(n["id"])
    if far_obj:
        n0 = c.pr.scene["nodes"][far_obj[0]]
        return [_f(R["P-62"], f"{len(far_obj)} object(s) with racing-surface physics are all over 25 m off the track, e.g. {n0['name']} "
                   f"({n0['collision']}): service roads / paddock (Road America)", target=far_obj[0],
                   fix={"kind": "auto", "op": "apron_objects", "ids": far_obj, "label": "make them apron (run-off) surface"})]


@_reg("P-40", "Source pit props where the pit boxes go", "warn", stage="compare")
def p40(c):
    """RA / Spa / Sebring 2026-12-11: the game's pit-box props were placed, but the source's crew props / tents / tools stood on
    the same spots (5-9 m behind the car), so no box showed."""
    spots = LS.box_spots(c.track)
    if len(spots) < 2:
        return
    nodes = [n for n in _drawn(c.pr) if not n.get("collision")]
    boxes = world_boxes(c.pr, nodes)
    ids = set()
    for _, b in spots:
        lo, hi = b + np.array([-2.5, -0.5, -2.5]), b + np.array([2.5, 6.0, 2.5])
        for nid, (mn, mx) in boxes.items():
            if (mx - mn).max() > 12.0:
                continue                       # buildings / grandstands / ground: never
            if (mn <= hi).all() and (mx >= lo).all():
                ids.add(nid)
    if len(ids) >= 3:
        ids = sorted(ids)
        n0 = c.pr.scene["nodes"][ids[0]]
        return [_f(R["P-40"], f"{len(ids)} source object(s) stand where the game's pit-box props go (behind the stalls), e.g. "
                   f"{n0['name']}: the boxes are hidden inside them", target=ids[0],
                   fix={"kind": "auto", "op": "hide_objects", "ids": ids, "label": "leave those props out of the game"})]


STEP = {"P-01": "start", "P-02": "start", "P-03": "start", "P-04": "start", "P-05": "start",
        "P-10": "ai", "P-11": "ai", "P-12": "ai", "P-20": "info", "P-21": "info", "P-22": "info", "P-23": "sky",
        "P-30": "limits", "P-40": "pits", "P-41": "pits", "P-50": "look", "P-51": "look",
        "P-60": "surfaces", "P-61": "surfaces", "P-62": "surfaces"}
