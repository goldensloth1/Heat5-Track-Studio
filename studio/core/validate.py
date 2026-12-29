"""Validation framework (map 09 section 7) + the pre-build rules that catch what makes today's builds fail or crash the game.

A rule: id, title, severity ("bad" blocks the build only when `blocks`; "warn"; "info"), stage, check(ctx) -> findings.
A finding: {rule, severity, title, text, target (node id / "line:<i>" / "gate:<i>" / "stall:<i>" / None), where ([x, y, z] or
None, for "jump to issue"), fix: {kind: "auto" | "choice" | "manual", op?, label?}}.
Repairs are operations in the history (applied by the caller through Project.apply), never silent changes.
"""
import math
import os

import numpy as np

from . import scene as SC

RULES = []
SERIES_LAP_CAP = {"Cup": 500}


def rule(rid, title, severity, stage, blocks=False):
    def deco(fn):
        RULES.append(dict(id=rid, title=title, severity=severity, stage=stage, blocks=blocks, check=fn))
        return fn
    return deco


class Ctx:
    """What the rules read: the project's documents (+ cached derived data)."""

    def __init__(self, pr, settings=None):
        self.pr = pr
        self.track = pr.track
        self.scene = pr.scene
        self.settings = pr.settings
        self.header = pr.header
        self.app = settings
        self._c = {}

    def line(self):
        if "line" not in self._c:
            L = self.track.get("line") or {}
            self._c["line"] = (np.asarray(L.get("points") or [], np.float64).reshape(-1, 3), L)
        return self._c["line"]


def _f(r, text, target=None, where=None, fix=None, severity=None, title=None):
    sev = severity or r["severity"]
    # only a "bad" finding can stop the build: an info / warn note from a blocking rule never does
    return {"rule": r["id"], "severity": sev, "title": title or r["title"], "text": text, "target": target,
            "where": [float(x) for x in where] if where is not None else None, "fix": fix, "blocks": r["blocks"] and sev == "bad"}


def run(pr, stage=None, app_settings=None):
    ctx = Ctx(pr, app_settings)
    out = []
    # the rules only read: within one run each mesh file is decoded once and the scene's world matrices worked out once
    with pr.store.reading(), SC.reading():
        for r in RULES:
            if stage and r["stage"] != stage:
                continue
            try:
                for f in r["check"](ctx) or []:
                    f.setdefault("rule", r["id"])
                    out.append(f)
            except Exception as e:  # a broken rule is reported, never hides the others
                out.append({"rule": r["id"], "severity": "warn", "title": r["title"], "text": f"check failed: {e}", "target": None,
                            "where": None, "fix": None, "blocks": False})
    order = {"bad": 0, "warn": 1, "info": 2}
    out.sort(key=lambda f: (order.get(f["severity"], 3), f["rule"]))
    return out


def blocking(findings):
    return [f for f in findings if f["severity"] == "bad" and f.get("blocks")]


def _r(rid):
    return next(r for r in RULES if r["id"] == rid)


# ------------------------------------------------------------------ line
@rule("X-01", "No AI line", "bad", "pre-build", blocks=True)
def x01(c):
    P, _ = c.line()
    if len(P) < 10:
        return [_f(_r("X-01"), f"the AI line has {len(P)} points (at least 10 needed)"
                   + ("; the NR2003 download has no raceline.lp, so it isn't a complete track" if not len(P) and (c.header.get("source") or {}).get("kind") == "nr2003" else ""), fix={"kind": "manual", "label": "draw the line"})]


@rule("X-09", "Not a closed lap", "bad", "pre-build", blocks=True)
def x09(c):
    """A drag strip, hill climb or rally stage (ks_drag, trento-bondone): the importer closes the AI line with a straight chord
    from its end back to its start, and the build then failed on 'the racing line kinks 180 deg' or on the terrain. Silent once
    the line no longer ends in that chord (the user drew a closed one): most of the chord's points moved, or the line no longer
    doubles back onto it (a redrawn lap that merely ends in a straight as long as the old gap). One nudged point is not a lap."""
    P, L = c.line()
    gap = float(L.get("open_gap") or 0.0)
    if gap <= 0 or len(P) < 10:
        return
    step = float(np.median(np.linalg.norm(np.diff(P, axis=0), axis=1))) or 3.0
    k = max(3, min(len(P) - 2, int(round(gap / step)) - 1))
    a, b = P[-k], P[0]
    ch = b - a
    n = float(np.linalg.norm(ch))
    if n < 0.5 * gap:
        return
    q = P[-k:] - a
    off = np.linalg.norm(q - np.outer(q @ ch / (n * n), ch), axis=1)
    if float((off > 1.0).mean()) > 0.2:
        return
    from .. import geometry as G
    if G.closing_turn(P[:len(P) - k]) <= 45.0:
        return
    return [_f(_r("X-09"), f"this is a point-to-point track: the AI line ends {gap:.0f} m from where it starts (a drag strip, hill "
               "climb or stage). Heat 5 races closed laps only", where=P[-k],
               fix={"kind": "manual", "label": "draw a closed racing line, or pick a circuit"})]


@rule("T-08", "AI line has no side widths", "bad", "pre-build", blocks=True)
def t08(c):
    P, L = c.line()
    n = len(P)
    if n < 10:
        return
    out = []
    for side in ("left", "right"):
        v = L.get(side) or []
        if len(v) != n:
            out.append(_f(_r("T-08"), f"{side} widths: {len(v)} values for {n} points", fix={"kind": "auto", "op": "measure_edges"}))
    return out


@rule("D-01", "AI line not closed / has a jump", "bad", "pre-build", blocks=True)
def d01(c):
    P, _ = c.line()
    if len(P) < 10:
        return
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
    med = float(np.median(seg))
    bad = np.where(seg > 3 * max(med, 0.5))[0]
    return [_f(_r("D-01"), f"gap of {seg[i]:.1f} m after point {i} (spacing {med:.1f} m)", target=f"line:{i}", where=P[i],
               fix={"kind": "auto", "op": "resample_line"}) for i in bad[:10]]


@rule("D-02", "Near-duplicate line points", "warn", "pre-build")
def d02(c):
    P, _ = c.line()
    if len(P) < 10:
        return
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
    bad = np.where(seg < 0.5)[0]
    if len(bad):
        return [_f(_r("D-02"), f"{len(bad)} line points closer than 0.5 m to the next", target=f"line:{bad[0]}", where=P[bad[0]],
                   fix={"kind": "auto", "op": "resample_line"})]


@rule("D-05", "AI speeds out of range", "warn", "pre-build")
def d05(c):
    P, L = c.line()
    v = np.asarray(L.get("speed") or [], np.float64)
    if not len(P):
        return
    if len(v) != len(P):
        return [_f(_r("D-05"), f"{len(v)} speeds for {len(P)} points", severity="bad", fix={"kind": "auto", "op": "work_out_speeds"})]
    bad = np.where(~np.isfinite(v) | (v <= 0) | (v > 100))[0]
    if len(bad):
        return [_f(_r("D-05"), f"{len(bad)} speeds <= 0, not a number or over 100 m/s", target=f"line:{bad[0]}", where=P[bad[0]],
                   fix={"kind": "auto", "op": "work_out_speeds"})]


@rule("D-07", "Side widths missing or defaulted", "warn", "pre-build")
def d07(c):
    P, L = c.line()
    lf, rt = np.asarray(L.get("left") or [], float), np.asarray(L.get("right") or [], float)
    if len(P) < 10 or len(lf) != len(P) or len(rt) != len(P):
        return
    if np.all(lf == 6.0) and np.all(rt == 6.0):
        return [_f(_r("D-07"), "every width is the 6 m default (not measured from the road)", fix={"kind": "auto", "op": "measure_edges"})]
    thin = np.where((lf <= 0.3) | (rt <= 0.3))[0]
    if len(thin):
        return [_f(_r("D-07"), f"{len(thin)} points with a side under 0.3 m", target=f"line:{thin[0]}", where=P[thin[0]])]


@rule("L-03", "Lap too long for the game's lap recorder", "bad", "pre-build", blocks=True)
def l03(c):
    P, L = c.line()
    v = np.asarray(L.get("speed") or [], float)
    if len(P) < 10 or len(v) != len(P):
        return
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
    lap = float((seg / np.maximum(v, 0.1)).sum())
    k = round(lap / 140.0, 3) if lap > 180.0 else 1.0          # recipe.ghost_k: the pipeline scales long laps (140 s since the
    # Nordschleife GLF overflow 2026-12-09: the pit loop adds its real pit-limit time on top)
    if lap * 10 / k > 1850:
        return [_f(_r("L-03"), f"line lap {lap:.0f} s = {lap * 10 / k:.0f} records after scaling (game buffer 2028)")]


# ------------------------------------------------------------------ pit / S/F / grid
@rule("X-02", "No pit lane", "bad", "pre-build", blocks=True)
def x02(c):
    lane = (c.track.get("pit") or {}).get("lane") or []
    if len(lane) < 2:
        # pit stalls but no lane (an Assetto Corsa track without ai/pit_lane.ai): a lane beside the stalls can be worked out
        st = [s for s in (c.track.get("pit") or {}).get("stalls") or [] if s.get("p")]
        if len(st) >= 2 and len((c.track.get("line") or {}).get("points") or []) >= 10:
            return [_f(_r("X-02"), f"the track came without a pit lane; it has {len(st)} pit stalls to run one past",
                       fix={"kind": "auto", "op": "lane_from_stalls", "label": "make a pit lane beside the pit stalls"})]
        if len((c.track.get("line") or {}).get("points") or []) >= 40:
            return [_f(_r("X-02"), "the track came without a pit lane and pit stalls",
                       fix={"kind": "auto", "op": "lane_where_free", "label": "make a pit lane where there is room"})]
        return [_f(_r("X-02"), "the pit lane has fewer than 2 points", fix={"kind": "manual", "label": "draw the pit lane"})]
    P, _ = c.line()
    ln = c.track.get("line") or {}
    if len(P) < 40 or len(ln.get("left") or []) != len(P) or len(ln.get("right") or []) != len(P):
        return
    # a pit lane that never leaves the track (many converted AC tracks: pit_lane.ai is a copy of the racing line)
    from scipy.spatial import cKDTree
    from .. import geometry as G
    wide = np.c_[np.asarray(ln["left"], float), np.asarray(ln["right"], float)]
    lft, tree = G.left_of(G.tangents(P, True)), cKDTree(P[:, [0, 2]])

    def outside(q):
        q = np.asarray(q, float).reshape(-1, 3)
        _, k = tree.query(q[:, [0, 2]])
        lat = np.einsum("ij,ij->i", (q - P[k])[:, [0, 2]], lft[k][:, [0, 2]])
        return np.abs(lat) - np.where(lat > 0, wide[k, 0], wide[k, 1])
    lane = np.asarray(lane, float).reshape(-1, 3)
    ds = np.r_[0.0, np.linalg.norm(np.diff(lane, axis=0), axis=1)]
    away = max(float(ds[outside(lane) > 1.0].sum()), float(ds[tree.query(lane[:, [0, 2]])[0] > 8.0].sum()))
    if 0 < away < 90.0 and ds.sum() > 2 * away:                     # Top Gear test track: 60 m into a yard and back, no room for a field
        return [_f(_r("X-02"), f"the pit lane is off the track for {away:.0f} m only: a field of cars has no room there",
                   fix={"kind": "auto", "op": "lane_where_free", "label": "make a pit lane where there is room"})]
    if (outside(lane) > 1.0).any() or np.hypot(*(lane[0] - lane[-1])[[0, 2]]) > 60 and len(lane) < 0.8 * len(P):
        return
    st = np.asarray([x["p"] for x in (c.track.get("pit") or {}).get("stalls") or [] if x.get("p")], float).reshape(-1, 3)
    own = len({tuple(q) for q in np.round(st, 1)}) >= 12 and (outside(st) > 2.5).mean() > 0.9 and (outside(st) < 40).mean() > 0.9
    return [_f(_r("X-02"), "the pit lane runs on the racing line all the way round (a copy of the AI line): there is no pit road to drive",
               fix={"kind": "auto", "op": "lane_from_stalls" if own else "lane_where_free",
                    "label": "make a pit lane beside the pit stalls" if own else "make a pit lane where there is room"})]


@rule("X-03", "Start / finish line missing", "bad", "pre-build", blocks=True)
def x03(c):
    if not c.track.get("sf"):
        return [_f(_r("X-03"), "no S/F line (the build stops in the track-data step without it)", fix={"kind": "auto", "op": "auto_sf"})]


@rule("T-07", "Fewer than 2 pit stalls", "bad", "pre-build", blocks=True)
def t07(c):
    st = (c.track.get("pit") or {}).get("stalls") or []
    pts = {tuple(np.round(s["p"], 2)) for s in st if s.get("p")}
    if len(pts) < 2:
        return [_f(_r("T-07"), f"{len(pts)} distinct stalls", fix={"kind": "auto", "op": "lay_out_stalls"})]


@rule("L-05", "Fewer stalls than a full field", "warn", "pre-build")
def l05(c):
    st = (c.track.get("pit") or {}).get("stalls") or []
    if 2 <= len(st) < 40:
        return [_f(_r("L-05"), f"{len(st)} stalls (40 cars race)", severity="bad" if len(st) < 30 else "warn",
                   fix={"kind": "auto", "op": "fill_stalls"})]


@rule("T-11", "Pit lane not beside the S/F line", "warn", "pre-build")
def t11(c):
    sf, lane = c.track.get("sf"), np.asarray((c.track.get("pit") or {}).get("lane") or [], float).reshape(-1, 3)
    if not sf or len(lane) < 2:
        return
    mid = (np.asarray(sf["l"], float) + np.asarray(sf["r"], float)) / 2
    d = np.linalg.norm(lane - mid, axis=1)
    k = int(d.argmin())
    if d[k] > 60 or k in (0, len(lane) - 1):
        return [_f(_r("T-11"), f"nearest pit lane point is {d[k]:.0f} m from S/F (point {k} of {len(lane)})", where=mid)]


@rule("T-12", "Pit lane ends far from the racing line", "warn", "pre-build")
def t12(c):
    P, _ = c.line()
    lane = np.asarray((c.track.get("pit") or {}).get("lane") or [], float).reshape(-1, 3)
    if len(P) < 10 or len(lane) < 2:
        return
    out = []
    for nm, q in (("entry", lane[0]), ("exit", lane[-1])):
        d = float(np.hypot(*(P - q)[:, [0, 2]].T).min())     # in plan, as its repair (extend_lane) measures it
        if d > 15:
            out.append(_f(_r("T-12"), f"pit {nm} is {d:.0f} m from the racing line", where=q, fix={"kind": "auto", "op": "extend_lane"}))
    return out


@rule("T-20", "The pit lane runs on the race track, not on pit road", "bad", "pre-build")
def t20(c):
    """The lane lies by the racing line where the pit boxes are, and the boxes stand far from it (Montreal imported with 1.0.17 - 1.0.20)."""
    P, _ = c.line()
    pit = c.track.get("pit") or {}
    lane = np.asarray(pit.get("lane") or [], float).reshape(-1, 3)
    st = np.asarray([s["p"] for s in pit.get("stalls") or [] if s.get("p")], float).reshape(-1, 3)
    if len(P) < 10 or len(lane) < 5 or len(st) < 2:
        return
    from scipy.spatial import cKDTree
    far, k = cKDTree(lane[:, [0, 2]]).query(st[:, [0, 2]])
    off = cKDTree(P[:, [0, 2]]).query(lane[k][:, [0, 2]])[0]
    if np.median(far) > 13 and np.median(off) < 7:
        return [_f(_r("T-20"), f"beside the pit boxes the lane is {np.median(off):.0f} m from the racing line and {np.median(far):.0f} m from the boxes. "
                               "Import the track again with this version, or move the lane onto pit road in the Pit road step", where=lane[k[len(k) // 2]])]


@rule("T-13", "Pit road too close to the racing line", "warn", "pre-build")
def t13(c):
    """Beside the stalls the pit lane needs 6 m to the racing line somewhere, else the build stops: "never gets clear of the racing surface"."""
    P, _ = c.line()
    pit = c.track.get("pit") or {}
    lane = np.asarray(pit.get("lane") or [], float).reshape(-1, 3)
    st = np.asarray([s["p"] for s in pit.get("stalls") or [] if s.get("p")], float).reshape(-1, 3)
    if len(P) < 10 or len(lane) < 5 or len(st) < 2:
        return
    from scipy.spatial import cKDTree
    k = cKDTree(lane[:, [0, 2]]).query(st[:, [0, 2]])[1]
    part = lane[k.min():k.max() + 1]
    # to the line itself, not only to its points
    a, b = P[:, [0, 2]], np.roll(P, -1, 0)[:, [0, 2]]
    v = b - a
    far = []
    for q in part[:, [0, 2]]:
        t = np.clip(((q - a) * v).sum(1) / np.maximum((v * v).sum(1), 1e-9), 0, 1)
        far.append(float(np.hypot(*(a + v * t[:, None] - q).T).min()))
    if len(far) and max(far) < 6.0:
        return [_f(_r("T-13"), f"beside the stalls the pit lane is at most {max(far):.1f} m from the racing line; Heat 5 needs 6 m or more", where=part[len(part) // 2],
                   fix={"kind": "manual", "label": "move the pit lane onto the pit road (Pit road step), or the racing line away from it"})]


@rule("T-14", "The track has lights", "info", "pre-build")
def t14(c):
    if c.settings.get("time_of_day") in ("night", "both"):
        return
    from . import lamps
    n = lamps.find(c.scene)[1]
    if n >= 4:
        return [_f(_r("T-14"), f"{n} lamps found: it can race at night too (Track details > Day or night)")]


@rule("D-13", "Grid larger than the stalls", "info", "pre-build")
def d13(c):
    g, st = c.track.get("grid") or [], (c.track.get("pit") or {}).get("stalls") or []
    if len(g) > len(st) >= 2:
        return [_f(_r("D-13"), f"{len(g)} grid slots, {len(st)} stalls")]


# ------------------------------------------------------------------ gates, races
@rule("L-04", "More than 32 corner-cut gates", "bad", "pre-build", blocks=True)
def l04(c):
    g = c.track.get("gates") or []
    if len(g) > 32:
        return [_f(_r("L-04"), f"{len(g)} gates; the game reads the first 32", fix={"kind": "auto", "op": "cap_gates"})]


@rule("L-06", "No corner-cut gates on a road course", "warn", "pre-build")
def l06(c):
    info = c.track.get("info") or {}
    if info.get("kind") == "road" and not (c.track.get("gates") or []) and len((c.track.get("line") or {}).get("points") or []) >= 10:
        return [_f(_r("L-06"), "players can cut every corner without a penalty", fix={"kind": "auto", "op": "auto_gates", "label": "place gates"})]


@rule("D-14", "No races set", "warn", "pre-build")
def d14(c):
    ev = c.track.get("events") or {}
    if not any(e and e.get("enabled", True) for e in ev.values()):
        return [_f(_r("D-14"), "no series has a race here yet (names, laps and stages for the game's menus)",
                   fix={"kind": "auto", "op": "fill_races", "label": "fill in races"})]


@rule("D-15", "Track details missing", "info", "pre-build")
def d15(c):
    info = c.track.get("info") or {}
    miss = [k for k in ("name", "city", "country") if not str(info.get(k) or "").strip()]
    if miss:
        return [_f(_r("D-15"), "not filled in: " + ", ".join(miss) + " (shown on the menu logo)")]


@rule("D-12", "Race laps out of range", "warn", "pre-build")
def d12(c):
    out = []
    for s, e in (c.track.get("events") or {}).items():
        if not e or not e.get("enabled", True):
            continue
        laps = e.get("laps") or 0
        cap = 500 if s == "Cup" else 300
        if laps <= 0 or laps > cap:
            out.append(_f(_r("D-12"), f"{s}: {laps} laps (1..{cap})", target=f"event:{s}"))
    return out


# ------------------------------------------------------------------ scene
@rule("X-04", "Collision with an unknown surface", "warn", "pre-build")
def x04(c):
    keys = set((c.track.get("surfaces") or {}).keys())
    bad = [n for n in c.scene["nodes"].values() if n.get("collision") and n["collision"] not in keys and not n.get("deleted")]
    if bad:
        return [_f(_r("X-04"), f"{len(bad)} objects use surfaces not in the surface list (left out of the physics), e.g. "
                   f"{bad[0]['name']} ({bad[0]['collision']})", target=bad[0]["id"], fix={"kind": "choice", "label": "pick a surface"})]


@rule("X-00", "Nothing will be drawn in game", "bad", "pre-build", blocks=True)
def x00(c):
    vis = [n for n in c.scene["nodes"].values() if n["kind"] == "mesh" and n.get("in_game") and not n.get("deleted")]
    if not vis:
        return [_f(_r("X-00"), "no object is marked 'in game'")]


NR2003_TEXTURES_FIXED = (1, 0, 5)          # the first version that reads every NR2003 texture format (importers/nr2003/mip.py)


def _ver(s):
    import re
    v = tuple(int(x) for x in re.findall(r"\d+", str(s or ""))[:3])
    return v + (0,) * (3 - len(v))


@rule("X-08", "NR2003 textures read by an older version", "warn", "pre-build")
def x08(c):
    """Up to 1.0.4 the reader took DXT3 textures for DXT5 (noisy fences, horizons, tree shadows) and uncompressed ones for DXT
    blocks (coloured noise). A project keeps the pictures it was imported with: read them again from the track's own files."""
    src = c.header.get("source") or {}
    if src.get("kind") != "nr2003" or (c.settings or {}).get("nr2003_textures"):
        return
    try:
        ver = (c.pr.source_doc("import") or {}).get("studio")
    except Exception:
        ver = None
    if not ver or _ver(ver) >= NR2003_TEXTURES_FIXED:
        return
    if not any((m.get("src") or {}).get("kind") == "mip" for m in c.scene["materials"].values()):
        return
    what = (f"imported with Track Studio {ver}, which misread some NR2003 textures (see-through parts such as fences came out "
            "noisy, uncompressed textures as coloured noise)")
    if os.path.isdir(src.get("path") or ""):
        return [_f(_r("X-08"), what, fix={"kind": "auto", "op": "reread_textures", "label": "read the textures again from the track"})]
    return [_f(_r("X-08"), what + f"; the track folder {src.get('path')} is gone", fix={"kind": "manual", "label": "import the track again"})]


NR2003_WALLS_FIXED = (1, 0, 11)            # the first version that lays the pictures of NR2003 walls the right way up


@rule("X-10", "NR2003 wall pictures upside down", "warn", "pre-build")
def x10(c):
    """Up to 1.0.10 the importer read the back of a wall like its front: every wall on the right of the track had its picture upside
    down, and where the wall's body goes to the right the two sides were swapped. Put right from the project's own meshes."""
    from . import repair as RP
    if (c.header.get("source") or {}).get("kind") != "nr2003" or (c.settings or {}).get("nr2003_walls"):
        return
    try:
        ver = (c.pr.source_doc("import") or {}).get("studio")
    except Exception:
        ver = None
    if not ver or _ver(ver) >= NR2003_WALLS_FIXED:
        return
    n = sum(1 for x in c.scene["nodes"].values() if not x.get("deleted") and RP.wall_side(x))
    if n:
        return [_f(_r("X-10"), f"imported with Track Studio {ver}, which laid the pictures of walls, fences and tree lines on the right of the "
                   "track upside down and mixed up the two sides of some", fix={"kind": "auto", "op": "turn_walls", "label": "turn the wall pictures the right way up"})]


@rule("X-07", "Source track folder gone", "bad", "pre-build", blocks=True)
def x07(c):
    src = c.header.get("source") or {}
    if src.get("kind") != "ac":
        return
    if any((m.get("src") or {}).get("kind") == "kn5" for m in c.scene["materials"].values()) and not os.path.isdir(src.get("path") or ""):
        return [_f(_r("X-07"), f"the AC build re-reads the source kn5 materials, and {src.get('path')} is gone",
                   fix={"kind": "manual", "label": "point the project at the track folder"})]


from . import compare  # noqa: E402,F401  (registers the comparison rules, stage "compare")
from . import portrules  # noqa: E402,F401  (P-xx: the lessons of the Road America / Sebring / Spa / Nordschleife ports)
from . import h5rules  # noqa: E402,F401  (H-xx: Heat 5's own checks; switches off the NASCAR 26-only rules)
