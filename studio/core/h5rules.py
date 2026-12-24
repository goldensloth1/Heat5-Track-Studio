"""Heat 5 checks (H-xx), and the NASCAR 26-only rules switched off.

Off (NASCAR 26 only): the lap recorder buffer (L-03: Heat 5 stores long laps faster, H-05 says so), corner-cut gates (L-04, L-06,
P-30: Heat 5 has none), full-field stalls (L-05) and the grid (C-08, D-13: Heat 5 uses the base track's grid and fills the stalls
up to the base's count), the green-flag zone (P-01..P-05: NASCAR 26's rolling start), the N26 car grip / lap target / your-laps
line (P-10..P-12), sun / time zone / race times (P-20..P-23: Heat 5 lights the race as the base track does), the pit-limit
line (P-41) and NASCAR 26 art (P-51). Races (D-14) are a note: the build gives every series a race named after the track.
"""
import os

import numpy as np

from .validate import RULES, _f, rule

OFF = {"L-03", "L-04", "L-05", "L-06", "C-08", "D-13", "P-01", "P-02", "P-03", "P-04", "P-05", "P-10", "P-11", "P-12",
       "P-20", "P-21", "P-22", "P-23", "P-30", "P-41", "P-51"}
RULES[:] = [r for r in RULES if r["id"] not in OFF]
for r in RULES:
    if r["id"] == "D-14":
        r["severity"], r["blocks"] = "info", False
        r["title"] = "No races set yet"
    if r["id"] == "T-11":             # Heat 5 takes pits away from the S/F line (H-04 says how they are built)
        r["severity"] = "info"

R = {}


def _reg(rid, title, sev, stage="pre-build", blocks=False):
    def deco(fn):
        R[rid] = {"id": rid, "title": title, "severity": sev, "blocks": blocks}
        return rule(rid, title, sev, stage, blocks)(fn)
    return deco


def project_dict(c):
    """The v1-shaped dict studio/h5/donors.py scores (what flatten.py hands the build)."""
    t = c.track
    return {"info": t.get("info") or {}, "line": t.get("line") or {}, "pit": t.get("pit") or {}, "sf": t.get("sf"),
            "events": t.get("events") or {}, "settings": c.settings, "name": c.header.get("name")}


def base_fit(c):
    if "h5_fit" not in c._c:
        from ..h5 import donors as DN
        d = project_dict(c)
        fit = DN.pick(d)
        did = None
        try:
            did = DN.resolve(d)
        except Exception:
            pass
        c._c["h5_fit"] = (fit, did)
    return c._c["h5_fit"]


@_reg("H-01", "NASCAR Heat 5 not found", "bad", blocks=True)
def h01(c):
    from .. import paths
    g = paths.get("h5_game_dir")
    if not g or not os.path.isfile(os.path.join(g, "NASCARHeat5.exe")):
        return [_f(R["H-01"], "the build copies a stock Heat 5 track (read only) and Heat 5 was not found on this PC: pick its folder with "
                              "'Choose the Heat 5 folder…' (Build step or home page), or install it from Steam and open the studio again")]


@_reg("H-02", "Base track", "bad", blocks=True)
def h02(c):
    from ..h5 import donors as DN
    if not DN.catalog():
        return [_f(R["H-02"], "the list of Heat 5 base tracks is missing (studio/data/h5_tracks.json)")]
    bad = DN.choice_problem(project_dict(c))
    if bad and bad["stop"]:
        return [_f(R["H-02"], bad["text"], title="Base track of the wrong kind",
                   fix={"kind": "auto", "op": "auto_base", "label": "let the studio pick the base track"})]
    fit, did = base_fit(c)
    if not did:
        return [_f(R["H-02"], "no Heat 5 track fits as a base: give the track a racing line first")]
    chosen = (c.settings or {}).get("h5_donor_choice") and not bad
    known, why = True, None
    try:
        from .. import h5build as B
        did, why, known = B.base_for_page(c.pr, project_dict(c))
    except Exception:
        pass
    t = DN.entry(did)
    if not known:
        why = next((", ".join(x.get("why") or []) for x in fit["ranked"] if x["id"] == did), "")
        return [_f(R["H-02"], f"built inside Heat 5's {t['display']} (best fit{': ' + why if why else ''}; checked against this track's "
                              "collision size when the Build step opens)", severity="info", title="Base track")]
    return [_f(R["H-02"], f"built inside Heat 5's {t['display']}" + (" (your choice)" if chosen else f" ({why})"),
               severity="info", title="Base track")]


@_reg("H-03", "Fewer pit stalls than the base track", "info")
def h03(c):
    fit, did = base_fit(c)
    if not did:
        return
    from ..h5 import donors as DN
    need = DN.entry(did).get("stalls") or 40
    have = len((c.track.get("pit") or {}).get("stalls") or [])
    lane = len((c.track.get("pit") or {}).get("lane") or [])
    if have < need and lane > 4:
        return [_f(R["H-03"], f"{have} stalls, {DN.entry(did)['display']} has {need}: the build adds the rest along the pit lane",
                   fix={"kind": "auto", "op": "lay_out_stalls", "label": f"lay out {need} now", "count": need})]


def _seg_cross(p, q, a, b):
    r = (q[0] - p[0], q[2] - p[2])
    s = (b[0] - a[0], b[2] - a[2])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return False
    t = ((a[0] - p[0]) * s[1] - (a[2] - p[2]) * s[0]) / den
    u = ((a[0] - p[0]) * r[1] - (a[2] - p[2]) * r[0]) / den
    return 0 <= t <= 1 and 0 <= u <= 1


@_reg("H-04", "Start/finish line doesn't reach the pit lane", "info")
def h04(c):
    sf = c.track.get("sf") or {}
    lane = (c.track.get("pit") or {}).get("lane") or []
    if not sf.get("l") or len(lane) < 5:
        return
    if not any(_seg_cross(sf["l"], sf["r"], lane[i], lane[i + 1]) for i in range(len(lane) - 1)):
        # physimpl (FUN_180016b00 / FUN_180015d60): a pit lane the S/F line crosses restarts its lap position there; one it does not
        # cross is checked as a whole, so it has to lie inside one lap (Heat 5's Bristol: its second pit road)
        return [_f(R["H-04"], "the build runs the start/finish line on across the pit lane where pit road passes it. Pits outside the "
                              "track or away from the line (pit road never passes the line) are built as a pit lane inside one lap: "
                              "entry after the line, exit before it, the line left where it is. The build log says so, and warns when "
                              "pit road is on the other side of the track than Heat 5's AI drivers expect")]


@_reg("H-05", "Long lap", "info")
def h05(c):
    P, L = c.line()
    v = np.asarray(L.get("speed") or [], float)
    if len(P) < 10:
        return
    seg = np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1)
    out = []
    if seg.sum() / 3.0 > 1800:
        out.append(_f(R["H-05"], f"a {seg.sum() / 1000:.2f} km lap is too long for the game's 3 m line spacing: the build spaces the AI "
                                 f"points {np.ceil(seg.sum() / 1800 / 0.05) * 0.05:.2f} m apart instead (nothing to do)"))
    if len(v) == len(P):
        lap = float((seg / np.maximum(v, 0.1)).sum())
        if lap > 180:
            out.append(_f(R["H-05"], f"a {lap:.0f} s lap is longer than the game's replay buffer: the build stores the line faster and "
                                     "keeps the real AI lap time (nothing to do)"))
    return out


@_reg("H-06", "Finished tracks folder", "info")
def h06(c):
    from .. import paths
    from ..h5 import modfolder as MF
    out = paths.output_dir()
    if MF.is_mods_folder(out):
        return [_f(R["H-06"], "the finished-tracks folder is Heat 5's Mods folder: pick another one (the Heat 5 Mod Manager adds the zip "
                              "to Mods itself)", severity="bad")]
    if paths.in_game(out):
        return [_f(R["H-06"], "the finished-tracks folder is inside the Heat 5 game folder. A track doesn't get into the game that way: the studio "
                              "only makes a zip, and the Heat 5 Mod Manager with H5 Core adds it. Pick a folder outside the game", severity="warn")]
    return [_f(R["H-06"], f"the mod zip goes to {out} (add it in the Heat 5 Mod Manager: Mods Folder... > Add zip)", severity="info")]
