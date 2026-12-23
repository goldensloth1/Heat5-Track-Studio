"""AI tuning (the AI step): what the user sets -> what the build writes.

settings.ai = {speed, corner, wall_gap, smooth, aggression, grip} (all optional; 1.0 / 0 = Heat 5 as the base track has it).

Where each one goes:
- speed, corner     -> the ghost speeds in the bundle (gamedata.py): the AI's target speed everywhere / in the slow parts of the lap.
                       Works with every loader.
- wall_gap, smooth  -> the racing line in the bundle (gamedata.py): the line kept that many metres further from walls and track edges,
                       and its wobbles smoothed out. Works with every loader.
- aggression, grip  -> slot.txt "ai.<field> = value" lines (Heat 5's per-track AI object, D2DConvertedDataWarehouse.AI, applied for this
                       track's races by a loader with TrackAI: MGIProviderManager.adjust_ai_settings postfix). Older loaders ignore them.
    aggression a:  pass_hys_min / pass_hys_max / a  (seconds an AI waits before it commits to a new passing lane: the road-course bases
                   use 3-5 s, the ovals 0.2-0.3 s - why ported road courses feel timid), pointless_pass_dist / a (how much faster it
                   must be before a pass is worth trying), and from a >= 1.5 enable_threewide_nothrottle = 0 (they stop lifting when
                   three wide). Values from the base track's own AI (studio/data/h5_ai_base.json, tools/make_ai_base.py).
    grip g:        magic_grip x g (extra grip only the AI gets: lets it hold the ghost speed in corners).
"""
import json
import os
import re

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "h5_ai_base.json")
DEFAULTS = dict(speed=1.0, corner=1.0, wall_gap=0.0, smooth=0.0, aggression=1.0, grip=1.0)
LIMITS = dict(speed=(0.80, 1.20), corner=(0.85, 1.20), wall_gap=(0.0, 4.0), smooth=(0.0, 1.0), aggression=(0.5, 4.0), grip=(0.85, 1.30))
PRESETS = {
    "stock": dict(DEFAULTS),
    "clean": dict(speed=1.0, corner=1.0, wall_gap=1.0, smooth=0.4, aggression=0.75, grip=1.05),
    "racy": dict(speed=1.02, corner=1.03, wall_gap=0.5, smooth=0.3, aggression=2.0, grip=1.05),
    "wild": dict(speed=1.04, corner=1.05, wall_gap=0.3, smooth=0.2, aggression=3.5, grip=1.08),
}


def settings(d):
    """The project's AI tuning, clamped, with the old 'AI pace factor' folded into speed."""
    st = (d.get("settings") or {})
    a = dict(DEFAULTS)
    for k, v in (st.get("ai") or {}).items():
        if k in a and v is not None:
            try:
                lo, hi = LIMITS[k]
                a[k] = min(max(float(v), lo), hi)
            except (TypeError, ValueError):
                pass
    return a


def base_values(did):
    try:
        tab = json.load(open(DATA))
    except OSError:
        tab = {}
    return dict(tab.get("_default") or {}, **(tab.get(did) or {}))


def slot_lines(d, did):
    """-> [(field, value)] for slot.txt; empty when aggression and grip are left alone."""
    a = settings(d)
    b = base_values(did)
    out = []
    agg = a["aggression"]
    if abs(agg - 1.0) > 1e-3:
        lo = float(b.get("pass_hys_min") or 5.0)
        hi = float(b.get("pass_hys_max") or 13.0)
        out.append(("pass_hys_min", round(max(0.1, lo / agg), 3)))
        out.append(("pass_hys_max", round(max(0.15, hi / agg), 3)))
        out.append(("pointless_pass_dist", round(max(0.5, float(b.get("pointless_pass_dist") or 2.0) / agg), 3)))
        if agg >= 1.5 and b.get("enable_threewide_nothrottle"):
            out.append(("enable_threewide_nothrottle", 0))
    if abs(a["grip"] - 1.0) > 1e-3:
        out.append(("magic_grip", round(float(b.get("magic_grip") or 1.0) * a["grip"], 3)))
    return out


def loader_has_trackai(dll):
    """Does this H5TrackLoader.dll apply slot.txt ai.* lines? (its TrackAI log text is in the user-string heap)"""
    try:
        data = open(dll, "rb").read()
    except OSError:
        return False
    return "track ai: ".encode("utf-16-le") in data


def describe(d, did):
    """Plain words for the AI step: what the current tuning does on this base track."""
    a, b = settings(d), base_values(did)
    lines = slot_lines(d, did)
    return dict(settings=a, base=dict(pass_hys=[b.get("pass_hys_min"), b.get("pass_hys_max")], magic_grip=b.get("magic_grip"),
                                      threewide_lift=bool(b.get("enable_threewide_nothrottle"))),
                slot=[f"ai.{k} = {v}" for k, v in lines])


_NAME = re.compile(r"^[a-z_]+$")


def check_lines(lines):
    for k, _ in lines:
        assert _NAME.match(k), k
