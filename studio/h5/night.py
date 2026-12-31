"""Night races (Track details > Day or night): settings.time_of_day = "day" (default), "night" or "both".

What Heat 5 does at night (read from the game, 2026-12-24): an event stage with hour 1 is night: the sky's sun goes off, the scene's
night objects come on: one directional light with shadows and four without, which light only the objects on layer 27 (the track
surface and what stands beside it); everything else keeps the sky's own light. All its night races use the same skies: twilight,
night, night. Only 13 ovals have those lights, so H5TrackStudio.TrackAI.dll puts the same five in on any track whose slot.txt says
night_lights = 1 (and makes the lamps glow), instead of the base track's.

"both" = one zip, one bundle, two tracks in the game: <id>_ui (day) and <id>night_ui (the same with night hours)."""
import os
import re
import shutil

import numpy as np

DAY = ("12 13 14 14.5 15", "0 1 0 0 1")
NIGHT = ("17 18 1 1 1", "0 2 3 6 5")                      # practice and qualifying in the evening, then as Heat 5's own night races
LAYER = 27                                               # what the night lights light
NEAR = 45.0                                              # m from the track or pit road
SUFFIX = "Night"
GLOW = "~lamp"                                           # end of the material names the plugin makes glow at night


def mode(d):
    m = (d.get("settings") or {}).get("time_of_day")
    return m if m in ("night", "both") else "day"


def wanted(d):
    return mode(d) != "day"


def slot_lines(night):
    h, s = NIGHT if night else DAY
    out = ["# practice, qualifying, stage 1, 2, 3", f"hours = {h}", f"skies = {s}"]
    if night:
        out += ["# night race: hour 1 is night in Heat 5. Its floodlights are put in by H5TrackLoader\\plugins\\H5TrackStudio.TrackAI.dll",
                "night_lights = 1"]
    return out


def lit(pos, tree):
    """Do the track's lights reach this mesh? (most of it stands beside the track; tree = the track's points in x / z)"""
    p = np.asarray(pos)[:, [0, 2]]
    if not len(p):
        return False
    p = p[:: max(1, len(p) // 4000)]
    return float(np.median(tree.query(p)[0])) <= NEAR


def second(ui_dir, d, length_mi, log=print):
    """The night copy of a day track's folder -> its path. The bundle stays the day track's: nothing is stored twice."""
    from . import series as SER, ui
    head, base = os.path.split(os.path.normpath(ui_dir))
    dst = os.path.join(head, base[:-3] + SUFFIX.lower() + "_ui")
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(ui_dir, dst)
    p = os.path.join(dst, "slot.txt")
    out, tid, name, loc = [], "", "", ""
    for l in open(p, encoding="utf-8").read().splitlines():
        m = re.match(r"(id|name|full_name|location|event\.\w+|hours|skies|night_lights|menu_fit)\s*=\s*(.*)", l)
        if not m:
            if not l.startswith(("# practice, qual", "# night race")):
                out.append(l)
            continue
        k, v = m.groups()
        if k == "id":
            v = tid = v + SUFFIX
        elif k == "location":
            loc = v
        elif k in ("hours", "skies", "night_lights", "menu_fit"):
            continue
        else:
            v = f"{v} (lights)" if v.lower().rstrip(" )").endswith("night") else f"{v} {SUFFIX}"
            name = v if k == "name" else name
        out.append(f"{k} = {v}")
    out += ui.fit_line(name) + slot_lines(True)
    open(p, "w", encoding="utf-8").write("\n".join(out) + "\n")
    SER.write_series_txt(dst, d, tid, length_mi)
    if not (((d.get("settings") or {}).get("logos") or {}).get("track") or {}).get("image"):
        ui.logo(os.path.join(dst, "logo.png"), name.upper()[:28], (loc or "NASCAR HEAT 5 TRACK STUDIO").upper()[:40])
    log(f"  night version: a second track, {name} ({tid}), from the same bundle")
    return dst
