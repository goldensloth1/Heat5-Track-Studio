"""Menu art + slot.txt for H5 Core's track loader (track format 1) -> <project>/build/h5/ui/.

hudmap.png (256) + hudmap.txt (world -> map matrix) and outline.png (512) from the centre line (heat5-lagunaseca ls_ui.py), logo.png /
event_logo.png as plain original lettering (1024 x 256), slot.txt with the base's scene and the donor list (the base first, then
same-kind tracks with races in every series: the loader takes the first that has a race in a series).
Project series -> Heat 5 leagues: Cup -> Cup, O'Reilly (Xfinity) -> Xfinity17, Truck -> Truck17; ARCA has no Heat 5 series.
"""
import json
import math
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import dirt as DIRT, donors as DN, night as NIGHT, series as SER

LEAGUE = {"Cup": "Cup", "OReilly": "Xfinity17", "Truck": "Truck17", "Dirt": "Dirt"}    # race id prefixes (Dirt: Dirt_<track>-Race1)
SRC_NAME = {"nr2003": "an NR2003", "ac": "an Assetto Corsa", "n21": "a NASCAR 21: Ignition"}


def track_id(pr):
    """Unique in-game id + bundle name: letters / digits only, never a stock name (catalog STOCK) or a base's resource id."""
    from .catalog import STOCK, RESOURCE_ID
    # the id is pinned at the first build (build/track_id.txt): renaming the track later must not turn it into a second track in the game
    pin = os.path.join(pr.folder, "build", "track_id.txt")
    pinned = open(pin, encoding="utf-8").read().strip() if os.path.exists(pin) else ""
    short = pr.d["info"].get("short") or pr.d["name"] or pr.id
    if short.count("(") != short.count(")"):
        short = short.split("(")[0].strip() or short
    base = re.sub(r"[^A-Za-z0-9]", "", short.title()) or "Track"
    tid = (pr.d.get("settings") or {}).get("h5_id") or (pinned if re.fullmatch(r"[A-Za-z0-9]{2,24}", pinned) else "") or ("TS" + base)[:24]
    taken = {s.lower() for s in STOCK} | {v.lower() for v in RESOURCE_ID.values()}
    if tid.lower() in taken:
        tid = "TS" + tid
    if not pinned:
        os.makedirs(os.path.dirname(pin), exist_ok=True)
        open(pin, "w", encoding="utf-8").write(tid + chr(10))
    return tid, tid.lower() + ".sab"


def font(sz):
    for name in ("arialbd.ttf", "Arial Bold.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, sz)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_line(name):
    """slot.txt's menu_fit for a name too long for the button of the picked track in the track list (the plugin measures it in the game and makes
    it smaller there): about 320 units fit, "North Wilkesboro 2023" is 370."""
    w = sum(5 if c in "il.,'|I" else 7 if c in " jtfr-()" else 21 if c in "mwMW" else 18.5 if c.isupper() or c.isdigit() else 17 for c in name)
    return ["menu_fit = 1"] if 1.25 * w > 305 else []


def logo(path, top, bottom):
    W, H = 1024, 256
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    sz = 118
    while sz > 40 and dr.textlength(top, font=font(sz)) > W - 60:
        sz -= 4
    f1, f2 = font(sz), font(44)
    tw = dr.textlength(top, font=f1)
    x0 = (W - tw) / 2
    dr.text((x0 + 4, 24 + 4), top, font=f1, fill=(0, 0, 0, 200))
    dr.text((x0, 24), top, font=f1, fill=(255, 255, 255, 255))
    y = 158
    dr.polygon([(x0 - 10, y), (x0 + tw + 10, y), (x0 + tw - 10, y + 12), (x0 - 30, y + 12)], fill=(214, 40, 40, 255))
    bw = dr.textlength(bottom, font=f2)
    dr.text(((W - bw) / 2 + 2, 184 + 2), bottom, font=f2, fill=(0, 0, 0, 200))
    dr.text(((W - bw) / 2, 184), bottom, font=f2, fill=(235, 235, 235, 255))
    im.save(path)


SHARE = {"Cup": 1.0, "OReilly": 0.6, "Truck": 0.5, "Dirt": 0.5}


def default_event(key, short, kind, length_mi):
    """A race for a series the editor left empty (the same rule as the Track details page): Cup 220 mi on road courses, 250 on short
    tracks, 300 on ovals, 500 on superspeedways; Xfinity 60 %, Truck / Dirt 50 %; stages end at 25 % / 50 %. Without one the loader
    would show the base track's own race name (a "Mid-Ohio" race at Laguna Seca)."""
    cup = {"road": 220, "short": 250, "superspeedway": 500}.get(kind, 300)
    miles = cup * SHARE.get(key, 0.5)
    laps = min(500 if key == "Cup" else 300, max(10, int(round(miles / max(length_mi, 0.1)))))     # Martinsville / Bristol: 500
    shown = int(round(miles / 25.0) * 25) or int(round(miles))
    return dict(enabled=True, name=f"{short} {shown}", laps=laps, stages=[max(1, round(laps * 0.25)), max(2, round(laps * 0.5))])


def stages_of(ev):
    laps = int(ev.get("laps") or 100)
    st = sorted({int(x) for x in (ev.get("stages") or []) if 0 < int(x) < laps})
    if len(st) < 2:
        st = [max(1, round(laps * 0.25)), max(2, round(laps * 0.5))]
    return laps, st[:2]


def build(pr, did, gp, out_dir, version, log=print):
    out = os.path.join(out_dir, "ui")
    os.makedirs(out, exist_ok=True)
    Z = np.array(gp["center"], np.float64)
    n = len(Z) // 2
    mid = (Z[0::2][:n] + Z[1::2][:n]) / 2
    sf = (np.array(gp["sf"][0]) + np.array(gp["sf"][1])) / 2
    c = mid[:, [0, 2]].mean(0)
    dvec = sf[[0, 2]] - c
    th = math.atan2(dvec[0], dvec[1])
    ux, uz = -math.cos(th), math.sin(th)
    vx, vz = math.sin(th), math.cos(th)
    U = mid[:, 0] * ux + mid[:, 2] * uz
    V = mid[:, 0] * vx + mid[:, 2] * vz
    span = max(U.max() - U.min(), V.max() - V.min())
    s = 0.90 / span
    cu, cv = (U.max() + U.min()) / 2, (V.max() + V.min()) / 2
    a, c_, e = s * ux, s * uz, 0.5 - s * cu
    b, d, f = s * vx, s * vz, 0.5 - s * cv
    open(os.path.join(out, "hudmap.txt"), "w").write(" ".join(f"{x:.8f}" for x in (a, b, c_, d, e, f)))

    def outline(size, width, tick=None):
        ss = 4
        im = Image.new("RGBA", (size * ss, size * ss), (255, 255, 255, 0))
        dr = ImageDraw.Draw(im)
        u = (a * mid[:, 0] + c_ * mid[:, 2] + e) * size * ss
        v = (b * mid[:, 0] + d * mid[:, 2] + f) * size * ss
        pts = list(zip(u.tolist(), v.tolist()))
        pts.append(pts[0])
        dr.line(pts, fill=(255, 255, 255, 255), width=width * ss, joint="curve")
        if tick:
            i = int(np.argmin(np.linalg.norm((mid - sf)[:, [0, 2]], axis=1)))
            dr.line([(u[i], v[i] - tick * ss), (u[i], v[i] + tick * ss)], fill=(0, 0, 0, 255), width=2 * ss)
        return im.resize((size, size), Image.LANCZOS)

    outline(256, 3, tick=5).save(os.path.join(out, "hudmap.png"))
    outline(512, 16).save(os.path.join(out, "outline.png"))
    info = pr.d["info"]
    name = info.get("short") or info.get("name") or pr.d["name"]
    if name.count("(") != name.count(")"):          # projects imported before 2026-11-30: "Bathurst (Mount"
        name = name.split("(")[0].strip() or name.replace("(", "")
    name, full = (re.sub("[®™©℠]", "", x).strip() for x in (name, info.get("name") or name))      # not in every game font
    loc = ", ".join(x for x in (info.get("city"), info.get("state") or info.get("country")) if x)
    logo(os.path.join(out, "logo.png"), name.upper()[:28], (loc or "NASCAR HEAT 5 TRACK STUDIO").upper()[:40])
    evs = pr.d.get("events") or {}
    ev_main = evs.get("Cup") or {}
    if gp.get("dirt"):
        ev_main = evs.get("Dirt") if (evs.get("Dirt") or {}).get("name") else DIRT.event(name, gp["lap_m"] / 1609.344)
    logo(os.path.join(out, "event_logo.png"), (ev_main.get("name") or full).upper()[:28], name.upper()[:40])
    tid, bundle = track_id(pr)
    fx = DN.get(did)
    length_mi = gp["lap_m"] / 1609.344
    src = pr.d.get("source") or {}
    mode = SER.mode_of(pr.d)
    extra = SER.wanted(pr.d)
    # a dirt track's race is copied from the dirt track its tables come from, the Trucks' from Eldora, Cup's and Xfinity's from the asphalt
    # base (they have no dirt race to copy). The loader files the track after whichever comes first: the plugin says it is dirt
    dirt = gp.get("dirt")
    donors = DN.slot_donors(did, every=mode == "every" or bool(dirt))
    if dirt:
        donors = [dirt["table"]] + [x for x in [DIRT.TRUCK[0]] + donors if x != dirt["table"]]
    lines = [f"# Add-on track (H5 Core mod), made with Heat 5 Track Studio from {SRC_NAME.get(src.get('kind'), 'a')} track",
             f"# ({os.path.basename(str(src.get('path') or '').rstrip('/' + chr(92)))}). Built inside Heat 5's {fx['display']} bundle (scene and physics / AI tables from it); no game file is changed.",
             f"id = {tid}", f"bundle = {bundle}", f"scene = {fx['scene']}", "donor = " + ", ".join(donors),
             f"name = {name}", f"full_name = {full}", f"location = {loc}", f"length = {length_mi:.3f}",
             "attendance_min = 20000", "attendance_max = 45000", f"version = {version}",
             f"source_game = {'NASCAR Racing 2003' if src.get('kind') == 'nr2003' else 'Assetto Corsa' if src.get('kind') == 'ac' else 'NASCAR 21: Ignition' if src.get('kind') == 'n21' else src.get('kind', '')}",
             "made_with = Heat 5 Track Studio"]
    lines += fit_line(name)
    if (pr.d.get("settings") or {}).get("h5_multilevel"):
        lines.append("multilevel = 1")
    try:
        cj = json.load(open(os.path.join(out_dir, "collision.json")))
    except (OSError, ValueError):
        cj = {}
    lv = cj.get("levels")
    if cj.get("ground_top"):
        lines += ["# more climb than Heat 5 looks for the ground in (y -100..100): the TrackAI plugin looks from this height down", f"ground_top = {cj['ground_top']:g}"]
    if lv:
        lines += ["# where the lap crosses over itself (x, z, radius): the TrackAI plugin answers with the road the car is on",
                  "two_level = " + "; ".join(f"{x:g} {z:g} {r:g}" for x, z, r in lv)]
    # every store the loader can add it to: Cup / Xfinity / Truck always (their series mods ride on them), Dirt with dirt_data
    lines.append("series = Dirt, Cup, Xfinity17, Truck17" if dirt else "series = " + mode + " (Cup, Xfinity17, Truck17" + (", Dirt" if "dirt" in extra else "") + ("; Late Model list" if "latemodel" in extra else "") + ")")
    if "dirt" in extra:
        lines.append(f"dirt_data = {dirt['table'] if dirt else SER.dirt_data(length_mi)}")
    for key, lg in LEAGUE.items():
        if key == "Dirt" and "dirt" not in extra:
            continue
        ev = evs.get("Dirt" if dirt else key)            # every series runs the Dirt race's length: the page shows that one
        if not ev or not ev.get("name") or not ev.get("laps"):
            ev = DIRT.event(name, length_mi) if dirt else default_event(key, name, info.get("kind") or "road", length_mi)
        laps, st = stages_of(ev)
        lines += [f"event.{lg} = {ev.get('name') or full}", f"laps.{lg} = {laps}", f"stages.{lg} = {st[0]} {st[1]} 0"]
    fm = int((gp.get("checks") or {}).get("field_max") or 0)
    if fm:
        lines += ["# as many cars as the pit lane and the start have room for (H5 Core's own setting)", f"max_cars = {fm}"]
    gs = float((gp.get("checks") or {}).get("gear_scale") or 1.0)
    gs = float((pr.d.get("settings") or {}).get("gear_scale") or gs)          # the user's own (Track details > Gearing)
    if abs(gs - 1.0) > 1e-4 and not dirt:           # the Dirt series brings its own setups
        # not H5 Core's rear_end.<series>: that reaches the AI cars only, the player kept the base's final drive (1.0.6 - 1.0.18)
        lines += ["# gearing for this track's top speed: the base track's final drive times this, for the player's car and the AI; applied by",
                  "# H5TrackLoader\\plugins\\H5TrackStudio.TrackAI.dll, for this track only (a setup you saved yourself stays as it is)",
                  f"setup.gear_scale = {gs:.4f}"]
    ck = gp.get("checks") or {}
    if ck.get("base_lap_m") and ck.get("base_cup_lap") and ck.get("cup_lap") and not 0.8 <= ck["base_lap_m"] / gp["lap_m"] <= 1.25:
        lines += ["# this lap against the base track's: laps on a tank and on a set of tires, and the lap time the speed rating (Auto",
                  "# difficulty) is measured against, come from the base's data and are per lap",
                  "# (H5 Core has no setting for these: applied by H5TrackLoader\\plugins\\H5TrackStudio.TrackAI.dll, for this track only)",
                  f"laps.scale = {laps_scale(pr.d, gp):.4f}"] + laps_recorded(pr.d) + [f"laptime.scale = {ck['cup_lap'] / ck['base_cup_lap']:.4f}"]
    if dirt:
        lines += ["# dirt for Cup, Xfinity and the Trucks as well (H5 Core has no setting for it: the same plugin, for this track only)", "dirt_track = 1"]
        if dirt["table"] != DIRT.TRUCK[0]:                     # the lap time the speed rating goes by is a late model's in this table
            lines.append(f"laptime.stock = {DIRT.TRUCK[2]:.4f}")
    from . import aitune
    ai = aitune.slot_lines(pr.d, did)
    if dirt and ai:                                                  # made for the asphalt base's own values
        log("  Passing / AI grip (AI step) are not used on dirt tracks")
        ai = []
    if ai:
        lines.append("# AI step (passing / AI grip): Heat 5's per-track AI values for this track's races, applied by H5TrackLoader\\plugins\\H5TrackStudio.TrackAI.dll (H5 Core has no setting for them)")
        lines += [f"ai.{k} = {v}" for k, v in ai]
    if not dirt:
        pl = aitune.pit_lines(ck, did)
        lines.append("# the lanes the AI uses on pit road (the base's own numbers are made for the base's pit road); applied by the same plugin")
        lines += [f"ai.{k} = {v}" for k, v in pl]
        if ck.get("pit_ai_other_side"):
            lines += ["# the stalls are on the other side of pit road than on the base: the crew works mirrored (1) or not (0); same plugin",
                      f"pit_mirror = {0 if aitune.base_values(did).get('pit_side', 1) < 0 else 1}"]
        log("  pit road: two lanes beside the stalls for the AI" + (", and it looks for pit road on the side this track has it" if len(pl) > len(aitune.PIT_LANES) else ""))
    if ck.get("pit_box_off"):
        lines += ["# pit boxes the mod leaves out: these would stand on a car, on the road or in a building (x z of each); same plugin",
                  "pit_box_off = " + "; ".join(f"{x:.2f} {z:.2f}" for x, z in ck["pit_box_off"])]
    if ck.get("line_lost_m"):
        lines += ["# the pit road leaves out a corner where the track turns back: AI cars out of the pits look for the racing line again (they",
                  "# turned round and drove back to that corner); applied by the same plugin", "line_search = 1"]
    lines += [f"diag_root = {fx['root']}", "diag_prefix = TS_"] + NIGHT.slot_lines(NIGHT.mode(pr.d) == "night")
    open(os.path.join(out, "slot.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    SER.write_series_txt(out, pr.d, tid, length_mi)
    log(f"  slot.txt: id {tid}, bundle {bundle}, scene {fx['scene']}, donors {', '.join(donors)}; series {mode}"
        f"{' + ' + ', '.join(sorted(extra)) if extra else ''}{'; ' + ', '.join(f'ai.{k} {v}' for k, v in ai) if ai else ''}")
    return dict(id=tid, bundle=bundle, ui=out, length_mi=length_mi)


def laps_scale(d, gp):
    """The base's laps on a tank and on a set of tires times this = the track's own: by distance, or settings.laps_scale. By distance
    a 25 km lap gets 2.7 laps from a tank (Nordschleife) and the AI stopped on 3 laps of 4: one lap in hand is a third of the tank."""
    return float((d.get("settings") or {}).get("laps_scale") or gp["checks"]["base_lap_m"] / gp["lap_m"])


def laps_recorded(d):
    """laps.recorded for slot.txt: the base's *recorded* laps times this (settings.laps_recorded); without it they go with laps.scale.
    The player's car really burns by recorded / desired, the AI's by the tank / desired: when the desired laps are set apart from the
    distance, the recorded ones have to be this track's own, or the player's tank runs dry long before the pit plan says."""
    v = (d.get("settings") or {}).get("laps_recorded")
    return [f"laps.recorded = {float(v):.4f}"] if v else []


def own_art(pr, ui_dir, log=print):
    """The user's own pictures (Track details > Logos and menu picture) over the drawn ones: track logo -> logo.png, race logo ->
    event_logo.png (each fitted into the drawn one's size, see-through padding), menu picture -> track_image.png + loading.png
    (cropped to fill)."""
    st = pr.d.get("settings") or {}
    lg = st.get("logos") or {}
    done = []

    def fit(src, dst, cover=False, size=None):
        if not src or not os.path.isfile(src):
            return False
        im = Image.open(src).convert("RGBA")
        if size is None:
            size = Image.open(dst).size if os.path.isfile(dst) else (1024, 256)
        W, H = size
        k = (max if cover else min)(W / im.width, H / im.height)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
        out = Image.new("RGBA", (W, H), (0, 0, 0, 0 if not cover else 255))
        out.paste(im, ((W - im.width) // 2, (H - im.height) // 2), im)
        out.save(dst, optimize=True)
        return True

    if fit((lg.get("track") or {}).get("image"), os.path.join(ui_dir, "logo.png")):
        done.append("track logo")
    if fit(((lg.get("events") or {}).get("Cup") or {}).get("image"), os.path.join(ui_dir, "event_logo.png")):
        done.append("race logo")
    mp = st.get("menu_picture")
    if mp and os.path.isfile(mp):
        fit(mp, os.path.join(ui_dir, "track_image.png"), cover=True, size=(1600, 776))
        done.append("menu picture")
    lp = st.get("loading_picture") or mp          # its own loading screen (Name & pictures step), else the menu picture
    if lp and os.path.isfile(lp):
        fit(lp, os.path.join(ui_dir, "loading.png"), cover=True, size=(1920, 934))
        done.append("loading screen")
    if done:
        log("  your own pictures: " + ", ".join(done))
    return done
