"""The user's installed series mods, and what a new track needs to show up in each (worked out 2026-11-27 from how the
H5 Core track loader and the Late Model mod behave):

- Every series mod rides on one of Heat 5's four league stores, and the loader adds a slot.txt track to a store when a listed donor
  has a race there: Cup store = Cup 2020 / 2022, NASCAR '14 (cup13), Sprint Cup 2008 (cot08), COT 2010 / 2012, GN 1957, Cup 2026;
  Xfinity store = Xfinity, O'Reilly 2026 (xf26), ARCA (ar26), IndyCar; Truck store = Truck, Truck 2026 (tr26); Dirt store = the
  Dirt series and Midget (WoO module) - only with the loader's dirt_series = 1 (settings.txt), using slot.txt dirt_data.
  The 2022 season reads the same stores (N22Leagues makes Xfinity / Truck selectable there).
- Per-track tables two mods keep:
  IndyCar picks its car kit from the track id (indycar_kits.txt rules, then built-in name rules, else "short"): a new id like TSBrands
  would race a road course on the short-oval kit -> one line "<id lower> = road | short | speedway". Its race length falls back to
  200 mi (road) / 300 mi (ovals) from the cloned TrackInfo, which is right without an entry.
  SRX / Late Model (H5LateModel, own Doorstop target) shows only the resourceIds in latemodel_tracks.txt -> one line "<id>".
- Everything else (rosters, physics, sounds) is per car, not per track.

Modes (settings.h5_series): "auto" = Cup / Xfinity / Truck stores (always: the loader can't leave one out), IndyCar kit, Late Model
when the track is a short track or a small oval (<= 1.1 mi); "every" = the blank option: every store incl. Dirt and the Late Model
list whatever the track is, with donor fallbacks that race in every series; "custom" = auto plus settings.h5_series_extra
(["latemodel", "dirt"]).
apply() writes the entries into the installed mods' own text files (each entry under a tag line "# h5ts <id>": IndyCar's reader
does not strip trailing comments; the file backed up once as <file>.h5ts_backup); remove() takes the tagged entries out again. The build itself never touches the game folder.
"""
import os
import re
import shutil

from .. import paths
from . import dirt as DIRT

TAG = "# h5ts"
NL = chr(10)
# (folder / module, mods.txt key, store, default label)
MODS = [("cup13", "Cup13", "Cup", "NASCAR '14"), ("cot08", "Cot08", "Cup", "Sprint Cup Series 2008"), ("cot10", "Cot10", "Cup", "COT 2010"),
        ("cot12", "Cot12", "Cup", "COT 2012"), ("gn57", "Gn57", "Cup", "Grand National 1957"), ("cup26", "Cup26", "Cup", "Cup 2026"),
        ("xf26", "Xf26", "Xfinity", "O'Reilly 2026"), ("ar26", "Ar26", "Xfinity", "ARCA Menards Series"),
        ("indycar", "IndyCar", "Xfinity", "IndyCar"), ("tr26", "Tr26", "Truck", "Truck 2026"), ("midget", "WoO", "Dirt", "Midget")]
STORES = {"Cup": "Cup", "Xfinity": "Xfinity17", "Truck": "Truck17"}


def game_dir():
    return paths.get("h5_game_dir")


def _kv(path):
    kv = {}
    try:
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.split("#")[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
    except OSError:
        pass
    return kv


def detect(gd=None):
    """-> list of installed series: id, label, store, on (mods.txt), files it has. Plus the stock series and Late Model."""
    gd = gd or game_dir()
    tl = os.path.join(gd, "H5TrackLoader")
    mods = {k.lower(): v for k, v in _kv(os.path.join(tl, "mods.txt")).items()}
    settings = _kv(os.path.join(tl, "settings.txt"))
    out = [dict(id="stock_cup", label="Cup Series (2020 / 2022)", store="Cup", on=True, stock=True),
           dict(id="stock_xfinity", label="Xfinity Series", store="Xfinity", on=True, stock=True),
           dict(id="stock_truck", label="Truck Series", store="Truck", on=True, stock=True)]
    for folder, key, store, label in MODS:
        d = os.path.join(tl, folder)
        st = os.path.join(d, folder + "_settings.txt")
        if not os.path.isdir(d) or (folder != "midget" and not os.path.exists(st)):
            continue
        lab = _kv(st).get("label") or label
        out.append(dict(id=folder, label=lab, store=store, on=mods.get(key.lower(), "1") != "0"))
    out.append(dict(id="stock_dirt", label="Dirt Series", store="Dirt", on=settings.get("dirt_series", "0") == "1", stock=True,
                    note="needs H5 Track Loader's dirt_series = 1 (every port then races on dirt tables, the surface stays asphalt)"))
    lm = os.path.join(gd, "H5LateModel")
    if os.path.isdir(lm):
        out.append(dict(id="latemodel", label="Late Model (SRX)", store="LateModel", on=True,
                        note="shows only the tracks named in H5LateModel/latemodel_tracks.txt"))
    return out


def mode_of(d):
    st = d.get("settings") or {}
    return st.get("h5_series") or "auto"


def wanted(d):
    """-> set of extras this project goes into beyond the Cup / Xfinity / Truck stores: 'latemodel', 'dirt'."""
    mode = mode_of(d)
    info = d.get("info") or {}
    if DIRT.is_dirt(d):                       # Cup, Xfinity and Trucks come with it (ui.py); the Late Model mod is asphalt
        return {"dirt"}
    if mode == "every":
        return {"latemodel", "dirt"}
    extra = set()
    if info.get("kind") in ("short", "oval") and float(info.get("length_mi") or 0) <= 1.1:
        extra.add("latemodel")
    if mode == "custom":
        extra |= set((d.get("settings") or {}).get("h5_series_extra") or [])
    return extra


def indycar_kit(kind):
    return {"road": "road", "short": "short", "oval": "short"}.get(kind, "speedway")


def entries(d, track_id, length_mi):
    """The per-mod text lines this track needs (written to <ui>/series.txt in the package and by apply())."""
    info = d.get("info") or {}
    kind = info.get("kind") or "road"
    if kind == "oval" and length_mi >= 1.9:
        kind = "speedway"
    ex = wanted(d)
    if DIRT.is_dirt(d):
        return {}
    e = {"indycar/indycar_kits.txt": [f"{track_id.lower()} = {indycar_kit(kind)}"]}
    if "latemodel" in ex:
        e["../H5LateModel/latemodel_tracks.txt"] = [track_id]
    ic = ((d.get("events") or {}).get("IndyCar") or {}).get("laps")
    if ic:          # IndyCar's own race length for this track (else its 200 mi road / 300 mi oval rule)
        e["indycar/indycar_laps.txt"] = [f"{track_id.lower()} = {int(ic)}"]
    return e


def dirt_data(length_mi):
    return "BristolDirt" if length_mi < 0.5 else "Eldora"


def write_series_txt(ui_dir, d, track_id, length_mi):
    ex = wanted(d)
    lines = ["# Series entries for this track (NASCAR Heat 5 Track Studio). H5 Track Loader ignores this file; the studio's",
             "# 'Add to my series mods' writes these lines into the installed mods' own files (tagged, removable).",
             f"mode = {mode_of(d)}", "stores = Dirt, Cup, Xfinity17, Truck17" if DIRT.is_dirt(d) else
             "stores = Cup, Xfinity17, Truck17" + (", Dirt (needs dirt_series = 1)" if "dirt" in ex else "")]
    for f, ls in entries(d, track_id, length_mi).items():
        for l in ls:
            lines.append(f"{f}: {l}")
    open(os.path.join(ui_dir, "series.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def _target(gd, rel):
    return os.path.normpath(os.path.join(gd, "H5TrackLoader", rel))


def apply(d, track_id, length_mi, gd=None, log=print, dirt_switch=False):
    """Write this track's entries into the installed series mods' files (only files / mods that exist). Idempotent."""
    gd = gd or game_dir()
    done = []
    for rel, lines in entries(d, track_id, length_mi).items():
        path = _target(gd, rel)
        if not os.path.exists(path):
            continue
        src = open(path, encoding="utf-8", errors="replace", newline="").read()
        if not os.path.exists(path + ".h5ts_backup"):
            shutil.copy2(path, path + ".h5ts_backup")
        NL = chr(13) + chr(10) if chr(13) + chr(10) in src else chr(10)      # keep the file's own line endings
        keep = _strip(src.splitlines(), track_id)
        ours = []
        for l in lines:                   # the tag on its own line: IndyCar's reader keeps a trailing comment in the value
            ours += [f"{TAG} {track_id}", l]
        if rel.endswith("latemodel_tracks.txt"):
            body = NL.join(keep + ours).rstrip(NL) + NL
        else:
            # kit / laps rules: first match wins, so ours go first (after the comment header)
            hdr, rest = [], keep[:]
            while rest and rest[0].lstrip().startswith("#") and not rest[0].startswith(TAG):
                hdr.append(rest.pop(0))
            body = NL.join(hdr + ours + rest).rstrip(NL) + NL
        open(path, "w", encoding="utf-8", newline="").write(body)
        done.append(f"{os.path.relpath(path, gd)}: {', '.join(lines)}")
    if dirt_switch and "dirt" in wanted(d):
        sp = os.path.join(gd, "H5TrackLoader", "settings.txt")
        if os.path.exists(sp):
            s = open(sp, encoding="utf-8", newline="").read()
            if re.search(r"^dirt_series\s*=\s*1", s, re.M) is None:
                if not os.path.exists(sp + ".h5ts_backup"):
                    shutil.copy2(sp, sp + ".h5ts_backup")
                s = re.sub(r"^dirt_series\s*=.*$", "dirt_series = 1", s, flags=re.M) if re.search(r"^dirt_series", s, re.M) else s + "dirt_series = 1\n"
                open(sp, "w", encoding="utf-8", newline="").write(s)
                done.append("H5TrackLoader/settings.txt: dirt_series = 1 (Dirt series test on for every port)")
    for x in done:
        log("  " + x)
    if not done:
        log("  no series mod files to change")
    return done


def _strip(lines, track_id):
    """Drop this track's entries: each tag line and the entry line under it."""
    out, skip = [], False
    for l in lines:
        if skip:
            skip = False
            continue
        if l.strip() == f"{TAG} {track_id}":
            skip = True
            continue
        out.append(l)
    return out


def remove(track_id, gd=None, log=print):
    gd = gd or game_dir()
    done = []
    for rel in ("indycar/indycar_kits.txt", "indycar/indycar_laps.txt", "../H5LateModel/latemodel_tracks.txt"):
        path = _target(gd, rel)
        if not os.path.exists(path):
            continue
        src = open(path, encoding="utf-8", errors="replace", newline="").read()
        NL = chr(13) + chr(10) if chr(13) + chr(10) in src else chr(10)
        lines = src.splitlines()
        keep = _strip(lines, track_id)
        if len(keep) != len(lines):
            open(path, "w", encoding="utf-8", newline="").write(NL.join(keep) + NL)
            done.append(os.path.relpath(path, gd))
    log("  removed from: " + (", ".join(done) or "nothing"))
    return done


LABELS = {"indycar/indycar_kits.txt": "IndyCar car kit", "indycar/indycar_laps.txt": "IndyCar race length",
          "../H5LateModel/latemodel_tracks.txt": "Late Model (SRX) track list"}


def manifest_entries(d, track_id, length_mi):
    """The entries in the package installer's form (manifest.json "series"): game-relative file, label, lines, append at the end?"""
    out = []
    for rel, lines in entries(d, track_id, length_mi).items():
        game_rel = os.path.normpath(os.path.join("H5TrackLoader", rel))
        out.append(dict(file=game_rel, label=LABELS.get(rel, rel), lines=lines, at_end=rel.endswith("latemodel_tracks.txt")))
    return out


def summary(d, gd=None):
    """One line for the README / installer: which series get the track."""
    ex = wanted(d)
    if DIRT.is_dirt(d):
        return "the Dirt, Cup, Xfinity and Truck track lists (Heat 5's own dirt cars, and its dirt truck physics for the other three)"
    try:
        mods = [x["label"] for x in detect(gd) if not x.get("stock") and x["store"] in ("Cup", "Xfinity", "Truck")]
    except Exception:
        mods = []
    s = "the Cup, Xfinity and Truck track lists"
    if mods:
        s += " (also " + ", ".join(mods) + ")"
    if "latemodel" in ex:
        s += ", the Late Model (SRX) series"
    if "dirt" in ex:
        s += ", and the Dirt series when H5 Track Loader's dirt_series switch is on"
    return s
