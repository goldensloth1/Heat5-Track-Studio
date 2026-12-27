"""The finished track as an H5 Core mod zip (H5 Core - modder's guide, "Making a mod"), added in the Heat 5 Mod Manager
(Mods Folder... > Add zip). The studio never puts anything in the game itself.

  <output>\\<Mod name>.zip
      <Mod name>/NASCARHeat5_Data/StreamingAssets/PC/AssetBundles/Tracks/<key>.sab      the track
      <Mod name>/NASCARHeat5_Data/StreamingAssets/PC/AssetBundles/Tracks/<key>_ui/     slot.txt, logo, pictures (marks it as an add-on
                                                                                        track: H5TL.Plugins gives it a race in Cup, Xfinity, Truck)
      <Mod name>/H5TrackLoader/plugins/H5TrackStudio.TrackAI.dll                       only when slot.txt has ai.* or laps.* lines (see needs_plugin)
      <Mod name>/README.txt, manifest.json                                             ignored by H5 Core (notes at the top of a mod)

One top folder, like the Late Model zip the Mod Manager takes. No winhttp.dll, doorstop_config.ini or loader dll: H5 Core owns them.
A zip (or a folder from builds before 2026-12-22) is only ever replaced when its manifest.json says this studio made it.
"""
import hashlib
import json
import os
import re
import shutil
import time
import unicodedata
import zipfile

from .. import paths
from ..core import fsutil

TRACKS_REL = ("NASCARHeat5_Data", "StreamingAssets", "PC", "AssetBundles", "Tracks")
PLUGIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "plugin", "H5TrackStudio.TrackAI.dll")
PLUGIN_DATE = (2026, 12, 26, 23, 0, 0)      # as in tools/trackai_addon/build.sh: unpacking the studio can give the file today's date
PLUGIN_REL = ("H5TrackLoader", "plugins", "H5TrackStudio.TrackAI.dll")
MARK = "Heat 5 Track Studio"
MARKS = (MARK, "Heat 5 Track Studio 2")      # folders built before the 2026-12-21 rename still count as the studio's own


def read_slot(path):
    kv = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()
    return kv


def check(sab, ui_dir):
    from .catalog import STOCK
    probs = []
    kv = read_slot(os.path.join(ui_dir, "slot.txt"))
    for k in ("id", "bundle", "donor"):
        if not kv.get(k):
            probs.append(f"slot.txt needs {k}")
    b = kv.get("bundle", "")
    if not b.endswith(".sab") or not re.fullmatch(r"[A-Za-z0-9_\-]+\.sab", b):
        probs.append(f"bundle name {b!r}")
    if b[:-4].lower() in STOCK:
        probs.append(f"bundle {b} is a stock track name")
    if os.path.basename(sab) != b:
        probs.append(f"bundle file {os.path.basename(sab)} != slot.txt bundle {b}")
    if not os.path.isfile(sab):
        probs.append("the track bundle was not written")
    # Career / Championship (H5 Core's TrackSchedule + the Mod Manager's Career Tracks) find an add-on track by its <id>_ui folder:
    # the folder, the bundle and slot.txt's id must be the same name (lower case), else the track is never put in a season
    tid = kv.get("id", "")
    if tid and b and b[:-4].lower() != tid.lower():
        probs.append(f"bundle {b} does not match the track id {tid} (Career / Championship would not find it)")
    if tid and os.path.basename(os.path.normpath(ui_dir)).lower() != tid.lower() + "_ui":
        probs.append(f"picture folder {os.path.basename(ui_dir)} is not {tid.lower()}_ui (Career / Championship would not find it)")
    return probs, kv


def needs_plugin(kv):
    """slot.txt lines only our plugin can apply. Gearing and field size are H5 Core's own settings (rear_end.*, max_cars): no code.
    Most tracks ship no dll."""
    return [k for k in kv if k.startswith("ai.") or k in ("laps.scale", "laptime.scale", "night_lights", "dirt_track", "two_level", "ground_top", "line_search", "pit_mirror", "pit_box_off")]


def core_reads_settings(game):
    """Does the H5 Core in this game folder know rear_end / max_cars lines (H5TL.Plugins 1.3.10+)? None = no H5 Core found.
    Its setting names are in the dll's string heap."""
    try:
        with open(os.path.join(game or "", "H5TrackLoader", "H5TL.Plugins.dll"), "rb") as f:
            data = f.read()
    except OSError:
        return None
    return all(w.encode("utf-16-le") in data for w in ("rear_end", "max_cars"))


def mod_name(kv, fallback):
    """Folder name the user sees in Mods\\: the track's name, Windows-safe and in plain letters (the game's old runtime and the
    zip tools can trip over others: "SPEEDWAY(R)", "Nürburgring" -> "Nurburgring")."""
    n = kv.get("full_name") or kv.get("name") or fallback
    n = unicodedata.normalize("NFKD", re.sub("[®™©℠]", "", n)).encode("ascii", "ignore").decode()
    n = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", n)
    n = re.sub(r"\s+", " ", n).strip(" .") or fallback
    return n[:60]


def is_mods_folder(folder):
    """A game's Mods folder (H5 Core): not a place for finished zips (the Mod Manager adds them there itself)."""
    p = os.path.dirname(os.path.abspath(folder))
    return os.path.basename(os.path.abspath(folder)).lower() == "mods" and os.path.isfile(os.path.join(p, "NASCARHeat5.exe"))


def _ours(path):
    """manifest of a studio mod: a zip (<top>/manifest.json) or an older build's folder; None for anything else."""
    try:
        if os.path.isfile(path) and path.lower().endswith(".zip"):
            with zipfile.ZipFile(path) as z:
                names = [n for n in z.namelist() if n.count("/") == 1 and n.endswith("/manifest.json")]
                if len(names) != 1:
                    return None
                m = json.loads(z.read(names[0]).decode("utf-8"))
        elif os.path.isdir(path):
            m = json.load(open(os.path.join(path, "manifest.json"), encoding="utf-8"))
        else:
            return None
        return m if isinstance(m, dict) and m.get("made_by") in MARKS else None
    except (OSError, ValueError, zipfile.BadZipFile):
        return None


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_built(out_dir, track_id=None):
    """-> [{name, zip, folder, track_id, version, built, size}] for every studio mod zip in out_dir (optionally one track).
    folder is set only for a folder left by a build before 2026-12-22 (zip = None then)."""
    res = []
    if not out_dir or not os.path.isdir(out_dir):
        return res
    for n in sorted(os.listdir(out_dir)):
        f = os.path.join(out_dir, n)
        is_zip = os.path.isfile(f) and n.lower().endswith(".zip")
        if not is_zip and not os.path.isdir(f):
            continue
        if not is_zip and os.path.isfile(f + ".zip") and _ours(f + ".zip"):
            continue                                            # an old folder next to its own zip: the zip stands for both
        m = _ours(f)
        if not m or (track_id and m.get("track_id", "").lower() != track_id.lower()):
            continue
        size = os.path.getsize(f) if is_zip else sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(f) for x in fs)
        res.append({"name": n[:-4] if is_zip else n, "zip": f if is_zip else None, "folder": None if is_zip else f,
                    "track_id": m.get("track_id"), "version": m.get("version"), "built": m.get("built"), "project": m.get("project"),
                    "base": m.get("base"), "size": size, "mtime": os.path.getmtime(f)})
    return res


def build(pr, sab, ui_dir, version, base_name, out_dir, project_id=None, log=print, night_dir=None):
    probs, kv = check(sab, ui_dir)
    if probs:
        raise RuntimeError("mod check: " + "; ".join(probs))
    if not out_dir:
        raise RuntimeError("no folder for finished tracks: set one on the Build step")
    if is_mods_folder(out_dir):
        raise RuntimeError("the finished-tracks folder is Heat 5's Mods folder: pick another folder, then add the zip in the Heat 5 "
                           "Mod Manager (Mods Folder... > Add zip)")
    os.makedirs(out_dir, exist_ok=True)
    key, tid = kv["bundle"][:-4], kv["id"]
    name = mod_name(kv, tid)
    zp = os.path.join(out_dir, name + ".zip")
    if os.path.exists(zp) and not _ours(zp):
        raise RuntimeError(f"{zp} already exists and was not made by the studio: rename or move it, then build again")
    # what goes in: zip path -> file on disk
    tr = "/".join(TRACKS_REL)
    parts = {f"{tr}/{kv['bundle']}": sab}
    for f in sorted(os.listdir(ui_dir)):
        p = os.path.join(ui_dir, f)
        if os.path.isfile(p):
            parts[f"{tr}/{key}_ui/{f}"] = p
    ai_lines = needs_plugin(kv)
    kv_n = None
    if night_dir:                                                     # the night version: its own folder, the same bundle
        kv_n = read_slot(os.path.join(night_dir, "slot.txt"))
        nd = os.path.basename(os.path.normpath(night_dir))
        if kv_n.get("bundle") != kv["bundle"] or nd.lower() != kv_n.get("id", "").lower() + "_ui" or kv_n["id"] == tid:
            raise RuntimeError("mod check: the night version's folder does not fit the track")
        for f in sorted(os.listdir(night_dir)):
            if os.path.isfile(os.path.join(night_dir, f)):
                parts[f"{tr}/{nd}/{f}"] = os.path.join(night_dir, f)
        ai_lines = ai_lines + [k for k in needs_plugin(kv_n) if k not in ai_lines]
    if ai_lines:
        if not os.path.isfile(PLUGIN):
            raise RuntimeError(f"the AI plugin is missing ({PLUGIN}): run tools/trackai_addon/build.sh")
        parts["/".join(PLUGIN_REL)] = PLUGIN                           # with PLUGIN_DATE: no clash between track mods
    files = {rel.replace("/", "\\"): _sha(p) for rel, p in parts.items()}
    src = pr.d.get("source") or {}
    srcname = {"nr2003": "NASCAR Racing 2003", "ac": "Assetto Corsa"}.get(src.get("kind"), "another game")
    built = time.strftime("%Y-%m-%d %H:%M")
    manifest = {"made_by": MARK, "name": name, "track_id": tid, "bundle": kv["bundle"], "version": version, "built": built,
                "base": base_name, "project": project_id, "source": srcname, "ai_plugin": bool(ai_lines), "files": dict(sorted(files.items()))}
    title = f"{name} for NASCAR Heat 5 (H5 Core mod, version {version}, built {built})"
    races = "the Cup, Xfinity and Truck careers"
    if kv.get("series", "").startswith("Dirt"):
        races = "the Dirt, Cup, Xfinity and Truck series (dirt physics in all four)"
    readme = f"""{title}
{'=' * len(title)}
Adds {name} ({kv.get('location') or 'own location'}, {kv.get('length', '?')} mi) as its own track. No stock track is replaced.

INSTALL      needs H5 Core. Heat 5 Mod Manager: Mods Folder... > Add zip (this zip), then start the game:
             H5 Core puts the track in, and the track gets a race in {races}.
CAREER       it takes a free race in the regulation seasons by itself. To choose the race (or when a season is full):
             Mod Manager > Career Tracks..., pick the season, choose this track for a race, Save, start a new season.
             It is in Championship's track list and Race Now too.
H5 CORE      {'this track sets its ' + ' and '.join(x for x, on in (('gearing', any(k.startswith('rear_end') for k in kv)), ('field size', 'max_cars' in kv)) if on) + ' in slot.txt: use an up-to-date H5 Core (H5TL.Plugins 1.3.10 or newer).' if any(k.startswith('rear_end') or k == 'max_cars' for k in kv) else 'any version with the Mods folder.'}
{('NIGHT        two tracks in the game from this one mod: ' + name + ' (day) and ' + kv_n['name'] + '.' + chr(10) + ' ' * 13
  + 'Pick either one in Race Now.' + chr(10)) if kv_n else ''}SWITCH OFF   untick it in the Mod Manager's Mods Folder window (H5 Core takes the track out at the next start).
UNINSTALL    delete its folder from <NASCAR Heat 5>\\Mods.

Notes
- Converted from {srcname} ({os.path.basename(src.get('path', '') or '')}) with Heat 5 Track Studio, built inside Heat 5's
  {base_name} track (its physics, AI and race settings). The track art belongs to its original authors: personal use only.
- {('What H5 Core has no setting for (passing, AI grip, laps on a tank, floodlights at night, stock cars on dirt) is applied by H5TrackLoader\\plugins\\H5TrackStudio.TrackAI.dll for this track only; '
    'it leaves other tracks alone.') if ai_lines else 'No plugin dll: everything is a plain file or an H5 Core setting.'}
"""
    ztmp = zp + ".tmp"
    with zipfile.ZipFile(ztmp, "w", allowZip64=True) as z:
        for rel, p in sorted(parts.items()):
            if p == PLUGIN:                                           # the same date in every track mod: H5 Core counts another date as a clash
                with open(p, "rb") as fh:
                    z.writestr(zipfile.ZipInfo(f"{name}/{rel}", PLUGIN_DATE), fh.read(), zipfile.ZIP_STORED)
                continue
            z.write(p, f"{name}/{rel}", zipfile.ZIP_STORED if p.endswith((".sab", ".dll", ".png")) else zipfile.ZIP_DEFLATED)
        z.writestr(f"{name}/README.txt", readme.replace("\n", "\r\n"), zipfile.ZIP_DEFLATED)
        z.writestr(f"{name}/manifest.json", json.dumps(manifest, indent=1), zipfile.ZIP_DEFLATED)
    fsutil.replace(ztmp, zp)
    if any(k.startswith("rear_end") or k == "max_cars" for k in kv) and core_reads_settings(paths.get("h5_game_dir")) is False:
        log("  WARNING: the H5 Core in your game is too old for this track's gearing"
            + (" and field size" if "max_cars" in kv else "") + ": update H5 Core (H5TL.Plugins 1.3.10 or newer), or they are ignored")
    # earlier builds of this track: a zip under an older name (the track was renamed) or a folder from before 2026-12-22
    for old in find_built(out_dir, tid):
        if old["zip"] and os.path.normcase(old["zip"]) == os.path.normcase(zp):
            continue
        what = old["zip"] or old["folder"]
        log(f"  removing the earlier build {os.path.basename(what)}")
        try:
            if old["zip"]:
                os.remove(old["zip"])
                if os.path.isdir(old["zip"][:-4]) and _ours(old["zip"][:-4]):
                    shutil.rmtree(old["zip"][:-4])
            else:
                shutil.rmtree(old["folder"])
        except OSError as e:                                         # the new zip is already there: an old one in use is only a note
            log(f"  note: couldn't remove it ({e.strerror or e}): delete it yourself, it is the old build")
    if os.path.isdir(os.path.join(out_dir, name)) and _ours(os.path.join(out_dir, name)):
        try:
            shutil.rmtree(os.path.join(out_dir, name))               # the old folder that sat next to this zip
        except OSError as e:
            log(f"  note: couldn't remove the old folder {name} ({e.strerror or e}): delete it yourself")
    log(f"  mod zip: {zp} ({os.path.getsize(zp) / 1e6:.1f} MB): add it in the Heat 5 Mod Manager (Mods Folder... > Add zip)")
    return {"folder": None, "zip": zp, "name": name, "track_id": tid, "ai_plugin": bool(ai_lines)}
