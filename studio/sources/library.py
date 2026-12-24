"""Track Library scan (phase 2): every installed Assetto Corsa track (all Steam libraries) and every NR2003 track folder
under the configured roots, with layouts, details from the track's own files, preview image and import status.

Reads only small text / image headers; never opens the big kn5 / dat files, so a full scan takes well under a second
per hundred tracks. Results are cached by folder mtime in <cache>/library.json.
"""
import json
import os
import re

from ..core.fsutil import read_json, write_json

AC_APPID = "244210"
MI = 1609.344
CACHE_V = 2                 # the list's saved entries: 2 = layouts with an AI line first (1.0.12)


# ---------------------------------------------------------------- Steam / folders
def steam_root():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
            p = winreg.QueryValueEx(k, "SteamPath")[0]
            if os.path.isdir(p):
                return os.path.normpath(p)
    except OSError:
        pass
    for p in (r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam", os.path.expanduser("~/.steam/steam")):
        if os.path.isdir(p):
            return p
    return None


def steam_libraries(root=None):
    """-> [(library path, set of app ids)] from steamapps/libraryfolders.vdf."""
    root = root or steam_root()
    if not root:
        return []
    vdf = os.path.join(root, "steamapps", "libraryfolders.vdf")
    try:
        text = open(vdf, encoding="utf-8", errors="replace").read()
    except OSError:
        return [(root, set())]
    libs = []
    for m in re.finditer(r'"path"\s+"([^"]+)"(.*?)(?="path"|\Z)', text, re.S):
        path = m.group(1).replace("\\\\", "\\")
        apps = set(re.findall(r'"(\d+)"\s+"\d+"', m.group(2)))
        libs.append((path, apps))
    return libs or [(root, set())]


def ac_track_dirs(extra=()):
    out = []
    for lib, apps in steam_libraries():
        d = os.path.join(lib, "steamapps", "common", "assettocorsa", "content", "tracks")
        if os.path.isdir(d):
            out.append(d)
    for d in extra:
        if d and os.path.isdir(d) and os.path.normcase(os.path.abspath(d)) not in {os.path.normcase(os.path.abspath(x)) for x in out}:
            out.append(d)
    return out


# ---------------------------------------------------------------- parsing helpers
def read_ui_json(path):
    """ui_track.json as AC reads it: often a UTF-8 BOM, raw control characters, sometimes trailing commas or latin-1."""
    try:
        raw = open(path, "rb").read()
    except OSError:
        return {}
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", "replace")
    text = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        d = json.loads(text, strict=False)
        return d if isinstance(d, dict) else {}
    except ValueError:
        # last resort: pick the simple string fields
        d = {}
        for k in ("name", "description", "country", "city", "length", "width", "pitboxes", "author", "version", "run"):
            m = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)"' % k, text, re.I)
            if m:
                d[k] = m.group(1)
        return d


def length_m(v):
    """'3.983 km' / '2.1 mi' / '3602m' / '3602' -> metres or None."""
    m = re.search(r"([\d]+(?:[.,]\d+)?)\s*(km|mi|miles?|m)?\b", str(v or ""), re.I)
    if not m:
        return None
    x = float(m.group(1).replace(",", "."))
    u = (m.group(2) or "").lower()
    if u == "km":
        return x * 1000
    if u.startswith("mi"):
        return x * MI
    if u == "m":
        return x if x > 50 else x * 1000      # "3.265 m" in ui files means km
    return x if x > 50 else x * 1000          # bare number: metres when big, km when small (AC convention)


def ini_parse(text):
    out, sec = {}, "_"
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^\[\s*(.*?)\s*\]$", line)
        if m:
            sec = m.group(1).strip().lower()
            out.setdefault(sec, {})
        elif "=" in line:
            k, v = line.split("=", 1)
            out.setdefault(sec, {})[k.strip().lower()] = v.strip()
    return out


NR_KIND = {"0": "short", "1": "oval", "2": "oval", "3": "oval", "4": "superspeedway", "5": "road"}   # v1 importer KIND


# ---------------------------------------------------------------- AC
def _folder_size_mb(folder, exts=(".kn5",)):
    tot = 0
    try:
        for e in os.scandir(folder):
            if e.is_file() and e.name.lower().endswith(exts):
                tot += e.stat().st_size
    except OSError:
        pass
    return round(tot / 1048576, 1)


def scan_ac_track(folder):
    """-> track entry or None (not a track folder)."""
    base = os.path.basename(folder.rstrip("\\/"))
    ui_dir = os.path.join(folder, "ui")
    if not os.path.isdir(ui_dir):
        return None
    if not any(n.lower().endswith(".kn5") and os.path.isfile(os.path.join(folder, n)) for n in os.listdir(folder)):
        return None
    layouts = []
    top = os.path.join(ui_dir, "ui_track.json")
    if os.path.exists(top):
        layouts.append((None, ui_dir))
    for sub in sorted(os.listdir(ui_dir)):
        p = os.path.join(ui_dir, sub)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "ui_track.json")):
            # the default layout of a multi-layout track lives in ui/<track folder>/ and uses models.ini (no suffix)
            lid = None if (sub.lower() == base.lower() and os.path.exists(os.path.join(folder, "models.ini"))) else sub
            if lid is None and any(l[0] is None for l in layouts):
                continue
            layouts.append((lid, p))
    if not layouts:
        return None
    out = []
    for lid, d in layouts:
        ui = read_ui_json(os.path.join(d, "ui_track.json"))
        tags = [str(t).lower() for t in (ui.get("tags") or []) if isinstance(t, (str, int))]
        name = (str(ui.get("name") or "").strip()) or (base if lid is None else f"{base} {lid}")
        prev = os.path.join(d, "preview.png")
        out.append({
            "layout": lid, "name": name,
            "length_m": length_m(ui.get("length")),
            "country": str(ui.get("country") or ""), "city": str(ui.get("city") or ""),
            "author": str(ui.get("author") or ""), "version": str(ui.get("version") or ""),
            "pitboxes": _int(ui.get("pitboxes")),
            "kind": "oval" if ("oval" in tags or "nascar" in tags or re.search(r"speedway|oval", name, re.I)) else "road",
            "preview": prev if os.path.exists(prev) else None,
            "outline": os.path.join(d, "outline.png") if os.path.exists(os.path.join(d, "outline.png")) else None,
            "has_ai": _has_line(folder, lid),
        })
    # a drift course with an empty AI file came first by its name (Road Atlanta 2022) and was the one offered: circuits with a line first
    out.sort(key=lambda x: not x["has_ai"])
    return {"game": "ac", "id": base, "path": os.path.abspath(folder), "name": out[0]["name"], "layouts": out,
            "kn5_mb": _folder_size_mb(folder)}


def _has_line(folder, layout):
    """A layout's own ai folder, else the track's; a file of a few bytes holds no line."""
    for d in (os.path.join(folder, layout or "", "ai"), os.path.join(folder, "ai")):
        p = os.path.join(d, "fast_lane.ai")
        if os.path.exists(p):
            return os.path.getsize(p) > 400
    return False


def _int(v):
    try:
        return int(str(v).strip().split()[0])
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------- NR2003
def scan_nr_track(folder):
    """A NR2003 track folder holds track.ini + <folder>.dat (the folder name is the track id)."""
    ini = os.path.join(folder, "track.ini")
    if not os.path.exists(ini):
        return None
    base = os.path.basename(folder.rstrip("\\/"))
    names = {n.lower() for n in os.listdir(folder)}
    dat = base.lower() + ".dat"
    if dat not in names:
        dats = sorted(n for n in names if n.endswith(".dat"))
        if not dats and not any(n.endswith(".ptf") for n in names):
            return None
        dat = dats[0] if dats else None                 # none: every file is loose (NR2003 runs those too)
    from ..importers.nr2003 import ini as NRINI
    t = ini_parse(NRINI.read_text(ini)).get("track", {})          # Windows ANSI text, as the importer reads it
    num = lambda k: (re.findall(r"[\d.]+", t.get(k, "")) or [None])[0]
    lm = length_m((num("track_length") or "") + " mi") if num("track_length") else None
    lid = None
    entry = {"layout": lid, "name": t.get("track_name") or base, "length_m": lm,
             "country": "", "city": t.get("track_city", ""), "author": "", "version": "",
             "pitboxes": _int(t.get("max_starters")), "kind": NR_KIND.get((t.get("track_type") or "").strip()[:1], "oval"),
             "preview": None, "outline": None, "has_ai": "raceline.lp" in names or "race.lp" in names,
             "turns": _int(t.get("track_num_turns")), "state": t.get("track_state", "")}
    if entry["kind"] == "oval" and lm and lm < 0.8 * MI:
        entry["kind"] = "short"
    for img in ("trklogo.png", "preview.png", "preview.jpg"):
        if img in names:
            entry["preview"] = os.path.join(folder, img)
            break
    return {"game": "nr2003", "id": base, "path": os.path.abspath(folder), "name": entry["name"], "layouts": [entry],
            "dat": dat, "kn5_mb": round(os.path.getsize(os.path.join(folder, dat)) / 1048576, 1) if dat else _folder_size_mb(folder)}


def nr_track_dirs(roots, depth=3):
    """Every folder under the roots (or a NR2003 install's tracks folder) that holds a track.ini."""
    out = []
    for r in roots:
        if not r or not os.path.isdir(r):
            continue
        start = os.path.join(r, "tracks") if os.path.isdir(os.path.join(r, "tracks")) and \
            os.path.exists(os.path.join(r, "NR2003.exe")) else r
        base_depth = start.rstrip("\\/").count(os.sep)
        for cur, dirs, files in os.walk(start):
            if cur.count(os.sep) - base_depth >= depth:
                dirs[:] = []
            if "track.ini" in {f.lower() for f in files}:
                out.append(cur)
                dirs[:] = []
            dirs[:] = [d for d in dirs if not d.startswith(".") and d.lower() not in ("__macosx",)]
    return out


# ---------------------------------------------------------------- projects (import status)
def project_sources(project_dirs):
    """-> {(normcase path, layout): [ {id, name, schema, folder} ]} from v1 and v2 project.json files."""
    out = {}
    for root in project_dirs:
        if not root or not os.path.isdir(root):
            continue
        for cur, dirs, files in os.walk(root):
            if "project.json" in files:
                dirs[:] = []
                try:
                    pj = read_json(os.path.join(cur, "project.json")) or {}
                except Exception:
                    continue
                src = pj.get("source") or {}
                if src.get("path"):
                    key = (os.path.normcase(os.path.abspath(src["path"])), src.get("layout"))
                    out.setdefault(key, []).append({"id": pj.get("id"), "name": pj.get("name"), "schema": pj.get("schema", 1),
                                                    "folder": cur, "modified": pj.get("modified")})
            dirs[:] = [d for d in dirs if d not in ("store", "source", "build", "backups", "versions", "cache", "meshes",
                                                    "textures", "textures_hd", "_scratch")]
    return out


# ---------------------------------------------------------------- full scan
def scan(ac_extra=(), nr_roots=(), project_dirs=(), cache_file=None):
    """-> {"tracks": [...], "roots": {...}}. Each track: game, id, path, name, layouts[{layout, name, length_m, ...,
    projects: [...]}], kn5_mb (AC: total kn5 size; NR2003: dat size)."""
    cache = (read_json(cache_file) or {}) if cache_file else {}
    new_cache = {}
    tracks = []
    ac_dirs = ac_track_dirs(ac_extra)

    def cached(folder, fn):
        try:
            mt = max(os.path.getmtime(folder), os.path.getmtime(os.path.join(folder, "ui")) if os.path.isdir(
                os.path.join(folder, "ui")) else 0)
        except OSError:
            return None
        k = os.path.normcase(folder)
        c = cache.get(k)
        if c and c.get("mtime") == mt and c.get("v") == CACHE_V:
            new_cache[k] = c
            return c["entry"]
        try:
            e = fn(folder)
        except Exception as ex:  # one broken track must not hide the rest
            e = {"game": "?", "id": os.path.basename(folder), "path": folder, "name": os.path.basename(folder), "layouts": [],
                 "error": str(ex)}
        new_cache[k] = {"v": CACHE_V, "mtime": mt, "entry": e}
        return e

    for d in ac_dirs:
        for n in sorted(os.listdir(d)):
            f = os.path.join(d, n)
            if os.path.isdir(f):
                e = cached(f, scan_ac_track)
                if e:
                    tracks.append(e)
    nr_dirs = nr_track_dirs(nr_roots)
    for f in nr_dirs:
        e = cached(f, scan_nr_track)
        if e:
            tracks.append(e)
    projs = project_sources(project_dirs)
    for t in tracks:
        for l in t.get("layouts", []):
            l["projects"] = projs.get((os.path.normcase(t["path"]), l["layout"]), [])
    if cache_file:
        try:
            write_json(cache_file, new_cache)
        except OSError:
            pass
    tracks.sort(key=lambda t: (t["game"], t["name"].lower()))
    return {"tracks": tracks, "roots": {"ac": ac_dirs, "nr2003": [r for r in nr_roots if r]}}
