"""Heat 5 Track Studio 2 settings.

The ONE thing the user sets is `output_dir`: where finished tracks go (an H5 Core mod folder + its zip per track). Everything
else is found on its own:
- NASCAR Heat 5: the Steam libraries (registry + every libraryfolders.vdf + library folders on the fixed drives), or the folder the user
  picked (`h5_game_dir`); the build only READS its stock track bundles.
- Assetto Corsa tracks: the Steam libraries (sources/library.py).
- NR2003 tracks: the Papyrus install folders + any top-level folder of a fixed drive that holds NR2003 tracks (a track.ini in it
  or one level down). Anything else: drop the download or the folder on the window.
- Projects, unpacked downloads, base-track extracts: inside the studio folder.

Stored in %APPDATA%/H5TrackStudio2/settings.json (only what the user changed).
"""
import json
import os
import string

APP_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "H5TrackStudio2")
SETTINGS = os.path.join(APP_DIR, "settings.json")
STUDIO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER_KEYS = ("output_dir", "h5_game_dir")            # the only settings the page offers
GAME, GAME_EXE = "NASCAR Heat 5", "NASCARHeat5.exe"


def _documents():
    try:
        import ctypes
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:     # CSIDL_PERSONAL
            return buf.value
    except Exception:
        pass
    return os.path.join(os.path.expanduser("~"), "Documents")


def default_output():
    return os.path.join(_documents(), "Heat 5 Track Studio", "Finished tracks")


# ---------------------------------------------------------------- auto-detection (cached per process)
_CACHE = {}


def steam_libraries():
    if "steam" in _CACHE:
        return _CACHE["steam"]
    roots = []
    try:
        import winreg
        for hive, key, val in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
                               (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath")):
            try:
                with winreg.OpenKey(hive, key) as k:
                    v = winreg.QueryValueEx(k, val)[0]
                    if v:
                        roots.append(os.path.normpath(v))
            except OSError:
                pass
    except ImportError:
        pass
    roots += [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"]
    for d in _fixed_drives():           # Steam doesn't always list a library (moved disk, new Windows): D:\SteamLibrary, D:\Steam ...
        roots += drive_libraries(d)
    libs = []
    import re
    for st in roots:
        vdf = os.path.join(st, "steamapps", "libraryfolders.vdf")
        if os.path.exists(vdf):
            try:
                with open(vdf, encoding="utf-8", errors="replace") as f:
                    text = f.read()
            except OSError:
                text = ""
            for m in re.finditer(r'"path"\s+"([^"]+)"', text):
                libs.append(os.path.normpath(m.group(1).replace("\\\\", "\\")))
        libs.append(st)
    seen, res = set(), []
    for lib in libs:
        if lib.lower() not in seen and os.path.isdir(lib):
            seen.add(lib.lower())
            res.append(lib)
    _CACHE["steam"] = res
    return res


def _fixed_drives():
    out = []
    try:
        import ctypes
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        for i, letter in enumerate(string.ascii_uppercase):
            if mask >> i & 1:
                root = letter + ":\\"
                if ctypes.windll.kernel32.GetDriveTypeW(root) == 3:      # DRIVE_FIXED
                    out.append(root)
    except Exception:
        out = [d + ":\\" for d in "CDEFG" if os.path.isdir(d + ":\\")]
    return out


def drive_libraries(drive):
    """Folders on this drive that hold Steam games: the drive itself, any top-level folder with a steamapps in it (SteamLibrary, Steam,
    Games ...) and the Steam folders under Program Files."""
    try:
        tops = sorted(os.listdir(drive))
    except OSError:
        tops = []
    cands = [drive] + [os.path.join(drive, n) for n in tops] + [os.path.join(drive, p, "Steam") for p in ("Program Files (x86)", "Program Files")]
    return [c for c in cands if os.path.isdir(os.path.join(c, "steamapps"))]


def is_game(folder):
    return bool(folder) and os.path.isfile(os.path.join(folder, GAME_EXE))


def h5_game_dir():
    """NASCAR Heat 5's folder (the one with NASCARHeat5.exe), or ""."""
    if "game" not in _CACHE:
        found = ""
        cands = [os.path.join(lib, "steamapps", "common", GAME) for lib in steam_libraries()]
        for d in _fixed_drives():
            cands += [os.path.join(d, "Games", GAME), os.path.join(d, GAME)]
        for c in cands:
            if is_game(c):
                found = c
                break
        _CACHE["game"] = found
    return _CACHE["game"]


SKIP_TOP = {"windows", "program files", "program files (x86)", "programdata", "users", "$recycle.bin", "system volume information",
            "recovery", "perflogs", "steamlibrary", "msocache", "intel", "amd", "nvidia"}


def _has_nr2003(d, depth=3, budget=None):
    """A track.ini in d or up to `depth` - 1 folders below it (at most ~600 folders looked at)."""
    budget = budget if budget is not None else [600]
    budget[0] -= 1
    if budget[0] < 0:
        return False
    try:
        if os.path.isfile(os.path.join(d, "track.ini")):
            return True
        if depth <= 1:
            return False
        for n in os.listdir(d):
            sub = os.path.join(d, n)
            if os.path.isdir(sub) and _has_nr2003(sub, depth - 1, budget):
                return True
    except OSError:
        pass
    return False


def nr2003_roots():
    """Folders the Track Library searches for NR2003 tracks (3 levels deep)."""
    if "nr" in _CACHE:
        return _CACHE["nr"]
    out = []
    for p in (r"C:\Papyrus\NASCAR Racing 2003 Season", r"C:\Program Files (x86)\Papyrus\NASCAR Racing 2003 Season",
              r"C:\Sierra\NASCAR Racing 2003 Season", r"C:\Program Files (x86)\Sierra\NASCAR Racing 2003 Season"):
        if os.path.isdir(os.path.join(p, "tracks")):
            out.append(os.path.join(p, "tracks"))
    for drive in _fixed_drives():
        try:
            tops = os.listdir(drive)
        except OSError:
            continue
        for n in tops:
            full = os.path.join(drive, n)
            if n.lower() in SKIP_TOP or n.startswith(("$", ".")) or not os.path.isdir(full):
                continue
            if _has_nr2003(full):
                out.append(full)
    _CACHE["nr"] = out
    return out


def nr2003_game_dir():
    """NR2003's own folder (shared trackside objects some tracks place but don't ship), or ""."""
    for p in (r"C:\Papyrus\NASCAR Racing 2003 Season", r"C:\Program Files (x86)\Papyrus\NASCAR Racing 2003 Season",
              r"C:\Sierra\NASCAR Racing 2003 Season"):
        if os.path.isdir(p):
            return p
    return ""


def ac_tracks_dir():
    for lib in steam_libraries():
        p = os.path.join(lib, "steamapps", "common", "assettocorsa", "content", "tracks")
        if os.path.isdir(p):
            return p
    return ""


def v1_projects_dir():
    """The first Heat 5 Track Studio's projects (opened read-only by the Track Library's migration), if it sits next to this one."""
    return ""      # 2026-12-22: bringing projects over from the first studio is off (user: not part of the release)


# ---------------------------------------------------------------- settings
def _auto():
    return {
        "projects_dir": os.path.join(STUDIO_ROOT, "projects"),
        "work_dir": os.path.join(STUDIO_ROOT, "work"),           # unpacked downloads (work/imports) + base-track extracts (work/donors)
        "h5_game_dir": h5_game_dir(),
        "ac_tracks_dir": ac_tracks_dir(),
        "nr2003_roots": nr2003_roots(),
        "nr2003_game_dir": nr2003_game_dir(),
        "ac_extra_dirs": [],
        "v1_projects_dir": v1_projects_dir(),
        "upscaler_exe": "",
        "output_dir": default_output(),
    }


def _saved():
    try:
        with open(SETTINGS, encoding="utf-8") as f:
            d = json.load(f)
        return {k: v for k, v in d.items() if k in USER_KEYS} if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load():
    s = _auto()
    for k, v in _saved().items():
        if v and (k != "h5_game_dir" or is_game(v)):          # the game moved since it was picked: what the search finds
            s[k] = v
    if os.environ.get("H5TS2_PROJECTS"):        # tests: keep throwaway projects out of the real folder
        s["projects_dir"] = os.environ["H5TS2_PROJECTS"]
    if os.environ.get("H5TS2_OUTPUT"):
        s["output_dir"] = os.environ["H5TS2_OUTPUT"]
    return s


def save(s):
    """Keeps only the user settings (USER_KEYS)."""
    cur = _saved()
    cur.update({k: v for k, v in (s or {}).items() if k in USER_KEYS})
    os.makedirs(APP_DIR, exist_ok=True)
    with open(SETTINGS, "w", encoding="utf-8") as f:
        json.dump(cur, f, indent=1)


def set_output(folder):
    folder = os.path.abspath(os.path.expanduser(str(folder or "").strip()))
    if not folder or len(folder) < 4:
        raise ValueError("pick a folder for the finished tracks")
    os.makedirs(folder, exist_ok=True)
    save({"output_dir": folder})
    return folder


def set_game(folder):
    """The Heat 5 folder the user picked. Its Steam library, `common` or the game's own data folder will do as well."""
    folder = str(folder or "").strip().strip('"')
    if not folder:
        raise ValueError(f"pick the {GAME} folder (the one with {GAME_EXE} in it)")
    folder = os.path.abspath(os.path.expanduser(folder))
    if os.path.basename(folder).lower() == GAME_EXE.lower():
        folder = os.path.dirname(folder)
    for c in (folder, os.path.join(folder, GAME), os.path.join(folder, "common", GAME), os.path.join(folder, "steamapps", "common", GAME),
              os.path.dirname(folder)):
        if is_game(c):
            save({"h5_game_dir": c})
            _CACHE.pop("game", None)
            return c
    raise ValueError(f"{GAME_EXE} is not in {folder}: pick the {GAME} folder itself (in Steam: right-click the game > Manage > Browse local files)")


def in_game(folder):
    """Is this folder the Heat 5 folder or somewhere inside it?"""
    game = load()["h5_game_dir"]
    if not game or not folder:
        return False
    g, f = (os.path.normcase(os.path.realpath(x)).rstrip("\\/") for x in (game, folder))
    return f == g or f.startswith(g + os.sep)


def get(key):
    return load().get(key)


def output_dir():
    return load()["output_dir"]


def h5_data():
    return os.path.join(get("h5_game_dir"), "NASCARHeat5_Data")


def h5_tracks():
    return os.path.join(h5_data(), "StreamingAssets", "PC", "AssetBundles", "Tracks")


def check():
    """-> {key: found} for what the build needs (shown on the Build step)."""
    s = load()
    return {"h5_game_dir": bool(s["h5_game_dir"]) and os.path.isdir(s["h5_game_dir"]),
            "output_dir": bool(s["output_dir"]),
            "ac_tracks_dir": bool(s["ac_tracks_dir"]), "nr2003_roots": bool(s["nr2003_roots"])}


def summary():
    """For the page: what was found, and the one setting."""
    s = load()
    return {"output_dir": s["output_dir"], "output_default": default_output(), "output_in_game": in_game(s["output_dir"]), "h5_game_dir": s["h5_game_dir"],
            "ac_tracks_dir": s["ac_tracks_dir"], "nr2003_roots": s["nr2003_roots"], "check": check()}
