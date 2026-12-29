"""Settings presets: the build settings a track shares with others (base track, AI pace / tuning, cut rules, start
lights), saved once and applied to any project as one undoable operation. Stored per user in
%APPDATA%\\H5TrackStudio2\\presets\\<id>.json; a few built-in ones come with the studio.

Per-track values (version, author, the line's lap target) are never part of a preset."""
import json
import os
import re
import time

from .. import paths

KEYS = ("h5_donor_choice", "ai_pace", "ai", "enhance")
TRACK_KEYS = ("version", "source_author", "h5_id", "source_name", "description", "logos", "menu_picture", "loading_picture", "gear_scale", "laps_scale", "laps_recorded", "ai_slow", "ai_corners", "line_room",
              "h5_surface", "trees_3d", "time_of_day")   # the project's own

# Heat 5's AI presets (studio/h5/aitune.py PRESETS): speed / corners in the bundle, passing + AI grip by the plugin in the mod
BUILT_IN = {
    "ai-clean": {"name": "AI: clean racing", "settings": {"ai": {"speed": 1.0, "corner": 1.0, "wall_gap": 1.0, "smooth": 0.4, "aggression": 0.75, "grip": 1.05}}},
    "ai-racy": {"name": "AI: racy (passes sooner)", "settings": {"ai": {"speed": 1.02, "corner": 1.03, "wall_gap": 0.5, "smooth": 0.3, "aggression": 2.0, "grip": 1.05}}},
    "ai-wild": {"name": "AI: wild", "settings": {"ai": {"speed": 1.04, "corner": 1.05, "wall_gap": 0.3, "smooth": 0.2, "aggression": 3.5, "grip": 1.08}}},
}


class PresetError(ValueError):
    pass


def folder():
    d = os.path.join(paths.APP_DIR, "presets")
    os.makedirs(d, exist_ok=True)
    return d


def _p(pid):
    if not re.fullmatch(r"[a-z0-9_\-]{1,64}", pid or ""):
        raise PresetError(f"bad preset id {pid!r}")
    return os.path.join(folder(), pid + ".json")


def list_presets():
    out = [dict(id=k, built_in=True, **v) for k, v in BUILT_IN.items()]
    for f in sorted(os.listdir(folder())):
        if f.endswith(".json"):
            try:
                d = json.load(open(os.path.join(folder(), f), encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({"id": f[:-5], "name": d.get("name") or f[:-5], "settings": d.get("settings") or {}, "built_in": False,
                        "saved": d.get("saved")})
    return out


def get(pid):
    if pid in BUILT_IN:
        return dict(id=pid, built_in=True, **BUILT_IN[pid])
    p = _p(pid)
    if not os.path.exists(p):
        raise PresetError(f"no preset {pid}")
    d = json.load(open(p, encoding="utf-8"))
    return {"id": pid, "name": d.get("name"), "settings": d.get("settings") or {}, "built_in": False}


def save(name, settings):
    name = (name or "").strip()
    if not name:
        raise PresetError("give the preset a name")
    keep = {k: settings[k] for k in KEYS if k in settings and settings[k] not in (None, "")}
    if not keep:
        raise PresetError("these settings are all defaults: nothing to keep in a preset")
    pid = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "preset"
    if pid in BUILT_IN:
        pid += "-own"
    json.dump({"name": name, "settings": keep, "saved": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(_p(pid), "w", encoding="utf-8"), indent=1)
    return get(pid)


def delete(pid):
    if pid in BUILT_IN:
        raise PresetError("built-in presets can't be deleted")
    p = _p(pid)
    if os.path.exists(p):
        os.remove(p)


def settings_changes(se, new):
    """Changes for the settings doc: new {key: value}; None / "" clears the key."""
    ch = []
    for k, v in new.items():
        if k.startswith("_") or k not in KEYS + TRACK_KEYS:
            raise PresetError(f"unknown setting {k!r}")
        if v in ("", None):
            if k in se:
                ch.append({"doc": "settings", "path": [k], "old": se[k]})
        elif se.get(k) != v:
            c = {"doc": "settings", "path": [k], "new": v}
            if k in se:
                c["old"] = se[k]
            ch.append(c)
    return ch


def apply_changes(pr, pid):
    p = get(pid)
    ch = settings_changes(pr.settings, p["settings"])
    if not ch:
        raise PresetError(f"the project already has every setting of {p['name']}")
    return f"Apply preset {p['name']}", ch
