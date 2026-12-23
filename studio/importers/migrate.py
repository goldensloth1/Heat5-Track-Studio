"""v1 project -> v2 project (map 01 section 13.3). The v1 folder is only read.

Default route: re-import the source with the v2 importer (keeps hierarchy, LODs, full textures), then carry over what the
user made in v1: track details, races, AI line, pit lane / stalls, S/F, grid, corner-cut gates, TV cameras and the build
settings. No v1 project holds an object / mesh / material edit (map 01 anomaly 1), so nothing else is lost.
Fallback when the source folder is gone (or the v1 project has object edits): convert_v1 (the flattened v1 state).
The carried-over track layer is applied as the first operation ("Carry over from v1"), so it can be undone and the
pure re-import stays in the source layer for comparison.
"""
import json
import os

from ..core.fsutil import read_json
from ..core.project import Project
from . import convert_v1
from . import run

CARRY_TRACK = ("info", "events", "line", "pit", "sf", "grid", "gates", "cameras")


def v1_has_object_edits(v1_folder):
    """Edits the re-import would lose: editor-made objects, moved objects, deleted ones, replaced textures."""
    d = read_json(os.path.join(v1_folder, "project.json")) or {}
    for o in d.get("objects", []):
        if o.get("deleted") or (o.get("id") and not str(o["id"])[1:].isdigit()):
            return True
    for m in (d.get("materials") or {}).values():
        if m.get("edited") or str(m.get("texture") or "").startswith("textures/user_"):
            return True
    return False


def migrate(v1_folder, v2_folder, pid=None, log=print, force_convert=False):
    d = read_json(os.path.join(v1_folder, "project.json"))
    if not d:
        raise ValueError(f"no v1 project in {v1_folder}")
    pid = pid or d.get("id") or os.path.basename(v1_folder)
    src = d.get("source") or {}
    reimport = (not force_convert and src.get("path") and os.path.isdir(src["path"]) and not v1_has_object_edits(v1_folder))
    if reimport and src.get("kind") == "ac":
        pr = run.import_ac(src["path"], v2_folder, pid, layout=src.get("layout"), log=log)
    elif reimport and src.get("kind") == "nr2003":
        pr = run.import_nr2003(src["path"], v2_folder, pid, log=log)
    else:
        from ..core.store import Store
        os.makedirs(v2_folder, exist_ok=True)
        st = Store(os.path.join(v2_folder, "store"))
        scene, track, settings, report, _ = convert_v1.convert(v1_folder, st, log=log)
        info = {"importer": "convert_v1 (v1 project, flattened)", "v1_folder": os.path.abspath(v1_folder), "report": report}
        pr = Project.create(v2_folder, pid, d.get("name") or pid, source=src, scene=scene, track=track, settings=settings,
                            import_info=info)
        log("converted the v1 state as it is (source folder gone or the v1 project has object edits)")
        _finish(pr, v1_folder)
        return pr
    # carry over the user's v1 work as one undoable operation
    ch = []
    for k in CARRY_TRACK:
        if k not in d:
            continue
        v = d[k]
        if k == "info" and isinstance(v, dict) and (pr.track.get("info") or {}).get("surface"):
            v = {"surface": pr.track["info"]["surface"], **v}          # found by the new import; the first studio never looked
        if k == "line" and isinstance(v, dict):
            v = {a: b for a, b in v.items() if a not in ("step", "bank_deg")}
        if json.dumps(v, sort_keys=True) != json.dumps(pr.track.get(k), sort_keys=True):
            ch.append({"doc": "track", "path": [k], "new": v})
    for k, v in (d.get("settings") or {}).items():
        # "enhance" is not carried: the re-import has no upscaled textures (run the upscaler again, map 01 13.3)
        if k in convert_v1.SETTINGS_KEYS and k != "enhance" and json.dumps(v) != json.dumps(pr.settings.get(k)):
            ch.append({"doc": "settings", "path": [k], "new": v})
    if ch:
        pr.apply("Carry over from v1", ch)
        log(f"carried over from v1: {', '.join(sorted({'/'.join(map(str, c['path'][:1])) for c in ch}))}")
    _finish(pr, v1_folder)
    return pr


def _finish(pr, v1_folder):
    pr.header["migrated_from"] = os.path.abspath(v1_folder)
    src = pr.header.get("source") or {}
    if src.get("kind") == "ac":
        from ..core import acprops
        ch = acprops.changes(pr.scene, src.get("path"))
        if ch:
            pr.apply("Read the AC material light values", ch)
    # Heat 5: keep the in-game track id the first studio pinned (same track in the game, never a second copy)
    pin = os.path.join(v1_folder, "build", "track_id.txt")
    if os.path.isfile(pin) and not os.path.exists(pr.p("build", "track_id.txt")):
        import shutil
        os.makedirs(pr.p("build"), exist_ok=True)
        shutil.copyfile(pin, pr.p("build", "track_id.txt"))
    pr.flush()
    from ..core.fsutil import write_json
    write_json(pr.p("project.json"), pr.header, indent=1)
