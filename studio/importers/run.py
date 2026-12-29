"""Import entry point: source track -> new v2 project (source layer + working copy).

NR2003: the proven v1 reader writes a v1 project into <project>/cache/v1import, convert_v1 turns it into the v2 scene.
AC: importers/ac/importer2.py builds the v2 scene directly (hierarchy, LODs, full textures).
"""
import hashlib
import os
import shutil
import time

from ..core.project import Project, write_json
from .. import __version__


def source_files(folder, max_depth=3):
    """Every file of the source track (size, mtime, sha1): the import report's record of exactly what was read."""
    out = []
    base = folder.rstrip("\\/").count(os.sep)
    for cur, dirs, files in os.walk(folder):
        if cur.count(os.sep) - base >= max_depth:
            dirs[:] = []
        for f in sorted(files):
            p = os.path.join(cur, f)
            try:
                st = os.stat(p)
                h = hashlib.sha1()
                with open(p, "rb") as fh:
                    for blk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(blk)
                out.append({"file": os.path.relpath(p, folder).replace("\\", "/"), "size": st.st_size,
                            "mtime": int(st.st_mtime), "sha1": h.hexdigest()})
            except OSError:
                pass
    return out


class _V1Store:
    """The v1 Store API the v1 NR2003 importer calls (create -> v1 Project in a scratch folder)."""

    def __init__(self, folder):
        self.folder = folder

    def create(self, pid, name, source):
        from ..legacy import project_v1 as P1
        if os.path.exists(self.folder):
            shutil.rmtree(self.folder)
        for sub in ("meshes", "textures", "build"):
            os.makedirs(os.path.join(self.folder, sub), exist_ok=True)
        d = P1.new_project(pid, name, source)
        import json
        with open(os.path.join(self.folder, "project.json"), "w", encoding="utf-8") as f:
            json.dump(d, f)
        return P1.Project(self.folder)


def stalls_with_room(pr, log=print):
    """The pit stalls the importer added, laid where the pit road has room for them (pitroom.py)"""
    from .. import pitroom
    try:
        new = pitroom.refill(pr, log)
        if new:
            import json
            pr.track["pit"]["stalls"] = json.loads(json.dumps(new, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))
            for f in (pr.p("source", "track.json"), pr.p("track.json")):
                write_json(f, pr.track)
    except Exception as e:                                       # never a reason to lose an import: the build checks every stall again
        log(f"pit stalls: left as they were ({type(e).__name__}: {e})")
    return pr


def import_nr2003(folder, project_folder, pid, log=print):
    from .nr2003.importer import import_nr2003 as nr_import
    from . import convert_v1
    from ..core.store import Store
    folder = os.path.abspath(folder)
    t0 = time.time()
    scratch = os.path.join(project_folder, "cache", "v1import")
    v1 = nr_import(_V1Store(scratch), folder, pid=pid, log=log)
    store = Store(os.path.join(project_folder, "store"))
    scene, track, settings, report, d = convert_v1.convert(scratch, store, kind="nr2003", log=log)
    # read by the corrected reader: check X-08 goes by this note, not only by the version number (a build whose version.txt still
    # said 1.0.4 asked every new import to read its textures again)
    settings = dict(settings or {}, nr2003_textures=2, nr2003_walls=1)
    info = {"importer": "nr2003 (v1 reader + convert_v1)", "studio": __version__, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - t0, 1), "report": report, "files": source_files(folder)}
    pr = Project.create(project_folder, pid, d.get("name") or pid, source=d.get("source"), scene=scene, track=track,
                        settings=settings, import_info=info)
    shutil.rmtree(scratch, ignore_errors=True)
    return stalls_with_room(pr, log)


def import_ac(folder, project_folder, pid, layout=None, log=print):
    from .ac.importer2 import import_ac as ac_import
    from ..core.store import Store
    folder = os.path.abspath(folder)
    t0 = time.time()
    os.makedirs(project_folder, exist_ok=True)
    store = Store(os.path.join(project_folder, "store"))
    name, scene, track, settings, report = ac_import(store, folder, layout=layout, log=log)
    info = {"importer": "ac (importer2)", "studio": __version__, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - t0, 1), "report": report, "files": source_files(folder)}
    pr = Project.create(project_folder, pid, name, source={"kind": "ac", "path": folder, "layout": layout}, scene=scene,
                        track=track, settings=settings, import_info=info)
    return stalls_with_room(pr, log)
