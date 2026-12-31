"""Heat 5 Track Studio 2 backend: a local HTTP server (127.0.0.1 only) serving the editor (web/) and a JSON API.

The server is the only writer of a project: the page sends operations ({label, ch}), never whole documents. Undo / redo run
here and answer with the operation so the page can play it on its own copy. Long work (imports, builds) runs as jobs whose
log the page polls.
"""
import io
import json
import mimetypes
import os
import re
import struct
import threading
import time
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__, paths
from .core import machine, validate
from .core.project import Project, ProjectError, StaleError, LockedError
from .core.fsutil import read_json

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
# fixed types: Windows' registry often maps .js to text/plain, which browsers refuse for ES modules
MIME = {".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".html": "text/html; charset=utf-8",
        ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg", ".svg": "image/svg+xml",
        ".bin": "application/octet-stream", ".txt": "text/plain; charset=utf-8"}
BROWSE_HOOK = None          # set by app.py: fn(kind, title, start) -> path or ""
SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
SAFE_REF = re.compile(r"^[0-9a-f]{40}\.[A-Za-z0-9]{1,5}$")
PREVIEW_SIZES = (256, 512, 1024, 2048)


# ---------------------------------------------------------------- jobs
from .core.scene import CATEGORIES as SC_CATEGORIES


class Job:
    _n = 0

    def __init__(self, title):
        Job._n += 1
        self.id = f"j{Job._n}"
        self.title, self.lines, self.status, self.result, self.error = title, [], "running", None, None
        self.started = time.time()
        self.cancel = threading.Event()

    def log(self, *a):
        for line in " ".join(str(x) for x in a).splitlines() or [""]:
            self.lines.append(line)
        if len(self.lines) > 20000:
            del self.lines[:5000]

    def view(self, since=0):
        return {"id": self.id, "title": self.title, "status": self.status, "error": self.error, "result": self.result,
                "lines": self.lines[since:], "next": len(self.lines), "seconds": round(time.time() - self.started, 1)}


JOBS = {}


def run_job(title, fn):
    job = Job(title)
    JOBS[job.id] = job

    def target():
        try:
            with machine.Background():             # behind whatever else runs on the PC, and no sleep mode half way
                job.result = fn(job)
            job.status = "done"
        except MemoryError as e:   # the limit of machine.guard(): the step stops, the PC does not
            job.error = machine.out_of_memory(e)
            job.log(traceback.format_exc())
            job.status = "failed"
        except Exception as e:     # reported to the page; the server stays up
            job.error = f"{type(e).__name__}: {e}"
            job.log(traceback.format_exc())
            job.status = "failed"
    threading.Thread(target=target, daemon=True).start()
    return job


# ---------------------------------------------------------------- projects
OPEN = {}                   # id -> Project (opened for writing, lock held)
_OPEN_LOCK = threading.Lock()


USED_BEFORE = os.path.exists(os.path.join(paths.APP_DIR, "library_cache.json"))      # at the start: this PC has run a studio before


def projects_dir():
    return paths.get("projects_dir")


def project_folder(pid):
    if not SAFE_ID.match(pid or ""):
        raise ProjectError(f"bad project id {pid!r}")
    return os.path.join(projects_dir(), pid)


def get_project(pid, take_over=False):
    with _OPEN_LOCK:
        pr = OPEN.get(pid)
        if pr is None:
            pr = Project.open(project_folder(pid), take_over=take_over)
            OPEN[pid] = pr
        return pr


def close_project(pid):
    with _OPEN_LOCK:
        pr = OPEN.pop(pid, None)
    if pr:
        pr.close()


def close_all():
    for pid in list(OPEN):
        try:
            close_project(pid)
        except Exception:
            pass


def _built(folder):
    """Built at least once (the in-game track id was pinned by the first build)."""
    return os.path.exists(os.path.join(folder, "build", "track_id.txt"))


def project_cards():
    from . import myprojects as MP
    return MP.cards(projects_dir(), OPEN, _built)


def new_project_id(name):
    base = re.sub(r"[^a-z0-9]+", "", (name or "track").lower())[:24] or "track"
    pid, n = base, 2
    while os.path.exists(os.path.join(projects_dir(), pid)):
        pid, n = f"{base}{n}", n + 1
    return pid


def library(refresh=False):
    s = paths.load()
    cache = os.path.join(paths.APP_DIR, "library_cache.json")
    if refresh and os.path.exists(cache):
        os.remove(cache)
    from .sources import library as L
    return L.scan(ac_extra=s.get("ac_extra_dirs") or [], nr_roots=s.get("nr2003_roots") or [],
                  project_dirs=[projects_dir(), s.get("v1_projects_dir") or ""], cache_file=cache)


PREVIEW_GB = 2.5            # what a track's pictures may take on the graphics card (4 GB cards are common)
_PREVIEW_CAP = {}


def preview_cap(pr):
    """The longest side of the editor's pictures for this project: 2048, smaller on a track with so many large ones that they would fill
    the graphics card. The build always takes the full ones."""
    refs = sorted({r for m in (pr.scene.get("materials") or {}).values() for r in (m.get("tex") or {}).values() if r})
    key = (pr.folder, len(refs))
    if key not in _PREVIEW_CAP:
        from PIL import Image
        size = []
        for r in refs:
            try:
                with Image.open(pr.store.path("tex", r)) as im:             # reads the header only
                    size.append(im.size)
            except Exception:                                               # an odd kind: as if it were a large one
                size.append((1024, 1024))
        need = lambda c: sum(w * h * min(1.0, c / max(w, h, 1)) ** 2 for w, h in size) * 4 * 4 / 3 / 2 ** 30
        _PREVIEW_CAP[key] = next((c for c in (2048, 1024) if need(c) <= PREVIEW_GB), 512)
    return _PREVIEW_CAP[key]


def texture_preview(pr, ref, size, ch=None):
    """Browser-ready PNG of a store texture (dds / tga decoded), longest side <= size; cached in cache/preview.
    ch: None = as stored (RGBA kept), "rgb" = colour only (AC uses alpha as data on opaque materials: a browser that
    premultiplies would darken or lose the colour), "a" = the alpha channel alone as grey (layer masks), as v1 did."""
    size = min(PREVIEW_SIZES, key=lambda s: abs(s - size))
    ch = ch if ch in ("rgb", "a") else None
    out = pr.p("cache", "preview", f"{ref.split('.')[0]}_{size}{'_' + ch if ch else ''}.png")
    if os.path.exists(out):
        return out
    from PIL import Image
    from .core import teximg
    src = pr.store.path("tex", ref)
    im = teximg.open_file(src)
    if im.mode not in ("RGB", "RGBA"):
        im = im.convert("RGBA")
    if ch == "rgb":
        im = im.convert("RGB")
    elif ch == "a":
        im = im.getchannel("A") if im.mode == "RGBA" else Image.new("L", im.size, 255)
    if max(im.size) > size:
        k = size / max(im.size)
        wh = (max(1, round(im.width * k)), max(1, round(im.height * k)))
        if im.mode == "RGBA":
            # colour and alpha apart: Pillow resizes RGBA premultiplied, which turns opaque materials whose texture
            # alpha is 0 (AC sand_trap.dds: alpha unused) black
            rgb = im.convert("RGB").resize(wh, Image.LANCZOS)
            rgb.putalpha(im.getchannel("A").resize(wh, Image.LANCZOS))
            im = rgb
        else:
            im = im.resize(wh, Image.LANCZOS)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    buf = io.BytesIO()
    im.save(buf, "PNG", compress_level=1)
    tmp = out + f".{threading.get_ident()}.part"
    with open(tmp, "wb") as f:
        f.write(buf.getvalue())
    os.replace(tmp, out)
    return out


def scene_counts(scene):
    n = scene.get("nodes", {})
    return {"nodes": len(n), "meshes": sum(1 for x in n.values() if x.get("kind") == "mesh"),
            "materials": len(scene.get("materials", {}))}


# ---------------------------------------------------------------- structure edits (built here: they need the whole tree)
def _top_level(nodes, ids):
    """Drop ids whose ancestor is also in the list (moving a group moves its children)."""
    s = set(ids)
    out = []
    for i in ids:
        p = nodes[i]["parent"]
        while p is not None and p not in s:
            p = nodes[p]["parent"]
        if p is None and i not in out:
            out.append(i)
    return out


def structure_op(pr, what, body):
    from .core import scene as SC
    from .core import docpath as DP
    import copy
    sc = pr.scene
    nodes = sc["nodes"]
    ids = [i for i in (body.get("ids") or []) if i in nodes]
    if what == "group":
        ids = _top_level(nodes, ids)
        if not ids:
            raise ProjectError("nothing to group")
        name = str(body.get("name") or "Group")
        ch, gid = SC.ch_group(sc, ids, name)
        return f"Group {len(ids)} object{'s' if len(ids) != 1 else ''} as {name}", ch, {"select": [gid]}
    if what == "ungroup":
        gid = body.get("id")
        g = nodes.get(gid)
        if not g or g["kind"] != "group":
            raise ProjectError("select a group to ungroup")
        tmp = copy.deepcopy(sc)
        ch = []
        kids = list(g["children"])
        for k in kids:
            sub = SC.ch_reparent(tmp, k, g["parent"], keep_world=True)
            for c in sub:
                DP.put(tmp, c["path"], c["new"])
            ch += sub
        par_list = tmp["roots"] if g["parent"] is None else tmp["nodes"][g["parent"]]["children"]
        ch.append({"doc": "scene", "path": ["roots"] if g["parent"] is None else ["nodes", g["parent"], "children"],
                   "new": [x for x in par_list if x != gid]})
        ch.append({"doc": "scene", "path": ["nodes", gid]})          # removed (undo puts it back)
        return f"Ungroup {g['name']}", ch, {"select": kids}
    if what == "reparent":
        target = body.get("parent")
        if target is not None and target not in nodes:
            raise ProjectError("no such group")
        ids = _top_level(nodes, ids)
        tmp = copy.deepcopy(sc)
        ch = []
        for i in ids:
            sub = SC.ch_reparent(tmp, i, target, keep_world=True)
            for c in sub:
                DP.put(tmp, c["path"], c["new"])
            ch += sub
        tname = nodes[target]["name"] if target else "the top level"
        return f"Move {len(ids)} object{'s' if len(ids) != 1 else ''} into {tname}", ch, {"select": ids}
    if what == "duplicate":
        ids = _top_level(nodes, ids)
        if not ids:
            raise ProjectError("nothing to duplicate")
        ch, new_tops = [], []
        kids_added = {}

        def copy_sub(nid, parent):
            n = copy.deepcopy(nodes[nid])
            nn = SC.new_id()
            n.update(id=nn, parent=parent, children=[], src={"kind": "copy", "ref": nid})
            n["tags"] = dict(n.get("tags") or {}, copy_of=nid)
            n["tags"].pop("v1_id", None)
            kid_ids = [copy_sub(k, nn) for k in nodes[nid]["children"]]
            n["children"] = kid_ids
            ch.append({"doc": "scene", "path": ["nodes", nn], "new": n})
            return nn
        for i in ids:
            par = nodes[i]["parent"]
            nn = copy_sub(i, par)
            # the copy goes right after the original
            ch[-1]["new"]["name"] = nodes[i]["name"] + " copy"
            lst = kids_added.get(par)
            if lst is None:
                lst = list(sc["roots"] if par is None else nodes[par]["children"])
            lst.insert(lst.index(i) + 1, nn)
            kids_added[par] = lst
            new_tops.append(nn)
        for par, lst in kids_added.items():
            ch.append({"doc": "scene", "path": ["roots"] if par is None else ["nodes", par, "children"], "new": lst})
        return f"Duplicate {len(ids)} object{'s' if len(ids) != 1 else ''}", ch, {"select": new_tops}
    raise ProjectError(what)


# ---------------------------------------------------------------- track tools (need the collision meshes)
def track_tool(pr, body):
    from .core import physics as PH
    from . import geometry as G
    tr = pr.track
    tool = body.get("tool")
    if tool == "drape_all":
        ch, moved = [], 0

        def set_(path, old, new):
            if new != old:
                ch.append({"doc": "track", "path": path, "old": old, "new": new})
        line = tr.get("line") or {}
        if line.get("points"):
            new, m = PH.drape(pr, line["points"]); moved += m
            set_(["line", "points"], line["points"], new)
        pit = tr.get("pit") or {}
        if pit.get("lane"):
            new, m = PH.drape(pr, pit["lane"]); moved += m
            set_(["pit", "lane"], pit["lane"], new)
        for path, items in ((["pit", "stalls"], pit.get("stalls") or []), (["grid"], tr.get("grid") or [])):
            if items:
                pts, m = PH.drape(pr, [s["p"] for s in items]); moved += m
                set_(path, items, [dict(s, p=p) for s, p in zip(items, pts)])
        sf = tr.get("sf") or {}
        if sf.get("l") and sf.get("r"):
            pts, m = PH.drape(pr, [sf["l"], sf["r"]]); moved += m
            set_(["sf"], sf, dict(sf, l=pts[0], r=pts[1]))
        gates = tr.get("gates") or []
        if gates:
            pts, m = PH.drape(pr, [p for g in gates for p in (g["a"], g["b"])]); moved += m
            set_(["gates"], gates, [dict(g, a=pts[2 * i], b=pts[2 * i + 1]) for i, g in enumerate(gates)])
        if PH.surface_grid(pr) is None:
            raise ProjectError("no collision surfaces in this project to settle onto")
        return f"Settle the track lines onto the road ({moved} points)", ch, {"moved": moved}
    if tool == "measure_widths":
        L = tr.get("line") or {}
        if len(L.get("points") or []) < 3:
            raise ProjectError("no racing line")
        left, right, n, off = PH.measure_widths(pr, L["points"], L.get("left"), L.get("right"))
        ch = [{"doc": "track", "path": ["line", k], "old": L.get(k), "new": v} for k, v in (("left", left), ("right", right))
              if v != L.get(k)]
        for c in ch:
            if c["old"] is None:
                c.pop("old")
        return f"Measure the racing surface edges ({n} points)", ch, {"changed": n, "off_road": len(off)}
    if tool == "fill_stalls":
        pit = tr.get("pit") or {}
        count = int(body.get("count") or 40)
        if len(pit.get("stalls") or []) < 2:
            raise ProjectError("fill needs at least 2 stalls to set the row (place two first)")
        from . import pitroom
        new = G.fill_stalls(pit.get("lane") or [], pit.get("stalls") or [], count=count, side=pit.get("side"), room=pitroom.of_project(pr))
        new = json.loads(json.dumps(new, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))
        return f"Fill pit stalls to {count}", [{"doc": "track", "path": ["pit", "stalls"], "old": pit.get("stalls"), "new": new}], {}
    if tool == "auto_gates":
        from . import limits as LM
        view = PH.PhysView(pr)
        gates = LM.auto_gates(view, tolerance=float(body.get("tolerance") or pr.settings.get("cut_tolerance") or 0.5),
                              penalty=float(body.get("penalty") or pr.settings.get("cut_penalty") or 2.0))
        keep = [g for g in (tr.get("gates") or []) if not g.get("auto")]        # hand-placed gates stay
        new = keep + gates
        return f"Automatic cut gates ({len(gates)})", [{"doc": "track", "path": ["gates"], "old": tr.get("gates") or [],
                                                        "new": new}], {"count": len(gates)}
    from .core import shapetools as ST
    if tool in ST.TOOLS:
        try:
            return ST.TOOLS[tool](pr, body)
        except ST.ToolError as e:
            raise ProjectError(str(e)) from None
    raise ProjectError(f"unknown track tool {tool!r}")


# ---------------------------------------------------------------- jobs: import / build
def job_import(body):
    kind, folder, layout = body.get("kind"), body.get("path"), body.get("layout")
    if kind not in ("ac", "nr2003") or not folder or not os.path.isdir(folder):
        raise ProjectError("import needs kind ac / nr2003 and an existing track folder")
    pid = body.get("id") or new_project_id(body.get("name") or os.path.basename(folder.rstrip("\\/")) + (layout or ""))
    if not SAFE_ID.match(pid):
        raise ProjectError(f"bad project id {pid!r}")
    dest = project_folder(pid)
    if os.path.exists(os.path.join(dest, "project.json")):
        raise ProjectError(f"project {pid} already exists")

    def work(job):
        from .importers import run
        job.log(f"Importing {folder}" + (f" layout {layout}" if layout else "") + f" as project {pid}")
        if kind == "ac":
            pr = run.import_ac(folder, dest, pid, layout=layout, log=job.log)
        else:
            pr = run.import_nr2003(folder, dest, pid, log=job.log)
        c = scene_counts(pr.scene)
        pr.close()
        job.log(f"Done: {c['nodes']} nodes, {c['meshes']} meshes, {c['materials']} materials")
        return {"id": pid}
    return run_job(f"Import {os.path.basename(folder)}", work)


def job_build(pid, body):
    pr = get_project(pid)
    pr.flush()

    def work(job):
        from . import h5build as B
        fj = FIT_JOBS.get(pid)
        if fj is not None and fj.status == "running":
            job.log("waiting for the collision check that is still running (the build reuses it)...")
            while fj.status == "running":
                if job.cancel.is_set():
                    raise RuntimeError("stopped by the user")
                time.sleep(0.5)
        try:
            res = B.build(pr, steps=body.get("steps"), log=job.log, cancel=job.cancel, check=not body.get("skip_checks"),
                          full=bool(body.get("full")))
        except B.Blocked as e:
            job.log("The build was stopped before it started:")
            for f in e.findings:
                job.log(f"  [{f.get('rule')}] {f.get('title')}: {f.get('text')}")
            raise
        return res
    return run_job(f"Build {pid}", work)


def job_batch_import(items):
    """Several Track Library entries imported one after the other in one job (a failed one is reported, the rest go on)."""
    items = [i for i in items or [] if isinstance(i, dict)]
    if not items:
        raise ProjectError("nothing selected to import")
    plan = []
    taken = set()
    for it in items:
        kind, folder, layout = it.get("kind"), it.get("path"), it.get("layout") or None
        if kind not in ("ac", "nr2003") or not folder or not os.path.isdir(folder):
            raise ProjectError(f"can't import {folder!r}")
        pid = new_project_id((it.get("name") or os.path.basename(folder.rstrip("\\/"))) + (layout or ""))
        while pid in taken:
            pid += "b"
        taken.add(pid)
        plan.append((kind, folder, layout, pid))

    def work(job):
        from .importers import run
        done, failed = [], []
        for k, (kind, folder, layout, pid) in enumerate(plan, 1):
            if job.cancel.is_set():
                job.log("Stopped.")
                break
            job.log(f"== {k} / {len(plan)}: {os.path.basename(folder)}" + (f" ({layout})" if layout else "") + f" -> {pid}")
            try:
                dest = project_folder(pid)
                pr = run.import_ac(folder, dest, pid, layout=layout, log=job.log) if kind == "ac" else \
                    run.import_nr2003(folder, dest, pid, log=job.log)
                pr.close()
                done.append(pid)
            except Exception as e:
                job.log(f"FAILED: {type(e).__name__}: {e}")
                failed.append({"path": folder, "layout": layout, "error": str(e)})
        job.log(f"Imported {len(done)} of {len(plan)}" + (f", {len(failed)} failed" if failed else ""))
        return {"imported": done, "failed": failed}
    return run_job(f"Import {len(plan)} tracks", work)


def job_batch_build(ids):
    """Several projects built one after the other; a blocked or failed build is reported and the next one starts."""
    ids = [i for i in ids or [] if isinstance(i, str) and SAFE_ID.match(i)]
    if not ids:
        raise ProjectError("nothing selected to build")

    def work(job):
        from . import h5build as B
        done, failed = [], []
        for k, pid in enumerate(ids, 1):
            if job.cancel.is_set():
                job.log("Stopped.")
                break
            job.log(f"==== {k} / {len(ids)}: {pid}")
            try:
                pr = get_project(pid)
                pr.flush()
                res = B.build(pr, log=job.log, cancel=job.cancel)
                done.append({"id": pid, "zip": (res or {}).get("zip") if isinstance(res, dict) else None})
            except B.Blocked as e:
                job.log(f"BLOCKED: {e}")
                failed.append({"id": pid, "error": str(e)})
            except Exception as e:
                job.log(f"FAILED: {type(e).__name__}: {e}")
                failed.append({"id": pid, "error": str(e)})
        job.log(f"Built {len(done)} of {len(ids)}" + (f", {len(failed)} failed" if failed else ""))
        return {"built": done, "failed": failed}
    return run_job(f"Build {len(ids)} tracks", work)


def all_builds():
    """Every studio mod in the finished-tracks folder, newest first."""
    from . import h5build as B
    names = {c["id"]: c["name"] for c in project_cards()}
    out = [dict(m, project_name=names.get(m.get("project")) or m["name"]) for m in B.built_mods()]
    out.sort(key=lambda z: z.get("built") or "", reverse=True)
    return out


def _line_project(name):
    """The folder of the project a finished track was built from (None when it is not on this PC)."""
    from .h5 import lineedit as LE, modfolder as MF
    pid = (MF._ours(LE.zip_path(name)) or {}).get("project")
    d = os.path.join(projects_dir(), pid) if pid and SAFE_ID.match(pid) else None
    return d if d and os.path.isdir(d) else None


def job_line_save(rfile, length):
    """The line editor's save: u32 json length, json, then the new bytes. Kept in a file first (a track can be hundreds of MB)."""
    import tempfile
    from .h5 import lineedit as LE
    os.makedirs(paths.get("work_dir"), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="lineedit_", suffix=".tmp", dir=paths.get("work_dir"))
    try:
        with os.fdopen(fd, "wb") as f:
            left = length
            while left:
                b = rfile.read(min(left, 1 << 20))
                if not b:
                    raise ProjectError("the save arrived incomplete: nothing was changed")
                f.write(b)
                left -= len(b)
        with open(tmp, "rb") as f:
            n = struct.unpack("<I", f.read(4))[0]
            head = json.loads(f.read(n))
        name = str(head.get("name") or "")
        LE.zip_path(name)
    except BaseException:
        os.remove(tmp)
        raise

    def work(job):
        try:
            return LE.save(name, head, tmp, 4 + n, _line_project(name), job.log)
        finally:
            os.remove(tmp)
    return run_job(f"Save {name[:-4]}", work)


def desktop_shortcut():
    """"Heat 5 Track Studio" on the user's desktop (also one kept in OneDrive), to this studio's exe. One there already is set to this studio."""
    import subprocess
    exe = next((p for p in (os.path.join(paths.STUDIO_ROOT, "Heat 5 Track Studio" + e) for e in (".exe", ".bat")) if os.path.isfile(p)), None)
    if os.name != "nt" or not exe:
        raise ProjectError("Heat 5 Track Studio.exe is not in the studio's folder: there is nothing to make a shortcut to")
    ps = ("$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; $p=Join-Path ([Environment]::GetFolderPath('Desktop')) 'Heat 5 Track Studio.lnk'; "
          "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($p); $s.TargetPath=$env:H5TS_EXE; $s.WorkingDirectory=$env:H5TS_ROOT; "
          "if (Test-Path -LiteralPath $env:H5TS_ICON) { $s.IconLocation=$env:H5TS_ICON }; $s.Description='Heat 5 Track Studio'; $s.Save(); $p")
    env = dict(os.environ, H5TS_EXE=exe, H5TS_ROOT=paths.STUDIO_ROOT, H5TS_ICON=os.path.join(paths.STUDIO_ROOT, "setup", "icon.ico"))
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], capture_output=True, env=env, timeout=30, creationflags=0x08000000)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ProjectError(f"Windows did not make the shortcut: {e}") from None
    p = r.stdout.decode("utf-8", "replace").strip()
    if r.returncode or not os.path.isfile(p):
        raise ProjectError("Windows did not make the shortcut. Right-click Heat 5 Track Studio.exe instead: Send to > Desktop.")
    return p


def reveal(path):
    """Show a built mod / zip (or a project file) in Explorer: only inside the projects or the finished-tracks folder."""
    p = os.path.abspath(path or "")
    roots = [os.path.abspath(projects_dir()), os.path.abspath(paths.output_dir())]
    if not os.path.exists(p) or not any(os.path.commonpath([r, p]) == r for r in roots if os.path.isdir(r)):
        raise ProjectError("that's not a file in the projects or finished-tracks folder")
    import subprocess
    if os.name == "nt":
        subprocess.Popen(["explorer", p] if p in roots else ["explorer", "/select,", p])
    return True


def detect_source(path):
    """Which game is this track (folder or archive) from? -> {kind: 'nr2003' | 'ac' | None, path, name, layouts, why}.
    Folders that only wrap the real track folder (an unzipped download, content/tracks/<name>) are looked into, up to 6 levels.
    An archive not unpacked yet answers {archive: path}: the page then runs the unpack job."""
    from . import archives
    raw = os.path.abspath((path or "").strip().strip('"'))
    if archives.is_archive(raw):
        dest = archives.target_for(raw, paths.get("work_dir"))
        if not os.path.exists(os.path.join(dest, ".ts_unpacked")):
            return {"kind": None, "archive": raw, "why": "A track download: the studio unpacks it first (a copy in its work folder)."}
        r = detect_source(dest)
        r["from_archive"] = raw
        return r
    p0 = raw
    if os.path.isfile(p0):
        p0 = os.path.dirname(p0)
    if not os.path.isdir(p0):
        return {"kind": None, "why": "That file or folder does not exist."}

    def probe(p):
        try:
            names = os.listdir(p)
        except OSError:
            return None
        low = [n.lower() for n in names]
        if ("track.ini" in low and any(n.endswith(".ptf") for n in low)) or \
                any(n.endswith(".dat") for n in low) and ("track.ini" in low or any(n.endswith((".ptf", ".lp", ".cam")) for n in low)):
            name = os.path.basename(p)
            ini = next((n for n in names if n.lower() == "track.ini"), None)
            if ini:
                from .importers.nr2003 import ini as NRINI
                m = re.search(r"^\s*track_name\s*=\s*(.+?)\s*(;.*)?$", NRINI.read_text(os.path.join(p, ini)), re.M | re.I)
                if m:
                    name = m.group(1).strip()
            return {"kind": "nr2003", "path": p, "label": "NASCAR Racing 2003 track", "name": name, "layouts": []}
        if "data.acd" in low or os.path.exists(os.path.join(p, "ui", "ui_car.json")):
            return None                                   # an Assetto Corsa car, not a track
        kn5 = any(n.endswith(".kn5") for n in low)
        models = any(n.startswith("models") and n.endswith(".ini") for n in low)
        if models or (kn5 and ("ui" in low or "data" in low or "ai" in low)):
            name = os.path.basename(p)
            lay = sorted({n[7:-4] for n in names if n.lower().startswith("models_") and n.lower().endswith(".ini")})
            for ui in [os.path.join(p, "ui", "ui_track.json")] + [os.path.join(p, "ui", l, "ui_track.json") for l in lay]:
                if os.path.exists(ui):
                    m = re.search(r'"name"\s*:\s*"([^"]+)"', open(ui, encoding="utf-8", errors="replace").read())
                    if m:
                        name = m.group(1)
                        break
            return {"kind": "ac", "path": p, "label": "Assetto Corsa track", "name": name, "layouts": lay}
        return None

    hit = probe(p0)
    if not hit:
        hits, level, seen = [], [p0], 0
        for _ in range(6):
            nxt = []
            for d_ in level:
                try:
                    subs = sorted(n for n in os.listdir(d_) if os.path.isdir(os.path.join(d_, n)) and not n.startswith("."))
                except OSError:
                    continue
                for n in subs:
                    sp = os.path.join(d_, n)
                    seen += 1
                    h_ = probe(sp)
                    if h_:
                        hits.append(h_)
                    else:
                        nxt.append(sp)
            if hits or seen > 3000:
                break
            level = nxt
        if len(hits) == 1:
            hit = hits[0]
        elif len(hits) > 1:
            return {"kind": None, "why": f"This holds {len(hits)} tracks. Pick one:",
                    "choices": [{"path": h_["path"], "name": h_["name"], "label": h_["label"]} for h_ in hits[:40]]}
    if not hit:
        try:
            here = sorted(n for n in os.listdir(p0) if not n.startswith("."))
            exe = next((n for n in here if n.lower().endswith(".exe")), None) if len(here) <= 6 else None      # not a full Downloads folder
        except OSError:
            exe = None
        if exe:
            return {"kind": None, "why": f"This download is an installer ({exe}), not the track's files. The studio never runs programs: "
                                         "look for a .zip or .rar of the track, or open the folder an installed copy is in."}
        return {"kind": None, "why": "No track found here. An NR2003 track folder has a .dat file and track.ini; "
                                     "an Assetto Corsa track folder has .kn5 files and a models.ini or ui folder."}
    return hit


def job_unpack(path):
    def work(job):
        from . import archives
        dest = archives.extract(path, paths.get("work_dir"), log=job.log)
        r = detect_source(dest)
        r["from_archive"] = path
        if r.get("kind"):
            job.log(f"found: {r['label']} {r['name']}")
        return r
    return run_job(f"Unpack {os.path.basename(path)}", work)


def job_bring(folder, ids):
    from . import myprojects as MP
    return run_job("Bring projects over", lambda job: {"ids": MP.bring(folder, ids, projects_dir(), log=job.log)})


def old_projects():
    """Projects of the first Heat 5 Track Studio not brought over yet (home page)."""
    root = paths.get("v1_projects_dir")
    if not root or not os.path.isdir(root):
        return []
    done = set()
    for c in project_cards():
        h = read_json(os.path.join(project_folder(c["id"]), "project.json")) or {}
        if h.get("migrated_from"):
            done.add(os.path.normcase(os.path.abspath(h["migrated_from"])))
    out = []
    for n in sorted(os.listdir(root)):
        f = os.path.join(root, n)
        d = read_json(os.path.join(f, "project.json"))
        if not isinstance(d, dict) or os.path.normcase(os.path.abspath(f)) in done:
            continue
        src = d.get("source") or {}
        out.append({"folder": f, "id": n, "name": d.get("name") or n, "kind": src.get("kind"),
                    "source_ok": bool(src.get("path")) and os.path.isdir(src.get("path"))})
    return out


def job_migrate(folder):
    """A project of the first Heat 5 Track Studio -> a project here (the old folder is only read; importers/migrate.py)."""
    old_root = paths.get("v1_projects_dir")
    f = os.path.abspath(folder)
    if not old_root or os.path.commonpath([os.path.abspath(old_root), f]) != os.path.abspath(old_root) or \
            not os.path.isfile(os.path.join(f, "project.json")):
        raise ProjectError("not a project of the first Heat 5 Track Studio")
    d = read_json(os.path.join(f, "project.json")) or {}
    pid = new_project_id(d.get("name") or os.path.basename(f))

    def work(job):
        from .importers import migrate as MG
        job.log(f"Bringing over {f} as project {pid}")
        pr = MG.migrate(f, project_folder(pid), pid, log=job.log)
        pr.close()
        return {"id": pid}
    return run_job(f"Bring over {os.path.basename(f)}", work)


FIT_JOBS = {}


def donor_fit(pid):
    """Build step: the base tracks ranked for this project (+ the one the build will use)."""
    from .h5 import donors as DN
    from .core.h5rules import project_dict
    from .core.validate import Ctx
    pr = get_project(pid)
    d = project_dict(Ctx(pr))
    from . import h5build as B
    fit = DN.pick(d)
    choice = pr.settings.get("h5_donor_choice") or ""
    try:
        use, why, known = B.base_for_page(pr, d)
    except Exception:
        use, why, known = None, None, True
    checking = False
    if not known:
        # measure this track's collision in the background (the next build reuses it), then the page shows the base the build uses
        j = FIT_JOBS.get(pid)
        if j is None or j.status != "running":
            if j is not None and j.status == "failed":
                known = True                       # don't loop on a failing measure: the build reports it
            else:
                def work(job):
                    return B.build(pr, steps=["collision"], log=job.log, cancel=job.cancel, check=False)
                FIT_JOBS[pid] = run_job(f"Measure collision {pid}", work)
                checking = True
        else:
            checking = True
    if why and use:
        for x in fit["ranked"]:
            if x["id"] == use and "too few" not in why:
                x["why_build"] = why
    pit = None
    if use:
        try:
            t = DN.entry(use)
            pit = {"stalls": t.get("stalls"), "banner": t.get("banner"), "pace_stall": t.get("pace_stall"), "name": t.get("display")}
        except KeyError:
            pass
    bad = DN.choice_problem(d)                 # a choice that can't be used: the page says so instead of "your choice"
    return {"best": fit["best"], "use": use, "ranked": fit["ranked"], "choice": choice, "pit": pit, "checking": checking,
            "why": why, "choice_problem": bad["text"] if bad else None}


def ai_info(pid):
    """AI step: the base track's own AI values and the slot.txt lines the tuning writes."""
    from .h5 import aitune, donors as DN
    from .core.h5rules import project_dict
    from .core.validate import Ctx
    pr = get_project(pid)
    d = project_dict(Ctx(pr))
    try:
        did = DN.resolve(d)
    except Exception:
        did = None
    out = aitune.describe(d, did or "")
    out["base"]["id"] = did
    out["base"]["name"] = DN.entry(did)["display"] if did else None
    out["presets"] = aitune.PRESETS
    out["limits"] = aitune.LIMITS
    from .h5 import corners
    out["corners"] = corners.info(pr.track, pr.settings or {})
    return out


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "H5TrackStudio2/" + __version__

    def log_message(self, fmt, *args):     # quiet
        pass

    def _send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, separators=(",", ":")).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {"Cache-Control": "no-store"}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _file(self, path, ctype=None, cache=False):
        if not os.path.isfile(path):
            return self._send(404, {"error": "not found"})
        with open(path, "rb") as f:
            data = f.read()
        ext = os.path.splitext(path)[1].lower()
        self._send(200, data, ctype or MIME.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream",
                   {"Cache-Control": "max-age=31536000, immutable"} if cache else None)

    def _meshes(self, pr, refs):
        """Many meshes in one response: u32 count, then per mesh [u32 ref length, ref, u32 byte length, TSM bytes, pad to 4]."""
        parts = [struct.pack("<I", len(refs))]
        for ref in refs:
            b = ref.encode()
            data = b""
            if SAFE_REF.match(ref) and pr.store.has("mesh", ref):
                data = pr.store.get("mesh", ref)
            head = struct.pack("<I", len(b)) + b
            head += b"\0" * (-len(head) % 4)
            parts += [head, struct.pack("<I", len(data)), data, b"\0" * (-len(data) % 4)]
        body = b"".join(parts)
        self._send(200, body, "application/octet-stream")

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def _guard(self, fn):
        try:
            fn()
        except StaleError as e:
            self._send(409, {"error": str(e), "stale": True})
        except LockedError as e:
            self._send(423, {"error": str(e), "locked": True})
        except ProjectError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()})

    def _route(self):
        u = urllib.parse.urlparse(self.path)
        return [urllib.parse.unquote(x) for x in u.path.strip("/").split("/") if x], urllib.parse.parse_qs(u.query)

    def _get(self):
        parts, q = self._route()
        if not parts or parts[0] != "api":
            rel = "/".join(parts) or "index.html"
            if rel == "lineeditor/editor.html":      # the page as its author made it, plus the studio's part that hands it the track
                page = open(os.path.join(WEB, "lineeditor", "editor.html"), encoding="utf-8").read()
                cut = page.rindex("</body>")
                return self._send(200, page[:cut] + '<script src="/lineeditor/bridge.js"></script>\n' + page[cut:], "text/html; charset=utf-8")
            full = os.path.normpath(os.path.join(WEB, rel))
            if not full.startswith(os.path.normpath(WEB) + os.sep):
                return self._send(403, {"error": "forbidden"})
            return self._file(full)
        a = parts[1:]
        if a == ["status"]:
            return self._send(200, {"version": __version__, "projects_dir": projects_dir(), "check": paths.check(), "paths": paths.summary()})
        if a == ["whats_new"]:
            from . import whatsnew as WN
            return self._send(200, dict(WN.view(), new_user=WN.never_seen() and not (USED_BEFORE or paths._saved() or project_cards())))
        if a and a[0] == "lineedit":
            from .h5 import lineedit as LE
            name = (q.get("zip") or [""])[0]
            try:
                if a[1:] == ["info"]:
                    return self._send(200, LE.info(name, _line_project(name)))
                if a[1:] == ["data"]:
                    return self._send(200, LE.read_range(LE.zip_path(name), int(q["start"][0]), int(q["end"][0]), q["stamp"][0]), "application/octet-stream")
            except LE.LineEditError as e:
                raise ProjectError(str(e)) from None
        if a == ["projects"]:
            return self._send(200, project_cards())
        if a == ["projects", "elsewhere"]:
            from . import myprojects as MP
            f = (q.get("folder") or [""])[0]
            return self._send(200, {"mine": projects_dir(), "found": MP.others(projects_dir(), f or None)})
        if a == ["library"]:
            return self._send(200, library(refresh=bool(q.get("refresh"))))
        if a == ["library", "preview"]:
            p = (q.get("path") or [""])[0]
            if not p.lower().endswith(".png") or not os.path.isfile(p):
                return self._send(404, {"error": "not found"})
            return self._file(p, cache=True)
        if a == ["builds"]:
            return self._send(200, {"builds": all_builds()})
        if a == ["oldprojects"]:
            return self._send(200, {"projects": old_projects()})
        if a == ["presets"]:
            from .core import presets as PS
            return self._send(200, {"presets": PS.list_presets(), "keys": list(PS.KEYS), "track_keys": list(PS.TRACK_KEYS)})
        if a == ["donors"]:
            from .h5 import donors as D
            return self._send(200, {"donors": D.public_list()})
        if a == ["assets"]:
            from .assets import library as AL
            return self._send(200, {"assets": AL.Library().list(), "categories": list(SC_CATEGORIES)})
        if len(a) == 2 and a[0] == "job":
            job = JOBS.get(a[1])
            if not job:
                return self._send(404, {"error": "no such job"})
            return self._send(200, job.view(int((q.get("since") or ["0"])[0])))
        if len(a) >= 3 and a[0] == "p":
            pid, what = a[1], a[2]
            pr = get_project(pid)
            if what == "tex" and len(a) == 4:
                ref = a[3]
                if not SAFE_REF.match(ref) or not pr.store.has("tex", ref):
                    return self._send(404, {"error": "no such texture"})
                size = int((q.get("max") or ["1024"])[0])
                return self._file(texture_preview(pr, ref, min(size, preview_cap(pr)), (q.get("ch") or [None])[0]), "image/png", cache=True)
            if what == "layouts":
                from .core import layouts as LY
                return self._send(200, {"layouts": LY.layouts_of(projects_dir(), pid)})
            if what == "history":
                return self._send(200, pr.history())
            if what == "versions":
                return self._send(200, pr.versions())
            if what == "source" and len(a) == 4 and a[3] in ("scene", "track"):
                return self._send(200, pr.source_doc(a[3]))
            if what == "thumb":
                return self._file(pr.p("cache", "thumb.png"))
            if what == "materials":
                from .core import materials as MT
                return self._send(200, MT.report(pr))
            if what == "compare":
                from .core import compare as CP
                return self._send(200, CP.summary(pr))
            if what == "art" and len(a) == 4:
                # the project's own pictures (logos, menu picture: Track details > Name, logos and menu picture)
                f = os.path.basename(a[3])
                full = pr.p("art", f)
                if not re.fullmatch(r"[\w.-]+\.png", f) or not os.path.isfile(full):
                    return self._send(404, {"error": "no such picture"})
                return self._file(full, "image/png")
            if what == "built_ui" and len(a) == 4:
                # the pictures the last build drew (Name & pictures step shows them until the user picks their own)
                import glob as _g
                f = os.path.basename(a[3])
                dirs = sorted(_g.glob(pr.p("build", "flat", "build", "h5", "*_ui")), key=os.path.getmtime, reverse=True)
                full = os.path.join(dirs[0], f) if dirs else ""
                if not re.fullmatch(r"[\w.-]+\.png", f) or not full or not os.path.isfile(full):
                    return self._send(404, {"error": "not built yet"})
                return self._file(full, "image/png")
            if what == "donorfit":
                return self._send(200, donor_fit(pid))
            if what == "ai":
                return self._send(200, ai_info(pid))
            if what == "builds":
                from . import h5build as B
                return self._send(200, {"builds": B.built_mods(pr), "track_id": B.track_id(pr)})
        return self._send(404, {"error": "unknown endpoint"})

    def _post(self):
        parts, q = self._route()
        a = parts[1:] if parts and parts[0] == "api" else []
        if a == ["lineedit", "save"]:
            from .h5 import lineedit as LE
            try:
                return self._send(200, {"job": job_line_save(self.rfile, int(self.headers.get("Content-Length") or 0)).id})
            except LE.LineEditError as e:
                raise ProjectError(str(e)) from None
        body = self._json()
        if a and a[0] == "lineedit":
            from .h5 import lineedit as LE
            try:
                if a[1:] == ["adopt"]:
                    return self._send(200, {"name": LE.adopt(str(body.get("path") or ""))})
                if a[1:] == ["restore"]:
                    return self._send(200, {"ok": LE.restore(str(body.get("name") or ""))})
                if a[1:] == ["export"]:
                    return self._send(200, {"path": LE.export(str(body.get("name") or ""), str(body.get("text") or ""))})
            except LE.LineEditError as e:
                raise ProjectError(str(e)) from None
        if a == ["browse"]:
            if BROWSE_HOOK is None:
                return self._send(200, {"path": "", "native": False})
            return self._send(200, {"path": BROWSE_HOOK(body.get("kind", "folder"), body.get("title", ""), body.get("start", "")),
                                    "native": True})
        if a == ["import"]:
            return self._send(200, {"job": job_import(body).id})
        if a == ["migrate"]:
            return self._send(200, {"job": job_migrate(str(body.get("folder") or "")).id})
        if a == ["detect"]:
            return self._send(200, detect_source(str(body.get("path") or "")))
        if a == ["unpack"]:
            from . import archives
            p = os.path.abspath(str(body.get("path") or ""))
            if not archives.is_archive(p) or not os.path.isfile(p):
                raise ProjectError("not a track download (.zip / .7z / .rar)")
            return self._send(200, {"job": job_unpack(p).id})
        if a == ["projects", "bring"]:
            return self._send(200, {"job": job_bring(str(body.get("folder") or ""), [str(x) for x in body.get("ids") or []]).id})
        if a == ["output"]:
            try:
                folder = paths.set_output(body.get("folder"))
            except (ValueError, OSError) as e:
                raise ProjectError(str(e)) from None
            return self._send(200, {"output_dir": folder, "paths": paths.summary()})
        if a == ["game"]:
            try:
                folder = paths.set_game(body.get("folder"))
            except (ValueError, OSError) as e:
                raise ProjectError(str(e)) from None
            return self._send(200, {"h5_game_dir": folder, "paths": paths.summary()})
        if a == ["batch", "import"]:
            return self._send(200, {"job": job_batch_import(body.get("items")).id})
        if a == ["batch", "build"]:
            return self._send(200, {"job": job_batch_build(body.get("ids")).id})
        if a == ["whats_new", "seen"]:
            from . import whatsnew as WN
            WN.mark()
            return self._send(200, {"ok": True})
        if a == ["shortcut"]:
            return self._send(200, {"path": desktop_shortcut()})
        if a == ["lap_logger"]:
            from .h5 import testdrive as TD
            return self._send(200, {"zip": TD.logger_zip()})
        if a == ["reveal"]:
            return self._send(200, {"ok": reveal(str(body.get("path") or ""))})
        if a and a[0] == "presets":
            from .core import presets as PS
            try:
                if a == ["presets", "save"]:
                    return self._send(200, {"preset": PS.save(body.get("name"), body.get("settings") or {})})
                if a == ["presets", "delete"]:
                    PS.delete(str(body.get("id") or ""))
                    return self._send(200, {"ok": True})
            except PS.PresetError as e:
                raise ProjectError(str(e)) from None
            return self._send(404, {"error": "unknown endpoint"})
        if a and a[0] == "assets":
            from .assets import library as AL, models as MD
            lib = AL.Library()
            try:
                if a == ["assets", "import"]:
                    p = str(body.get("path") or "")
                    if not os.path.isfile(p):
                        raise ProjectError(f"no such file {p!r}")
                    asset = lib.import_model(p, name=body.get("name") or None, category=body.get("category") or "prop",
                                             z_up=bool(body.get("z_up")), scale=float(body.get("scale") or 1.0))
                    return self._send(200, {"asset": {k: asset[k] for k in ("id", "name", "category", "bounds", "verts", "tris")}})
                if len(a) == 3 and a[2] == "update":
                    return self._send(200, {"asset": lib.update(a[1], name=body.get("name"), category=body.get("category"),
                                                                tags=body.get("tags"))})
                if len(a) == 3 and a[2] == "delete":
                    lib.delete(a[1])
                    return self._send(200, {"ok": True})
            except (AL.AssetError, MD.ModelError) as e:
                raise ProjectError(str(e)) from None
            return self._send(404, {"error": "unknown endpoint"})
        if len(a) == 3 and a[0] == "job" and a[2] == "cancel":
            job = JOBS.get(a[1])
            if job:
                job.cancel.set()
            return self._send(200, {"ok": bool(job)})
        if len(a) >= 3 and a[0] == "p":
            pid, what = a[1], a[2]
            if what == "close":
                close_project(pid)
                return self._send(200, {"ok": True})
            if what == "open":
                pr = OPEN.get(pid)
                if pr is not None and not pr.is_mine():             # another studio window took it over: read it again
                    close_project(pid)
                pr = get_project(pid, take_over=bool(body.get("take_over")))
            else:
                pr = get_project(pid)
            if what == "open":
                return self._send(200, {"id": pid, "header": pr.header, "scene": pr.scene, "track": pr.track,
                                        "settings": pr.settings, "history": pr.history(), "notes": pr.notes,
                                        "counts": scene_counts(pr.scene)})
            if what == "meshes":
                return self._meshes(pr, [str(r) for r in body.get("refs") or []])
            if what == "apply":
                op = pr.apply(str(body.get("label") or "Edit"), body.get("ch") or [])
                return self._send(200, {"op": op, "history": pr.history()})
            if what in ("place", "save_asset"):
                from .assets import library as AL
                lib = AL.Library()
                try:
                    if what == "place":
                        at = [float(x) for x in body.get("at") or [0, 0, 0]][:3]
                        label, ch, gid = lib.place_changes(pr, str(body.get("asset")), at, float(body.get("yaw") or 0),
                                                           parent=body.get("parent") or None, scale=float(body.get("scale") or 1))
                        op = pr.apply(label, ch)
                        return self._send(200, {"op": op, "history": pr.history(), "select": [gid]})
                    asset = lib.save_from_project(pr, [str(i) for i in body.get("ids") or []], str(body.get("name") or "Asset"),
                                                  body.get("category") or None)
                    return self._send(200, {"asset": {k: asset[k] for k in ("id", "name", "category", "bounds", "verts", "tris")}})
                except AL.AssetError as e:
                    raise ProjectError(str(e)) from None
            if what == "material":
                from .core import materials as MT
                act, mid = body.get("action"), body.get("mid")
                try:
                    if act == "replace":
                        label, ch = MT.replace_texture(pr, mid, body.get("slot") or "diffuse", str(body.get("file") or ""))
                    elif act == "resize":
                        label, ch = MT.resize_texture(pr, mid, body.get("slot") or "diffuse", body.get("size") or 1024)
                    elif act == "restore":
                        label, ch = MT.restore(pr, mid)
                    elif act == "remove_unused":
                        label, ch = MT.remove_unused(pr)
                    else:
                        raise ProjectError(f"unknown material action {act!r}")
                except (ValueError, KeyError, OSError) as e:
                    raise ProjectError(str(e)) from None
                op = pr.apply(label, ch)
                return self._send(200, {"op": op, "history": pr.history()})
            if what in ("settings", "preset"):
                from .core import presets as PS
                try:
                    if what == "settings":
                        ch = PS.settings_changes(pr.settings, body.get("set") or {})
                        label = "Change settings: " + ", ".join(str(c["path"][0]) for c in ch)
                    else:
                        label, ch = PS.apply_changes(pr, str(body.get("id") or ""))
                except PS.PresetError as e:
                    raise ProjectError(str(e)) from None
                op = pr.apply(label, ch) if ch else None
                return self._send(200, {"op": op, "history": pr.history(), "settings": pr.settings})
            if what == "layout":
                from .core import layouts as LY
                name = str(body.get("name") or "").strip() or (pr.header.get("name") or pid) + " (layout)"
                nid = new_project_id(name)
                try:
                    res = LY.make_layout(pr, project_folder(nid), nid, name, body.get("layout_name") or None)
                except LY.LayoutError as e:
                    raise ProjectError(str(e)) from None
                return self._send(200, res)
            if what == "meshedit":
                from .core import meshedit as ME
                try:
                    label, ch, extra = ME.run(pr, body)
                except ME.MeshEditError as e:
                    raise ProjectError(str(e)) from None
                op = pr.apply(label, ch)
                return self._send(200, {"op": op, "history": pr.history(), "report": extra})
            if what in ("group", "ungroup", "duplicate", "reparent"):
                label, ch, extra = structure_op(pr, what, body)
                op = pr.apply(label, ch) if ch else None
                return self._send(200, {"op": op, "history": pr.history(), "report": extra, **extra})
            if what == "drape":
                from .core import physics as PH
                pts, moved = PH.drape(pr, body.get("points") or [], float(body.get("lift") or 0.0))
                out = {"points": pts, "moved": moved}
                if body.get("line"):
                    # a moved racing line: measure the racing-surface widths again where points moved
                    L = pr.track.get("line") or {}
                    old = L.get("points") or []
                    idx = [i for i, p in enumerate(pts) if i >= len(old) or
                           max(abs(a - b) for a, b in zip(p, old[i])) > 1e-3] if len(old) == len(pts) else None
                    left, right, n, off = PH.measure_widths(pr, pts, L.get("left"), L.get("right"), idx=idx)
                    out.update(left=left, right=right, widths_changed=n, off_road=off)
                return self._send(200, out)
            if what == "road_tool":
                from .core import roadtools as RT
                try:
                    label, ch, rep = RT.apply_road_tool(pr, body)
                except ValueError as e:
                    raise ProjectError(str(e)) from None
                op = pr.apply(label, ch) if ch else None
                return self._send(200, {"op": op, "history": pr.history(), "report": rep})
            if what == "track_tool":
                label, ch, extra = track_tool(pr, body)
                op = pr.apply(label, ch) if ch else None
                return self._send(200, {"op": op, "history": pr.history(), "report": extra, **extra})
            if what in ("undo", "redo"):
                op = pr.undo() if what == "undo" else pr.redo()
                return self._send(200, {"op": op, "dir": what, "history": pr.history()})
            if what == "flush":
                pr.flush()
                return self._send(200, {"ok": True})
            if what == "check":
                st = body.get("stage")
                return self._send(200, {"findings": validate.run(pr, stage=None if st == "all" else st, app_settings=paths.load())})
            if what == "repair":
                from .core import repair as RP
                try:
                    label, ch = RP.run(pr, body.get("fix") or {})
                except (RP.RepairError, ValueError) as e:
                    raise ProjectError(str(e)) from None
                if not ch:
                    return self._send(200, {"op": None, "history": pr.history()})
                op = pr.apply(label, ch)
                return self._send(200, {"op": op, "history": pr.history()})
            if what == "build":
                return self._send(200, {"job": job_build(pid, body).id})
            # Test drive & teach the AI (home page; studio/h5/testdrive.py)
            if what == "testdrive":
                from .h5 import testdrive as TD
                return self._send(200, TD.status(pr))
            if what == "td_laps":
                from .h5 import testdrive as TD
                return self._send(200, {"laps": TD.laps(pr), "status": TD.status(pr)})
            if what == "td_teach":
                from .h5 import testdrive as TD
                r = TD.teach(pr, [str(f) for f in body.get("files") or []])
                return self._send(200, dict(r, history=pr.history()))
            if what == "picture":
                # an image from the page (base64) -> <project>/art/<name>.png (RGBA PNG; logos keep their transparency)
                import base64
                import io
                from PIL import Image
                raw = base64.b64decode((body.get("data") or "").split(",")[-1])
                if len(raw) > 40 * 1024 * 1024:
                    raise ProjectError("picture too big (40 MB at most)")
                try:
                    im = Image.open(io.BytesIO(raw))
                    im.load()
                except Exception:
                    raise ProjectError("that file is not a picture (PNG, JPG, WebP, BMP, TGA)") from None
                name = re.sub(r"[^\w-]+", "_", str(body.get("name") or "picture"))[:40] or "picture"
                os.makedirs(pr.p("art"), exist_ok=True)
                out = pr.p("art", name + ".png")
                im.convert("RGBA").save(out)
                return self._send(200, {"path": out, "url": f"/api/p/{pid}/art/{name}.png?v={int(time.time())}",
                                        "size": list(im.size)})
            if what == "version":
                return self._send(200, {"version": pr.save_version(str(body.get("label") or "Version"))})
            if what == "restore_version":
                op = pr.restore_version(int(body["n"]))
                return self._send(200, {"op": op, "history": pr.history()})
            if what == "thumb":
                import base64
                data = base64.b64decode((body.get("png") or "").split(",")[-1])
                if data[:8] == b"\x89PNG\r\n\x1a\n":
                    os.makedirs(pr.p("cache"), exist_ok=True)
                    with open(pr.p("cache", "thumb.png"), "wb") as f:
                        f.write(data)
                return self._send(200, {"ok": True})
        return self._send(404, {"error": "unknown endpoint"})


def serve(port=0):
    machine.guard()                # no step can take more memory than the PC has
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.daemon_threads = True
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    import atexit
    atexit.register(close_all)
    return httpd, httpd.server_address[1]
