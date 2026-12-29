"""The NH5 Track Line Editor (a separate tool by Heat 5 modder Primetime, used with permission) on finished tracks.

The editor is studio/web/lineeditor/editor.html, shipped as its author made it; bridge.js (added when the page is served) gives it the
track file out of a finished mod zip and hands the changed file back here. This module does the file side:

  read      the track file (.sab) lies stored in the zip: any part of it can be read without unpacking
  save      a list of pieces (new bytes, or "bytes a..b of the file you opened") -> a new zip with the same name. The zip as it was built
            is kept once in <finished tracks>\\Before the line editor, so every change can be taken back
  walls     invisible walls become part of the track's own wall collider: nothing else to install. How many triangles were there before
            is kept in manifest.json, so walls can be moved or taken out later

Nothing is ever written in the game's folder.
"""
import hashlib
import json
import math
import os
import re
import shutil
import struct
import time
import zipfile

import numpy as np

from .. import paths
from ..core import fsutil
from . import modfolder as MF

BACKUP = "Before the line editor"
KEEP = "line_editor.json"                 # in the project's folder: the last saved lines + walls, to put on a new build
MAX_WALLS = 400


class LineEditError(ValueError):
    pass


def zip_path(name):
    """finished-tracks folder + zip name -> the full path (only a studio track zip in that folder)."""
    out = paths.output_dir()
    if not name or os.path.basename(name) != name or not name.lower().endswith(".zip"):
        raise LineEditError("that's not a finished track")
    if not out or MF.is_mods_folder(out):
        raise LineEditError("set a folder for finished tracks first (not Heat 5's Mods folder)")
    p = os.path.join(out, name)
    if not os.path.isfile(p) or not MF._ours(p):
        raise LineEditError(f"{name} is not in the finished-tracks folder any more")
    return p


def stamp(p):
    st = os.stat(p)
    return f"{st.st_mtime_ns:x}-{st.st_size:x}"


def sab_entry(z):
    sabs = [i for i in z.infolist() if i.filename.lower().endswith(".sab")]
    if len(sabs) != 1:
        raise LineEditError("this zip does not hold exactly one track file")
    if sabs[0].compress_type != zipfile.ZIP_STORED:
        raise LineEditError("the track file in this zip was packed another way: build the track again")
    return sabs[0]


def data_start(f, info):
    f.seek(info.header_offset)
    h = f.read(30)
    if h[:4] != b"PK\x03\x04":
        raise LineEditError("the zip is damaged")
    n, m = struct.unpack("<HH", h[26:30])
    return info.header_offset + 30 + n + m


def read_range(p, start, end, want=None):
    if want and want != stamp(p):
        raise LineEditError("the track was built or saved again since you opened it: open it again")
    with zipfile.ZipFile(p) as z:
        i = sab_entry(z)
    if not 0 <= start <= end <= i.file_size:
        raise LineEditError("outside the track file")
    with open(p, "rb") as f:
        f.seek(data_start(f, i) + start)
        return f.read(end - start)


def backup_path(p):
    return os.path.join(os.path.dirname(p), BACKUP, os.path.basename(p))


def _backup_ok(p, m):
    b = MF._ours(backup_path(p)) if os.path.isfile(backup_path(p)) else None
    return bool(b and b.get("built") == m.get("built") and b.get("track_id") == m.get("track_id"))


def info(name, project_dir=None):
    """what the page needs to open the track"""
    p = zip_path(name)
    m = MF._ours(p)
    with zipfile.ZipFile(p) as z:
        i = sab_entry(z)
    e = m.get("line_editor") or {}
    kept = None
    if project_dir and not e:                     # a fresh build: were there edits on an earlier one?
        try:
            k = json.load(open(os.path.join(project_dir, KEEP), encoding="utf-8"))
            kept = {"saved": k.get("saved"), "lines": k.get("lines"), "walls": k.get("walls") or []}
        except (OSError, ValueError):
            pass
    return {"name": name, "title": m.get("name") or name[:-4], "file": os.path.basename(i.filename), "size": i.file_size, "stamp": stamp(p),
            "built": m.get("built"), "edited": e.get("saved"), "walls": e.get("walls", []),
            "can_restore": bool(e) and _backup_ok(p, m), "kept": kept}


def adopt(path):
    """A studio track zip from another folder: copied into the finished-tracks folder -> its name."""
    path = os.path.abspath(path)
    out = paths.output_dir()
    if not path.lower().endswith(".zip") or not MF._ours(path):
        raise LineEditError("that zip was not made by Heat 5 Track Studio")
    if not out or MF.is_mods_folder(out):
        raise LineEditError("set a folder for finished tracks first (not Heat 5's Mods folder)")
    dst = os.path.join(out, os.path.basename(path))
    if os.path.normcase(dst) == os.path.normcase(path):
        return os.path.basename(path)
    if os.path.exists(dst):
        raise LineEditError(f"the finished-tracks folder already has a {os.path.basename(path)}: use that one, or rename one of them")
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(path, dst + ".tmp")
    fsutil.replace(dst + ".tmp", dst)
    return os.path.basename(dst)


# ---------------------------------------------------------------- walls
def clean_walls(raw):
    """[{w: [x1 z1 x2 z2 height thickness], pts: [[x, y, z], ...]}] checked"""
    out = []
    for r in raw or []:
        w = [float(v) for v in r["w"]]
        pts = [[float(v) for v in q] for q in r["pts"]]
        if len(w) != 6 or len(pts) < 2 or any(len(q) != 3 for q in pts) or not np.isfinite(w).all() or not np.isfinite(pts).all():
            raise LineEditError("a wall has numbers that make no sense")
        if math.hypot(w[2] - w[0], w[3] - w[1]) < 0.05:
            continue
        w[4], w[5] = min(max(w[4], 0.5), 20.0), min(max(w[5], 0.1), 5.0)
        out.append({"w": [round(v, 3) for v in w], "pts": [[round(v, 3) for v in q] for q in pts]})
    if len(out) > MAX_WALLS:
        raise LineEditError(f"more than {MAX_WALLS} walls")
    return out


def wall_mesh(wall):
    """a closed box that follows the ground, 1 m into it and `height` over it -> vertices, triangles (seen from outside)"""
    x1, z1, x2, z2, h, t = wall["w"]
    n = math.hypot(x2 - x1, z2 - z1)
    sx, sz = -(z2 - z1) / n * t / 2, (x2 - x1) / n * t / 2          # to the left of the wall, looking from its start to its end
    v, f = [], []
    for x, y, z in wall["pts"]:
        v += [(x + sx, y - 1, z + sz), (x - sx, y - 1, z - sz), (x - sx, y + h, z - sz), (x + sx, y + h, z + sz)]
    for k in range(len(wall["pts"]) - 1):
        a, b = 4 * k, 4 * k + 4
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
            f += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
    e = 4 * (len(wall["pts"]) - 1)
    f += [(0, 2, 1), (0, 3, 2), (e, e + 1, e + 2), (e, e + 2, e + 3)]
    v, f = np.array(v, np.float64), np.array(f, np.int64)
    c = v.mean(0)                                                    # all faces outward: Unity's front is clockwise = normal by (b-a)x(c-a) left-handed
    p = v[f]
    vol = np.einsum("ij,ij->", p[:, 0] - c, np.cross(p[:, 1] - c, p[:, 2] - c))
    return v, (f if vol > 0 else f[:, ::-1])


def put_walls(src, dst, walls, before=None, log=print):
    """src (.sab) with these walls in one of the track's own wall colliders -> dst. before: the record of the walls already in it.
    -> the record to keep: {mesh, verts, tris} (how the collider was without them), or None without walls."""
    with open(src, "rb") as f:                                        # opened here: UnityPy would keep the file open, and Windows then holds on to it
        return _put_walls(f, dst, walls, before, log)


def _put_walls(src, dst, walls, before, log):
    import UnityPy
    env = UnityPy.load(src)
    b = next(iter(env.files.values()))
    found = []
    for f in b.files.values():
        if not hasattr(f, "objects"):
            continue
        for o in f.objects.values():
            if o.type.name == "Mesh":
                nm = o.peek_name() if hasattr(o, "peek_name") else o.read_typetree()["m_Name"]
                if re.match(r"TS_coll_wall\d+$", nm or ""):
                    d = o.read_typetree()
                    if d["m_VertexData"]["m_VertexCount"]:
                        found.append((d["m_VertexData"]["m_VertexCount"], nm, o, d))
    if before:
        pick = next((q for q in found if q[1] == before["mesh"]), None)
        if not pick or pick[0] < before["verts"]:
            raise LineEditError("the walls saved earlier are not in this file any more: build the track again")
    elif found:
        pick = min(found, key=lambda q: (q[0], q[1]))
    else:
        raise LineEditError("this track has no wall collider to add a wall to: build it again with this version of the studio")
    nv, name, o, d = pick
    raw = bytes(d["m_VertexData"]["m_DataSize"])
    pad = (16 - nv * 40 % 16) % 16
    if len(raw) != nv * 40 + pad + nv * 16:
        raise LineEditError("the wall collider is stored another way: build the track again")
    s0 = np.frombuffer(raw, "<f4", nv * 10).reshape(nv, 10)
    s1 = np.frombuffer(raw, "<f4", nv * 4, nv * 40 + pad).reshape(nv, 4)
    tri = np.frombuffer(bytes(d["m_IndexBuffer"]), "<u4" if d["m_IndexFormat"] else "<u2").astype(np.int64).reshape(-1, 3)
    kept = {"mesh": name, "verts": before["verts"], "tris": before["tris"]} if before else {"mesh": name, "verts": nv, "tris": len(tri)}
    s0, s1, tri = s0[:kept["verts"]], s1[:kept["verts"]], tri[:kept["tris"]]
    add0, addt, base = [s0], [tri], len(s0)
    for w in walls:
        v, f = wall_mesh(w)
        r = np.zeros((len(v), 10), "<f4")
        c = v.mean(0)
        r[:, :3], r[:, 3:6], r[:, 6], r[:, 9] = v, (v - c) / np.linalg.norm(v - c, axis=1)[:, None], 1.0, 1.0
        add0.append(r)
        addt.append(f + base)
        base += len(v)
    s0, tri = np.concatenate(add0).astype("<f4"), np.concatenate(addt)
    n = len(s0)
    s1 = np.concatenate([s1, np.zeros((n - len(s1), 4), "<f4")]).astype("<f4")
    d["m_VertexData"]["m_VertexCount"] = n
    d["m_VertexData"]["m_DataSize"] = s0.tobytes() + b"\0" * ((16 - n * 40 % 16) % 16) + s1.tobytes()
    big = n > 65535
    d["m_IndexBuffer"], d["m_IndexFormat"] = tri.astype("<u4" if big else "<u2").tobytes(), 1 if big else 0
    lo, hi = s0[:, :3].min(0).astype(float), s0[:, :3].max(0).astype(float)

    def v3(a):
        return dict(x=float(a[0]), y=float(a[1]), z=float(a[2]))
    box = dict(m_Center=v3((lo + hi) / 2), m_Extent=v3((hi - lo) / 2))
    sm = d["m_SubMeshes"][0]
    sm["firstByte"], sm["indexCount"], sm["firstVertex"], sm["vertexCount"], sm["localAABB"] = 0, len(tri) * 3, 0, n, box
    d["m_SubMeshes"], d["m_LocalAABB"] = [sm], box
    d["m_BakedConvexCollisionMesh"], d["m_BakedTriangleCollisionMesh"] = [], []
    o.save_typetree(d)
    with open(dst, "wb") as f:
        f.write(b.save(packer="original"))
    log(f"  {len(walls)} invisible wall(s) in the track's wall collider {name} ({n} vertices)")
    return kept if walls else None


# ---------------------------------------------------------------- save
def assemble(p, parts, blob, blob_at, dst, log=print):
    """the new track file from its pieces: [length] = the next bytes of blob, [start, end] = that piece of the opened file"""
    with zipfile.ZipFile(p) as z:
        i = sab_entry(z)
    with open(p, "rb") as old, open(blob, "rb") as new, open(dst, "wb") as out:
        base = data_start(old, i)
        new.seek(blob_at)
        for q in parts:
            if len(q) == 1:
                src, left = new, int(q[0])
            else:
                a, e = int(q[0]), int(q[1])
                if not 0 <= a <= e <= i.file_size:
                    raise LineEditError("the save names a piece outside the track file")
                old.seek(base + a)
                src, left = old, e - a
            while left:
                b = src.read(min(left, 1 << 22))
                if not b:
                    raise LineEditError("the save arrived incomplete: nothing was changed")
                out.write(b)
                left -= len(b)
    with open(dst, "rb") as f:
        head = f.read(64)
    if not head.startswith(b"UnityFS\0") or head.count(b"\0", 12) < 3 or len(head) < 48:
        raise LineEditError("that is not a track file: nothing was changed")
    q = head.index(b"\0", head.index(b"\0", 12) + 1) + 1              # signature, version, two version texts, then the file's own size
    if struct.unpack(">q", head[q:q + 8])[0] != os.path.getsize(dst):
        raise LineEditError("the saved track file has the wrong size: nothing was changed")


TAKEN = "# cars taken out in the Track Line Editor"


def field_size(text, stalls, removed):
    """slot.txt with a field no bigger than the pit stalls (no max_cars line = the full 40). Only touched when cars were taken out;
    stalls added again later bring the field back up."""
    m = re.search(r"(?m)^(max_cars[ \t]*=[ \t]*)(\d+)", text)
    if m and (removed or TAKEN in text):
        n = min(40, stalls) if TAKEN in text else min(int(m.group(2)), stalls)
        return text[:m.start(2)] + str(n) + text[m.end(2):]
    if m or not removed or stalls >= 40:
        return text
    nl = "\r\n" if "\r\n" in text else "\n"
    return text.rstrip() + nl + TAKEN + nl + f"max_cars = {stalls}" + nl


def save(name, head, blob, blob_at, project_dir=None, log=print, tmp_dir=None):
    """head: {stamp, parts, walls, stalls, lines}. blob: the file the request was written to, new bytes from blob_at."""
    p = zip_path(name)
    if head.get("stamp") != stamp(p):
        raise LineEditError("the track was built or saved again since you opened it: open it again")
    m = MF._ours(p)
    was = m.get("line_editor") or {}
    walls = clean_walls(head.get("walls"))
    tmp = tmp_dir or os.path.dirname(p)
    sab, sab2, ztmp = os.path.join(tmp, name + ".sab.tmp"), os.path.join(tmp, name + ".walls.tmp"), p + ".tmp"
    try:
        log("Putting the track file together")
        assemble(p, head["parts"], blob, blob_at, sab)
        rec = was.get("collider")
        if walls != was.get("walls", []):
            log("Building the invisible walls")
            rec = put_walls(sab, sab2, walls, rec, log)
            os.replace(sab2, sab)
        log("Writing the mod zip")
        stalls, removed = int(head.get("stalls") or 0), int(head.get("removed") or 0) > 0
        with zipfile.ZipFile(p) as z, zipfile.ZipFile(ztmp, "w", allowZip64=True) as o:
            si = sab_entry(z)
            files = dict(m.get("files") or {})
            for i in z.infolist():
                rel = i.filename.split("/", 1)[-1]
                if i.filename.endswith("/manifest.json") and i.filename.count("/") == 1:
                    man = i
                    continue
                h = hashlib.sha256()
                if i.filename == si.filename:
                    ni = zipfile.ZipInfo(i.filename, time.localtime()[:6])
                    with open(sab, "rb") as f, o.open(ni, "w", force_zip64=True) as g:
                        for b in iter(lambda: f.read(1 << 22), b""):
                            h.update(b)
                            g.write(b)
                else:
                    b = z.read(i)
                    if rel.endswith("/slot.txt") and stalls:
                        b2 = field_size(b.decode("utf-8"), stalls, removed).encode("utf-8")
                        if b2 != b:
                            log(f"  field size: {stalls} cars at most (the pit stalls that are left)")
                        b = b2
                    h.update(b)
                    ni = zipfile.ZipInfo(i.filename, i.date_time)
                    ni.external_attr = i.external_attr
                    o.writestr(ni, b, i.compress_type)
                key = rel.replace("/", "\\")
                if key in files:
                    files[key] = h.hexdigest()
            e = {"saved": time.strftime("%Y-%m-%d %H:%M"), "walls": walls}
            if rec:
                e["collider"] = rec
            m2 = dict(m, files=files, line_editor=e)
            o.writestr(man.filename, json.dumps(m2, indent=1), zipfile.ZIP_DEFLATED)
        bk = backup_path(p)
        if not was:                                                    # the track as it was built: kept once per build
            os.makedirs(os.path.dirname(bk), exist_ok=True)
            fsutil.replace(p, bk)
            try:
                fsutil.replace(ztmp, p)
            except OSError:
                fsutil.replace(bk, p)
                raise
            log(f"  the track as it was built is kept in {os.path.dirname(bk)}")
        else:
            fsutil.replace(ztmp, p)
    finally:
        for f in (sab, sab2, ztmp):
            try:
                os.remove(f)
            except OSError:                                            # not there, or still held: overwritten by the next save
                pass
    if project_dir and os.path.isdir(project_dir) and head.get("lines"):
        k = os.path.join(project_dir, KEEP)
        with open(k + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"saved": e["saved"], "lines": head["lines"], "walls": [w["w"] for w in walls]}, f)
        fsutil.replace(k + ".tmp", k)
    log(f"Saved: {p}")
    return {"zip": p}


def export(name, text):
    """the editor's own line export (.json), next to the finished tracks"""
    name = os.path.basename(name)
    out = paths.output_dir()
    if not out or not re.fullmatch(r"[A-Za-z0-9_\- ]+\.(json|txt)", name):
        raise LineEditError("that file name can't be used")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name)
    fsutil.atomic_write(p, text.encode("utf-8"))
    return p


def restore(name):
    """the track as it was built, back in place of the edited one"""
    p = zip_path(name)
    if not _backup_ok(p, MF._ours(p)):
        raise LineEditError("there is no copy of this build from before the line editor")
    shutil.copyfile(backup_path(p), p + ".tmp")
    fsutil.replace(p + ".tmp", p)
    return True
