"""NASCAR Racing 2003 track folder -> Track Studio project.

Inputs (a standard NR2003 track folder): <name>.dat (Papyrus archive: .ptf track, .3do objects, .mip textures),
track.ini (names, pit stalls / grid as dlong-dlat, pit lane settings), *.lp AI lines (raceline.lp, pit0.lp).
Frames: NR2003 is Z up, metres, right-handed = the iRacing frame; the project (AC frame) = (x, z, -y).
The track surface pieces keep NR2003's own textures (the road is NR2003's road, never a donor's).
"""
import collections
import glob
import io
import os
import re

import numpy as np

from ... import paths
from ...legacy import project_v1 as P
from ... import geometry as G
from ...legacy.ac_importer_v1 import finish_common
from . import ini as INI
from .dat import DatArchive
from .lp import read_lp
from .mip import read_mip, has_alpha, alpha_mode

# NR2003 surface names (descriptors.SURFACE_NAMES values, lower case) -> project surface keys
SURFACE_MAP = [
    (r"wall|barrier|fence|armco|tire", "WALL"),
    (r"pit.?stall|stall", "PITSTALL"),
    (r"pit", "PIT"),
    (r"apron", "APRON"),
    (r"rumble|curb|kerb|strip", "KERB"),
    (r"grass", "GRASS"),
    (r"sand", "SAND"),
    (r"gravel", "GRAVEL"),
    (r"dirt|soil|mud", "DIRT"),
    (r"concrete|cement", "CONCRETE"),
    (r"road|asphalt|track|tarmac|paint|line", "ROAD"),
]


def bleed(rgba, passes=12):
    """Spread the colour of opaque pixels into transparent ones (DXT1 stores them black): mipmaps and filtering then
    don't darken the edges of trees / fences / billboards."""
    a = rgba[:, :, 3]
    if a.min() > 250:
        return rgba
    out = rgba.astype(np.float32)
    known = a >= 128
    col = out[:, :, :3] * known[..., None]
    w = known.astype(np.float32)
    for _ in range(passes):
        if known.all():
            break
        s = np.zeros_like(col); n = np.zeros_like(w)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            s += np.roll(np.roll(col, dy, 0), dx, 1)
            n += np.roll(np.roll(w, dy, 0), dx, 1)
        grow = (~known) & (n > 0)
        col[grow] = s[grow] / n[grow][:, None]
        w[grow] = 1.0
        known = known | grow
    res = rgba.copy()
    fill = a < 128
    res[fill, :3] = np.clip(col[fill], 0, 255).astype(np.uint8)
    return res


def nr_to_ac(p):
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def face_up(pos, idx):
    """(x, y, z) -> (x, z, -y) is a rotation, so windings survive the frame change; drivable faces must point up (+y) for
    the physics encoder (stock IRPM triangles are CCW with normals up)."""
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    ny = np.cross(b - a, c - a)[:, 1]
    return np.where((ny < 0)[:, None], idx[:, [0, 2, 1]], idx)


def surface_key(name):
    n = (name or "").lower()
    for pat, key in SURFACE_MAP:
        if re.search(pat, n):
            return key
    return "ROAD"


class SharedObjects:
    """Models a track places but doesn't ship (NR2003's shared trackside objects): looked up as loose .3do files or inside
    any .dat in the NR2003 game folder (setting nr2003_game_dir), and in sibling track folders."""

    def __init__(self, game_dir, track_folder, log):
        self.loose, self.dats = {}, []
        roots = [r for r in (game_dir,) if r and os.path.isdir(r)]
        for r in roots:
            for dp, dn, fns in os.walk(r):
                if dp[len(r):].count(os.sep) > 3:
                    dn[:] = []
                    continue
                for f in fns:
                    if f.lower().endswith(".3do"):
                        self.loose.setdefault(f.lower(), os.path.join(dp, f))
                    elif f.lower().endswith(".dat") and os.path.normcase(dp) != os.path.normcase(track_folder):
                        self.dats.append(os.path.join(dp, f))
        self._arc = {}
        if roots:
            log(f"NR2003 shared objects: {len(self.loose)} loose models, {len(self.dats)} archives in {roots[0]}")

    def _find(self, name):
        k = name.lower()
        if k in self.loose:
            return ("loose", self.loose[k])
        for p in self.dats:
            if p not in self._arc:
                try:
                    self._arc[p] = DatArchive(p)
                except Exception:
                    self._arc[p] = None
            a = self._arc[p]
            if a is not None and k in a.entries:
                return ("dat", a)
        return None

    def has(self, name):
        return self._find(name) is not None

    def read(self, name):
        kind, src = self._find(name)
        return open(src, "rb").read() if kind == "loose" else src.read(name)


class LooseFirst:
    """NR2003 loads a loose file in the track folder before the same name inside the .dat (Pyongyang ships its .ptf
    loose, with none in the archive)."""

    def __init__(self, arc, folder):
        self.arc = arc
        self.loose = {f.lower(): os.path.join(folder, f) for f in os.listdir(folder)
                      if not f.lower().endswith(".dat") and os.path.isfile(os.path.join(folder, f))}
        self.low = {n.lower(): n for n in arc.names()}

    def names(self):
        seen = {n.lower(): n for n in self.arc.names()}
        for k, p in self.loose.items():
            seen[k] = os.path.basename(p)
        return list(seen.values())

    def has(self, name):
        return name.lower() in self.loose or name.lower() in self.low

    def find(self, name):
        """The stored name for `name` (case-insensitive; a texture may be referenced with or without its folder:
        trackmat\\wall.mip), or None."""
        k = name.lower()
        if k in self.loose or k in self.low:
            return name
        b = k.replace("/", "\\").rsplit("\\", 1)[-1]
        if b in self.loose:
            return b
        for stored in self.low:
            if stored.replace("/", "\\").rsplit("\\", 1)[-1] == b:
                return self.low[stored]
        return None

    def read(self, name):
        p = self.loose.get(name.lower())
        if p:
            with open(p, "rb") as f:
                return f.read()
        return self.arc.read(self.low.get(name.lower(), name))


def find_dat(folder):
    base = os.path.basename(os.path.normpath(folder))
    cand = os.path.join(folder, base + ".dat")
    if os.path.exists(cand):
        return cand
    dats = sorted(glob.glob(os.path.join(folder, "*.dat")), key=os.path.getsize, reverse=True)
    if not dats:
        raise FileNotFoundError(f"no .dat in {folder}")
    return dats[0]


# track.ini track_type (Papyrus): 0 = short oval (New Smyrna's comment), 1 - 3 = bigger ovals, 4 = super speedway
# (Pyongyang's comment), 5 = road course. Ovals under 0.8 mi are "short" whatever the number says.
KIND = {0: "short", 1: "oval", 2: "oval", 3: "oval", 4: "superspeedway", 5: "road"}
SKY = re.compile(r"(^|[_\-])n?sky|^sky|cloud", re.I)
MIN_STALLS = 40          # stalls NASCAR 26 needs for a full field (COTA's events run 40)
RACING = (1, 5)          # F_Section.surface codes of the racing surface (asphalt, asphalt.mip)


# F_Section.surface_kind = the material (named from the textures of 9,400 strips on six tracks)
PAVED = (1, 2, 3)        # asphalt, concrete / second asphalt, paint
KIND_KEY = {4: "GRASS", 6: "GRASS", 5: "DIRT", 7: "SAND", 12: "KERB"}


def strip_key(sf):
    """F_Section -> project surface key. `surface` is the zone (1 track, 2 pit lane, 3 off track, 4 pit stalls, 5 apron /
    second track surface, 0 unset), `surface_kind` the material (1 asphalt, 2 concrete, 3 paint, 4 grass, 5 dirt, 6 grass,
    7 sand, 12 rumble strip)."""
    zone, kind = sf.get("surface"), sf.get("surface_kind")
    if kind in KIND_KEY:
        return KIND_KEY[kind]
    if kind in PAVED:
        if zone == 4:
            return "PITSTALL"
        if zone == 2:
            return "PIT"
        if zone == 1 or (zone == 5 and kind != 2):
            return "ROAD"
        return "APRON"
    return surface_key(str(sf.get("texture") or sf.get("surface_name") or ""))


def racing(f):
    """Is this F_Section strip part of the racing surface (paved, in the track zones)?"""
    return f.f["appearance"] is not None and f.f["surface"] in RACING and f.f["surface_kind"] in PAVED + (12,)


def beyond_walls(cl, strip):
    """Is a surface strip (seg<NNN>_f<k>) outside the walls nearest the track's reference line in its segment?"""
    import re as _re
    m = _re.match(r"seg(\d+)_f(\d+)", strip.get("name") or "")
    if not m:
        return False
    si, fi = int(m.group(1)), int(m.group(2))
    try:
        node = cl.segs[si]["node"]
    except (IndexError, KeyError):
        return False
    fs = node.f["f_sections"]
    if fi + 1 >= len(fs):
        return False
    mid = (sum(fs[fi].f["dlat"]) + sum(fs[fi + 1].f["dlat"])) / 4.0
    walls = [sum(w.f["dlat"]) / 2.0 for w in node.f.get("w_sections") or []]
    right = [x for x in walls if x < 0.0]
    left = [x for x in walls if x > 0.0]
    lo = max(right) if right else -1e9
    hi = min(left) if left else 1e9
    return not (lo - 0.5 <= mid <= hi + 0.5)


def edges(cl, dlong, line_dlat):
    """(lo, hi) dlat of the contiguous racing-surface strips around the line at each dlong."""
    k, t = cl.locate(np.atleast_1d(np.asarray(dlong, float)))
    lo, hi = np.empty(len(k)), np.empty(len(k))
    for n, (i, tt, dl) in enumerate(zip(k, t, np.broadcast_to(line_dlat, k.shape))):
        fs = cl.segs[i]["node"].f["f_sections"]
        b = [f.f["dlat"][0] + (f.f["dlat"][1] - f.f["dlat"][0]) * tt for f in fs]
        spans = sorted((min(b[j], b[j + 1]), max(b[j], b[j + 1])) for j in range(len(fs) - 1) if racing(fs[j]))
        a_, b_ = dl - 4.0, dl + 4.0
        for x0, x1 in spans:            # merge the run containing the line
            if x0 <= dl + 0.05 and x1 >= dl - 0.05:
                a_, b_ = x0, x1
        for _ in range(len(spans)):
            for x0, x1 in spans:
                if x1 >= a_ - 0.05 and x0 < a_:
                    a_ = x0
                if x0 <= b_ + 0.05 and x1 > b_:
                    b_ = x1
        # never past a wall: the racing surface ends at the first wall either side of the line (Pyongyang's whole infield
        # is the same asphalt code, which made a 150 m wide S/F gate)
        wl = []
        for w in cl.segs[i]["node"].f.get("w_sections") or []:
            dw = w.f["dlat"][0] + (w.f["dlat"][1] - w.f["dlat"][0]) * tt
            wl.append(dw)
        right = [x for x in wl if x < dl - 0.5]
        left = [x for x in wl if x > dl + 0.5]
        if right:
            a_ = max(a_, max(right))
        if left:
            b_ = min(b_, min(left))
        lo[n], hi[n] = a_, b_
    return lo, hi


def import_nr2003(store, folder, pid=None, log=print):
    from . import descriptors as DS
    folder = os.path.abspath(folder)
    dat_path = find_dat(folder)
    arc = LooseFirst(DatArchive(dat_path), folder)
    names = arc.names()
    # every track file may be loose in the folder or inside the .dat (New Smyrna keeps its .lp / .cam there); loose wins
    ini_text = arc.read("track.ini").decode("latin-1") if arc.has("track.ini") else ""
    cfg = INI.parse(ini_text)
    tr = cfg.get("track", {})
    name = tr.get("track_name") or os.path.basename(folder)
    log(f"NR2003 track: {name} ({os.path.basename(dat_path)}, {os.path.getsize(dat_path) / 1e6:.1f} MB)")
    notes = []
    # the track file NR2003 loads is named like the folder / the .dat (Daytona RC's .dat still holds an older
    # Daytona_Road_V8.ptf next to the loose Daytona_RC_20.ptf)
    ptfs = [n for n in names if n.lower().endswith(".ptf")]
    want = [os.path.basename(folder).lower() + ".ptf", os.path.splitext(os.path.basename(dat_path))[0].lower() + ".ptf"]
    ptf_name = next((n for w in want for n in ptfs if n.lower() == w), None) or next(
        (n for n in ptfs if n.lower() in arc.loose), None) or (ptfs[0] if ptfs else None)
    if not ptf_name:
        raise ValueError("no .ptf track file in the folder or its .dat")
    pr = store.create(pid or os.path.basename(folder), name, {"kind": "nr2003", "path": folder, "dat": os.path.basename(dat_path)})
    d = pr.d
    info = d["info"]
    ttype = int(INI.num(tr, "track_type", 0) or 0)
    length_m = None
    m = re.search(r"([\d.]+)\s*metres", ini_text)
    if m:
        length_m = float(m.group(1))
    info.update(name=name, short=tr.get("track_name_short") or name.split()[0], city=tr.get("track_city", ""),
                state=tr.get("track_state", ""), country="USA", num_turns=int(INI.num(tr, "track_num_turns", 4) or 4),
                kind=KIND.get(ttype, "road"))
    lm = re.search(r"([\d.]+)\s*(m|k)?", tr.get("track_length", ""), re.I)
    if lm:
        v = float(lm.group(1))
        # "3.574m" = miles, "5.8k" = kilometres; a bare number over 100 is metres (BullRing Park: 1686)
        info["length_mi"] = round(v / 1.60934 if (lm.group(2) or "").lower() == "k" else v / 1609.34 if v > 100 else v, 3)
    if info["kind"] in ("oval", "short") and info.get("length_mi"):
        info["kind"] = "short" if info["length_mi"] < 0.8 else "oval"

    # ---------------------------------------------------------------- textures
    tex_alpha = {}
    missing_tex = collections.Counter()

    def texture(mipname):
        if not mipname:
            return None
        key = mipname.lower()
        if key in tex_alpha:
            return tex_alpha[key][0]
        rel = None
        stored = arc.find(mipname)
        if stored is None:
            missing_tex[mipname] += 1
        else:
            try:
                mp = read_mip(arc.read(stored))
                from PIL import Image
                rel = "textures/" + re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.splitext(mipname)[0]) + ".png"
                Image.fromarray(bleed(mp["rgba"])).save(pr.tex_path(rel), "PNG", compress_level=3)
                tex_alpha[key] = (rel, alpha_mode(mipname, mp["rgba"]))
                return rel
            except Exception as e:
                log(f"  texture {mipname}: {e}")
        tex_alpha[key] = (None, "opaque")
        return None

    def is_sky(mipname):
        """Sky dome / cloud layers (NR2003's shared sky textures, usually not in the track's files)."""
        return bool(mipname) and bool(SKY.search(os.path.basename(mipname.replace("\\", "/"))))

    def material_for(mipname, kind_hint=None, ground=None):
        mname = (mipname or "untextured").lower()
        if mname not in d["materials"]:
            rel = texture(mipname)
            mode = tex_alpha.get(mname, (None, "opaque"))[1] if rel else "opaque"
            alpha = {"glow": "blend"}.get(mode, mode)
            d["materials"][mname] = {"texture": rel, "alpha": alpha, "shader": "ksPerPixelAT" if alpha == "cutout" else "ksPerPixel",
                                     **({"glow": True} if mode == "glow" else {}), **({"ground": ground} if ground else {})}
        elif ground and not d["materials"][mname].get("ground"):
            d["materials"][mname]["ground"] = ground
        return mname

    def add_mesh(pos, idx, nrm, uv, mat):
        mid = f"m{len(d['meshes'])}"
        rel = f"meshes/{mid}.bin"
        if nrm is None:
            nrm = P.smooth_normals(np.asarray(pos, np.float32), np.asarray(idx))
        P.write_mesh(pr.tex_path(rel), pos, idx, nrm, uv)
        d["meshes"][mid] = {"file": rel, "material": mat, "verts": int(len(pos)), "tris": int(len(idx))}
        return mid

    def add_obj(name, mesh, group, physics=None, render=True, matrix=None):
        d["objects"].append({"id": f"o{len(d['objects'])}", "name": name, "mesh": mesh, "group": group, "matrix": matrix,
                             "render": render, "physics": physics, "cast_shadows": True})

    # ---------------------------------------------------------------- the track (.ptf)
    log(f"parsing {ptf_name} ...")
    ptf = DS.load_ptf(arc.read(ptf_name))
    cl = ptf.get("centerline")
    n_surf = 0
    for k, s in enumerate(ptf.get("surfaces", [])):
        pos = nr_to_ac(s["positions"])
        idx = face_up(pos, np.asarray(s["indices"], np.int64).reshape(-1, 3)).astype(np.uint32)
        key = strip_key(s)
        if key == "ROAD" and beyond_walls(cl, s):
            key = "APRON"            # asphalt past the track's walls (Pyongyang's infield / paddock) is not racing surface
        ground = "grass" if key == "GRASS" else None
        mat = material_for(s.get("texture"), ground=ground)
        mid = add_mesh(pos, idx, None if s.get("normals") is None else nr_to_ac(s["normals"]), s.get("uvs"), mat)
        add_obj(s.get("name") or f"surface {k}", mid, "track surface", physics=key, render=True)
        n_surf += 1
    n_wall = 0
    for k, s in enumerate(ptf.get("walls", [])):
        pos = nr_to_ac(s["positions"])
        idx = np.asarray(s["indices"], np.uint32).reshape(-1, 3)
        mat = material_for(s.get("texture"))
        mid = add_mesh(pos, idx, None if s.get("normals") is None else nr_to_ac(s["normals"]), s.get("uvs"), mat)
        add_obj(s.get("name") or f"wall {k}", mid, "walls", physics="WALL", render=bool(s.get("texture")) or s.get("visible", True))
        n_wall += 1
    for k, s in enumerate(ptf.get("details", [])):
        pos = nr_to_ac(s["positions"]) + np.array([0.0, 0.02, 0.0])
        idx = face_up(pos, np.asarray(s["indices"], np.int64).reshape(-1, 3)).astype(np.uint32)
        mid = add_mesh(pos, idx, None, s.get("uvs"), material_for(s.get("texture")))
        add_obj(s.get("name") or f"decal {k}", mid, "track surface", render=True)
    log(f"track: {n_surf} surface pieces, {n_wall} wall pieces, {len(ptf.get('details', []))} decals")

    # ---------------------------------------------------------------- trackside objects (.3do), instanced
    meshes_of = {}
    n_tso = 0
    shared = SharedObjects(paths.get("nr2003_game_dir"), folder, log)
    skipped = collections.Counter()
    moving = collections.Counter()
    for t in ptf.get("tsos", []):
        fn = t.get("file") or t.get("name")
        if t.get("path"):                 # flies / drives along a .pth path (helicopter, blimp, plane): no fixed place
            moving[fn] += 1
            continue
        if fn and SKY.search(os.path.basename(fn)):
            continue
        in_track = bool(fn) and arc.has(fn)
        if not fn or (not in_track and not shared.has(fn)):
            skipped[fn] += 1
            continue
        key = fn.lower()
        if key not in meshes_of:
            try:
                parts = DS.load_3do(arc.read(fn) if in_track else shared.read(fn))
            except Exception as e:
                log(f"  {fn}: {e}")
                parts = []
            lst = []
            for j, mpart in enumerate(parts):
                if not len(mpart.get("indices", [])) or not mpart.get("default", True):
                    continue           # other LODs / switch states (night, pre-race, damage...)
                if is_sky(mpart.get("texture")):
                    continue
                pos = nr_to_ac(mpart["positions"])
                idx = np.asarray(mpart["indices"], np.uint32).reshape(-1, 3)
                mat = material_for(mpart.get("texture"))
                lst.append((add_mesh(pos, idx, None if mpart.get("normals") is None else nr_to_ac(mpart["normals"]), mpart.get("uvs"), mat),
                            mpart.get("name") or f"part{j}"))
            meshes_of[key] = lst
        M = np.eye(4)
        M[:3, :3] = np.asarray(t.get("matrix", np.eye(3)), np.float64) * float(t.get("scale", 1.0))
        M[:3, 3] = np.asarray(t["position"], np.float64)
        # NR2003 (x, y, z_up) world matrix -> AC frame: A = C M C^-1, C = (x, z, -y)
        C = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)
        A = C @ M @ np.linalg.inv(C)
        col = A.T.reshape(-1).tolist()                      # column-major for the editor
        base = os.path.splitext(fn)[0]
        for mid, pn in meshes_of[key]:
            add_obj(f"{base}#{n_tso} {pn}", mid, base, matrix=col)
        n_tso += 1
    # NR2003 models only grass strips beside the track: a ground plane under everything (visual; hide it in the editor if
    # unwanted) and the track's own horizon model, so NASCAR 26 (donor scenery hidden) shows no void
    allp = np.concatenate([np.asarray(s_["positions"])[:, :2] for s_ in ptf.get("surfaces", [])])
    lo_, hi_ = allp.min(0) - 400.0, allp.max(0) + 400.0
    zmin = min(float(np.asarray(s_["positions"])[:, 2].min()) for s_ in ptf.get("surfaces", [])) - 0.08
    gt = next((arc.find(c) for c in ("grass.mip", "trackmat\\grass.mip", "grass_01.mip", "grass_02.mip", "ground_n2k3.mip")
               if arc.find(c)), None)
    nx, ny = 16, 16
    xs, ys = np.linspace(lo_[0], hi_[0], nx + 1), np.linspace(lo_[1], hi_[1], ny + 1)
    X, Y = np.meshgrid(xs, ys)
    gp = np.stack([X.ravel(), Y.ravel(), np.full(X.size, zmin)], -1)
    q = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1) for j in range(ny) for i in range(nx)] +         [(j * (nx + 1) + i, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)]
    gpa = nr_to_ac(gp)
    gi = face_up(gpa, np.asarray(q, np.int64)).astype(np.uint32)
    mid = add_mesh(gpa, gi, np.tile([0.0, 1.0, 0.0], (len(gp), 1)), gp[:, :2] / 8.0, material_for(gt, ground="grass"))
    add_obj("ground plane", mid, "ground", render=True)
    hz = next((n for n in names if n.lower() == "horiz.3do"), None)
    if hz:
        try:
            for j, mpart in enumerate(DS.load_3do(arc.read(hz))):
                if is_sky(mpart.get("texture")):
                    continue             # NASCAR 26 has its own sky; a dome also hides the track in the editor
                if len(mpart.get("indices", [])) and mpart.get("default", True):
                    pos = nr_to_ac(mpart["positions"])
                    mid = add_mesh(pos, np.asarray(mpart["indices"], np.uint32).reshape(-1, 3), None, mpart.get("uvs"), material_for(mpart.get("texture")))
                    add_obj(f"horizon {j}", mid, "horizon", render=True)
        except Exception as e:
            log(f"  horizon: {e}")
    log(f"trackside objects: {n_tso} placements of {len(meshes_of)} models" + (f"; missing models: {dict(skipped)}" if skipped else ""))
    if skipped:
        top = ", ".join(f"{k} x{v}" for k, v in skipped.most_common(6))
        notes.append({"level": "info", "key": "shared_models",
                      "text": f"{sum(skipped.values())} object placements use {len(skipped)} models that are not in this track's files "
                              f"({top}{', ...' if len(skipped) > 6 else ''}): NR2003's own shared objects (cones, safety trucks, "
                              "lights), not part of the track download. The track is complete without them; to include them, set "
                              "the NR2003 game folder in Settings and import again."})
    if moving:
        notes.append({"level": "info", "key": "moving",
                      "text": f"{sum(moving.values())} moving objects were left out ({', '.join(sorted(moving))}): they fly or drive "
                              "along a path in NR2003 and have no fixed place."})
    if missing_tex:
        top = ", ".join(sorted(missing_tex)[:6])
        notes.append({"level": "info", "key": "textures",
                      "text": f"{len(missing_tex)} textures are not in this track's files ({top}{', ...' if len(missing_tex) > 6 else ''}): "
                              "NR2003's shared skies / flags. Those parts are drawn plain."})

    # ---------------------------------------------------------------- lines, pits, grid, S/F (dlong / dlat -> xyz)
    def xyz(dlong, dlat, h=0.0):
        p = np.asarray(cl.dlong_dlat_to_xyz(np.asarray(dlong, np.float64), np.asarray(dlat, np.float64)), np.float64)
        if np.ndim(h) or h:
            p = p.copy()
            p[..., 2] = p[..., 2] + h
        return nr_to_ac(p)

    lap = float(cl.length) if hasattr(cl, "length") else (length_m or 0.0)
    rl_path = next((f for f in ("raceline.lp", "race.lp") if arc.has(f)), None)
    nr_speed = None
    if rl_path:
        lp = read_lp(arc.read(rl_path), lap)
        pts = xyz(lp["dlong"], lp["dlat"])
        d["line"]["points"] = np.round(pts, 3).tolist()
        nr_speed = lp["speed"]
        # edges: the racing surface's dlat limits at each dlong (from the track's cross sections)
        if True:
            lo, hi = edges(cl, lp["dlong"], lp["dlat"])
            d["line"]["left"] = np.round(np.maximum(hi - lp["dlat"], 0.5), 2).tolist()
            d["line"]["right"] = np.round(np.maximum(lp["dlat"] - lo, 0.5), 2).tolist()
        log(f"AI line {os.path.basename(rl_path)}: {len(pts)} points every {lp['step']:.1f} m")
    pl = cfg.get("pit_lane_0", {})
    if arc.has("pit0.lp") and lap:
        lp = read_lp(arc.read("pit0.lp"), lap)
        a = INI.num(pl, "merge_to_pit_line_dlong", None) or INI.num(cfg.get("ai_track", {}), "pace_merge_to_pit_line_dlong", None)
        b = INI.num(pl, "merge_from_pit_line_dlong", None) or INI.num(cfg.get("ai_track", {}), "pace_merge_from_pit_line_dlong", None)
        dl = lp["dlong"]
        if a is not None and b is not None:
            sel = (dl >= a) | (dl <= b) if a > b else (dl >= a) & (dl <= b)
            order = np.argsort(np.where(dl >= a, dl - a, dl + lap - a)) if a > b else np.argsort(dl)
            idx = [i for i in order if sel[i]]
        else:
            idx = list(range(len(dl)))
        lane = xyz(dl[idx], lp["dlat"][idx])
        d["pit"]["lane"] = np.round(lane, 3).tolist()
        log(f"pit lane pit0.lp: {len(lane)} points (dlong {a} -> {b})")
    d["pit"]["speed_limit_mph"] = INI.num(pl, "speed_limit_mph", 45.0) or 45.0
    d["pit"]["side"] = "right" if int(INI.num(pl, "lane_on_right", 1) or 1) else "left"
    def slots(S):
        """track.ini `dlong dlat angle` rows -> [{p, yaw}]: on the surface, turned `angle` radians from the track's
        direction (+ = towards the left; New Smyrna's stalls follow a pit road that bends away from the track)."""
        P3 = xyz(S[:, 0], S[:, 1])
        ahead = xyz((S[:, 0] + 2.0 * np.cos(S[:, 2])) % lap, S[:, 1] + 2.0 * np.sin(S[:, 2]))
        f = ahead - P3
        return [{"p": np.round(p, 3).tolist(), "yaw": float(np.arctan2(v[0], v[2]))} for p, v in zip(P3, f)]

    stalls = INI.stalls(pl)
    if stalls and lap:
        S = np.array([[s[0] % lap, s[1], s[2] if len(s) > 2 else 0.0] for s in stalls])
        if len(S) < MIN_STALLS:
            # NASCAR 26 fields need a stall per car: same stall row (dlong span, dlat), more stalls closer together
            d0 = S[0, 0]
            rel = np.mod(S[:, 0] - d0 + lap / 2, lap) - lap / 2          # signed offsets from stall 0 (row may wrap S/F)
            a_, b_ = rel.min(), rel.max()
            dl = np.linspace(b_, a_, MIN_STALLS) if rel[-1] < rel[0] else np.linspace(a_, b_, MIN_STALLS)
            S = np.stack([np.mod(d0 + dl, lap), np.interp(dl, np.sort(rel), S[np.argsort(rel), 1]),
                          np.interp(dl, np.sort(rel), S[np.argsort(rel), 2])], -1)
            log(f"pit stalls: {len(stalls)} in track.ini -> {MIN_STALLS} along the same row ({abs(b_ - a_) / (MIN_STALLS - 1):.1f} m apart)")
        d["pit"]["stalls"] = slots(S)
        log(f"pit stalls: {len(stalls)}")
    grid = INI.stalls(cfg.get("starting_grid_0", {}))
    if grid and lap:
        d["grid"] = slots(np.array([[g[0] % lap, g[1], g[2] if len(g) > 2 else 0.0] for g in grid]))
    if lap:
        lo, hi = edges(cl, np.array([0.0]), np.array([0.0]))
        a, b = xyz([0.0], [hi[0]])[0], xyz([0.0], [lo[0]])[0]
        d["sf"] = {"l": np.round(a, 3).tolist(), "r": np.round(b, 3).tolist()}
    # TV cameras (<track>.cam): each covers the stretch from its switch-in point to the next camera's
    cams = sorted(n for n in names if n.lower().endswith(".cam"))
    if cams and lap:
        from .cam import read_cam
        sets = read_cam(arc.read(cams[0]), lap)
        for si, cs in enumerate(sets):
            for j, c in enumerate(cs):
                p = xyz([c["dlong"]], [c["dlat"]], c["height"])[0]
                aim = xyz([c["dlong"]], [0.0])[0]
                f = aim - p
                f = f / max(np.linalg.norm(f), 1e-9)
                nxt = cs[(j + 1) % len(cs)]
                d["cameras"].append({"set": f"TV{si + 1}", "p": np.round(p, 3).tolist(), "fwd": np.round(f, 4).tolist(),
                                     "fov": round(max(8.0, min(60.0, 60.0 * c["zoom"] * 4)), 1),
                                     "in": round(((c["dlong"] + c["switch"]) % lap) / lap, 4),
                                     "out": round(((nxt["dlong"] + nxt["switch"]) % lap) / lap, 4)})
        log(f"TV cameras {os.path.basename(cams[0])}: {sum(len(c) for c in sets)} in {len(sets)} sets")
    sd = INI.floats(tr.get("starter_decision", ""))
    if sd and lap:
        d["settings"]["starter_decision"] = [round((lap - sd[0]) % lap, 1), round((lap - sd[1]) % lap, 1)]
    # races: NR2003's default length for Cup, shorter support races
    laps = int(INI.num(tr, "default_event_laps", 100) or 100)
    short = info["short"]
    d["events"] = {"Cup": {"enabled": True, "name": f"{short} {int(round(laps * lap / 1609.34 / 50.0) * 50) or laps}" if lap else f"{short} 300", "laps": laps, "stages": [round(laps * 0.25), round(laps * 0.25)]},
                   "OReilly": {"enabled": True, "name": f"{short} 200", "laps": max(10, round(laps * 0.65)), "stages": [round(laps * 0.18), round(laps * 0.18)]},
                   "Truck": {"enabled": True, "name": f"{short} 150", "laps": max(10, round(laps * 0.5)), "stages": [round(laps * 0.14), round(laps * 0.14)]},
                   "ARCA": {"enabled": True, "name": f"{short} 100", "laps": max(10, round(laps * 0.35)), "stages": []}}
    # line speeds from the line's shape (the editor can tune them)
    if d["line"]["points"] and nr_speed is not None:
        d["line"]["speed"] = np.round(nr_speed, 3).tolist()       # kept by finish_common as the "source" reference curve
    d["notes"] = notes
    finish_common(pr, log)
    return pr
