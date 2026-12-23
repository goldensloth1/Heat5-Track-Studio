"""Assetto Corsa track -> v2 scene (Track Studio 2, 2026-12-04).

What is kept that the v1 importer flattened (map 01 section 12.1):
- the kn5 node tree: every transform node becomes a group node with its LOCAL transform; meshes stay in local space, so
  identical meshes are stored once (content store) and instanced;
- LOD ranges (lod = [lodIn, lodOut]) apart from visibility: in_game = renderable and visible and active; the exporter applies
  the v1 rule (lodIn <= 0) unless told otherwise, so builds match v1;
- skinned meshes (bind pose, tags.skinned: v1 dropped them);
- every texture slot at the kn5's full size and format (dds / png bytes as embedded), every material property (+ the v2..v4
  vectors), the blend / alpha-test flags, depth mode;
- tangents and the models.ini POSITION / ROTATION values (tags only: AC does not apply them, see the check in the code).
Track data (stalls, grid, S/F, AI line, pit lane, TV cameras, kind / length / speeds) comes from the v1 code unchanged, so it
matches the v1 import exactly.
"""
import configparser
import os
import re

import numpy as np

from ...core import scene as S
from ...core import tsm
from ...legacy import ac_importer_v1 as V1
from ...legacy import project_v1 as P1
from .. import convert_v1
from . import kn5 as KN5

SLOT = {"txDiffuse": "diffuse", "txNormal": "normal", "txDetail": "detail", "txMask": "mask", "txMaps": "maps"}


def read_models_ini(folder, layout):
    """-> [(file, {position, rotation, section})] (dynamic objects skipped, like AC's static scene)."""
    ini = os.path.join(folder, f"models_{layout}.ini" if layout else "models.ini")
    if not os.path.exists(ini):
        # only real files: Content Manager's "unpacked-<name>.kn5" folders end in .kn5 too
        return [(f, {}) for f in sorted(os.listdir(folder)) if f.lower().endswith(".kn5") and os.path.isfile(os.path.join(folder, f))]
    out, sec, cur = [], "", None
    for line in open(ini, encoding="utf-8", errors="replace"):
        line = line.split(";", 1)[0].strip()
        if line.startswith("["):
            sec = line.upper()
            cur = None
        elif "=" in line and not sec.startswith("[DYNAMIC_OBJECT"):
            k, v = [x.strip() for x in line.split("=", 1)]
            k = k.upper()
            if k == "FILE":
                cur = {"section": sec.strip("[]")}
                out.append((v, cur))
            elif cur is not None and k in ("POSITION", "ROTATION"):
                try:
                    cur[k.lower()] = [float(x) for x in v.split(",")][:3]
                except ValueError:
                    pass
    return out


def blend_of(mat):
    sh = mat["shader"]
    alpha = "blend" if mat.get("blend") else ("cutout" if mat.get("alphaTested") else "opaque")
    if "_AT" in sh and "MultiMap" in sh and alpha == "opaque":
        alpha = "cutout"
    return alpha


class _Fake:
    """Just enough of the v1 Project for the v1 finish_common / banking_under (collision triangles in world space)."""

    def __init__(self, d, tris_by_obj):
        self.d = d
        self._t = tris_by_obj
        self.folder = "(v2 import)"

    def object_world(self, o):
        p, idx = self._t[o["mesh"]]
        return p, idx, None, None

    def save(self):
        pass


def import_ac(store, folder, layout=None, log=print):
    """-> (name, scene, track, settings, report)."""
    folder = os.path.abspath(folder)
    base = os.path.basename(folder.rstrip("\\/"))
    # details (same rules as v1)
    ui = {}
    cands = ([os.path.join(folder, "ui", layout, "ui_track.json")] if layout else []) + \
        [os.path.join(folder, "ui", "ui_track.json"), os.path.join(folder, "ui", base, "ui_track.json")]
    from ...sources.library import read_ui_json
    for c in cands:
        if os.path.exists(c):
            ui = read_ui_json(c)
            if ui:
                break
    name = (str(ui.get("name") or "")).strip() or base
    d = P1.new_project(base, name, {"kind": "ac", "path": folder, "layout": layout})
    d["info"].update(name=name, short=V1.short_name(name), city=str(ui.get("city") or ""), country=str(ui.get("country") or "") or "USA")
    ll = V1.geotags(ui.get("geotags"))
    if ll:
        d["info"].update(latitude=ll[0], longitude=ll[1], timezone=float(round(ll[1] / 15.0)))
    from ...sources.library import length_m
    lm = length_m(ui.get("length"))
    if lm:
        d["info"]["length_mi"] = round(lm / 1609.34, 3)
    author = str(ui.get("author") or "").strip()

    skeys = V1.surface_keys(folder, layout)
    files = [(f, mi) for f, mi in read_models_ini(folder, layout) if not re.search(V1.SKIP_FILES, f, re.I)]
    # CSP (Custom Shaders Patch) config: extra models it inserts are read like the track's own kn5 files (csp.py)
    from ... import paths as _paths
    from . import csp as CSP
    ac_dir = _paths.load().get("ac_tracks_dir")
    loaded = {os.path.basename(f).lower() for f, _ in files}
    csp_models, seen_p = [], set()
    for e in CSP.extra_models(folder, layout, ac_dir):
        if e["file"] and e["file"].lower() not in loaded:
            continue                                 # it changes a kn5 this layout does not use
        csp_models.append(e)
        if e["path"] not in seen_p:
            seen_p.add(e["path"])
            files.append((e["path"], {"section": "CSP MODEL_REPLACEMENT"}))
    tex_by_name = {}
    group_of = {}

    def physics_of(nm, file, renderable):   # the v1 rule, verbatim
        m = re.match(r"^\d+([A-Za-z][A-Za-z_\-]*?)(?:[\d._]|$)", nm)
        if not m:
            return None, None
        b = m.group(1).upper()
        key = next((k for k in sorted(skeys, key=len, reverse=True) if nm.upper().lstrip("0123456789").startswith(k)), None)
        if key is None:
            key = next((k for k in sorted(skeys, key=len) if k.startswith(b)), None)
        if key is None and not (re.search(r"phys|coll", file, re.I) or not renderable):
            return None, None
        return V1.map_surface(key or b, skeys.get(key, {}) if key else {}), (key or b)

    B = S.Builder()
    refs = {}
    rep = {"files": 0, "meshes": 0, "skinned": 0, "groups": 0, "unique_meshes": 0, "materials": 0, "textures": 0,
           "physics_only": 0, "lod_far": 0, "missing_files": [], "positioned_files": []}
    tex_seen = {}
    collision = {}           # node id -> (world pos, idx) for finish_common
    used_ids = set()
    mesh_refs = set()

    for f, mi in files:
        path = os.path.join(folder, f)
        if not os.path.exists(path):
            log(f"missing {f}, skipped")
            rep["missing_files"].append(f)
            continue
        if not os.path.isfile(path):
            log(f"{f} is a folder, not a model file (an unpacked copy?): skipped")
            continue
        log(f"reading {f} ...")
        try:
            k = KN5.read(path, with_texture_data=True)
        except PermissionError:
            raise RuntimeError(f"Windows won't let the studio read {f}. If the studio folder is inside OneDrive, move it somewhere "
                               "outside OneDrive (for example C:\\Heat 5 Track Studio) or make the files available offline, and close "
                               "any program that has the track open, then import again.")
        rep["files"] += 1
        texref = {}
        for t in k["textures"]:
            data = t.get("data")
            if not data:
                continue
            h = tex_seen.get(id(data))
            ext = os.path.splitext(t["name"])[1] or ".dds"
            texref[t["name"]] = store.put("tex", data, ext)
            tex_by_name.setdefault(t["name"], texref[t["name"]])
        mat_ids = []
        for mat in k["materials"]:
            mid = S.stable_id("mat", f, mat["name"])
            tex = {}
            for sampler, (slot, tname) in mat["textures"].items():
                r = texref.get(tname)
                tex[sampler] = r
                if sampler in SLOT:
                    tex[SLOT[sampler]] = r
            tex.setdefault("diffuse", None)
            props = dict(mat.get("props") or {})
            B.add_material(S.material(mid, mat["name"], blend=blend_of(mat), shader=mat["shader"], tex=tex, props=props,
                                      src={"kind": "kn5", "file": f, "name": mat["name"]},
                                      tags={"depthMode": mat.get("depthMode"), "props_vec": mat.get("props_vec") or {},
                                            "tex_names": {s: v[1] for s, v in mat["textures"].items()},
                                            "v1_key": f"{os.path.splitext(f)[0]}::{mat['name']}"}))
            mat_ids.append(mid)
        rep["materials"] += len(mat_ids)
        stem = os.path.splitext(os.path.basename(f))[0]
        root = k["root"]
        fid = S.stable_id("kn5", f)
        group_of[f] = fid
        pos_off = mi.get("position") or [0.0, 0.0, 0.0]
        rot = mi.get("rotation") or [0.0, 0.0, 0.0]
        if any(abs(x) > 1e-9 for x in pos_off) or any(abs(x) > 1e-9 for x in rot):
            rep["positioned_files"].append({"file": f, "position": pos_off, "rotation": rot})
            # NOT applied, on purpose: checked 2026-12-04 on Long Beach, physics_road_surface.kn5 (POSITION=295,20,325) lines up
            # with the road in x/z only WITHOUT the offset (median 0.0 m vs 197 m with it), so AC does not use these values
            log(f"  models.ini lists {f} at {pos_off} rotation {rot}: kept in tags, not applied (AC ignores it, like v1)")
        rt, rr, rs = S.decompose(root["matrix"].astype(np.float64).T) if root["type"] == 1 else ([0, 0, 0], [0, 0, 0, 1], [1, 1, 1])
        B.add(S.node(fid, stem, kind="group", category=convert_v1.categorize(stem), t=rt, r=rr, s=rs,
                     src={"kind": "kn5", "ref": f}, tags={"models_ini": mi} if mi else {}))
        rep["groups"] += 1
        occ = {}

        def nid_for(path_names):
            key = "/".join(path_names)
            n = occ.get(key, 0)
            occ[key] = n + 1
            i = S.stable_id("kn5node", f, key, n)
            while i in used_ids:            # practically never; keeps ids unique even on a hash clash
                i = S.stable_id("kn5node", f, key, n, len(used_ids))
            used_ids.add(i)
            return i

        def walk(n, parent_id, world_rm, names):
            """world_rm: row-major world matrix (the kn5 / v1 convention: world = local @ parent)."""
            nm = n["name"]
            if n["type"] == 1:
                w = n["matrix"].astype(np.float64) @ world_rm
                if nm.upper().startswith("AC_"):
                    refs[nm.upper()] = w    # helper dummies (start, pits, timing, audio) -> track data
                    if not n["children"]:
                        return
                gid = nid_for(names + [nm])
                t, r, s = S.decompose(n["matrix"].astype(np.float64).T)
                B.add(S.node(gid, nm, kind="group", parent=parent_id, t=t, r=r, s=s,
                             category=convert_v1.categorize(nm, stem), src={"kind": "kn5", "ref": f"{f}:{'/'.join(names + [nm])}"},
                             tags={} if n.get("active", 1) else {"inactive": True}))
                rep["groups"] += 1
                for c in n["children"]:
                    walk(c, gid, w, names + [nm])
                return
            if nm.upper().startswith("AC_"):
                refs.setdefault(nm.upper(), world_rm)
            if len(n["idx"]) < 3 or V1.MARKER.match(nm):
                return
            v = n["verts"]
            tan = np.c_[v["tan"].astype(np.float32), np.ones(len(v), np.float32)]
            mesh = tsm.Mesh(v["pos"].astype(np.float32), n["idx"].astype(np.uint32), nrm=v["nrm"].astype(np.float32),
                            uv0=v["uv"].astype(np.float32), tan=tan)
            ref = store.put_mesh(mesh)
            mesh_refs.add(ref)
            renderable = bool(n.get("renderable", 1)) and bool(n.get("visible", 1))
            phys, akey = physics_of(nm, f, renderable)
            in_game = renderable and n.get("active", 1) == 1
            lod = [float(n.get("lodIn", 0.0)), float(n.get("lodOut", 0.0))]
            tags = {}
            if akey:
                tags["ac_key"] = akey
            if n["type"] == 3:
                tags["skinned"] = True
                tags["bones"] = [b[0] for b in n.get("bones", [])]
                rep["skinned"] += 1
            if n.get("layer"):
                tags["layer"] = n["layer"]
            if not renderable and phys:
                rep["physics_only"] += 1
            if lod[0] > 0:
                rep["lod_far"] += 1
            mat = mat_ids[n["material"]] if 0 <= n["material"] < len(mat_ids) else None
            mid_ = nid_for(names + [nm])
            B.add(S.node(mid_, nm, kind="mesh", parent=parent_id, mesh=ref, material=mat,
                         category=convert_v1.categorize(nm, stem, phys), in_game=in_game, collision=phys,
                         lod=lod if (lod[0] > 0 or lod[1] > 0) else None,
                         shadows=bool(n.get("castShadows", 1)), transparent=bool(n.get("transparent", 0)),
                         src={"kind": "kn5", "ref": f"{f}:{'/'.join(names + [nm])}"}, tags=tags))
            rep["meshes"] += 1
            if phys:
                p = np.c_[v["pos"].astype(np.float64), np.ones(len(v))] @ world_rm
                collision[mid_] = (p[:, :3], n["idx"].reshape(-1, 3).astype(np.int64))

        w0 = root["matrix"].astype(np.float64) if root["type"] == 1 else np.eye(4)
        if root["type"] == 1:
            for c in root["children"]:
                walk(c, fid, w0, [root["name"]])
        else:
            walk(root, fid, np.eye(4), [])

    rep["csp"] = CSP.apply(B.scene, store, folder, layout, ac_dir, tex_by_name, log=log)
    CSP.place_inserted(B.scene, csp_models, group_of, log=log)
    rep["unique_meshes"] = len(mesh_refs)
    rep["textures"] = len(store.all_refs("tex"))
    log(f"{rep['meshes']} meshes ({rep['unique_meshes']} unique), {rep['groups']} groups, {rep['materials']} materials, "
        f"{rep['textures']} textures, {rep['skinned']} skinned, {rep['physics_only']} physics only, {rep['lod_far']} far LODs")

    # ---- track data: the v1 code (refs, AI, cameras), verbatim in effect
    def pos_fwd(k):
        w = refs[k]
        return w[3, :3].tolist(), w[2, :3].tolist()
    i = 0
    while f"AC_PIT_{i}" in refs:
        p, fw = pos_fwd(f"AC_PIT_{i}")
        d["pit"]["stalls"].append({"p": p, "yaw": float(np.arctan2(fw[0], fw[2]))})
        i += 1
    i = 0
    while f"AC_START_{i}" in refs:
        p, fw = pos_fwd(f"AC_START_{i}")
        d["grid"].append({"p": p, "yaw": float(np.arctan2(fw[0], fw[2]))})
        i += 1
    if "AC_TIME_0_L" in refs and "AC_TIME_0_R" in refs:
        d["sf"] = {"l": refs["AC_TIME_0_L"][3, :3].tolist(), "r": refs["AC_TIME_0_R"][3, :3].tolist()}
    from ... import geometry as G
    lbase = os.path.join(folder, layout) if layout else folder
    for sub in ("ai", "offline_ai"):
        fa = os.path.join(lbase, sub, "fast_lane.ai")
        if os.path.exists(fa):
            p, ex = V1.read_ai(fa)
            pts, extra, total = G.resample(p, 3.0, True, {"speed": ex[:, 0], "left": ex[:, 5], "right": ex[:, 6]} if ex is not None else None)
            d["line"]["points"] = np.round(pts, 3).tolist()
            if ex is not None:
                for kk in ("speed", "left", "right"):
                    d["line"][kk] = np.round(extra[kk], 3).tolist()
            log(f"AI line {sub}/fast_lane.ai: {len(pts)} points, {total:.0f} m")
            pa = os.path.join(lbase, sub, "pit_lane.ai")
            if os.path.exists(pa):
                q, _ = V1.read_ai(pa)
                qq, _, tl = G.resample(q, 3.0, False)
                d["pit"]["lane"] = np.round(qq, 3).tolist()
                log(f"pit lane: {len(qq)} points, {tl:.0f} m")
            break
    ddir = os.path.join(lbase, "data")
    for cf in sorted(os.listdir(ddir)) if os.path.isdir(ddir) else []:
        if re.match(r"cameras(_\d+)?\.ini$", cf, re.I):
            cp = configparser.ConfigParser(strict=False, interpolation=None)
            try:
                cp.read(os.path.join(ddir, cf), encoding="utf-8")
            except Exception:
                continue
            for s_ in cp.sections():
                if not s_.upper().startswith("CAMERA_"):
                    continue
                c = cp[s_]
                try:
                    p = [float(x) for x in c.get("POSITION").split(",")]
                    fw = [float(x) for x in c.get("FORWARD", "0,0,1").split(",")]
                except Exception:
                    continue
                d["cameras"].append({"set": os.path.splitext(cf)[0], "p": p, "fwd": fw,
                                     "fov": float(c.get("MAX_FOV", "30").split(";")[0] or 30),
                                     "in": float(c.get("IN_POINT", "0").split(";")[0] or 0),
                                     "out": float(c.get("OUT_POINT", "0").split(";")[0] or 0)})
    # finish_common needs the drivable collision triangles (banking) in world space: same rule as v1 (render-independent)
    d["objects"] = [{"physics": B.scene["nodes"][nid]["collision"], "mesh": nid} for nid in collision]
    V1.finish_common(_Fake(d, collision), log=log)
    d.pop("objects")

    track = {kk: d.get(kk) for kk in convert_v1.TRACK_KEYS}
    track["line"] = {kk: v for kk, v in track["line"].items() if kk not in ("step", "bank_deg")}
    settings = {kk: v for kk, v in d["settings"].items() if kk in convert_v1.SETTINGS_KEYS}
    if author:
        settings["source_author"] = author
    bad = S.check(B.scene)
    if bad:
        raise ValueError("AC scene is not sound: " + "; ".join(bad[:5]))
    return name, B.scene, track, settings, rep
