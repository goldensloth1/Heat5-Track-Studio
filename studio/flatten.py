"""v2 project -> a v1-shaped project folder (<project>/build/flat), so the proven v1 export code (studio/export: AC folder,
recipe, trackport pipeline, cook, zip) builds it unchanged.

Rules (they reproduce what the v1 importer would have written, checked by tests/parity_export.py):
- one v1 object per v2 mesh node, in v1 order (NR2003: the v1 object order kept in tags.v1_id; AC: tree order = kn5 order);
- v1 `render` = in_game and (no LOD range or lodIn <= 0) and not deleted (v1's AC rule); skinned meshes left out (v1 never
  had them); `hidden` is editor-only and does not change the build;
- each mesh written once (local space, TSM1) with the node's WORLD matrix on the object;
- materials keyed by their v1 key; an AC material whose texture or blend differs from the source layer is written as edited
  (plain material with the store texture), an untouched one keeps its kn5 source so the export re-reads the source track;
- track.json keys and settings 1:1.
"""
import json
import os
import shutil

import numpy as np

from .core import lamps as LAMPS
from .core import scene as S
from .core import tsm
from .h5 import pitway as PITWAY
from .legacy import project_v1 as P1


def _v1_order(nodes):
    def key(n):
        v = (n.get("tags") or {}).get("v1_id")
        return int(v[1:]) if isinstance(v, str) and v[1:].isdigit() else None
    keys = [key(n) for n in nodes]
    if nodes and all(k is not None for k in keys):
        return [n for _, n in sorted(zip(keys, nodes), key=lambda x: x[0])]
    return nodes


# m. One tree 3.5e31 m up (Nelson Ledges, NR2003) and the search for "is a wall drawn here" ran over its number range: it found nothing
# anywhere, and most of the track's real walls were taken out as invisible ones
FAR = 200000.0


def flatten(pr, out=None, log=print):
    """-> legacy_project_v1.Project for the v1 exporter."""
    out = out or pr.p("build", "flat")
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)
    os.makedirs(os.path.join(out, "textures"), exist_ok=True)
    sc, tr, se = pr.scene, pr.track, pr.settings
    src_scene = pr.source_doc("scene") or {"materials": {}}
    hdr = pr.header
    d = P1.new_project(hdr["id"], hdr["name"], hdr.get("source") or {})
    for k in ("info", "surfaces", "line", "pit", "sf", "grid", "gates", "cameras", "events", "notes"):
        if tr.get(k) is not None:
            d[k] = json.loads(json.dumps(tr[k]))
    if isinstance(d.get("line"), dict):
        d["line"].setdefault("step", 3.0)
    d["settings"].update({k: v for k, v in se.items() if not k.startswith("_")})
    d["v2_folder"] = pr.folder                 # the release zip goes into the real project, not this flat copy

    # materials
    used_tex = {}
    lamps = LAMPS.find(sc)[0] if se.get("time_of_day") in ("night", "both") else ()

    names_taken = {}

    def tex_file(ref, name=None):
        """The texture's own file name (the build names kn5 textures after it); a hash name when it is new or taken."""
        if ref not in used_tex:
            ext = os.path.splitext(ref)[1]
            if not name or names_taken.get(name.lower(), ref) != ref:
                name = f"{ref.split('.')[0][:16]}{ext}"
            names_taken[name.lower()] = ref
            rel = f"textures/{name}"
            dst = os.path.join(out, rel)
            if not os.path.exists(dst):
                shutil.copyfile(pr.store.path("tex", ref), dst)
            used_tex[ref] = rel
        return used_tex[ref]

    mkey = {}
    for mid, m in sc["materials"].items():
        key = (m.get("tags") or {}).get("v1_key") or mid
        mkey[mid] = key
        srcm = (src_scene.get("materials") or {}).get(mid) or {}
        diff = (m.get("tex") or {}).get("diffuse")
        rec = {"alpha": m.get("blend") or "opaque", "shader": m.get("shader")}
        if m.get("ground"):
            rec["ground"] = m["ground"]
        if m.get("glow"):
            rec["glow"] = True
        if mid in lamps:
            rec["lamp"] = True                # a track light: glows in a night race (h5/night.py)
        s = m.get("src") or {}
        if s.get("kind") == "kn5":
            rec["source"] = {"kind": "kn5", "file": s["file"], "name": s["name"]}
            if diff != (srcm.get("tex") or {}).get("diffuse"):
                rec["edited"] = True          # a replaced texture: written as a plain material (the v1 rule)
        orig_name = (m.get("tags") or {}).get("tex_file") if diff == (srcm.get("tex") or {}).get("diffuse") else None
        rec["texture"] = tex_file(diff, orig_name) if diff and (s.get("kind") != "kn5" or rec.get("edited")) else None
        # Heat 5 build extras (h5/visual.py): a normal / detail map on a plain material, its strength and tile size, two-sided cut-outs
        for slot in ("normal", "detail"):
            ref = (m.get("tex") or {}).get(slot)
            if ref and s.get("kind") != "kn5" and pr.store.has("tex", ref):
                rec[slot] = tex_file(ref)
        # CSP changes made at import (importers/ac/csp.py): the build applies them over the kn5 it re-reads (h5/visual.py)
        cs = (m.get("tags") or {}).get("csp_set")
        if cs:
            rec["csp"] = {"props": dict(cs.get("props") or {}), "shader": cs.get("shader"),
                          "tex": {sl: tex_file(r) for sl, r in (cs.get("tex") or {}).items() if r and pr.store.has("tex", r)}}
        for k in ("detail_strength", "detail_tile_m", "two_sided"):
            if m.get(k) is not None:
                rec[k] = m[k]
        d["materials"][key] = rec

    # meshes + objects
    W = S.world_matrices(sc)
    mesh_id = {}
    nodes = [n for n in S.walk(sc) if n["kind"] == "mesh" and n.get("mesh")]
    nodes = _v1_order(nodes)
    n_skip = {"skinned": 0, "deleted": 0}
    lost, sane = [], {}
    for n in nodes:
        tags = n.get("tags") or {}
        if tags.get("skinned"):
            n_skip["skinned"] += 1
            continue
        ref = n["mesh"]
        if ref not in mesh_id:
            mid = f"m{len(mesh_id)}"
            m = pr.store.mesh(ref)
            P1.write_mesh(os.path.join(out, "meshes", mid + ".bin"), m.pos, m.idx.reshape(-1, 3), m.nrm, m.uv0)
            d["meshes"][mid] = {"file": f"meshes/{mid}.bin", "material": mkey.get(n.get("material")),
                                "verts": int(len(m.pos)), "tris": int(len(m.idx) // 3)}
            mesh_id[ref] = mid
        mid = mesh_id[ref]
        M = W[n["id"]]
        if ref not in sane:
            pos = np.asarray(pr.store.mesh(ref).pos, np.float64)
            sane[ref] = np.r_[pos.min(0), pos.max(0)] if len(pos) and np.isfinite(pos).all() else (None if len(pos) else np.zeros(6))
        box = sane[ref]
        if box is not None:                                  # its corners in the world
            box = np.array([[box[a], box[b], box[c], 1.0] for a in (0, 3) for b in (1, 4) for c in (2, 5)]) @ np.asarray(M, np.float64).T[:, :3]
        if box is None or not np.isfinite(box).all() or np.abs(box).max() > FAR:
            lost.append(n["name"])
            continue
        # one v1 mesh carries one material: a node whose material differs from the first user gets its own mesh record
        mat = mkey.get(n.get("material"))
        if d["meshes"][mid]["material"] != mat:
            alt = f"{mid}_{len(d['meshes'])}"
            d["meshes"][alt] = dict(d["meshes"][mid], material=mat)
            mid = alt
        lod = n.get("lod")
        render = bool(n.get("in_game")) and (not lod or lod[0] <= 0) and not n.get("deleted")
        if n.get("deleted"):
            n_skip["deleted"] += 1
        src = n.get("src") or {}
        name = src.get("ref") if src.get("kind") == "nr2003" and src.get("ref") else n["name"]
        grp = n
        while grp.get("parent") and sc["nodes"][grp["parent"]].get("parent"):
            grp = sc["nodes"][grp["parent"]]
        group = sc["nodes"][grp["parent"]]["name"] if grp.get("parent") else n["name"]
        ident = np.allclose(M, np.eye(4), atol=0)
        d["objects"].append({"id": tags.get("v1_id") or n["id"], "name": name, "mesh": mid, "group": group,
                             "matrix": None if ident else M.T.reshape(-1).tolist(), "render": render,
                             "physics": n.get("collision"), "cast_shadows": bool(n.get("shadows", True)),
                             "transparent": bool(n.get("transparent")), **({"deleted": True} if n.get("deleted") else {}),
                             **({"ac_key": tags["ac_key"]} if tags.get("ac_key") else {})})
    if lost:
        log(f"  {len(lost)} object(s) left out, their place or shape is a broken number in the download (more than {FAR / 1000:.0f} km away): "
            + ", ".join(sorted(set(lost))[:6]))
    with open(os.path.join(out, "project.json"), "w", encoding="utf-8") as f:
        json.dump(d, f)
    log(f"flattened for the build: {len(d['objects'])} objects, {len(d['meshes'])} meshes, {len(d['materials'])} materials, "
        f"{len(used_tex)} textures (left out: {n_skip['skinned']} skinned, {n_skip['deleted']} deleted)")
    flat = P1.Project(out)

    def tris(o):
        v, i, _, _ = flat.object_world(o)
        return np.asarray(v, np.float64)[i]
    if PITWAY.reroute(flat.d, tris, log):
        flat.save()
    return flat
