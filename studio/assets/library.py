"""The asset library: models you can place in any project. Stored once per user (settings "asset_dir", default
%APPDATA%\\N26TrackStudio2\\assets):
  store/mesh, store/tex     content-addressed like a project store (the same refs, so placing copies files by hash)
  assets/<id>.json          {id, name, category, tags, source, parts: [{name, mesh, material}], materials: {key: {...}},
                             bounds, verts, tris, created}
Assets come from OBJ / glTF / FBX files (models.py) or from objects already in a project ("Save to library"). Parts are
stored in the asset's own frame: origin at the bottom centre of its bounds, so a placed asset stands on the ground.
"""
import json
import os
import re
import time

import numpy as np

from .. import paths
from ..core import scene as SC
from ..core import tsm
from ..core.store import Store
from . import models as MD


class AssetError(ValueError):
    pass


def lib_dir():
    s = paths.load()
    return s.get("asset_dir") or os.path.join(paths.APP_DIR, "assets")


class Library:
    def __init__(self, root=None):
        self.root = root or lib_dir()
        self.store = Store(os.path.join(self.root, "store"))
        os.makedirs(os.path.join(self.root, "assets"), exist_ok=True)

    def _p(self, aid):
        if not re.fullmatch(r"[a-z0-9_\-]{1,64}", aid or ""):
            raise AssetError(f"bad asset id {aid!r}")
        return os.path.join(self.root, "assets", aid + ".json")

    def list(self):
        out = []
        d = os.path.join(self.root, "assets")
        for f in sorted(os.listdir(d)):
            if f.endswith(".json"):
                try:
                    a = json.load(open(os.path.join(d, f), encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                out.append({k: a.get(k) for k in ("id", "name", "category", "tags", "bounds", "verts", "tris", "source", "created")})
        return out

    def get(self, aid):
        p = self._p(aid)
        if not os.path.exists(p):
            raise AssetError(f"no asset {aid}")
        return json.load(open(p, encoding="utf-8"))

    def delete(self, aid):
        p = self._p(aid)
        if os.path.exists(p):
            os.remove(p)

    def update(self, aid, **kw):
        a = self.get(aid)
        for k in ("name", "category", "tags"):
            if k in kw and kw[k] is not None:
                a[k] = kw[k]
        if a["category"] not in SC.CATEGORIES:
            raise AssetError(f"unknown category {a['category']}")
        json.dump(a, open(self._p(aid), "w", encoding="utf-8"), indent=1)
        return a

    def _new_id(self, name):
        base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "asset"
        aid, k = base, 2
        while os.path.exists(self._p(aid)):
            aid, k = f"{base}_{k}", k + 1
        return aid

    def _save(self, name, category, parts, materials, source, tags=()):
        """parts: [(name, pos, nrm, uv, idx, material key)] in any frame -> re-centred, stored, asset.json written."""
        if not parts:
            raise AssetError("nothing to save")
        P = np.concatenate([p[1] for p in parts])
        lo, hi = P.min(0), P.max(0)
        origin = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        out, nv, nt = [], 0, 0
        for pname, pos, nrm, uv, idx, mk in parts:
            m = tsm.Mesh((pos - origin).astype(np.float32), np.asarray(idx, np.uint32), nrm=nrm, uv0=uv)
            out.append({"name": pname, "mesh": self.store.put_mesh(m), "material": mk})
            nv += len(pos)
            nt += len(idx) // 3
        aid = self._new_id(name)
        a = {"id": aid, "name": name, "category": category if category in SC.CATEGORIES else "prop", "tags": list(tags),
             "source": source, "parts": out, "materials": materials,
             "bounds": [[round(float(x), 3) for x in lo - origin], [round(float(x), 3) for x in hi - origin]],
             "verts": nv, "tris": nt, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(a, open(self._p(aid), "w", encoding="utf-8"), indent=1)
        return a

    # ---- from files
    def import_model(self, path, name=None, category="prop", z_up=False, scale=1.0):
        m = MD.read_model(path, z_up=z_up, scale=scale)
        mats = {}
        for k, md in m.materials.items():
            tex = None
            if md.get("texture"):
                fname, data = md["texture"]
                tex = self.store.put("tex", data, os.path.splitext(fname)[1] or ".png")
            if tex is None:
                tex = self.store.put("tex", solid_png(md["color"]), ".png")      # the build wants a texture on every material
            mats[k] = {"name": md["name"], "blend": md["blend"], "two_sided": md["two_sided"], "color": md["color"],
                       "tex": tex}
        parts = [(p.name, p.pos, p.nrm, p.uv, p.idx, p.material) for p in m.parts]
        return self._save(name or m.name, category, parts, mats, {"kind": os.path.splitext(path)[1].lower().lstrip("."),
                                                                   "file": os.path.basename(path)})

    # ---- from a project
    def save_from_project(self, pr, ids, name, category=None):
        sc = pr.scene
        W = SC.world_matrices(sc)
        seen, parts, mats = set(), [], {}
        cats = []

        def walk(nid):
            if nid in seen or nid not in sc["nodes"]:
                return
            seen.add(nid)
            n = sc["nodes"][nid]
            if n.get("deleted"):
                return
            if n["kind"] == "mesh" and n.get("mesh") and not (n.get("tags") or {}).get("skinned"):
                m = pr.store.mesh(n["mesh"])
                M = W[nid]
                pos = m.pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
                nrm = None
                if m.nrm is not None:
                    nrm = m.nrm.astype(np.float64) @ np.linalg.inv(M[:3, :3])
                    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)).astype(np.float32)
                idx = np.asarray(m.idx, np.uint32)
                if np.linalg.det(M[:3, :3]) < 0:
                    idx = idx.reshape(-1, 3)[:, [0, 2, 1]].ravel()
                mk = n.get("material") or "default"
                if mk not in mats:
                    sm = sc["materials"].get(mk) or {}
                    diff = (sm.get("tex") or {}).get("diffuse")
                    tex = None
                    if diff and pr.store.has("tex", diff):
                        tex = self.store.put("tex", pr.store.get("tex", diff), os.path.splitext(diff)[1])
                    if tex is None:
                        tex = self.store.put("tex", solid_png([0.7, 0.7, 0.7]), ".png")
                    mats[mk] = {"name": sm.get("name") or mk, "blend": sm.get("blend") or "opaque",
                                "two_sided": bool(sm.get("two_sided")), "color": [1.0, 1.0, 1.0], "tex": tex}
                parts.append((n["name"], pos, nrm, m.uv0, idx, mk))
                cats.append(n.get("category"))
            for c in n.get("children") or []:
                walk(c)
        for i in ids:
            walk(i)
        if not parts:
            raise AssetError("the selection has no meshes")
        cat = category or max(set(cats), key=cats.count)
        return self._save(name, cat, parts, mats, {"kind": "project", "file": pr.header.get("name"), "ids": list(ids)})

    # ---- into a project
    def place_changes(self, pr, aid, at, yaw_deg=0.0, parent=None, scale=1.0):
        """-> (label, changes, group id). Files are copied into the project store; materials added once per asset (reused
        when the asset was placed before)."""
        a = self.get(aid)
        sc = pr.scene
        ch = []
        mat_ids = {}
        for k, md in a["materials"].items():
            mid = SC.stable_id("asset", aid, k)
            mat_ids[k] = mid
            if mid in sc["materials"]:
                continue
            tex = md.get("tex")
            if tex:
                pr.store.put("tex", self.store.get("tex", tex), os.path.splitext(tex)[1])
            m = SC.material(mid, f"{a['name']}: {md['name']}", blend=md.get("blend") or "opaque",
                            two_sided=bool(md.get("two_sided")), shader="ksPerPixelAT" if md.get("blend") == "cutout" else "ksPerPixel",
                            tex={"diffuse": tex}, props={"color": md.get("color")}, src={"kind": "asset", "asset": aid, "key": k})
            ch.append({"doc": "scene", "path": ["materials", mid], "new": m})
        half = math_yaw(yaw_deg)
        gid = SC.new_id()
        g = SC.node(gid, a["name"], kind="group", parent=parent, category=a["category"],
                    t=[float(x) for x in at], r=half, s=[scale] * 3, src={"kind": "asset", "asset": aid})
        ch += SC.ch_add_node(sc, g)
        kids = []
        for p in a["parts"]:
            ref = p["mesh"]
            if not pr.store.has("mesh", ref):
                pr.store.put("mesh", self.store.get("mesh", ref), "tsm")
            nid = SC.new_id()
            kids.append(nid)
            ch.append({"doc": "scene", "path": ["nodes", nid], "new": SC.node(nid, p["name"], parent=gid, mesh=ref,
                                                                              material=mat_ids.get(p["material"]),
                                                                              category=a["category"])})
        ch.append({"doc": "scene", "path": ["nodes", gid, "children"], "new": kids})
        return f"Place {a['name']}", ch, gid


def math_yaw(deg):
    import math
    h = math.radians(deg) / 2
    return [0.0, math.sin(h), 0.0, math.cos(h)]


def solid_png(rgb, size=4):
    import io
    from PIL import Image
    c = tuple(int(max(0.0, min(1.0, float(x))) ** (1 / 2.2) * 255 + 0.5) for x in (list(rgb) + [1, 1, 1])[:3])   # linear -> sRGB
    b = io.BytesIO()
    Image.new("RGB", (size, size), c).save(b, "PNG")
    return b.getvalue()
