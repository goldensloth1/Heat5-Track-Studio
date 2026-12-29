"""Write the port INTO a copy of the base track's bundle: <base>.sab (read from the game, never changed) -> <project>/build/h5/<bundle>.sab.

Generalised from heat5-dover-kart/tools/dk_build.py (itself heat5-lagunaseca / -stpete / -hickory), keeping every in-game lesson:
- reuse the base's own objects (no new GameObjects): art goes on plain render objects (Transform + MeshFilter + MeshRenderer, mesh in
  sharedAssets, no LOD member, no children: never a static-batched renderer, Hickory's vanishing art), moved under the root at identity;
- objects the gameplay code moves (pit banners, triggers, FlagOffset, TV cameras) never carry art (St. Pete review);
- materials: Standard with only the keyword sets compiled into the base (catalog kw_map); materials on scripted objects are never reused
  (Heat 5's ErrorHandler quits the game on an error log: St. Pete's GPU-animated flags read their material at start);
- every stock renderer off, its static-batch info cleared; stock colliders not reused are switched off; the base's other trigger boxes off;
- collision sets on the base's non-convex MeshColliders in <= 65000-vertex chunks, ground faces up, layer 9 ground / 11 walls; a collider
  under an inactive parent is switched on or moved to the root (Indy's Collision4, Gateway's inactive wall group); a collider with a
  built-in mesh gets a cloned mesh (Charlotte's PitExit_NoSkid);
- gameplay MonoBehaviours rewritten in their objects' local frames; TV cameras moved to the same lap fraction and side, every rig node
  keeping its clearance above the base's ground (Laguna Seca review);
- textures: DXT1 / DXT5 / RGBA32 only (BGRA32 draws white).
"""
import copy
import json
import math
import os
import pickle
import time

import numpy as np

from ..core import fsutil
from . import catalog as CAT
from . import dirt as DIRT
from . import night as NIGHT
from . import pitwarn
from .common import Ground, XF_TYPES, dds_read, q2m, q4, qconj, qmul, qrot, qyaw, v3


def fill_chunks(tris, limit):
    """Triangles in order -> as few runs as possible of at most `limit` different vertices each. Even splits by triangle count needed
    11 colliders where 8 do: walls of fence strips carry many more vertices per triangle than plain ones (Estoril)."""
    out, i = [], 0
    while i < len(tris):
        flat = tris[i:].ravel()
        first = np.zeros(len(flat), np.int64)
        first[np.unique(flat, return_index=True)[1]] = 1
        n = max(1, int(np.searchsorted(np.cumsum(first)[2::3], limit, side="right")))
        out.append(tris[i:i + n])
        i += n
    return out


class BuildError(RuntimeError):
    pass


PREFIX = "TS_"


def merge_cap(by_mat, room):
    """Vertices per merged mesh with which the materials' meshes fit into `room` render objects.  Counted the way they are packed
    (whole meshes in order): the plain sum / cap came out up to a few short and the build then stopped (Willow Springs, 207 for 204)."""
    def packed(cap):
        n = 0
        for lst in by_mat.values():
            held = 0
            for x in lst:
                k = len(x["pos"])
                if held and held + k > cap:
                    n, held = n + 1, 0
                held += k
            n += held > 0
        return n
    cap = 65000
    while packed(cap) > room:
        cap *= 2
    return cap


def share_objects(by_mat, room, casts):
    """More materials than render objects: one object can draw several materials (a sub-mesh each). The smallest materials share, the big
    ones keep their own. casts(mat) keeps shadow casters and the rest apart. -> list of material lists, at most `room` when possible."""
    n = {k: sum(len(c["pos"]) for c in v) for k, v in by_mat.items()}
    out = [[k] for k in sorted(by_mat, key=n.get)]
    while len(out) > room:
        a = out.pop(0)
        b = next((g for g in out if casts(g[0]) == casts(a[0])), None)
        if b is None:
            out.append(a)
            if len({casts(g[0]) for g in out}) == len(out):
                break
            continue
        b.extend(a)
        out.sort(key=lambda g: sum(n[k] for k in g))
    return out


def root_inverse(d):
    """Local (position, rotation, scale) that puts a child of the root transform tree d at identity in the world; None when no such
    frame exists (a turned root with uneven scale). An identity root gives exactly (0, 0, 0), (0, 0, 0, 1), (1, 1, 1)."""
    p, r, s = d["m_LocalPosition"], d["m_LocalRotation"], d["m_LocalScale"]
    pos, rot, sc = np.array([p["x"], p["y"], p["z"]], np.float64), (r["x"], r["y"], r["z"], r["w"]), np.array([s["x"], s["y"], s["z"]], np.float64)
    if not (np.isfinite(pos).all() and np.isfinite(sc).all() and np.isfinite(rot).all()) or np.abs(sc).min() < 1e-6:
        return None
    n = math.sqrt(sum(c * c for c in rot))
    if n < 1e-6:
        return None
    rot = tuple(c / n for c in rot)
    turned = abs(abs(rot[3]) - 1.0) > 1e-7
    if turned and np.ptp(sc) > 1e-6 * np.abs(sc).max():
        return None
    ic = qconj(rot) if turned else (0.0, 0.0, 0.0, 1.0)
    lp = (qrot(ic, -pos) if turned else -pos) / sc + 0.0          # + 0.0: no negative zeros in the file
    return tuple(float(c) for c in lp), tuple(float(c) + 0.0 for c in ic), tuple(float(c) for c in 1.0 / sc)


def build(pr, did, out_dir, bundle_name, log=print, multilevel=False):
    import UnityPy
    T0 = time.time()

    def say(*a):
        log(f"  [{time.time() - T0:5.1f}s]", *a)

    fx = json.load(open(os.path.join(CAT.donor_dir(did), "facts.json")))
    gp = json.load(open(os.path.join(out_dir, "gameplay.json")))
    col = np.load(os.path.join(out_dir, "collision.npz"))
    VIS = os.path.join(out_dir, "vis")
    vis = json.load(open(os.path.join(VIS, "materials.json")))
    meshes = pickle.load(open(os.path.join(VIS, "meshes.pkl"), "rb"))
    stock = {r["go"]: r for r in CAT.rows_of(did)}
    ROOT_NAME = fx["root"]
    OUT = os.path.join(out_dir, bundle_name)

    env = UnityPy.load(CAT.sab_path(did))
    bundle = next(iter(env.files.values()))
    files = {k.lower(): f for k, f in bundle.files.items() if hasattr(f, "objects")}
    shared = next(f for k, f in files.items() if k.endswith("sharedassets"))
    scene = next(f for k, f in files.items() if not k.endswith("sharedassets"))

    def SH(t):
        return [o for o in shared.objects.values() if o.type.name == t]

    def SC(t):
        return [o for o in scene.objects.values() if o.type.name == t]

    next_id = [max(shared.objects) + 1]

    def add_clone(proto):
        """New sharedAssets object of proto's type (never re-read it after save_typetree: read_typetree returns the source's data)."""
        o = copy.copy(proto)
        o.path_id = next_id[0]
        next_id[0] += 1
        shared.objects[o.path_id] = o
        return o

    # --- scene index
    go_obj = {o.path_id: o for o in SC("GameObject")}
    xf_obj = {o.path_id: o for t in XF_TYPES for o in SC(t)}          # both classes: Watkins Glen's pit exit light is a RectTransform
    xf_tree = {pid: o.read_typetree() for pid, o in xf_obj.items()}
    go_xf = {d["m_GameObject"]["m_PathID"]: pid for pid, d in xf_tree.items()}
    go_tree = {pid: o.read_typetree() for pid, o in go_obj.items()}
    comp = {}
    for t in ("MeshFilter", "MeshRenderer", "LODGroup", "MeshCollider", "BoxCollider", "SphereCollider", "CapsuleCollider"):
        for o in SC(t):
            comp.setdefault(t, {})[o.read_typetree()["m_GameObject"]["m_PathID"]] = o
    for t in ("MeshFilter", "MeshRenderer", "MeshCollider", "BoxCollider"):
        comp.setdefault(t, {})
    script_names = {o.path_id: o.read_typetree()["m_ClassName"] for o in SH("MonoScript")}
    mb_by_class = {}
    for o in SC("MonoBehaviour"):
        d = o.read_typetree()
        mb_by_class.setdefault(script_names.get(d["m_Script"]["m_PathID"], "?"), []).append(o)
    gid_by_name = {}
    for gid, r in stock.items():
        gid_by_name.setdefault(r["name"], gid)
    gid_by_path = {r["path"]: gid for gid, r in stock.items()}

    def mesh_world_tris(mesh_obj, row):
        d = mesh_obj.read_typetree()
        vd = d["m_VertexData"]
        n = vd["m_VertexCount"]
        ch0 = vd["m_Channels"][0]
        size = {0: 4, 1: 2, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 4, 8: 4}       # Unity 2017 channel formats (stock meshes mix them)
        strides = {}
        for c in vd["m_Channels"]:
            dim = c["dimension"] & 0xF
            if dim:
                strides[c["stream"]] = strides.get(c["stream"], 0) + size.get(c["format"], 4) * dim
        assert ch0["format"] == 0, "position channel not float32"
        raw = bytes(vd["m_DataSize"])
        st = strides[ch0["stream"]]
        V = np.frombuffer(raw[:n * st], np.float32).reshape(n, st // 4)[:, ch0["offset"] // 4:ch0["offset"] // 4 + 3].astype(np.float64)
        I = np.frombuffer(bytes(d["m_IndexBuffer"]), "<u4" if d.get("m_IndexFormat") else "<u2").astype(np.int64)
        R = q2m(row["rot"]) * np.array(row["scale"])
        return V @ R.T + np.array(row["pos"]), I.reshape(-1, 3)

    shared_mesh = {o.path_id: o for o in SH("Mesh")}
    _cg = []
    for o in SC("MeshCollider"):
        d = o.read_typetree()
        r = stock.get(d["m_GameObject"]["m_PathID"])
        if r and r["layer"] == 9 and r["active"] and not d["m_Convex"] and d["m_Mesh"]["m_FileID"] == 1 and d["m_Mesh"]["m_PathID"] in shared_mesh:
            try:
                _cg.append(mesh_world_tris(shared_mesh[d["m_Mesh"]["m_PathID"]], r))
            except Exception as e:
                say("base ground mesh skipped", r["path"], e)
    base_ground = Ground(_cg) if _cg else None
    our_ground = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm", "apron", "grass", "sand", "plane")])
    say(f"base {fx['display']} ({did}.sab): {len(go_tree)} objects, ground colliders read {len(_cg)}")

    def xf_world(x):
        """world (pos, rot, scale) of a transform from the bundle's own chain, composed the way catalog.extract does"""
        chain = []
        while x and x in xf_tree and len(chain) < 256:
            chain.append(xf_tree[x])
            x = xf_tree[x]["m_Father"]["m_PathID"]
        wp, wr, ws = np.zeros(3), (0.0, 0.0, 0.0, 1.0), np.ones(3)
        for d in reversed(chain):
            p, r, sc_ = d["m_LocalPosition"], d["m_LocalRotation"], d["m_LocalScale"]
            wp = wp + qrot(wr, ws * np.array([p["x"], p["y"], p["z"]]))
            wr = qmul(wr, (r["x"], r["y"], r["z"], r["w"]))
            ws = ws * np.array([sc_["x"], sc_["y"], sc_["z"]])
        return wp, wr, ws

    def parent_world(gid):
        fa = xf_tree[go_xf[gid]]["m_Father"]["m_PathID"]
        if not fa or fa not in xf_tree:
            return np.zeros(3), (0.0, 0.0, 0.0, 1.0), np.ones(3)
        r = stock.get(xf_tree[fa]["m_GameObject"]["m_PathID"])
        if r is None:              # no row in the base's extract (a RectTransform object in an extract made before they were read)
            return xf_world(fa)
        return np.array(r["pos"]), tuple(r["rot"]), np.array(r["scale"])

    def set_world(gid, pos, rot=(0.0, 0.0, 0.0, 1.0), scale=(1.0, 1.0, 1.0)):
        pp, prot, ps = parent_world(gid)
        d = xf_tree[go_xf[gid]]
        ic = qconj(prot)
        d["m_LocalPosition"] = v3(qrot(ic, np.asarray(pos, np.float64) - pp) / ps)
        d["m_LocalRotation"] = q4(qmul(ic, tuple(rot)))
        d["m_LocalScale"] = v3(np.asarray(scale, np.float64) / ps)
        xf_obj[go_xf[gid]].save_typetree(d)

    def set_go(gid, **kw):
        d = go_tree[gid]
        d.update(kw)
        go_obj[gid].save_typetree(d)

    # --- mesh writer: stream 0 pos, normal, tangent (Unity 2017 reads a stream in channel order), stream 1 uv0 + uv1
    def write_mesh(o, name, pos, nrm, tan, uv, uv1, tri, usage=0, clone_tree=None, subs=None):
        d = copy.deepcopy(clone_tree) if clone_tree is not None else o.read_typetree()
        n = len(pos)
        data = b""
        if n:
            s0 = np.zeros(n, dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("t", "<f4", 4)])
            s0["p"], s0["n"], s0["t"] = pos, nrm, tan
            s1 = np.zeros(n, dtype=[("a", "<f4", 2), ("b", "<f4", 2)])
            s1["a"], s1["b"] = uv, uv1
            data = s0.tobytes()
            data += b"\0" * ((16 - len(data) % 16) % 16)
            data += s1.tobytes()
        none = dict(stream=0, offset=0, format=0, dimension=0)
        ch = [dict(stream=0, offset=0, format=0, dimension=3), dict(stream=0, offset=12, format=0, dimension=3), none,
              dict(stream=1, offset=0, format=0, dimension=2), dict(stream=1, offset=8, format=0, dimension=2), none, none,
              dict(stream=0, offset=24, format=0, dimension=4)]
        d["m_VertexData"] = dict(m_CurrentChannels=155, m_VertexCount=n, m_Channels=[dict(c) for c in ch], m_DataSize=data)
        big = n > 65535
        d["m_IndexBuffer"] = (tri.astype("<u4" if big else "<u2").tobytes()) if n else b""
        d["m_IndexFormat"] = 1 if big else 0
        lo, hi = (pos.min(0), pos.max(0)) if n else (np.zeros(3), np.zeros(3))
        aabb = dict(m_Center=v3((lo + hi) / 2), m_Extent=v3((hi - lo) / 2))
        d["m_LocalAABB"] = aabb
        d["m_SubMeshes"] = [dict(firstByte=0, indexCount=len(tri) * 3, topology=0, baseVertex=0, firstVertex=0, vertexCount=n,
                                 localAABB=aabb)] if n else []
        if n and subs:                                     # [(first triangle, triangles, first vertex, vertices)]: one per material
            d["m_SubMeshes"] = []
            for t0, nt, v0, nv in subs:
                a, b = pos[v0:v0 + nv].min(0), pos[v0:v0 + nv].max(0)
                d["m_SubMeshes"].append(dict(firstByte=t0 * 3 * (4 if big else 2), indexCount=nt * 3, topology=0, baseVertex=0, firstVertex=v0,
                                             vertexCount=nv, localAABB=dict(m_Center=v3((a + b) / 2), m_Extent=v3((b - a) / 2))))
        d["m_Name"] = name
        d["m_MeshCompression"] = 0
        d["m_IsReadable"] = False
        d["m_KeepVertices"] = False
        d["m_KeepIndices"] = False
        d["m_MeshUsageFlags"] = usage
        d["m_BakedConvexCollisionMesh"] = []
        d["m_BakedTriangleCollisionMesh"] = []
        d["m_BindPose"], d["m_BoneNameHashes"], d["m_Skin"] = [], [], []
        d["m_RootBoneNameHash"] = 0
        if isinstance(d.get("m_Shapes"), dict):
            for k in d["m_Shapes"]:
                d["m_Shapes"][k] = []
        o.save_typetree(d)

    def flat_normals(v_, t):
        P = v_[t]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        N = np.zeros_like(v_, dtype=np.float64)
        for k in range(3):
            np.add.at(N, t[:, k], fn)
        return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)

    # --- textures
    def tex_tree(o, name, w, h, mips, fmt, data, srgb, sharp=True, ground=False, base=None):
        d = copy.deepcopy(base) if base is not None else o.read_typetree()
        d.update(m_Name=name, m_Width=w, m_Height=h, m_CompleteImageSize=len(data), m_TextureFormat=fmt, m_MipCount=mips, m_IsReadable=False,
                 m_ImageCount=1, m_TextureDimension=2, m_ColorSpace=1 if srgb else 0)
        d["image data"] = data
        d["m_StreamData"] = dict(offset=0, size=0, path="")
        if sharp:                                # ground is seen at a low angle: without the full anisotropy it blurs a few metres ahead
            d["m_TextureSettings"] = dict(m_FilterMode=2, m_Aniso=16 if ground else 4, m_MipBias=-0.4 if ground else 0.0, m_WrapU=0, m_WrapV=0, m_WrapW=0)
        o.save_typetree(d)

    tex_objs = SH("Texture2D")
    sprite_tex = {o.read_typetree()["m_RD"]["texture"]["m_PathID"] for o in SH("Sprite")}
    pool_tex = [o for o in tex_objs if o.path_id not in sprite_tex]
    tex_base = pool_tex[0].read_typetree()
    ground_tex = {s for m in vis["materials"].values() if m.get("road") or m.get("ground") for s in (m["main"], m["detail"], m["normal"], m.get("detail_normal")) if s}
    tex_id = {}
    it = iter(pool_tex)
    n_tex_clone = 0
    for stem, kind in vis["textures"].items():
        o = next(it, None)
        base = None
        if o is None:
            o = add_clone(pool_tex[0])
            base = tex_base
            n_tex_clone += 1
        w, h, mips, fmt, data = dds_read(os.path.join(VIS, "tex", stem + ".DDS"))
        assert fmt in (4, 10, 12), (stem, fmt)
        tex_tree(o, stem, w, h, mips, fmt, data, srgb=kind in ("albedo", "albedo_a", "detail"), ground=stem in ground_tex, base=base)
        tex_id[stem] = o.path_id
    grey = (bytes([0x10, 0x84, 0x10, 0x84]) + b"\0" * 4)          # one grey DXT1 block
    for o in it:
        tex_tree(o, PREFIX + "unused", 4, 4, 1, 10, grey, True, sharp=False)
    say(f"textures written {len(tex_id)} (cloned {n_tex_clone})")

    # --- materials: templates = base materials with exactly these Standard keyword sets
    shaders = {o.path_id: (o.read_typetree().get("m_ParsedForm") or {}).get("m_Name") for o in SH("Shader")}
    mat_objs = SH("Material")
    mat_tree = {o.path_id: o.read_typetree() for o in mat_objs}
    TPL, tpl_ids = {}, set()
    kw_map = fx["kw_map"]
    for kind, use in kw_map.items():
        kw = CAT.KW[use]
        pid, d = next((pid, d) for pid, d in sorted(mat_tree.items()) if shaders.get(d["m_Shader"]["m_PathID"]) == "Standard" and d["m_ShaderKeywords"] == kw)
        TPL[kind] = d
        tpl_ids.add(pid)
    TPL["decal"] = TPL["blend"]
    for kind, kw in CAT.MATT.items():            # not in every base (Red Ridge has no matt_detail): those stay on Standard
        hit = next(((pid, d) for pid, d in sorted(mat_tree.items()) if shaders.get(d["m_Shader"]["m_PathID"]) == "Standard (Specular setup)"
                    and " ".join(sorted(str(d["m_ShaderKeywords"]).split())) == kw), None)
        if hit:
            TPL[kind] = hit[1]
            tpl_ids.add(hit[0])
    mb_gos = {o.read_typetree()["m_GameObject"]["m_PathID"] for o in SC("MonoBehaviour")}
    protected = set()
    for o in SC("MeshRenderer") + SC("BillboardRenderer"):
        d = o.read_typetree()
        if d["m_GameObject"]["m_PathID"] in mb_gos:
            protected.update(m["m_PathID"] for m in d.get("m_Materials", []) if m["m_FileID"] == 1)
    REUSABLE = ("Standard", "Standard (Specular setup)", "Standard (Roughness setup)")
    pool_mat = [o for o in mat_objs if o.path_id not in tpl_ids and o.path_id not in protected
                and (shaders.get(mat_tree[o.path_id]["m_Shader"]["m_PathID"]) or "") in REUSABLE]
    if not pool_mat:
        raise BuildError("the base has no reusable Standard material")

    def fill_material(o, m):
        kind = m["kind"]
        tpl, kws = CAT.pick_template(kind, m.get("matt"), kw_map, TPL)
        spec = "_SPECGLOSSMAP" in kws
        matt = spec and m.get("matt")
        d = copy.deepcopy(TPL[tpl])
        d["m_Name"] = PREFIX + m["name"].split("::")[-1][:50] + (NIGHT.GLOW if m.get("night_glow") else "")
        use_detail = "_DETAIL_MULX2" in kws
        tx = {k: None for k, _ in d["m_SavedProperties"]["m_TexEnvs"]}
        tx.update(_MainTex=m["main"], _BumpMap=m["normal"] if "_NORMALMAP" in kws else None, _MetallicGlossMap=m["ms"], _SpecGlossMap=(m["black"] if matt else m["ms"]) if spec else None,
                  _OcclusionMap=m["occ"], _EmissionMap=m["emis"], _DetailAlbedoMap=m["detail"] if use_detail else None,
                  _DetailNormalMap=m.get("detail_normal") if use_detail else None, _DetailMask=None, _ParallaxMap=None)
        env_ = []
        for k, e in d["m_SavedProperties"]["m_TexEnvs"]:
            e = dict(e)
            e["m_Texture"] = dict(m_FileID=0, m_PathID=tex_id[tx[k]] if tx.get(k) else 0)
            st = m["detail_st"] if k in ("_DetailAlbedoMap", "_DetailNormalMap") else m["main_st"]
            e["m_Scale"], e["m_Offset"] = dict(x=float(st[0]), y=float(st[1])), dict(x=float(st[2]), y=float(st[3]))
            env_.append([k, e])
        d["m_SavedProperties"]["m_TexEnvs"] = env_
        fl = dict(d["m_SavedProperties"]["m_Floats"])
        fl.update(_GlossMapScale=float(m["gloss_scale"]), _Glossiness=float(m["glossiness"]), _Metallic=float(m["metallic"]),
                  _BumpScale=float(m["bump"]), _OcclusionStrength=float(m["occ_strength"]) if m["occ"] else 0.0, _Cutoff=float(m["cutoff"]),
                  _UVSec=float(m["uvsec"]) if use_detail else 0.0, _DetailNormalMapScale=float(m.get("detail_bump", 1.0)))
        d["m_SavedProperties"]["m_Floats"] = [[k, v_] for k, v_ in fl.items()]
        cs = dict(d["m_SavedProperties"]["m_Colors"])
        c = m["color"]
        if spec:
            cs["_SpecColor"] = dict(r=0.0, g=0.0, b=0.0, a=1.0) if matt else dict(r=0.22, g=0.22, b=0.22, a=1.0)
        cs["_Color"] = dict(r=float(c[0]), g=float(c[1]), b=float(c[2]), a=float(c[3]) if len(c) > 3 else 1.0)
        e = m["emis_col"] if m["emis"] else [0, 0, 0]
        cs["_EmissionColor"] = dict(r=float(e[0]), g=float(e[1]), b=float(e[2]), a=1.0)
        d["m_SavedProperties"]["m_Colors"] = [[k, v_] for k, v_ in cs.items()]
        o.save_typetree(d)

    mat_id = {}
    itm = iter(pool_mat)
    n_mat_clone = 0
    for key, m in vis["materials"].items():
        o = next(itm, None)
        if o is None:
            o = add_clone(pool_mat[0])
            n_mat_clone += 1
        fill_material(o, m)
        mat_id[key] = o.path_id
    say(f"materials written {len(mat_id)} (cloned {n_mat_clone}, protected scripted {len(protected)})")

    # --- every stock renderer off
    for o in SC("MeshRenderer") + SC("BillboardRenderer"):
        d = o.read_typetree()
        d["m_Enabled"] = False
        if "m_StaticBatchInfo" in d:
            d["m_StaticBatchInfo"] = dict(firstSubMesh=0, subMeshCount=0)
            d["m_StaticBatchRoot"] = dict(m_FileID=0, m_PathID=0)
        o.save_typetree(d)

    coll_rows = {gid: r for gid, r in stock.items() if r["collider"] and not r["collider"]["convex"]}
    coll_mesh_ids = {r["collider"]["mesh"][1] for r in coll_rows.values() if r["collider"]["mesh"][0] == 1}
    mesh_objs = shared_mesh
    pool_mesh = [o for pid, o in mesh_objs.items() if pid not in coll_mesh_ids]
    mesh_base = pool_mesh[0].read_typetree()
    it_m = iter(pool_mesh)
    lod_renderers = set()
    for o in SC("LODGroup"):
        for l in o.read_typetree()["m_LODs"]:
            lod_renderers.update(r["renderer"]["m_PathID"] for r in l["renderers"])

    def reusable(gid):
        return (len(go_tree[gid]["m_Component"]) == 3 and xf_obj[go_xf[gid]].type.name == "Transform"
                and comp["MeshFilter"][gid].read_typetree()["m_Mesh"]["m_FileID"] == 1
                and comp["MeshRenderer"][gid].path_id not in lod_renderers and not xf_tree[go_xf[gid]]["m_Children"])

    roots = [pid for pid, d in xf_tree.items() if not d["m_Father"]["m_PathID"] and go_tree[d["m_GameObject"]["m_PathID"]]["m_Name"] == ROOT_NAME]
    if not roots:
        raise BuildError(f"root object {ROOT_NAME} not found in the base")
    root_xf = roots[0]
    # an object moved under the root must end up at identity IN THE WORLD: its local frame is the inverse of the root's own (Auto
    # Club's AutoClubMain sits at (-158, -44, -300): art put there at local zero stood 340 m from its collision, 2026-12-23)
    root_local = root_inverse(xf_tree[root_xf])
    if root_local is None:
        raise BuildError(f"the base's root object {ROOT_NAME} is turned and unevenly scaled: nothing can be placed under it 1:1 "
                         "(pick another base track, Build step > Build options)")

    def to_root(gid):
        x = go_xf[gid]
        d = xf_tree[x]
        fa = d["m_Father"]["m_PathID"]
        if fa and fa in xf_tree:
            fd = xf_tree[fa]
            fd["m_Children"] = [c for c in fd["m_Children"] if c["m_PathID"] != x]
            xf_obj[fa].save_typetree(fd)
        rd = xf_tree[root_xf]
        rd["m_Children"].append(dict(m_FileID=0, m_PathID=x))
        xf_obj[root_xf].save_typetree(rd)
        d["m_Father"] = dict(m_FileID=0, m_PathID=root_xf)
        d["m_LocalPosition"], d["m_LocalRotation"], d["m_LocalScale"] = (v3(root_local[0]), q4(root_local[1]), v3(root_local[2]))
        xf_obj[x].save_typetree(d)

    reserved = set()
    for o in mb_by_class.get("MGIPitStalls", []):
        reserved.update(e["pitwall_banner"]["m_PathID"] for e in o.read_typetree()["m_l"])
    reserved.update(gid_by_name[n] for n in list(gp["trig"]) + ["FlagOffset", "MGITVCams"] if n in gid_by_name)
    reserved.update(comp["BoxCollider"])
    # TV camera rigs: every node under MGITVCams
    cams_root = stock[gid_by_name["MGITVCams"]]["path"]
    reserved.update(g for g, r in stock.items() if r["path"].startswith(cams_root + "/"))
    free_gos = []
    for gid, r in stock.items():
        skip = any(k in r["path"] for k in ("PhysDLLData", "Penalt", "_Collision", "Collision_", "TimeOfDay", "Animated", "Blimp", "Pitbanner",
                                            "pitlaneBanner", "GPUAnim"))
        if not skip and gid not in reserved and gid in comp["MeshFilter"] and gid in comp["MeshRenderer"] and reusable(gid):
            free_gos.append(gid)
    art = list(meshes)
    need_free = len(art) + (1 if multilevel else 0)
    if need_free > len(free_gos):
        # merge consecutive chunks of the same material (32-bit indices, as stock big meshes) until they fit
        by_mat = {}
        for m in art:
            by_mat.setdefault(m["mat"], []).append(m)
        room = len(free_gos) - (1 if multilevel else 0)
        casts = lambda k: vis["materials"][k]["kind"] not in ("blend", "decal")
        together = []
        if len(by_mat) > room:
            groups = share_objects(by_mat, max(room, 1), casts)
            if len(groups) > room:
                raise BuildError(f"the base track has only {room} free render objects: choose a bigger base track on the Build page")
            together = [g for g in groups if len(g) > 1]
            say(f"  {len(by_mat)} materials for {room} free render objects: the {sum(map(len, together))} smallest share {len(together)} objects")
        joint = []
        for g in together:
            P = {k: [] for k in ("pos", "nrm", "tan", "uv", "uv1", "tri")}
            subs, off, nt = [], 0, 0
            for k in g:
                t0, v0 = nt, off
                for c in by_mat.pop(k):
                    for f_ in ("pos", "nrm", "tan", "uv", "uv1"):
                        P[f_].append(c[f_])
                    P["tri"].append(c["tri"] + off)
                    off, nt = off + len(c["pos"]), nt + len(c["tri"])
                subs.append((t0, nt - t0, v0, off - v0))
            joint.append(dict({f_: np.concatenate(x) for f_, x in P.items()}, name=f"shared_{len(joint)}", mat=g[0], mats=g, subs=subs))
        room -= len(joint)
        cap = merge_cap(by_mat, room)
        art = []
        for mat, lst in by_mat.items():
            cur = []
            for x in lst + [None]:
                if x is None or (cur and sum(len(c["pos"]) for c in cur) + len(x["pos"]) > cap):
                    if cur:
                        off, P, N, Tn, A, B, TR = 0, [], [], [], [], [], []
                        for c in cur:
                            P.append(c["pos"]); N.append(c["nrm"]); Tn.append(c["tan"]); A.append(c["uv"]); B.append(c["uv1"])
                            TR.append(c["tri"] + off)
                            off += len(c["pos"])
                        art.append(dict(name=cur[0]["name"] + "_m", mat=mat, pos=np.concatenate(P), nrm=np.concatenate(N), tan=np.concatenate(Tn),
                                        uv=np.concatenate(A), uv1=np.concatenate(B), tri=np.concatenate(TR), shadows=cur[0].get("shadows", True)))
                    cur = []
                if x is not None:
                    cur.append(x)
        art += joint
        say(f"merged art meshes to {len(art)} (cap {cap} verts) for {len(free_gos)} free objects")
    if len(free_gos) < len(art) + (1 if multilevel else 0):
        raise BuildError(f"not enough free render objects in the base ({len(free_gos)} for {len(art)} meshes)")
    n_mesh_clone = n_lit = 0
    near = None
    if NIGHT.wanted(pr.d):
        from scipy.spatial import cKDTree
        near = cKDTree(np.concatenate([np.asarray(gp[k], float).reshape(-1, 3) for k in ("center", "pit") if gp.get(k)])[:, [0, 2]])
    for m, gid in zip(art, free_gos):
        o = next(it_m, None)
        base = None
        if o is None:
            o = add_clone(pool_mesh[0])
            base = mesh_base
            n_mesh_clone += 1
        write_mesh(o, PREFIX + m["name"], m["pos"], m["nrm"], m["tan"], m["uv"], m["uv1"], m["tri"], clone_tree=base, subs=m.get("subs"))
        f = comp["MeshFilter"][gid]
        d = f.read_typetree()
        d["m_Mesh"] = dict(m_FileID=1, m_PathID=o.path_id)
        f.save_typetree(d)
        rn = comp["MeshRenderer"][gid]
        d = rn.read_typetree()
        d["m_Enabled"] = True
        d["m_Materials"] = [dict(m_FileID=1, m_PathID=mat_id[k]) for k in m.get("mats") or [m["mat"]]]
        d["m_CastShadows"] = 0 if vis["materials"][m["mat"]]["kind"] in ("blend", "decal") or not m.get("shadows", True) else 1
        d["m_ReceiveShadows"] = 1
        d["m_LightmapIndex"] = 65535
        rn.save_typetree(d)
        set_go(gid, m_Name=PREFIX + m["name"], m_IsActive=True)
        if near is not None and NIGHT.lit(m["pos"], near):
            set_go(gid, m_Layer=NIGHT.LAYER)
            n_lit += 1
        to_root(gid)
    if near is not None:
        say(f"night: {n_lit} of {len(art)} meshes stand where the track's lights reach")
    say(f"art: {len(art)} meshes on free objects (mesh objects cloned {n_mesh_clone})")
    if multilevel:
        mk = free_gos[len(art)]
        rn = comp["MeshRenderer"][mk]
        dd = rn.read_typetree()
        dd["m_Enabled"] = False
        rn.save_typetree(dd)
        set_go(mk, m_Name="H5TL_MultiLevelTerrain", m_IsActive=True)
        to_root(mk)
        say("multi-level terrain marker (needs H5 Track Loader 1.1.0+)")
    for o in it_m:
        write_mesh(o, PREFIX + "unused", np.zeros((0, 3)), None, None, None, None, np.zeros((0, 3), int))
    for o in SC("Mesh"):
        write_mesh(o, PREFIX + "unused", np.zeros((0, 3)), None, None, None, None, np.zeros((0, 3), int))

    # --- collision
    pm_obj = {o.read_typetree()["m_Name"]: o for o in SH("PhysicMaterial")}
    pm = {n: o.path_id for n, o in pm_obj.items()}
    # the game knows a surface by its physic material's NAME; a base without grass or sand of its own (Martinsville has only Track) gave
    # ports whose grass gripped like asphalt
    dirt_on = DIRT.is_dirt(pr.d)
    if pm:
        proto = pm_obj.get("TrackPhysicMaterial") or next(iter(pm_obj.values()))
        for n in ("GrassPhysicMaterial", "SandPhysicMaterial") + ((DIRT.MATERIAL,) if dirt_on else ()):
            if n not in pm:
                tree = proto.read_typetree()
                tree["m_Name"] = n
                if n == DIRT.MATERIAL:
                    tree["dynamicFriction"] = tree["staticFriction"] = 0.9          # as on the game's own dirt
                o = add_clone(proto)
                o.save_typetree(tree)
                pm[n] = o.path_id
                say(f"physic material {n} added (the base has none)")

    def pmat(*names):
        for n in names:
            if n in pm:
                return n
        return None

    if dirt_on and DIRT.MATERIAL not in pm:
        raise BuildError("this base has no physic material to make the dirt surface from: choose another base track")
    PM = dict(road=pmat(DIRT.MATERIAL) if dirt_on else pmat("TrackPhysicMaterial"), berm=pmat("BermPhysicMaterial", "TrackPhysicMaterial"),
              apron=pmat("ApronPhysicMaterial", "TrackPhysicMaterial"), grass=pmat("GrassPhysicMaterial"),
              sand=pmat("SandPhysicMaterial", "GrassPhysicMaterial"))

    def chunks(kinds, limit=65000):
        vs, ts, off = [], [], 0
        for k in kinds:
            if len(col[k + "_t"]):
                vs.append(col[k + "_v"].astype(np.float64))
                ts.append(col[k + "_t"].astype(np.int64) + off)
                off += len(col[k + "_v"])
        if not ts:
            return []
        v_, t = np.concatenate(vs), np.concatenate(ts)
        c = v_[t].mean(1)
        ctr = c[:, [0, 2]].mean(0)
        order_ = t[np.argsort(np.arctan2(c[:, 2] - ctr[1], c[:, 0] - ctr[0]))]     # contiguous stretches around the lap
        out = fill_chunks(order_, limit)
        res = []
        for tt in out:
            u, inv = np.unique(tt.ravel(), return_inverse=True)
            res.append((v_[u], inv.reshape(-1, 3)))
        return res

    n_coll = len(coll_rows)
    groups = [["road"], ["berm"], ["apron"], ["grass", "plane"], ["sand"], ["wall"]]
    mats = {"road": "road", "berm": "berm", "apron": "apron", "grass": "grass", "sand": "sand", "wall": None}
    limit = 65000

    def plan_jobs():
        jobs = []
        for g in groups:
            nm = g[0]
            for k, (v_, t) in enumerate(chunks(g, limit)):
                jobs.append((f"{nm}{k}", v_, t, PM.get(mats[nm]) if mats[nm] else None, 11 if nm == "wall" else 9))
        return jobs
    jobs = plan_jobs()
    # too few colliders in the base: merge sets with the same feel first, then allow bigger chunks
    merges = [("sand", "grass"), ("berm", "road"), ("apron", "road")]
    while len(jobs) > n_coll and merges:
        a, b = merges.pop(0)
        ga = next((g for g in groups if g[0] == a), None)
        gb = next(g for g in groups if g[0] == b)
        if ga:
            gb.extend(ga)
            groups.remove(ga)
            say(f"too few colliders ({n_coll}): {a} merged into {b}")
            jobs = plan_jobs()
    while len(jobs) > n_coll:
        limit *= 2
        say(f"too few colliders ({n_coll}): chunk limit raised to {limit} vertices (32-bit indices)")
        jobs = plan_jobs()
    skid = [g for g in sorted(coll_rows) if coll_rows[g]["name"].endswith("_Skid")]
    coll_gids = skid + [g for g in sorted(coll_rows) if g not in skid]
    jobs = [j for j in jobs if j[0].startswith("wall")] + [j for j in jobs if not j[0].startswith("wall")]

    def active_in_hierarchy(gid):
        x = go_xf[gid]
        while x:
            if not go_tree[xf_tree[x]["m_GameObject"]["m_PathID"]]["m_IsActive"]:
                return False
            x = xf_tree[x]["m_Father"]["m_PathID"]
        return True

    used_coll, used_mesh = set(), set()
    for (name, v_, t, pmn, layer), gid in zip(jobs, coll_gids):
        r = coll_rows[gid]
        if not active_in_hierarchy(gid):
            set_go(gid, m_IsActive=True)
            if not active_in_hierarchy(gid):
                to_root(gid)
                say(f"collider {r['path']} moved to {ROOT_NAME} (inactive parent)")
        c = comp["MeshCollider"][gid]
        d = c.read_typetree()
        # base colliders can share one mesh (Gateway's water barrels): each piece needs its own, or the next one overwrites it
        # (Nashville: half the road held the grass, 1.0.0 - 1.0.4)
        if d["m_Mesh"]["m_FileID"] == 1 and d["m_Mesh"]["m_PathID"] in mesh_objs and d["m_Mesh"]["m_PathID"] not in used_mesh:
            mo, base = mesh_objs[d["m_Mesh"]["m_PathID"]], None
        else:
            mo, base = add_clone(pool_mesh[0]), mesh_base
            d["m_Mesh"] = dict(m_FileID=1, m_PathID=mo.path_id)
        used_mesh.add(mo.path_id)
        write_mesh(mo, PREFIX + "coll_" + name, v_, flat_normals(v_, t), np.tile([1.0, 0, 0, 1.0], (len(v_), 1)),
                   np.zeros((len(v_), 2)), np.zeros((len(v_), 2)), t, usage=4, clone_tree=base)
        d["m_Material"] = dict(m_FileID=1, m_PathID=pm[pmn]) if pmn else dict(m_FileID=0, m_PathID=0)
        d["m_Enabled"] = True
        d["m_Convex"] = False
        c.save_typetree(d)
        set_world(gid, (0, 0, 0))
        set_go(gid, m_IsActive=True, m_Layer=layer, m_Name=(r["name"] if name == "wall0" and r["name"].endswith("_Skid") else PREFIX + "coll_" + name))
        used_coll.add(gid)
        say(f"collision {name}: {len(v_)} verts, {len(t)} tris, layer {layer}, {pmn or 'no physic material'}")
    if not all(active_in_hierarchy(g) for g in used_coll):
        raise BuildError("a used collider sits under an inactive parent")
    def was(gid, key, tree_key):
        """a fact of the stock object: from the base's extract, or (no row there) from the bundle itself"""
        return stock[gid][key] if gid in stock else go_tree[gid][tree_key]

    for gid in sorted({g for t_ in ("MeshCollider", "SphereCollider", "CapsuleCollider") for g in comp.get(t_, {})} - used_coll):
        if was(gid, "active", "m_IsActive"):
            set_go(gid, m_IsActive=False)
    n_gpu = 0
    for o in mb_by_class.get("GPUAnimInstance", []):
        set_go(o.read_typetree()["m_GameObject"]["m_PathID"], m_IsActive=False)
        n_gpu += 1
    # the pit road warning boxes (pitwarn.py): the base's own, else another trigger box this track does not use (Indianapolis' road course
    # has none of its own, but 43 boxes round its cut-off penalties)
    surf_of = {o.read_typetree()["m_GameObject"]["m_PathID"]: o for o in mb_by_class.get("MGISurfaceType", [])}
    spare = sorted((g for g in comp["BoxCollider"] if g in surf_of and was(g, "name", "m_Name") not in gp["trig"] and active_in_hierarchy(g)),
                   key=lambda g: (not was(g, "name", "m_Name").startswith("PitEntryWarn"), was(g, "name", "m_Name"), g))
    warn_go = dict(zip(gp.get("warn") or {}, spare))
    n_off = 0
    for gid in comp["BoxCollider"]:
        if was(gid, "name", "m_Name") not in gp["trig"] and gid not in warn_go.values() and was(gid, "active", "m_IsActive"):
            set_go(gid, m_IsActive=False)
            n_off += 1
    if ROOT_NAME + "/PhysDLLData/AIExceptions" in gid_by_path:
        set_go(gid_by_path[ROOT_NAME + "/PhysDLLData/AIExceptions"], m_Name="AIExceptions_BaseOnly")
    say(f"base trigger boxes off {n_off}, GPU-animated objects off {n_gpu}")

    # --- gameplay
    def to_local(row, p):
        # the scale counts: Charlotte's and its road course's racing lines sit in an object scaled 1.005, which moved the AI's line 5 m
        # for every km from the origin on tracks built on them (1.0.0 - 1.0.4)
        return qrot(qconj(tuple(row["rot"])), np.asarray(p, np.float64) - np.array(row["pos"])) / np.array(row["scale"], np.float64)

    def dir_local(row, vv):
        return qrot(qconj(tuple(row["rot"])), np.asarray(vv, np.float64))

    for o in mb_by_class["MGICenterline"]:
        d = o.read_typetree()
        row = stock[d["m_GameObject"]["m_PathID"]]
        if row["name"] not in ("Centerline", "PitLine1"):
            continue
        pts = gp["center"] if row["name"] == "Centerline" else gp["pit"]
        d["m_p"] = [v3(to_local(row, p)) for p in pts]
        o.save_typetree(d)
        if row["name"] == "PitLine1" and gp.get("dirt"):       # no stops on dirt: the game's own dirt tracks have no pit line at all, and
            set_go(d["m_GameObject"]["m_PathID"], m_Name="PitLine1_NoStopsOnDirt")      # with one the stock cars drove in and stood there
    dirt = gp.get("dirt")
    if dirt:                                           # the game's tables, cars' chassis and AI lap for a dirt race
        o = mb_by_class["MGIProviderManager"][0]
        d = o.read_typetree()
        d["m_trackname"], d["m_dirt_chassisname"] = dirt["table"], dirt["chassis"]
        d["m_chassisname"] = DIRT.TRUCK[1]                   # what every series but Dirt drives here
        o.save_typetree(d)
        say(f"dirt track: Heat 5's {dirt['table']} tables, {dirt['chassis']} chassis; Cup, Xfinity and Trucks on its dirt truck")
    for o in mb_by_class["MGIGhostData"]:
        d = o.read_typetree()
        row = stock[d["m_GameObject"]["m_PathID"]]
        g = gp["ghost"][({0: "Truck", 1: "Cup", 2: "Truck"} if dirt else {0: "Cup", 1: "Xfinity", 2: "Truck"})[d["m_league"]]]
        if dirt and d["m_league"] == 1:                # "Cup" is the late models' lap there; Xfinity finds the Cup's by itself
            d["m_league"] = DIRT.LEAGUE
        d["m_p"] = [dict(p=v3(to_local(row, p)), v=v3(dir_local(row, vv) / np.array(row["scale"], np.float64))) for p, vv in zip(g["p"], g["v"])]
        d["m_laptime"] = g["laptime"]
        o.save_typetree(d)
    o = mb_by_class["MGISFLine"][0]
    d = o.read_typetree()
    row = stock[d["m_GameObject"]["m_PathID"]]
    d["m_a"], d["m_b"] = v3(to_local(row, gp["sf"][0])), v3(to_local(row, gp["sf"][1]))
    o.save_typetree(d)
    o = mb_by_class["MGIPitStalls"][0]
    d = o.read_typetree()
    row = stock[d["m_GameObject"]["m_PathID"]]
    by_pref = {s["pref"]: (s, b) for s, b in zip(gp["stalls"], gp["banners"])}
    if sorted(e["preference_order"] for e in d["m_l"]) != sorted(by_pref):
        raise BuildError("stall preference sets differ from the base's")
    moved = set()
    for e in d["m_l"]:
        s, b = by_pref[e["preference_order"]]
        e["position"], e["forward"] = v3(to_local(row, s["position"])), v3(dir_local(row, s["forward"]))
        bg = e["pitwall_banner"]["m_PathID"]
        if b is None or not bg or bg not in go_xf:
            continue
        if bg not in moved:
            set_world(bg, b["pos"], tuple(b["rot"]), stock[bg]["scale"] if bg in stock else (1, 1, 1))
            moved.add(bg)
    o.save_typetree(d)
    for n, gid in warn_go.items():
        set_go(gid, m_Name=n)
        o = surf_of[gid]
        d_ = o.read_typetree()
        d_["m_surface_type"] = pitwarn.WARN
        o.save_typetree(d_)
    for n, t in [*gp["trig"].items(), *((n, gp["warn"][n]) for n in warn_go)]:
        gid = warn_go.get(n) or gid_by_name[n]
        set_go(gid, m_IsActive=True)
        set_world(gid, t["pos"], tuple(t["rot"]), t["scale"])
        bc = comp["BoxCollider"][gid]
        bd = bc.read_typetree()
        bd["m_Size"], bd["m_Center"] = t["size"], t["center"]
        bd["m_IsTrigger"] = True
        bc.save_typetree(bd)
    fr = stock[gid_by_name["FlagOffset"]]
    set_world(gid_by_name["FlagOffset"], gp["flag"], tuple(fr["rot"]), fr["scale"])
    info = pr.d.get("info") or {}
    if mb_by_class.get("TimeOfDayToggle") and (info.get("latitude") or info.get("longitude")):
        o = mb_by_class["TimeOfDayToggle"][0]
        d = o.read_typetree()
        d["TOD_Latitude"], d["TOD_Longitute"], d["TOD_UTC"] = float(info["latitude"]), float(info["longitude"]), float(info.get("timezone") or 0)
        o.save_typetree(d)
    say(f"gameplay: stalls {len(d['m_l']) if 'm_l' in d else '?'}, banners moved {len(moved)}")

    # --- TV cameras: each direct child of MGITVCams to the same lap fraction and side as on the base
    def centre_of(zig):
        P = np.asarray(zig, np.float64)
        P = P[:len(P) // 2 * 2]
        m = (P[0::2] + P[1::2]) / 2
        return m

    def to_world(row, p):
        return qrot(tuple(row["rot"]), p) + np.array(row["pos"])

    rec = next(c for c in CAT.mb(did, "MGICenterline") if c["_go_name"] == "Centerline")
    cm = centre_of([to_world(stock[rec["_go"]], [p["x"], p["y"], p["z"]]) for p in rec["m_p"]])
    ch = centre_of(gp["center"])
    sfj = CAT.mb(did, "MGISFLine")[0]
    sfr = stock[sfj["_go"]]
    sf_g = (to_world(sfr, [sfj["m_a"][k] for k in "xyz"]) + to_world(sfr, [sfj["m_b"][k] for k in "xyz"])) / 2
    sf_n = (np.array(gp["sf"][0]) + np.array(gp["sf"][1])) / 2

    def stations(c):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([c, c[:1]])[:, [0, 2]], axis=0), axis=1))]
        t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
        t[:, 1] = 0
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        return s[:-1], s[-1], t, np.stack([-t[:, 2], np.zeros(len(t)), t[:, 0]], 1)

    sm, lm, tm, lftm = stations(cm)
    sh_, lh, th_, lfth = stations(ch)
    Z = np.asarray(gp["center"], np.float64)
    hw = np.linalg.norm((Z[0::2] - Z[1::2])[:, [0, 2]], axis=1) / 2
    s0m = sm[int(np.argmin(np.linalg.norm((cm - sf_g)[:, [0, 2]], axis=1)))]
    s0h = sh_[int(np.argmin(np.linalg.norm((ch - sf_n)[:, [0, 2]], axis=1)))]
    cams_xf = xf_tree[go_xf[gid_by_name["MGITVCams"]]]["m_Children"]
    lifts = []
    for c in cams_xf:
        gid = xf_tree[c["m_PathID"]]["m_GameObject"]["m_PathID"]
        r = stock[gid]
        p = np.array(r["pos"])
        i = int(np.argmin(np.linalg.norm((cm - p)[:, [0, 2]], axis=1)))
        lat = float(np.dot(p - cm[i], lftm[i]))
        f = ((sm[i] - s0m) / lm) % 1.0
        j = int(np.argmin(np.abs(((sh_ - s0h) / lh) % 1.0 - f)))
        q = ch[j] + lfth[j] * lat
        q[1] = ch[j][1] + (p[1] - cm[i][1])
        yaw = math.atan2(th_[j][0], th_[j][2]) - math.atan2(tm[i][0], tm[i][2])
        need = 0.0
        nodes = [rr for rr in stock.values() if rr["path"] == r["path"] or rr["path"].startswith(r["path"] + "/")]
        for rr in nodes:
            pn = np.array(rr["pos"])
            hc = base_ground.height(pn[0], pn[2], pn[1]) if base_ground else None
            clr = max(2.0, pn[1] - hc) if hc is not None else max(2.0, pn[1] - cm[i][1])
            nx = q + qrot(qyaw(yaw), pn - p)
            y = nx[1] + need
            for hint in (ch[j][1] + 3.0, None, None, None):      # then from its own new height, the way verify.py looks: on a steep
                hl = our_ground.height(nx[0], nx[2], y if hint is None else hint)    # bank the ground is over 6 m above the line
                if hl is not None:
                    y = max(y, hl + clr)
            need = max(need, y - nx[1])
        q[1] += need
        lifts.append(round(float(need), 2))
        set_world(gid, q, qmul(qyaw(yaw), tuple(r["rot"])), r["scale"])
    say(f"TV cameras moved {len(lifts)} (lifts m: max {max(lifts) if lifts else 0})")

    say("saving")
    blob = bundle.save(packer="original")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT + ".tmp"
    open(tmp, "wb").write(blob)
    fsutil.replace(tmp, OUT)
    say(f"wrote {OUT} ({len(blob) / 1e6:.1f} MB)")
    return dict(path=OUT, size=len(blob), art=len(art), colliders=len(used_coll), cams=len(lifts))
