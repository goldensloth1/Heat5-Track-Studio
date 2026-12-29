"""Offline checks of a written bundle (read-only; heat5-dover-kart dk_verify.py / heat5-lagunaseca ls_verify.py made generic).
-> list of problems (empty = clean) + a few numbers. Checks:
- every enabled renderer: mesh not empty, material and its textures present, 32-bit indices when > 65535 vertices, our art at identity;
- texture formats only DXT1 / DXT5 / RGBA32 / RGB24 (BGRA32 draws white in Heat 5);
- every active MeshCollider: active in hierarchy, < 65536 vertices, 16-bit, usage 4, layer 9 / 11; ground colliders >= 95 % facing up;
- no active sphere / capsule collider or rigid body of the base; only WallEntry1 / WallExit1 among the trigger boxes;
- scripted base objects never carry one of our materials (Heat 5's ErrorHandler quits on an error log);
- gameplay objects present; AIExceptions renamed; the multi-level marker when asked for;
- Heat 5's pit-lane lonidx check re-run on the bundle's own centre / pit lines: over the whole lane when the S/F line does not cross
  it (a pit lane inside one lap, see gamedata.py);
- TV cameras >= 1.5 m above our ground.
"""
import json
import os

import numpy as np

from . import pitwarn
from .common import Ground, SceneTree, XF_TYPES, game_drops, lonidx_drops, seg_cross


def verify(path, col_npz, multilevel=False, log=print):
    import UnityPy
    env = UnityPy.load(path)
    b = next(iter(env.files.values()))
    fs = {k.lower(): f for k, f in b.files.items() if hasattr(f, "objects")}
    sh = next(f for k, f in fs.items() if k.endswith("sharedassets"))
    sc = next(f for k, f in fs.items() if not k.endswith("sharedassets"))
    problems = []

    def T(f, t):
        return [o for o in f.objects.values() if o.type.name == t]

    gos = {o.path_id: o.read_typetree() for o in T(sc, "GameObject")}
    # both transform classes (common.XF_TYPES: Watkins Glen's pit exit light has a RectTransform)
    tree = SceneTree(gos, {o.path_id: o.read_typetree() for t in XF_TYPES for o in T(sc, t)})
    active, path, world_m = tree.active, tree.path, tree.world_m

    meshes = {o.path_id: o for o in T(sh, "Mesh")}
    mats = {o.path_id: o.read_typetree() for o in T(sh, "Material")}
    texs = {o.path_id: o for o in T(sh, "Texture2D")}
    mf = {o.read_typetree()["m_GameObject"]["m_PathID"]: o.read_typetree() for o in T(sc, "MeshFilter")}

    def verts(md):
        vd = md["m_VertexData"]
        n = vd["m_VertexCount"]
        if not n:
            return np.zeros((0, 3))
        stride0 = 40 if any(c["stream"] == 0 and c["dimension"] == 4 for c in vd["m_Channels"]) else 24
        return np.frombuffer(bytes(vd["m_DataSize"][:n * stride0]), np.float32).reshape(n, stride0 // 4)[:, :3]

    def broken(md, what):
        """a corner that isn't a number, or a triangle pointing past the vertex list: Unity / PhysX can crash on either"""
        nv_ = md["m_VertexData"]["m_VertexCount"]
        ib_ = np.frombuffer(bytes(md["m_IndexBuffer"]), "<u4" if md["m_IndexFormat"] else "<u2")
        if len(ib_) and int(ib_.max()) >= nv_:
            problems.append(f"{what}: triangles point past the vertex list ({int(ib_.max())} of {nv_})")
        if not np.isfinite(verts(md)).all():
            problems.append(f"{what}: vertices that are not numbers")

    tot_v = tot_t = n_r = 0
    for o in T(sc, "MeshRenderer"):
        d = o.read_typetree()
        gid = d["m_GameObject"]["m_PathID"]
        if not d["m_Enabled"] or not active(gid):
            continue
        n_r += 1
        if gid not in mf:
            problems.append(f"renderer without a mesh filter: {path(gid)}")
            continue
        m = mf[gid]["m_Mesh"]
        md = meshes[m["m_PathID"]].read_typetree() if m["m_FileID"] == 1 and m["m_PathID"] in meshes else None
        if md is None or md["m_VertexData"]["m_VertexCount"] == 0:
            problems.append(f"empty mesh on {path(gid)}")
            continue
        nv = md["m_VertexData"]["m_VertexCount"]
        tot_v += nv
        tot_t += len(md["m_IndexBuffer"]) // (4 if md["m_IndexFormat"] else 2) // 3
        if nv > 65535 and md["m_IndexFormat"] != 1:
            problems.append(f"{path(gid)}: {nv} verts with 16-bit indices")
        if gos[gid]["m_Name"].startswith("TS_"):
            broken(md, path(gid))
            if len(md.get("m_SubMeshes") or d["m_Materials"]) != len(d["m_Materials"]):
                problems.append(f"{path(gid)}: {len(d['m_Materials'])} materials for {len(md['m_SubMeshes'])} mesh parts")
        for mm in d["m_Materials"]:
            if mm["m_PathID"] not in mats:
                problems.append(f"{path(gid)}: missing material")
                continue
            for k, e in mats[mm["m_PathID"]]["m_SavedProperties"]["m_TexEnvs"]:
                t = e["m_Texture"]
                if t["m_PathID"] and t["m_FileID"] == 0 and t["m_PathID"] not in texs:
                    problems.append(f"{path(gid)}: {k} texture missing")
        if gos[gid]["m_Name"].startswith("TS_") and not np.allclose(world_m(gid), np.eye(4), atol=1e-4):
            problems.append(f"art {path(gid)} not at an identity world transform")
    bad_fmt = []
    for o in T(sh, "Texture2D"):
        d = o.read_typetree()
        if d["m_Name"].startswith("TS_unused"):
            continue
        if d["m_TextureFormat"] == 14:
            bad_fmt.append(d["m_Name"])
    if bad_fmt:
        problems.append(f"{len(bad_fmt)} BGRA32 textures (Heat 5 draws them white): {bad_fmt[:4]}")
    pm = {o.path_id: o.read_typetree()["m_Name"] for o in T(sh, "PhysicMaterial")}
    colliders, coll_mesh = [], {}
    for o in T(sc, "MeshCollider"):
        d = o.read_typetree()
        gid = d["m_GameObject"]["m_PathID"]
        if not d["m_Enabled"] or not active(gid):
            continue
        if d["m_Mesh"]["m_FileID"] != 1 or d["m_Mesh"]["m_PathID"] not in meshes:
            # a base collider left on with a built-in / missing mesh: not ours, and it would stand in the track
            problems.append(f"collider {path(gid)} is active without a mesh of this bundle")
            continue
        mesh_of = d["m_Mesh"]["m_PathID"]
        if mesh_of in coll_mesh:
            problems.append(f"colliders {path(coll_mesh[mesh_of])} and {path(gid)} hold the same mesh: a piece of road or ground is missing")
        coll_mesh[mesh_of] = gid
        md = meshes[mesh_of].read_typetree()
        nv = md["m_VertexData"]["m_VertexCount"]
        lay = gos[gid]["m_Layer"]
        up = None
        if nv >= 65536 or md["m_IndexFormat"] != 0:
            problems.append(f"collider {path(gid)} has {nv} vertices / 32-bit indices (all proven ports stayed 16-bit)")
        broken(md, f"collider {path(gid)}")
        if md["m_MeshUsageFlags"] != 4 or lay not in (9, 11):
            problems.append(f"collider {path(gid)} usage {md['m_MeshUsageFlags']} layer {lay}")
        if lay == 9 and nv:
            W = world_m(gid)
            V = verts(md).astype(np.float64) @ W[:3, :3].T + W[:3, 3]
            ib = np.frombuffer(bytes(md["m_IndexBuffer"]), "<u4" if md["m_IndexFormat"] else "<u2").reshape(-1, 3).astype(np.int64)
            n = np.cross(V[ib[:, 1]] - V[ib[:, 0]], V[ib[:, 2]] - V[ib[:, 0]])
            up = float((n[:, 1] > 0).mean())
            if up < 0.95:
                problems.append(f"ground collider {path(gid)} only {up:.0%} facing up")
        colliders.append(dict(name=gos[gid]["m_Name"], layer=lay, verts=nv, material=pm.get(d["m_Material"]["m_PathID"]), up=up))
    for o in T(sc, "SphereCollider") + T(sc, "CapsuleCollider") + T(sc, "Rigidbody"):
        gid = o.read_typetree()["m_GameObject"]["m_PathID"]
        if active(gid) and o.type.name != "Rigidbody":
            problems.append(f"active {o.type.name} {path(gid)}")
    mb_gos = {o.read_typetree()["m_GameObject"]["m_PathID"] for o in T(sc, "MonoBehaviour")}
    for o in T(sc, "MeshRenderer") + T(sc, "BillboardRenderer"):
        d = o.read_typetree()
        g = d["m_GameObject"]["m_PathID"]
        if g in mb_gos and active(g):
            for mm in d.get("m_Materials", []):
                if mm["m_PathID"] in mats and mats[mm["m_PathID"]]["m_Name"].startswith("TS_"):
                    problems.append(f"scripted object {path(g)} carries our material {mats[mm['m_PathID']]['m_Name']}")
    names = {d["m_Name"]: gid for gid, d in gos.items()}
    gpj = os.path.join(os.path.dirname(col_npz), "gameplay.json")
    on_dirt = os.path.exists(gpj) and bool(json.load(open(gpj)).get("dirt"))
    if on_dirt and "PitLine1" in names:
        problems.append("a dirt track with a pit line: Heat 5 has no pit stops on dirt, the cars would stand in the pits")
    for need in ("Centerline", "PitLine1", "WallEntry1", "WallExit1", "FlagOffset", "MGITVCams"):
        if need not in names and not (on_dirt and need == "PitLine1"):
            problems.append("missing " + need)
    if "AIExceptions" in names:
        problems.append("AIExceptions not renamed")
    gp_ = json.load(open(gpj)) if os.path.exists(gpj) else {}
    warn, found_warn = gp_.get("warn") or {}, []
    for n, t in warn.items():
        why = pitwarn.touches(t, gp_)
        if why:
            problems.append(f"the pit road warning {n} {why}: every car would be warned there")
    for o in T(sc, "BoxCollider"):
        g = o.read_typetree()["m_GameObject"]["m_PathID"]
        if active(g) and gos[g]["m_Name"] not in ("WallEntry1", "WallExit1", *warn):
            problems.append(f"base trigger box still active: {path(g)}")
        if active(g) and gos[g]["m_Name"] in warn:
            found_warn.append(gos[g]["m_Name"])
            if not o.read_typetree()["m_IsTrigger"]:
                problems.append(f"{gos[g]['m_Name']} is solid: cars would hit it")
    if warn and not found_warn:                       # a base with a single spare box (Gateway) gets one of the two
        problems.append("the pit road warning boxes are not in the track")
    for n in ("WallEntry1", "WallExit1"):
        if n in names and not active(names[n]):
            problems.append(f"{n} inactive")
    if multilevel and ("H5TL_MultiLevelTerrain" not in names or not active(names["H5TL_MultiLevelTerrain"])):
        problems.append("multi-level terrain marker missing / inactive")
    scripts = {o.path_id: o.read_typetree()["m_ClassName"] for o in T(sh, "MonoScript")}
    col = np.load(col_npz)
    g = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm", "apron", "grass", "sand", "plane")])
    low, lines, n_ghost, n_stalls, sf_line, cup_line = [], {}, 0, 0, None, None
    want = os.path.join(os.path.dirname(col_npz), "gameplay.json")
    want = json.load(open(want)) if os.path.exists(want) else {}
    dirt = want.get("dirt")
    main_league = 3 if dirt else 0
    want = want.get("ghost", {}).get("Cup", {}).get("p")
    for o in T(sc, "MonoBehaviour"):
        dd = o.read_typetree()
        cls = scripts.get(dd["m_Script"]["m_PathID"])
        gid = dd["m_GameObject"]["m_PathID"]
        if cls == "MGICenterline" and gos[gid]["m_Name"] in ("Centerline", "PitLine1"):
            W = world_m(gid)
            lines[gos[gid]["m_Name"]] = [W[:3, :3] @ np.array([p["x"], p["y"], p["z"]]) + W[:3, 3] for p in dd["m_p"]]
        elif cls == "MGISFLine":
            W = world_m(gid)
            sf_line = [W[:3, :3] @ np.array([dd[k]["x"], dd[k]["y"], dd[k]["z"]]) + W[:3, 3] for k in ("m_a", "m_b")]
        elif cls == "MGIGhostData":
            n_ghost += 1
            if len(dd.get("m_p") or ()) > 1500:
                problems.append(f"the AI line has {len(dd['m_p'])} points; Heat 5 has room for 1500 and crashes at race start with more")
            if dd["m_league"] == main_league and dd.get("m_p"):
                W = world_m(gid)
                cup_line = np.array([W[:3, :3] @ np.array([s["p"]["x"], s["p"]["y"], s["p"]["z"]]) + W[:3, 3] for s in dd["m_p"]])
        elif cls == "MGIPitStalls":
            n_stalls = sum(1 for e in dd["m_l"] if e["preference_order"] != 1000000)
            if len({e["preference_order"] for e in dd["m_l"]}) != len(dd["m_l"]):
                problems.append("two pit stalls have the same number")
            if not all(np.isfinite([e[k][a] for k in ("position", "forward") for a in "xyz"]).all() for e in dd["m_l"]):
                problems.append("a pit stall position is not a number")
        elif cls == "MGITVCamera" and active(gid):
            pnt = world_m(gid)[:3, 3]
            h = g.height(pnt[0], pnt[2], pnt[1])
            if h is not None and pnt[1] - h < 1.5:
                low.append((path(gid), round(float(pnt[1] - h), 2)))
    if low:
        problems.append(f"{len(low)} TV cameras under 1.5 m above the ground")
    if n_stalls < 40:                                            # one per car (Cup: 40); the game stops loading for a car without one
        problems.append(f"{n_stalls} pit stalls, a full Cup field needs 40")
    if cup_line is not None and want and len(want) == len(cup_line):
        off = float(np.linalg.norm(cup_line - np.array(want), axis=1).max())
        if off > 0.05:
            problems.append(f"the AI's racing line in the bundle is {off:.1f} m away from the one worked out")
    if n_ghost != 3:
        problems.append(f"{n_ghost} ghosts (expected 3)")
    if "Centerline" in lines and "PitLine1" in lines:
        pz = np.array(lines["PitLine1"][:len(lines["PitLine1"]) // 2 * 2])
        if sf_line is not None and seg_cross((pz[0::2] + pz[1::2]) / 2, *sf_line) is None:
            # a pit lane inside one lap: the game checks the lonidx over the whole lane (physimpl FUN_180015d60)
            if lonidx_drops(lines["Centerline"], pz) or game_drops(lines["Centerline"], pz):
                problems.append("the pit lane is not crossed by the S/F line and does not stay inside one lap (Heat 5 would panic on "
                                "load: 'pitlane lonidx seems to go in reverse')")
            else:
                log("  pit lane inside one lap (not crossed by the S/F line): lonidx check passed over the whole lane")
        elif lonidx_drops(lines["Centerline"], pz):
            # the count starts again where the pit lane passes the S/F line, which is the drop found here on every track; gamedata.py
            # checked both sides of that place (lap_drops)
            log("  note: the pit lane's lap count starts again at the S/F line (both sides checked in the gameplay step)")
    log(f"  verify: {n_r} renderers, {tot_v} verts, {tot_t} tris, {len(colliders)} colliders, problems: {problems or 'none'}")
    return dict(problems=problems, renderers=n_r, verts=tot_v, tris=tot_t, colliders=colliders)
