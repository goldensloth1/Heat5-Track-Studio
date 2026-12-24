"""Comparison against the imported original (the project's source/ layer) + conversion checks (stage "compare").

summary(pr): what changed since the import (objects added / deleted / moved / bent, materials edited, track changes).
Rules (registered into validate.RULES; each finding names its repair, applied only when you approve it, see repair.py):
  C-01 racing line off the racing surface        C-02 collision far below the road
  C-03 objects that lost their collision         C-04 gaps / overlaps between surfaces
  C-05 missing textures / materials              C-06 unused materials
  C-07 lap length changed a lot since the import C-08 no starting grid
  C-09 objects far away from the track
"""
import numpy as np

from . import scene as SC
from .validate import _f, rule

RULE = {}


def _reg(rid, title, sev):
    def deco(fn):
        RULE[rid] = {"id": rid, "title": title, "severity": sev, "blocks": False}
        return rule(rid, title, sev, "compare")(fn)
    return deco


def _len(P, closed=True):
    P = np.asarray(P, np.float64)
    if len(P) < 2:
        return 0.0
    d = np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0)
    return float(np.hypot(d[:, 0], d[:, 2]).sum())


def summary(pr):
    src = pr.source_doc("scene") or {"nodes": {}, "materials": {}}
    srct = pr.source_doc("track") or {}
    sc, tr = pr.scene, pr.track
    sn, cn = src.get("nodes") or {}, sc["nodes"]
    added = [i for i in cn if i not in sn]
    deleted = [i for i, n in cn.items() if n.get("deleted") and not (sn.get(i) or {}).get("deleted")]
    moved = [i for i, n in cn.items() if i in sn and (n["t"] != sn[i]["t"] or n["r"] != sn[i]["r"] or n["s"] != sn[i]["s"])]
    bent = [i for i, n in cn.items() if i in sn and n.get("mesh") and n.get("mesh") != sn[i].get("mesh")]
    flags = [i for i, n in cn.items() if i in sn and any(n.get(k) != sn[i].get(k) for k in ("in_game", "collision", "category", "name"))]
    sm = src.get("materials") or {}
    medit = [m for m in sc["materials"] if m in sm and sc["materials"][m] != sm[m]]
    madd = [m for m in sc["materials"] if m not in sm]
    L0 = ((srct.get("line") or {}).get("points")) or []
    L1 = ((tr.get("line") or {}).get("points")) or []
    track = {}
    for k in ("line", "pit", "sf", "grid", "gates", "cameras", "surfaces"):
        if tr.get(k) != srct.get(k):
            track[k] = True
    return {"objects": {"total": len(cn), "added": len(added), "deleted": len(deleted), "moved": len(moved),
                        "reshaped": len(bent), "changed": len(flags)},
            "materials": {"total": len(sc["materials"]), "edited": len(medit), "added": len(madd)},
            "track": {"changed": sorted(track), "lap_m": round(_len(L1), 1), "lap_m_source": round(_len(L0), 1),
                      "line_points": len(L1), "line_points_source": len(L0)},
            "lists": {"added": added[:500], "deleted": deleted[:500], "moved": moved[:500], "reshaped": bent[:500]}}


# --------------------------------------------------------------------------------------------------------------- rules
def _runs(idx):
    """Consecutive index runs -> [(first, last)]."""
    out = []
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


@_reg("C-01", "Racing line off the racing surface", "warn")
def c01(c):
    from . import physics as PH
    P, L = c.line()
    if len(P) < 3 or not PH.collision_nodes(c.pr):
        return []
    g, view = PH.ground(c.pr)
    racing = {k for k, s in view.d["surfaces"].items() if (s or {}).get("zone") == "RACING"} or {"ROAD", "KERB"}
    off = [i for i, (key, _) in enumerate(g.at_many(P)) if key not in racing]      # g.at() of every point, all at once
    out, runs = [], _runs(off)
    # one or two points: a joint between two pieces of road, or a patch of another surface. The build closes the joints, and nothing in
    # the line can put it right: twenty warnings with a Repair button that changed nothing (Mexico City 2022)
    small = [r for r in runs if r[1] - r[0] < 2]
    runs = [r for r in runs if r[1] - r[0] >= 2]
    settled = np.asarray(PH.drape(c.pr, P[off].tolist())[0], np.float64) if runs else None
    helps = {i for i, q, (key, _) in zip(off, settled, g.at_many(settled)) if key in racing} if runs else set()
    for a, b in runs[:20]:
        fix = ({"kind": "choice", "op": "settle_line", "label": "settle the line onto the road (or move these points in Track mode)"}
               if any(i in helps for i in range(a, b + 1)) else
               {"kind": "manual", "label": "move these points onto the road (AI & racing line step), or give the ground there the Racing surface type"})
        out.append(_f(RULE["C-01"], f"racing line points {a}-{b} ({b - a + 1}) have no racing surface under them",
                      target=f"line:{a}", where=P[a], fix=fix))
    if small:
        a = small[0][0]
        out.append(_f(RULE["C-01"], f"{len(small)} place(s) of 1-2 line points cross a joint or a patch of another surface: nothing to do",
                      target=f"line:{a}", where=P[a], severity="info"))
    return out


@_reg("C-02", "Collision far below the road", "warn")
def c02(c):
    """A drivable collision piece that lies well under the racing line near it (a catch plane, an old layer): the physics
    can find it under a car or the AI can sample it."""
    from . import physics as PH
    from scipy.spatial import cKDTree
    P, _ = c.line()
    if len(P) < 3:
        return []
    tree = cKDTree(P[:, [0, 2]])
    view = PH.PhysView(c.pr)
    hits = []
    for o in view.d["objects"]:
        if view.is_wall(o["physics"]):
            continue
        X, _, _, _ = view.object_world(o)
        if not len(X):
            continue
        d, k = tree.query(X[:, [0, 2]])
        near = d < 25
        if not near.any():
            continue
        below = float(np.median(P[k[near], 1] - X[near, 1]))
        if below > 6.0:
            hits.append((c.scene["nodes"][o["_nid"]], below, X[near].mean(0)))
    if not hits:
        return []
    hits.sort(key=lambda h: -h[1])
    names = ", ".join(n["name"] for n, _, _ in hits[:5]) + ("..." if len(hits) > 5 else "")
    return [_f(RULE["C-02"], f"{len(hits)} collision piece(s) lie {min(h[1] for h in hits):.0f}-{max(h[1] for h in hits):.0f} m "
                             f"under the racing line ({names})", target=hits[0][0]["id"], where=hits[0][2],
               fix={"kind": "auto", "op": "remove_collision", "ids": [n["id"] for n, _, _ in hits],
                    "label": "take their collision off (they stay in the scene)"})]


@_reg("C-03", "Object lost its collision", "warn")
def c03(c):
    src = (c.pr.source_doc("scene") or {}).get("nodes") or {}
    ids = [i for i, n in c.scene["nodes"].items() if not n.get("deleted") and (src.get(i) or {}).get("collision")
           and not n.get("collision") and "collision_removed" not in (n.get("tags") or {})]
    if not ids:
        return []
    return [_f(RULE["C-03"], f"{len(ids)} object(s) had collision in the import and have none now"
                             f" ({', '.join(c.scene['nodes'][i]['name'] for i in ids[:5])}{'...' if len(ids) > 5 else ''})",
               target=ids[0], fix={"kind": "auto", "op": "restore_collision", "ids": ids, "label": "give them their collision back"})]


@_reg("C-04", "Gaps or overlaps between surfaces", "warn")
def c04(c):
    from . import shapetools as ST
    try:
        _, _, rep = ST.seams(c.pr, {})
    except ST.ToolError:
        return []
    if not rep["gaps"] and not rep["overlap_vertices"]:
        return []
    big = [g for g in rep["gap_list"] if g["d"] >= 0.05]
    first = ((big or rep["gap_list"] or rep["overlap_list"] or [{}])[0]).get("p")
    sev = "warn" if rep["gaps_5cm"] or rep["overlap_vertices"] else "info"
    return [_f(RULE["C-04"], f"{rep['gaps']} gap(s) at racing-surface seams ({rep['gaps_5cm']} of 5-25 cm, the rest smaller), "
                             f"{rep['overlap_vertices']} vertices of grass / apron lying in the road ({rep['overlap_meshes']} meshes)",
               where=first, severity=sev,
               fix={"kind": "auto", "op": "seam_repair", "label": "close the gaps, drop the overlaps 3 cm under the road"})]


def _materials(c):
    """materials.report once per run of the checks (C-05 and C-06 each made it: every texture file opened twice)."""
    if "materials" not in c._c:
        from . import materials as MT
        c._c["materials"] = MT.report(c.pr)
    return c._c["materials"]


@_reg("C-05", "Missing texture or material", "bad")
def c05(c):
    r = _materials(c)
    out = []
    src = (c.pr.source_doc("scene") or {}).get("materials") or {}
    for m in r["missing_textures"][:20]:
        name = c.scene["materials"][m["material"]].get("name")
        out.append(_f(RULE["C-05"], f"material {name}: the {m['slot']} texture is not in the project",
                      target=m["material"], fix={"kind": "auto", "op": "restore_material", "mid": m["material"],
                                                 "label": "restore the imported material"} if m["material"] in src else
                      {"kind": "manual", "label": "replace the texture (Materials tab)"}))
    for mid in r["missing_materials"][:20]:
        out.append(_f(RULE["C-05"], f"objects use material {mid}, which is not in the project", target=mid,
                      fix={"kind": "auto", "op": "restore_material", "mid": mid, "label": "bring the imported material back"}
                      if mid in src else {"kind": "manual", "label": "give those objects another material"}))
    return out


@_reg("C-06", "Unused materials", "info")
def c06(c):
    r = _materials(c)
    held = {n["material"] for n in c.scene["nodes"].values() if n.get("material")}
    free = [m for m in r["unused"] if m not in held]
    if free:
        return [_f(RULE["C-06"], f"{len(free)} material(s) no object uses", fix={"kind": "auto", "op": "remove_unused_materials",
                                                                                "label": "remove them"})]
    return []


@_reg("C-07", "Lap length changed since the import", "warn")
def c07(c):
    s = (c.pr.source_doc("track") or {}).get("line") or {}
    a, b = _len(s.get("points") or []), _len((c.track.get("line") or {}).get("points") or [])
    if a > 100 and abs(b - a) / a > 0.03:
        return [_f(RULE["C-07"], f"the racing line is {b:.0f} m, the imported one {a:.0f} m ({(b - a) / a * 100:+.1f} %)",
                   fix={"kind": "manual", "label": "check the line in Track mode (or restore a version)"})]
    return []


@_reg("C-08", "No starting grid", "warn")
def c08(c):
    if len(c.track.get("grid") or []) < 2 and len((c.track.get("line") or {}).get("points") or []) > 10:
        return [_f(RULE["C-08"], f"{len(c.track.get('grid') or [])} grid slots", fix={"kind": "auto", "op": "auto_grid",
                                                                                     "label": "make a 40-car grid behind start / finish"})]
    return []


@_reg("C-09", "Objects far away from the track", "warn")
def c09(c):
    from scipy.spatial import cKDTree
    P, _ = c.line()
    if len(P) < 3:
        return []
    W = SC.world_matrices(c.scene)
    ids, pos = [], []
    for i, n in c.scene["nodes"].items():
        if n["kind"] == "mesh" and n.get("mesh") and not n.get("deleted") and n.get("category") != "sky" and n.get("in_game"):
            ids.append(i)
            pos.append(W[i][:3, 3])
    if not ids:
        return []
    d, _ = cKDTree(P[:, [0, 2]]).query(np.asarray(pos)[:, [0, 2]])
    span = float(np.ptp(P[:, [0, 2]], axis=0).max())
    far = [ids[k] for k in np.nonzero(d > max(3000.0, span * 1.5))[0]]
    if not far:
        return []
    # the mesh origin can sit far from its vertices: confirm with the vertices' centre
    really = []
    for i in far:
        m = c.pr.store.mesh(c.scene["nodes"][i]["mesh"])
        M = W[i]
        ctr = (m.pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]).mean(0)
        if cKDTree(P[:, [0, 2]]).query(ctr[[0, 2]])[0] > max(3000.0, span * 1.5):
            really.append((i, ctr))
    if not really:
        return []
    return [_f(RULE["C-09"], f"{len(really)} object(s) more than {max(3000.0, span * 1.5) / 1000:.1f} km from the racing line "
                             f"({', '.join(c.scene['nodes'][i]['name'] for i, _ in really[:5])})", target=really[0][0],
               where=really[0][1], fix={"kind": "auto", "op": "delete_objects", "ids": [i for i, _ in really],
                                        "label": "delete them (Restore brings them back)"})]
