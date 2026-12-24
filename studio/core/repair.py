"""Approved repairs: a finding's fix {"op": ..., ...} -> (label, changes) for one operation in the history. Nothing here runs
by itself: the page calls it when you click a finding's Repair button."""
import dataclasses
import numpy as np

from .. import geometry as G


class RepairError(ValueError):
    pass


def _track_tool(pr, tool, **kw):
    from .. import server as SV
    label, ch, _ = SV.track_tool(pr, dict(tool=tool, **kw))
    return label, ch


def default_event(key, info):
    """A race for a series with none yet (v1 / the Heat 5 studio): Cup 220 mi on road courses, 250 on short tracks, 500 on
    superspeedways, else 300; O'Reilly 60 %, Truck and ARCA 50 %; laps capped at 500 (Cup) / 300."""
    cup = {"road": 220, "short": 250, "superspeedway": 500}.get(info.get("kind"), 300)
    miles = cup * {"Cup": 1.0, "OReilly": 0.6, "Truck": 0.5, "ARCA": 0.5}.get(key, 0.5)
    try:
        length = max(float(info.get("length_mi") or 1.0), 0.1)
    except (TypeError, ValueError):
        length = 1.0
    laps = min(500 if key == "Cup" else 300, max(10, round(miles / length)))
    shown = round(miles / 25) * 25 or round(miles)
    nm = info.get("short") or info.get("name") or "Race"
    return {"enabled": True, "name": f"{nm} {shown}", "laps": laps,
            "stages": [max(1, round(laps * 0.25)), max(2, round(laps * 0.5))]}


def run(pr, fix):
    op = (fix or {}).get("op")
    sc, tr = pr.scene, pr.track
    if op == "fill_stalls":
        return _track_tool(pr, "fill_stalls", count=40)
    if op == "auto_base":                              # H-02: a base track of the wrong kind was chosen
        se = pr.settings or {}
        if not se.get("h5_donor_choice"):
            raise RepairError("the base track is picked automatically already")
        return "Base track: automatic (best fit)", [{"doc": "settings", "path": ["h5_donor_choice"], "old": se["h5_donor_choice"]}]
    if op == "measure_edges":
        return _track_tool(pr, "measure_widths")
    if op == "settle_line":
        return _track_tool(pr, "drape_all")
    if op in ("auto_grid", "seam_repair", "extend_lane"):
        return _track_tool(pr, op)
    if op == "lane_from_stalls":
        return _track_tool(pr, "pit_from_stalls")
    if op == "lane_where_free":
        return _track_tool(pr, "pit_where_free")
    if op == "auto_gates":
        return _track_tool(pr, "auto_gates")
    if op == "cap_gates":
        g = tr.get("gates") or []
        if len(g) <= 32:
            raise RepairError("32 gates or fewer already")
        return f"Keep the first 32 cut gates (of {len(g)})", [{"doc": "track", "path": ["gates"], "old": g, "new": g[:32]}]
    if op == "auto_sf":
        L = tr.get("line") or {}
        P = np.asarray(L.get("points") or [], np.float64)
        if len(P) < 3:
            raise RepairError("needs a racing line first")
        f = P[1] - P[-1]; f[1] = 0.0; f /= max(float(np.linalg.norm(f)), 1e-9)
        lv = np.array([f[2], 0.0, -f[0]])
        wl = float((L.get("left") or [6.0])[0] or 6.0); wr = float((L.get("right") or [6.0])[0] or 6.0)
        sf = {"l": [round(float(x), 3) for x in P[0] + lv * wl], "r": [round(float(x), 3) for x in P[0] - lv * wr]}
        c = {"doc": "track", "path": ["sf"], "new": sf}
        if tr.get("sf") is not None:
            c["old"] = tr["sf"]
        return "Start / finish line across the track at the first line point", [c]
    if op == "fill_races":
        ev = dict(tr.get("events") or {})
        info = tr.get("info") or {}
        from ..h5 import dirt
        on_dirt = dirt.is_dirt({"info": info, "settings": pr.settings})
        for k in ("Dirt",) if on_dirt else ("Cup", "OReilly", "Truck"):          # Heat 5: Cup, Xfinity (stored as OReilly), Truck
            if on_dirt:
                ev[k] = ev.get(k) or dirt.event(info.get("short") or info.get("name") or "Race", float(info.get("length_mi") or 0.5))
            elif not ev.get(k):
                ev[k] = default_event(k, info)
        return "Fill in a race for every series", [{"doc": "track", "path": ["events"], "old": tr.get("events") or {}, "new": ev}]
    if op == "lay_out_stalls":
        pit = tr.get("pit") or {}
        lane = np.asarray(pit.get("lane") or [], np.float64)
        if len(lane) < 4:
            raise RepairError("needs a pit lane first")
        sgn = 1.0 if pit.get("side") == "left" else -1.0
        lft = G.left_of(G.tangents(lane, False))
        two = []
        for f in (0.35, 0.65):
            k = int(f * (len(lane) - 1))
            t = lane[min(k + 1, len(lane) - 1)] - lane[max(k - 1, 0)]
            two.append({"p": [round(float(x), 3) for x in lane[k] + sgn * lft[k] * 4.5],
                        "yaw": round(float(np.arctan2(t[0], t[2])), 6)})
        n = max(2, min(60, int((fix or {}).get("count") or 40)))          # Heat 5: the base track's stall count (H-03)
        full = G.fill_stalls(lane, two, count=n, side=pit.get("side"))
        import json
        full = json.loads(json.dumps(full, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x)))
        return f"Lay out {n} pit stalls along the pit lane", [{"doc": "track", "path": ["pit", "stalls"], "old": pit.get("stalls"), "new": full}]
    if op == "resample_line":
        L = tr.get("line") or {}
        P = np.asarray(L.get("points") or [], np.float64)
        if len(P) < 4:
            raise RepairError("no racing line")
        extra = {k: L[k] for k in ("left", "right", "speed") if L.get(k) and len(L[k]) == len(P)}
        Q, ex, total = G.resample(P, float(L.get("step") or 3.0), True, extra)
        new = dict(L, points=np.round(Q, 3).tolist())
        for k, v in ex.items():
            new[k] = [round(float(x), 3) for x in v]
        return f"Even out the racing line ({len(P)} -> {len(Q)} points)", [{"doc": "track", "path": ["line"], "old": L, "new": new}]
    if op == "work_out_speeds":
        L = tr.get("line") or {}
        if "speed" not in L:
            raise RepairError("no speeds to clear")
        return "Clear the AI speeds (worked out again at build)", [{"doc": "track", "path": ["line", "speed"], "old": L["speed"]}]
    if op == "remove_collision":
        ids = [i for i in fix.get("ids") or [] if i in sc["nodes"]]
        ch = []
        for i in ids:                                  # tagged, so "lost its collision" (C-03) knows it was on purpose
            n = sc["nodes"][i]
            ch.append({"doc": "scene", "path": ["nodes", i, "collision"], "old": n["collision"], "new": None})
            ch.append({"doc": "scene", "path": ["nodes", i, "tags"], "old": n.get("tags"),
                       "new": dict(n.get("tags") or {}, collision_removed=n["collision"])})
        return f"Take collision off {len(ids)} object(s)", ch
    if op == "restore_collision":
        src = (pr.source_doc("scene") or {}).get("nodes") or {}
        ids = [i for i in fix.get("ids") or [] if i in sc["nodes"] and (src.get(i) or {}).get("collision")]
        ch = []
        for i in ids:
            n = sc["nodes"][i]
            ch.append({"doc": "scene", "path": ["nodes", i, "collision"], "old": n["collision"], "new": src[i]["collision"]})
            if "collision_removed" in (n.get("tags") or {}):
                ch.append({"doc": "scene", "path": ["nodes", i, "tags"], "old": n["tags"],
                           "new": {k: v for k, v in n["tags"].items() if k != "collision_removed"}})
        return f"Give {len(ids)} object(s) their collision back", ch
    if op == "delete_objects":
        ids = [i for i in fix.get("ids") or [] if i in sc["nodes"]]
        return (f"Delete {len(ids)} far-away object(s)",
                [{"doc": "scene", "path": ["nodes", i, "deleted"], "old": sc["nodes"][i].get("deleted", False), "new": True} for i in ids])
    if op == "restore_material":
        mid = fix.get("mid")
        src = ((pr.source_doc("scene") or {}).get("materials") or {}).get(mid)
        if src is None:
            raise RepairError("that material is not in the import")
        c = {"doc": "scene", "path": ["materials", mid], "new": src}
        if mid in sc["materials"]:
            c["old"] = sc["materials"][mid]
        return f"Restore material {src.get('name')}", [c]
    if op == "remove_unused_materials":
        from . import materials as MT
        return MT.remove_unused(pr)
    # ---- port lessons (core/portrules.py, P-xx)
    if op == "set_events":
        # {series: {field: value}} into track.events (race times, dates): one change per field
        evs = tr.get("events") or {}
        ch = []
        for key, vals in (fix.get("values") or {}).items():
            if key not in evs:
                continue
            for k, v in vals.items():
                c = {"doc": "track", "path": ["events", key, k], "new": v}
                if k in evs[key]:
                    c["old"] = evs[key][k]
                ch.append(c)
        return fix.get("label") or "Race times", ch
    if op == "set_settings":
        se = pr.settings
        ch = []
        for k, v in (fix.get("values") or {}).items():
            path = k.split(".")
            cur = se
            for p in path[:-1]:
                cur = (cur or {}).get(p) if isinstance(cur, dict) else None
            old = cur.get(path[-1]) if isinstance(cur, dict) else None
            if len(path) > 1 and not isinstance(se.get(path[0]), dict):
                ch.append({"doc": "settings", "path": [path[0]], **({"old": se[path[0]]} if path[0] in se else {}), "new": {}})
            c = {"doc": "settings", "path": path}
            if isinstance(cur, dict) and path[-1] in cur:
                c["old"] = old
            if v is not None:
                c["new"] = v
            elif "old" not in c:
                continue
            ch.append(c)
        if not ch:
            raise RepairError("nothing to change")
        return fix.get("label") or "Change settings", ch
    if op == "remove_settings":
        se = pr.settings
        ch = [{"doc": "settings", "path": [k], "old": se[k]} for k in fix.get("keys") or [] if k in se]
        if not ch:
            raise RepairError("already off")
        return fix.get("label") or "Remove settings", ch
    if op == "drop_gates":
        g = tr.get("gates") or []
        drop = set(int(i) for i in fix.get("idx") or [])
        new = [x for i, x in enumerate(g) if i not in drop]
        if len(new) == len(g):
            raise RepairError("those gates are gone already")
        return f"Remove {len(g) - len(new)} cut gate(s) on the track / pit lane", [{"doc": "track", "path": ["gates"], "old": g, "new": new}]
    if op == "hide_objects":
        ids = [i for i in fix.get("ids") or [] if i in sc["nodes"] and sc["nodes"][i].get("in_game")]
        if not ids:
            raise RepairError("already left out")
        return f"Leave {len(ids)} object(s) out of the game", \
            [{"doc": "scene", "path": ["nodes", i, "in_game"], "old": True, "new": False} for i in ids]
    if op == "delete_faces":
        from . import meshedit as ME
        ch, n_all = [], 0
        for nid, faces in (fix.get("faces") or {}).items():
            n = sc["nodes"].get(nid)
            if not n or not n.get("mesh"):
                continue
            _, pos, tri, a = ME._load(pr, nid)
            keep = np.ones(len(tri), bool)
            keep[[f for f in faces if 0 <= f < len(tri)]] = False
            if keep.all():
                continue
            if not keep.any():                   # the whole object: its collision off instead
                ch.append({"doc": "scene", "path": ["nodes", nid, "collision"], "old": n["collision"], "new": None})
                ch.append({"doc": "scene", "path": ["nodes", nid, "tags"], "old": n.get("tags"),
                           "new": dict(n.get("tags") or {}, collision_removed=n["collision"])})
            else:
                _, c1, _ = ME._put(pr, n, pos, tri[keep], a, "")
                ch += c1
            n_all += int((~keep).sum())
        if not ch:
            raise RepairError("nothing left to take out")
        return fix.get("label") or f"Take {n_all} triangle(s) out", ch
    if op == "apron_objects":
        surf = tr.get("surfaces") or {}
        ch, new_surf = [], dict(surf)
        for nid in fix.get("ids") or []:
            n = sc["nodes"].get(nid)
            if not n or not n.get("collision"):
                continue
            key = n["collision"]
            s0 = surf.get(key) or {}
            ak = next((k for k, v in new_surf.items() if v.get("zone") == "APRON" and v.get("material") == s0.get("material")
                       and not v.get("wall")), None)
            if ak is None:
                ak = f"{key}_APRON"
                new_surf[ak] = dict(s0, zone="APRON", label=f"{s0.get('label') or key} (run-off)")
            ch.append({"doc": "scene", "path": ["nodes", nid, "collision"], "old": key, "new": ak})
        if new_surf != surf:
            ch.insert(0, {"doc": "track", "path": ["surfaces"], "old": surf, "new": new_surf})
        if not ch:
            raise RepairError("nothing to change")
        return f"Make {len(fix.get('ids') or [])} far-away surface object(s) apron", ch
    if op == "reread_textures":
        return reread_textures(pr)
    if op == "turn_walls":
        return turn_walls(pr)
    raise RepairError(f"no automatic repair for {op!r}")


def reread_textures(pr):
    """Read an NR2003 project's textures again from the track's own files (the reader up to 1.0.4 misread DXT3 and the
    uncompressed formats). A texture the user replaced stays; blend mode and glow follow the corrected picture, except where the
    user set them by hand (a value that is no longer the imported one is theirs)."""
    import io
    import os
    from PIL import Image
    from ..importers.nr2003 import importer as NI, mip as MP
    src = pr.header.get("source") or {}
    folder = src.get("path") or ""
    if src.get("kind") != "nr2003" or not os.path.isdir(folder):
        raise RepairError("the NR2003 track folder is gone: import the track again")
    arc = NI.open_track(folder)[1]
    first = (pr.source_doc("scene") or {}).get("materials") or {}
    ch, n, failed = [], 0, 0
    for mid, m in pr.scene["materials"].items():
        s = m.get("src") or {}
        if s.get("kind") != "mip" or not s.get("ref"):
            continue
        old = (m.get("tex") or {}).get("diffuse")
        if mid in first and old != ((first[mid].get("tex") or {}).get("diffuse")):
            continue                                   # the user's own picture
        stored = arc.find(s["ref"])
        if not stored:
            continue                                   # NR2003's shared textures (sky, flags): not in the track's files
        try:
            mp = MP.read_mip(arc.read(stored))
        except Exception:
            failed += 1
            continue
        buf = io.BytesIO()
        Image.fromarray(NI.bleed(mp["rgba"])).save(buf, "PNG", compress_level=3)
        ref = pr.store.put("tex", buf.getvalue(), "png")
        mode = MP.alpha_mode(s["ref"], mp["rgba"])
        want = {"blend": {"glow": "blend"}.get(mode, mode), "glow": mode == "glow"}
        want["shader"] = "ksPerPixelAT" if want["blend"] == "cutout" else "ksPerPixel"
        if ref != old:
            ch.append({"doc": "scene", "path": ["materials", mid, "tex", "diffuse"], "old": old, "new": ref})
            n += 1
        if mid in first and any(m.get(k) != first[mid].get(k) for k in ("blend", "glow")):
            continue                                   # blend or glow set by hand since the import: the user's choice stays
        for k, v in want.items():
            if m.get(k) != v and not (k == "shader" and m.get(k) not in (None, "ksPerPixel", "ksPerPixelAT")):
                c = {"doc": "scene", "path": ["materials", mid, k], "new": v}
                if k in m:
                    c["old"] = m[k]
                ch.append(c)
    se = pr.settings
    ch.append({"doc": "settings", "path": ["nr2003_textures"], **({"old": se["nr2003_textures"]} if "nr2003_textures" in se else {}), "new": 2})
    return (f"Read the NR2003 textures again ({n} corrected" + (f", {failed} unreadable" if failed else "") + ")"), ch


def wall_side(node):
    """("seg012_w0_", "front" | "back", section) of a node that is one long side of an imported NR2003 wall, else None"""
    import re
    s = node.get("src") or {}
    m = re.match(r"(seg\d+_w\d+_)(front|back)(\d*)$", str(s.get("ref") or "")) if s.get("kind") == "nr2003" else None
    return m.groups() if m else None


def turn_walls(pr):
    """What the importer does since 1.0.11, done to the walls of a project imported before: the front of a wall looks to the right of the
    lap direction and the back to the left (the two change places where they were swapped), and the back's picture is turned the
    right way up. Meshes the user has changed stay as they are."""
    first = (pr.source_doc("scene") or {}).get("nodes") or {}
    pairs = {}
    for nid, n in pr.scene["nodes"].items():
        w = wall_side(n)
        if w and n.get("mesh") and (nid not in first or first[nid].get("mesh") == n["mesh"]):
            pairs.setdefault((w[0], w[2]), {})[w[1]] = nid
    ch = []
    for sides in pairs.values():
        ms = {k: pr.store.mesh(pr.scene["nodes"][nid]["mesh"]) for k, nid in sides.items()}
        if any(m.nverts < 4 or m.nverts % 2 for m in ms.values()):
            continue
        pos = {k: np.asarray(m.pos, np.float64) for k, m in ms.items()}
        one = next(iter(pos.values()))
        d = one[len(one) // 2 - 1] - one[0]                       # lower edge, start -> end, in the lap direction
        left = np.array([d[2], 0.0, -d[0]])                       # up x d
        if len(pos) == 2 and len(pos["front"]) == len(pos["back"]) and ((pos["front"] - pos["back"]).mean(0) @ left) > 0:
            pos = {"front": pos["back"], "back": pos["front"]}
        for k, m in ms.items():
            nid, h = sides[k], m.nverts // 2
            P, T = pos[k], np.asarray(m.idx, np.int64).reshape(-1, 3)
            fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
            if (fn @ left).sum() * (1 if k == "back" else -1) < 0:
                T, fn = T[:, [0, 2, 1]], -fn
            N = np.zeros_like(P)
            for q in range(3):
                np.add.at(N, T[:, q], fn)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            uv = m.uv0 if m.uv0 is None or k == "front" else np.concatenate([m.uv0[h:], m.uv0[:h]])
            ref = pr.store.put_mesh(dataclasses.replace(m, pos=P.astype(np.float32), idx=T.reshape(-1).astype(np.uint32),
                                                        nrm=N.astype(np.float32), uv0=uv, tan=None))
            old = pr.scene["nodes"][nid]["mesh"]
            if ref != old:
                ch.append({"doc": "scene", "path": ["nodes", nid, "mesh"], "old": old, "new": ref})
    n = len(ch)
    ch.append({"doc": "settings", "path": ["nr2003_walls"], "new": 1})
    return f"Turn NR2003 wall pictures the right way up ({n} wall sides)", ch
