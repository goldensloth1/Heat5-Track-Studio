"""v1 project (project.json + meshes/*.bin TSM1 + textures/*.png) -> v2 scene / track / settings (docs/PROJECT_FORMAT_V2.md).

Used two ways:
- NR2003 import: the proven v1 NR2003 reader writes a v1 project into a scratch folder, this turns it into the v2 source layer.
- Migration of a v1 project (map 01 section 13): re-import + carry over the track layer, or this converter when the source
  folder is gone.

Grouping (map 01 13.1): one group node per v1 `group`; NR2003 trackside parts named "<model>#<n> <part>" that share one
matrix become one placement node (carrying the matrix) with the parts as children. Node ids are stable: the same v1 object
(group, name, occurrence) always gets the same id.
"""
import os
import re

import numpy as np

from ..core import scene as S
from ..core import tsm
from ..core.fsutil import read_json

TRACK_KEYS = ("info", "surfaces", "line", "pit", "sf", "grid", "gates", "cameras", "events", "notes")
SETTINGS_KEYS = ("donor_choice", "trees_3d", "h5_donor_choice", "h5_id", "h5_multilevel", "version", "ai_pace", "ai", "cup_lap_target", "cut_tolerance", "cut_penalty",
                 "starter_decision", "source_author", "enhance")
PLACEMENT = re.compile(r"^(?P<model>.+?)#(?P<n>\d+) (?P<part>.*)$")
NR_GROUP_CATEGORY = {"track surface": "surface", "walls": "wall", "ground": "terrain", "horizon": "sky"}

# name keywords -> category (first match wins; checked on the object name, then its group / model name)
CATEGORY_WORDS = [
    ("building", r"sky_?(box|deck|suite|lounge|club|view|walk|bridge)"),                             # luxury suites
    ("sky", r"sky|cloud|horizon"),
    ("vegetation", r"tree|bush|hedge|veg|forest|plant|palm|pine|shrub|foliage|leaf|leaves|grass_?tuft"),
    ("grandstand", r"grandstand|grand|g_?stand|bleacher|tribune|stand(s)?\b|seats?|crowd|spectator"),
    ("fence", r"fence|catch|mesh_?fence|netting|chainlink|safety_?net"),
    ("barrier", r"barrier|armco|guard_?rail|tyre|tire|jersey|wall_?conc|tecpro|cone|bollard|blocks?\b"),
    ("light", r"light|lamp|pole|flood|led\b|spot"),
    ("sign", r"sign|banner|board|billboard|logo|advert|ad_|flag|marshal|gantry|bridge_?ad"),
    ("pit", r"pit|garage|paddock|box(es)?\b"),
    ("building", r"build|house|tower|hotel|office|roof|shed|hangar|hall|tent|hospitality|media|control|bridge|tunnel"),
    ("terrain", r"terrain|ground|land|hill|mountain|dirt|sand|gravel|grass|field|soil|rock"),
    ("surface", r"road|asphalt|track|kerb|curb|rumble|apron|runoff|line"),
]


def categorize(name, group="", collision=None):
    if collision == "WALL":
        return "wall"
    if collision in ("ROAD", "KERB", "APRON", "APRON_PITS", "PIT", "PITSTALL", "CONCRETE"):
        return "surface"
    if collision in ("GRASS", "SAND", "GRAVEL", "DIRT"):
        return "terrain"
    for text in (name or "", group or ""):
        t = text.lower().replace("-", "_")
        for cat, rx in CATEGORY_WORDS:
            if re.search(rx, t):
                return cat
    return "other"


def _matrix_trs(col16):
    """v1 column-major 16 numbers -> (t, r, s)."""
    M = np.asarray(col16, np.float64).reshape(4, 4).T
    return S.decompose(M)


def convert(v1_folder, store, kind=None, log=print):
    """-> (scene, track, settings, report). Mesh and texture bytes go into `store` (the v2 project's content store)."""
    d = read_json(os.path.join(v1_folder, "project.json"))
    if not d:
        raise ValueError(f"no v1 project.json in {v1_folder}")
    kind = kind or (d.get("source") or {}).get("kind") or "v1"
    b = S.Builder()
    report = {"objects": 0, "groups": 0, "placements": 0, "meshes": 0, "materials": 0, "textures": 0, "missing_textures": []}

    # ---- materials
    mat_id = {}
    tex_ref = {}
    for key, m in (d.get("materials") or {}).items():
        mid = S.stable_id("mat", key)
        mat_id[key] = mid
        tex = None
        rel = m.get("texture_orig") or m.get("texture")
        if rel:
            p = os.path.join(v1_folder, rel)
            if rel not in tex_ref:
                tex_ref[rel] = store.put_file("tex", p) if os.path.exists(p) else None
                if tex_ref[rel] is None:
                    report["missing_textures"].append(rel)
            tex = tex_ref[rel]
        name = key.split("::", 1)[-1] if "::" in key else os.path.splitext(key.replace("\\", "/").split("/")[-1])[0]
        src = m.get("source") or ({"kind": "mip", "ref": key} if kind == "nr2003" and key != "untextured" and not key.startswith("plain_") else None)
        mm = S.material(mid, name, blend=m.get("alpha") or "opaque", shader=m.get("shader"),
                        tex={"diffuse": tex}, ground=m.get("ground"), glow=bool(m.get("glow")), src=src,
                        tags={"v1_key": key, **({"tex_file": os.path.basename(rel)} if rel and tex else {})})
        if m.get("texture_hd") and os.path.exists(os.path.join(v1_folder, m["texture_hd"])):
            mm["tags"]["hd"] = store.put_file("tex", os.path.join(v1_folder, m["texture_hd"]))
        b.add_material(mm)
    report["materials"] = len(mat_id)
    report["textures"] = len([r for r in tex_ref.values() if r])

    # ---- meshes
    mesh_ref, mesh_mat = {}, {}
    for mid, m in (d.get("meshes") or {}).items():
        p = os.path.join(v1_folder, m["file"])
        with open(p, "rb") as f:
            mesh = tsm.from_bytes(f.read())
        if mesh.nrm is None and len(mesh.idx):
            mesh.nrm = tsm.smooth_normals(mesh.pos, mesh.idx)
        mesh_ref[mid] = store.put_mesh(mesh)
        mesh_mat[mid] = mat_id.get(m.get("material"))
    report["meshes"] = len(set(mesh_ref.values()))

    # ---- objects -> groups / placements / mesh nodes
    groups, placements, seen = {}, {}, {}

    def group_node(g):
        if g not in groups:
            gid = S.stable_id("group", g)
            cat = NR_GROUP_CATEGORY.get(g) or categorize("", g)
            b.add(S.node(gid, g, kind="group", category=cat, src={"kind": kind, "ref": g}))
            groups[g] = gid
        return groups[g]

    for o in d.get("objects") or []:
        g = o.get("group") or "objects"
        gid = group_node(g)
        name = o.get("name") or o.get("id")
        occ = seen.get((g, name), 0)
        seen[(g, name)] = occ + 1
        parent, t, r, s = gid, None, None, None
        pm = PLACEMENT.match(name) if kind == "nr2003" else None
        if pm and o.get("matrix"):
            pk = (g, pm.group("model"), pm.group("n"))
            if pk not in placements:
                pid = S.stable_id("placement", *pk)
                pt, pr_, ps = _matrix_trs(o["matrix"])
                b.add(S.node(pid, f"{pm.group('model')} #{pm.group('n')}", kind="placement", parent=gid, t=pt, r=pr_, s=ps,
                             category=categorize(pm.group("model"), g), src={"kind": kind, "ref": f"{pm.group('model')}#{pm.group('n')}"},
                             tags={"matrix": o["matrix"]}))
                placements[pk] = pid
                report["placements"] += 1
            parent = placements[pk]
            same = b.scene["nodes"][parent]["tags"]["matrix"]
            if not np.allclose(same, o["matrix"], atol=1e-6):      # a part with its own matrix: keep it relative to the placement
                M = np.linalg.inv(np.asarray(same).reshape(4, 4).T) @ np.asarray(o["matrix"]).reshape(4, 4).T
                t, r, s = S.decompose(M)
            name = pm.group("part")
        elif o.get("matrix"):
            t, r, s = _matrix_trs(o["matrix"])
        coll = o.get("physics")
        n = S.node(S.stable_id("obj", g, o.get("name"), occ), name, kind="mesh", parent=parent,
                   mesh=mesh_ref.get(o.get("mesh")), material=mesh_mat.get(o.get("mesh")),
                   category=categorize(name, g, coll), t=t, r=r, s=s,
                   in_game=bool(o.get("render", True)), collision=coll, shadows=bool(o.get("cast_shadows", True)),
                   transparent=bool(o.get("transparent", False)), deleted=bool(o.get("deleted", False)),
                   src={"kind": kind, "ref": o.get("name")},
                   tags={k: v for k, v in (("v1_id", o.get("id")), ("ac_key", o.get("ac_key"))) if v is not None})
        b.add(n)
        report["objects"] += 1
    for nd in b.scene["nodes"].values():
        nd["tags"].pop("matrix", None)
    report["groups"] = len(groups)

    track = {k: d.get(k) for k in TRACK_KEYS}
    if isinstance(track.get("line"), dict):
        track["line"] = {k: v for k, v in track["line"].items() if k not in ("step", "bank_deg")}
    track["notes"] = [x if isinstance(x, dict) else {"text": str(x)} for x in (track.get("notes") or [])]
    track["grid"] = track.get("grid") or []
    track["gates"] = track.get("gates") or []
    track["cameras"] = track.get("cameras") or []
    track["events"] = track.get("events") or {}
    settings = {k: v for k, v in (d.get("settings") or {}).items() if k in SETTINGS_KEYS}
    problems = S.check(b.scene)
    if problems:
        raise ValueError("converted scene is not sound: " + "; ".join(problems[:5]))
    log(f"v1 -> v2: {report['objects']} objects in {report['groups']} groups, {report['placements']} placements, "
        f"{report['meshes']} unique meshes, {report['materials']} materials, {report['textures']} textures")
    return b.scene, track, settings, report, d
