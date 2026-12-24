"""Heat 5 stock tracks as base tracks (donors): read-only extraction + facts.

extract(bundle) reads one stock Tracks/<bundle>.sab with UnityPy (nothing is written to the game) into work/donors/<bundle>/:
  scene.json            every GameObject: path, active, layer, world pos / rot / scale, mesh, materials, collider
  <MGIClass>.json       the gameplay MonoBehaviours (centre / pit lines, ghosts, stalls, S/F, TV cameras, surfaces, time of day ...)
  facts.json            what the picker and the builder need (below)
(the bundle holds two serialized files whose path ids
overlap, so everything is keyed on (file, path id)).

facts: resource id (TrackInfo / event ids), scene name, root object, m_trackname, lap length, direction, pit side, stall preference
set, ghost laps per league, banking, elevation, the Standard keyword sets the builder needs as material templates, physic materials, the
non-convex MeshColliders it can fill, reusable render objects, scripted (protected) objects.

python -m studio.h5.catalog [bundle ...]   (no argument: every asphalt stock track, 4 at a time) -> studio/data/h5_tracks.json
"""
import collections
import json
import math
import os
import sys
import time

import numpy as np

from .. import paths
from .common import XF_TYPES

# the 39 stock bundles (Heat 5 Steam build); anything else in Tracks/ is a port and never a donor
STOCK = ["atlanta", "autoclub", "bristol", "bristol_dirt", "canadiantire", "charlotte", "charlotte_dirt", "charlotte_roval", "chicagoland",
         "darlington", "daytona", "dover", "eldora", "gateway", "homestead", "indianapolis", "indianapolis_roval", "iowa", "jefferson",
         "kansas", "kentucky", "lasvegas", "lasvegas_dirt", "martinsville", "michigan", "midohio", "newhampshire", "phoenix", "pocono",
         "redridge", "richmond", "richmond_dirt", "roadamerica", "solebury", "sonoma", "talladega", "texas", "texas_dirt", "watkinsglen"]
DIRT = {"bristol_dirt", "charlotte_dirt", "eldora", "jefferson", "lasvegas_dirt", "redridge", "richmond_dirt", "solebury", "texas_dirt"}
ROAD = {"canadiantire", "charlotte_roval", "indianapolis_roval", "midohio", "roadamerica", "sonoma", "watkinsglen"}
SUPERSPEEDWAY = {"daytona", "talladega"}
CONCRETE = {"dover", "bristol"}
# TrackInfo.resourceId (the id slot.txt's donor list and the race ids use; resources.assets *_Refs names)
RESOURCE_ID = {"atlanta": "Atlanta", "autoclub": "AutoClub", "bristol": "Bristol", "canadiantire": "CanadianTire", "charlotte": "Charlotte",
               "charlotte_roval": "CharlotteRoval", "chicagoland": "Chicagoland", "darlington": "Darlington", "daytona": "Daytona",
               "dover": "Dover", "gateway": "Gateway", "homestead": "Homestead", "indianapolis": "Indianapolis",
               "indianapolis_roval": "IndianapolisRoval", "iowa": "Iowa", "kansas": "Kansas", "kentucky": "Kentucky", "lasvegas": "LasVegas",
               "martinsville": "Martinsville", "michigan": "Michigan", "midohio": "MidOhio", "newhampshire": "NewHampshire",
               "phoenix": "Phoenix", "pocono": "Pocono", "richmond": "Richmond", "roadamerica": "RoadAmerica", "sonoma": "Sonoma",
               "talladega": "Talladega", "texas": "Texas", "watkinsglen": "WatkinsGlen"}
DISPLAY = {"autoclub": "Auto Club", "canadiantire": "Canadian Tire", "charlotte_roval": "Charlotte Roval", "indianapolis_roval":
           "Indianapolis road course", "lasvegas": "Las Vegas", "midohio": "Mid-Ohio", "newhampshire": "New Hampshire",
           "roadamerica": "Road America", "watkinsglen": "Watkins Glen", "homestead": "Homestead-Miami"}
# Standard keyword sets the builder writes materials with (only variants compiled into the donor's bundle can be used)
KW = {"opaque": "_EMISSION _METALLICGLOSSMAP _NORMALMAP", "detail": "_DETAIL_MULX2 _EMISSION _METALLICGLOSSMAP _NORMALMAP",
      "cutout": "_ALPHATEST_ON _EMISSION _METALLICGLOSSMAP _NORMALMAP",
      "cutout_detail": "_ALPHATEST_ON _DETAIL_MULX2 _EMISSION _METALLICGLOSSMAP _NORMALMAP", "blend": "_ALPHABLEND_ON _EMISSION"}
# the same for "Standard (Specular setup)": with a black specular map Unity leaves the shine out altogether (true Lambert). Grass, soil and
# leaves use it: the plain Standard shader puts a pale glare on them against the sun however rough they are
MATT = {"matt": "_EMISSION _NORMALMAP _SPECGLOSSMAP", "matt_detail": "_DETAIL_MULX2 _EMISSION _NORMALMAP _SPECGLOSSMAP",
        "matt_cutout": "_ALPHATEST_ON _EMISSION _NORMALMAP _SPECGLOSSMAP",
        "matt_cutout_detail": "_ALPHATEST_ON _DETAIL_MULX2 _EMISSION _NORMALMAP _SPECGLOSSMAP"}


def pick_template(kind, matt, kw_map, have):
    """Which template a material is written from -> (template, its keywords). have: the templates found in the base. 11 of the 30 asphalt
    bases (Road America, Watkins Glen, Texas ...) have no Standard with a detail map, but all have the specular one: it draws the same
    when its specular map says 0.04, so the road and the grass keep their close-up detail there."""
    if kind == "decal":
        return "decal", KW["blend"]
    want = {"opaque": ["matt"], "detail": ["matt_detail"], "cutout": ["matt_cutout"], "cutout_detail": ["matt_cutout_detail", "matt_cutout"]}
    plain = kw_map.get(kind, kind)
    if matt or (kind == "detail" and plain != "detail"):
        for t in want.get(kind, []):
            if t in have:
                return t, MATT[t]
    return kind, KW[plain]
GAMEPLAY = {"MGICenterline", "MGIGhostData", "MGIPitStalls", "MGISFLine", "MGITVCamera", "MGITVCamOrigin", "MGISurfaceType", "TimeOfDayToggle",
            "MGIProviderManager", "MGICustomCollisionSound", "MGICrowdSoundController", "MGIPhysicsPrefabWarehouse", "BlimpFlying"}


def donors_dir():
    return os.path.join(paths.get("work_dir"), "donors")


def donor_dir(bundle):
    return os.path.join(donors_dir(), bundle)


def sab_path(bundle):
    return os.path.join(paths.h5_tracks(), bundle + ".sab")


def stamp(bundle):
    st = os.stat(sab_path(bundle))
    return [st.st_size, int(st.st_mtime)]


def extracted(bundle):
    try:
        f = json.load(open(os.path.join(donor_dir(bundle), "facts.json"), encoding="utf-8"))
        return f.get("stamp") == stamp(bundle)
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------------------------------------ extraction
def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _qrot(q, v):
    x, y, z, w = q
    t = (2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0]))
    return (v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0])


def extract(bundle, log=print):
    import UnityPy
    if bundle not in STOCK:
        raise ValueError(f"{bundle} is not a stock Heat 5 track")
    out = donor_dir(bundle)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    env = UnityPy.load(sab_path(bundle))
    tree = {}

    def fkey(o):
        return "shared" if "sharedassets" in str(o.assets_file.name).lower() else "scene"

    def tt(o):
        k = (fkey(o), o.path_id)
        if k not in tree:
            tree[k] = o.read_typetree()
        return tree[k]

    def pptr(p):
        return [p["m_FileID"], p["m_PathID"]]

    objs = list(env.objects)
    scripts = {o.path_id: tt(o)["m_ClassName"] for o in objs if o.type.name == "MonoScript" and fkey(o) == "shared"}
    gos = {o.path_id: tt(o) for o in objs if o.type.name == "GameObject" and fkey(o) == "scene"}
    # both transform classes (common.XF_TYPES): with plain Transforms only, Watkins Glen's Gen_Exit_Pit_Light (a RectTransform) had no
    # row and its two children were listed as roots at their local positions
    xf = {o.path_id: tt(o) for o in objs if o.type.name in XF_TYPES and fkey(o) == "scene"}
    world = {}

    def world_of(pid):
        if pid in world:
            return world[pid]
        t = xf[pid]
        p, r, s = t["m_LocalPosition"], t["m_LocalRotation"], t["m_LocalScale"]
        lp, lr, ls = (p["x"], p["y"], p["z"]), (r["x"], r["y"], r["z"], r["w"]), (s["x"], s["y"], s["z"])
        fa = t["m_Father"]["m_PathID"]
        if fa and fa in xf:
            wp, wr, ws = world_of(fa)
            q = _qrot(wr, tuple(ws[i] * lp[i] for i in range(3)))
            res = (tuple(wp[i] + q[i] for i in range(3)), _qmul(wr, lr), tuple(ws[i] * ls[i] for i in range(3)))
        else:
            res = (lp, lr, ls)
        world[pid] = res
        return res

    go_xf = {t["m_GameObject"]["m_PathID"]: pid for pid, t in xf.items()}

    def path_of(pid):
        names = []
        while pid and pid in xf:
            names.append(gos[xf[pid]["m_GameObject"]["m_PathID"]]["m_Name"])
            pid = xf[pid]["m_Father"]["m_PathID"]
        return "/".join(reversed(names))

    mesh_of, mat_of, collider = {}, {}, {}
    for o in objs:
        if fkey(o) != "scene":
            continue
        if o.type.name == "MeshFilter":
            d = tt(o)
            mesh_of[d["m_GameObject"]["m_PathID"]] = pptr(d["m_Mesh"])
        elif o.type.name == "MeshRenderer":
            d = tt(o)
            mat_of[d["m_GameObject"]["m_PathID"]] = dict(mats=[pptr(m) for m in d["m_Materials"]], enabled=d.get("m_Enabled"))
        elif o.type.name == "MeshCollider":
            d = tt(o)
            collider[d["m_GameObject"]["m_PathID"]] = dict(mesh=pptr(d["m_Mesh"]), enabled=d.get("m_Enabled"), convex=d.get("m_Convex"),
                                                           trigger=d.get("m_IsTrigger"), material=pptr(d["m_Material"]))
    rows = []
    for gid, g in gos.items():
        x = go_xf.get(gid)
        if x is None:
            continue
        wp, wr, ws = world_of(x)
        rows.append(dict(go=gid, name=g["m_Name"], path=path_of(x), active=g.get("m_IsActive"), layer=g.get("m_Layer"),
                         ncomp=len(g["m_Component"]), pos=wp, rot=wr, scale=ws, mesh=mesh_of.get(gid), mats=mat_of.get(gid),
                         collider=collider.get(gid)))
    json.dump(rows, open(os.path.join(out, "scene.json"), "w"))
    mbs = collections.defaultdict(list)
    mb_gos = set()
    for o in objs:
        if o.type.name != "MonoBehaviour" or fkey(o) != "scene":
            continue
        d = tt(o)
        gid = d["m_GameObject"]["m_PathID"]
        mb_gos.add(gid)
        cls = scripts.get(d["m_Script"]["m_PathID"], "?")
        if cls in GAMEPLAY:
            d = {k: v for k, v in d.items() if k not in ("m_Script", "m_Enabled")}
            d["_go_name"] = gos[gid]["m_Name"] if gid in gos else "?"
            d["_go_path"] = path_of(go_xf[gid]) if gid in go_xf else "?"
            d["_go"] = gid
            mbs[cls].append(d)
    for cls, v in mbs.items():
        json.dump(v, open(os.path.join(out, cls + ".json"), "w"))
    # shared assets: shaders / materials / physic materials / container
    shaders = {o.path_id: (tt(o).get("m_ParsedForm") or {}).get("m_Name") for o in objs if o.type.name == "Shader" and fkey(o) == "shared"}
    kwsets = collections.Counter()
    for o in objs:
        if o.type.name == "Material" and fkey(o) == "shared":
            d = tt(o)
            if shaders.get(d["m_Shader"]["m_PathID"]) == "Standard":
                kwsets[d["m_ShaderKeywords"]] += 1
    pmats = {o.path_id: tt(o)["m_Name"] for o in objs if o.type.name == "PhysicMaterial" and fkey(o) == "shared"}
    container = []
    for o in objs:
        if o.type.name == "AssetBundle":
            container = [c[0] for c in tt(o)["m_Container"]]
    counts = collections.Counter((fkey(o), o.type.name) for o in objs)
    raw = dict(kwsets=dict(kwsets), physic_materials=pmats, container=container, mb_gos=sorted(mb_gos),
               counts={f"{a}:{b}": n for (a, b), n in counts.items()})
    json.dump(raw, open(os.path.join(out, "assets.json"), "w"))
    f = facts(bundle)
    log(f"  {bundle}: extracted in {time.time() - t0:.0f} s ({len(rows)} objects)")
    return f


# ------------------------------------------------------------------------------------------------ facts
def rows_of(bundle):
    return json.load(open(os.path.join(donor_dir(bundle), "scene.json")))


def mb(bundle, cls):
    p = os.path.join(donor_dir(bundle), cls + ".json")
    return json.load(open(p)) if os.path.exists(p) else []


def row_m(r):
    from .common import q2m
    return q2m(r["rot"]) * np.array(r["scale"]), np.array(r["pos"], np.float64)


def mb_world(bundle, cls, go_name=None):
    rows = {r["go"]: r for r in rows_of(bundle)}
    out = []
    for d in mb(bundle, cls):
        if go_name and d["_go_name"] != go_name:
            continue
        d["_M"], d["_t"] = row_m(rows[d["_go"]])
        out.append(d)
    return out


def wpt(d, p):
    return d["_M"] @ np.array([p["x"], p["y"], p["z"]], np.float64) + d["_t"]


def facts(bundle):
    from .common import left_of
    out = donor_dir(bundle)
    rows = rows_of(bundle)
    raw = json.load(open(os.path.join(out, "assets.json")))
    pm = mb(bundle, "MGIProviderManager")
    trackname = pm[0].get("m_trackname") if pm else None
    cl = {d["_go_name"]: np.array([wpt(d, p) for p in d["m_p"]]) for d in mb_world(bundle, "MGICenterline")}
    cl = {k: v[:len(v) // 2 * 2] for k, v in cl.items()}          # zig-zags: pairs (some stock lines end with a lone point)
    C = cl.get("Centerline")
    M = (C[0::2] + C[1::2]) / 2
    lap = float(np.linalg.norm(np.diff(np.vstack([M, M[:1]])[:, [0, 2]], axis=0), axis=1).sum())
    area = 0.5 * np.sum(M[:, 0] * np.roll(M[:, 2], -1) - np.roll(M[:, 0], -1) * M[:, 2])
    # zig-zag order: is the first point of each pair left of travel?
    t = np.roll(M, -1, 0) - M
    t[:, 1] = 0
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    first_left = float(np.median(np.einsum("ij,ij->i", C[0::2][:len(M)] - M, left_of(t)))) > 0
    width = float(np.median(np.linalg.norm((C[0::2] - C[1::2])[:, [0, 2]], axis=1)))
    # banking (deg) from the pair heights
    bank = np.degrees(np.arctan2(np.abs(C[0::2, 1] - C[1::2, 1]), np.maximum(np.linalg.norm((C[0::2] - C[1::2])[:, [0, 2]], axis=1), 1)))
    pitfacts = {}
    P = cl.get("PitLine1")
    if P is not None:
        PM = (P[0::2] + P[1::2]) / 2
        tp = np.gradient(PM, axis=0)
        tp[:, 1] = 0
        tp /= np.maximum(np.linalg.norm(tp, axis=1, keepdims=True), 1e-9)
        pit_first_left = float(np.median(np.einsum("ij,ij->i", P[0::2] - PM, left_of(tp)))) > 0
        st = mb_world(bundle, "MGIPitStalls")
        prefs, lats, banner = [], [], None
        if st:
            st = st[0]
            byg = {r["go"]: r for r in rows}
            for e in st["m_l"]:
                prefs.append(e["preference_order"])
                p = wpt(st, e["position"])
                i = int(np.argmin(np.linalg.norm((PM - p)[:, [0, 2]], axis=1)))
                lats.append(float(np.dot(p - PM[i], left_of(tp[i]))))
            # banner frame of a median stall (along travel, to the lane side, up): the builder copies it
            pts = []
            for e in st["m_l"]:
                bid = e["pitwall_banner"]["m_PathID"]
                if bid in byg and e["preference_order"] != 1000000:
                    p = wpt(st, e["position"])
                    i = int(np.argmin(np.linalg.norm((PM - p)[:, [0, 2]], axis=1)))
                    T, L = tp[i], left_of(tp[i])
                    side = 1.0 if np.dot(p - PM[i], L) > 0 else -1.0
                    b = np.array(byg[bid]["pos"])
                    from .common import q2m
                    R = q2m(byg[bid]["rot"])
                    pts.append((np.dot(b - p, T), np.dot(b - p, L) * side, (b - p)[1], float(np.dot(R[:, 2], T)), float(np.dot(R[:, 0], L) * side)))
            if pts:
                banner = [float(np.median([q[k] for q in pts])) for k in range(5)]
        pitfacts = dict(pit_first_left=pit_first_left, stall_prefs=sorted(prefs), stalls=len([p for p in prefs if p != 1000000]),
                        pace_stall=1000000 in prefs, pit_side="left" if lats and np.median(lats) > 0 else "right",
                        stall_lat=float(np.median(np.abs(lats))) if lats else None, banner=banner,
                        pit_len=float(np.linalg.norm(np.diff(PM[:, [0, 2]], axis=0), axis=1).sum()))
    ghosts = {}
    for g in mb_world(bundle, "MGIGhostData"):
        ghosts[{0: "Cup", 1: "Xfinity", 2: "Truck"}.get(g["m_league"], str(g["m_league"]))] = round(float(g["m_laptime"]), 3)
    cup = ghosts.get("Cup") or (min(ghosts.values()) if ghosts else None)
    avg = lap / cup / 0.44704 if cup else None
    names = {r["name"] for r in rows}
    root_counts = collections.Counter(r["path"].split("/")[0] for r in rows)
    root = root_counts.most_common(1)[0][0]
    noncvx = [r for r in rows if r["collider"] and not r["collider"]["convex"]]
    kw_ok = {k: raw["kwsets"].get(v, 0) > 0 for k, v in KW.items()}
    kw_map = kw_fallbacks(kw_ok)
    pmn = set(raw["physic_materials"].values())
    scene_name = next((os.path.splitext(os.path.basename(c))[0] for c in raw["container"] if c.endswith(".unity")), None)
    length_mi = lap / 1609.344
    if bundle in ROAD:
        kind = "road"
    elif bundle in SUPERSPEEDWAY:
        kind = "superspeedway"
    elif length_mi < 0.95:
        kind = "short"
    elif length_mi < 1.9:
        kind = "oval"
    else:
        kind = "speedway"
    trig = sorted(n for n in names if n in ("WallEntry1", "WallExit1"))
    f = dict(bundle=bundle, id=RESOURCE_ID.get(bundle), display=DISPLAY.get(bundle, bundle.replace("_", " ").title()), kind=kind,
             dirt=bundle in DIRT, concrete=bundle in CONCRETE, scene=scene_name, root=root, trackname=trackname,
             lap_m=round(lap, 1), length_mi=round(length_mi, 3), clockwise=bool(area < 0), centre_first_left=first_left,
             width_m=round(width, 1), bank_max_deg=round(float(np.percentile(bank, 98)), 1),
             elevation_m=round(float(np.ptp(M[:, 1])), 1), y_range=[round(float(M[:, 1].min()), 1), round(float(M[:, 1].max()), 1)],
             ghosts=ghosts, avg_mph=round(avg, 1) if avg else None, has_tvcams="MGITVCams" in names, has_flag="FlagOffset" in names,
             triggers=trig, noncvx_colliders=len(noncvx), physic_materials=sorted(pmn), kw_templates=kw_ok, kw_map=kw_map,
             time_of_day=bool(mb(bundle, "TimeOfDayToggle")), stamp=stamp(bundle), **pitfacts)
    problems = []
    if kw_map is None:
        problems.append("missing Standard material variants: " + ", ".join(k for k, v in kw_ok.items() if not v))
    if trig != ["WallEntry1", "WallExit1"]:
        problems.append("pit wall triggers WallEntry1 / WallExit1 not found")
    if not pitfacts.get("stalls"):
        problems.append("no pit stalls")
    if not ghosts or set(ghosts) - {"Cup", "Xfinity", "Truck"}:
        problems.append(f"ghost leagues {sorted(ghosts)}")
    if len(noncvx) < 4:
        problems.append(f"only {len(noncvx)} mesh colliders")
    if not f["has_tvcams"] or not f["has_flag"]:
        problems.append("no MGITVCams / FlagOffset")
    f["problems"] = problems
    f["buildable"] = not problems and not f["dirt"]
    json.dump(f, open(os.path.join(out, "facts.json"), "w"), indent=1)
    return f


def kw_fallbacks(ok):
    """Material kind -> the kind whose compiled variant the builder uses on this donor (None: not buildable). A missing detail variant
    loses the live grain (opaque); cut-outs fall back to the cut-out-with-detail variant (no detail map = x1) and the other way round."""
    if not (ok["opaque"] and ok["blend"] and (ok["cutout"] or ok["cutout_detail"])):
        return None
    m = {k: k for k in ok if ok[k]}
    m.setdefault("detail", "opaque")
    m.setdefault("cutout", "cutout_detail")
    m.setdefault("cutout_detail", "cutout")
    return m


def catalog_path():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "h5_tracks.json")


def write_catalog():
    """Catalog = the facts read on this PC, plus the shipped catalog's entry for every track not read here yet (a studio copied to
    another PC re-reads a base only when it builds on it)."""
    old = {}
    try:
        old = {t["bundle"]: t for t in json.load(open(catalog_path(), encoding="utf-8"))["tracks"]}
    except (OSError, ValueError, KeyError):
        pass
    tracks = []
    for b in STOCK:
        p = os.path.join(donor_dir(b), "facts.json")
        if os.path.exists(p):
            tracks.append(json.load(open(p, encoding="utf-8")))
        elif b in old:
            tracks.append(old[b])
    json.dump({"made": time.strftime("%Y-%m-%d %H:%M"), "tracks": tracks}, open(catalog_path(), "w", encoding="utf-8"), indent=1)
    return tracks


def _one(b):
    try:
        f = extract(b)
        return b, f["buildable"], f["problems"]
    except Exception as e:
        import traceback
        return b, False, [f"{type(e).__name__}: {e}", traceback.format_exc()[-800:]]


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    todo = argv or [b for b in STOCK if b not in DIRT]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("H5TS_WORKERS", "3"))) as ex:
        for b, ok, probs in ex.map(_one, todo):
            print(b, "OK" if ok else "NOT buildable", probs, flush=True)
    tr = write_catalog()
    print("catalog:", len(tr), "tracks ->", catalog_path())


if __name__ == "__main__":
    main(sys.argv[1:])
