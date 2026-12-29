"""Assetto Corsa track -> v2 scene (Track Studio 2, 2026-12-04).

What is kept that the v1 importer flattened (map 01 section 12.1):
- the kn5 node tree: every transform node becomes a group node with its LOCAL transform; meshes stay in local space, so
  identical meshes are stored once (content store) and instanced;
- LOD ranges (lod = [lodIn, lodOut]) apart from visibility: in_game = renderable and visible and active; the exporter applies
  the v1 rule (lodIn <= 0) unless told otherwise, so builds match v1;
- skinned meshes (bind pose, tags.skinned: v1 dropped them);
- every texture slot at the kn5's full size and format (dds / png bytes as embedded), every material property (+ the v2..v4
  vectors), the blend / alpha-test flags, depth mode;
- tangents; the models.ini POSITION / ROTATION of each listed model, applied to that file's group (placement(): AC does place
  models this way; up to 1.0.4 they were tags only) and kept in its tags; a model listed several times is read once per place.
Track data (stalls, grid, S/F, AI line, pit lane, TV cameras, kind / length / speeds) comes from the v1 code unchanged, so it
matches the v1 import exactly.
"""
import configparser
import os
import re

import numpy as np

from ... import aclayers as AL
from ...core import scene as S
from ...core import tsm
from ...legacy import ac_importer_v1 as V1
from ...legacy import project_v1 as P1
from .. import convert_v1
from . import crowd
from . import kn5 as KN5

SLOT = {"txDiffuse": "diffuse", "txNormal": "normal", "txDetail": "detail", "txMask": "mask", "txMaps": "maps"}
SURFACE_NAME = re.compile(r"^\d+([A-Za-z][A-Za-z_\-]*?)(?:[\d._\s]|$)")    # AC's physics mesh naming: 1ROAD_03, 12GRASS, 1WALL.001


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


def placement(mi):
    """models.ini POSITION / ROTATION of one [MODEL_n] -> 4x4 in the kn5 convention (world = local @ M), None when it is zero.

    AC does place models this way. Measured 2026-12-23 on Kunos's own start-light gantries (100.kn5: modelled at the origin, listed at
    e.g. POSITION=270.3,-15.15,-45.8 ROTATION=213,0,0): on Barcelona, Highlands, Nordschleife, Nurburgring and Black Cat County the
    position is 1 - 4 m from the racing line and 3.5 - 5.4 m above it, and the bar stands across the track (within 2 degrees) only
    with heading turning x' = x cos h - z sin h, z' = x sin h + z cos h. Until 1.0.4 the studio left these values out (a wrong
    conclusion from one mod's parked physics file), so placed models sat at the world origin. Pitch and roll (2nd, 3rd value; never
    more than 0.2 degrees in the tracks at hand) are taken the DirectX way: roll about Z, then pitch about X, then heading about Y.
    Roll is backed by one mod (vrc_mexico, 2026-12-23): it lists seven tyre walls here that it also ships baked into
    vrc_mexico_nascar.kn5, and this function gives the baked matrices exactly (rolls 0.1 - 0.4 degrees; the other sign, axis or
    order is off by 0.002 - 0.014). That is the mod author's own second copy, not AC itself; pitch is 0 everywhere: unproven."""
    pos = list(mi.get("position") or []) + [0.0] * 3
    rot = list(mi.get("rotation") or []) + [0.0] * 3
    if not any(abs(x) > 1e-9 for x in pos[:3] + rot[:3]):
        return None
    h, p, r = np.radians(rot[:3])
    ry = np.array([[np.cos(h), 0, -np.sin(h)], [0, 1, 0], [np.sin(h), 0, np.cos(h)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), np.sin(r), 0], [-np.sin(r), np.cos(r), 0], [0, 0, 1]])
    M = np.eye(4)
    M[:3, :3] = ry @ rx @ rz              # column-vector form
    M[:3, 3] = pos[:3]
    return M.T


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


LOOSE = ("DIRT", "GRAVEL", "SAND", "GRASS")          # surfaces a dirt track's racing line can run on


def one_visit(lane, line, stalls, step, near=3.0, tail=60.0):
    """A pit lane recorded on past the pit exit (Joesville: 220 m of pit road, then a whole lap on the racing line): only the stretch
    beside the stalls (or the longest one) away from the line, with `tail` m on the line before and after it. -> points or None"""
    from scipy.spatial import cKDTree
    if len(lane) < 20 or len(line) < 20:
        return None
    d = cKDTree(line[:, [0, 2]]).query(lane[:, [0, 2]])[0]
    off = np.where(d > near)[0]
    if not len(off):
        return None
    runs = [r for r in np.split(off, np.where(np.diff(off) * step > tail)[0] + 1) if d[r].max() > 6.0]
    if not runs:
        return None
    if len(stalls):
        # the pass the pit boxes stand beside: how far each box is from it. The lane can come by a second time on the race track itself, a
        # few metres further from the boxes (Montreal: that one was taken in 1.0.17 - 1.0.20, as its own pit road is long at both ends)
        st = np.asarray(stalls, float)[:, [0, 2]]

        def far(r):
            q, i = cKDTree(lane[r][:, [0, 2]]).query(st)
            return float(np.median(q)) + (10.0 if np.median(d[r][i]) < 2 * near else 0.0)
        r = min(runs, key=far)
    else:
        r = max(runs, key=len)
    k = int(tail / step)
    a, b = max(r[0] - k, 0), min(r[-1] + k + 1, len(lane))
    # only where a lot goes: a slip road along the line for 200 m is part of a normal pit lane
    return lane[a:b] if (len(lane) - (b - a)) * step > 250.0 and (r[-1] - r[0]) * step > 60.0 else None


def pit_lane_ai(d, lbase, sub, log):
    """The pit lane of <layout>/<sub>/pit_lane.ai, also when the fast_lane.ai beside it is empty"""
    from ... import geometry as G
    pa = os.path.join(lbase, sub, "pit_lane.ai")
    if not os.path.exists(pa) or d["pit"].get("lane"):
        return
    q, _ = V1.read_ai(pa)
    if len(q) >= 2:
        qq, _, tl = G.resample(q, 3.0, False)
        d["pit"]["lane"] = np.round(qq, 3).tolist()
        log(f"pit lane: {len(qq)} points, {tl:.0f} m")
        cut = one_visit(qq, np.asarray(d["line"].get("points") or np.zeros((0, 3)), float), [s["p"] for s in d["pit"].get("stalls") or []], 3.0)
        if cut is not None:
            d["pit"]["lane"] = np.round(cut, 3).tolist()
            log(f"pit lane: {(len(qq) - len(cut)) * 3} m of it run on along the racing line past the pit exit: left out")
    else:
        log(f"{sub}/pit_lane.ai holds no line")


def line_from_road(d, scene, collision, refs, log):
    """A track without an AI line gets one along the middle of its road, from the start line round to it (core/roadline.py)"""
    from ...core import roadline
    pv = {k for k in {scene["nodes"][n]["collision"] for n in collision} if k and str(k).upper().startswith(("ROAD", "PIT"))}
    if not any(str(k).upper().startswith("ROAD") for k in pv):
        pv = {k for k in {scene["nodes"][n]["collision"] for n in collision}
              if k and k != "WALL" and not re.match(r"GRASS|SAND|GRAVEL|DIRT|OUT", str(k), re.I)}
    pit = {k for k in pv if str(k).upper().startswith("PIT")}
    pick = lambda ks: [q[i] for nid, (q, i) in collision.items() if scene["nodes"][nid]["collision"] in ks]
    tri = pick(pv)
    grid = d.get("grid") or d["pit"].get("stalls")
    if not tri or not grid:
        return log("no AI line, and no road or start place to work one out from")
    yaw = grid[0]["yaw"]
    sf = d.get("sf")
    via, i = [], 1                                   # the sector gates: a fork's shorter way is often another layout
    while f"AC_TIME_{i}_L" in refs and f"AC_TIME_{i}_R" in refs:
        via.append((refs[f"AC_TIME_{i}_L"][3, :3] + refs[f"AC_TIME_{i}_R"][3, :3]) / 2)
        i += 1
    P = None
    wl = [q[i] for nid, (q, i) in collision.items() if scene["nodes"][nid]["collision"] == "WALL"]
    wl = np.concatenate(wl) if wl else None
    # without the pit road first: it may be the shorter way; and never through a wall, unless no way leads round then
    for t, w_ in [(t, w_) for w_ in ([wl, None] if wl is not None else [None]) for t in ([pick(pv - pit)] if pit and pv - pit else []) + [tri]]:
        try:
            P = roadline.lap(np.concatenate(t), grid[0]["p"], (np.sin(yaw), np.cos(yaw)), (sf["l"], sf["r"]) if sf else None, through=via,
                             length=float(d["info"].get("length_mi") or 0) * 1609.34 or None, walls=w_)
            break
        except roadline.NoLap as e:
            why = e
    if P is None and not d.get("grid") and pv - pit:
        # a drift track without start places: its pit boxes are beside the road (Hunter Park), so the lap starts on the road next to them
        road = np.concatenate(pick(pv - pit))
        st = roadline.beside(road, grid[0]["p"], (np.sin(yaw), np.cos(yaw)))
        for w_ in ([wl, None] if wl is not None else [None]) if st else []:
            try:
                P = roadline.lap(road, *st, length=float(d["info"].get("length_mi") or 0) * 1609.34 or None, walls=w_)
                break
            except roadline.NoLap as e:
                why = e
    if P is None:
        return log(f"no AI line, and none could be worked out from the road: {why}")
    d["line"]["points"] = np.round(P, 3).tolist()
    d["line"]["made"] = "road"
    said = float(d["info"].get("length_mi") or 0) * 1609.34
    if said and abs(len(P) * 3.0 - said) > 0.15 * said:
        log(f"WARN the line made along the road is {len(P) * 3.0 / 1000:.2f} km and the track says it is {said / 1000:.2f} km: part of the "
            "lap may be missing (a road that crosses over itself, or another layout's road, cannot always be told apart). Look at it in "
            "the Racing line step")
    log(f"no AI line in the track: one was made along the middle of the road, {len(P) * 3.0 / 1000:.2f} km (look at it in the Racing line "
        "step)")


def line_is_on(scene, collision, line, skeys, log=print):
    """Concrete / apron pieces of a source surface the racing line runs along become racing surface (V1.racing_keys); so does
    whatever carries the line for a quarter of the lap or more, loose ground too. -> share of the lap on loose ground (a dirt track)."""
    nodes, tris, members = scene["nodes"], {}, {}
    for nid, (p, idx) in collision.items():
        n = nodes[nid]
        if n["collision"] and n["collision"] != "WALL":
            k = (str((n.get("tags") or {}).get("ac_key") or ""), n["collision"])
            tris.setdefault(k, []).append(p[idx])
            members.setdefault(k, []).append(nid)
    if not any(s in ("CONCRETE", "APRON", "KERB") + LOOSE for _, s in tris):
        return 0.0
    keys, on = V1.racing_keys(line, {k: np.concatenate(t) for k, t in tris.items()})
    loose = sum(on.get(k, 0) for k in on if k[1] in LOOSE and k[1] != "GRASS") / max(len(line), 1)
    for k in sorted(keys):
        name, surf = k
        # a dirt track may have a key per lane or turn: all of them are its track, however little of the lap each carries
        if surf in ("KERB",) + LOOSE and (on[k] >= 0.25 * len(line) or loose > 0.25 and surf in LOOSE and surf != "GRASS"):
            for nid in members[k]:
                nodes[nid]["collision"] = "ROAD"
            log(f"surface {name}: the racing line runs on it for {on[k] * 100 // max(len(line), 1)}% of the lap, so it is racing surface "
                f"({len(members[k])} pieces; it would have been {surf.lower()})")
            continue
        if surf not in ("CONCRETE", "APRON") or (skeys.get(name) or {}).get("valid") is False:      # AC itself: not valid track
            continue
        for nid in members[k]:
            nodes[nid]["collision"] = "ROAD"
        log(f"surface {name}: the racing line runs on it for {on[k] * 100 // max(len(line), 1)}% of the lap, so it is racing surface "
            f"({len(members[k])} pieces; it would have been {'concrete run-off' if surf == 'CONCRETE' else 'apron'})")
    return loose


def unnamed_road(scene, loose, collision, line, log=print):
    """AC drives on every mesh whose name starts with a number, also when the rest is no surface of surfaces.ini (aa_dover's road is
    1rroad). Such meshes become racing surface when the racing line runs on them where no named surface is under it."""
    if not loose or len(line) < 3:
        return
    nodes, tris, members = scene["nodes"], {}, {}
    for nid, (p, idx) in collision.items():
        if nodes[nid]["collision"] not in (None, "", "WALL"):
            tris.setdefault("", []).append(p[idx])
    for nid, (key, p, idx) in loose.items():
        tris.setdefault(key, []).append(p[idx])
        members.setdefault(key, []).append(nid)
    keys, on = V1.racing_keys(line, {k: np.concatenate(t) for k, t in tris.items()})
    for k in sorted(keys - {""}):
        for nid in members[k]:
            nodes[nid]["collision"] = "ROAD"
            collision[nid] = loose[nid][1:]
        log(f"surface {k}: no surface of that name in surfaces.ini, but the racing line runs on it for "
            f"{on[k] * 100 // max(len(line), 1)}% of the lap, so it is racing surface ({len(members[k])} pieces)")


def off_road_m(points, tris):
    """(longest stretch, all) in m of a closed 3 m line with no drivable surface within 1.5 m of its height. tris: (n, 3, 3)"""
    from ... import geometry as G
    P = np.asarray(points, np.float64)
    if len(P) < 3 or not len(tris):
        return 0.0, 0.0
    h = np.abs(G.SurfaceGrid(tris).heights(P) - P[:, 1])
    off = ~(h < 1.5)                                        # nan = nothing there
    if off.all():
        return 3.0 * len(P), 3.0 * len(P)
    o = np.roll(off, -int(np.argmin(off)))                  # start on the road
    run = best = 0
    for x in o:
        run = run + 1 if x else 0
        best = max(best, run)
    return 3.0 * best, 3.0 * float(off.sum())


def sound_line(ai_dir, tris, log=print):
    """The AI line file to take: fast_lane.ai, unless it leaves the road for 30 m or more and another line in the same folder (an older
    copy beside it) stays on it. monaco_2019_CHQ's edited line crossed a grandstand for 170 m; every AI car left the track there."""
    from ... import geometry as G
    first = os.path.join(ai_dir, "fast_lane.ai")
    p, _ = V1.read_ai(first)
    if len(p) < 3 or not np.isfinite(p).all():
        return first
    P0, _, len0 = G.resample(p, 3.0, True)
    bad = off_road_m(P0, tris)[0]
    if bad < 30.0:
        return first
    best = None
    for f in sorted(os.listdir(ai_dir)):
        if f.lower() == "fast_lane.ai" or not re.match(r"fast_lane.*\.(ai|bak|old|ai_.*)$", f, re.I):
            continue
        q, _ = V1.read_ai(os.path.join(ai_dir, f))
        if len(q) < 100 or not np.isfinite(q).all() or np.linalg.norm(q[-1] - q[0]) > 50.0:
            continue
        Q, _, ln = G.resample(q, 3.0, True)
        if not 0.8 < ln / len0 < 1.25:
            continue
        # the same way round
        j = np.linalg.norm(P0[:, None, [0, 2]] - Q[None, ::20, [0, 2]], axis=2).argmin(0)
        way = ((np.roll(P0, -1, 0) - P0)[j] * (np.roll(Q, -1, 0) - Q)[::20]).sum(1)
        far = off_road_m(Q, tris)[0]
        if np.median(way) > 0 and far < 10.0 and (best is None or far < best[0]):
            best = (far, f)
    if best:
        log(f"  the track's fast_lane.ai leaves the road for {bad:.0f} m in one place: {best[1]}, from the same folder, is taken instead")
        return os.path.join(ai_dir, best[1])
    log(f"  WARNING: the track's AI line leaves the road for {bad:.0f} m in one place, and no other line comes with the track: move it onto "
        "the road (Racing line step), or the AI drives off there")
    return first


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
    # AC's spectators stand on hidden meshes that data/camera_facing.ini names (crowd.py)
    crowd_ini = os.path.join(folder, layout, "data", "camera_facing.ini") if layout else os.path.join(folder, "data", "camera_facing.ini")
    if not os.path.isfile(crowd_ini):
        crowd_ini = os.path.join(folder, "data", "camera_facing.ini")
    stands = {e["surface"].lower(): [] for e in crowd.read_ini(crowd_ini)}

    def physics_of(nm, file, renderable):   # the v1 rule, verbatim
        m = SURFACE_NAME.match(nm)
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
           "physics_only": 0, "lod_far": 0, "missing_files": [], "positioned_files": [], "repeated_files": [], "named_ground": 0}
    tex_seen = {}
    collision = {}           # node id -> (world pos, idx) for finish_common
    loose = {}               # node id -> (name, world pos, idx): numbered meshes no surface key fits (unnamed_road)
    used_ids = set()
    mesh_refs = set()
    times = {}               # file -> how often models.ini has listed it so far (a tyre wall placed ten times: vrc_mexico)
    many = {f.lower() for f, _ in files if sum(1 for g, _ in files if g.lower() == f.lower()) > 1}
    read_again = {}
    placed_at = set()        # (file, position, rotation) read so far

    for f, mi in files:
        path = os.path.join(folder, f)
        if not os.path.exists(path):
            log(f"missing {f}, skipped")
            rep["missing_files"].append(f)
            continue
        if not os.path.isfile(path):
            log(f"{f} is a folder, not a model file (an unpacked copy?): skipped")
            continue
        spot = (f.lower(),) + tuple(round(float(x), 4) for kk in ("position", "rotation") for x in (list(mi.get(kk) or []) + [0.0] * 3)[:3])
        if spot in placed_at:
            # the same model at the same place once more (ks_highlands layout_drift lists its positions file 9.kn5 twice): a
            # second copy would only double every mesh and collision triangle on top of the first
            log(f"{f} is listed again at the same place: read once")
            rep["repeated_files"].append(f)
            continue
        placed_at.add(spot)
        inst = times.get(f.lower(), 0)
        times[f.lower()] = inst + 1
        log(f"reading {f} ..." if not inst else f"{f} again (copy {inst + 1})")
        try:
            k = read_again.get(f.lower()) or KN5.read(path, with_texture_data=True)
            if f.lower() in many:
                read_again[f.lower()] = k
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
        raw = {t["name"]: t.get("data") for t in k["textures"]}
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
                                            **({"sheet": AL.sheet_mean(raw, mat)} if AL.is_sheet(raw, mat) else {}),       # mean of the variation picture; the 3D view draws it as the build does
                                            "tex_names": {s: v[1] for s, v in mat["textures"].items()},
                                            "v1_key": f"{os.path.splitext(f)[0]}::{mat['name']}"}))
            mat_ids.append(mid)
        rep["materials"] += len(mat_ids)
        stem = os.path.splitext(os.path.basename(f))[0]
        root = k["root"]
        fid = S.stable_id("kn5", f) if not inst else S.stable_id("kn5", f, "copy", inst)
        group_of.setdefault(f, fid)
        place = placement(mi)
        if place is not None:
            rep["positioned_files"].append({"file": f, "position": mi.get("position"), "rotation": mi.get("rotation")})
            log(f"  models.ini places {f} at {mi.get('position')} rotation {mi.get('rotation')}")
        w0 = root["matrix"].astype(np.float64) if root["type"] == 1 else np.eye(4)
        if place is not None:
            w0 = w0 @ place
        rt, rr, rs = S.decompose(w0.T)
        B.add(S.node(fid, stem if not inst else f"{stem} ({inst + 1})", kind="group", category=convert_v1.categorize(stem), t=rt, r=rr, s=rs,
                     src={"kind": "kn5", "ref": f}, tags={"models_ini": mi} if mi else {}))
        rep["groups"] += 1
        occ = {}

        def nid_for(path_names):
            key = "/".join(path_names)
            n = occ.get(key, 0)
            occ[key] = n + 1
            i = S.stable_id("kn5node", f, key, n) if not inst else S.stable_id("kn5node", f, key, n, "copy", inst)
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
            if nm.lower() in stands:
                stands[nm.lower()].append((np.c_[v["pos"].astype(np.float64), np.ones(len(v))] @ world_rm)[:, :3][n["idx"].reshape(-1, 3).astype(np.int64)])
            tan = np.c_[v["tan"].astype(np.float32), np.ones(len(v), np.float32)]
            mesh = tsm.Mesh(v["pos"].astype(np.float32), n["idx"].astype(np.uint32), nrm=v["nrm"].astype(np.float32),
                            uv0=v["uv"].astype(np.float32), tan=tan)
            ref = store.put_mesh(mesh)
            mesh_refs.add(ref)
            renderable = bool(n.get("renderable", 1)) and bool(n.get("visible", 1))
            phys, akey = physics_of(nm, f, renderable)
            sm = SURFACE_NAME.match(nm)
            if (phys and phys != "WALL") or (not phys and sm and V1.map_surface(sm.group(1), {}) != "WALL"):
                rep["named_ground"] += 1        # ground by AC's naming, also where its surface key could not be read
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
            elif sm and n["type"] == 2:
                p = np.c_[v["pos"].astype(np.float64), np.ones(len(v))] @ world_rm
                loose[mid_] = (sm.group(1).upper(), p[:, :3], n["idx"].reshape(-1, 3).astype(np.int64))

        if root["type"] == 1:
            for c in root["children"]:
                walk(c, fid, w0, [root["name"]])
        else:
            walk(root, fid, w0, [])

    if rep["missing_files"]:
        # a folder that is only part of a track (vrc_mexico here: 13 of its 14 listed model files gone) must say so, not
        # import a handful of tyre walls and fail later with a riddle. Only when nothing left is even named as ground: a track
        # with an optional file missing whose surface keys could not be read (no collision on its 1TARMAC meshes) is a whole
        # track with a surfaces problem, and "install the whole track" would send its user the wrong way
        drivable = any(n.get("collision") and n["collision"] != "WALL" for n in B.scene["nodes"].values())
        if not drivable and not rep["named_ground"]:
            miss = rep["missing_files"]
            raise RuntimeError(f"this track folder is not complete: {len(miss)} of the {len(files)} model files its "
                               f"{'models_' + layout + '.ini' if layout else 'models.ini'} lists are missing "
                               f"({', '.join(miss[:4])}{', ...' if len(miss) > 4 else ''}) and nothing drivable is left. "
                               "Install the whole track in Assetto Corsa, then import it again.")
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
    if layout and not os.path.isdir(lbase) and os.path.isdir(os.path.join(folder, "ai")):
        # the main layout listed by name only (Long Beach 2024: ui/<name>, no folder of its own): its AI line is the track folder's
        lbase = folder
        log(f"layout {layout} has no folder of its own: AI line and cameras from the track's main folder")
    for sub in ("ai", "offline_ai"):
        fa = os.path.join(lbase, sub, "fast_lane.ai")
        if os.path.exists(fa):
            tri = [q[i] for nid, (q, i) in collision.items() if B.scene["nodes"][nid]["collision"] not in (None, "", "WALL")] \
                + [q[i] for _, q, i in loose.values()]
            src = sound_line(os.path.dirname(fa), np.concatenate(tri) if tri else np.zeros((0, 3, 3)), log)
            p, ex = V1.read_ai(src)
            if len(p) < 3:
                log(f"{sub}/fast_lane.ai holds no line ({len(p)} points): the track has no AI line to take")
                pit_lane_ai(d, lbase, sub, log)
                continue
            pts, extra, total = G.resample(p, 3.0, True, {"speed": ex[:, 0], "left": ex[:, 5], "right": ex[:, 6]} if ex is not None else None)
            d["line"]["points"] = np.round(pts, 3).tolist()
            gap = float(np.linalg.norm(p[-1] - p[0]))
            if gap > max(50.0, 20.0 * float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)))):
                turn = G.closing_turn(p)
                if turn > 45.0:
                    # a drag strip, hill climb or rally stage: the line was closed with a straight chord that doubles back to
                    # its start (rule X-09)
                    d["line"]["open_gap"] = round(gap, 1)
                    log(f"the AI line does not close: its ends are {gap:.0f} m apart (a point-to-point track)")
                else:
                    # a lap recorded with a hole: the straight piece that closes it carries on the way the line runs (as 1.0.4
                    # took it), so it stays a circuit; the checks say where the line is off the road
                    log(f"the AI line has a {gap:.0f} m hole between its end and its start: closed with a straight piece "
                        f"(the line turns {turn:.0f} deg there)")
            if ex is not None:
                for kk in ("speed", "left", "right"):
                    d["line"][kk] = np.round(extra[kk], 3).tolist()
            log(f"AI line {sub}/fast_lane.ai: {len(pts)} points, {total:.0f} m")
            pit_lane_ai(d, lbase, sub, log)
            break
    if not d["line"]["points"]:
        line_from_road(d, B.scene, collision, refs, log)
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
    if rep["csp"].get("trees"):
        from . import csptrees
        cfg_dir = os.path.dirname(rep["csp"]["config"])
        rep["csp_trees"] = csptrees.add(B, store, folder, d["line"].get("points") or [], rep["csp"].pop("trees"),
                                        [cfg_dir, os.path.join(folder, "extension"), folder], log=log)
    if stands:
        rep["crowd"] = crowd.add(B, store, crowd_ini, stands, d["line"].get("points") or [], crowd.ac_root(folder, ac_dir), folder, log=log)
    unnamed_road(B.scene, loose, collision, d["line"].get("points") or [], log)
    loose_share = line_is_on(B.scene, collision, d["line"].get("points") or [], skeys, log)
    if loose_share > 0.25:
        d["info"]["surface"] = "dirt"
        log(f"dirt track: {loose_share * 100:.0f}% of the racing line runs on loose ground. It races with Heat 5's dirt physics (Track details > "
            "Racing surface)")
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
