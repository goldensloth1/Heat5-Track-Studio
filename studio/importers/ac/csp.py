"""Custom Shaders Patch (CSP) track config -> the imported scene (2026-12-22, user: "make sure all csp things for the tracks can work
and be converted").

Where the config comes from (CSP's own order): the track's extension/ext_config.ini, else CSP's config for the track in
<AC>/extension/config/tracks/<track>.ini. INCLUDE = a, b / [INCLUDE: file] are followed (track extension folder first, then CSP's
config folders). "[NAME_...]" sections and "KEY_..." keys are numbered the way CSP does.

Applied to the scene (what a daytime Heat 5 track can show):
- SHADER_REPLACEMENT / SHADER: SHADER (the studio's material code reads AC shader names), PROP_n, RESOURCE_n + RESOURCE_FILE_n
  (a texture from the extension folder) / RESOURCE_TEXTURE_n (a texture of the track), IS_TRANSPARENT, ALPHA_TEST, BLEND_MODE,
  CULL_MODE.
- MATERIAL_ADJUSTMENT / MATERIAL without a CONDITION: KEY_n / VALUE_n (material values; tx* keys = texture files). With MESHES the
  change is limited to those meshes (their material is copied, like CSP does).
- MODEL_REPLACEMENT: HIDE (those meshes are left out of the game), FILE + INSERT / INSERT_AFTER (an extra kn5 is imported and
  placed there).
- TREES: the 3D trees of its lists are placed (csptrees.py), unless the section is switched off (ACTIVE = 0).
- GRASS_FX GRASS_MATERIALS: marked as grass (tags.csp_grass).
Kept on the materials for later (tags.csp_conditional): changes that only happen under a CONDITION (night lights, blinking).
Reported, not converted (Heat 5 has no way to show them): lights, rain, 3D grass, wind, sky/fog, animations, scriptable displays,
sounds, smoke, VAO patches (Heat 5's Standard shader has no vertex AO), templates (@ / MIXIN).
"""
import os
import re

import numpy as np

KNOWN_SKIP = {
    "LIGHT": "night lights", "LIGHT_SERIES": "night lights", "LIGHTING": "CSP lighting values", "LIGHT_POLLUTION": "night sky glow",
    "BOUNCED_LIGHT": "CSP bounced light", "DISTANT_GLOW": "night glow", "EXTRA_FX_EMISSIVE": "glow effect",
    "RAIN_FX": "rain", "GRASS_FX_ADJUSTMENT": "3D grass", "GRASS_FX_CONFIGURATION": "3D grass", "GRASS_FX_TEXTURE_GROUP": "3D grass",
    "GRASS": "3D grass", "WIND": "wind", "SOL": "Sol sky", "ANIMATED": "animations (helicopters, flags…)",
    "CONDITION": "conditions (used by the entries above)", "EVENT": "sound events", "SOUNDBANK": "sounds", "SMOKE": "smoke",
    "SCRIPTABLE_DISPLAY": "script displays", "SPECTATORS": "animated crowd", "TRACK": "CSP track points", "ABOUT": "config info",
    "BASIC": "config flags", "DEFAULTS": "template defaults", "MIXIN": "templates", "TEMPLATE": "templates", "FUNCTION": "templates",
    "USE": "templates", "INCLUDE": "includes (read)", "CUSTOMEMISSIVE": "night signs / windows glow", "MATERIAL_ROOMWINDOWS": "night windows",
    "MATERIAL_WATER": "CSP water shader", "MATERIAL_DIGITALSCREEN": "screens", "SOL2": "Sol sky", "EXTRA_FX": "CSP screen effects",
    "PARTICLES_FX": "particles", "SURFACE": "CSP surface effects", "MOUNTAINS": "CSP background mountains",
    "DISPLAY": "screens", "PURE": "Pure sky", "WEATHER_FX": "weather", "MATERIAL_DISTANTGEOMETRY": "far-away LOD tweak",
    "MATERIAL_DISTANTEMISSIVE": "night glow", "LOCAL_CUBEMAP": "reflections", "HEATING_SURFACES": "track temperature",
    "ALTER_NORMALS": "normals tweak (lighting only)", "SMOOTH_NORMALS": "normals tweak (lighting only)",
    "MODIFIED BY BLM LIGHTS": "config info",
}
QUIET = {"includes (read)", "templates", "template defaults", "config info", "config flags", "conditions (used by the entries above)"}
APPLY = ("SHADER_REPLACEMENT", "SHADER", "MATERIAL_ADJUSTMENT", "MATERIAL", "MODEL_REPLACEMENT", "GRASS_FX", "TREES", "INCLUDE")


# ------------------------------------------------------------------------------------------------ config files
def ac_root_of(track_folder, ac_tracks_dir=None):
    """<AC> folder (the one with extension\\config): from the track's own path, else the found AC tracks folder."""
    for p in (track_folder, ac_tracks_dir):
        if not p:
            continue
        p = os.path.abspath(p)
        for _ in range(5):
            if os.path.isdir(os.path.join(p, "extension", "config")) and (os.path.isfile(os.path.join(p, "acs.exe"))
                                                                         or os.path.isdir(os.path.join(p, "content", "tracks"))):
                return p
            p = os.path.dirname(p)
    return None


def find_config(track_folder, layout=None, ac_root=None):
    own = os.path.join(track_folder, "extension", "ext_config.ini")
    if os.path.isfile(own):
        return own
    if ac_root:
        tid = os.path.basename(os.path.abspath(track_folder).rstrip("\\/"))
        for name in ([f"{tid}__{layout}.ini", f"{tid}_{layout}.ini"] if layout else []) + [f"{tid}.ini"]:
            for sub in ("tracks", os.path.join("tracks", "loaded")):
                p = os.path.join(ac_root, "extension", "config", sub, name)
                if os.path.isfile(p):
                    return p
    return None


def _search_dirs(track_folder, cfg_path, ac_root):
    d = [os.path.dirname(cfg_path), os.path.join(track_folder, "extension")]
    if ac_root:
        c = os.path.join(ac_root, "extension", "config")
        d += [os.path.join(c, "tracks"), os.path.join(c, "tracks", "common"), os.path.join(c, "common"), c]
    return d


def parse(cfg_path, track_folder, ac_root=None, notes=None):
    """-> [(SECTION NAME, {KEY: value})] in file order, includes spliced in where they are named (CSP reads them first)."""
    notes = notes if notes is not None else []
    dirs = _search_dirs(track_folder, cfg_path, ac_root)
    seen = set()
    out = []
    counters = {}

    def find(inc):
        inc = inc.strip().strip('"').replace("\\", "/")
        for d in dirs:
            p = os.path.join(d, inc)
            if os.path.isfile(p):
                return p
        notes.append(f"include not found: {inc}")
        return None

    def read(path):
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            return
        seen.add(key)
        sec, cur = None, None
        sub = {}
        try:
            lines = open(path, encoding="utf-8-sig", errors="replace").read().splitlines()
        except OSError as e:
            notes.append(f"can't read {path}: {e}")
            return
        for raw in lines:
            line = re.split(r"\s;|^;|\s//|^//", raw, maxsplit=1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                head = line[1:-1].strip()
                if head.upper().startswith("INCLUDE:"):
                    p = find(head.split(":", 1)[1])
                    if p:
                        read(p)
                    sec, cur = None, None
                    continue
                if head.endswith("_..."):
                    stem = head[:-4]
                    counters[stem] = counters.get(stem, -1) + 1
                    head = f"{stem}_{counters[stem]}"
                sec, cur = head, {}
                sub = {}
                out.append((sec, cur))
                continue
            if cur is None or "=" not in line:
                continue
            k, v = [x.strip() for x in line.split("=", 1)]
            ku = k.upper()
            if ku.endswith("_..."):                       # KEY_... / VALUE_...: the n-th of that key in this section
                stem = ku[:-4]
                sub[stem] = sub.get(stem, -1) + 1
                ku = f"{stem}_{sub[stem]}"
            if sec.upper() == "INCLUDE" and ku == "INCLUDE" or ku == "INCLUDE" and sec.upper().startswith("INCLUDE"):
                for inc in v.split(","):
                    p = find(inc) if inc.strip() else None
                    if p:
                        read(p)
                continue
            cur[ku] = v
    read(cfg_path)
    return out


def kind_of(section):
    s = section.upper()
    s = re.sub(r"_\d+$", "", s)
    if s.startswith("MATERIAL_ADJUSTMENT"):
        return "MATERIAL_ADJUSTMENT"
    if s.startswith("SHADER_REPLACEMENT"):
        return "SHADER_REPLACEMENT"
    if s.startswith("MODEL_REPLACEMENT"):
        return "MODEL_REPLACEMENT"
    for k in sorted(KNOWN_SKIP, key=len, reverse=True):
        if s == k or s.startswith(k + "_") or s.startswith(k + ":"):
            return k
    return s.split(":")[0]


# ------------------------------------------------------------------------------------------------ helpers
def _list(v):
    return [x.strip() for x in str(v or "").split(",") if x.strip()]


def _matcher(names):
    """CSP name lists: '?' (and '*') = any run of characters; 'shader:X' = materials with that shader; {…} queries are not read."""
    pats, shaders, skipped = [], [], []
    for n in names:
        if n.startswith("{"):
            skipped.append(n)
        elif n.lower().startswith("shader:"):
            shaders.append(re.compile("^" + re.escape(n[7:].strip()).replace(r"\?", ".*").replace(r"\*", ".*") + "$", re.I))
        else:
            pats.append(re.compile("^" + re.escape(n).replace(r"\?", ".*").replace(r"\*", ".*") + "$", re.I))
    return pats, shaders, skipped


def _nums(v):
    out = []
    for x in str(v).split(","):
        try:
            out.append(float(x))
        except ValueError:
            return None
    return out


def _value(key, v):
    """A material value as (scalar, vector): colours given as 0..255 with a multiplier (CSP: 'r, g, b, mult') become 0..1 x mult."""
    n = _nums(v)
    if n is None or not n:
        return None
    if len(n) == 4 and key.lower().startswith(("ksemissive", "ksambient", "ksdiffuse")) and max(n[:3]) > 1.0:
        n = [c / 255.0 * n[3] for c in n[:3]]
    elif len(n) >= 3 and max(n[:3]) > 1.0 and key.lower().startswith("ksemissive"):
        n = [c / 255.0 for c in n[:3]]
    return (max(n[:3]) if len(n) >= 3 else n[0]), n


def kunos_shader(sh):
    """A shader of AC itself, which the studio's material code reads. CSP-only shaders (st*, *FX*, *_tessellation, …) are not:
    their material keeps its AC shader, and the replacement's textures and values still apply."""
    s = sh.lower()
    return s.startswith(("ksperpixel", "ksmultilayer", "kstree", "ksgrass", "ksbrokenglass")) and "fx" not in s and "tessell" not in s


# ------------------------------------------------------------------------------------------------ apply
def apply(scene, store, track_folder, layout=None, ac_tracks_dir=None, tex_by_name=None, log=print):
    """Apply a track's CSP config to an imported scene (in place). -> report dict (also the import log)."""
    ac_root = ac_root_of(track_folder, ac_tracks_dir)
    cfg = find_config(track_folder, layout, ac_root)
    rep = {"config": cfg, "applied": {}, "conditional": 0, "skipped": {}, "notes": [], "hidden": 0, "inserted": [], "trees": []}
    if not cfg:
        return rep
    secs = parse(cfg, track_folder, ac_root, rep["notes"])
    log(f"CSP config: {cfg} ({len(secs)} sections)")
    mats = scene["materials"]
    nodes = scene["nodes"]
    ext = os.path.join(track_folder, "extension")
    tex_by_name = {k.lower(): v for k, v in (tex_by_name or {}).items()}
    tex_cache = {}

    def tex_file(name):
        name = name.strip().strip('"')
        for d in (ext, os.path.dirname(cfg), track_folder):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                key = os.path.normcase(p)
                if key not in tex_cache:
                    tex_cache[key] = store.put("tex", open(p, "rb").read(), os.path.splitext(p)[1].lower() or ".dds")
                return tex_cache[key]
        r = tex_by_name.get(name.lower())
        if r is None:
            rep["notes"].append(f"texture not found: {name}")
        return r

    def mat_ids(sec):
        names = _list(sec.get("MATERIALS"))
        pats, shs, skipped = _matcher(names)
        for s in skipped:
            rep["notes"].append(f"material query not read: {s}")
        if not names:
            return None
        return [mid for mid, m in mats.items()
                if any(p.match(m.get("name") or "") for p in pats) or any(p.match(m.get("shader") or "") for p in shs)]

    def mesh_nodes(sec):
        names = _list(sec.get("MESHES"))
        if not names:
            return None
        pats, _, _ = _matcher(names)
        return [nid for nid, n in nodes.items() if n["kind"] == "mesh" and any(p.match(n.get("name") or "") for p in pats)]

    def targets(sec, label):
        """-> material ids to change; MESHES-limited changes get their own copy of the material (only those meshes)."""
        mids = mat_ids(sec)
        nids = mesh_nodes(sec)
        if nids is None:
            return mids or []
        out = []
        for nid in nids:
            mid = nodes[nid].get("material")
            if not mid or (mids is not None and mid not in mids):
                continue
            new = f"{mid}~csp{label}"
            if new not in mats:
                m = dict(mats[mid])
                m.update(id=new, props=dict(m.get("props") or {}), tex=dict(m.get("tex") or {}), tags=dict(m.get("tags") or {}))
                m["tags"]["csp_copy_of"] = mid
                mats[new] = m
            nodes[nid]["material"] = new
            out.append(new)
        return sorted(set(out))

    def set_prop(m, key, v):
        val = _value(key, v)
        if val is None:
            return False
        m.setdefault("props", {})[key] = val[0]
        tg = m.setdefault("tags", {})
        tg.setdefault("props_vec", {})[key] = val[1]
        tg.setdefault("csp_set", {}).setdefault("props", {})[key] = val[0]      # the build applies these over the kn5 (visual.py)
        return True

    def set_tex(m, slot, ref):
        if ref is None:
            return False
        m.setdefault("tex", {})[slot] = ref
        m.setdefault("tags", {}).setdefault("csp_set", {}).setdefault("tex", {})[slot] = ref
        short = {"txDiffuse": "diffuse", "txNormal": "normal", "txDetail": "detail", "txMask": "mask", "txMaps": "maps"}.get(slot)
        if short:
            m["tex"][short] = ref
        return True

    def count(kind):
        rep["applied"][kind] = rep["applied"].get(kind, 0) + 1

    for i, (name, sec) in enumerate(secs):
        kind = kind_of(name)
        if sec.get("ACTIVE", "1").strip() in ("0", "false", "False"):
            continue
        if kind in ("SHADER_REPLACEMENT", "SHADER") or name.upper().startswith("SHADER_REPLACEMENT"):
            tg = targets(sec, i)
            for mid in tg:
                m = mats[mid]
                if sec.get("SHADER"):
                    sh = sec["SHADER"].strip()
                    m.setdefault("tags", {})["csp_shader"] = sh
                    if kunos_shader(sh):
                        m["tags"].setdefault("csp_shader_from", m.get("shader"))
                        m["shader"] = sh
                        m["tags"].setdefault("csp_set", {})["shader"] = sh
                for k, v in sec.items():
                    if re.match(r"PROP_\d+$", k):
                        p = _list(v)
                        if p:
                            set_prop(m, p[0], ",".join(p[1:]))
                    elif re.match(r"RESOURCE_\d+$", k):
                        n = k.split("_")[1]
                        f = sec.get(f"RESOURCE_FILE_{n}") or sec.get(f"RESOURCE_TEXTURE_{n}")
                        if f:
                            set_tex(m, v.strip(), tex_file(f))
                if "IS_TRANSPARENT" in sec:
                    m["transparent_csp"] = sec["IS_TRANSPARENT"].strip() == "1"
                if sec.get("ALPHA_TEST", "").strip() == "1":
                    m["blend"] = "cutout"
                bm = sec.get("BLEND_MODE", "").strip().upper()
                if bm:
                    m["blend"] = {"OPAQUE": "opaque", "ALPHA_BLEND": "blend", "ALPHA_TEST": "cutout"}.get(bm, m["blend"])
                if sec.get("CULL_MODE", "").strip().upper() == "NONE":
                    m["two_sided"] = True
            if tg:
                count("shader replacement")
        elif kind in ("MATERIAL_ADJUSTMENT", "MATERIAL"):
            keys = [(sec[k], sec.get("VALUE_" + k.split("_", 1)[1])) for k in sec if re.match(r"KEY_\d+$", k)]
            if sec.get("CONDITION"):
                for mid in (mat_ids(sec) or []) + [nodes[n].get("material") for n in (mesh_nodes(sec) or []) if nodes[n].get("material")]:
                    mats[mid].setdefault("tags", {}).setdefault("csp_conditional", []).append(
                        {"condition": sec["CONDITION"], "set": {k: v for k, v in keys}})
                rep["conditional"] += 1
                continue
            tg = targets(sec, i)
            for mid in tg:
                for k, v in keys:
                    if v is None:
                        continue
                    if k.lower().startswith("tx"):
                        set_tex(mats[mid], k, tex_file(v))
                    else:
                        set_prop(mats[mid], k, v)
            if tg:
                count("material change")
        elif kind == "MODEL_REPLACEMENT":
            # FILE = the track's kn5 this changes; HIDE = its nodes to leave out; INSERT = an extra kn5 put after INSERT_AFTER
            hide = _list(sec.get("HIDE"))
            if hide:
                pats, _, _ = _matcher(hide)
                fil = (sec.get("FILE") or "").strip().lower()
                for nid, n in nodes.items():
                    ref = ((n.get("src") or {}).get("ref") or "").lower()
                    if fil and not ref.startswith(fil) and not os.path.basename(ref.split(":")[0]) == fil:
                        continue
                    if any(p.match(n.get("name") or "") for p in pats):
                        for d in _subtree(nodes, nid):
                            if nodes[d]["kind"] == "mesh" and nodes[d].get("in_game", True):
                                nodes[d]["in_game"] = False
                                nodes[d].setdefault("tags", {})["csp_hidden"] = True
                                rep["hidden"] += 1
                count("model replacement")
        elif kind == "MESH_ADJUSTMENT":
            if sec.get("CONDITION"):
                rep["conditional"] += 1
                continue
            nids = mesh_nodes(sec) or []
            mids = set(mat_ids(sec) or [])
            if mids:
                nids = [n for n in nids if nodes[n].get("material") in mids] if sec.get("MESHES") else \
                    [n for n, x in nodes.items() if x["kind"] == "mesh" and x.get("material") in mids]
            if sec.get("IS_RENDERABLE", "").strip() == "0" or sec.get("IS_VISIBLE", "").strip() == "0" or sec.get("VISIBLE", "").strip() == "0":
                for n in nids:
                    if nodes[n].get("in_game", True):
                        nodes[n]["in_game"] = False
                        nodes[n].setdefault("tags", {})["csp_hidden"] = True
                        rep["hidden"] += 1
                count("mesh adjustment")
        elif kind == "TREES":
            rep["trees"].append(sec)                 # placed once the racing line is known (importer2 -> csptrees.add)
        elif kind == "GRASS_FX":
            pats, _, _ = _matcher(_list(sec.get("GRASS_MATERIALS")))
            for m in mats.values():
                if any(p.match(m.get("name") or "") for p in pats):
                    m.setdefault("tags", {})["csp_grass"] = True
            rep["skipped"]["3D grass"] = rep["skipped"].get("3D grass", 0) + 1
        elif kind in KNOWN_SKIP:
            why = KNOWN_SKIP[kind]
            rep["skipped"][why] = rep["skipped"].get(why, 0) + 1
        elif sec:
            why = f"{kind} (not a CSP section the studio knows)"
            rep["skipped"][why] = rep["skipped"].get(why, 0) + 1
        if any(k.startswith("@") for k in sec) and kind not in KNOWN_SKIP:
            rep["notes"].append(f"[{name}] uses a template (@): only its plain keys were read")
    vao = [f for f in os.listdir(track_folder) if f.lower().endswith(".vao-patch")] if os.path.isdir(track_folder) else []
    if vao:
        rep["skipped"]["VAO patch (vertex shadows; Heat 5's shader has none)"] = len(vao)
    for k, v in rep["applied"].items():
        log(f"  CSP applied: {v} x {k}")
    if rep["hidden"]:
        log(f"  CSP hid {rep['hidden']} meshes (MODEL_REPLACEMENT HIDE)")
    if rep["conditional"]:
        log(f"  CSP kept for later: {rep['conditional']} night / blinking changes (only under a condition; Heat 5 tracks are lit by day)")
    shown = {k: v for k, v in rep["skipped"].items() if k not in QUIET}
    if shown:
        log("  CSP not converted (Heat 5 can't show it): " + ", ".join(f"{k} ({v})" for k, v in sorted(shown.items())))
    for n in sorted(set(rep["notes"]))[:20]:
        log(f"  CSP note: {n}")
    return rep


def _subtree(nodes, nid):
    out, st = [], [nid]
    while st:
        x = st.pop()
        out.append(x)
        st.extend(nodes[x].get("children") or [])
    return out


def extra_models(track_folder, layout=None, ac_tracks_dir=None):
    """MODEL_REPLACEMENT INSERT entries -> [{path, file, after}]: extra kn5 files the import reads too (placed after INSERT_AFTER in FILE)."""
    ac_root = ac_root_of(track_folder, ac_tracks_dir)
    cfg = find_config(track_folder, layout, ac_root)
    if not cfg:
        return []
    out, seen = [], set()
    for name, sec in parse(cfg, track_folder, ac_root):
        if kind_of(name) != "MODEL_REPLACEMENT" or not sec.get("INSERT") or sec.get("ACTIVE", "1").strip() == "0":
            continue
        f = sec["INSERT"].strip().strip('"')
        for d in (os.path.join(track_folder, "extension"), os.path.dirname(cfg), track_folder):
            p = os.path.join(d, f)
            if os.path.isfile(p):
                e = {"path": os.path.abspath(p), "file": (sec.get("FILE") or "").strip(), "after": (sec.get("INSERT_AFTER") or "").strip(),
                     "insert": ""}
                k = (os.path.normcase(e["path"]), e["file"].lower())
                if k not in seen:
                    seen.add(k)
                    out.append(e)
                break
    return out


def place_inserted(scene, inserted, group_of, log=print):
    """Put each inserted kn5's group next to its INSERT_AFTER node (inside FILE's tree), like CSP does."""
    nodes = scene["nodes"]
    for e in inserted:
        gid = group_of.get(e["path"])
        if not gid or gid not in nodes or not e["after"]:
            continue
        fil = e["file"].lower()
        tgt = next((nid for nid, n in nodes.items() if n.get("name") == e["after"] and nid != gid
                    and (not fil or os.path.basename(((n.get("src") or {}).get("ref") or "").split(":")[0]).lower() == fil)), None)
        if tgt is None:
            log(f"  CSP: {os.path.basename(e['path'])} goes after '{e['after']}', which is not in the track: left at the top")
            continue
        parent = nodes[tgt]["parent"]
        if nodes[gid]["parent"] is None:
            scene["roots"].remove(gid)
        else:
            nodes[nodes[gid]["parent"]]["children"].remove(gid)
        nodes[gid]["parent"] = parent
        if parent is None:
            scene["roots"].append(gid)
        else:
            nodes[parent]["children"].append(gid)
        log(f"  CSP: added {os.path.basename(e['path'])} after '{e['after']}'")
