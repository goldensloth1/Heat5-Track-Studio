"""Assetto Corsa track folder -> Track Studio project.

Visual meshes keep a pointer to their source kn5 material (shader, props, texture names), so the export writes the
SOURCE track's own materials and texture bytes back out: the road stays the AC road (never a donor's). The editor gets
PNG previews (max 1024 px).
Physics meshes are the AC ones named <digits><KEY> (surfaces.ini keys); each becomes an object with its surface key.
AC_PIT_n / AC_START_n / AC_TIME_0_L/R / AC_HOTLAP_START_0 become pit stalls, grid, S/F; ai/fast_lane.ai the AI line,
ai/pit_lane.ai the pit lane; data/cameras*.ini TV cameras.
"""
import configparser
import io
import json
import os
import re
import struct
import sys

import numpy as np

from . import project_v1 as P
from .. import geometry as G

PREVIEW_MAX = 1024
# AC overlay files that are not scenery: the dynamic racing groove, audio emitter dummies
SKIP_FILES = r"(^|[\\/])(groove|audio)[^\\/]*\.kn5$"


def _kn5():
    from ..importers.ac import kn5          # the studio's own copy of the kn5 reader (from the NASCAR 26 port pipeline)
    return kn5


def read_ai(path):
    """-> (points (n, 3), extra columns or None). A file with no points (AC's own 'drift' track ships 12-byte ones) or one cut
    short gives the points that are whole, down to none: the checks then say the track has no AI line (it used to stop the import)."""
    b = open(path, "rb").read()
    if len(b) < 16:
        return np.zeros((0, 3)), None
    ver, n, _, _ = struct.unpack_from("<4i", b, 0)
    n = max(0, min(n, (len(b) - 16) // 20))
    pts = np.frombuffer(b, np.dtype([("p", "<f4", 3), ("len", "<f4"), ("id", "<i4")]), n, 16)
    ex = None
    if 16 + n * 20 + 4 <= len(b):
        ne = struct.unpack_from("<i", b, 16 + n * 20)[0]
        if ne == n and 16 + n * 20 + 4 + ne * 72 <= len(b):
            ex = np.frombuffer(b, "<f4", ne * 18, 16 + n * 20 + 4).reshape(ne, 18)
    return pts["p"].astype(np.float64), ex


def read_models_ini(folder, layout):
    ini = os.path.join(folder, f"models_{layout}.ini" if layout else "models.ini")
    files = []
    if not os.path.exists(ini):
        return [f for f in os.listdir(folder) if f.lower().endswith(".kn5") and os.path.isfile(os.path.join(folder, f))]
    sec = ""
    for line in open(ini, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line.startswith("["):
            sec = line.upper()
        elif line.upper().startswith("FILE=") and not sec.startswith("[DYNAMIC_OBJECT"):
            files.append(line.split("=", 1)[1].strip())
    return files


def first_values(text):
    """An ini text with every [section] on its own and only the first value of a name in it kept. A section whose heading was lost
    runs on into the one before (a Mid-Ohio: ASPHALT, then the grass' values: configparser took those, the road became gravel and the
    whole track a dirt track without pit stops)."""
    out, seen, n = [], set(), 0
    for line in text.lstrip("\ufeff").splitlines():
        t = line.strip()
        if t.startswith("["):
            n, seen = n + 1, set()
            out.append(f"[{n}]")
        elif n and "=" in t and t[0] not in ";#/=":
            k = t.split("=", 1)[0].strip().upper()
            if k not in seen:
                seen.add(k)
                out.append(t)
    return "\n".join(out)


def surface_keys(folder, layout):
    """surfaces.ini KEY -> its physics properties (friction, valid track, pit lane, dirt, damping, bumps, sound)."""
    keys = {}
    for cand in ([os.path.join(folder, layout, "data", "surfaces.ini")] if layout else []) + [os.path.join(folder, "data", "surfaces.ini")]:
        if os.path.exists(cand):
            cp = configparser.ConfigParser(strict=False, interpolation=None)
            try:
                with open(cand, encoding="utf-8", errors="replace") as fh:
                    cp.read_string(first_values(fh.read()))
            except Exception:
                continue

            def val(sec, k, d):
                v = (sec.get(k, "") or "").split(";")[0].split("//")[0].strip()
                return v if v else d
            for sct in cp.sections():
                c = cp[sct]
                k = val(c, "KEY", "").upper()
                if not k:
                    continue

                def f(name, d):
                    try:
                        return float(val(c, name, d))
                    except ValueError:
                        return float(d)
                keys[k] = dict(friction=f("FRICTION", "0.98"), valid=val(c, "IS_VALID_TRACK", "1") == "1",
                               pit=val(c, "IS_PITLANE", "0") == "1", dirt=f("DIRT_ADDITIVE", "0"), damping=f("DAMPING", "0"),
                               bumps=f("SIN_HEIGHT", "0"), wav=val(c, "WAV", "").lower(), ffb=val(c, "FF_EFFECT", "NULL").upper())
            break
    # a file that gives its plain ROAD a steering effect gives it to everything: then the effect says nothing about kerbs (Le Mans:
    # the whole road became kerb, "no racing-surface collision")
    if (keys.get("ROAD") or {}).get("ffb", "NULL") not in ("NULL", "", "0"):
        for v in keys.values():
            v["ffb"] = "NULL"
    for k in ("ROAD", "GRASS", "KERB", "SAND", "WALL", "PIT"):     # AC's built-in keys
        keys.setdefault(k, {})
    return keys


def map_surface(key, props):
    """AC surface -> project surface key, from the surface's own properties first (they say what it really is), the name
    second. Laguna Seca: CNCPTS (pit, concrete) -> PITSTALL, CNCGREEN / PAINT / RCVTP (not valid track) -> APRON,
    CUTGRV (dirt 1, friction 0.75) -> GRAVEL, DRAIN (kerb sound) -> KERB."""
    k = key.upper()
    p = props or {}
    if any(w in k for w in ("WALL", "BARRIER", "FENCE", "ARMCO", "TYREWALL", "TIREWALL", "GUARD")):
        return "WALL"
    concrete = any(w in k for w in ("CONC", "CNC", "CEMENT"))
    if p.get("pit") or k.startswith("PIT"):
        return "PITSTALL" if concrete or "BOX" in k or "STALL" in k else "PIT"
    painted = "GREEN" in k and any(w in k for w in ("ASPH", "ASF", "TARMAC", "PAINT"))      # Spa's ASPH-SPA_GREEN: painted asphalt
    if "GRASS" in k or "GREEN" in k and not concrete and not painted or "TURF" in k:
        return "GRASS"
    if "SAND" in k or (p.get("dirt", 0) >= 0.8 and p.get("damping", 0) >= 0.1):
        return "SAND"
    paved = any(w in k for w in ("ASPH", "TARMAC")) and p.get("friction", 1.0) >= 0.9          # whatever dust its file gives it
    if any(w in k for w in ("GRAVEL", "GRV", "STONE")) or p.get("dirt", 0) >= 0.8 and not paved:
        return "GRAVEL"
    kerb = any(w in k for w in ("KERB", "CURB", "RUMBLE", "SAUSAGE")) or "kerb" in p.get("wav", "")
    # bumpy = loose ground only when it also throws dirt or is off the track: aa_atlanta gives its worn ROAD a shake (SIN_HEIGHT 0.02,
    # dirt 0, valid track), and the whole oval became gravel
    if p.get("bumps", 0) > 0.01 and not kerb and not paved and (p.get("dirt", 0) > 0 or not p.get("valid", True)):
        return "GRAVEL"
    if "DIRT" in k or "SOIL" in k or "MUD" in k:
        return "DIRT"
    if kerb or p.get("ffb", "NULL") not in ("NULL", "", "0"):
        return "KERB"
    if p and not p.get("valid", True):
        return "APRON"
    if concrete:
        return "CONCRETE"
    if "APRON" in k:
        return "APRON"
    return "ROAD"


def racing_keys(line, tris_by_key, share=0.05, least=10):
    """Source surfaces the racing line itself runs on for `share` of the lap or more: they are the racing surface, whatever their
    name says. AC only knows friction, so a concrete oval calls its whole track CONCRETE (nascar26_nashville: all 695 line points,
    Coronado 726 of 1809), which became Heat 5's apron. line: (n, 3) points; tris_by_key: {key: (m, 3, 3) triangles} of EVERY
    drivable key (the nearest surface under a point wins). -> {key: number of points on it}, all keys the line touches."""
    line = np.asarray(line, np.float64).reshape(-1, 3)
    names = [k for k, t in tris_by_key.items() if len(t)]
    if len(line) < 3 or not names:
        return set(), {}
    lo, hi = line[:, [0, 2]].min(0) - 1, line[:, [0, 2]].max(0) + 1
    gap = np.full((len(line), len(names)), np.inf)
    for j, k in enumerate(names):
        t = np.asarray(tris_by_key[k], np.float64)
        near = (t[:, :, [0, 2]].max(1) >= lo).all(1) & (t[:, :, [0, 2]].min(1) <= hi).all(1)
        if near.any():
            d = np.abs(G.SurfaceGrid(t[near]).heights(line) - line[:, 1])
            gap[:, j] = np.where(np.isnan(d), np.inf, d)
    best = gap.argmin(1)
    on = {k: int(((best == j) & (gap[:, j] < 3.0)).sum()) for j, k in enumerate(names)}
    return {k for k, n in on.items() if n >= max(least, share * len(line))}, {k: n for k, n in on.items() if n}


def save_preview(rgba, out_png, keep_alpha):
    """Editor texture from float RGBA, at most PREVIEW_MAX px. Colour and alpha are resized apart (Pillow premultiplies RGBA when it
    resizes, which blackens the colour wherever AC keeps data in alpha), and an opaque material gets an RGB file (browsers drop the
    colour of fully transparent texels)."""
    from PIL import Image
    a8 = (np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)
    rgb = Image.fromarray(a8[..., :3], "RGB")
    al = Image.fromarray(a8[..., 3], "L")
    if max(rgb.size) > PREVIEW_MAX:
        rgb.thumbnail((PREVIEW_MAX, PREVIEW_MAX), Image.LANCZOS)
        al = al.resize(rgb.size, Image.LANCZOS)
    if keep_alpha:
        rgb.putalpha(al)
    rgb.save(out_png, "PNG", compress_level=3)


def texture_preview(data, out_png, keep_alpha=True):
    from ..core import teximg
    try:
        im = teximg.open_image(data)
    except Exception:
        return False
    save_preview(np.asarray(im.convert("RGBA"), np.float32) / 255, out_png, keep_alpha)
    return True


def material_entry(pr, f, mat, texdata, tex_done, ml_done, log=print):
    """Project material for one kn5 material: the editor texture (what the build will show: layered materials baked, MultiMap colour =
    diffuse x lerp(detail, 1, diffuse alpha)), the alpha mode, the layer data for the editor's 3D view, and where it came from."""
    from .. import aclayers as AL
    mname = f"{os.path.splitext(f)[0]}::{mat['name']}"
    sh = mat["shader"]
    tx = {k: v[1] for k, v in mat["textures"].items()}
    props = mat.get("props") or {}
    alpha = "blend" if mat.get("blend") else ("cutout" if mat.get("alphaTested") else "opaque")
    if "_AT" in sh and "MultiMap" in sh and alpha == "opaque":
        alpha = "cutout"                      # AC alpha-tests the _AT MultiMap
    keep = alpha != "opaque"
    diffuse = tx.get("txDiffuse")
    safe = lambda n: re.sub(r"[^A-Za-z0-9_.-]", "_", n)
    png, ml = None, None
    try:
        L = AL.info(texdata, mat)
        if L:
            png = "textures/ml_" + safe(mname.replace("::", "_")) + ".png"
            AL.save_rgb(AL.bake(texdata, L, cap=PREVIEW_MAX), pr.tex_path(png), PREVIEW_MAX)
            ml = AL.editor_textures(texdata, L, pr.tex_path("textures"), ml_done)
        elif AL.tex_ok(texdata, diffuse) and "MultiMap" in sh:
            det = tx.get("txDetail") if (AL.tex_ok(texdata, tx.get("txDetail")) and props.get("useDetail", 1.0) > 0) else None
            nrm = tx.get("txNormal") if ("_AT" in sh and AL.tex_ok(texdata, tx.get("txNormal"))) else None
            key = (diffuse, det, nrm, keep)
            if key not in tex_done:
                a = AL.decode(texdata, diffuse).copy()
                if det:
                    dm = AL.decode(texdata, det)[..., :3].mean((0, 1))
                    a[..., :3] = a[..., :3] * (dm + (1 - dm) * a[..., 3:4])
                if nrm:
                    n = AL.decode(texdata, nrm)
                    if n.shape[:2] != a.shape[:2]:
                        h, w = a.shape[:2]
                        vv, uu = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
                        n = AL.sample_wrap(n, uu, vv)
                    a[..., 3] = n[..., 3]
                rel = "textures/mm_" + safe(os.path.splitext(diffuse)[0]) + (("_" + safe(os.path.splitext(det)[0])) if det else "") + \
                      ("_at" if nrm else "") + ("_a" if keep else "") + ".png"
                save_preview(a, pr.tex_path(rel), keep)
                tex_done[key] = rel
            png = tex_done[key]
        elif AL.tex_ok(texdata, diffuse):
            key = (diffuse, keep)
            if key not in tex_done:
                rel = "textures/" + safe(os.path.splitext(diffuse)[0]) + ("" if keep else "_o") + ".png"
                tex_done[key] = rel if texture_preview(texdata[diffuse], pr.tex_path(rel), keep) else None
            png = tex_done[key]
    except Exception as e:
        log(f"  material {mat['name']}: {e}")
    m = {"texture": png, "alpha": alpha, "shader": sh, "source": {"kind": "kn5", "file": f, "name": mat["name"]}}
    if ml:
        m["ml"] = ml
    return mname, m


def upgrade_materials(pr, log=print):
    """Projects imported before 2026-11-28: re-read the source kn5s and refresh every untouched material's editor texture + layer
    data (materials the user edited, replaced or sharpened keep theirs). -> number of materials refreshed."""
    d = pr.d
    src = d.get("source") or {}
    if src.get("kind") != "ac":
        return 0
    kn5 = _kn5()
    by_file = {}
    for key, m in d["materials"].items():
        s_ = m.get("source") or {}
        if s_.get("kind") == "kn5":
            by_file.setdefault(s_["file"], []).append((key, m, s_["name"]))
    n = 0
    tex_done, ml_done = {}, set()
    for f, items in by_file.items():
        path = os.path.join(src.get("path", ""), f)
        if not os.path.isfile(path):
            continue
        k = kn5.read(path, with_texture_data=True)
        texdata = {t["name"]: t.get("data") for t in k["textures"]}
        mats = {x["name"]: x for x in k["materials"]}
        for key, m, name in items:
            rel = m.get("texture") or ""
            if m.get("edited") or m.get("texture_hd") or os.path.basename(rel).startswith("user_") or name not in mats:
                continue
            _, new = material_entry(pr, f, mats[name], texdata, tex_done, ml_done, log)
            keep_user = {k_: v for k_, v in m.items() if k_ not in ("texture", "alpha", "shader", "source", "ml")}
            if m.get("alpha") != new["alpha"] and m.get("alpha_user"):
                new["alpha"] = m["alpha"]
            m.clear()
            m.update(new)
            m.update(keep_user)
            n += 1
    d.setdefault("settings", {})["ac_layers"] = 2
    return n


def _img(data, size=512):
    """Texture bytes -> float RGBA array, at most `size` px. Resampled with numpy, not Pillow: Pillow premultiplies RGBA by
    alpha when resizing, and AC masks use alpha as a 4th weight (often 0 everywhere), which would wipe them to black."""
    from ..core import teximg
    try:
        im = teximg.open_image(data)
    except Exception:
        return None
    a = np.asarray(im.convert("RGBA"), np.float32) / 255.0
    return _resize(a, size)


def _resize(a, size=None, shape=None):
    h, w = a.shape[:2]
    if shape is None:
        k = max(h, w) / float(size)
        if k <= 1:
            return a
        shape = (max(1, int(round(h / k))), max(1, int(round(w / k))))
    yi = ((np.arange(shape[0]) + 0.5) * h / shape[0]).astype(int).clip(0, h - 1)
    xi = ((np.arange(shape[1]) + 0.5) * w / shape[1]).astype(int).clip(0, w - 1)
    return a[yi][:, xi]


def multilayer_preview(texdata, mat, out_png):
    """Editor preview of AC ksMultilayer (the game build bakes it exactly, ac_visual.bake_multilayer_ac): base x
    sum(mask_c x mean colour of detail_c) x magicMult. Without it AC terrain / roads look flat grey in the editor."""
    from PIL import Image
    tx = {k: v[1] for k, v in mat["textures"].items()}
    base = _img(texdata.get(tx.get("txDiffuse")) or b"")
    mask = _img(texdata.get(tx.get("txMask")) or b"")
    if base is None or mask is None:
        return False
    if mask.shape[:2] != base.shape[:2]:
        mask = _resize(mask, shape=base.shape[:2])
    acc = np.zeros(base.shape[:2] + (3,), np.float32)
    for c, ch in enumerate("RGBA"):
        det = _img(texdata.get(tx.get("txDetail" + ch)) or b"", 128)
        if det is not None:
            acc += mask[..., c:c + 1] * det[..., :3].mean((0, 1))
    col = base[..., :3] * acc * float(mat["props"].get("magicMult", 1.0) or 1.0)
    out = np.concatenate([np.clip(col, 0, 1), base[..., 3:4]], -1)
    Image.fromarray((out * 255).astype(np.uint8), "RGBA").save(out_png, "PNG", compress_level=3)
    return True


MARKER = re.compile(r"^AC_(START|PIT|HOTLAP|TIME|AUDIO)_", re.I)     # AC helper boxes / dummies, not scenery


def short_name(name):
    """Menu name: the track name without a trailing year / version ("Laguna Seca 2026" -> "Laguna Seca"), at most 24 characters."""
    w = (name or "").replace("_", " ").split()
    while len(w) > 1 and re.fullmatch(r"(19|20)\d\d|v?\d+(\.\d+)*|\(?(beta|final|wip)\)?", w[-1], re.I):
        w.pop()
    s = " ".join(w)
    if len(s) > 24 and "(" in s:                  # "Bathurst (Mount Panorama)" -> "Bathurst"
        s = re.sub(r"\s*\(.*?\)\s*", " ", s).strip() or s
    if len(s) > 24:
        out = ""
        for x in s.split():                         # whole words up to 24 characters, no half-open bracket
            if len(out) + len(x) + (1 if out else 0) > 24:
                break
            out = (out + " " + x).strip()
        s = out or s[:24]
    if s.count("(") != s.count(")"):
        s = s.split("(")[0].strip() or s.replace("(", "")
    return s or name


def geotags(g):
    """AC ui_track.json geotags ["33° 46′ 45″ N", "118° 11′ 22″ W"] or ["lat", "lon"] numbers -> (lat, lon) or None."""
    if not g or len(g) < 2:
        return None
    out = []
    for t in g[:2]:
        t = str(t)
        nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", t)]
        if not nums:
            return None
        v = nums[0] + (nums[1] / 60 if len(nums) > 1 else 0) + (nums[2] / 3600 if len(nums) > 2 else 0)
        if re.search(r"[SW]\s*$", t.strip(), re.I) or t.strip().startswith("-"):
            v = -abs(v)
        out.append(round(v, 4))
    if abs(out[0]) > 90 or abs(out[1]) > 180:
        return None
    return out[0], out[1]


def import_ac(store, folder, layout=None, pid=None, log=print):
    folder = os.path.abspath(folder)
    kn5 = _kn5()
    ui = {}
    # ui_track.json: the layout's own, else the track's; tracks with layouts keep the default one in ui/<track folder>/ (Long Beach),
    # and many start with a UTF-8 byte-order mark (utf-8-sig)
    base = os.path.basename(folder.rstrip("\\/"))
    cands = ([os.path.join(folder, "ui", layout, "ui_track.json")] if layout else []) + [os.path.join(folder, "ui", "ui_track.json"),
             os.path.join(folder, "ui", base, "ui_track.json")]
    for cand in cands:
        if os.path.exists(cand):
            try:
                ui = json.loads(open(cand, encoding="utf-8-sig", errors="replace").read(), strict=False)
            except Exception:
                ui = {}
            if ui:
                break
    name = (ui.get("name") or "").strip() or base
    pr = store.create(pid or base, name, {"kind": "ac", "path": folder, "layout": layout})
    d = pr.d
    d["info"].update(name=name, short=short_name(name), city=ui.get("city", "") or "",
                     country=ui.get("country", "") or "USA")
    ll = geotags(ui.get("geotags"))
    if ll:
        d["info"].update(latitude=ll[0], longitude=ll[1], timezone=float(round(ll[1] / 15.0)))
    m = re.search(r"([\d.]+)\s*(km|mi|m)?", str(ui.get("length", "")), re.I)
    if m:
        try:
            ln, unit = float(m.group(1)), (m.group(2) or "").lower()
            mi = ln / 1609.34 if unit == "m" or ln > 50 else ln / 1.609344 if unit == "km" else ln if unit == "mi" else None
            if mi:
                d["info"]["length_mi"] = round(mi, 3)
        except ValueError:
            pass
    skeys = surface_keys(folder, layout)
    files = [f for f in read_models_ini(folder, layout) if not re.search(SKIP_FILES, f, re.I)]

    def physics_of(name, file, renderable):
        """AC physics mesh: <digits><KEY>... AC also accepts a name that is only the start of a key (Laguna Seca's 01ASPH with
        KEY=ASPHNEW), and physics-only files (physics.kn5) carry meshes whose key is in no surfaces.ini (01LAGASPH, 01GREEN):
        those are mapped by name."""
        m = re.match(r"^\d+([A-Za-z][A-Za-z_\-]*?)(?:[\d._]|$)", name)
        if not m:
            return None, None
        base = m.group(1).upper()
        key = next((k for k in sorted(skeys, key=len, reverse=True) if name.upper().lstrip("0123456789").startswith(k)), None)
        if key is None:
            key = next((k for k in sorted(skeys, key=len) if k.startswith(base)), None)
        if key is None and not (re.search(r"phys|coll", file, re.I) or not renderable):
            return None, None
        return map_surface(key or base, skeys.get(key, {}) if key else {}), (key or base)
    refs = {}
    tex_done = {}
    ml_done = set()
    n_obj = 0
    for f in files:
        path = os.path.join(folder, f)
        if not os.path.isfile(path):
            log(f"missing {f} (or a folder), skipped")
            continue
        log(f"reading {f} ...")
        k = kn5.read(path, with_texture_data=True)
        texdata = {t["name"]: t.get("data") for t in k["textures"]}
        mat_ids = []
        for mi, mat in enumerate(k["materials"]):
            mname, entry = material_entry(pr, f, mat, texdata, tex_done, ml_done, log)
            d["materials"][mname] = entry
            mat_ids.append(mname)

        def walk(n, parent):
            nonlocal n_obj
            world = n["matrix"].astype(np.float64) @ parent if n["type"] == 1 else parent
            nm = n["name"]
            if nm.upper().startswith("AC_"):
                refs[nm.upper()] = world
            if n["type"] == 2 and len(n["idx"]) >= 3 and not MARKER.match(nm):
                v = n["verts"]
                pos = np.c_[v["pos"].astype(np.float64), np.ones(len(v))] @ world
                R = world[:3, :3]
                nrm = v["nrm"].astype(np.float64) @ R
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                idx = n["idx"].reshape(-1, 3).astype(np.uint32)
                mid = f"m{len(d['meshes'])}"
                rel = f"meshes/{mid}.bin"
                P.write_mesh(pr.tex_path(rel), pos[:, :3], idx, nrm, v["uv"])
                matname = mat_ids[n["material"]] if 0 <= n["material"] < len(mat_ids) else None
                d["meshes"][mid] = {"file": rel, "material": matname, "verts": int(len(pos)), "tris": int(len(idx))}
                phys, akey = physics_of(nm, f, bool(n.get("renderable", 1)) and bool(n.get("visible", 1)))
                render = bool(n.get("renderable", 1)) and bool(n.get("visible", 1)) and n.get("lodIn", 0) <= 0.0
                d["objects"].append({"id": f"o{n_obj}", "name": nm, "mesh": mid, "group": os.path.splitext(f)[0],
                                     "matrix": None, "render": render and n.get("active", 1) == 1,
                                     "physics": phys, "ac_key": akey,
                                     "cast_shadows": bool(n.get("castShadows", 1)), "transparent": bool(n.get("transparent", 0))})
                n_obj += 1
            for c in n["children"]:
                walk(c, world)
        walk(k["root"], np.eye(4))
    log(f"{n_obj} meshes, {len(d['materials'])} materials, {sum(1 for v in tex_done.values() if v)} textures")
    d["settings"]["ac_layers"] = 2          # materials carry the editor's layer data (aclayers.py)

    # refs -> pits, grid, S/F (AC frame: position = row 3, forward = row 2 of the row-major world matrix)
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
    # AI
    base = os.path.join(folder, layout) if layout else folder
    for sub in ("ai", "offline_ai"):
        fa = os.path.join(base, sub, "fast_lane.ai")
        if os.path.exists(fa):
            p, ex = read_ai(fa)
            pts, extra, total = G.resample(p, 3.0, True, {"speed": ex[:, 0], "left": ex[:, 5], "right": ex[:, 6]} if ex is not None else None)
            d["line"]["points"] = np.round(pts, 3).tolist()
            if ex is not None:
                d["line"]["speed"] = np.round(extra["speed"], 3).tolist()
                d["line"]["left"] = np.round(extra["left"], 3).tolist()
                d["line"]["right"] = np.round(extra["right"], 3).tolist()
            log(f"AI line {sub}/fast_lane.ai: {len(pts)} points, {total:.0f} m")
            pa = os.path.join(base, sub, "pit_lane.ai")
            if os.path.exists(pa):
                q, _ = read_ai(pa)
                qq, _, tl = G.resample(q, 3.0, False)
                d["pit"]["lane"] = np.round(qq, 3).tolist()
                log(f"pit lane: {len(qq)} points, {tl:.0f} m")
            break
    # cameras
    for cf in sorted(os.listdir(os.path.join(base, "data"))) if os.path.isdir(os.path.join(base, "data")) else []:
        if re.match(r"cameras(_\d+)?\.ini$", cf, re.I):
            cp = configparser.ConfigParser(strict=False, interpolation=None)
            try:
                cp.read(os.path.join(base, "data", cf), encoding="utf-8")
            except Exception:
                continue
            for s in cp.sections():
                if not s.upper().startswith("CAMERA_"):
                    continue
                c = cp[s]
                try:
                    p = [float(x) for x in c.get("POSITION").split(",")]
                    fw = [float(x) for x in c.get("FORWARD", "0,0,1").split(",")]
                except Exception:
                    continue
                d["cameras"].append({"set": os.path.splitext(cf)[0], "p": p, "fwd": fw,
                                     "fov": float(c.get("MAX_FOV", "30").split(";")[0] or 30),
                                     "in": float(c.get("IN_POINT", "0").split(";")[0] or 0),
                                     "out": float(c.get("OUT_POINT", "0").split(";")[0] or 0)})
    finish_common(pr, log)
    return pr


def banking_under(pr, pts):
    """Cross slope (deg, absolute) of the drivable physics surface under each line point."""
    tris = []
    for o in pr.d["objects"]:
        sk = pr.d["surfaces"].get(o.get("physics") or "", {})
        if o.get("deleted") or not o.get("physics") or sk.get("wall"):
            continue
        p, idx, _, _ = pr.object_world(o)
        tris.append(p[idx])
    if not tris:
        return np.zeros(len(pts))
    grid = G.SurfaceGrid(np.concatenate(tris), 6.0)
    lft = G.left_of(G.tangents(pts))
    return np.abs(grid.banking(pts, lft, half=2.0))


def finish_common(pr, log=print):
    """Defaults every importer shares: kind / clockwise / length from the line, speeds, enough pit stalls."""
    d = pr.d
    if len(d["pit"]["stalls"]) < 40 and len(d["pit"]["lane"]) > 1:
        n0 = len(d["pit"]["stalls"])
        d["pit"]["stalls"] = G.fill_stalls(d["pit"]["lane"], d["pit"]["stalls"], 40)
        if len(d["pit"]["stalls"]) != n0:
            P = np.array([x["p"] for x in d["pit"]["stalls"]])
            log(f"pit stalls: {n0} -> {len(P)} along the same row ({np.linalg.norm(np.diff(P, axis=0), axis=1).mean():.1f} m apart)")
    pts = np.asarray(d["line"]["points"], np.float64)
    if len(pts) > 10:
        q = G.xz(pts)
        area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        # AC frame seen from above (y up): x right, z towards the viewer -> positive (x, z) area = clockwise
        d["info"]["clockwise"] = bool(area > 0)
        total = float(G.seg_lengths(pts).sum())
        if not d["info"].get("length_mi") or abs(d["info"]["length_mi"] * 1609.34 / total - 1) > 0.25:
            d["info"]["length_mi"] = round(total / 1609.34, 3)      # the racing line's length (ui value missing or off)
        # speeds: the NASCAR 26 car model on this line (the pipeline's proven road / oval fits). A source's own AI speeds
        # belong to its own car (AC GT3s, Papyrus' 2003 Cup car), so they're kept only as a reference
        if d["line"].get("speed") and len(d["line"]["speed"]) == len(pts):
            d["line"]["source_speed"] = d["line"]["speed"]
        kind = d["info"].get("kind", "road")
        bank = None
        if kind == "road" and G.oval_kind(pts, d["info"].get("length_mi"), None, d["line"].get("open_gap")):
            # an oval by its shape. AC has no track kind at all (every AC oval came in as a road course and got a road-course base
            # track: Fontana on the Charlotte Roval), and NR2003 stunt ovals are often marked road (Talladega Sinkhole)
            bank = banking_under(pr, pts)
            kind = d["info"]["kind"] = G.oval_kind(pts, d["info"]["length_mi"], bank)
            log(f"the racing line turns one way only ({G.one_way(pts)[0]:.0f} deg the other way in a lap): taken as "
                f"{ {'short': 'a short track', 'oval': 'an oval', 'superspeedway': 'a superspeedway'}[kind]}, not a road course "
                "(Track details can change it)")
        elif kind == "oval":
            # an NR2003 track file can call a Daytona / Talladega class track a plain speedway: it would race without the draft
            bank = banking_under(pr, pts)
            if G.oval_kind(pts, d["info"].get("length_mi"), bank, d["line"].get("open_gap")) == "superspeedway":
                kind = d["info"]["kind"] = "superspeedway"
                log("long and steeply banked like Daytona, Talladega or today's Atlanta: taken as a superspeedway (pack racing), not a "
                    "plain oval (Track details can change it)")
        if kind != "road" and not d["line"].get("open_gap") and G.one_way(pts)[0] > 60.0:
            # stadium road courses filed under short tracks (GNC Stadium: 220 deg the other way): the oval base's AI only knows one side
            log(f"the racing line turns both ways ({G.one_way(pts)[0]:.0f} deg the other way in a lap): taken as a road course, not "
                f"{ {'short': 'a short track', 'oval': 'an oval', 'superspeedway': 'a superspeedway'}.get(kind, kind)} (Track details can "
                "change it)")
            kind = d["info"]["kind"] = "road"
        step = float(np.median(G.seg_lengths(pts)))
        rad = G.curvature_radius(pts, True, max(2, int(round(15.0 / step))))
        if kind == "road":
            v = G.road_speeds(rad, step)
        else:
            bank = banking_under(pr, pts) if bank is None else bank
            d["line"]["bank_deg"] = np.round(bank, 2).tolist()
            v = G.kind_speeds(kind, rad, bank, step)
            log(f"{kind} speeds on the surface's banking: {bank.min():.1f}..{bank.max():.1f} deg")
        d["line"]["speed"] = np.round(v, 3).tolist()
        src = d["line"].get("source_speed")
        if src is not None:
            t_src, t_mod = G.lap_time(pts, np.maximum(src, 0.1)), G.lap_time(pts, v)
            if not (0.5 < t_src / t_mod < 2.0):         # empty / placeholder speeds (Fenryr keeps real ones in *_payloads.bin)
                d["line"].pop("source_speed", None)
        for side in ("left", "right"):
            if len(d["line"].get(side) or []) != len(pts):
                d["line"][side] = [6.0] * len(pts)
    pr.save()
    log(f"project saved: {pr.folder}")
