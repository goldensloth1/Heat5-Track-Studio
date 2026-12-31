"""Project art -> <project>/build/h5/vis: meshes.pkl, materials.json, tex/*.DDS (the schema the bundle writer reads; same as the hand-made
ports' *_visual.py).

Meshes: every visible, not deleted object; Heat 5 frame (to_h5), winding checked per piece against its normals (the z mirror flips it),
cut-outs doubled (Standard culls back faces; AC / NR2003 draw them both sides), decals lifted 1 cm, <= 65000 vertices per mesh.
Materials -> Standard metallic (builder.py maps each kind to a variant compiled into the base's bundle):
- every material keeps its OWN source texture (the road is the source track's road, never a base's: the user's hard rule);
- road-class materials (drawn on the drivable surface: measured on the geometry) get Heat 5's stock road response: smoothness 0.125,
  bump 0.35; the main asphalt among them (largest areas, opaque, not paint) also keeps its linear mean brightness inside 0.06..0.09
  (Heat 5's stock roads are ~0.075-0.09; brighter sources drew near-white, Nashville test 1-2) and is written uncompressed RGBA32
  (DXT1 tinted subtle greys, Laguna Seca); paint, kerbs and patches keep their own tone;
- AC kn5 sources are re-read for what the editor preview drops: normal maps (DXT5nm: R = 1, G = y, A = x), Blinn-Phong smoothness, and
  ksMultilayer's dominant detail layer kept live as a MULX2 grain at its own tiling and at its real share of the blend (Laguna Seca 0.1.1:
  full-contrast grain was ~3x too strong; Hickory: never bake the fine noise into the base), ksPerPixelMultiMap detail likewise;
- blend materials keep alpha blending (no normal map variant), alpha-tested ones are cut-outs.
"""
import hashlib
import io
import json
import os
import pickle
import re
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image

from .. import paths
from ..core import machine
from ..importers.nr2003.mip import GLOW_PEAK
from .common import Ground, dir_to_h5, lin_to_srgb, pow2, srgb_to_lin, to_h5, write_dds, write_rgba
from .. import aclayers as AL
from ..core import teximg as TI

MAX_V = 65000
DOUBLE = 4.594794                   # Unity's MULX2 factor in a linear project
ROAD_LIN = (0.06, 0.09)
SPEC = 0.04                          # what a non-metal reflects: the colour of the gloss maps, read by the specular shader (as metalness it is next to none)
TEX_GB = 4.0                     # memory one 4096 x 4096 picture may need while it is made (measured: 1.3 GB a plain road picture, 4.3 GB
#                                  a layered one, 16 float copies of 0.27 GB); smaller ones by their area, see TexWriter.add
CAP = dict(albedo=2048, road=4096, normal=1024, detail=1024)     # road: the source's own resolution (Spa asph 1024 x 4096)


def _kn5():
    from ..importers.ac import kn5          # the studio's own copy of the kn5 reader (from the NASCAR 26 port pipeline)
    return kn5


def tangents_w(P, N, U, T):
    t1 = P[T[:, 1]] - P[T[:, 0]]
    t2 = P[T[:, 2]] - P[T[:, 0]]
    d1 = U[T[:, 1]] - U[T[:, 0]]
    d2 = U[T[:, 2]] - U[T[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    S = (t1 * d2[:, 1:2] - t2 * d1[:, 1:2]) / det[:, None]
    B = (t2 * d1[:, 0:1] - t1 * d2[:, 0:1]) / det[:, None]
    tn, bt = np.zeros_like(P), np.zeros_like(P)
    for k in range(3):
        np.add.at(tn, T[:, k], S)
        np.add.at(bt, T[:, k], B)
    tn -= N * (tn * N).sum(1, keepdims=True)
    bad = np.linalg.norm(tn, axis=1) < 1e-9
    tn[bad] = np.cross(N[bad], np.array([0.0, 1.0, 0.3]))
    tn /= np.linalg.norm(tn, axis=1, keepdims=True) + 1e-12
    w = np.sign((np.cross(N, tn) * bt).sum(1))
    w[w == 0] = 1
    return np.c_[tn, w]


def flat_normals(P, T):
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


class TexWriter:
    """DDS cache: a texture is rewritten only when its source or recipe changes (stem carries a hash)."""

    def __init__(self, folder, log, most=8):
        self.folder, self.log = folder, log
        os.makedirs(folder, exist_ok=True)
        self.kinds = {}
        self.args = {}
        self.makes = {}              # stem -> the function that makes its picture
        self.n_new = 0
        self.tasks = machine.Tasks(0.5, most)         # pictures are made and packed side by side; finish() waits for them

    def add(self, key, kind, make, raw=False, cap=None, alpha_test=False, foliage=False, hold=0.0):
        stem = re.sub(r"\W+", "_", key)[:60] + "_" + hashlib.md5(repr((key, kind, raw, cap, alpha_test)).encode()).hexdigest()[:8]
        if stem in self.kinds:
            return stem
        self.kinds[stem] = kind
        self.makes[stem] = make
        self.args[stem] = dict(kind=kind, raw=raw, cap=cap, alpha_test=alpha_test, foliage=foliage)
        path = os.path.join(self.folder, stem + ".DDS")
        if not os.path.exists(path):
            self.n_new += 1
            side = min(cap or CAP.get(kind, 2048), 4096) / 4096.0
            self.tasks.run(lambda: self._write(path, kind, make, raw, cap, alpha_test, foliage, hold), max(TEX_GB * side * side, 0.3))
        return stem

    def finish(self):
        """wait for every picture still being made"""
        self.tasks.finish()

    def stop(self):
        """nothing more is made (the build failed or is done)"""
        self.tasks.stop()

    @staticmethod
    def _write(path, kind, make, raw, cap, alpha_test, foliage, hold):
        a = make()
        im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
        c = cap or CAP.get(kind, 2048)
        w, h = pow2(im.width, c), pow2(im.height, c)
        if (w, h) != im.size:
            im = im.resize((w, h), Image.LANCZOS)
        tmp = path + ".tmp"
        if raw:
            write_rgba(im, tmp)
        elif kind == "albedo_a":
            write_dds(im, tmp, "DXT5", alpha_test=alpha_test, foliage=foliage)
        elif kind in ("normal", "mg"):
            write_dds(im, tmp, "DXT5")
        else:
            write_dds(im.convert("RGB").convert("RGBA"), tmp, "DXT1", hold=hold)
        os.replace(tmp, path)


def _png(pr, rel):
    return np.asarray(Image.open(pr.tex_path(rel)).convert("RGBA"), np.float32) / 255


def road_materials(pr, y_off, col, log):
    """-> (road, asphalt). road = materials whose render triangles lie on the drivable surface (within 0.3 m above road / berm / apron):
    Heat 5's road response (smoothness 0.125, bump 0.35). asphalt = the main road surfaces among them (opaque, not light paint, the
    largest areas up to 85 % of the drivable art): only these get the brightness clamp and RGBA32. Paint lines, kerbs and tar patches keep
    their own tone (the source's look: Kentucky's painted lines, the user's road rule)."""
    g = Ground([(col[k + "_v"], col[k + "_t"]) for k in ("road", "berm", "apron")], cell=4.0)
    hits, tot, area = {}, {}, {}
    for o in pr.d["objects"]:
        if o.get("deleted") or not o.get("render", True):
            continue
        m = pr.d["meshes"][o["mesh"]].get("material")
        if not m:
            continue
        p, idx, _, _ = pr.object_world(o)
        if not len(idx):
            continue
        P = to_h5(p, y_off)
        sel = idx[:: max(1, len(idx) // 40)]
        c = P[sel].mean(1)
        n_hit = 0
        for q in c if o.get("name") != "ground plane" else ():             # the studio's own grass under everything is no road
            h = g.height(q[0], q[2], q[1] + 0.5)
            if h is not None and -0.15 < q[1] - h < 0.3:
                n_hit += 1
        tot[m] = tot.get(m, 0) + len(c)
        hits[m] = hits.get(m, 0) + n_hit
        A = 0.5 * np.linalg.norm(np.cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]]), axis=1).sum()
        area[m] = area.get(m, 0.0) + float(A) * n_hit / max(len(c), 1)
    road = {m for m in tot if hits.get(m, 0) / tot[m] > 0.6 and tot[m] >= 3}
    cands = []
    for m in road:
        mm = pr.d["materials"].get(m) or {}
        if mm.get("alpha", "opaque") != "opaque" or not mm.get("texture") or not os.path.exists(pr.tex_path(mm["texture"])):
            continue
        im = Image.open(pr.tex_path(mm["texture"])).convert("RGB")
        im.thumbnail((64, 64))
        lin = float(srgb_to_lin(np.asarray(im, np.float32) / 255).mean())
        if lin < 0.3:
            cands.append((area.get(m, 0.0), m))
    cands.sort(reverse=True)
    total = sum(a for a, _ in cands) or 1.0
    asphalt, acc = set(), 0.0
    for a, m in cands:
        if acc >= 0.85 * total:
            break
        asphalt.add(m)
        acc += a
    return road, asphalt


def lamp_img(fn):
    """What of a lamp's picture shines at night: its brightest parts, not the pole"""
    def make():
        a = np.array(fn(), np.float32)
        lum = a[..., :3].max(2) * (a[..., 3] > 0.3)
        k = np.clip((lum / max(float(lum.max()), 1e-3) - 0.65) / 0.25, 0, 1)[..., None]
        a[..., :3] *= k * k * (3 - 2 * k)
        a[..., 3] = 1
        return a
    return make


def build(pr, out_dir, log=print):
    import gc
    for most in (8, 1):
        tw = TexWriter(os.path.join(out_dir, "vis", "tex"), log, most)
        try:
            return _build(pr, out_dir, tw, log)
        except MemoryError:
            if most == 1:
                raise
        finally:
            tw.stop()
        # the pictures and the rest of the step together were too much: again, one picture at a time (those made already are kept)
        del tw
        gc.collect()
        log("  not enough memory to make several pictures at once: going on one at a time (slower)")


STAND = re.compile(r"grand|g_?stand|bleacher|tribun|(?<![a-z])stands?(?![a-z])", re.I)
NO_STAND = re.compile(r"flag|cam|light|lamp|sign|crowd|people|ppl|spectat|fence|rail|tree|concession|shadow|pitstand", re.I)
EDITOR_STAND = re.compile(r"grand|stand(?!ard)|tribun|bleach|seating", re.I)


def is_stand(o):
    n = f"{o.get('name') or ''} {o.get('group') or ''}"
    return bool(STAND.search(n)) and not NO_STAND.search(n)


def _build(pr, out_dir, tw, log):
    t0, stands = time.time(), {}
    d = pr.d
    meta = json.load(open(os.path.join(out_dir, "collision.json")))
    y_off = meta["y_off"]
    col = np.load(os.path.join(out_dir, "collision.npz"))
    vis = os.path.join(out_dir, "vis")
    road, asphalt = road_materials(pr, y_off, col, log)
    from . import dirt
    dirt_on = dirt.is_dirt(pr.d)
    if dirt_on:
        asphalt = set()                      # dirt keeps its own colour: the brightness range is asphalt's
    log(f"  road-class materials: {len(road)}; main asphalt (brightness kept in Heat 5's range, RGBA32): "
        f"{', '.join(sorted(m.split('::')[-1] for m in asphalt)[:10])}")

    # AC sources: the kn5 materials (props + texture bytes) behind each project material
    kn5cache = {}

    def kn5mat(m):
        src = m.get("source") or {}
        if src.get("kind") != "kn5":
            return None, None
        f = os.path.join((d.get("source") or {}).get("path", ""), src["file"])
        if f not in kn5cache:
            try:
                k = _kn5().read(f, with_texture_data=True)
                kn5cache[f] = ({t["name"]: t.get("data") for t in k["textures"]}, {x["name"]: x for x in k["materials"]})
                log(f"  re-read {src['file']} for normal maps / layers")
            except MemoryError:                # not "plain textures": the step stops with the out-of-memory message
                raise
            except Exception as e:
                log(f"  {src['file']}: {e} (plain textures)")
                kn5cache[f] = ({}, {})
        tex, mats = kn5cache[f]
        return tex, mats.get(src["name"])

    def kimg(tex, name):
        return np.asarray(TI.open_image(tex[name]).convert("RGBA"), np.float32) / 255

    def later(tex, name):
        """kimg when the picture is really made: a rebuild whose textures are all there decodes nothing, and pictures waiting for
        their turn take no memory"""
        return lambda: kimg(tex, name)

    bad_tex = {}

    def ok(tex, name):
        """A texture the build can use. One Pillow cannot read (an odd DDS kind, a cut-off file) is left out with a note in the log:
        until 1.0.4 it stopped the whole build (ascc_five_flags, 'Unimplemented DXGI format 78')."""
        if not (bool(name) and name in tex and tex[name] and not name.upper().startswith("NULL")):
            return False
        k = (id(tex), name)
        if k not in bad_tex:
            bad_tex[k] = TI.unreadable(tex[name])
            if bad_tex[k]:
                log(f"  texture {name} can't be read ({bad_tex[k]}): left out")
        return not bad_tex[k]

    ground = ground_materials(pr, road)
    materials = {}
    main_fn = {}               # cut-out materials: key -> the picture's make function (trees.py cuts its trees from it)
    doms = {}                  # layered AC materials: which layer shows at each point of the mask
    ml_zones = {}              # layered AC materials: key -> (layers, mask image, kn5 textures)
    for key, m in d["materials"].items():
        is_road = key in road
        is_asph = key in asphalt
        alpha = m.get("alpha", "opaque")
        kind = {"opaque": "opaque", "cutout": "cutout", "blend": "blend"}.get(alpha, "opaque")
        o = dict(name=key, kind=kind, main=None, normal=None, ms=None, occ=None, emis=None, detail=None, main_st=[1, 1, 0, 0],
                 detail_st=[1, 1, 0, 0], gloss_scale=1.0, glossiness=(0.03 if dirt_on else 0.125) if is_road else 0.2, metallic=0.0, bump=0.35 if is_road else 1.0,
                 occ_strength=1.0, cutoff=0.5, uvsec=0.0, color=[1, 1, 1, 1], emis_col=[0, 0, 0], road=is_road, asphalt=is_asph)
        rel = m.get("texture")
        glow = bool(m.get("glow"))
        nr2003 = (d.get("source") or {}).get("kind") == "nr2003"
        if nr2003 and rel and os.path.exists(pr.tex_path(rel)) and not os.path.basename(rel).startswith("user_") and alpha != "blend":
            # NR2003 has no blend mode the importer can read: light halos are glows, *shad* decals and mostly semi-transparent textures
            # blend (importer's alpha_mode; applied here too for projects imported before it existed)
            from ..importers.nr2003.mip import alpha_mode
            mode = alpha_mode(key, (_png(pr, rel) * 255).astype(np.uint8))
            if mode in ("glow", "blend") or (mode == "cutout" and kind == "opaque"):
                kind = o["kind"] = "blend" if mode in ("glow", "blend") else "cutout"
                glow = glow or mode == "glow"
        if rel and os.path.exists(pr.tex_path(rel)):
            def main_img(rel=rel, is_asph=is_asph, kind=kind, glow=glow):
                a = _png(pr, rel)
                if is_asph:
                    ln = srgb_to_lin(a[..., :3])
                    mean = float(ln.mean())
                    tgt = float(np.clip(mean, *ROAD_LIN))
                    if abs(tgt - mean) > 1e-4:
                        a[..., :3] = lin_to_srgb(ln * (tgt / max(mean, 1e-5)))
                if kind == "opaque":
                    a[..., 3] = 1
                if glow:                     # a faint see-through halo (NR2003 draws them as glows; solid they are blue cones):
                    # its strongest texel at most 35% opaque.  A flat x 0.35 (until 1.0.4, tuned on mis-read alpha) took the real
                    # cones, whose own alpha peaks at 23 of 255, down to 3% = nothing
                    a[..., 3] = a[..., 3] * min(1.0, GLOW_PEAK / max(float(a[..., 3].max()), 1e-6))
                return a
            main_fn[key] = main_img
            k_ = "albedo_a" if kind in ("cutout", "blend") else "albedo"
            st = os.stat(pr.tex_path(rel))
            o["main"] = tw.add(f"{rel}_{st.st_size}_{int(st.st_mtime)}{'_asph' if is_asph else ''}{'_glowp' if glow else ''}_{kind}", k_, main_img, raw=is_asph,
                               cap=CAP["road"] if is_asph else None, alpha_test=kind == "cutout",
                               foliage="tree" in (m.get("shader") or "").lower())
        tex, km = kn5mat(m)
        if km is not None:
            tx = {k: v[1] for k, v in km["textures"].items()}
            p = km["props"]
            sh = km["shader"]
            cs = m.get("csp")
            if cs:                        # CSP config (importers/ac/csp.py): its values, shader and textures over the kn5's
                p = {**p, **(cs.get("props") or {})}
                sh = cs.get("shader") or sh
                if cs.get("tex"):
                    tex = dict(tex)
                    for slot, rel in cs["tex"].items():
                        if os.path.exists(pr.tex_path(rel)):
                            name = "csp:" + rel
                            tex[name] = open(pr.tex_path(rel), "rb").read()
                            tx[slot] = name
            if not is_road:
                n = max(p.get("ksSpecularEXP", 10.0), 1.0)
                o["glossiness"] = float(min((1 - (2 / (n + 2)) ** 0.25) * min(1.0, p.get("ksSpecular", 0.1) / 0.25), 0.6))
                # grass, sand and leaves are matt: AC's broad grass shine (ksSpecular 1, exponent 10) became 0.36 smooth, a pale film
                # over the whole verge against the sun (Road America)
                if sh.lower().startswith(("kstree", "ksgrass")):
                    o["glossiness"] = min(o["glossiness"], 0.05)
                elif key in ground:
                    o["glossiness"] = min(o["glossiness"], 0.1)
            nm = tx.get("txNormal") if ok(tex, tx.get("txNormal")) else None
            # the colour straight from the kn5 at full resolution with AC's own rules, unless the user put in their own texture or
            # the sharper copies: the editor previews are downscaled with Pillow, which zeroes the colour wherever AC uses alpha as data
            # (MultiMap / multilayer masks), and MultiMap's colour is diffuse x lerp(detail, 1, diffuse alpha) (Brands' grass diffuse
            # is plain white: its colour is in the detail map)
            own = bool(rel) and (os.path.basename(rel).startswith("user_") or rel.replace("\\", "/").startswith("textures_hd/"))
            if not own and ok(tex, tx.get("txDiffuse")):
                L = AL.info(tex, {**km, "shader": sh, "props": p, "textures": {k: (0, v) for k, v in tx.items()},
                                  "props_vec": {**(km.get("props_vec") or {}), **{k: [v] for k, v in ((cs or {}).get("props") or {}).items()}}})
                if L:
                    if L["mask"] == AL.ONE:
                        kind = o["kind"] = "opaque"          # a solid sheet: nothing in it to cut out
                    # layered material (aclayers.py): the colour without the fine detail here; one zone per dominant layer below,
                    # each with its own live detail tiled over the ground
                    o["main"] = tw.add(f"{src_key(m)}_mlbake{3 if cs else 2}{'_asph' if is_asph else ''}", "albedo", ml_main(tex, L, is_asph, is_road),
                                       raw=is_asph, cap=CAP["road"] if is_road else 2048)
                    ml_zones[key] = (L, (AL.decode(tex, L["mask"]) * 255 + 0.5).astype(np.uint8), tex)      # bytes: as floats 1 GB (Zolder)
                else:
                    at = "_AT" in sh
                    if at and "MultiMap" in sh and kind == "opaque":
                        kind = o["kind"] = "cutout"      # AC alpha-tests the _AT MultiMap (Laguna Seca review)
                    det = tx.get("txDetail") if ("MultiMap" in sh and ok(tex, tx.get("txDetail")) and p.get("useDetail", 1.0) > 0) else None
                    alpha_src = tx.get("txNormal") if (at and "MultiMap" in sh and ok(tex, tx.get("txNormal"))) else None
                    k_ = "albedo_a" if kind in ("cutout", "blend") else "albedo"
                    fn_ = main_fn[key] = kn5_main(tex, tx["txDiffuse"], det, alpha_src, kind, is_asph, kimg)
                    o["main"] = tw.add(f"{src_key(m)}_kn5{'_mm' if det else ''}{'_at' if alpha_src else ''}_{kind}{'_asph' if is_asph else ''}", k_,
                                       fn_, raw=is_asph,
                                       cap=CAP["road"] if is_road else None, alpha_test=kind == "cutout",
                                       foliage="tree" in sh.lower() or "grass" in sh.lower())
            if sh.startswith("ksMultilayer"):
                nm = None                 # txDetailNM is a detail normal map (tiled with the detail: the zones below), not a base normal
            elif "MultiMap" in sh and ok(tex, tx.get("txDetail")) and p.get("useDetail", 1.0) > 0:
                mu = p.get("detailUVMultiplier", 1.0)
                o["detail"] = tw.add(f"{src_key(m)}_{tx['txDetail']}_grainc", "detail", grain(later(tex, tx["txDetail"]), 1.0))
                o["detail_st"] = [mu, mu, 0, 0]
                dn = tx.get("txNormalDetail") if "NMDetail" in sh else None
                if mu > 0 and ok(tex, dn) and p.get("detailNormalBlend", 1.0) > 0:
                    o["detail_normal"] = tw.add(f"{src_key(m)}_{dn}_dn", "normal", normal_img(later(tex, dn)), cap=CAP["normal"])
                    o["detail_bump"] = 0.5 * min(p.get("detailNormalBlend", 1.0), 1.0)
                elif mu > 0 and key in ground:
                    o["detail_normal"] = tw.add(f"{src_key(m)}_{tx['txDetail']}_hn", "normal", relief(later(tex, tx["txDetail"])), cap=CAP["normal"])
                    o["detail_bump"] = 0.5
            if nm:
                o["normal"] = tw.add(f"{src_key(m)}_{nm}_n", "normal", normal_img(later(tex, nm)), cap=2048 if is_road else CAP["normal"])
                o["bump"] = 0.35 if is_road else 0.6
            if p.get("ksEmissive", 0.0) > 0 and o["main"]:
                o["emis"] = o["main"]
                e = min(p["ksEmissive"], 4.0)
                o["emis_col"] = [e, e, e]
        # sources whose importer keeps a normal map next to the colour (NASCAR 21 / UE: "normal", DirectX convention like AC's)
        nrel = m.get("normal")
        if km is None and o["normal"] is None and nrel and os.path.exists(pr.tex_path(nrel)) and o["kind"] != "blend":
            st_ = os.stat(pr.tex_path(nrel))
            o["normal"] = tw.add(f"{nrel}_{st_.st_size}_n", "normal", normal_img(_png(pr, nrel)), cap=CAP["normal"])
            o["bump"] = 0.35 if is_road else 0.6
        # importer-supplied tiled detail (NASCAR 21 landscape: the satellite colour map + N21's own grass texture as a grain on world
        # UVs, uv1 = x / z in metres; heat5-daytonarc 2026-12-04)
        drel = m.get("detail")
        if km is None and o["detail"] is None and drel and os.path.exists(pr.tex_path(drel)) and o["kind"] in ("opaque",):
            st_ = os.stat(pr.tex_path(drel))
            o["detail"] = tw.add(f"{drel}_{st_.st_size}_grainc", "detail", grain(_png(pr, drel), float(m.get("detail_strength", 0.8))))
            t_ = float(m.get("detail_tile_m", 4.0))
            o["detail_st"] = [1.0 / t_, 1.0 / t_, 0, 0]
            o["uvsec"] = 1.0
        if o["main"] is None:
            o["main"] = tw.add("TS_grey", "albedo", lambda: np.full((4, 4, 4), 0.5, np.float32))
        if o["normal"] is None:
            o["normal"] = tw.add("TS_flat_normal", "normal", lambda: np.dstack([np.ones((4, 4)), np.full((4, 4), 0.5), np.zeros((4, 4)),
                                                                                  np.full((4, 4), 0.5)]).astype(np.float32))
        # ground without any detail of its own: the fine structure of its own picture, tiled small over the ground (its art, nothing else's)
        if o["detail"] is None and key in ground and key not in ml_zones and o["kind"] == "opaque" and key in main_fn \
                and ground[key] > (0.9 if is_road else 1.5):
            tag = "2" if is_road else ""
            o["detail"] = tw.add(f"{o['main']}_self{tag}", "detail", self_detail(main_fn[key], 0.5, lines=is_road), cap=CAP["detail"])
            o["detail_normal"] = tw.add(f"{o['main']}_selfn{tag}", "normal", self_detail(main_fn[key], 0.5, normal=True, lines=is_road), cap=CAP["normal"])
            o["detail_bump"] = 0.4
            o["detail_st"] = [1 / SELF_M, 1 / SELF_M, 0, 0]
            o["uvsec"] = 1.0
        sm = o["glossiness"]
        gm = None
        if km is not None and "MultiMap" in sh and ok(tex, tx.get("txMaps")):          # AC's gloss per texel (red = strength, green = gloss)
            gm = tw.add(f"{src_key(m)}_{tx['txMaps']}_ms{int(round(sm * 100)):02d}", "mg", gloss_img(later(tex, tx["txMaps"]), sm), cap=1024)
        o["ms"] = gm or tw.add(f"TS_ms{int(round(sm * 100)):02d}", "mg", lambda sm=sm: np.dstack([np.full((4, 4, 3), SPEC),
                                                                                              np.full((4, 4), sm)]).astype(np.float32))
        o["ground"] = key in ground
        if m.get("lamp") and o["emis"] is None:             # black by day; the plugin turns it up at night
            o["emis"] = tw.add(f"{o['main']}_lamp", "albedo", lamp_img(main_fn[key]), alpha_test=False) if key in main_fn else o["main"]
            o["night_glow"] = True
        # leaves, grass and soil have no shine at all (builder: matt materials)
        shader = str(m.get("shader") or "").lower()
        o["matt"] = o["kind"] != "blend" and not is_road and (key in ground or "tree" in shader or "grass" in shader)
        if o["matt"]:
            o["black"] = tw.add("TS_black", "mg", lambda: np.zeros((4, 4, 4), np.float32))
        if o["kind"] == "blend":
            o["detail"] = None
        if o["detail"]:
            o["kind"] = {"opaque": "detail", "cutout": "cutout_detail"}.get(o["kind"], o["kind"])
        materials[key] = o
        if key in ml_zones:
            L, mask, tex_ = ml_zones[key]
            mask = mask.astype(np.float32) / 255
            for c in range(4):
                if not L["det"][c]:
                    continue
                z = dict(o)
                z["name"] = f"{key}|{AL.CH[c]}"
                mu = L["mult"][c]
                if mu > 0 and o["kind"] in ("opaque", "detail"):
                    w = round(AL.zone_share(mask, L, c), 2)
                    z["detail"] = tw.add(f"{src_key(m)}_{L['det'][c]}_zgrainc{w:.2f}{'_asph' if is_asph else ''}", "detail",
                                         grain(lambda t=tex_, n=L["det"][c]: AL.decode(t, n), max(w, 0.05)), raw=is_asph)
                    z["detail_st"] = [mu, mu, 0, 0]
                    z["uvsec"] = 1.0              # detail UVs = uv1 = world x / z in metres
                    z["kind"] = "detail"
                    if L["nm"]:
                        z["detail_normal"] = tw.add(f"{src_key(m)}_{L['nm']}_dn", "normal", normal_img(lambda t=tex_, n=L["nm"]: AL.decode(t, n)), cap=CAP["normal"])
                        z["detail_bump"] = 0.5
                    elif key in ground:
                        z["detail_normal"] = tw.add(f"{src_key(m)}_{L['det'][c]}_hn", "normal", relief(lambda t=tex_, n=L["det"][c]: AL.decode(t, n)), cap=CAP["normal"])
                        z["detail_bump"] = 0.5 * max(w, 0.3)
                else:
                    z["detail"] = None
                    z["kind"] = "opaque" if o["kind"] in ("opaque", "detail") else o["kind"]
                materials[z["name"]] = z
    log(f"  materials {len(materials)}: " + ", ".join(f"{k} {sum(1 for o in materials.values() if o['kind'] == k)}"
                                                     for k in ("opaque", "detail", "cutout", "cutout_detail", "blend")))

    # ---------------------------------------------------------------- meshes
    groups = {}
    from .trees import wall_row
    trees_on = (d.get("settings") or {}).get("trees_3d") not in (False, "flat")
    rows = {}                  # solid walls with trees painted on them: never one 3D tree each (trees.wall_row)
    nflip = 0
    for o in d["objects"]:
        if o.get("deleted") or not o.get("render", True):
            continue
        mk = d["meshes"][o["mesh"]].get("material")
        if mk not in materials:
            continue
        p, idx, nrm, uv = pr.object_world(o)
        if not len(idx):
            continue
        P = to_h5(p, y_off)
        T = np.asarray(idx, np.int64).copy()
        N = dir_to_h5(nrm) if nrm is not None else None
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        if N is not None:
            if (np.einsum("ij,ij->i", fn, N[T].sum(1)) > 0).mean() < 0.5:
                T = T[:, [0, 2, 1]]
                nflip += 1
        else:
            T = T[:, [0, 2, 1]]
            N = flat_normals(P, T)
        U = np.asarray(uv, np.float64) if uv is not None else np.zeros((len(P), 2))
        if mk in ml_zones:
            # layered material: each triangle goes to the zone of the layer that dominates the mask at its UV centre
            if mk not in doms:                   # once per material: 4000 objects may share it
                L, mask, _ = ml_zones[mk]
                doms[mk] = AL.dominant(mask.astype(np.float32) / 255, L).astype(np.int8)
            dom = doms[mk]
            uvc = U[T].mean(1)
            mh, mw = dom.shape
            zc = dom[np.floor(np.mod(uvc[:, 1], 1.0) * mh).astype(np.int64).clip(0, mh - 1),
                     np.floor(np.mod(uvc[:, 0], 1.0) * mw).astype(np.int64).clip(0, mw - 1)]
            for c in np.unique(zc):
                zk = f"{mk}|{AL.CH[int(c)]}"
                if zk not in materials:
                    zk = mk
                Tc = T[zc == c]
                u_, inv = np.unique(Tc.ravel(), return_inverse=True)
                groups.setdefault(zk, []).append((P[u_], N[u_], U[u_], inv.reshape(-1, 3), o.get("cast_shadows", True)))
            continue
        n_ = stands.setdefault(mk, [0, 0])
        n_[0], n_[1] = n_[0] + len(T), n_[1] + (len(T) if is_stand(o) else 0)
        row = o.get("physics") == "WALL" and trees_on and wall_row(P, T)
        (rows if row else groups).setdefault(mk, []).append((P, N, U, T, o.get("cast_shadows", True)))
    if trees_on:
        trees_3d(groups, materials, main_fn, d, col, y_off, tw, log)
    for mk, L in rows.items():
        groups.setdefault(mk, []).extend(L)
    if trees_on:          # once, after all rows: inside the loop it ran again for every tree row (Brno: 10 times) and never without one
        grass_tufts(groups, materials, main_fn, ml_zones, ground, road, d, col, y_off, log)
    lift_dark(groups, materials, None, d, col, y_off, tw, log)
    lift_dark(groups, materials, ground, d, col, y_off, tw, log)
    coarse_grain(groups, materials, ground, d, col, y_off, tw, log)
    seen_from_the_track(groups, materials, d, col, y_off, log)
    tree_backs(groups, materials, log)
    tw.finish()
    meshes = []
    for key, parts in groups.items():
        mm = materials[key]
        dbl = mm["kind"] in ("cutout", "cutout_detail") and not mm.get("both_sides") and (d["materials"].get(key.split("|")[0]) or {}).get("two_sided", True)
        chunk, nv = [], 0
        for part in parts + [None]:
            need = len(part[0]) * (2 if dbl else 1) if part is not None else 0
            if part is not None and need > MAX_V:            # one huge piece: split by triangles
                P_, N_, U_, T_, sh_ = part
                for tt in np.array_split(T_, int(np.ceil(need / (MAX_V * 0.9)))):
                    u_, inv = np.unique(tt.ravel(), return_inverse=True)
                    parts.append((P_[u_], N_[u_], U_[u_], inv.reshape(-1, 3), sh_))
                continue
            if part is None or (chunk and nv + need > MAX_V):
                if chunk:
                    off = np.cumsum([0] + [len(c[0]) for c in chunk[:-1]])
                    P = np.concatenate([c[0] for c in chunk])
                    N = np.concatenate([c[1] for c in chunk])
                    U = np.concatenate([c[2] for c in chunk])
                    T = np.concatenate([c[3] + o_ for c, o_ in zip(chunk, off)])
                    if dbl:
                        n0 = len(P)
                        P, N, U = np.vstack([P, P]), np.vstack([N, -N]), np.vstack([U, U])
                        T = np.vstack([T, T[:, [0, 2, 1]] + n0])
                    nm = re.sub(r'[^A-Za-z0-9_]', '_', key.split('::')[-1])[:40]
                    if 2 * stands.get(key, (0, 0))[1] > stands.get(key, (1, 0))[0] and not EDITOR_STAND.search(nm):
                        nm = f"grandstand_{nm}"[:40]                    # the Track Line Editor finds grandstands by the object's name
                    meshes.append(dict(name=f"{nm}_{len(meshes)}", mat=key,
                                       pos=P.astype(np.float32), nrm=N.astype(np.float32), tan=tangents_w(P, N, U, T).astype(np.float32),
                                       uv=U.astype(np.float32), uv1=np.c_[P[:, 0], P[:, 2]].astype(np.float32), tri=T.astype(np.int64),
                                       shadows=any(c[4] for c in chunk)))
                chunk, nv = [], 0
            if part is not None:
                chunk.append(part)
                nv += need
    nverts = sum(len(x["pos"]) for x in meshes)
    log(f"  meshes {len(meshes)}, {nverts} verts, {sum(len(x['tri']) for x in meshes)} tris (winding fixed on {nflip} pieces), "
        f"{len(tw.kinds)} textures ({tw.n_new} new) in {time.time() - t0:.0f} s")
    if nverts > 8_000_000:
        log(f"  WARNING: {nverts / 1e6:.1f} M vertices (stock Heat 5 tracks ~3 M; St. Pete ran with 7.4 M): hide or delete heavy scenery")
    os.makedirs(vis, exist_ok=True)
    pickle.dump(meshes, open(os.path.join(vis, "meshes.pkl"), "wb"), protocol=4)
    materials = {k: v for k, v in materials.items() if k in groups}       # zones replace their layered parent; unused ones stay out
    used = {s for o in materials.values() for s in (o["main"], o["normal"], o["ms"], o["detail"], o["emis"], o.get("detail_normal"), o.get("black")) if s}
    json.dump(dict(materials=materials, textures={k: v for k, v in tw.kinds.items() if k in used}),
              open(os.path.join(vis, "materials.json"), "w"), indent=0)
    return dict(meshes=len(meshes), verts=nverts, textures=len(used))


def trees_3d(groups, materials, main_fn, d, col, y_off, tw, log):
    """The flat trees near the track become 3D ones (trees.py), in place: groups and materials gain one material per tree picture."""
    from . import trees as TR
    parts = {}
    for k in groups:
        mm, src = materials[k], d["materials"].get(k) or {}
        text = " ".join(str(x or "") for x in (k, src.get("texture"), src.get("shader"), mm["main"]))
        if mm["kind"] == "cutout" and k in main_fn and (src.get("shader") or "").lower() != "ksgrass" and TR.NAME.search(text) \
                and not TR.NOT.search(k.split("::")[-1]):
            parts[k] = groups[k]
    pts = (d.get("line") or {}).get("points") or []
    route = to_h5(np.asarray(pts, np.float64)[:, :3], y_off) if len(pts) > 2 else col["road_v"]
    if not parts or not len(route):
        return
    img = {}

    def picture(k):
        if k not in img:
            img.clear()                      # one at a time: a 4096 picture is 268 MB in floats
            img[k] = main_fn[k]()
        return img[k]
    rest, new = TR.convert(parts, route, picture, log=log)
    for k in parts:
        if k in rest:
            groups[k] = rest[k]
        else:
            del groups[k]
    for i, (k, model, g) in enumerate(new):
        name = f"{k}|3d{i}"
        o = dict(materials[k])
        o.update(name=name, kind="cutout", both_sides=True, glossiness=0.05, matt=True, detail=None, emis=None, emis_col=[0, 0, 0])
        o["main"] = tw.add(f"{materials[k]['main']}_tree3d_{TR.VERSION}_{'_'.join(str(x) for x in model.key[1:])}", "albedo_a", lambda m=model: m.sheet, alpha_test=True,
                           foliage=True)
        o["normal"] = tw.add("TS_flat_normal", "normal", lambda: np.dstack([np.ones((4, 4)), np.full((4, 4), 0.5), np.zeros((4, 4)),
                                                                              np.full((4, 4), 0.5)]).astype(np.float32))
        o["ms"] = tw.add("TS_mg05", "mg", lambda: np.dstack([np.zeros((4, 4, 3)), np.full((4, 4), 0.05)]).astype(np.float32))
        o["black"] = tw.add("TS_black", "mg", lambda: np.zeros((4, 4, 4), np.float32))
        materials[name] = o
        groups[name] = g


def src_key(m):
    s = m.get("source") or {}
    k = f"{s.get('file', '')}_{s.get('name', '')}"
    cs = m.get("csp") or {}
    if cs.get("tex") or cs.get("shader") or cs.get("props"):         # CSP-changed textures / values: their own cached art
        import hashlib, json as _j
        k += "_csp" + hashlib.sha1(_j.dumps(cs, sort_keys=True).encode()).hexdigest()[:8]
    return k


LUM = np.array([0.2126, 0.7152, 0.0722])


def grass_tufts(groups, materials, main_fn, ml_zones, ground, road, d, col, y_off, log):
    """The upright grass near the track: short tufts instead of long strips (trees.tufts), in the tone of the grass they stand in (AC's grass
    shader takes its shade from the ground; drawn plainly the strips stand out pale)."""
    from . import trees as TR
    grass = {k: g for k, g in groups.items() if materials[k]["kind"] == "cutout" and k in main_fn and "|" not in k
             and ((d["materials"].get(k) or {}).get("shader") or "").lower() == "ksgrass"}
    if not grass:
        return
    pts = (d.get("line") or {}).get("points") or []
    route = to_h5(np.asarray(pts, np.float64)[:, :3], y_off) if len(pts) > 2 else col["road_v"]
    if len(route):
        groups.update(TR.tufts(grass, route, log=log, road=TR.on_road(col["road_v"], col["road_t"]) if "road_t" in col else None))
    else:
        return
    # the ground they stand in: the green ground with the largest area within 40 m of the racing line
    from scipy.spatial import cKDTree
    near = cKDTree(route[:, [0, 2]])
    size = {}
    for k, g in groups.items():
        b = k.split("|")[0]
        if b in ground and b not in road:
            for P, _, _, T, _ in g:
                by = near.query(P[T].mean(1)[:, [0, 2]], distance_upper_bound=40.0)[0] < 40.0
                T = T[by]
                size[b] = size.get(b, 0) + float(np.abs(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 1]).sum())
    tone = None
    for k in sorted(size, key=lambda x: -size[x])[:8]:
        if k in ml_zones:
            c = AL.bake(ml_zones[k][2], ml_zones[k][0], cap=256)
        elif k in main_fn:
            c = main_fn[k]()[::4, ::4, :3]
        else:
            continue
        c = srgb_to_lin(c.reshape(-1, 3)).mean(0)
        if c[1] > 1.05 * c[0] and c[1] > 1.2 * c[2]:
            tone = c
            break
    if tone is None:
        return
    for k in grass:
        a = main_fn[k]()[::2, ::2]
        w = a[..., 3] > 0.5
        if w.sum() < 50:
            continue
        own = srgb_to_lin(a[..., :3][w]).mean(0)
        # as bright as that ground, in its own hue (blades catch a little more light), never brighter than its own picture
        c = np.full(3, np.clip(1.15 * tone @ LUM / max(own @ LUM, 1e-3), 0.1, 1.0))
        materials[k]["color"] = [float(x) for x in lin_to_srgb(c)] + [1.0]


ROAD_MIN = 0.06               # what asphalt reflects at least, linear (ROAD_LIN's lower end; Long Beach's texture has 0.011, Road America 0.019)


GRASS_MIN = 0.055             # the same for grass (Road America's has 0.024, Five Flags' 0.010; mown grass is 0.05-0.1)


def lift_curve(m, least=ROAD_MIN):
    """The factor on a surface's dark tones that brings its usual brightness m to least (1 = leave it)."""
    return float(np.clip(1 + (least / max(m, 1e-4) - 1) * (1 + (m / 0.08) ** 2), 1.0, 7.0))


def calm(ln, dark, g, most=0.4):
    """Evens out the fine structure of a texture which was made much lighter (ln: linear colours): what hardly shows in a near black picture
    glares at five times the light (Bristol's night dirt looked like scales). Only what is rougher than `most` (spread of the natural
    logarithm), only from g 1.5 up, and never the paint (not dark)."""
    from scipy.ndimage import gaussian_filter
    if g <= 1.5 or not dark.any():
        return ln
    w = dark[..., 0].astype(np.float32)
    y = ln @ LUM
    e = np.log(np.maximum(y, 2e-3))
    r = max(y.shape[0], y.shape[1]) / 40
    flat = gaussian_filter(e * w, r, mode="wrap") / np.maximum(gaussian_filter(w, r, mode="wrap"), 1e-3)
    d = (e - flat) * w
    sd = float(np.sqrt((d ** 2).sum() / w.sum()))
    if sd <= most:
        return ln
    want = np.exp(flat + d * (most / sd))
    want *= (y * w).sum() / max(float((want * w).sum()), 1e-6)                  # as bright on the whole as before
    hue = (ln * w[..., None]).sum((0, 1)) / max(float((y * w).sum()), 1e-6)     # black specks have no colour of their own: the surface's
    own = np.clip(y / 0.03, 0, 1)[..., None]
    new = want[..., None] * (ln / np.maximum(y, 1e-5)[..., None] * own + hue * (1 - own))
    return np.where(dark, new, ln)


def lifted(make, g, even=True):
    """dark tones x g, light ones (paint, kerbs) as they are; steadily rising, so what was lighter stays lighter"""
    def f():
        a = np.array(make(), np.float32)
        ln = srgb_to_lin(np.clip(a[..., :3], 0, 1))
        y = (ln @ LUM)[..., None]
        k = 1 + (g - 1) / (1 + (y / 0.08) ** 2)
        ln = calm(ln * k, y < 0.15, g) if even else ln * k
        # a dark texture's colour is stronger than the surface's (Five Flags' grass turned neon green): the more light, the more it is evened out
        grey = 0.35 * (1 - 1 / k)
        a[..., :3] = lin_to_srgb(np.clip(ln * (1 - grey) + (ln @ LUM)[..., None] * grey, 0, 1))
        return a
    return f


def seen_there(C, N, back, k, near, at_once=3_000_000):
    """Which of the points k (-> positions in k) have, within near of them, a face that shows from both sides or one that looks the other way.
    Never more than at_once neighbours in the memory: where thousands of tiny faces stand in one spot, all of them listed for each other
    took more than 9 GB (Zolder 2017, 2026-12-24)."""
    from scipy.spatial import cKDTree
    yes = np.zeros(len(k), bool)
    if back.any():
        yes = cKDTree(C[back]).query(C[k], distance_upper_bound=near)[0] <= near
    one = np.where(~back)[0]                                 # the others can only count by the way they look
    if not len(one):
        return np.where(yes)[0]
    tree, No = cKDTree(C[one]), N[one]
    few = min(12, len(one))
    left = np.where(~yes)[0]
    for a in range(0, len(left), 50000):                     # the nearest few settle nearly all
        i = left[a:a + 50000]
        dist, j = tree.query(C[k[i]], k=np.arange(1, few + 1), distance_upper_bound=near)
        ok = np.isfinite(dist)
        yes[i] = (ok & (np.einsum("ijk,ik->ij", No[np.where(ok, j, 0)], N[k[i]]) < -0.3)).any(1)
    left = np.where(~yes)[0]
    if not len(left):
        return np.where(yes)[0]
    many = tree.query_ball_point(C[k[left]], near, return_length=True)
    left, many = left[many > few], many[many > few]
    a = 0
    while a < len(left):
        b = a + max(1, int(np.searchsorted(np.cumsum(many[a:a + 100000]), at_once, "right")))
        got = tree.query_ball_point(C[k[left[a:b]]], near)
        row = np.repeat(np.arange(len(got)), [len(g) for g in got])
        hits = (No[np.concatenate([np.asarray(g, np.int64) for g in got])] * N[k[left[a:b]]][row]).sum(1) < -0.3
        yes[left[a:b]] = np.bincount(row, hits, minlength=len(got)) > 0
        a = b
    return np.where(yes)[0]


def back_side(P, U, T, pick):
    """Triangles `pick` of a mesh are going to be drawn from behind as well -> (triangles, texture coordinates) for that:
    with the other half of each rectangle (half a sign stood in the air), and the picture turned round, so that writing reads right."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    # one number per place and texture coordinate: pieces that only share a place are different pictures
    _, v = np.unique(np.c_[np.round(P, 3), np.round(U, 4)], axis=0, return_inverse=True)
    v = v.ravel()[T]
    e = np.sort(np.stack([v, np.roll(v, -1, 1)], 2).reshape(-1, 2), axis=1)
    _, e = np.unique(e, axis=0, return_inverse=True)
    e = e.ravel().reshape(-1, 3)
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    pick = np.unique(pick)
    # the other half lies across the longest edge
    long = np.linalg.norm(P[np.roll(T[pick], -1, 1)] - P[T[pick]], axis=2).argmax(1)
    of = dict(zip(e[pick, long].tolist(), pick.tolist()))
    more = [j for j in np.where(np.isin(e, list(of)).any(1))[0] if any(q in of and n[j] @ n[of[q]] > 0.9999 for q in e[j].tolist())]
    pick = np.unique(np.r_[pick, np.asarray(more, pick.dtype)])
    t, w = T[pick], v[pick]
    U = np.array(U, copy=True)
    m = len(t)
    part = connected_components(coo_matrix((np.ones(w.size), (np.repeat(np.arange(m), 3), m + w.ravel())), (m + int(v.max()) + 1,) * 2), directed=False)[1][:m]
    part = np.unique(part, return_inverse=True)[1]
    for k in range(part.max() + 1):
        q = t[part == k]
        # which way does the picture run along the wall? how far u and v change over the horizontal edges
        a, b = q, np.roll(q, -1, 1)
        d, w = P[b] - P[a], np.abs(U[b] - U[a])
        flat = np.abs(d[..., 1]) < 0.3 * np.linalg.norm(d, axis=2)
        c = 1 if w[flat][:, 1].sum() > w[flat][:, 0].sum() else 0
        x = np.unique(q)
        U[x, c] = U[x, c].min() + U[x, c].max() - U[x, c]
    return t, U


def seen_from_the_track(groups, materials, d, col, y_off, log, reach=45.0, near=0.9):
    """Every wall a car can hit must be seen from the car. Heat 5 draws a face from its front only, while the walls are solid from both
    sides: a barrier whose drawn faces all look away from the track is an invisible wall (every NR2003 track imported until 1.0.10 had
    them along one side; some AC tracks have a few). Such faces get a second one that looks the other way.
    Only upright faces near the racing line or the pit lane that lie on a solid wall, and only where no face there looks at the track."""
    from scipy.spatial import cKDTree
    way = [to_h5(np.asarray(q, np.float64)[:, :3], y_off) for q in ((d.get("line") or {}).get("points") or [], (d.get("pit") or {}).get("lane") or [])
           if len(q) > 2]
    WV, WT = np.asarray(col.get("wall_v", ()), np.float64).reshape(-1, 3), np.asarray(col.get("wall_t", ()), np.int64).reshape(-1, 3)
    if not way or not len(WT):
        return 0
    from .walls import _split
    way = np.concatenate(way)
    line = cKDTree(way[:, [0, 2]])
    W = WV[WT]
    W = W[line.query(W.mean(1)[:, [0, 2]])[0] < reach + 10]
    if not len(W):
        return 0
    solid = cKDTree(_split(W, 1.0)[0].mean(1))
    todo, C, N, back, S = [], [], [], [], []
    for key, parts in groups.items():
        mm = materials[key]
        if mm.get("matt") and mm["kind"].startswith("cutout"):                  # leaves and grass
            continue
        both = mm.get("both_sides") or (mm["kind"] in ("cutout", "cutout_detail") and (d["materials"].get(key.split("|")[0]) or {}).get("two_sided", True))
        for part in parts:
            P, T = np.asarray(part[0], np.float64), np.asarray(part[3])
            if not len(T):
                continue
            t = P[T]
            t_ = np.where(line.query(t.mean(1)[:, [0, 2]])[0] < reach + np.linalg.norm(t - t.mean(1, keepdims=True), axis=2).max(1))[0]
            n = np.cross(t[t_, 1] - t[t_, 0], t[t_, 2] - t[t_, 0])
            ln = np.linalg.norm(n, axis=1)
            ok = (ln > 1e-6) & (np.abs(n[:, 1]) < 0.7 * ln)
            t_, n = t_[ok], n[ok] / ln[ok, None]
            if not len(t_):
                continue
            q, src = _split(t[t_], 1.0)                                         # looked at piece by piece: faces can be 100 m long
            C.append(q.mean(1)); N.append(n[src]); back.append(np.full(len(q), bool(both)))
            S.append(np.stack([np.full(len(q), len(todo)), t_[src]], 1)); todo.append((key, part))
    if not C:
        return 0
    C, N, back, S = np.concatenate(C), np.concatenate(N), np.concatenate(back), np.concatenate(S)
    hit = solid.query(C, distance_upper_bound=near)[0] < near
    C, N, back, S = C[hit], N[hit], back[hit], S[hit]
    if not len(C):
        return 0
    # is there track behind the face (the side it can't be seen from)?
    far, j = line.query((C - N * 12.0)[:, [0, 2]])
    v = way[j] - C
    v[:, 1] = 0.0
    far = np.linalg.norm(v, axis=1)
    behind = (far < reach) & (np.einsum("ij,ij->i", v, N) < -0.15 * far) & ~back
    if not behind.any():
        return 0
    # ... and nothing drawn right there that looks that way
    k = np.where(behind)[0]
    lone = np.ones(len(k), bool)
    # one piece per 0.1 m and direction speaks for the others there (half of Zolder's 3.9 M pieces are copies of another)
    c = np.c_[np.floor(C / 0.1), np.round(N / 0.1), back].astype(np.int64)
    c -= c.min(0)
    w = c.max(0) + 1
    if np.prod(w.astype(float)) < 1.8e19:
        h = np.zeros(len(c), np.uint64)
        for i in range(c.shape[1]):
            h = h * np.uint64(w[i]) + c[:, i].astype(np.uint64)
        _, first, inv = np.unique(h, return_index=True, return_inverse=True)
        q, at = np.unique(inv[k], return_inverse=True)
        yes = np.zeros(len(q), bool)
        yes[seen_there(C[first], N[first], back[first], q, near)] = True
        lone = ~yes[at]
    else:
        lone[seen_there(C, N, back, k, near)] = False
    add = np.unique(S[k[lone]], axis=0)
    for i in np.unique(add[:, 0]):
        key, part = todo[int(i)]
        P, Nr, U, T = part[:4]
        t, U = back_side(np.asarray(P, np.float64), np.asarray(U), np.asarray(T), add[add[:, 0] == i, 1])
        u_, inv = np.unique(t.ravel(), return_inverse=True)
        groups[key].append((np.asarray(P)[u_], -np.asarray(Nr)[u_], U[u_], inv.reshape(-1, 3)[:, [0, 2, 1]], *part[4:]))
    if len(add):
        log(f"  walls: {len(add)} faces a car could hit but not see (they only showed from behind) are drawn from the track side too")
    return len(add)


def tree_backs(groups, materials, log):
    """NR2003's rows of trees are sheets, some in two halves: the crowns with a cut out outline and the solid lower part. Cut out pictures are
    drawn from both sides, solid ones from their front only: from behind the crowns hung in the air (Rouen). Solid sheets with a tree picture
    get a back as well, unless something is drawn there that looks that way."""
    from .trees import NAME
    keys = [k for k in groups if ".mip" in k.lower() and NAME.search(k) and materials[k]["kind"] in ("opaque", "detail") and not materials[k]["road"]]
    if not keys:
        return 0

    def faces(part):
        t = np.asarray(part[0], np.float64)[np.asarray(part[3])]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ln = np.linalg.norm(n, axis=1)
        return t.mean(1), n / np.maximum(ln, 1e-9)[:, None], (ln > 1e-6) & (np.abs(n[:, 1]) < 0.7 * ln)
    at = lambda c, n: list(map(tuple, np.c_[np.round(c / 0.1), np.round(n)].astype(np.int64)))
    there = set()
    for k in groups:
        if ".mip" in k.lower():
            for part in groups[k]:
                if len(part[3]):
                    c, n, up = faces(part)
                    there.update(at(c[up], n[up]))
    count = 0
    for k in keys:
        for part in list(groups[k]):
            if not len(part[3]):
                continue
            c, n, up = faces(part)
            up = np.where(up)[0]
            T = np.asarray(part[3])[[i for i, q in zip(up, at(c[up], -n[up])) if q not in there]]
            if len(T):
                u_, inv = np.unique(T.ravel(), return_inverse=True)
                groups[k].append((np.asarray(part[0])[u_], -np.asarray(part[1])[u_], np.asarray(part[2])[u_], inv.reshape(-1, 3)[:, [0, 2, 1]], *part[4:]))
                count += len(T)
    if count:
        log(f"  trees: {count} solid faces of tree rows are drawn from both sides (from behind only the crowns were seen)")
    return count


def lift_dark(groups, materials, ground, d, col, y_off, tw, log):
    """AC draws its near black road textures lighter with its own exposure. Under Heat 5's light they'd be black holes in which no detail
    shows: one curve for every road surface of the track, from what the road by the racing line is mostly like.
    ground: the same for the ground beside the road instead, from what its grass is mostly like."""
    use = lambda k, o: (o["road"] if ground is None else k.split("|")[0] in ground and not o["road"]) and o["kind"] in ("opaque", "detail") and o["main"] in tw.makes
    reach, least = (8.0, ROAD_MIN) if ground is None else (40.0, GRASS_MIN)
    from scipy.spatial import cKDTree
    pts = (d.get("line") or {}).get("points") or []
    route = to_h5(np.asarray(pts, np.float64)[:, :3], y_off) if len(pts) > 2 else col["road_v"]
    if not len(route):
        return
    near = cKDTree(route[:, [0, 2]])
    area = {}
    for k, g in groups.items():
        o = materials[k]
        if use(k, o):
            for P, _, _, T, _ in g:
                T = T[near.query(P[T].mean(1)[:, [0, 2]], distance_upper_bound=reach)[0] < reach]
                area[o["main"]] = area.get(o["main"], 0) + float(np.abs(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 1]).sum())
    if not area:
        return
    top, tone = [], []
    for s in sorted(area, key=lambda s: -area[s])[:4 if ground is None else 8]:
        c = srgb_to_lin(np.clip(tw.makes[s]()[::4, ::4, :3], 0, 1)).reshape(-1, 3)
        r = c.mean(0)
        if ground is None or (r[1] > 0.93 * r[0] and r[2] < 0.8 * r[1]) or r @ LUM < 0.03:      # grass (Hickory's is a near black brown), not sand or concrete
            top.append(s)
            tone.append(float(np.median(c @ LUM)))
    if not top:
        return
    order = np.argsort(tone)
    w = np.cumsum([area[top[i]] for i in order])
    m = tone[order[int(np.searchsorted(w, w[-1] / 2))]]
    g = round(lift_curve(m, least), 1)
    if g < 1.1:
        return
    new = {}
    for k in groups:
        o = materials[k]
        if ground is not None and o["kind"] == "cutout" and ((d["materials"].get(k) or {}).get("shader") or "").lower() == "ksgrass":
            c = srgb_to_lin(np.asarray(o["color"][:3], np.float64)) * (1 + (g - 1) / (1 + (m / 0.08) ** 2))      # the blades follow their ground
            o["color"] = [float(x) for x in lin_to_srgb(np.clip(c, 0, 1))] + [1.0]
        if use(k, o):
            s = o["main"]
            if s not in new:
                new[s] = tw.add(f"lift4_{g:.1f}_{s}", make=lifted(tw.makes[s], g, ground is None), **tw.args[s])
            o["main"] = new[s]
    what = "road" if ground is None else "grass"
    log(f"  {what}: its texture reflects {100 * m:.1f}% of the light, near black in Heat 5: dark tones x {g:.1f} on {len(new)} {what} textures")


BIG_M, BIG_MAX = 5.0, 14      # m: about one repeat of a surface's large tile; how many surfaces get one (4 MB of texture each)


def coarse_grain(groups, materials, ground, d, col, y_off, tw, log):
    """The surfaces most of the ground by the racing line is made of get their detail on a large tile: the track's own grain n x n times with
    the same grain at 2 or 3 larger sizes over it. AC's asphalt grain is millimetres wide, so a few metres ahead it averages out to one flat
    grey; the larger sizes are what stays visible down the road."""
    from scipy.spatial import cKDTree
    pts = (d.get("line") or {}).get("points") or []
    route = to_h5(np.asarray(pts, np.float64)[:, :3], y_off) if len(pts) > 2 else col["road_v"]
    if not len(route):
        return
    near = cKDTree(route[:, [0, 2]])
    area = {}
    for k, g in groups.items():
        o = materials[k]
        if k.split("|")[0] not in ground or o["kind"] != "detail" or o["detail"] not in tw.makes:
            continue
        for P, _, _, T, _ in g:
            T = T[near.query(P[T].mean(1)[:, [0, 2]], distance_upper_bound=15.0)[0] < 15.0]
            area[k] = area.get(k, 0) + float(np.abs(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])[:, 1]).sum()) / 2
    done = 0
    for k in sorted((k for k in area if area[k] > 200), key=lambda k: -area[k])[:BIG_MAX]:
        o = materials[k]
        st = abs(o["detail_st"][0])
        if not st or abs(o["detail_st"][1]) != st:
            continue
        one = (1.0 if o["uvsec"] else ground[k.split("|")[0]] * 10.24) / st      # m per repeat
        if one > 9:
            continue
        n = int(np.clip(2 ** np.round(np.log2(BIG_M / one)), 2, 8))
        for slot, kind in (("detail", "detail"), ("detail_normal", "normal")):
            s = o.get(slot)
            if s in tw.makes:
                o[slot] = tw.add(f"big{n}_{s}", kind, big_tile(tw.makes[s], n, kind == "normal", tw.makes[o["detail"]] if kind == "normal" else None),
                                 cap=2048, hold=0.15 if kind == "detail" else 0.0)
        o["detail_st"] = [x / n for x in o["detail_st"][:2]] + list(o["detail_st"][2:])
        done += 1
    log(f"  ground detail: {done} surfaces by the racing line got a larger tile of their own grain")


def big_tile(make, n, normal, _=None, size=2048):
    """make() n x n times on one tile, with its own grain once and twice over the whole tile on top (see coarse_grain)"""
    def f():
        a = np.clip(make(), 0, 1).astype(np.float32)
        S = min(size, max(a.shape[0], a.shape[1]) * n)
        c = S // n
        fit = lambda im, w: np.asarray(Image.fromarray((im * 255 + 0.5).astype(np.uint8), "RGBA").resize((w, w), Image.LANCZOS), np.float32) / 255
        t = np.tile(fit(a, c), (n, n, 1))
        if normal:                                                              # x in alpha, y in green (normal_img)
            wide = fit(a, S)
            for i in (1, 3):
                t[..., i] = np.clip(t[..., i] + 0.5 * (wide[..., i] - wide[..., i].mean()), 0, 1)
            return t
        r = srgb_to_lin(t[..., :3])
        mean = r.mean((0, 1))
        for reps, amp, shift in ((1, 0.17, 0.0), (2, 0.14, 0.37)) if n > 2 else ((1, 0.17, 0.0),):
            g = fit(a, S // reps)[..., :3].mean(-1)
            g = gaussian_filter(g, 1.0 * n / reps / 2, mode="wrap")
            z = np.clip((g - g.mean()) / max(float(g.std()), 1e-4), -2.2, 2.2)
            z = np.roll(np.tile(z, (reps, reps)), int(shift * S), (0, 1))
            r *= (1 + amp * z)[..., None]
        r *= mean / np.maximum(r.mean((0, 1)), 1e-5)
        return np.dstack([lin_to_srgb(np.clip(r, 0, 1)), np.ones(r.shape[:2], np.float32)])
    return f


SELF_M = 3.0                     # m: one repeat of a self-made ground detail


def ground_materials(pr, road):
    """{material: cm per texel} of the surfaces that lie on the ground: road-class ones and every opaque material with 300 m2 or more, most of it
    level. Backdrop land (coarser than a metre a texel) is not: nobody gets near it."""
    acc = {}
    for o in pr.d["objects"]:
        if o.get("deleted") or not o.get("render", True):
            continue
        k = pr.d["meshes"][o["mesh"]].get("material")
        m = pr.d["materials"].get(k) or {}
        if not k or m.get("alpha", "opaque") != "opaque":
            continue
        P, T, _, U = pr.object_world(o)
        if not len(T) or U is None:
            continue
        T = np.asarray(T, np.int64)
        f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        U = np.asarray(U, np.float64)
        a, b = U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]
        x = acc.setdefault(k, np.zeros(3))
        x += [np.linalg.norm(f, axis=1).sum() / 2, np.abs(f[:, 1]).sum() / 2, np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2]
    out = {}
    for k, (area, level, uv) in acc.items():
        if level < 0.8 * area or (k not in road and area < 300):
            continue
        cm = 100 * float(np.sqrt(area / max(uv, 1e-9))) / 1024                   # as if the picture were 1024 wide: a scale, not a measurement
        if cm < 100 or k in road:
            out[k] = cm
    return out


def _now(a):
    """a picture, or the function that reads it"""
    return a() if callable(a) else a


def gloss_img(a_, sm):
    """AC's txMaps -> smoothness in alpha: the material's own value on average, more and less where the map says so"""
    def f():
        a = _now(a_)
        r = np.sqrt(np.clip(a[..., 0] * a[..., 1], 0, 1))
        r = np.ones_like(r) if r.mean() < 0.02 else np.clip(r / r.mean(), 0, 3)
        z = np.full_like(r, SPEC)
        return np.dstack([z, z, z, np.clip(sm * r, 0, 0.85)]).astype(np.float32)
    return f


def relief(a, normal=0.16):
    """a normal map out of a detail picture: its light grains stand up, the dark gaps lie low (tiles like the picture does)"""
    def f():
        from scipy.ndimage import gaussian_filter
        h = gaussian_filter(_now(a)[..., :3].mean(-1), 0.7, mode="wrap")
        dx, dy = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0)
        k = normal / max(float(np.sqrt((dx ** 2 + dy ** 2).mean() / 2)), 1e-5)
        x, y = np.clip(-dx * k, -0.8, 0.8), np.clip(-dy * k, -0.8, 0.8)
        return normal_img(np.dstack([x * 0.5 + 0.5, y * 0.5 + 0.5, np.ones_like(x), np.ones_like(x)]))()
    return f


def without_paint(c):
    """A road picture with its painted lines filled from the plain asphalt beside them. As a small repeating tile they would run all over the
    road (Rouen: white dashes every 1.5 m). c: h x w x 3, 0..1; the same array when there is no paint."""
    from scipy.ndimage import binary_dilation, binary_opening
    g = c.mean(-1)
    m = float(np.median(g))
    paint = binary_opening(g > max(1.45 * m, m + 0.1), np.ones((2, 2)))
    if not 0.0005 < paint.mean() < 0.25:                                        # none; or a rough picture whose light parts are no lines
        return c
    n = max(c.shape[0] // 128, 1)
    paint = binary_dilation(paint, np.ones((3, 3)), iterations=n + 1)
    if paint.mean() > 0.6:
        return c
    c, left = c.copy(), paint.copy()
    for k in (0.11, 0.19, 0.31, 0.43, 0.07):
        for ax in (1, 0):
            j = int(k * c.shape[ax]) or 1
            ok = left & ~np.roll(paint, j, ax)
            c[ok] = np.roll(c, j, ax)[ok]
            left &= ~ok
    c[left] = np.median(c[~paint], 0)
    return c


def self_detail(make, w, normal=False, lines=False):
    """The fine structure of a ground picture as a tile: its middle part without the large shades, edges blended so that it repeats.
    lines: painted lines are taken out first."""
    def f():
        from scipy.ndimage import gaussian_filter
        a = make()
        n = min(512, a.shape[0], a.shape[1])
        y, x = (a.shape[0] - n) // 2, (a.shape[1] - n) // 2
        c = a[y:y + n, x:x + n, :3].astype(np.float32)
        if lines:
            c = without_paint(c)
        c = np.clip(c / np.maximum(gaussian_filter(c, (n / 24, n / 24, 0), mode="nearest"), 0.02), 0.2, 3)
        r = np.linspace(0, 1, n, endpoint=False)
        r = np.clip(np.abs(r - 0.5) * 2, 0, 1) ** 3                              # 1 at the edges: there the half-shifted copy shows
        e = np.maximum(r[:, None], r[None, :])[..., None]
        c = c * (1 - e) + np.roll(c, (n // 2, n // 2), (0, 1)) * e
        c = np.dstack([c / 3, np.ones(c.shape[:2], np.float32)])
        if not normal:
            sd = float((c[..., :3].mean(-1) * 3).std())
            return grain(c, min(w * 0.22 / max(sd, 0.02), 2.5))()
        return relief(c)()
    return f


def grain(g_rgba, w):
    """MULX2 grain around 1.0 (Laguna Seca ls_visual grain_job): AC's colour factor in sRGB is 1 + w (g / mean(g) - 1); linear ~ ^2.2;
    Standard multiplies detail x 4.59 in a linear project, so the mean maps to neutral."""
    def f():
        g = _now(g_rgba)[..., :3]
        fs = np.clip(1 + w * (g / np.maximum(g.mean((0, 1)), 1e-2) - 1), 0, None)      # each channel round its own mean: the colour stays
        lin = fs ** 2.2
        r = np.clip(lin / np.maximum(lin.mean((0, 1)), 1e-4), 0, 4) / DOUBLE
        return np.dstack([lin_to_srgb(r), np.ones(r.shape[:2], r.dtype)])
    return f


def _sample(im, u, v):
    h, w = im.shape[:2]
    x, y = u * w - 0.5, v * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0, y0, x1, y1 = x0 % w, y0 % h, (x0 + 1) % w, (y0 + 1) % h
    return im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x1] * fx * (1 - fy) + im[y1, x0] * (1 - fx) * fy + im[y1, x1] * fx * fy


def ml_bake(tex, tx, p, kimg, ok, is_road, cap=2048):
    """AC ksMultilayer colour without its fine grain (heat5-lagunaseca bake_job): base x sum(mask_c x value_c) x magicMult, value_c =
    the detail's mean, or one corner texel when its tiling multiplier is 0 (AC samples uv x 0)."""
    def f():
        base = kimg(tex, tx["txDiffuse"])
        mask = kimg(tex, tx["txMask"])
        w = min(cap, max(base.shape[1], mask.shape[1]))
        h = min(cap, max(base.shape[0], mask.shape[0]))
        vv, uu = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
        col = _sample(base, uu, vv)[..., :3]
        mk = _sample(mask, uu, vv)
        acc = np.zeros_like(col)
        for ci, c in enumerate("RGBA"):
            nm = tx.get("txDetail" + c)
            if ok(tex, nm):
                det = kimg(tex, nm)
                dv = det[[0, 0, -1, -1], [0, -1, 0, -1], :3].mean(0) if p.get("mult" + c, 0.0) == 0.0 else det[..., :3].mean((0, 1))
                acc += mk[..., ci:ci + 1] * dv
        col = np.clip(col * acc * p.get("magicMult", 1.0), 0, 1)
        if is_road:
            ln = srgb_to_lin(col)
            mean = float(ln.mean())
            tgt = float(np.clip(mean, *ROAD_LIN))
            col = lin_to_srgb(ln * (tgt / max(mean, 1e-5)))
        return np.dstack([col, np.ones(col.shape[:2], np.float32)])
    return f


def ml_main(tex, L, is_asph, is_road=False):
    """A layered material's colour without its fine detail (aclayers.bake); the main asphalt keeps Heat 5's stock road brightness."""
    def f():
        col = AL.bake(tex, L, cap=CAP["road"] if is_road else 2048)
        if is_asph:
            ln = srgb_to_lin(col)
            mean = float(ln.mean())
            col = lin_to_srgb(ln * (float(np.clip(mean, *ROAD_LIN)) / max(mean, 1e-5)))
        return np.dstack([col, np.ones(col.shape[:2], np.float32)])
    return f


def kn5_main(tex, diffuse, detail, alpha_src, kind, is_asph, kimg):
    """Main texture from the kn5 bytes: MultiMap colour = diffuse x lerp(mean(detail), 1, diffuse alpha) (heat5-lagunaseca multimap_job;
    the detail itself stays live as a MULX2 grain), _AT cut-out alpha from txNormal's alpha, alpha kept only for cut-out / blend."""
    def f():
        a = kimg(tex, diffuse).copy()
        if detail:
            dm = kimg(tex, detail)[..., :3].mean((0, 1))
            a[..., :3] = a[..., :3] * (dm + (1 - dm) * a[..., 3:4])
        if alpha_src:
            n = kimg(tex, alpha_src)
            if n.shape[:2] != a.shape[:2]:
                h, w = a.shape[:2]
                vv, uu = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
                n = _sample(n, uu, vv)
            a[..., 3] = n[..., 3]
        if kind not in ("cutout", "blend"):
            a[..., 3] = 1
        if is_asph:
            ln = srgb_to_lin(a[..., :3])
            mean = float(ln.mean())
            a[..., :3] = lin_to_srgb(ln * (float(np.clip(mean, *ROAD_LIN)) / max(mean, 1e-5)))
        return a
    return f


def normal_img(a_):
    def f():
        a = _now(a_)
        x, y = a[..., 0].copy(), a[..., 1].copy()
        return np.stack([np.ones_like(x), y, np.zeros_like(x), x], -1)
    return f
