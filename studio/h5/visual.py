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
from PIL import Image

from .. import paths
from ..importers.nr2003.mip import GLOW_PEAK
from .common import Ground, dir_to_h5, lin_to_srgb, pow2, srgb_to_lin, to_h5, write_dds, write_rgba
from .. import aclayers as AL
from ..core import teximg as TI

MAX_V = 65000
DOUBLE = 4.594794                   # Unity's MULX2 factor in a linear project
ROAD_LIN = (0.06, 0.09)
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

    def __init__(self, folder, log):
        self.folder, self.log = folder, log
        os.makedirs(folder, exist_ok=True)
        self.kinds = {}
        self.n_new = 0

    def add(self, key, kind, make, raw=False, cap=None, alpha_test=False, foliage=False):
        stem = re.sub(r"\W+", "_", key)[:60] + "_" + hashlib.md5(repr((key, kind, raw, cap, alpha_test)).encode()).hexdigest()[:8]
        if stem in self.kinds:
            return stem
        self.kinds[stem] = kind
        path = os.path.join(self.folder, stem + ".DDS")
        if not os.path.exists(path):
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
                write_dds(im.convert("RGB").convert("RGBA"), tmp, "DXT1")
            os.replace(tmp, path)
            self.n_new += 1
        return stem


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
        for q in c:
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


def build(pr, out_dir, log=print):
    t0 = time.time()
    d = pr.d
    meta = json.load(open(os.path.join(out_dir, "collision.json")))
    y_off = meta["y_off"]
    col = np.load(os.path.join(out_dir, "collision.npz"))
    vis = os.path.join(out_dir, "vis")
    tw = TexWriter(os.path.join(vis, "tex"), log)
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
            except Exception as e:
                log(f"  {src['file']}: {e} (plain textures)")
                kn5cache[f] = ({}, {})
        tex, mats = kn5cache[f]
        return tex, mats.get(src["name"])

    def kimg(tex, name):
        return np.asarray(TI.open_image(tex[name]).convert("RGBA"), np.float32) / 255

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

    materials = {}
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
            nm = tx.get("txNormal") if ok(tex, tx.get("txNormal")) else None
            # the colour straight from the kn5 at full resolution with AC's own rules, unless the user put in their own texture or
            # the sharper copies: the editor previews are downscaled with Pillow, which zeroes the colour wherever AC uses alpha as data
            # (MultiMap / multilayer masks), and MultiMap's colour is diffuse x lerp(detail, 1, diffuse alpha) (Brands' grass diffuse
            # is plain white: its colour is in the detail map)
            own = bool(rel) and (os.path.basename(rel).startswith("user_") or rel.replace("\\", "/").startswith("textures_hd/"))
            if not own and ok(tex, tx.get("txDiffuse")):
                L = AL.info(tex, km)
                if L:
                    # layered material (aclayers.py): the colour without the fine detail here; one zone per dominant layer below,
                    # each with its own live detail tiled over the ground
                    o["main"] = tw.add(f"{src_key(m)}_mlbake2{'_asph' if is_asph else ''}", "albedo", ml_main(tex, L, is_asph),
                                       raw=is_asph, cap=CAP["road"] if is_asph else 2048)
                    ml_zones[key] = (L, AL.decode(tex, L["mask"]), tex)
                else:
                    at = "_AT" in sh
                    if at and "MultiMap" in sh and kind == "opaque":
                        kind = o["kind"] = "cutout"      # AC alpha-tests the _AT MultiMap (Laguna Seca review)
                    det = tx.get("txDetail") if ("MultiMap" in sh and ok(tex, tx.get("txDetail")) and p.get("useDetail", 1.0) > 0) else None
                    alpha_src = tx.get("txNormal") if (at and "MultiMap" in sh and ok(tex, tx.get("txNormal"))) else None
                    k_ = "albedo_a" if kind in ("cutout", "blend") else "albedo"
                    o["main"] = tw.add(f"{src_key(m)}_kn5{'_mm' if det else ''}{'_at' if alpha_src else ''}_{kind}{'_asph' if is_asph else ''}", k_,
                                       kn5_main(tex, tx["txDiffuse"], det, alpha_src, kind, is_asph, kimg), raw=is_asph,
                                       cap=CAP["road"] if is_asph else None, alpha_test=kind == "cutout",
                                       foliage="tree" in sh.lower() or "grass" in sh.lower())
            if sh.startswith("ksMultilayer"):
                nm = None                 # txDetailNM is a detail normal map (tiled with the detail: the zones below), not a base normal
            elif "MultiMap" in sh and ok(tex, tx.get("txDetail")) and p.get("useDetail", 1.0) > 0:
                mu = p.get("detailUVMultiplier", 1.0)
                o["detail"] = tw.add(f"{src_key(m)}_{tx['txDetail']}_grain", "detail", grain(kimg(tex, tx["txDetail"]), 1.0))
                o["detail_st"] = [mu, mu, 0, 0]
            if nm:
                o["normal"] = tw.add(f"{src_key(m)}_{nm}_n", "normal", normal_img(kimg(tex, nm)), cap=CAP["normal"])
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
            o["detail"] = tw.add(f"{drel}_{st_.st_size}_grain", "detail", grain(_png(pr, drel), float(m.get("detail_strength", 0.8))))
            t_ = float(m.get("detail_tile_m", 4.0))
            o["detail_st"] = [1.0 / t_, 1.0 / t_, 0, 0]
            o["uvsec"] = 1.0
        if o["main"] is None:
            o["main"] = tw.add("TS_grey", "albedo", lambda: np.full((4, 4, 4), 0.5, np.float32))
        if o["normal"] is None:
            o["normal"] = tw.add("TS_flat_normal", "normal", lambda: np.dstack([np.ones((4, 4)), np.full((4, 4), 0.5), np.zeros((4, 4)),
                                                                                  np.full((4, 4), 0.5)]).astype(np.float32))
        sm = o["glossiness"]
        o["ms"] = tw.add(f"TS_mg{int(round(sm * 100)):02d}", "mg", lambda sm=sm: np.dstack([np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 4)),
                                                                                              np.full((4, 4), sm)]).astype(np.float32))
        if o["kind"] == "blend":
            o["detail"] = None
        if o["detail"]:
            o["kind"] = {"opaque": "detail", "cutout": "cutout_detail"}.get(o["kind"], o["kind"])
        materials[key] = o
        if key in ml_zones:
            L, mask, tex_ = ml_zones[key]
            for c in range(4):
                if not L["det"][c]:
                    continue
                z = dict(o)
                z["name"] = f"{key}|{AL.CH[c]}"
                mu = L["mult"][c]
                if mu > 0 and o["kind"] in ("opaque", "detail"):
                    w = round(AL.zone_share(mask, L, c), 2)
                    z["detail"] = tw.add(f"{src_key(m)}_{L['det'][c]}_zgrain{w:.2f}{'_asph' if is_asph else ''}", "detail",
                                         grain(AL.decode(tex_, L["det"][c]), max(w, 0.05)), raw=is_asph)
                    z["detail_st"] = [mu, mu, 0, 0]
                    z["uvsec"] = 1.0              # detail UVs = uv1 = world x / z in metres
                    z["kind"] = "detail"
                    if L["nm"]:
                        z["detail_normal"] = tw.add(f"{src_key(m)}_{L['nm']}_dn", "normal", normal_img(AL.decode(tex_, L["nm"])), cap=CAP["normal"])
                        z["detail_bump"] = 0.5
                else:
                    z["detail"] = None
                    z["kind"] = "opaque" if o["kind"] in ("opaque", "detail") else o["kind"]
                materials[z["name"]] = z
    log(f"  materials {len(materials)}: " + ", ".join(f"{k} {sum(1 for o in materials.values() if o['kind'] == k)}"
                                                     for k in ("opaque", "detail", "cutout", "cutout_detail", "blend")))

    # ---------------------------------------------------------------- meshes
    groups = {}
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
            L, mask, _ = ml_zones[mk]
            dom = AL.dominant(mask, L)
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
        groups.setdefault(mk, []).append((P, N, U, T, o.get("cast_shadows", True)))
    meshes = []
    for key, parts in groups.items():
        mm = materials[key]
        dbl = mm["kind"] in ("cutout", "cutout_detail") and (d["materials"].get(key.split("|")[0]) or {}).get("two_sided", True)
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
                    meshes.append(dict(name=f"{re.sub(r'[^A-Za-z0-9_]', '_', key.split('::')[-1])[:40]}_{len(meshes)}", mat=key,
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
    used = {s for o in materials.values() for s in (o["main"], o["normal"], o["ms"], o["detail"], o["emis"], o.get("detail_normal")) if s}
    json.dump(dict(materials=materials, textures={k: v for k, v in tw.kinds.items() if k in used}),
              open(os.path.join(vis, "materials.json"), "w"), indent=0)
    return dict(meshes=len(meshes), verts=nverts, textures=len(used))


def src_key(m):
    s = m.get("source") or {}
    k = f"{s.get('file', '')}_{s.get('name', '')}"
    cs = m.get("csp") or {}
    if cs.get("tex") or cs.get("shader") or cs.get("props"):         # CSP-changed textures / values: their own cached art
        import hashlib, json as _j
        k += "_csp" + hashlib.sha1(_j.dumps(cs, sort_keys=True).encode()).hexdigest()[:8]
    return k


def grain(g_rgba, w):
    """MULX2 grain around 1.0 (Laguna Seca ls_visual grain_job): AC's colour factor in sRGB is 1 + w (g / mean(g) - 1); linear ~ ^2.2;
    Standard multiplies detail x 4.59 in a linear project, so the mean maps to neutral."""
    def f():
        g = g_rgba[..., :3].mean(-1)
        fs = np.clip(1 + w * (g / max(g.mean(), 1e-4) - 1), 0, None)
        lin = fs ** 2.2
        r = np.clip(lin / max(lin.mean(), 1e-4), 0, 4) / DOUBLE
        s = lin_to_srgb(r)
        return np.dstack([s, s, s, np.ones_like(s)])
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


def ml_main(tex, L, is_asph):
    """A layered material's colour without its fine detail (aclayers.bake); the main asphalt keeps Heat 5's stock road brightness."""
    def f():
        col = AL.bake(tex, L, cap=CAP["road"] if is_asph else 2048)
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


def normal_img(a):
    def f():
        x, y = a[..., 0].copy(), a[..., 1].copy()
        return np.stack([np.ones_like(x), y, np.zeros_like(x), x], -1)
    return f
