"""Assetto Corsa layered materials (ksMultilayer, ksMultilayer_fresnel_nm, ksMultilayer_objsp), read from the kn5.

One material packs several surfaces: colour = txDiffuse x (mask.r x detailR + mask.g x detailG + mask.b x detailB + mask.a x detailA) x
magicMult. txDiffuse and txMask use the mesh UVs (on Kunos tracks a cross-section atlas: sand | grass | edge | tarmac stripes across
the width, repeated every metre along it). Each detail is tiled over the GROUND, world x / z in metres x multR / G / B / A (Spa: 0.8 =
one repeat per 1.25 m; the _objsp variant uses object space), so it is sharp and never stretched; a multiplier of 0 samples one
texel (a constant colour). Evidence for world tiling: the mesh UVs are ~20x anisotropic (u spans the atlas over tens of metres, v
1 per metre) while the multipliers are isotropic and metre-sized; tiling the detail over the mesh UVs is what smeared the road
("low res") in the first builds.

Used by: the importer (editor textures for the exact layer formula in the 3D view), the build (visual.py: zones per dominant layer,
each with its own live detail in world space).
"""
import io
import os
import re

import numpy as np
from PIL import Image

from .core import teximg as TI

CH = "RGBA"


def is_multilayer(shader):
    return (shader or "").startswith("ksMultilayer")


_bad = {}


def tex_ok(tex, name):
    """A texture that is there and can be read (an odd DDS kind or a cut-off file counts as missing: see core/teximg.py)."""
    if not (bool(name) and name in tex and bool(tex[name]) and not name.upper().startswith("NULL")):
        return False
    k = (id(tex[name]), len(tex[name]))
    if k not in _bad:
        if len(_bad) > 4096:
            _bad.clear()
        _bad[k] = TI.unreadable(tex[name])
    return not _bad[k]


def decode(tex, name):
    """Texture bytes -> float RGBA (h, w, 4), no premultiplying (AC uses alpha as data: mask weight, MultiMap blend factor)."""
    return np.asarray(TI.open_image(tex[name]).convert("RGBA"), np.float32) / 255


def info(tex, km):
    """Layer description of one kn5 material, or None when it is not a usable layered material.
    -> dict(base, mask, det[4] (texture name or None), mult[4], const[4] (rgb used when the layer has no live detail: the corner
    texel for mult 0, white when the layer has no texture), mean[4] (mean detail colour), magic, nm (txDetailNM or None), objsp)."""
    if not is_multilayer(km.get("shader")):
        return None
    tx = {k: v[1] for k, v in km["textures"].items()}
    p = km["props"]
    if not tex_ok(tex, tx.get("txDiffuse")) or not tex_ok(tex, tx.get("txMask")):
        return None
    det, mult, const, mean = [], [], [], []
    for c in CH:
        nm = tx.get("txDetail" + c)
        mu = float(p.get("mult" + c, 0.0) or 0.0)
        if tex_ok(tex, nm):
            a = decode(tex, nm)[..., :3]
            det.append(nm)
            mult.append(mu)
            const.append(a[[0, 0, -1, -1], [0, -1, 0, -1]].mean(0).tolist())      # uv x 0 = one texel
            mean.append(a.mean((0, 1)).tolist())
        else:
            det.append(None)
            mult.append(0.0)
            const.append([1.0, 1.0, 1.0])
            mean.append([1.0, 1.0, 1.0])
    nm = tx.get("txDetailNM") if tex_ok(tex, tx.get("txDetailNM")) else None
    return dict(base=tx["txDiffuse"], mask=tx["txMask"], det=det, mult=mult, const=const, mean=mean,
                magic=float(p.get("magicMult", 1.0) or 1.0), nm=nm, objsp="objsp" in km.get("shader", ""))


def layer_value(L, c):
    """The colour layer c contributes in a bake (its live detail is added on top where it has one)."""
    return np.asarray(L["mean"][c] if L["mult"][c] > 0 else L["const"][c], np.float32)


def sample_wrap(im, u, v):
    h, w = im.shape[:2]
    x, y = u * w - 0.5, v * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0, y0, x1, y1 = x0 % w, y0 % h, (x0 + 1) % w, (y0 + 1) % h
    return im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x1] * fx * (1 - fy) + im[y1, x0] * (1 - fx) * fy + im[y1, x1] * fx * fy


def bake(tex, L, cap=2048):
    """Base x sum(mask_c x layer value_c) x magicMult at the larger of base / mask (capped): the material's colour without the
    fine detail. -> float RGB (h, w, 3) in 0..1."""
    base = decode(tex, L["base"])
    mask = decode(tex, L["mask"])
    w = min(cap, max(base.shape[1], mask.shape[1]))
    h = min(cap, max(base.shape[0], mask.shape[0]))
    vv, uu = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    col = sample_wrap(base, uu, vv)[..., :3]
    mk = sample_wrap(mask, uu, vv)
    acc = np.zeros_like(col)
    for c in range(4):
        if L["det"][c]:
            acc += mk[..., c:c + 1] * layer_value(L, c)
    return np.clip(col * acc * L["magic"], 0, 1)


def dominant(mask_rgba, L):
    """Per mask texel: the layer with the largest weight among the layers that exist. -> int array (h, w) 0..3."""
    w = mask_rgba.copy()
    for c in range(4):
        if not L["det"][c]:
            w[..., c] = -1.0
    return np.argmax(w, axis=-1)


def zone_share(mask_rgba, L, c):
    """Mean share of layer c in the blend where it is the dominant layer (how strongly its detail shows there)."""
    dom = dominant(mask_rgba, L) == c
    if not dom.any():
        return 0.0
    tot = sum(mask_rgba[..., k] * float(np.mean(layer_value(L, k))) for k in range(4) if L["det"][k])
    sh = mask_rgba[..., c] * float(np.mean(layer_value(L, c))) / np.maximum(tot, 1e-4)
    return float(np.clip(sh[dom].mean(), 0.0, 1.0))


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.splitext(name)[0])


def save_rgb(arr, path, cap):
    """RGB (opaque) PNG: browsers drop the colour of fully transparent texels, and AC masks keep weights there."""
    im = Image.fromarray((np.clip(arr[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
    if max(im.size) > cap:
        im.thumbnail((cap, cap), Image.LANCZOS)
    im.save(path, "PNG", compress_level=3)


def save_grey(arr2d, path, cap):
    im = Image.fromarray((np.clip(arr2d, 0, 1) * 255 + 0.5).astype(np.uint8), "L")
    if max(im.size) > cap:
        im.thumbnail((cap, cap), Image.LANCZOS)
    im.save(path, "PNG", compress_level=3)


def editor_textures(tex, L, tex_dir, done):
    """Write the textures the editor's layer shader needs into <project>/textures (shared between materials through `done`) and
    return the material's "ml" entry: paths relative to the project, tilings, constants."""
    def once(key, fn):
        if key not in done:
            fn(os.path.join(tex_dir, key))
            done.add(key)
        return "textures/" + key
    b = safe(L["base"])
    m = safe(L["mask"])
    base = once(f"mlb_{b}.png", lambda p: save_rgb(decode(tex, L["base"]), p, 2048))
    mask = once(f"mlm_{m}.png", lambda p: save_rgb(decode(tex, L["mask"]), p, 1024))
    mask_a = once(f"mla_{m}.png", lambda p: save_grey(decode(tex, L["mask"])[..., 3], p, 1024))
    det = []
    for c in range(4):
        if L["det"][c] and L["mult"][c] > 0:
            det.append(once(f"mld_{safe(L['det'][c])}.png", lambda p, c=c: save_rgb(decode(tex, L["det"][c]), p, 512)))
        else:
            det.append(None)
    return dict(base=base, mask=mask, mask_a=mask_a, det=det, mult=[float(x) for x in L["mult"]],
                const=[[float(x) for x in (L["const"][c] if L["det"][c] else [0, 0, 0])] for c in range(4)], magic=L["magic"])
