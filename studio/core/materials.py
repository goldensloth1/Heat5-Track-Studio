"""Material + texture editor operations: report (users, sizes, missing / unused / edited), replace a texture, resize it,
restore a material to the imported original, remove unused materials. Each edit returns (label, changes) for one
operation; new textures go into the project store (the old ones stay there, so undo always works).

The build takes an edited material as a plain material with the store texture (flatten.py); an untouched AC material
keeps re-reading its source kn5."""
import io
import os
import struct

from PIL import Image

from . import teximg

SLOT_ALIASES = {"diffuse": ("txDiffuse",)}     # AC keeps the kn5 slot name next to "diffuse": both point at one texture


def image_size(path):
    """(w, h) from the file header (DDS / PNG / JPEG / TGA / BMP) without decoding; None if unknown."""
    try:
        with open(path, "rb") as f:
            h = f.read(64)
            if h[:4] == b"DDS ":
                hh, ww = struct.unpack_from("<II", h, 12)
                return ww, hh
            if h[:8] == b"\x89PNG\r\n\x1a\n":
                return struct.unpack_from(">II", h, 16)
            if h[:2] == b"BM":
                w, hh = struct.unpack_from("<ii", h, 18)
                return w, abs(hh)
            if h[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    mk = f.read(2)
                    if len(mk) < 2 or mk[0] != 0xFF:
                        return None
                    ln = struct.unpack(">H", f.read(2))[0]
                    if mk[1] in (0xC0, 0xC1, 0xC2):
                        f.read(1)
                        hh, w = struct.unpack(">HH", f.read(4))
                        return w, hh
                    f.seek(ln - 2, 1)
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def users(sc):
    u = {}
    for n in sc["nodes"].values():
        if n.get("material") and not n.get("deleted"):
            u.setdefault(n["material"], []).append(n["id"])
    return u


def report(pr):
    sc = pr.scene
    src = (pr.source_doc("scene") or {}).get("materials") or {}
    u = users(sc)
    mats, missing_tex, sizes = [], [], {}
    for mid, m in sc["materials"].items():
        tex = {}
        for slot, ref in (m.get("tex") or {}).items():
            if not ref or slot in sum(SLOT_ALIASES.values(), ()):
                continue
            ok = pr.store.has("tex", ref)
            if ok and ref not in sizes:
                p = pr.store.path("tex", ref)
                sizes[ref] = (image_size(p), os.path.getsize(p))
            tex[slot] = {"ref": ref, "ok": ok, "size": (sizes.get(ref) or (None, 0))[0], "bytes": (sizes.get(ref) or (None, 0))[1]}
            if not ok:
                missing_tex.append({"material": mid, "slot": slot, "ref": ref})
        edited = mid in src and _strip(src[mid]) != _strip(m)
        mats.append({"id": mid, "name": m.get("name"), "users": len(u.get(mid, [])), "tex": tex, "blend": m.get("blend"),
                     "two_sided": bool(m.get("two_sided")), "edited": edited, "new": mid not in src,
                     "src": (m.get("src") or {}).get("kind")})
    missing_mat = sorted({n["material"] for n in sc["nodes"].values() if n.get("material") and n["material"] not in sc["materials"]})
    return {"materials": mats, "unused": [m["id"] for m in mats if not m["users"]], "missing_textures": missing_tex,
            "missing_materials": missing_mat}


def _strip(m):
    return {k: v for k, v in m.items() if k not in ("tags",)}


def _tex_change(sc, mid, slot, ref):
    m = sc["materials"].get(mid)
    if m is None:
        raise ValueError(f"no material {mid}")
    tex = dict(m.get("tex") or {})
    tex[slot] = ref
    for a in SLOT_ALIASES.get(slot, ()):
        if a in tex:
            tex[a] = ref
    return [{"doc": "scene", "path": ["materials", mid, "tex"], "old": m.get("tex"), "new": tex}]


def replace_texture(pr, mid, slot, file):
    if not os.path.isfile(file):
        raise ValueError(f"no such file {file}")
    ext = os.path.splitext(file)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".dds", ".tga", ".bmp"):
        raise ValueError("textures: PNG, JPG, DDS, TGA or BMP")
    data = open(file, "rb").read()
    if ext in (".tga", ".bmp"):                   # the viewport and the build want png / jpg / dds
        b = io.BytesIO()
        Image.open(io.BytesIO(data)).save(b, "PNG")
        data, ext = b.getvalue(), ".png"
    ref = pr.store.put("tex", data, ext)
    name = pr.scene["materials"][mid].get("name")
    return f"Replace texture of {name}", _tex_change(pr.scene, mid, slot, ref)


def resize_texture(pr, mid, slot, max_size):
    m = pr.scene["materials"][mid]
    ref = (m.get("tex") or {}).get(slot)
    if not ref:
        raise ValueError("that material has no texture there")
    max_size = int(max_size)
    if max_size < 16 or max_size > 8192:
        raise ValueError("size 16..8192")
    im = teximg.open_file(pr.store.path("tex", ref))
    w, h = im.size
    if max(w, h) <= max_size:
        raise ValueError(f"already {w} x {h}")
    k = max_size / max(w, h)
    size = (max(1, round(w * k)), max(1, round(h * k)))
    has_a = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
    if has_a:                                     # colour and alpha resized apart (no premultiply darkening at cut-outs)
        im = im.convert("RGBA")
        rgb = im.convert("RGB").resize(size, Image.LANCZOS)
        a = im.getchannel("A").resize(size, Image.LANCZOS)
        out = rgb.convert("RGBA")
        out.putalpha(a)
    else:
        out = im.convert("RGB").resize(size, Image.LANCZOS)
    b = io.BytesIO()
    out.save(b, "PNG", optimize=True)
    nref = pr.store.put("tex", b.getvalue(), ".png")
    return f"Resize texture of {m.get('name')} to {size[0]} x {size[1]}", _tex_change(pr.scene, mid, slot, nref)


def restore(pr, mid):
    src = ((pr.source_doc("scene") or {}).get("materials") or {}).get(mid)
    if src is None:
        raise ValueError("this material was not in the import (nothing to restore)")
    cur = pr.scene["materials"][mid]
    if cur == src:
        raise ValueError("already the original")
    return f"Restore material {cur.get('name')}", [{"doc": "scene", "path": ["materials", mid], "old": cur, "new": src}]


def remove_unused(pr):
    sc = pr.scene
    u = users(sc)
    used_by_deleted = {n["material"] for n in sc["nodes"].values() if n.get("material")}
    gone = [mid for mid in sc["materials"] if mid not in u and mid not in used_by_deleted]    # deleted objects keep theirs (undo / restore)
    if not gone:
        raise ValueError("no unused materials")
    return f"Remove {len(gone)} unused materials", [{"doc": "scene", "path": ["materials", mid], "old": sc["materials"][mid]} for mid in gone]
