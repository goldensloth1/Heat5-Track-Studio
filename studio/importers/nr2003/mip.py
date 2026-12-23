"""NR2003 .mip texture reader -> RGBA numpy image.

Layout (Detroit, 2026-11-07): 32-byte header (u16 version 2/4, u8 format, u8 alpha mode ...), then little-endian-FourCC
chunks `u32 tag, u32 0, u32 size` padded to 4 bytes: BMAP { BMHD (u8 format, u32 width, u32 height, u32 pitch,
u8 imploded), DATA }. One BMAP per mip level, smallest first; the last one is the full-size image.
DATA with the imploded flag is PKWARE DCL (blast.py).

The header, settled 2026-12-23 on all 15,070 textures of 51 track archives: u16 version, u8 format, u8 alpha mode,
u32 log2(width), u32 log2(height), 4 bytes (a colour), u32 NUMBER OF LEVELS, u32, f32, u32. Width, height and level count
are those of the levels in the file in 15,061 files. The other nine hold MORE and larger levels than the header says, and
22 hold bytes after the last level that are no chunk at all (raw pixels of an older picture): what a tool left behind when
it wrote a smaller picture over a larger file. Those extra levels are an older picture: Bahrain's night ground_n2k3.mip
is dark in its 11 declared levels and day-bright in the 2048 x 2048 one after them, and its run-off painting
bah_color_7l.mip has the artwork in other places there. So the picture is the largest of the levels the header counts,
and reading stops at the first thing that is not a BMAP. (Until 1.0.4 the largest level anywhere in the file was taken.)

Formats (BMHD byte 0), settled 2026-12-23 on the 12,900 textures of 41 downloaded tracks (bytes per pixel = data size / pixels,
then each decoded and looked at: flags, billboards, grass, fences, light cones):
   3 = RGB 565 (16 bit)          4 = ARGB 1555 (16 bit, 1-bit alpha: trees, people)      5 = ARGB 4444 (16 bit: grooves, skids)
   6 = RGB 888, bytes R G B      7 = ARGB 8888, bytes B G R A (light cones, fences)
  10 = DXT1                     11 = DXT3 (explicit 4-bit alpha)                         12 = DXT5 (not seen; by Direct3D's order)
Until 1.0.4 format 11 was read as DXT5 (noisy alpha on every fence, horizon and tree shadow) and formats 3 - 7 as DXT blocks
(coloured noise: 1,100 textures, among them the night-light cones that showed as huge dotted triangles).
"""
import struct
import numpy as np
from .blast import blast

DXT1, DXT3, DXT5 = 0x0A, 0x0B, 0x0C
RAW_BYTES = {3: 2, 4: 2, 5: 2, 6: 3, 7: 4}          # uncompressed formats: bytes per pixel


def _rgb565(c):
    c = c.astype(np.uint32)
    r = ((c >> 11) & 31) * 255 // 31
    g = ((c >> 5) & 63) * 255 // 63
    b = (c & 31) * 255 // 31
    return np.stack([r, g, b], -1).astype(np.int32)


def _color_block(blocks, dxt1):
    """blocks (N, 8) uint8 colour part -> (N, 16, 4) RGBA."""
    c0 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
    c1 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
    p0, p1 = _rgb565(c0), _rgb565(c1)
    four = (c0 > c1) | (not dxt1)
    pal = np.zeros((len(blocks), 4, 4), np.int32)
    pal[:, 0, :3], pal[:, 1, :3] = p0, p1
    pal[:, :, 3] = 255
    f = four[:, None]
    pal[:, 2, :3] = np.where(f, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3, :3] = np.where(f, (p0 + 2 * p1) // 3, 0)
    if dxt1:
        pal[:, 3, 3] = np.where(four, 255, 0)
    bits = blocks[:, 4:8].astype(np.uint32)
    idx = bits[:, 0] | (bits[:, 1] << 8) | (bits[:, 2] << 16) | (bits[:, 3] << 24)
    sel = (idx[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    return pal[np.arange(len(blocks))[:, None], sel]        # each texel's palette entry (take_along_axis was 4 x slower)


def _dxt5_alpha(blocks):
    a0 = blocks[:, 0].astype(np.int32)
    a1 = blocks[:, 1].astype(np.int32)
    pal = np.zeros((len(blocks), 8), np.int32)
    pal[:, 0], pal[:, 1] = a0, a1
    big = (a0 > a1)[:, None]
    k = np.arange(1, 7)
    six = ((7 - k) * a0[:, None] + k * a1[:, None]) // 7
    k4 = np.arange(1, 5)
    four = ((5 - k4) * a0[:, None] + k4 * a1[:, None]) // 5
    pal[:, 2:8] = np.where(big, six, np.concatenate([four, np.zeros((len(blocks), 1), np.int32),
                                                     np.full((len(blocks), 1), 255, np.int32)], 1))
    bits = np.zeros(len(blocks), np.uint64)
    for i in range(6):
        bits |= blocks[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    sel = (bits[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))) & np.uint64(7)
    return np.take_along_axis(pal, sel.astype(np.int64), 1)


def _dxt3_alpha(blocks):
    a = blocks[:, :8].astype(np.int32)
    lo, hi = a & 15, a >> 4
    return (np.stack([lo, hi], -1).reshape(len(blocks), 16) * 17)


def _raw(fmt, w, h, data, pitch=0):
    """Uncompressed pixels -> (h, w, 4) RGBA. Rows are `pitch` bytes apart (0 / too small = packed)."""
    bpp = RAW_BYTES[fmt]
    row = pitch if pitch and pitch >= w * bpp else w * bpp
    a = np.frombuffer(data, np.uint8)
    if len(a) < h * row:
        a = np.concatenate([a, np.zeros(h * row - len(a), np.uint8)])
    a = np.ascontiguousarray(a[:h * row].reshape(h, row)[:, :w * bpp])
    full = np.full((h, w), 255, np.uint32)
    if bpp == 2:
        v = a.view("<u2").astype(np.uint32)
        if fmt == 3:
            px = [(v >> 11 & 31) * 255 // 31, (v >> 5 & 63) * 255 // 63, (v & 31) * 255 // 31, full]
        elif fmt == 4:
            px = [(v >> 10 & 31) * 255 // 31, (v >> 5 & 31) * 255 // 31, (v & 31) * 255 // 31, (v >> 15) * 255]
        else:
            px = [(v >> 8 & 15) * 17, (v >> 4 & 15) * 17, (v & 15) * 17, (v >> 12) * 17]
        return np.stack(px, -1).astype(np.uint8)
    a = a.reshape(h, w, bpp)
    if fmt == 6:
        return np.dstack([a, full.astype(np.uint8)])
    return a[:, :, [2, 1, 0, 3]].copy()


def decode(fmt, w, h, data, pitch=0):
    if fmt in RAW_BYTES:
        return _raw(fmt, w, h, data, pitch)
    if fmt not in (DXT1, DXT3, DXT5):
        raise ValueError(f"unknown .mip pixel format {fmt}")
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    bs = 8 if fmt == DXT1 else 16
    raw = np.frombuffer(data, np.uint8)
    need = bw * bh * bs
    if len(raw) < need:
        raw = np.concatenate([raw, np.zeros(need - len(raw), np.uint8)])
    blocks = raw[:need].reshape(-1, bs)
    if fmt == DXT1:
        px = _color_block(blocks, True)
    else:
        px = _color_block(blocks[:, 8:], False)
        px[:, :, 3] = _dxt5_alpha(blocks) if fmt == DXT5 else _dxt3_alpha(blocks)
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w].astype(np.uint8)


def read_mip(buf):
    """-> dict(width, height, format, alpha_mode, rgba (H, W, 4) uint8, levels, extra_levels) for the largest of the levels
    the header counts (extra_levels = how many more the file holds after them: an older picture, not used)."""
    alpha_mode = buf[3]
    declared = struct.unpack_from("<I", buf, 16)[0] if len(buf) >= 32 else 0
    off = 32
    levels = []
    while off + 12 <= len(buf):
        tag = buf[off:off + 4]
        size = struct.unpack_from("<I", buf, off + 8)[0]
        if tag == b"PAMB":
            o2, end = off + 12, off + 12 + size
            hd = data = None
            while o2 + 12 <= end:
                t2 = buf[o2:o2 + 4]
                s2 = struct.unpack_from("<I", buf, o2 + 8)[0]
                if t2 == b"DHMB":
                    fmt = buf[o2 + 12]
                    w, h, pitch = struct.unpack_from("<III", buf, o2 + 13)
                    imploded = buf[o2 + 25] if s2 >= 14 else 0
                    hd = (fmt, w, h, imploded, pitch)
                elif t2 == b"ATAD":
                    data = buf[o2 + 12:o2 + 12 + s2]
                o2 += 12 + ((s2 + 3) & ~3)
            if hd and data is not None:
                levels.append((hd, data))
        else:
            break                             # not a level: leftover bytes of an older, larger file
        off += 12 + ((size + 3) & ~3)
    if not levels:
        raise ValueError("no mip levels")
    extra = len(levels) - declared if 0 < declared < len(levels) else 0
    if extra:
        levels = levels[:declared]
    (fmt, w, h, imploded, pitch), data = max(levels, key=lambda l: l[0][1] * l[0][2])
    if imploded:
        data = blast(data)
    rgba = decode(fmt, w, h, data, pitch)
    return dict(width=w, height=h, format=fmt, alpha_mode=alpha_mode, rgba=rgba, levels=len(levels), extra_levels=extra)


def has_alpha(rgba):
    a = rgba[:, :, 3]
    return bool((a < 250).mean() > 0.002)


import re as _re

GLOW = _re.compile(r"(^|[\\/_])(light_(white|whit|whitm|misty|yellow|orange|blue|red|green)|lite?area|flare|glow|halo|beam|flash)(?![a-z])", _re.I)
SHADOW = _re.compile(r"shad", _re.I)


GLOW_PEAK = 0.35                 # a glow's strongest texel is drawn at most this opaque (h5/visual.py)
SOLID_ALPHA = 160                # a texture with alpha but nothing under this has nothing to cut (the cut-off is 128)


def soft_share(a):
    """Share of the visible texels (alpha > 8) lying in a smooth half-transparent area: alpha 32..199 with no neighbour more than 40
    away.  A light's falloff or a soft rubber groove is all of that; the anti-aliased edge of a cut-out is one or two texels wide,
    so its texels have a big step beside them, and a fine fence mesh is nothing but steps."""
    a = np.asarray(a).astype(np.int16)
    step = np.zeros(a.shape, np.int16)
    if a.shape[1] > 1:
        d = np.abs(np.diff(a, axis=1))
        step[:, 1:] = np.maximum(step[:, 1:], d)
        step[:, :-1] = np.maximum(step[:, :-1], d)
    if a.shape[0] > 1:
        d = np.abs(np.diff(a, axis=0))
        step[1:] = np.maximum(step[1:], d)
        step[:-1] = np.maximum(step[:-1], d)
    return float(((a >= 32) & (a < 200) & (step <= 40)).sum()) / max(int((a > 8).sum()), 1)


def alpha_mode(name, rgba):
    """How a texture with alpha is drawn (NR2003 has no per-material blend mode the importer can read):
    'glow' = light halos / beams (light_white, light_misty, flashes, litearea: NR2003 draws them as glows) - by name, and only when
    the texture really has half-transparent texels: an opaque or 1-bit texture with such a name is a thing, not a light (the
    caution light housings vc_light_green, the steel main_beam01), and as a glow it would be drawn as a 35% ghost,
    'blend' = soft decals (the *shad* shadow textures), textures whose visible texels are mostly semi-transparent (wire mesh,
    glass) and textures that are mostly a smooth falloff around a core (flag lights, rubber grooves, sun glows: cut out they are
    hard discs),
    'cutout' = hard-edged alpha (fences, trees, banners), 'opaque' = no alpha, or an alpha with nothing under the cut-off (a
    constant 223: cut out it would only be drawn twice, once from each side)."""
    base = (name or "").replace("\\", "/").split("/")[-1]
    if rgba is None:
        return "glow" if GLOW.search(base) else "opaque"
    if not has_alpha(rgba):
        return "opaque"
    a = rgba[:, :, 3]
    if GLOW.search(base) and ((a > 0) & (a < 250)).mean() > 0.002:
        return "glow"
    vis = a > 8
    if SHADOW.search(base):
        return "blend"
    if vis.any() and ((a > 8) & (a < 200)).sum() / vis.sum() > 0.6:
        return "blend"
    if soft_share(a) > 0.35:
        return "blend"
    if int(a.min()) >= SOLID_ALPHA:
        return "opaque"
    return "cutout"
