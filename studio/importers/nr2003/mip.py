"""NR2003 .mip texture reader -> RGBA numpy image.

Layout (Detroit, 2026-11-07): 32-byte header (u16 version 2/4, u8 format, u8 alpha mode ...), then little-endian-FourCC
chunks `u32 tag, u32 0, u32 size` padded to 4 bytes: BMAP { BMHD (u8 format, u32 width, u32 height, u32 pitch,
u8 imploded), DATA }. One BMAP per mip level, smallest first; the last one is the full-size image.
Formats: 0x0A = DXT1, 0x0B = DXT5 (0x0C taken as DXT3). DATA with the imploded flag is PKWARE DCL (blast.py).
"""
import struct
import numpy as np
from .blast import blast

DXT1, DXT5, DXT3 = 0x0A, 0x0B, 0x0C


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
    return np.take_along_axis(pal, sel[:, :, None].astype(np.int64).repeat(4, 2), 1)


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


def decode(fmt, w, h, data):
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
    """-> dict(width, height, format, alpha_mode, rgba (H, W, 4) uint8) for the largest level."""
    alpha_mode = buf[3]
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
                    hd = (fmt, w, h, imploded)
                elif t2 == b"ATAD":
                    data = buf[o2 + 12:o2 + 12 + s2]
                o2 += 12 + ((s2 + 3) & ~3)
            if hd and data is not None:
                levels.append((hd, data))
        off += 12 + ((size + 3) & ~3)
    if not levels:
        raise ValueError("no mip levels")
    (fmt, w, h, imploded), data = max(levels, key=lambda l: l[0][1] * l[0][2])
    if imploded:
        data = blast(data)
    rgba = decode(fmt, w, h, data)
    return dict(width=w, height=h, format=fmt, alpha_mode=alpha_mode, rgba=rgba)


def has_alpha(rgba):
    a = rgba[:, :, 3]
    return bool((a < 250).mean() > 0.002)


import re as _re

GLOW = _re.compile(r"(^|[\\/_])(light_(white|whit|whitm|misty|yellow|orange|blue|red|green)|lite?area|flare|glow|halo|beam|flash)(?![a-z])", _re.I)
SHADOW = _re.compile(r"shad", _re.I)


def alpha_mode(name, rgba):
    """How a texture with alpha is drawn (NR2003 has no per-material blend mode the importer can read):
    'glow' = light halos / beams (light_white, light_misty, flashes, litearea: NR2003 draws them as glows; solid they are blue
    cones), 'blend' = soft decals (the *shad* shadow textures) and textures whose visible texels are mostly semi-transparent,
    'cutout' = hard-edged alpha (fences, trees, banners), 'opaque' = no alpha."""
    base = (name or "").replace("\\", "/").split("/")[-1]
    if GLOW.search(base):
        return "glow"
    if rgba is None or not has_alpha(rgba):
        return "opaque"
    a = rgba[:, :, 3]
    vis = a > 8
    if SHADOW.search(base):
        return "blend"
    if vis.any() and ((a > 8) & (a < 200)).sum() / vis.sum() > 0.6:
        return "blend"
    return "cutout"
