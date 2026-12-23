"""Open a texture with Pillow, including the DDS kinds Pillow refuses.

Found 2026-12-23 on an Assetto Corsa track (ascc_five_flags): a normal map saved as BC3 sRGB (DX10 header, DXGI format 78) stopped the
whole build with "Unimplemented DXGI format 78". Pillow 12 reads BC1 / BC2 / BC3 only under their plain (UNORM) labels and has no reader
for BGRA under a DX10 header; the pixels are the same, so the file is relabelled before Pillow sees it.

Uncompressed DDS is read here with numpy. Pillow 12 reads the kinds with colour masks (RGB / RGBA of 16, 24 or 32 bits: 325 different
textures in 32 of the 40 Assetto Corsa tracks checked on 2026-12-23) pixel by pixel in Python, 1.6 s per megapixel, so one 4096 x 4096
sheet took 27 s every time the build or the editor opened it; the numbers that come out are the same (compared on all of them).
The uncompressed kinds Pillow has no reader for at all are read the same way: their layout is fixed by the format number alone
(one, two or four channels of 8 or 16 bits or of floats, A8, L16, the 16-bit packed ones under a DX10 header). None of those was in
the 8309 textures checked, so they are proven on made-up files only (tests/test_teximg.py). Left out on purpose: BC4 signed and the
typeless BC6H, of which there is no real file to check a reader against: the build leaves such a texture out with a note.
"""
import io
import struct

import numpy as np
from PIL import Image

_SAME = {72: 71, 75: 74, 78: 77}                      # BC1 / BC2 / BC3 sRGB -> the same blocks, plain label
_BGRA = {87: True, 90: True, 91: True,                # B8G8R8A8 (plain, typeless, sRGB): has alpha
         88: False, 92: False, 93: False}             # B8G8R8X8
_BLOCK = {b"DXT1": 8, b"DXT3": 16, b"DXT5": 16, b"ATI1": 8, b"BC4U": 8, b"ATI2": 16, b"BC5U": 16, b"BC5S": 16}
_DXGI_BLOCK = {70: 8, 71: 8, 72: 8, 73: 16, 74: 16, 75: 16, 76: 16, 77: 16, 78: 16, 79: 8, 80: 8, 81: 8, 82: 16, 83: 16, 84: 16,
               94: 16, 95: 16, 96: 16, 97: 16, 98: 16, 99: 16}


def dds_readable(data):
    """DDS bytes in a form Pillow opens (other bytes come back unchanged)."""
    if len(data) < 148 or data[:4] != b"DDS " or data[84:88] != b"DX10":
        return data
    fmt = struct.unpack_from("<I", data, 128)[0]
    if fmt in _SAME:
        return data[:128] + struct.pack("<I", _SAME[fmt]) + data[132:]
    if fmt in _BGRA:
        alpha = _BGRA[fmt]
        pf = struct.pack("<8I", 32, 0x41 if alpha else 0x40, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000 if alpha else 0)
        return data[:76] + pf + data[108:128] + data[148:]            # an old-style header with colour masks, no DX10 block
    return data


# uncompressed kinds read here: DXGI format (DX10 header) or D3DFMT number (in the FourCC field) -> (numpy type, channels)
_DXGI_PLAIN = {61: ("u1", 1), 49: ("u1", 2), 56: ("<u2", 1), 35: ("<u2", 2), 11: ("<u2", 4), 54: ("<f2", 1), 34: ("<f2", 2),
               10: ("<f2", 4), 41: ("<f4", 1), 16: ("<f4", 2), 6: ("<f4", 3), 2: ("<f4", 4), 65: ("a8", 1)}
_D3D_PLAIN = {36: ("<u2", 4), 111: ("<f2", 1), 112: ("<f2", 2), 113: ("<f2", 4), 114: ("<f4", 1), 115: ("<f4", 2), 116: ("<f4", 4)}
_DXGI_MASKS = {85: (16, (0xF800, 0x07E0, 0x001F)), 86: (16, (0x7C00, 0x03E0, 0x001F, 0x8000)),            # B5G6R5, B5G5R5A1
               115: (16, (0x0F00, 0x00F0, 0x000F, 0xF000)), 24: (32, (0x3FF, 0xFFC00, 0x3FF00000, 0xC0000000))}  # B4G4R4A4, R10G10B10A2
_RGBA8 = (27, 28, 29)                                 # R8G8B8A8 under a DX10 header: Pillow reads it (fast)


def _plan(data):
    """How the first image of a DDS is read: None (not a DDS, or a kind whose size the header does not give: Pillow decides), else
    (offset of the pixels, bytes they take, width, height, what, argument).  what: 'masks' (bits per pixel, colour masks) and
    'plain' (numpy type, channels) are read here; 'pil' = Pillow decodes it from raw bytes or blocks, only the length matters.
    The flags are looked at in Pillow's order (colour masks, luminance, palette, FourCC), so both agree on what a file is."""
    if len(data) < 128 or data[:4] != b"DDS ":
        return None
    h, w = struct.unpack_from("<2I", data, 12)
    flags, four, bits = struct.unpack_from("<I4sI", data, 80)
    if flags & 0x40:                                  # colour masks
        if bits not in (8, 16, 24, 32):
            return None
        n = 4 if flags & 0x1 else 3
        return 128, w * h * bits // 8, w, h, "masks", (bits, struct.unpack_from(f"<{n}I", data, 92))
    if flags & 0x20000:                               # luminance
        if bits == 8 or (bits == 16 and flags & 0x1):
            return 128, w * h * bits // 8, w, h, "pil", None            # L8, L8A8: Pillow reads them (fast)
        return (128, w * h * 2, w, h, "plain", ("<u2", 1)) if bits == 16 else None      # L16
    if flags & 0x20:                                  # palette
        return None
    if not flags & 0x4:
        return (128, w * h, w, h, "plain", ("a8", 1)) if flags & 0x2 and bits == 8 else None        # A8
    blocks = max(1, (w + 3) // 4) * max(1, (h + 3) // 4)
    if four != b"DX10":                               # a FourCC: block-compressed, or a D3DFMT number
        num = struct.unpack("<I", four)[0]
        if num in _D3D_PLAIN:
            t, n = _D3D_PLAIN[num]
            return 128, w * h * n * np.dtype(t).itemsize, w, h, "plain", (t, n)
        return (128, blocks * _BLOCK[four], w, h, "pil", None) if four in _BLOCK else None
    if len(data) < 148:
        return None
    fmt = struct.unpack_from("<I", data, 128)[0]
    if fmt in _DXGI_PLAIN:
        t, n = _DXGI_PLAIN[fmt]
        return 148, w * h * n * (1 if t == "a8" else np.dtype(t).itemsize), w, h, "plain", (t, n)
    if fmt in _DXGI_MASKS:
        return 148, w * h * _DXGI_MASKS[fmt][0] // 8, w, h, "masks", _DXGI_MASKS[fmt]
    if fmt in _RGBA8:
        return 148, w * h * 4, w, h, "pil", None
    return (148, blocks * _DXGI_BLOCK[fmt], w, h, "pil", None) if fmt in _DXGI_BLOCK else None


def _to8(a):
    if a.dtype.kind == "f":
        return (np.clip(np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0, 1) * 255 + 0.5).astype(np.uint8)
    return (a >> 8).astype(np.uint8) if a.dtype.itemsize == 2 else a.astype(np.uint8)


def _own(data, plan):
    """The first image of an uncompressed DDS as a Pillow image (a cube map gives its first face, further mip levels are skipped)."""
    off, size, w, h, what, arg = plan
    if what == "masks":
        bits, masks = arg
        raw = np.frombuffer(data, np.uint8, size, off).reshape(w * h, bits // 8)
        out = np.zeros((w * h, len(masks)), np.uint8)
        if all(m in (0, 0xFF, 0xFF00, 0xFF0000, 0xFF000000) and m < 1 << bits for m in masks):
            for i, mask in enumerate(masks):          # whole bytes (every 24 and 32 bit texture seen): no arithmetic
                if mask:
                    out[:, i] = raw[:, mask.bit_length() // 8 - 1]
        else:
            v = raw[:, 0].astype(np.uint32)
            for i in range(1, bits // 8):
                v |= raw[:, i].astype(np.uint32) << np.uint32(8 * i)
            for i, mask in enumerate(masks):
                if not mask:
                    continue
                shift = (mask & -mask).bit_length() - 1
                top = mask >> shift
                c = (v & np.uint32(mask)) >> np.uint32(shift)
                out[:, i] = (c / top * 255).astype(np.uint8)                 # the same rounding as Pillow's own reader
        return Image.fromarray(out.reshape(h, w, len(masks)), "RGBA" if len(masks) == 4 else "RGB")
    t, n = arg
    if t == "a8":                                     # alpha only: white with that alpha
        out = np.full((h, w, 4), 255, np.uint8)
        out[:, :, 3] = np.frombuffer(data, np.uint8, size, off).reshape(h, w)
        return Image.fromarray(out, "RGBA")
    a = _to8(np.frombuffer(data, np.dtype(t), w * h * n, off).reshape(h, w, n))
    if n == 1:
        return Image.fromarray(a[:, :, 0], "L")
    if n == 2:                                        # two channels are a normal map's x and y: blue full, so it still is one
        a = np.dstack([a, np.full((h, w), 255, np.uint8)])
    return Image.fromarray(np.ascontiguousarray(a), "RGBA" if a.shape[2] == 4 else "RGB")


def _dds_short(data):
    """True when a DDS holds less than its first image (a cut-off file: Pillow fails only when decoding, or gives black rows)."""
    plan = _plan(data)
    return bool(plan) and len(data) - plan[0] < plan[1]


def unreadable(data):
    """None when the texture can be opened, else why not (a short text for the build log).  Exact on purpose: the build asks this
    first and then decodes without a net.  A DDS of a known kind is judged by its header and its length (decoding cannot fail
    then); anything else that fails only while decoding (a cut-off PNG or JPG, a DDS with a header that makes no sense) is decoded
    here."""
    if not data:
        return "empty file"
    data = dds_readable(data)
    plan = _plan(data)
    if plan and not (plan[2] and plan[3]):
        return "empty picture"
    if plan and len(data) - plan[0] < plan[1]:
        return "the file is cut short"
    if plan and plan[4] != "pil":
        return None
    try:
        im = Image.open(io.BytesIO(data))
        if not plan:
            im.load()
    except Exception as e:
        return str(e).strip() or type(e).__name__
    return None


def open_image(data):
    """Texture bytes -> a loaded Pillow image."""
    data = dds_readable(data)
    plan = _plan(data)
    if plan and plan[4] != "pil" and plan[2] and plan[3] and len(data) - plan[0] >= plan[1]:
        return _own(data, plan)
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def open_file(path):
    with open(path, "rb") as f:
        return open_image(f.read())
