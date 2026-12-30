"""Shared bits of the Heat 5 export. Proven on earlier Heat 5 track ports:

- Frame: project = Assetto Corsa frame (metres, y up, right-handed) -> Unity (x, y + y_off, -z). The z mirror between the two handednesses is
  not a visual mirror; it flips triangle winding (fixed per piece against the normals).
- Heat 5's MGITerrainProvider rays straight down from y = 100 for 200 m: every drivable surface must sit inside that window (y_off chosen
  per track in gamedata.py).
- Ground: height lookup on triangle soups (Heat 5 frame).
- lonidx: offline copy of Heat 5's pit-lane check (physimpl): a pit lane whose nearest centre node goes back > 5 nodes before the S/F
  crossing makes the game panic on load ("pitlane lonidx seems to go in reverse", Kart Dover 0.1.0 / 0.1.1).
- Textures: DXT1 / DXT5 with full mip chains, or uncompressed RGBA32 (Unity format 4). Never BGRA32 (format 14): Heat 5 draws it white
  (Laguna Seca 0.1.1).
"""
import io
import math
import struct

import numpy as np
from PIL import Image


def to_h5(p, y_off=0.0):
    p = np.array(p, np.float64)
    p[..., 2] *= -1
    p[..., 1] += y_off
    return p


def dir_to_h5(d):
    d = np.array(d, np.float64)
    d[..., 2] *= -1
    return d


def left_of(t):
    """Left of travel direction t in the Heat 5 frame (left-handed, y up)."""
    return np.stack([-t[..., 2], np.zeros_like(t[..., 0]), t[..., 0]], -1)


def tangents(P, closed=True):
    P = np.asarray(P, np.float64)
    t = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else np.gradient(P, axis=0)
    t = t.copy()
    t[:, 1] = 0
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)


def near(P, q):
    return int(np.argmin(np.linalg.norm((np.asarray(P) - q)[:, [0, 2]], axis=1)))


# ------------------------------------------------------------------------------------------------ quaternions (x, y, z, w)
def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def qconj(q):
    return (-q[0], -q[1], -q[2], q[3])


def qrot(q, v_):
    u = np.array(q[:3], np.float64)
    w = q[3]
    v_ = np.asarray(v_, np.float64)
    return v_ + 2 * np.cross(u, np.cross(u, v_) + w * v_)


def qyaw(th):
    return (0.0, math.sin(th / 2), 0.0, math.cos(th / 2))


def q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def v3(p):
    return dict(x=float(p[0]), y=float(p[1]), z=float(p[2]))


def q4(q):
    return dict(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))


def vec(d):
    return np.array([d["x"], d["y"], d["z"]], np.float64)


# ------------------------------------------------------------------------------------------------ scene tree of a bundle
# Every GameObject has exactly one transform component, and Unity has two classes of it: Transform and RectTransform (a Transform
# turns into one as soon as a UI component sits on the object). Watkins Glen's Gen_Exit_Pit_Light carries a dead TextMeshPro, so
# its transform is a RectTransform with two plain scenery children. A reader that lists only "Transform" loses that object and cuts
# its children off the tree (KeyError in the bundle check of every Watkins Glen build, 2026-12-23). List both, always.
XF_TYPES = ("Transform", "RectTransform")


class SceneTree:
    """The GameObject tree of one serialized scene, from typetree dicts: gos {GameObject path id: tree}, xfs {transform path id:
    tree} (every class in XF_TYPES). Never raises on an object it does not know: an object without a transform in this file counts
    as an active root named #<path id>, a father outside the file ends the walk (the checks go on and report what they find)."""

    def __init__(self, gos, xfs):
        self.gos, self.xfs = gos, xfs
        self.go_xf = {d["m_GameObject"]["m_PathID"]: pid for pid, d in xfs.items()}

    def chain(self, gid):
        """transform trees from the object up to its root"""
        out, seen, x = [], set(), self.go_xf.get(gid)
        while x and x in self.xfs and x not in seen:
            seen.add(x)
            out.append(self.xfs[x])
            x = self.xfs[x]["m_Father"]["m_PathID"]
        return out

    def _go(self, xf):
        return self.gos.get(xf["m_GameObject"]["m_PathID"]) or {}

    def active(self, gid):
        """active in the hierarchy (the object and every parent)"""
        if gid not in self.go_xf:
            return bool((self.gos.get(gid) or {}).get("m_IsActive", True))
        return all(self._go(d).get("m_IsActive", True) for d in self.chain(gid))

    def path(self, gid):
        if gid not in self.go_xf:
            return (self.gos.get(gid) or {}).get("m_Name") or f"#{gid}"
        return "/".join(self._go(d).get("m_Name", "?") for d in reversed(self.chain(gid)))

    def world_m(self, gid):
        M = np.eye(4)
        for d in reversed(self.chain(gid)):
            q, p, s = d["m_LocalRotation"], d["m_LocalPosition"], d["m_LocalScale"]
            L = np.eye(4)
            L[:3, :3] = q2m((q["x"], q["y"], q["z"], q["w"])) * np.array([s["x"], s["y"], s["z"]])
            L[:3, 3] = [p["x"], p["y"], p["z"]]
            M = M @ L
        return M


# ------------------------------------------------------------------------------------------------ height lookup
class Ground:
    """Height lookup (Heat 5 frame) on triangle soups: highest surface at or below y_hint + 3 m (or the highest overall)."""

    def __init__(self, groups, cell=4.0):
        vs, ts, off = [], [], 0
        for v_, t in groups:
            if len(t):
                vs.append(np.asarray(v_, np.float64))
                ts.append(np.asarray(t, np.int64) + off)
                off += len(v_)
        self.cell = cell
        self.bins = {}
        if not ts:
            self.a = self.b = self.c = np.zeros((0, 3))
            return
        p, t = np.concatenate(vs), np.concatenate(ts)
        a, b, c = (p[t[:, k]] for k in range(3))
        self.a, self.b, self.c = a, b, c
        lo = np.minimum(np.minimum(a, b), c)[:, [0, 2]]
        hi = np.maximum(np.maximum(a, b), c)[:, [0, 2]]
        # a triangle is listed in at most 64 cells: one too large for that goes to a grid 8 times as coarse (4, 32, 256, 2048 m), the
        # few larger still (catch planes) to one list. Up to 65 x 65 cells each, a terrain of 100 m triangles took 93 bytes and 2 us
        # for every one of millions of entries
        self.more, left = [], np.arange(len(a))
        for n_, size in enumerate((cell, cell * 8, cell * 64, cell * 512)):
            i0 = np.floor(lo[left] / size).astype(np.int64)
            i1 = np.floor(hi[left] / size).astype(np.int64)
            fits = (i1 - i0 + 1).prod(1) <= 64
            bins = self.bins if n_ == 0 else {}
            for k, p0, p1 in zip(left[fits].tolist(), i0[fits].tolist(), i1[fits].tolist()):
                for x in range(p0[0], p1[0] + 1):
                    for z in range(p0[1], p1[1] + 1):
                        bins.setdefault((x, z), []).append(k)
            if n_ and bins:
                self.more.append((size, bins))
            left = left[~fits]
        self.big = left

    def height(self, x, z, y_hint=None):
        ks = self.bins.get((int(np.floor(x / self.cell)), int(np.floor(z / self.cell))), [])
        for size, bins in getattr(self, "more", ()):
            ks = list(ks) + bins.get((int(np.floor(x / size)), int(np.floor(z / size))), [])
        if len(getattr(self, "big", ())):
            ks = list(ks) + list(self.big)
        if not ks:
            return None
        ks = np.array(ks)
        A, B, C = self.a[ks], self.b[ks], self.c[ks]
        det = (B[:, 2] - C[:, 2]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 2] - C[:, 2])
        ok = np.abs(det) > 1e-9
        det = np.where(ok, det, 1)
        l1 = ((B[:, 2] - C[:, 2]) * (x - C[:, 0]) + (C[:, 0] - B[:, 0]) * (z - C[:, 2])) / det
        l2 = ((C[:, 2] - A[:, 2]) * (x - C[:, 0]) + (A[:, 0] - C[:, 0]) * (z - C[:, 2])) / det
        l3 = 1 - l1 - l2
        sel = ok & (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not sel.any():
            return None
        h = (l1 * A[:, 1] + l2 * B[:, 1] + l3 * C[:, 1])[sel]
        if y_hint is not None and (h <= y_hint + 3).any():
            return float(h[h <= y_hint + 3].max())
        return float(h.max())


# ------------------------------------------------------------------------------------------------ Heat 5's pit-lane check
def lonidx(center, pit):
    """Each pit node's lonidx = (index of the 2D-nearest centre node over the WHOLE track) * 65535 + fraction (physimpl FUN_180015d60 /
    FUN_180013b60). Nodes = zig-zag pair midpoints.

    The game asks whether the pit node lies past its nearest centre node as seen from the centre node BEFORE that one, and then
    counts from the nearest node along the segment after it (a fraction below 0 where the centre line bends away: just under the
    node's own number, and under 0 at node 0); else from the node before. Until 2026-12-23 this asked against the segment AFTER the
    nearest node, which differs only in that wedge at a bend, but at node 0 by a whole lap (Willow Springs, whose centre line
    wiggles 12 deg at the S/F line: 6 m of pit lane counted as the end of the lap that the game counts as its start)."""
    C = np.asarray(center, np.float64)
    M = (C[0::2] + C[1::2]) / 2
    P = np.asarray(pit, np.float64)
    PM = (P[0::2] + P[1::2]) / 2
    n = len(M)
    out = []
    for q in PM:
        d = (M[:, 0] - q[0]) ** 2 + (M[:, 2] - q[2]) ** 2
        i = int(np.argmin(d))
        nx, pv = M[(i + 1) % n], M[i - 1]
        a = q[[0, 2]] - M[i][[0, 2]]
        if np.dot(a, (pv - M[i])[[0, 2]]) <= 0:
            seg = (nx - M[i])[[0, 2]]
            f = np.dot(a, seg) / max(np.dot(seg, seg), 1e-9)
            out.append(int(f * 65535) + i * 65535)
        else:
            seg = (M[i] - pv)[[0, 2]]
            f = 1 - np.dot(-a, seg) / max(np.dot(seg, seg), 1e-9)
            out.append(int(f * 65535) + ((i - 1) % n) * 65535)
    return np.array(out, np.int64), n


def lonidx_drops(center, pit, limit=5):
    lo, n = lonidx(center, pit)
    drops = []
    if not len(lo):
        return drops
    prev = lo[0]
    for k in range(1, len(lo)):
        if lo[k] < prev:
            if prev - lo[k] > int(limit * 0x10000):
                drops.append((k, int(prev // 65535), int(lo[k] // 65535)))
            lo[k] = prev + 100            # the game clamps it the same way
        prev = lo[k]
    return drops


def game_nodes(pairs):
    """The nodes Heat 5 makes of a zig-zag line of ours (MGICenterline.CreateLinePoints): a quarter and three quarters of the way between
    two pairs."""
    P = np.asarray(pairs, np.float64)
    m = (P[:-1] + P[1:]) / 2
    return (m[:-1] + m[1:]) / 2


def game_drops(center, pit, sf=None, limit=5):
    """[(metres along the pit lane, centre node from, to)] where Heat 5 finds the pit lane running backwards along the lap, counted on the
    nodes it makes and keeps itself: pit nodes at least 3 m apart, centre nodes thinned to where the line bends 1 degree or 24 m passed.
    Our own pairs can sit just under its limit of 5 centre nodes where its nodes are over it (Bowman Gray: 'pitlane lonidx seems to go in
    reverse' at race load, no drop on our pairs). The count starting again at the S/F line is not one of them: with the line `sf` (its
    two ends) crossing the lane, the lane is counted on either side of it (Rocky Mountain Raceways: 7 nodes back beside the stalls,
    120 m from the track, 4 of our pairs). limit = nodes back that are allowed (Heat 5: 5; fewer to keep some in hand)."""
    C, P = game_nodes(center), game_nodes(pit)
    if len(C) < 8 or len(P) < 2:
        return []
    keep = [0]
    for i in range(1, len(C) - 1):
        a, b = (C[i] - C[keep[-1]])[[0, 2]], (C[i + 1] - C[i])[[0, 2]]
        if abs(np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))) > 1.0 or np.hypot(*(C[i + 1] - C[keep[-1]])[[0, 2]]) > 24.0:
            keep.append(i)
    at = [0]
    for i in range(1, len(P)):
        if np.hypot(*(P[i] - P[at[-1]])[[0, 2]]) >= 3.0:
            at.append(i)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, [0, 2]], axis=0).T))]
    out = {}
    cut = seg_cross(P[at], *sf) if sf is not None else None
    for Cn in (C, C[keep]):
        if cut is None:
            parts = [(0, len(at))]
        else:
            late = lonidx(np.repeat(Cn, 2, 0), np.repeat(P[at], 2, 0))[0] // 65535 > len(Cn) // 2
            i = cut + 1
            while i < len(at) and late[i]:          # nodes at the line still numbered from the end of the lap: wrap_window's matter
                i += 1
            parts = [(0, cut), (i, len(at))]
        for i, j in parts:
            if j - i < 2:
                continue
            for k, a, b in lonidx_drops(np.repeat(Cn, 2, 0), np.repeat(P[at[i:j]], 2, 0), limit):
                if a - b < len(Cn) // (2 if cut is None else 3):
                    out.setdefault(int(s[at[i + k]]), (int(s[at[i + k]]), a, b))
    return [out[k] for k in sorted(out)]


def seg_hits(P, a, b):
    """Every crossing of segment a-b with polyline P (2D, x/z): [(k, t)], k = polyline segment, t = 0..1 along a-b, sorted by t."""
    P = np.asarray(P, np.float64)
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if len(P) < 2:
        return []
    p_ = P[:-1][:, [0, 2]]
    r_ = (P[1:] - P[:-1])[:, [0, 2]]
    q_ = a[[0, 2]]
    s_ = (b - a)[[0, 2]]
    den = r_[:, 0] * s_[1] - r_[:, 1] * s_[0]
    ok = np.abs(den) > 1e-9
    den = np.where(ok, den, 1.0)
    d = q_ - p_
    t_seg = (d[:, 0] * s_[1] - d[:, 1] * s_[0]) / den
    u_ab = (d[:, 0] * r_[:, 1] - d[:, 1] * r_[:, 0]) / den
    sel = ok & (t_seg >= 0) & (t_seg <= 1) & (u_ab >= 0) & (u_ab <= 1)
    out = [(int(k), float(u_ab[k])) for k in np.where(sel)[0]]
    return sorted(out, key=lambda x: x[1])


def seg_cross(P_mid, a, b):
    """First index k where segment a-b crosses polyline segment P_mid[k]-P_mid[k+1] (2D, x/z), or None."""
    for k in range(len(P_mid) - 1):
        p_, r_ = P_mid[k][[0, 2]], (P_mid[k + 1] - P_mid[k])[[0, 2]]
        q_, s_ = np.asarray(a)[[0, 2]], (np.asarray(b) - np.asarray(a))[[0, 2]]
        den = r_[0] * s_[1] - r_[1] * s_[0]
        if abs(den) < 1e-9:
            continue
        t_ = ((q_ - p_)[0] * s_[1] - (q_ - p_)[1] * s_[0]) / den
        u_ = ((q_ - p_)[0] * r_[1] - (q_ - p_)[1] * r_[0]) / den
        if 0 <= t_ <= 1 and 0 <= u_ <= 1:
            return k
    return None


# ------------------------------------------------------------------------------------------------ textures
FOLIAGE_DENSIFY, FOLIAGE_MAX_COVERAGE = 0.5, 0.85


def keep_coverage(level, coverage, ref=0.35):
    """Scale a mip level's alpha so the share of texels above the alpha-test cutoff matches level 0 (trees stay solid at distance)."""
    a = np.asarray(level.getchannel("A"), dtype=np.float32) / 255
    lo, hi = 0.5, 8.0
    for _ in range(16):
        mid = (lo + hi) / 2
        if (np.clip(a * mid, 0, 1) >= ref).mean() < coverage:
            lo = mid
        else:
            hi = mid
    level = level.copy()
    level.putalpha(Image.fromarray(np.where(a * hi >= ref, 255, 0).astype(np.uint8)))
    return level


def pow2(n, cap):
    p = 4
    while p * 2 <= min(n, cap):
        p *= 2
    return p


def write_dds(img, path, fmt, alpha_test=False, foliage=False, hold=0.0):
    """DXT1 / DXT5 with a full mip chain (Pillow writes one level; the levels are concatenated here). Sides must be powers of two.
    hold: each smaller level gets this much more contrast (at most x 1.8), so a ground's grain doesn't fade to one flat colour."""
    img = img.convert("RGBA")
    levels, w, h, im = [], img.width, img.height, img
    coverage = (np.asarray(img.getchannel("A")) >= 0.35 * 255).mean() if alpha_test else None
    if alpha_test:
        img = keep_coverage(img, coverage)
        im = img
    level = 0
    header = None
    while True:
        buf = io.BytesIO()
        im.save(buf, "DDS", pixel_format=fmt)
        data = buf.getvalue()
        if header is None:
            header = bytearray(data[:128])
        levels.append(data[128:])
        if w <= 4 or h <= 4:
            break
        w, h = max(4, w // 2), max(4, h // 2)
        im = img.resize((w, h), Image.LANCZOS)
        level += 1
        if hold:
            a = np.asarray(im, np.float32).copy()
            m = a[..., :3].mean((0, 1))
            a[..., :3] = m + (a[..., :3] - m) * min(1 + hold * level, 1.8)
            im = Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8), "RGBA")
        if coverage is not None:
            cov = min(FOLIAGE_MAX_COVERAGE, coverage * (1 + FOLIAGE_DENSIFY * level)) if foliage else coverage
            im = keep_coverage(im, cov)
    struct.pack_into("<I", header, 8, struct.unpack_from("<I", header, 8)[0] | 0x20000)       # DDSD_MIPMAPCOUNT
    struct.pack_into("<I", header, 28, len(levels))
    struct.pack_into("<I", header, 108, struct.unpack_from("<I", header, 108)[0] | 0x400008)  # COMPLEX | MIPMAP
    with open(path, "wb") as f:
        f.write(bytes(header) + b"".join(levels))


def write_rgba(im, path):
    """Uncompressed DDS, bytes R, G, B, A = Unity RGBA32 (format 4). Full mip chain to 1 x 1 (box filter)."""
    levels, w, h = [], im.width, im.height
    cur = im
    while True:
        levels.append(np.asarray(cur.convert("RGBA"), np.uint8).tobytes())
        if w == 1 and h == 1:
            break
        w, h = max(1, w // 2), max(1, h // 2)
        cur = cur.resize((w, h), Image.BOX)
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<7I", hdr, 4, 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x8 | 0x20000, im.height, im.width, im.width * 4, 0, len(levels))
    struct.pack_into("<8I", hdr, 76, 32, 0x41, 0, 32, 0x000000FF, 0x0000FF00, 0x00FF0000, 0xFF000000)
    struct.pack_into("<I", hdr, 108, 0x1000 | 0x400008)
    with open(path, "wb") as f:
        f.write(bytes(hdr) + b"".join(levels))


def dds_read(path):
    """-> (w, h, mips, unity format, image data). Unity formats: 10 DXT1, 12 DXT5, 4 RGBA32."""
    b = open(path, "rb").read()
    assert b[:4] == b"DDS "
    h, w = struct.unpack_from("<2I", b, 12)
    mips = struct.unpack_from("<I", b, 28)[0] or 1
    pf_flags, bits = struct.unpack_from("<I", b, 80)[0], struct.unpack_from("<I", b, 88)[0]
    if pf_flags & 0x40 and bits == 32:
        assert struct.unpack_from("<I", b, 92)[0] == 0x000000FF, "expected R in the low byte (RGBA32)"
        return w, h, mips, 4, b[128:]
    fmt = {b"DXT1": 10, b"DXT5": 12}[b[84:88]]
    return w, h, mips, fmt, b[128:]


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
