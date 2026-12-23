"""Mesh files. TSM2 (v2, written) and TSM1 (v1 studio, read only). Little endian.

TSM2: b"TSM2" u32 version=1, u32 nverts, u32 nidx, u32 flags, f32[6] aabb (min xyz, max xyz), then
pos f32x3 * n | nrm f32x3 | uv0 f32x2 | uv1 f32x2 | tan f32x4 | col u8x4 | idx u32 * nidx
flags: 1 normals, 2 uv0, 4 uv1, 8 tangents, 16 colours.
"""
import struct
from dataclasses import dataclass, field

import numpy as np

F_NRM, F_UV0, F_UV1, F_TAN, F_COL = 1, 2, 4, 8, 16
_STREAMS = ((F_NRM, "nrm", "<f4", 3), (F_UV0, "uv0", "<f4", 2), (F_UV1, "uv1", "<f4", 2),
            (F_TAN, "tan", "<f4", 4), (F_COL, "col", "u1", 4))
HEADER = struct.Struct("<4sIIII6f")


@dataclass
class Mesh:
    pos: np.ndarray                      # (n, 3) float32
    idx: np.ndarray                      # (m,) uint32, triangles = idx.reshape(-1, 3)
    nrm: np.ndarray = None
    uv0: np.ndarray = None
    uv1: np.ndarray = None
    tan: np.ndarray = None
    col: np.ndarray = None
    extra: dict = field(default_factory=dict)

    @property
    def nverts(self):
        return len(self.pos)

    @property
    def ntris(self):
        return len(self.idx) // 3

    def aabb(self):
        if not len(self.pos):
            return np.zeros(3, np.float32), np.zeros(3, np.float32)
        return self.pos.min(0), self.pos.max(0)


def to_bytes(m: Mesh) -> bytes:
    pos = np.ascontiguousarray(m.pos, "<f4").reshape(-1, 3)
    idx = np.ascontiguousarray(m.idx, "<u4").reshape(-1)
    if len(idx) % 3:
        raise ValueError("index count is not a multiple of 3")
    if len(idx) and int(idx.max()) >= len(pos):
        raise ValueError("index out of range")
    flags, parts = 0, []
    for bit, name, dt, w in _STREAMS:
        a = getattr(m, name)
        if a is not None:
            a = np.ascontiguousarray(a, dt).reshape(-1, w)
            if len(a) != len(pos):
                raise ValueError(f"{name}: {len(a)} rows for {len(pos)} vertices")
            flags |= bit
            parts.append(a.tobytes())
    lo, hi = (pos.min(0), pos.max(0)) if len(pos) else (np.zeros(3), np.zeros(3))
    head = HEADER.pack(b"TSM2", 1, len(pos), len(idx), flags, *lo.tolist(), *hi.tolist())
    return b"".join([head, pos.tobytes(), *parts, idx.tobytes()])


def from_bytes(d: bytes) -> Mesh:
    magic = bytes(d[:4])
    if magic == b"TSM1":
        n, m, flags = struct.unpack_from("<3I", d, 4)
        o = 16
        pos = np.frombuffer(d, "<f4", n * 3, o).reshape(n, 3); o += n * 12
        nrm = uv = None
        if flags & 1:
            nrm = np.frombuffer(d, "<f4", n * 3, o).reshape(n, 3); o += n * 12
        if flags & 2:
            uv = np.frombuffer(d, "<f4", n * 2, o).reshape(n, 2); o += n * 8
        idx = np.frombuffer(d, "<u4", m * 3, o)
        return Mesh(pos, idx, nrm=nrm, uv0=uv)
    if magic != b"TSM2":
        raise ValueError(f"not a mesh file (magic {magic!r})")
    _, ver, n, ni, flags, *_bb = HEADER.unpack_from(d, 0)
    if ver != 1:
        raise ValueError(f"TSM2 version {ver} not supported")
    o = HEADER.size
    pos = np.frombuffer(d, "<f4", n * 3, o).reshape(n, 3); o += n * 12
    kw = {}
    for bit, name, dt, w in _STREAMS:
        if flags & bit:
            size = np.dtype(dt).itemsize
            kw[name] = np.frombuffer(d, dt, n * w, o).reshape(n, w); o += n * w * size
    idx = np.frombuffer(d, "<u4", ni, o); o += ni * 4
    if o != len(d):
        raise ValueError(f"TSM2 size mismatch: read {o} of {len(d)} bytes")
    return Mesh(pos, idx, **kw)


def read_header(d: bytes):
    """-> dict(nverts, ntris, flags, aabb) without decoding the arrays (TSM2 only)."""
    _, ver, n, ni, flags, *bb = HEADER.unpack_from(d, 0)
    return dict(nverts=n, ntris=ni // 3, flags=flags, aabb=[bb[:3], bb[3:]])


def smooth_normals(pos, idx):
    pos = np.asarray(pos, np.float64)
    tri = np.asarray(idx).reshape(-1, 3)
    n = np.zeros_like(pos)
    a, b, c = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.where(ln > 1e-12, ln, 1.0)).astype(np.float32)
