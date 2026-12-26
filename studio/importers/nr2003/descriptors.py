"""NR2003 (Papyrus, NASCAR Racing 2003) descriptor-graph reader: .3do models and the .ptf track.

Reverse-engineered on Detroit Belle Isle (2026-11-07); every one of its 60 .3do files and its
.ptf parse to the exact end of file.

Serialization (both file types)
-------------------------------
Little-endian, 32-bit. The file is ONE object graph written depth-first. A pointer field is
    u32 objectId                       0 = null
    if objectId already seen           -> back-reference, nothing else follows
    else u32 classId                   ids for objects and classes share one counter
         if classId is new: u32 nameLen (incl. NUL), className\\0
         then the object's own fields (class specific, see the _rd_* functions below)
Strings: u32 len (incl. NUL, 0 = empty) + chars.  "darr" = u32 byteLength + float64[];
"iarr" = u32 byteLength + uint32[]; a pointer array = u32 byteLength (4*n) + n pointers.
Every descriptor starts with u32 version (=1) + string name.  Several classes carry a second
"layer" version; version 2 of StateSwitch / Texture adds one u8 right after its string.

Coordinates: Z is up, units are metres, right-handed (x, y ground plane).  Track headings are
atan2(dy, dx) in the x/y plane; positive dlat is to the LEFT of the direction of travel.

Public API: parse(), load_3do(), load_ptf(), Centerline.dlong_dlat_to_xyz().
"""
import math
import struct
import sys

import numpy as np

__all__ = ["Node", "parse", "load_3do", "load_ptf", "Centerline", "euler_matrix",
           "SURFACE_NAMES", "SURFACE_KIND_NAMES", "DEFAULT_STATE"]


# ----------------------------------------------------------------------------- object graph
class Node:
    """One deserialized descriptor: .cls (class name), .oid, .offset, .f (field dict)."""
    __slots__ = ("cls", "oid", "offset", "f")

    def __init__(self, cls, oid, offset):
        self.cls, self.oid, self.offset, self.f = cls, oid, offset, {}

    def __getitem__(self, k):
        return self.f[k]

    def get(self, k, default=None):
        return self.f.get(k, default)

    @property
    def kind(self):
        return self.cls[:-10] if self.cls.endswith("Descriptor") else self.cls

    def links(self):
        """All Node values referenced by this node's fields (children, appearance, ...)."""
        out = []
        for v in self.f.values():
            if isinstance(v, Node):
                out.append(v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    if isinstance(x, Node):
                        out.append(x)
                    elif isinstance(x, (list, tuple)):
                        out.extend(y for y in x if isinstance(y, Node))
        return out

    def __repr__(self):
        nm = self.f.get("name")
        return f"<{self.kind}#{self.oid}{' ' + repr(nm) if nm else ''}>"

    def dump(self, indent=0, seen=None, out=None):
        """Readable multi-line tree dump (back-references are printed once)."""
        seen = set() if seen is None else seen
        out = [] if out is None else out
        pad = "  " * indent
        if self.oid in seen:
            out.append(f"{pad}{self!r} (ref)")
            return out
        seen.add(self.oid)
        simple = {}
        for k, v in self.f.items():
            if isinstance(v, np.ndarray):
                simple[k] = f"arr[{len(v)}]"
            elif isinstance(v, Node) or (isinstance(v, list) and v and any(isinstance(x, (Node, tuple)) for x in v)):
                continue
            elif isinstance(v, (bytes, bytearray)):
                simple[k] = f"bytes[{len(v)}]"
            elif isinstance(v, list) and v and isinstance(v[0], np.ndarray):
                simple[k] = f"{len(v)} arrays"
            else:
                simple[k] = v
        out.append(f"{pad}{self!r} {simple}")
        for c in self.links():
            c.dump(indent + 1, seen, out)
        return out


class ParseError(ValueError):
    pass


class _Reader:
    def __init__(self, data):
        self.d = bytes(data)
        self.o = 0
        self.objs = {}
        self.classes = {}
        self.stack = []                       # the objects being read (for the error message)

    # primitives
    def u8(self):
        v = self.d[self.o]
        self.o += 1
        return v

    def u32(self):
        v = struct.unpack_from("<I", self.d, self.o)[0]
        self.o += 4
        return v

    def f32(self, n=1):
        v = struct.unpack_from("<%df" % n, self.d, self.o)
        self.o += 4 * n
        return v if n > 1 else v[0]

    def f64(self, n=1):
        v = struct.unpack_from("<%dd" % n, self.d, self.o)
        self.o += 8 * n
        return v if n > 1 else v[0]

    def string(self):
        n = self.u32()
        if self.o + n > len(self.d):
            raise ParseError(f"string length {n} runs past end at {self.o:#x}")
        s = self.d[self.o:self.o + n]
        self.o += n
        return s.split(b"\0", 1)[0].decode("latin-1")

    def raw(self, n):
        b = self.d[self.o:self.o + n]
        self.o += n
        return b

    def darr(self):
        n = self.u32()
        if n % 8 or self.o + n > len(self.d):
            raise ParseError(f"bad float64 array length {n} at {self.o - 4:#x}")
        a = np.frombuffer(self.d, "<f8", n // 8, self.o).copy()
        self.o += n
        return a

    def iarr(self):
        n = self.u32()
        if n % 4 or self.o + n > len(self.d):
            raise ParseError(f"bad uint32 array length {n} at {self.o - 4:#x}")
        a = np.frombuffer(self.d, "<u4", n // 4, self.o).copy()
        self.o += n
        return a

    def ptrarr(self):
        n = self.u32()
        if n % 4:
            raise ParseError(f"bad pointer array length {n} at {self.o - 4:#x}")
        return [self.obj() for _ in range(n // 4)]

    # objects
    def ptr_ok(self, pos):
        """Could a pointer start at `pos`? null, an object already read, or the next new id (+ a known / new class)."""
        if pos + 4 > len(self.d):
            return False
        oid = struct.unpack_from("<I", self.d, pos)[0]
        if oid == 0 or oid in self.objs:
            return True
        nxt = max(list(self.objs) + list(self.classes) + [0]) + 1
        if oid != nxt or pos + 8 > len(self.d):
            return False
        cid = struct.unpack_from("<I", self.d, pos + 4)[0]
        return cid in self.classes or cid == nxt + 1

    def begin(self):
        """Read a pointer up to the object's own fields.  -> (node, fn): for a new object fn is its class reader, still to
        be run on node.f; for a null pointer (node None) or an object already read fn is None."""
        start = self.o
        oid = self.u32()
        if oid == 0:
            return None, None
        if oid in self.objs:
            return self.objs[oid], None
        cid = self.u32()
        if cid not in self.classes:
            n = self.u32()
            if n > 256 or self.o + n > len(self.d):
                raise ParseError(f"bad class name length {n} at {self.o - 4:#x} (object {oid})")
            self.classes[cid] = self.d[self.o:self.o + n].split(b"\0", 1)[0].decode("latin-1")
            self.o += n
        cls = self.classes[cid]
        fn = _READERS.get(cls)
        if fn is None:
            raise ParseError(f"no reader for class {cls!r} (object {oid} at {start:#x})")
        node = Node(cls, oid, start)
        self.objs[oid] = node
        return node, fn

    def obj(self):
        node, fn = self.begin()
        if fn is not None:
            self.stack.append(node)
            fn(self, node.f)
            self.stack.pop()
        return node

    def where(self):
        """What was being read when it failed: enough in a screenshot of the message to see which layout is new."""
        out = []
        for n in self.stack[-2:]:
            small = {k: v for k, v in n.f.items() if isinstance(v, (int, float, str)) or (isinstance(v, tuple) and len(v) < 9)}
            out.append(f"{n.cls} at {n.offset:#x} {small}")
        a = max(0, self.o - 32)
        return "; ".join(out) + f"; bytes {a:#x}: {self.d[a:a + 64].hex(' ', 4)}"


_READERS = {}


def _reader(name):
    def deco(fn):
        _READERS[name] = fn
        return fn
    return deco


# --------------------------------------------------------------------------- class layouts
def _base(r, f):
    f["version"] = r.u32()        # always 1
    f["name"] = r.string()


def _node(r, f):                  # scene-graph nodes (switches, groups, transforms)
    _base(r, f)
    f["node_version"] = r.u32()   # 1
    f["node_flags"] = r.u32()     # 1
    f["bbox"] = r.f64(6)          # min xyz, max xyz (mostly zero = not set)


@_reader("StateSwitchDescriptor")
def _rd_stateswitch(r, f):
    """Child i is shown while  thresholds[i] <= state[variable] < thresholds[i+1]."""
    _node(r, f)
    f["switch_version"] = r.u32()             # 1 or 2
    f["variable"] = r.string()                # Population, Weekend, Weather, show_..., ...
    if f["switch_version"] >= 2:
        f["flag8"] = r.u8()
    f["count"] = r.u32()
    f["unk_a"] = r.u32()
    f["unk_b"] = r.u32()
    f["thresholds"] = r.darr()                # count + 1 values
    f["children"] = r.ptrarr()                # count pointers (often the same LodSwitch twice)


@_reader("LodSwitchDescriptor")
def _rd_lodswitch(r, f):
    """Child i is shown from distance thresholds[i] on (child 0 = most detailed).  mode=1 marks
    a switch whose children are animation frames rather than distance LODs."""
    _node(r, f)
    f["lod_version"] = r.u32()                # 2
    f["count"] = r.u32()
    f["center"] = r.f64(3)
    f["mode"] = r.u8()
    f["thresholds"] = r.darr()                # count values, metres
    f["children"] = r.ptrarr()                # count pointers (last is often an Empty)


@_reader("GroupDescriptor")
def _rd_group(r, f):
    _node(r, f)
    f["group_version"] = r.u32()
    f["count"] = r.u32()
    f["children"] = r.ptrarr()


def _rd_xform_common(r, f):
    _node(r, f)
    f["xform_version"] = r.u32()
    f["translation"] = r.f64(3)
    f["rotation"] = r.f64(3)                  # (yaw about Z, pitch about Y, roll about X), radians
    f["child"] = r.obj()


@_reader("TransformDescriptor")
def _rd_transform(r, f):
    _rd_xform_common(r, f)


_KEY_DTYPE = np.dtype([("time_ms", "<u4"), ("quat_xyzw", "<f4", 4), ("translation", "<f4", 3)])


@_reader("AnimatedTransformDescriptor")
def _rd_animtransform(r, f):
    _rd_xform_common(r, f)                    # translation/rotation = rest pose
    f["key_version"] = r.u32()
    f["key_variable"] = r.string()            # "timeValue"
    f["key_count"] = r.u32()
    n = r.u32()
    f["keys"] = np.frombuffer(r.raw(n), _KEY_DTYPE).copy()


@_reader("EmptyDescriptor")
def _rd_empty(r, f):
    _base(r, f)


@_reader("ShapeDescriptor")
def _rd_shape(r, f):
    _base(r, f)
    f["shape_version"] = r.u32()
    f["shape_flags"] = r.u32()
    f["appearance"] = r.obj()
    f["geometry"] = r.obj()                   # may be None


@_reader("AppearanceDescriptor")
def _rd_appearance(r, f):
    _base(r, f)
    f["app_version"] = r.u32()                # 2
    # seven u32 slots: 0 = base texture, 2 = second stage (lightmap; Daytona RC's track shadow map "trackmat\sh1.mip"),
    # 4 = environment map and 5 = its mask (Pyongyang garage1: environment.mip + garageside_mask.mip) are Texture
    # pointers (written inline the first time, a 4-byte back-reference after that); 1, 3, 6 are plain values (0).
    t0 = r.obj(); p1 = r.u32()
    t1 = r.obj(); p3 = r.u32()
    t2 = r.obj()
    t3 = r.obj(); p6 = r.u32()
    f["textures"] = [t0, t1, t2, t3]
    f["stage_params"] = [p1, p3, p6]
    f["texture"] = t0
    f["material"] = r.f64(12)                 # 3 rgb colours + (0, alpha_ref?, opacity?)
    f["app_flags"] = r.u32()                  # 2, 3 or 18


@_reader("TextureDescriptor")
def _rd_texture(r, f):
    _base(r, f)
    f["tex_version"] = r.u32()                # 1 or 2
    f["file"] = r.string()                    # e.g. tower.mip
    if f["tex_version"] >= 2:
        f["flag8"] = r.u8()


@_reader("GeometryDescriptor")
def _rd_geometry(r, f):
    _base(r, f)
    f["geom_version"] = r.u32()
    f["vertices"] = r.obj()                   # PlainVertexList
    f["primitives"] = r.obj()                 # TriList / TriStrip, chained through .next


def _rd_uvsets(r, f):
    f["uv_flags"] = r.u32()                   # 3
    # 24 arrays = 12 (u, v) sets; set 0 = base UVs, set 8 (arrays 16, 17) = lightmap UVs
    f["uv_arrays"] = [r.darr() for _ in range(24)]


@_reader("PlainVertexListDescriptor")
def _rd_vertexlist(r, f):
    _base(r, f)
    f["vl_version"] = r.u32()
    f["vl_flags"] = r.u32()
    f["count"] = r.u32()
    f["x"], f["y"], f["z"] = r.darr(), r.darr(), r.darr()
    f["normal_flags"] = r.u32()               # 0
    f["nx"], f["ny"], f["nz"] = r.darr(), r.darr(), r.darr()
    _rd_uvsets(r, f)


def _rd_prim(r, f):
    """A primitive holds the next one of the same geometry in the middle of its own fields:
        base, version, [the next primitive, whole], flags, count, indices
    so a geometry of n strips is n objects deep (241 in one model of the 6,330 looked at).  The chain is read in a loop,
    not by one call inside the other: Python allows about 480 that way, and a bigger model must not be lost to that."""
    chain = [f]
    while True:
        cur = chain[-1]
        _base(r, cur)
        cur["prim_version"] = r.u32()
        node, fn = r.begin()                  # next primitive of the same geometry
        cur["next"] = node
        if fn is None:
            break
        if fn is not _rd_prim:                # something else than a primitive (not seen): read it the ordinary way
            r.stack.append(node)
            fn(r, node.f)
            r.stack.pop()
            break
        chain.append(node.f)
    for cur in reversed(chain):
        cur["prim_flags"] = r.u32()
        cur["count"] = r.u32()
        cur["indices"] = r.iarr()


_READERS["TriListDescriptor"] = _rd_prim
_READERS["TriStripDescriptor"] = _rd_prim


@_reader("PointLightDescriptor")
def _rd_pointlight(r, f):
    """A night-lighting light source (Daytona RC light poles): no geometry."""
    _base(r, f)
    f["light_version"] = r.u32()              # 1
    f["light_type"] = r.u32()                 # 3
    f["intensity"] = r.f64()                  # 0.7
    f["range"] = r.f32(3)                     # 400, 400, 400
    f["colour"] = r.f32(3)                    # 0.2, 0.2, 0.2
    f["position"] = r.f64(3)


@_reader("AppNodeDescriptor")
def _rd_appnode(r, f):
    """sky.3do: a text block of scene settings (world diffuse / ambient colour, sun yaw & pitch, fog, lens flare, environment
    maps) wrapped around the sky dome."""
    _node(r, f)
    f["app_node_version"] = r.u32()
    f["app_kind"] = r.u32()                   # 1 = lighting text, 2 = environment map text
    f["text"] = r.string()
    f["child"] = r.obj()


@_reader("SelfLightingDescriptor")
def _rd_selflighting(r, f):
    """A node whose child is drawn with its own light (Monaco 2016's dayjumbo.3do: the video screen, 50 animation frames).
    Layout from that one model (both copies end exactly at the end of the file): node, u32 version 1, three bytes (0, 0, 1),
    nine doubles (1 1 1, 1 1 1, 0.7 0.7 0.7: three colours), the child.  What each byte and colour does is not worked out;
    another version is refused rather than misread."""
    _node(r, f)
    f["sl_version"] = r.u32()
    if f["sl_version"] != 1:
        raise ParseError(f"SelfLighting version {f['sl_version']} is not known (1 is) at {r.o - 4:#x}")
    f["sl_flags"] = (r.u8(), r.u8(), r.u8())
    f["sl_colours"] = r.f64(9)
    f["child"] = r.obj()


@_reader("BillboardDescriptor")
def _rd_billboard(r, f):
    """A picture NR2003 turns to face the camera (Monaco 2016 RN's lamp01a.3do / light2.3do: the glow of a street lamp).
    Layout from that one model: node, u32 version 1, three doubles = where the child's origin stands in the parent's frame
    (0, 0.04, 8.394: the lamp's head, the post is 8.68 m high and the 2.9 m glow picture is centred on its own origin),
    three doubles = the axis it turns about (0, 0, 1), the child.  Another version is refused rather than misread."""
    _node(r, f)
    f["bb_version"] = r.u32()
    if f["bb_version"] != 1:
        raise ParseError(f"Billboard version {f['bb_version']} is not known (1 is) at {r.o - 4:#x}")
    f["position"] = r.f64(3)
    f["axis"] = r.f64(3)
    f["child"] = r.obj()


# ---- .ptf classes
@_reader("TrackDescriptor")
def _rd_track(r, f):
    _base(r, f)
    f["track_version"] = r.u32()              # 6
    f["num_segments"] = r.u32()
    f["flag8"] = r.u8()
    r.track_v8 = f["track_version"] >= 8          # later readers (TextureCoords) change with the track file version
    if f["track_version"] >= 8:
        # version 8 (2021 tracks, Pyongyang): 3 doubles, two u32s, then a sized block of lighting floats
        f["environment"] = r.f64(3)
        f["env_u32"] = (r.u32(), r.u32())
        f["env_blob"] = r.raw(r.u32()) if f["env_u32"][1] else b""          # a count of 0 (Road Atlanta): no block at all
    else:
        f["environment"] = r.f64(21)          # sun direction (3), light/fog values ...
    f["unk"] = r.u32()
    f["num_details"] = r.u32()
    # version 8 writes no array at all for "none of them" (Williams Grove: no details): then the next count follows at once, and
    # that one's array is exactly 4 bytes an entry (or left out as well, when it is 0: then the segments' array comes)
    v8 = f["track_version"] >= 8
    a, b, c = struct.unpack_from("<3I", r.d, r.o) if r.o + 12 <= len(r.d) else (0, 0, 0)
    left_out = b == 4 * a if a else b == 4 * f["num_segments"] and c != 4 * b
    f["details"] = [] if v8 and not f["num_details"] and b and left_out else r.ptrarr()    # TrackDetail = decals (S/F line)
    f["num_tsos"] = r.u32()
    peek = struct.unpack_from("<I", r.d, r.o)[0] if r.o + 4 <= len(r.d) else 0
    f["tsos"] = [] if v8 and not f["num_tsos"] and peek == 4 * f["num_segments"] else r.ptrarr()     # TSOReference = object placements
    f["segments"] = r.ptrarr()                # num_segments Segment objects


@_reader("TrackDetailDescriptor")
def _rd_trackdetail(r, f):
    _base(r, f)
    f["detail_flags"] = r.u32()
    f["appearance"] = r.obj()
    # (dlong, dlat of the centre, size x, size y, world heading) - see _detail_mesh
    f["params"] = r.f64(5)
    f["u"] = r.darr()
    f["v"] = r.darr()


@_reader("TSOReferenceDescriptor")
def _rd_tsoref(r, f):
    _base(r, f)
    f["ref_version"] = r.u32()
    f["position"] = r.f64(3)                  # world x, y, z
    f["rotation"] = r.f64(3)                  # yaw, pitch, roll (radians) - same as Transform
    f["tso"] = r.obj()
    if f["ref_version"] >= 6:
        # version 6 (2021 tracks; Detroit's version 1 has none): u32 0, u8 static. A non-static object carries a path record
        # (char[32] .pth file, u32, f32 speed) + u32: Daytona RC's helicopter / cessna / blimp fly along it; Pyongyang's
        # cones / cars have it empty (objects a car can knock away). Then u32 n animated parts (char[32] name, u32, f32:
        # NavLight, HeliFrame) and the sound file as a string (empty = length 1).
        f["ref_a"] = r.u32()
        f["static"] = r.u8()
        if not f["static"]:
            f["path"] = _fixed_rec(r)
            f["path_u32"] = r.u32()
        f["path_parts"] = [_fixed_rec(r) for _ in range(r.u32())]
        f["sound"] = r.string()


def _fixed_rec(r):
    name = r.raw(32).split(b"\0", 1)[0].decode("latin-1")
    return (name, r.u32(), r.f32())


@_reader("TSODescriptor")
def _rd_tso(r, f):
    _base(r, f)
    f["tso_version"] = r.u32()
    f["file"] = r.string()                    # e.g. tree3.3do
    f["comment"] = r.string()                 # "(N2003 Converter:- Copyright (c) Dave Noonan 2003)"
    f["flag8"] = r.u8() if f["tso_version"] >= 3 else 0          # version 2 (La Crosse 2001) has no flag


@_reader("SegmentDescriptor")
def _rd_segment(r, f):
    _base(r, f)
    f["seg_version"] = r.u32()
    f["num_x"] = r.u32()
    f["x_sections"] = r.ptrarr()
    f["num_f"] = r.u32()
    f["f_sections"] = r.ptrarr()
    f["num_w"] = r.u32()
    # version 2 writes no array at all for a segment without walls (Daytona RC's infield road)
    heads = r.ptrarr() if (f["num_w"] or f["seg_version"] < 2) else []
    walls = []
    for w in heads:                           # follow version-8 wall chains (W_Section.next); entries may be null
        while w is not None and w not in walls:
            walls.append(w)
            w = w.f.get("next")
    f["w_heads"] = heads
    f["w_sections"] = walls
    if f["seg_version"] >= 2:
        # version 2 (2021 tracks, Pyongyang): kind (0 straight / 1 arc) first, the geometry, then two u32s and two flag bytes
        f["kind"] = r.u32()
        f["start"] = r.f64(3)
        f["end"] = r.f64(3)
        # two flag bytes, then two optional sized float32 arrays (written only when their count is not 0): n1 x 3 values
        # (Daytona RC: 0.25, 1.007, 0) and n2 lateral bands of (dlat start, dlat end, value start, value end)
        # (Daytona RC seg 0: -3.0 / 9.2 at 1.0 and 10.6 at 0.4: grip or groove bands); Pyongyang has neither
        f["tail"] = (r.u8(), r.u8())
        n1 = r.u32()
        f["seg_marks"] = np.frombuffer(r.raw(r.u32()), "<f4").reshape(-1, 3).copy() if n1 else np.zeros((0, 3), np.float32)
        nb = r.u32()
        f["bands"] = np.frombuffer(r.raw(r.u32()), "<f4").reshape(-1, 4).copy() if nb else np.zeros((0, 4), np.float32)
    else:
        f["kind"] = r.u32()                   # 0 = straight, 1 = circular arc
        f["start"] = r.f64(3)                 # x, y, heading of the dlat=0 line
        f["end"] = r.f64(3)
        f["tail"] = (r.u8(), r.u8())


@_reader("X_SectionDescriptor")
def _rd_xsection(r, f):
    _base(r, f)
    f["xs_version"] = r.u32()
    if f["xs_version"] >= 3:
        # version 3 (2021 tracks, Pyongyang): per end f32 dlat, f64 height, u32; then 3 bytes. Stored in version 2's layout
        # version 3: per end f32 dlat, f64 height, f32 (slope?); then u8 flag and two point lists, each
        # u8 n, f32[n], u8[n] (Pyongyang: none, or 2 in either list)
        a = (r.f32(), r.f64(), r.f32())
        b = (r.f32(), r.f64(), r.f32())
        f["values"] = (float(a[0]), float(a[1]), float(a[2]), float(b[0]), float(b[1]), float(b[2]))
        f["xs_flag"] = r.u8()
        # two end records (segment start / end), each u8 type: 0 = none, 2 = (f32, f32, u8, u8) (Pyongyang; the two bytes
        # are this cross section's own index), 1 = (f32, f32) (Daytona RC)
        lists = []
        for _ in range(2):
            t = r.u8()
            if t == 2:
                lists.append((r.f32(2), tuple(r.raw(2))))
            elif t == 1:
                lists.append((r.f32(2), ()))
            elif t == 0:
                lists.append(((), ()))
            else:
                raise ParseError(f"unknown X_Section end record type {t} at {r.o - 1:#x}")
        f["xs_points"] = lists
    else:
        f["values"] = r.f64(6)                # (dlat, z, ?) at segment start, same at end
        f["flag8"] = r.u8()


@_reader("F_SectionDescriptor")
def _rd_fsection(r, f):
    """One lateral boundary: dlat at segment start/end.  The surface strip runs from this boundary
    to the next F_Section's boundary; the last F_Section has no appearance."""
    _base(r, f)
    f["fs_version"] = r.u32()                 # 4 (Detroit), 5 (2021 tracks: float32 dlats)
    if f["fs_version"] >= 5:                  # La Crosse 2001: a version 6 track with the later strips and their texture data
        r.track_v8 = True
    f["dlat"] = tuple(float(x) for x in (r.f32(2) if f["fs_version"] >= 5 else r.f64(2)))
    f["flag8"] = r.u8()
    f["surface"] = r.u32()                    # see SURFACE_NAMES
    f["surface_kind"] = r.u32()               # see SURFACE_KIND_NAMES
    f["appearance"] = r.obj()
    if _textured(f["appearance"]):            # an untextured appearance (plain colour, Daytona RC) has no TextureCoords
        r.tc_ctx = "floor"
        f["texcoords"] = r.obj()


def _textured(app):
    return app is not None and any(t is not None for t in app.f["textures"])


@_reader("TextureCoordsDescriptor")
def _rd_texcoords(r, f):
    _base(r, f)
    f["tc_version"] = r.u32()
    f["count"] = r.u32()                      # 4 corners
    _rd_uvsets(r, f)
    # one block per UV stage in use (set 0 = base texture, set 8 = the appearance's 2nd stage: Daytona RC's shadow map):
    # u8 flag, and on track version 8 with flag 0 the UV generation data. Its size depends on the owner:
    # floor strips (F_Section) 2 x (u8 enabled, f64 scale) + 3 f64 (offsets); wall faces 2 x (u8 enabled, f64 scale, f64 offset)
    stages = max(1, sum(1 for i in range(0, 24, 2) if len(f["uv_arrays"][i])))
    f["uv_scale"] = []
    for k in range(stages):
        flag = r.u8()
        if k == 0:
            f["flag8"] = flag
        if getattr(r, "track_v8", False) and flag == 0:
            if getattr(r, "tc_ctx", "floor") == "wall":
                f["uv_scale"].append([(r.u8(), r.f64(), r.f64()) for _ in range(2)])
            else:
                f["uv_scale"].append([(r.u8(), r.f64()) for _ in range(2)] + [r.f64(3)])


@_reader("W_SectionDescriptor")
def _rd_wsection(r, f):
    _base(r, f)
    f["ws_version"] = r.u32()                 # 7
    # track-facing side, segment start / end; version 5 (Rouen, an early track) has doubles, as the floor strips up to version 4
    f["dlat"] = tuple(float(x) for x in (r.f32(2) if f["ws_version"] >= 6 else r.f64(2)))
    f["flag8"] = r.u8()
    f["w3"] = r.u32()
    f["dims"] = r.f64(6)                      # height start, height end, 4 thicknesses
    f["w1"] = r.u32()
    f["wall_type"] = r.u32() if f["ws_version"] >= 7 else 0                 # 0 = solid wall, 1 = catch fence
    if f["wall_type"] == 1:
        # catch fence lean profile: f32, u32 (4 on Detroit / Pyongyang, 10 on Daytona RC: not a count), then 8 f32
        # (4 lateral offsets, 4 heights)
        f["fence_a"] = r.f32()
        f["fence_kind"] = r.u32()
        prof = r.f32(8)
        f["fence_n"] = 4
        f["fence_x"], f["fence_y"] = prof[:4], prof[4:]
        f["fence_b"] = (4, 0, 0)                          # old field names, kept for the mesh code
        f["fence_profile"] = tuple(prof[2:])
    elif f["wall_type"] != 0:
        raise ParseError(f"unknown wall type {f['wall_type']} at {r.o:#x}")
    f["flags"] = r.u32()                      # bit0: body towards +dlat, bit1: towards -dlat
    f["unk_h"] = (r.u32(), r.u32(), r.u32())
    faces = []
    # a wall is one or more SECTIONS along its length (unk_h[0]).  Each: front, top, back, start cap, end cap (a cap is often
    # null), then - except after the last - f64: the fraction of the wall's length where the next section starts.
    # Proof: BullRing's texture runs 201.0 -> 208.4 -> 241.6 and the number is 0.1807; BBMC Daytona 2020 has a cap in the
    # middle (a SAFER barrier ends there), which broke the old reading "two caps after the last section" (1.0.0 - 1.0.3).
    f["splits"] = []

    def slot():
        app = r.obj()
        r.tc_ctx = "wall"
        faces.append((app, r.obj() if _textured(app) else None))
    n = max(1, f["unk_h"][0])
    for k in range(n):
        for _ in range(5):
            slot()
        if k < n - 1:
            f["splits"].append(r.f64())
    f["faces"] = faces



# ------------------------------------------------------------------------------- parsing
def parse(data, strict=True):
    """Parse a whole .3do / .ptf buffer.  Returns (root Node, {objectId: Node}).
    Raises ParseError unless the graph consumes the buffer exactly (zero bytes after it are padding).

    Padding: the SAME model is found with different numbers of zero bytes after its graph in different tracks (774 of the
    1,125 models that occur more than once in 51 track archives: fence_cone.3do with 0 in Kentucky, 7 in Indianapolis, 28 in
    Atlanta 2022), so those bytes are what a repacking tool left, not model data; no file has anything but zeros there.
    (Until 1.0.4 more than 16 of them was an error, which lost six of Atlanta 2022's models.)
    strict=False (models): leftovers of an older, larger file behind a whole graph are fine too. The graph says itself where it ends;
    EuroSpeedway's main grandstand (8,458 triangles), Nelson Ledges' bridge and Mallala's stand were left out for them (2026-12-25)."""
    r = _Reader(data)
    try:
        root = r.obj()
    except (struct.error, IndexError) as e:
        raise ParseError(f"ran out of data at {r.o:#x}: {e} | {r.where()}") from None
    except ParseError as e:
        raise ParseError(f"{e} | {r.where()}") from None
    except RecursionError:
        raise ParseError(f"objects nested too deep at {r.o:#x} (a chain of more than ~{sys.getrecursionlimit() // 2} primitives)") from None
    rest = r.d[r.o:]
    if any(rest) and (strict or not any(n.cls == "ShapeDescriptor" for n in r.objs.values())):
        raise ParseError(f"parse stopped at {r.o:#x} of {len(r.d):#x}: {len(rest)} bytes left, starting {rest[:16].hex(' ', -4)}")
    return root, r.objs


# ------------------------------------------------------------------------------- 3do models
def euler_matrix(yaw, pitch=0.0, roll=0.0):
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll)  (right-handed, radians).  Matches the quaternion keys
    of AnimatedTransform and the TSO placements."""
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return rz @ ry @ rx


# state values used to decide the "default" visibility of StateSwitch children
DEFAULT_STATE = {
    "Population": 2.0,          # thresholds are [1, 2.9] / [0, 2.9]: shown at normal crowd level
    "Weekend": 2.0,             # 0 = practice, 1 = qualifying, 2 = race (children ranges 0/1/2..2.9)
    "Weather": 0.0,
}


def _default_value(var):
    if var in DEFAULT_STATE:
        return DEFAULT_STATE[var]
    if var.startswith("show_nonanimated"):
        return 1.0              # show the static flagger, hide the animated flag variants
    if var.endswith("_show"):
        return 0.0
    return None                 # unknown: child 0 is the default


def _strip_triangles(idx):
    tris = []
    for i in range(len(idx) - 2):
        a, b, c = int(idx[i]), int(idx[i + 1]), int(idx[i + 2])
        if a == b or b == c or a == c:
            continue
        tris.append((a, b, c) if i % 2 == 0 else (b, a, c))
    return tris


def _geometry_mesh(geom):
    vl = geom.f["vertices"]
    if vl is None:
        return None
    n = vl.f["count"]
    pos = np.stack([vl.f["x"], vl.f["y"], vl.f["z"]], 1) if n else np.zeros((0, 3))
    nrm = None
    if len(vl.f["nx"]) == n and n:
        nrm = np.stack([vl.f["nx"], vl.f["ny"], vl.f["nz"]], 1)
    uv = uv2 = None
    ua = vl.f["uv_arrays"]
    if len(ua[0]) == n and len(ua[1]) == n and n:
        uv = np.stack([ua[0], ua[1]], 1)
    if len(ua[16]) == n and len(ua[17]) == n and n:
        uv2 = np.stack([ua[16], ua[17]], 1)
    tris = []
    p = geom.f["primitives"]
    seen = set()
    while p is not None and p.oid not in seen:
        seen.add(p.oid)
        idx = p.f["indices"]
        if p.cls == "TriListDescriptor":
            tris.extend(map(tuple, idx[:len(idx) // 3 * 3].reshape(-1, 3).tolist()))
        else:
            tris.extend(_strip_triangles(idx))
        p = p.f.get("next")
    ind = np.array(tris, np.uint32).reshape(-1, 3)
    if len(ind) and ind.max() >= n:
        raise ParseError(f"index {ind.max()} out of range ({n} vertices)")
    # nothing that is not a number leaves the reader: the build writes normals and UVs into the game's mesh as they are
    fixed = {}
    if nrm is not None:
        nrm, k = _finite_normals(pos, nrm, ind)
        if k:
            fixed["normals"] = k
    if uv is not None:
        uv, k = _finite_uvs(uv, ind)
        if k:
            fixed["uvs"] = k
    if uv2 is not None:
        uv2, _ = _finite_uvs(uv2, ind)
    return pos, nrm, uv, uv2, ind, fixed


def _finite_normals(pos, nrm, ind):
    """(normals, how many were replaced).  A vertex normal that is not a number (IRP's scales.3do: 46 of 552 vertices; 23
    vertex lists in 6,330 models) or has no length (121 vertices in 16 lists) is replaced by the normal of the triangles
    around that vertex, on the side the model's own good normals lie (up when no triangle uses it).  Every other normal
    is returned as it is."""
    ok = np.isfinite(nrm).all(1)
    ln = np.zeros(len(nrm))
    ln[ok] = np.linalg.norm(nrm[ok], axis=1)
    bad = ~ok | (ln < 1e-6)
    if not bad.any():
        return nrm, 0
    acc = np.zeros((len(pos), 3))
    if len(ind):
        a, b, c = pos[ind[:, 0]], pos[ind[:, 1]], pos[ind[:, 2]]
        fn = np.cross(b - a, c - a)
        fn[~np.isfinite(fn).all(1)] = 0.0
        for k in range(3):
            np.add.at(acc, ind[:, k], fn)
    dots = (acc[~bad] * nrm[~bad]).sum(1)
    sign = -1.0 if (dots < 0).sum() > (dots > 0).sum() else 1.0      # the winding the good normals go with
    new = acc[bad] * sign
    length = np.linalg.norm(new, axis=1, keepdims=True)
    new = np.where(length > 1e-12, new / np.where(length > 1e-12, length, 1.0), np.array([0.0, 0.0, 1.0]))
    out = np.array(nrm, np.float64)
    out[bad] = new
    return out, int(bad.sum())


def _finite_uvs(uv, ind):
    """(uvs, how many were replaced).  A texture coordinate that is not a number (Monaco 2016's build003.3do: 8 of 234
    vertices) becomes the mean of the vertices it shares a triangle with (0 when they are no numbers either)."""
    bad = ~np.isfinite(uv).all(1)
    if not bad.any():
        return uv, 0
    out = np.array(uv, np.float64)
    out[bad] = 0.0
    acc, cnt = np.zeros((len(uv), 2)), np.zeros(len(uv))
    for k in range(3 if len(ind) else 0):
        for j in (1, 2):
            dst, src = ind[:, k], ind[:, (k + j) % 3]
            m = bad[dst] & ~bad[src]
            np.add.at(acc, dst[m], out[src[m]])
            np.add.at(cnt, dst[m], 1.0)
    have = bad & (cnt > 0)
    out[have] = acc[have] / cnt[have][:, None]
    return out, int(bad.sum())


def load_3do(data, state=None):
    """Meshes of a .3do model in model space (Transform/AnimatedTransform rest poses applied).

    Each mesh: dict(name, texture, lightmap, positions (N,3) f32, normals (N,3) f32 or None,
    uvs (N,2) f32 or None, uv2 (lightmap UVs) or None, indices (M,3) u32, lod (index in the
    innermost LodSwitch, 0 = most detailed), lod_levels [(switch oid, child index, near distance)],
    states [(variable, child index, lo, hi)], default (True if visible with DEFAULT_STATE / `state`
    and lod 0 everywhere), material (12 doubles), self_lit (under a SelfLighting node: a video screen),
    billboard (None, or dict(pivot, axis) in model space: NR2003 turns the piece about that axis through that point to
    face the camera; here it stands as it is stored), repaired ({} or the counts of normals / uvs that were not numbers
    in the file and were replaced, see _finite_normals / _finite_uvs)).
    Z up, metres.  A Shape reached twice under the same transform (e.g. one LodSwitch shared by
    two Weekend states) is emitted once; `states` is a visible path if any, other paths are in
    `alt_states`."""
    root, _ = parse(data, strict=False)
    st = dict(DEFAULT_STATE)
    if state:
        st.update(state)
    meshes, emitted = [], {}

    def visit(node, M, lods, states, visible, tags=None):
        if node is None:
            return
        tags = tags or {}
        c = node.cls
        if c == "StateSwitchDescriptor":
            var, thr = node.f["variable"], node.f["thresholds"]
            val = st.get(var, _default_value(var))
            k = len(node.f["children"])
            # practice and qualifying listed, but no entry for the race: the last one goes on (The Bend's and Monza's stands were
            # empty). A switch with one entry is meant for that day only and stays off.
            last = var == "Weekend" and k > 1 and len(thr) > k and val == float(thr[k])
            for i, ch in enumerate(node.f["children"]):
                lo = float(thr[i]) if i < len(thr) else float("nan")
                hi = float(thr[i + 1]) if i + 1 < len(thr) else float("inf")
                show = (i == 0) if val is None else (lo <= val < hi) or (last and i == k - 1)
                visit(ch, M, lods, states + [(var, i, lo, hi)], visible and show, tags)
        elif c == "LodSwitchDescriptor":
            thr = node.f["thresholds"]
            for i, ch in enumerate(node.f["children"]):
                near = float(thr[i]) if i < len(thr) else float("nan")
                visit(ch, M, lods + [(node.oid, i, near)], states, visible and i == 0, tags)
        elif c == "GroupDescriptor":
            for ch in node.f["children"]:
                visit(ch, M, lods, states, visible, tags)
        elif c == "AppNodeDescriptor":
            visit(node.f["child"], M, lods, states, visible, tags)
        elif c == "SelfLightingDescriptor":
            visit(node.f["child"], M, lods, states, visible, dict(tags, self_lit=True))
        elif c == "BillboardDescriptor":
            T = np.eye(4)
            T[:3, 3] = node.f["position"]              # the child is modelled round its own origin
            M2 = M @ T
            bb = dict(pivot=[float(x) for x in M2[:3, 3]], axis=[float(x) for x in M[:3, :3] @ np.asarray(node.f["axis"], float)])
            visit(node.f["child"], M2, lods, states, visible, dict(tags, billboard=bb))
        elif c in ("TransformDescriptor", "AnimatedTransformDescriptor"):
            T = np.eye(4)
            T[:3, :3] = euler_matrix(*node.f["rotation"])
            T[:3, 3] = node.f["translation"]
            visit(node.f["child"], M @ T, lods, states, visible, tags)
        elif c == "ShapeDescriptor":
            geom = node.f["geometry"]
            if geom is None:
                return
            key = (node.oid, M.tobytes())
            if key in emitted:                     # shared sub-graph reached again
                m = emitted[key]
                m["alt_states"].append(list(states))
                if visible and not m["default"]:
                    m.update(default=True, states=list(states), lod_levels=list(lods),
                             lod=lods[-1][1] if lods else 0)
                return
            g = _geometry_mesh(geom)
            if g is None:
                return
            pos, nrm, uv, uv2, ind, fixed = g
            pos = pos @ M[:3, :3].T + M[:3, 3]
            if nrm is not None:
                nrm = nrm @ M[:3, :3].T
            app = node.f["appearance"]
            tex = app.f["texture"] if app is not None else None
            m = dict(
                name=node.f["name"],
                texture=tex.f["file"] if tex is not None else None,
                colour=(tuple(float(x) for x in app.f["material"][:3]) if app is not None and tex is None else None),       # a plain colour
                lightmap=(app.f["textures"][1].f["file"] if app is not None and app.f["textures"][1] is not None else None),
                positions=pos.astype(np.float32),
                normals=None if nrm is None else nrm.astype(np.float32),
                uvs=None if uv is None else uv.astype(np.float32),
                uv2=None if uv2 is None else uv2.astype(np.float32),
                indices=ind,
                lod=lods[-1][1] if lods else 0,
                lod_levels=list(lods),
                states=list(states),
                alt_states=[],
                default=bool(visible),
                material=app.f["material"] if app is not None else None,
                app_flags=app.f.get("app_flags") if app is not None else None,
                self_lit=bool(tags.get("self_lit")),
                billboard=tags.get("billboard"),
                repaired=fixed,
            )
            emitted[key] = m
            meshes.append(m)
        # EmptyDescriptor and anything else: nothing to draw

    visit(root, np.eye(4), [], [], True)
    return meshes


# ------------------------------------------------------------------------------- .ptf track
SURFACE_NAMES = {          # F_Section.surface, named from the textures that use each code
    0: "none",             # last boundary of a segment, no strip
    1: "asphalt",          # racing surface (Asphalt.mip, yellowline.mip)
    2: "pit_asphalt",      # asphalt_01.mip (pit lane)
    3: "grass",
    4: "concrete",         # concrete_01.mip (pit stall boxes)
    5: "asphalt_other",    # asphalt.mip
}
SURFACE_KIND_NAMES = {     # F_Section.surface_kind (guess: grip class)
    1: "road",             # Asphalt.mip
    2: "paved_offline",    # asphalt_01 / concrete_01 / asphalt.mip
    3: "paint",            # yellowline.mip
    4: "grass",            # Grass.mip and the empty last boundary
}
DRIVABLE = (1, 2, 4, 5)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Centerline:
    """The dlat=0 reference line: a closed chain of straights and circular arcs.
    dlong = arc length along it from the start of segment 0 (Detroit: 3379.5917 m,
    track.ini 3379.59); positive dlat = left of the driving direction."""

    def __init__(self, segments):
        self.segs = []
        s0 = 0.0
        for i, seg in enumerate(segments):
            x0, y0, h0 = seg.f["start"]
            x1, y1, h1 = seg.f["end"]
            chord = math.hypot(x1 - x0, y1 - y0)
            dh = _wrap(h1 - h0)
            if seg.f["kind"] == 1 and abs(dh) > 1e-9:
                R = chord / (2 * math.sin(abs(dh) / 2))
                sgn = 1.0 if dh > 0 else -1.0
                cx = x0 - sgn * R * math.sin(h0)
                cy = y0 + sgn * R * math.cos(h0)
                L = R * abs(dh)
            else:
                R, sgn, cx, cy, L = math.inf, 0.0, 0.0, 0.0, chord
            self.segs.append(dict(index=i, s0=s0, length=L, x0=x0, y0=y0, h0=h0, x1=x1, y1=y1,
                                  h1=h1, R=R, sgn=sgn, cx=cx, cy=cy, node=seg))
            s0 += L
        self.length = s0
        self.starts = np.array([s["s0"] for s in self.segs])
        # sanity: arcs must land on their recorded end point (source data has ~mm float noise)
        self.max_end_error = 0.0
        for s in self.segs:
            x, y, h = self._seg_point(s, np.array([s["length"]]))
            err = math.hypot(x[0] - s["x1"], y[0] - s["y1"])
            self.max_end_error = max(self.max_end_error, err)
            if err > 0.5:                 # Mid-Ohio 2019 is 9 cm off in one corner: a step nobody sees, no broken file
                raise ParseError(f"segment {s['index']} geometry mismatch ({err:.4f} m)")

    @staticmethod
    def _seg_point(s, ds):
        if s["sgn"] == 0.0:
            c, sn = math.cos(s["h0"]), math.sin(s["h0"])
            return s["x0"] + ds * c, s["y0"] + ds * sn, np.full_like(ds, s["h0"])
        h = s["h0"] + s["sgn"] * ds / s["R"]
        R, sg = s["R"], s["sgn"]
        return s["cx"] + sg * R * np.sin(h), s["cy"] - sg * R * np.cos(h), h

    def locate(self, dlong):
        """(segment index array, fraction t in [0,1]) for dlong (wrapped into one lap)."""
        d = np.mod(np.asarray(dlong, float), self.length)
        k = np.clip(np.searchsorted(self.starts, d, side="right") - 1, 0, len(self.segs) - 1)
        lens = np.array([self.segs[i]["length"] for i in range(len(self.segs))])
        t = (d - self.starts[k]) / lens[k]
        return k, np.clip(t, 0.0, 1.0)

    def point(self, dlong):
        """x, y, heading of the reference line at dlong (vectorised)."""
        d = np.mod(np.atleast_1d(np.asarray(dlong, float)), self.length)
        k, _ = self.locate(d)
        x = np.empty_like(d)
        y = np.empty_like(d)
        h = np.empty_like(d)
        for i in np.unique(k):
            m = k == i
            s = self.segs[i]
            x[m], y[m], h[m] = self._seg_point(s, d[m] - s["s0"])
        return x, y, h

    def _xs(self, i):
        """(n, 6) array of segment i's X_Section values (dlat, height, grade at the start; the same at the end), or None."""
        s = self.segs[i]
        if "xs" not in s:
            xs = s["node"].f["x_sections"]
            s["xs"] = np.array([x.f["values"] for x in xs], float) if xs else None
        return s["xs"]

    def seg_height(self, i, t, dlat):
        """Surface height in segment i at fraction t along it and lateral position dlat (arrays, broadcast together).

        Each X_Section is a line along the segment (its dlat runs linearly from the segment's start to its end) with a
        height AND a longitudinal grade (dz per metre of dlong) at both ends: the height along the line is the cubic
        Hermite curve through them. Heights and grades are exactly continuous across every segment joint on Bathurst,
        Daytona RC, Pyongyang and New Smyrna, so the surface has no kinks (straight-line interpolation was up to 4.4 m
        off on Bathurst's mountain and 1.2 m in Pyongyang's banking transitions). Across the track the surface is
        piecewise linear between the lines and level beyond the outermost ones."""
        v = self._xs(i)
        t = np.asarray(t, float)
        dlat = np.asarray(dlat, float)
        shp = np.broadcast(t, dlat).shape
        if v is None or not v[:, [1, 2, 4, 5]].any():
            return np.zeros(shp)
        tt = np.broadcast_to(t, shp).reshape(-1, 1)
        dl = np.broadcast_to(dlat, shp).reshape(-1)
        L = self.segs[i]["length"]
        t2, t3 = tt * tt, tt * tt * tt
        pz = ((2 * t3 - 3 * t2 + 1) * v[:, 1] + (t3 - 2 * t2 + tt) * L * v[:, 2]
              + (3 * t2 - 2 * t3) * v[:, 4] + (t3 - t2) * L * v[:, 5])            # (N, lines)
        if v.shape[0] == 1:
            return pz[:, 0].reshape(shp)
        pl = v[:, 0] + (v[:, 3] - v[:, 0]) * tt
        order = np.argsort(pl, axis=1, kind="stable")
        pl = np.take_along_axis(pl, order, 1)
        pz = np.take_along_axis(pz, order, 1)
        idx = np.clip((pl < dl[:, None]).sum(1), 1, pl.shape[1] - 1)
        r = np.arange(len(dl))
        x0, x1, z0, z1 = pl[r, idx - 1], pl[r, idx], pz[r, idx - 1], pz[r, idx]
        dx = x1 - x0
        w = np.clip((dl - x0) / np.where(np.abs(dx) < 1e-9, 1.0, dx), 0.0, 1.0)
        return (z0 + (z1 - z0) * w).reshape(shp)

    def height(self, dlong, dlat):
        """Surface height at (dlong, dlat) (vectorised): see seg_height."""
        dlong = np.atleast_1d(np.asarray(dlong, float))
        dlat = np.broadcast_to(np.asarray(dlat, float), dlong.shape)
        k, t = self.locate(dlong)
        z = np.zeros_like(dlong)
        for i in np.unique(k):
            m = k == i
            z[m] = self.seg_height(i, t[m], dlat[m])
        return z

    def locate_xy(self, x, y, near=None, reach=100.0):
        """World (x, y) -> (dlong, dlat) on the nearest segment (scalar).  near: only segments within `reach` metres of that
        dlong (a point in the infield can be as close to the other side of the track)."""
        best = None
        for s in self.segs:
            if near is not None:
                gap = (s["s0"] + s["length"] / 2 - near + self.length / 2) % self.length - self.length / 2
                if abs(gap) > s["length"] / 2 + reach:
                    continue
            if s["sgn"] == 0.0:
                c, sn = math.cos(s["h0"]), math.sin(s["h0"])
                dx, dy = x - s["x0"], y - s["y0"]
                d, lat = dx * c + dy * sn, -dx * sn + dy * c
            else:
                sg = s["sgn"]
                dx, dy = x - s["cx"], y - s["cy"]
                h = math.atan2(sg * dx, -sg * dy)
                d = _wrap((h - s["h0"]) * sg) * s["R"]
                lat = sg * (s["R"] - math.hypot(dx, dy))
            over = max(0.0, -d, d - s["length"])
            score = over * 4.0 + abs(lat)
            if best is None or score < best[0]:
                best = (score, s["s0"] + min(max(d, 0.0), s["length"]), lat)
        return best[1], best[2]

    def dlong_dlat_to_xyz(self, dlong, dlat, height=0.0):
        """NR2003 (dlong, dlat[, height above surface]) -> world (N,3).  Vectorised."""
        dlong = np.atleast_1d(np.asarray(dlong, float))
        dlat = np.broadcast_to(np.asarray(dlat, float), dlong.shape)
        x, y, h = self.point(dlong)
        z = self.height(dlong, dlat) + height
        return np.stack([x - dlat * np.sin(h), y + dlat * np.cos(h), z], 1)

    def surface_at(self, dlong, dlat):
        """F_Section strip under (dlong, dlat): list of (surface, surface_kind, texture) or None."""
        k, t = self.locate(np.atleast_1d(dlong))
        dlat = np.broadcast_to(np.asarray(dlat, float), k.shape)
        out = []
        for i, tt, dl in zip(k, t, dlat):
            fs = self.segs[i]["node"].f["f_sections"]
            b = [f.f["dlat"][0] + (f.f["dlat"][1] - f.f["dlat"][0]) * tt for f in fs]
            hit = None
            for j in range(len(fs) - 1):
                if fs[j].f["appearance"] is not None and b[j] <= dl <= b[j + 1]:
                    hit = (fs[j].f["surface"], fs[j].f["surface_kind"], _tex_name(fs[j].f["appearance"]))
                    break
            out.append(hit)
        return out

    def drivable_dlat_range(self, dlong):
        """(lo, hi) dlat of the contiguous drivable strip set nearest dlat 0 at dlong."""
        k, t = self.locate(np.atleast_1d(dlong))
        res = []
        for i, tt in zip(k, t):
            fs = self.segs[i]["node"].f["f_sections"]
            b = [f.f["dlat"][0] + (f.f["dlat"][1] - f.f["dlat"][0]) * tt for f in fs]
            spans = [(b[j], b[j + 1]) for j in range(len(fs) - 1)
                     if fs[j].f["appearance"] is not None and fs[j].f["surface"] in DRIVABLE]
            res.append(spans)
        return res


def _tex_name(app):
    if app is None or app.f.get("texture") is None:
        return None
    return app.f["texture"].f["file"]


def _corner_uv(tc, stats=None):
    if tc is None:
        return None
    ua = tc.f["uv_arrays"]
    if len(ua[0]) < 4 or len(ua[1]) < 4:
        return None
    return _finite_corners(np.stack([ua[0][:4], ua[1][:4]], 1), stats)


def _finite_corners(q, stats=None):
    """Corner texture coordinates with nothing that is not a number in them.  The track editor stores infinity / NaN for
    an axis whose picture scale is 0 (its uv_scale record is (0, 0.0) every time): 79 of the 163,695 TextureCoords of 85
    track files, always all four corners of the axis.  57 are the base picture's (the other 22 belong to the second
    picture, which is not used): 21 racing surface strips of Bahrain in the plain sand colour bah_color_0.mip, one paint
    and one pit asphalt strip, and 34 wall faces (fronts, backs and caps at Nashville, Pocono, Willow Point, Watkins
    Glen, Kentucky, Myrtle Beach, Riverside).  Such a value becomes the mean of that axis' other corners, 0 when it has
    none (one line of the picture drawn along the piece).  What NR2003 itself draws there is not known.
    stats (a dict) counts the pieces under "uvs"."""
    ok = np.isfinite(q)
    if ok.all():
        return q
    q = np.array(q, np.float64)
    for k in range(q.shape[1]):
        good = ok[:, k]
        q[~good, k] = q[good, k].mean() if good.any() else 0.0
    if stats is not None:
        stats["uvs"] = stats.get("uvs", 0) + 1
    return q


def _arc_steps(seg, max_len=4.0, max_angle=math.radians(3)):
    """Fractions along a segment: straights need no subdivision, arcs every <=3 deg / <=4 m."""
    if seg["sgn"] == 0:
        return np.array([0.0, 1.0])
    L = seg["length"]
    n = max(1, int(math.ceil(L / max_len)), int(math.ceil(L / seg["R"] / max_angle)))
    return np.linspace(0.0, 1.0, n + 1)


def _rows(cl, i, tol=0.01):
    """Fractions along segment i for its meshes: arcs every <= 3 deg / 4 m, and enough rows that straight pieces follow
    the cubic height curves within `tol` metres (a level or evenly sloped straight keeps two rows)."""
    s = cl.segs[i]
    ts = _arc_steps(s)
    n = len(ts) - 1
    v = cl._xs(i)
    if v is not None and v[:, [1, 2, 4, 5]].any():
        L = s["length"]
        t = np.linspace(0.0, 1.0, 17)[:, None]
        t2, t3 = t * t, t * t * t
        cub = ((2 * t3 - 3 * t2 + 1) * v[:, 1] + (t3 - 2 * t2 + t) * L * v[:, 2]
               + (3 * t2 - 2 * t3) * v[:, 4] + (t3 - t2) * L * v[:, 5])
        dev = float(np.abs(cub - (v[:, 1] + (v[:, 4] - v[:, 1]) * t)).max())
        if dev > tol:
            n = max(n, min(int(math.ceil(math.sqrt(dev / tol))) + 1, max(1, int(math.ceil(L / 1.5)))))
    return np.linspace(0.0, 1.0, n + 1)


def _strip_mesh(cl, i, ts, a, b, corners_uv):
    """One surface strip of segment i between two F_Section boundaries a = (dlat start, end), b likewise, split across
    at every X_Section line that runs inside it: the surface bends there (a banking break in the middle of a wide strip).
    Returns positions (N, 3), uvs (N, 2) or None, indices (M, 3)."""
    s = cl.segs[i]
    rows = len(ts)
    A = a[0] + (a[1] - a[0]) * ts
    B = b[0] + (b[1] - b[0]) * ts
    W = B - A
    U = [np.zeros(rows), np.ones(rows)]
    v = cl._xs(i)
    if v is not None and len(v) and v[:, [1, 2, 4, 5]].any():
        XD = v[:, 0][None, :] + (v[:, 3] - v[:, 0])[None, :] * ts[:, None]          # (rows, lines)
        lo, hi = np.minimum(A, B)[:, None], np.maximum(A, B)[:, None]
        inside = (XD > lo + 0.02) & (XD < hi - 0.02)
        Wn = np.where(np.abs(W) < 1e-6, 1.0, W)
        for k in np.nonzero(inside.any(0))[0]:
            U.append(np.clip((XD[:, k] - A) / Wn, 0.0, 1.0))
    U = np.sort(np.stack(U, 1), axis=1)                                             # (rows, cols)
    cols = U.shape[1]
    DL = A[:, None] + U * W[:, None]
    x, y, h = cl._seg_point(s, ts * s["length"])
    Z = cl.seg_height(i, np.broadcast_to(ts[:, None], DL.shape), DL)
    P = np.stack([x[:, None] - DL * np.sin(h)[:, None], y[:, None] + DL * np.cos(h)[:, None], Z], -1).reshape(-1, 3)
    UV = None
    if corners_uv is not None:
        q = {_F_UV_ORDER[k]: corners_uv[k] for k in range(4)}                       # (side, end) -> uv
        e0 = q[(0, 0)][None, :] + (q[(0, 1)] - q[(0, 0)])[None, :] * ts[:, None]
        e1 = q[(1, 0)][None, :] + (q[(1, 1)] - q[(1, 0)])[None, :] * ts[:, None]
        UV = (e0[:, None, :] + (e1 - e0)[:, None, :] * U[:, :, None]).reshape(-1, 2)
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    p00 = (r * cols + c).ravel()
    tri = np.concatenate([np.stack([p00, p00 + 1, p00 + cols], 1), np.stack([p00 + cols, p00 + 1, p00 + cols + 1], 1)])
    e1_, e2_ = P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]
    tri = tri[np.linalg.norm(np.cross(e1_, e2_), axis=1) > 1e-9]                    # columns that coincide: no area
    return P, UV, tri.astype(np.uint32)


def _patch(cl, seg, ts, s_func, z_func, corners_uv, uv_order, tuv=None):
    """Grid over (t along segment) x (2 cross positions).  s_func(t)->(s0, s1) lateral or height
    pair, returns positions (rows*2,3), uvs, indices.  tuv: where each row lies between the picture's own two ends
    (a wall section covers only part of the segment); default ts."""
    rows = len(ts)
    tuv = ts if tuv is None else tuv
    d = seg["s0"] + ts * seg["length"]
    x, y, h = cl._seg_point(seg, ts * seg["length"])
    pts, uvs = [], []
    for side in (0, 1):
        dl, zz = s_func(ts, side), z_func(ts, side)
        p = np.stack([x - dl * np.sin(h), y + dl * np.cos(h), zz], 1)
        pts.append(p)
        if corners_uv is not None:
            c = corners_uv
            # corner order (cross, along): uv_order maps index -> (side, t-end)
            q = {uv_order[i]: c[i] for i in range(4)}
            a = q[(side, 0)] + (q[(side, 1)] - q[(side, 0)]) * tuv[:, None]
            uvs.append(a)
    P = np.concatenate(pts)
    UV = np.concatenate(uvs) if uvs else None
    tri = []
    for i in range(rows - 1):
        a0, a1, b0, b1 = i, i + 1, rows + i, rows + i + 1
        tri += [(a0, b0, a1), (a1, b0, b1)]
    return P, UV, np.array(tri, np.uint32).reshape(-1, 3), d


# TextureCoords corner order of floor strips and wall fronts / backs / tops: (inner or bottom, start), (same, end),
# (outer or top, end), (same, start).  u runs along the track: u difference / length = 1 / (scale x picture width) on every
# wall of seven tracks.  (Until 1.0.3 fronts and backs were read a quarter turn off, which smeared walls and fences.)
_F_UV_ORDER = [(0, 0), (0, 1), (1, 1), (1, 0)]
# The back of a wall starts at its top.  Every front of 14 tracks stores the picture's lower edge first with u rising along the lap,
# every back its upper edge first with u falling: both upright and readable for who looks at them (the front looks right, the back
# left; walls with one picture only show which: hay bales left of the track have a front, right of it a back).  Until 1.0.10 backs
# were read like fronts, so the pictures of every wall on the right of the track stood upside down.
_BACK_UV_ORDER = [(1, 0), (1, 1), (0, 1), (0, 0)]


def _fix_winding_up(P, I):
    """Make triangles face +Z (CCW seen from above)."""
    if not len(I):
        return I
    a, b, c = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]
    nz = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    I = I.copy()
    flip = nz < 0
    I[flip] = I[flip][:, [0, 2, 1]]
    return I


def load_ptf(data):
    """Track geometry of a .ptf.  Returns dict:
      centerline  Centerline (dlong_dlat_to_xyz, point, surface_at, length)
      surfaces    list of strips: dict(name, segment, texture, surface, surface_name,
                  surface_kind, positions (N,3) f32, uvs (N,2) f32, indices (M,3) u32)
      walls       list of wall faces: dict(name, segment, wall_type 'wall'|'fence', face,
                  texture, positions, uvs, indices)
      details     surface decals (start/finish lines) as meshes
      tsos        list of dict(file, position (3,), rotation (yaw, pitch, roll), matrix 3x3, scale 1.0)
      track       the root Node;  objects  {oid: Node}
    World frame: Z up, metres (same frame as the TSO placements and the .3do models)."""
    root, objs = parse(data)
    if root is None or root.cls != "TrackDescriptor":
        raise ParseError("not a track file")
    segs = root.f["segments"]
    cl = Centerline(segs)

    surfaces, walls, details = [], [], []
    repaired = {}                             # "uvs": pieces whose stored texture coordinates were not numbers
    for s in cl.segs:
        seg = s["node"]
        ts = _rows(cl, s["index"])
        fs = seg.f["f_sections"]
        for j in range(len(fs) - 1):
            f0, f1 = fs[j], fs[j + 1]
            app = f0.f["appearance"]
            if app is None:
                continue
            P, UV, I = _strip_mesh(cl, s["index"], ts, f0.f["dlat"], f1.f["dlat"], _corner_uv(f0.f.get("texcoords"), repaired))
            if not len(I):
                continue
            I = _fix_winding_up(P, I)
            surfaces.append(dict(
                name=f"seg{s['index']:03d}_f{j}", segment=s["index"], texture=_tex_name(app),
                surface=f0.f["surface"], surface_name=SURFACE_NAMES.get(f0.f["surface"], str(f0.f["surface"])),
                surface_kind=f0.f["surface_kind"],
                positions=P.astype(np.float32), uvs=None if UV is None else UV.astype(np.float32), indices=I))

        for j, w in enumerate(seg.f["w_sections"]):
            if w is None:
                continue
            walls.extend(_wall_meshes(cl, s, ts, j, w, repaired))

    dn = [d for d in root.f["details"] if d is not None]
    for k, (dnode, lv) in enumerate(zip(dn, _detail_levels(cl, dn))):
        details.extend(_detail_mesh(cl, k, dnode, lv, repaired))

    tsos = []
    for ref in root.f["tsos"]:
        if ref is None or ref.f["tso"] is None:
            continue
        yaw, pitch, roll = ref.f["rotation"]
        tsos.append(dict(file=ref.f["tso"].f["file"], position=np.array(ref.f["position"]),
                         rotation=(yaw, pitch, roll), matrix=euler_matrix(yaw, pitch, roll), scale=1.0,
                         static=bool(ref.f.get("static", 1)), path=_pth(ref)))

    return dict(centerline=cl, surfaces=surfaces, walls=walls, details=details, tsos=tsos,
                track=root, objects=objs, environment=root.f["environment"], repaired=repaired)


def _pth(ref):
    """The .pth path file of a moving object, or None (other non-static objects carry an unset record: junk bytes)."""
    name = (ref.f.get("path") or ("",))[0]
    return name if name.lower().endswith(".pth") else None


_FACE_NAMES = ("front", "top", "back", "start", "end")


def _wall_meshes(cl, s, ts, j, w, stats=None):
    dl0, dl1 = w.f["dlat"]
    h0, h1 = w.f["dims"][0], w.f["dims"][1]
    th0, th1 = w.f["dims"][2], w.f["dims"][3]
    fence = w.f["wall_type"] == 1
    if fence:
        side = 1.0 if (w.f.get("fence_profile") or (0,))[0] >= 0 else -1.0
    else:
        side = 1.0 if w.f["flags"] & 1 else -1.0      # body extends away from the track
    seglen = s["length"]

    def lat(t, outer):
        base = dl0 + (dl1 - dl0) * t
        return base + (side * (th0 + (th1 - th0) * t) if outer else 0.0)

    def ground(t, dl):
        return cl.seg_height(s["index"], t, dl)

    def hgt(t):
        return h0 + (h1 - h0) * t

    out = []
    faces = w.f["faces"]
    ends = [0.0, *(float(x) for x in w.f["splits"]), 1.0]      # the wall's sections along its length, 5 faces each
    ns = len(ends) - 1
    for fi, (app, tc) in enumerate(faces):
        if app is None:
            continue
        name, li = ("front", "top", "back", "start", "end")[fi % 5], fi // 5
        a, b = ends[li], ends[li + 1]
        if not b > a:
            continue                          # empty section
        st = np.concatenate([[a], ts[(ts > a + 1e-6) & (ts < b - 1e-6)], [b]])
        tuv = (st - a) / (b - a)
        tag = "" if ns == 1 else str(li)
        cuv = _corner_uv(tc, stats)
        if name in ("front", "back"):
            # the front always looks to the right of the lap direction and the back to the left, whichever way the wall's body goes
            outer = (name == "back") == (side > 0)
            P, UV, I, _ = _patch(cl, s, st, lambda t, sd, o=outer: lat(t, o),
                                 lambda t, sd, o=outer: ground(t, lat(t, o)) + (hgt(t) if sd else 0.0), cuv,
                                 _F_UV_ORDER if name == "front" else _BACK_UV_ORDER, tuv)
        elif name == "top":
            P, UV, I, _ = _patch(cl, s, st, lambda t, sd: lat(t, sd == 1),
                                 lambda t, sd: ground(t, lat(t, sd == 1)) + hgt(t), cuv, _F_UV_ORDER, tuv)
        else:
            t = a if name == "start" else b
            tt = np.array([t])
            x, y, hh = cl._seg_point(s, tt * seglen)
            pts = []
            for o in (False, True):
                dl = lat(tt, o)
                g = ground(tt, dl)[0]
                for top in (0.0, hgt(t)):
                    pts.append((x[0] - dl[0] * math.sin(hh[0]), y[0] + dl[0] * math.cos(hh[0]), g + top))
            P = np.array(pts)                       # inner-bottom, inner-top, outer-bottom, outer-top
            I = np.array([(0, 2, 1), (1, 2, 3)], np.uint32)
            UV = None
            if cuv is not None:
                UV = np.array([cuv[0], cuv[1], cuv[3], cuv[2]])
        # every face looks away from the wall's body: the front to the right, the back to the left (until 1.0.10 both looked the same way,
        # so along one side of the track the walls were solid but could not be seen: games draw a face from its front only)
        I = np.asarray(I, np.int64).reshape(-1, 3)
        h = float(cl._seg_point(s, np.array([(a + b) / 2 * seglen]))[2][0])
        along, left = np.array([math.cos(h), math.sin(h), 0.0]), np.array([-math.sin(h), math.cos(h), 0.0])
        want = {"front": -left, "back": left, "top": np.array([0.0, 0.0, 1.0]), "start": -along, "end": along}[name]
        fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
        if (fn @ want).sum() < 0:
            I = I[:, [0, 2, 1]]
        P, UV = np.asarray(P, np.float64), None if UV is None else np.asarray(UV, np.float64)
        if name in ("front", "back") and faces[fi + (2 if name == "front" else -2)][0] is None:
            # only one of the two has a picture: it is seen from both sides, as the wall is solid from both
            I = np.concatenate([I, I[:, [0, 2, 1]] + len(P)])
            P = np.concatenate([P, P])
            UV = None if UV is None else np.concatenate([UV, UV])
        out.append(dict(name=f"seg{s['index']:03d}_w{j}_{name}{tag}", segment=s["index"],
                        wall_type="fence" if fence else "wall", face=name, texture=_tex_name(app),
                        positions=P.astype(np.float32), uvs=None if UV is None else UV.astype(np.float32),
                        indices=np.asarray(I, np.uint32), flags=w.f["flags"]))
    return out


def _detail_mesh(cl, k, dnode, level=0, stats=None):
    """TrackDetail decal: a flat picture laid on the ground.  params = (dlong, dlat of its CENTRE, size along its own x axis,
    size along its own y axis, world heading of that x axis); corners (-x -y), (+x -y), (+x +y), (-x +y) with u 0 1 1 0, v 1 1 0 0.
    Checked on five tracks (2026-12-23): Detroit's angled start line stands 90.0 deg to the track, Pyongyang's flags follow the
    corners.  (Until 1.0.3 the heading was read as the dlong, which piled every decal up beside the start line.)
    level: how many earlier decals it lies on (a few mm each, so stacked paint does not flicker)."""
    dlong, dlat, sx, sy, yaw = dnode.f["params"]
    if not (np.isfinite(dnode.f["params"]).all() and sx > 0 and sy > 0):
        return []
    x0, y0 = cl.dlong_dlat_to_xyz(dlong, dlat)[0, :2]
    nx, ny = (int(np.clip(math.ceil(s / 2.5), 1, 40)) for s in (sx, sy))      # follows banking and bumps
    a, b = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1))
    a, b = a.ravel(), b.ravel()
    lx, ly = (a - 0.5) * sx, (b - 0.5) * sy
    c, s = math.cos(yaw), math.sin(yaw)
    X, Y = x0 + lx * c - ly * s, y0 + lx * s + ly * c
    dd = np.array([cl.locate_xy(x, y, near=dlong, reach=max(60.0, sx + sy)) for x, y in zip(X, Y)])
    Z = cl.height(dd[:, 0], dd[:, 1]) + 0.01 + 0.004 * level
    P = np.stack([X, Y, Z], 1)
    u, v = dnode.f["u"], dnode.f["v"]
    UV = None
    if len(u) == 4 and len(v) == 4:
        q = _finite_corners(np.stack([u, v], 1), stats)
        w = np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], 1)
        UV = w @ q
    r_, c_ = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    p00 = (r_ * (nx + 1) + c_).ravel()
    I = np.concatenate([np.stack([p00, p00 + 1, p00 + nx + 2], 1), np.stack([p00, p00 + nx + 2, p00 + nx + 1], 1)])
    I = _fix_winding_up(P, I.astype(np.uint32))
    return [dict(name=f"detail{k}", texture=_tex_name(dnode.f["appearance"]), positions=P.astype(np.float32),
                 uvs=None if UV is None else UV.astype(np.float32), indices=I)]


def _detail_levels(cl, nodes):
    """How many earlier decals each one overlaps (by their round outlines)."""
    out, seen = [], []
    for n in nodes:
        dlong, dlat, sx, sy, _ = n.f["params"]
        if not np.isfinite(n.f["params"]).all():
            out.append(0)
            continue
        x, y = cl.dlong_dlat_to_xyz(dlong, dlat)[0, :2]
        big, small = max(sx, sy) / 2, min(sx, sy) / 2
        lv = max([l + 1 for (x1, y1, b1, s1, l) in seen if math.hypot(x - x1, y - y1) < min(big + s1, small + b1)] or [0])
        lv = min(lv, 5)
        seen.append((x, y, big, small, lv))
        out.append(lv)
    return out
