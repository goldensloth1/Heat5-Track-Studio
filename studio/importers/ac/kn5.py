"""Assetto Corsa .kn5 reader/writer (static meshes only).

Layout: "sc6969", int version (5; 6 adds an int after it), textures, materials, then one recursive node tree.
Node types: 1 = transform (4x4 row-major matrix), 2 = static mesh (44-byte vertices: pos, normal, uv, tangent;
uint16 indices, so at most 65535 vertices per mesh).
"""
import struct

import numpy as np

VERTEX = np.dtype([("pos", "<f4", 3), ("nrm", "<f4", 3), ("uv", "<f4", 2), ("tan", "<f4", 3)])


class Reader:
    def __init__(self, data):
        self.d, self.o = data, 0

    def take(self, fmt):
        v = struct.unpack_from("<" + fmt, self.d, self.o)
        self.o += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def string(self):
        n = self.take("i")
        s = self.d[self.o:self.o + n].decode("utf-8", "replace")
        self.o += n
        return s

    def blob(self, n):
        b = self.d[self.o:self.o + n]
        self.o += n
        return b


def read(path, with_texture_data=False):
    with open(path, "rb") as f:
        r = Reader(f.read())
    assert r.blob(6) == b"sc6969"
    version = r.take("i")
    if version > 5:
        r.take("i")
    textures = []
    for _ in range(r.take("i")):
        active, name, size = r.take("i"), r.string(), r.take("i")
        data = r.blob(size)
        textures.append({"name": name, "active": active, "size": size, **({"data": data} if with_texture_data else {})})
    materials = []
    for _ in range(r.take("i")):
        m = {"name": r.string(), "shader": r.string(), "blend": r.take("B"), "alphaTested": r.take("B"), "depthMode": r.take("i")}
        m["props"] = {}
        for _ in range(r.take("i")):
            name = r.string()
            m["props"][name] = r.take("f")
            vec = r.take("9f")  # v2, v3, v4: unused by stock shaders; kept (Track Studio 2: material props are stored losslessly)
            if any(vec):
                m.setdefault("props_vec", {})[name] = list(vec)
        m["textures"] = {}
        for _ in range(r.take("i")):
            sample, slot, tex = r.string(), r.take("i"), r.string()
            m["textures"][sample] = (slot, tex)
        materials.append(m)

    def node():
        kind, name, nchild, active = r.take("i"), r.string(), r.take("i"), r.take("B")
        n = {"type": kind, "name": name, "active": active}
        if kind == 1:
            n["matrix"] = np.array(r.take("16f"), dtype=np.float32).reshape(4, 4)
        elif kind == 2:
            n["castShadows"], n["visible"], n["transparent"] = r.take("3B")
            nv = r.take("i")
            n["verts"] = np.frombuffer(r.blob(nv * VERTEX.itemsize), VERTEX)
            ni = r.take("i")
            n["idx"] = np.frombuffer(r.blob(ni * 2), "<u2")
            n["material"], n["layer"] = r.take("2i")
            n["lodIn"], n["lodOut"] = r.take("2f")
            n["sphere"] = r.take("4f")
            n["renderable"] = r.take("B")
        elif kind == 3:     # skinned mesh: bones (name + bind matrix), 76-byte vertices (+ 4 weights, 4 bone indices)
            n["castShadows"], n["visible"], n["transparent"] = r.take("3B")
            n["bones"] = [(r.string(), np.array(r.take("16f"), np.float32).reshape(4, 4)) for _ in range(r.take("i"))]
            nv = r.take("i")
            sv = np.frombuffer(r.blob(nv * (VERTEX.itemsize + 32)), np.dtype(VERTEX.descr + [("w", "<f4", 4), ("bi", "<f4", 4)]))
            n["verts"], n["weights"], n["boneIdx"] = sv[list(VERTEX.names)], sv["w"], sv["bi"]
            ni = r.take("i")
            n["idx"] = np.frombuffer(r.blob(ni * 2), "<u2")
            n["material"], n["layer"] = r.take("2i")
            n["lodIn"], n["lodOut"] = r.take("2f")
        else:
            raise ValueError(f"unsupported node type {kind} ({name})")
        n["children"] = [node() for _ in range(nchild)]
        return n

    return {"version": version, "textures": textures, "materials": materials, "root": node()}


class Writer:
    def __init__(self):
        self.textures = []      # (name, bytes)
        self.materials = []     # dicts as returned by read()
        self.meshes = []        # children of the root transform
        self.dummies = []       # (name, 4x4 matrix): empty transform nodes such as AC_START_0
        self.groups = []        # (name, 4x4 matrix, [mesh tuples]): transform nodes with meshes, movable by scripts

    def _str(self, f, s):
        b = s.encode("utf-8")
        f.write(struct.pack("<i", len(b)) + b)

    def add_mesh(self, name, verts, idx, material, cast_shadows=True, visible=True, transparent=False, lod_out=0.0, renderable=True):
        """renderable=False keeps a mesh for physics only (stock tracks do this for walls)."""
        assert len(verts) <= 65535, name
        self.meshes.append((name, verts, idx, material, cast_shadows, visible, transparent, lod_out, renderable))

    def add_dummy(self, name, matrix):
        self.dummies.append((name, np.asarray(matrix, dtype="<f4")))

    def add_group(self, name, matrix):
        """Transform node with meshes in its local space; append mesh tuples (same fields as add_mesh) to the
        returned list."""
        meshes = []
        self.groups.append((name, np.asarray(matrix, dtype="<f4"), meshes))
        return meshes

    def _mesh(self, f, name, verts, idx, mat, cast, vis, transp, lod_out, renderable):
        f.write(struct.pack("<i", 2))
        self._str(f, name)
        f.write(struct.pack("<iB", 0, 1))
        f.write(struct.pack("<3B", cast, vis, transp))
        f.write(struct.pack("<i", len(verts)) + verts.astype(VERTEX).tobytes())
        f.write(struct.pack("<i", len(idx)) + idx.astype("<u2").tobytes())
        f.write(struct.pack("<2i", mat, 0))
        f.write(struct.pack("<2f", 0.0, lod_out))
        p = verts["pos"]
        c = (p.min(0) + p.max(0)) / 2
        rad = float(np.sqrt(((p - c) ** 2).sum(1).max())) if len(p) else 0.0
        f.write(struct.pack("<4f", *c, rad))
        f.write(struct.pack("<B", 1 if renderable else 0))

    def write(self, path):
        with open(path, "wb") as f:
            f.write(b"sc6969" + struct.pack("<i", 5))
            f.write(struct.pack("<i", len(self.textures)))
            for name, data in self.textures:
                f.write(struct.pack("<i", 1))
                self._str(f, name)
                f.write(struct.pack("<i", len(data)) + data)
            f.write(struct.pack("<i", len(self.materials)))
            for m in self.materials:
                self._str(f, m["name"])
                self._str(f, m["shader"])
                f.write(struct.pack("<BBi", m.get("blend", 0), m.get("alphaTested", 0), m.get("depthMode", 0)))
                f.write(struct.pack("<i", len(m["props"])))
                for k, v in m["props"].items():
                    self._str(f, k)
                    f.write(struct.pack("<f", v) + bytes(36))
                f.write(struct.pack("<i", len(m["textures"])))
                for sample, (slot, tex) in m["textures"].items():
                    self._str(f, sample)
                    f.write(struct.pack("<i", slot))
                    self._str(f, tex)
            # root transform node
            f.write(struct.pack("<i", 1))
            self._str(f, "root")
            f.write(struct.pack("<iB", len(self.meshes) + len(self.dummies) + len(self.groups), 1))
            f.write(np.eye(4, dtype="<f4").tobytes())
            for name, m in self.dummies:
                f.write(struct.pack("<i", 1))
                self._str(f, name)
                f.write(struct.pack("<iB", 0, 1))
                f.write(m.tobytes())
            for name, m, meshes in self.groups:
                f.write(struct.pack("<i", 1))
                self._str(f, name)
                f.write(struct.pack("<iB", len(meshes), 1))
                f.write(m.tobytes())
                for mesh in meshes:
                    self._mesh(f, *mesh)
            for mesh in self.meshes:
                self._mesh(f, *mesh)


# --- lossless round trip (whole file): read_raw() keeps every byte the reader above drops, write_raw() reproduces it -
def read_raw(path):
    """Like read(), but material property extras, all mesh fields and the node tree are kept so write_raw() can
    reproduce the file byte for byte (and write it back with nodes removed or index buffers changed)."""
    with open(path, "rb") as f:
        r = Reader(f.read())
    assert r.blob(6) == b"sc6969"
    version = r.take("i")
    extra = r.take("i") if version > 5 else None
    textures = []
    for _ in range(r.take("i")):
        active, name, size = r.take("i"), r.string(), r.take("i")
        textures.append({"active": active, "name": name, "data": r.blob(size)})
    materials = []
    for _ in range(r.take("i")):
        m = {"name": r.string(), "shader": r.string(), "blend": r.take("B"), "alphaTested": r.take("B"), "depthMode": r.take("i")}
        m["props_raw"] = []
        for _ in range(r.take("i")):
            name = r.string()
            m["props_raw"].append((name, r.take("f"), r.blob(36)))
        m["tex_raw"] = [(r.string(), r.take("i"), r.string()) for _ in range(r.take("i"))]
        materials.append(m)

    def node():
        kind, name, nchild, active = r.take("i"), r.string(), r.take("i"), r.take("B")
        n = {"type": kind, "name": name, "active": active}
        if kind == 1:
            n["matrix_raw"] = r.blob(64)
        elif kind == 2:
            n["flags"] = r.blob(3)
            nv = r.take("i"); n["verts_raw"] = r.blob(nv * 44)
            ni = r.take("i"); n["idx"] = np.frombuffer(r.blob(ni * 2), "<u2").copy()
            n["tail_raw"] = r.blob(8 + 8 + 16 + 1)          # material, layer, lodIn, lodOut, sphere, renderable
        elif kind == 3:
            n["flags"] = r.blob(3)
            nb = r.take("i"); n["bones_raw"] = [(r.string(), r.blob(64)) for _ in range(nb)]
            nv = r.take("i"); n["verts_raw"] = r.blob(nv * 76)
            ni = r.take("i"); n["idx"] = np.frombuffer(r.blob(ni * 2), "<u2").copy()
            n["tail_raw"] = r.blob(8 + 8)
        else:
            raise ValueError(f"unsupported node type {kind} ({name})")
        n["children"] = [node() for _ in range(nchild)]
        return n
    root = node()
    assert r.o == len(r.d), "trailing bytes"
    return {"version": version, "extra": extra, "textures": textures, "materials": materials, "root": root}


def write_raw(path, d):
    out = bytearray()
    S = lambda s: struct.pack("<i", len(s.encode("utf-8"))) + s.encode("utf-8")
    out += b"sc6969" + struct.pack("<i", d["version"])
    if d["extra"] is not None:
        out += struct.pack("<i", d["extra"])
    out += struct.pack("<i", len(d["textures"]))
    for t in d["textures"]:
        out += struct.pack("<i", t["active"]) + S(t["name"]) + struct.pack("<i", len(t["data"])) + t["data"]
    out += struct.pack("<i", len(d["materials"]))
    for m in d["materials"]:
        out += S(m["name"]) + S(m["shader"]) + struct.pack("<BBi", m["blend"], m["alphaTested"], m["depthMode"])
        out += struct.pack("<i", len(m["props_raw"]))
        for name, v, extra in m["props_raw"]:
            out += S(name) + struct.pack("<f", v) + extra
        out += struct.pack("<i", len(m["tex_raw"]))
        for sample, slot, tex in m["tex_raw"]:
            out += S(sample) + struct.pack("<i", slot) + S(tex)

    def node(n):
        nonlocal out
        out += struct.pack("<i", n["type"]) + S(n["name"]) + struct.pack("<iB", len(n["children"]), n["active"])
        if n["type"] == 1:
            out += n["matrix_raw"]
        elif n["type"] == 2:
            out += n["flags"] + struct.pack("<i", len(n["verts_raw"]) // 44) + n["verts_raw"]
            out += struct.pack("<i", len(n["idx"])) + n["idx"].astype("<u2").tobytes() + n["tail_raw"]
        else:
            out += n["flags"] + struct.pack("<i", len(n["bones_raw"])) + b"".join(S(b) + m_ for b, m_ in n["bones_raw"])
            out += struct.pack("<i", len(n["verts_raw"]) // 76) + n["verts_raw"]
            out += struct.pack("<i", len(n["idx"])) + n["idx"].astype("<u2").tobytes() + n["tail_raw"]
        for c in n["children"]:
            node(c)
    node(d["root"])
    with open(path, "wb") as f:
        f.write(out)
