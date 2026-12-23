"""External model readers for the asset library: OBJ (+ MTL), glTF 2.0 (.gltf with its files or data URIs, .glb) and FBX
through Blender when it is installed (FBX is a closed format; Blender converts it to glTF headless).

All readers return a Model: parts (one per material) with world positions in the project frame (AC: metres, Y up,
right-handed - the same as glTF and OBJ), normals, UVs (top-left origin, as the viewport and kn5 use) and indices, plus
materials {name, color, blend, two_sided, texture: (file name, bytes) or None}.
"""
import base64
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile

import numpy as np


class ModelError(ValueError):
    pass


class Part:
    def __init__(self, name, pos, nrm, uv, idx, material):
        self.name, self.pos, self.nrm, self.uv, self.idx, self.material = name, pos, nrm, uv, idx, material


class Model:
    def __init__(self, name):
        self.name = name
        self.parts = []
        self.materials = {}

    def bounds(self):
        P = np.concatenate([p.pos for p in self.parts]) if self.parts else np.zeros((1, 3))
        return P.min(0), P.max(0)


def vertex_normals(pos, idx):
    tri = idx.reshape(-1, 3)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])     # area weighted
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), [0.0, 1.0, 0.0])
    return n.astype(np.float32)


def _zup(P):
    return np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)


# ------------------------------------------------------------------------------------------------------------------ OBJ
def read_mtl(path):
    mats, cur = {}, None
    if not os.path.exists(path):
        return mats
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.strip().split()
        if not t or t[0].startswith("#"):
            continue
        k = t[0].lower()
        if k == "newmtl":
            cur = " ".join(t[1:])
            mats[cur] = {"name": cur, "color": [1.0, 1.0, 1.0], "blend": "opaque", "two_sided": False, "texture": None}
        elif cur is None:
            continue
        elif k == "kd" and len(t) >= 4:
            mats[cur]["color"] = [float(x) for x in t[1:4]]
        elif k in ("d", "tr") and len(t) >= 2:
            a = float(t[1]) if k == "d" else 1 - float(t[1])
            if a < 0.999:
                mats[cur]["blend"] = "blend"
        elif k == "map_kd" and len(t) >= 2:
            rest = line.strip().split(None, 1)[1]
            f = os.path.join(os.path.dirname(path), rest)                     # a name with spaces ...
            if not os.path.exists(f):
                f = os.path.join(os.path.dirname(path), rest.split()[-1])     # ... or options (-s 1 1 1) before the name
            if os.path.exists(f):
                mats[cur]["texture"] = (os.path.basename(f), open(f, "rb").read())
        elif k == "map_d":
            mats[cur]["blend"] = "cutout"
    return mats


def read_obj(path, z_up=False, scale=1.0):
    V, VT, VN = [], [], []
    faces = {}
    mtl = {}
    cur = "default"
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        k = t[0]
        if k == "v":
            V.append([float(x) for x in t[1:4]])
        elif k == "vt":
            uv = [float(x) for x in t[1:3]] + [0.0] * (2 - len(t[1:3]))
            VT.append(uv[:2])
        elif k == "vn":
            VN.append([float(x) for x in t[1:4]])
        elif k == "usemtl":
            cur = " ".join(t[1:]) or "default"
        elif k == "mtllib":
            mtl.update(read_mtl(os.path.join(os.path.dirname(path), line.split(None, 1)[1].strip())))
        elif k == "f" and len(t) >= 4:
            cs = []
            for c in t[1:]:
                p = (c.split("/") + ["", ""])[:3]
                vi = int(p[0]); vi = vi - 1 if vi > 0 else len(V) + vi
                ti = (int(p[1]) - 1 if int(p[1]) > 0 else len(VT) + int(p[1])) if p[1] else -1
                ni = (int(p[2]) - 1 if int(p[2]) > 0 else len(VN) + int(p[2])) if p[2] else -1
                cs.append((vi, ti, ni))
            for i in range(1, len(cs) - 1):
                faces.setdefault(cur, []).extend([cs[0], cs[i], cs[i + 1]])
    if not faces:
        raise ModelError("no faces in the OBJ")
    V, VT, VN = np.asarray(V, np.float64), np.asarray(VT or [[0, 0]], np.float64), np.asarray(VN or [[0, 1, 0]], np.float64)
    m = Model(os.path.splitext(os.path.basename(path))[0])
    for mname, corners in faces.items():
        uniq, idx = {}, []
        for c in corners:
            idx.append(uniq.setdefault(c, len(uniq)))
        keys = np.array(list(uniq), np.int64)
        pos = V[keys[:, 0]] * scale
        uv = np.where(keys[:, 1:2] >= 0, VT[np.maximum(keys[:, 1], 0)], 0.0)
        uv[:, 1] = 1.0 - uv[:, 1]                                    # OBJ's v starts at the bottom
        idx = np.asarray(idx, np.uint32)
        if (keys[:, 2] >= 0).all():
            nrm = VN[keys[:, 2]]
        else:
            nrm = None
        if z_up:
            pos = _zup(pos)
            nrm = _zup(nrm) if nrm is not None else None
        nrm = nrm.astype(np.float32) if nrm is not None else vertex_normals(pos, idx)
        m.materials.setdefault(mname, mtl.get(mname) or {"name": mname, "color": [0.8, 0.8, 0.8], "blend": "opaque",
                                                          "two_sided": False, "texture": None})
        m.parts.append(Part(mname, pos.astype(np.float32), nrm, uv.astype(np.float32), idx, mname))
    return m


# ----------------------------------------------------------------------------------------------------------------- glTF
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _load_gltf(path):
    data = open(path, "rb").read()
    if data[:4] == b"glTF":
        _, _, length = struct.unpack_from("<III", data, 0)
        off, js, binb = 12, None, None
        while off < length:
            cl, ctype = struct.unpack_from("<II", data, off)
            chunk = data[off + 8: off + 8 + cl]
            if ctype == 0x4E4F534A:
                js = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942:
                binb = chunk
            off += 8 + cl
        return js, binb
    return json.loads(data.decode("utf-8")), None


def _uri_bytes(uri, base):
    if uri.startswith("data:"):
        return base64.b64decode(uri.split(",", 1)[1])
    from urllib.parse import unquote
    f = os.path.join(base, unquote(uri))
    if not os.path.exists(f):
        raise ModelError(f"missing file next to the model: {uri}")
    return open(f, "rb").read()


def _mat4(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], np.float64).reshape(4, 4).T
    t = np.asarray(node.get("translation", [0, 0, 0]), np.float64)
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.asarray(node.get("scale", [1, 1, 1]), np.float64)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * s
    M[:3, 3] = t
    return M


def read_gltf(path, z_up=False, scale=1.0):
    js, binb = _load_gltf(path)
    base = os.path.dirname(path)
    for ext in js.get("extensionsRequired", []):
        raise ModelError(f"this glTF needs the extension {ext} (compressed meshes are not supported: export it without "
                         "Draco / meshopt compression)")
    buffers = [binb if (b.get("uri") is None) else _uri_bytes(b["uri"], base) for b in js.get("buffers", [])]

    def view(i):
        bv = js["bufferViews"][i]
        b = buffers[bv["buffer"]]
        o = bv.get("byteOffset", 0)
        return b[o: o + bv["byteLength"]], bv.get("byteStride")

    def acc(i):
        a = js["accessors"][i]
        if "sparse" in a:
            raise ModelError("sparse accessors are not supported")
        n, c, dt = a["count"], NC[a["type"]], CT[a["componentType"]]
        if "bufferView" not in a:
            return np.zeros((n, c), dt)
        raw, stride = view(a["bufferView"])
        o = a.get("byteOffset", 0)
        isz = np.dtype(dt).itemsize
        if stride and stride != c * isz:
            out = np.empty((n, c), dt)
            for k in range(n):
                out[k] = np.frombuffer(raw, dt, c, o + k * stride)
        else:
            out = np.frombuffer(raw, dt, n * c, o).reshape(n, c)
        if a.get("normalized") and dt != np.float32:
            out = out.astype(np.float32) / np.iinfo(dt).max
        return out

    images = {}

    def image(ti):
        tex = js["textures"][ti]
        si = tex.get("source")
        if si is None:
            for e in (tex.get("extensions") or {}).values():
                si = e.get("source", si)
        if si is None:
            return None
        if si in images:
            return images[si]
        im = js["images"][si]
        if "uri" in im:
            data = _uri_bytes(im["uri"], base)
            name = os.path.basename(im["uri"]) if not im["uri"].startswith("data:") else f"image{si}"
        else:
            data = bytes(view(im["bufferView"])[0])
            name = im.get("name") or f"image{si}"
        if "." not in name:
            name += ".png" if data[:4] == b"\x89PNG" else ".jpg" if data[:2] == b"\xff\xd8" else ".bin"
        images[si] = (re.sub(r"[^\w.\-]+", "_", name), data)
        return images[si]

    m = Model(os.path.splitext(os.path.basename(path))[0])
    mats = js.get("materials", [])

    def material(mi):
        key = f"m{mi}" if mi is not None else "default"
        if key in m.materials:
            return key
        if mi is None:
            m.materials[key] = {"name": "default", "color": [0.8, 0.8, 0.8], "blend": "opaque", "two_sided": False, "texture": None}
            return key
        md = mats[mi]
        pbr = md.get("pbrMetallicRoughness", {})
        col = pbr.get("baseColorFactor", [1, 1, 1, 1])
        bt = pbr.get("baseColorTexture")
        mode = md.get("alphaMode", "OPAQUE")
        m.materials[key] = {"name": md.get("name") or key, "color": [float(x) for x in col[:3]],
                            "blend": {"OPAQUE": "opaque", "MASK": "cutout", "BLEND": "blend"}.get(mode, "opaque"),
                            "two_sided": bool(md.get("doubleSided")), "texture": image(bt["index"]) if bt else None}
        return key

    def walk(ni, parent):
        nd = js["nodes"][ni]
        M = parent @ _mat4(nd)
        if "mesh" in nd:
            mesh = js["meshes"][nd["mesh"]]
            for k, prim in enumerate(mesh["primitives"]):
                if prim.get("mode", 4) != 4:
                    continue
                at = prim["attributes"]
                if "POSITION" not in at:
                    continue
                P = acc(at["POSITION"]).astype(np.float64)
                P = P @ M[:3, :3].T + M[:3, 3]
                N = acc(at["NORMAL"]).astype(np.float64) if "NORMAL" in at else None
                if N is not None:
                    N = N @ np.linalg.inv(M[:3, :3])
                    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                UV = acc(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at else np.zeros((len(P), 2), np.float32)
                I = acc(prim["indices"]).astype(np.uint32).ravel() if "indices" in prim else np.arange(len(P), dtype=np.uint32)
                if np.linalg.det(M[:3, :3]) < 0:
                    I = I.reshape(-1, 3)[:, [0, 2, 1]].ravel()
                P *= scale
                if z_up:
                    P = _zup(P)
                    N = _zup(N) if N is not None else None
                N = N.astype(np.float32) if N is not None else vertex_normals(P, I)
                m.parts.append(Part(f"{mesh.get('name') or 'mesh'}_{k}", P.astype(np.float32), N, UV, I, material(prim.get("material"))))
        for c in nd.get("children", []):
            walk(c, M)
    scene = js.get("scenes", [{"nodes": list(range(len(js.get("nodes", []))))}])[js.get("scene", 0)]
    for ni in scene.get("nodes", []):
        walk(ni, np.eye(4))
    if not m.parts:
        raise ModelError("no triangle meshes in the glTF")
    return m


# ------------------------------------------------------------------------------------------------------------------ FBX
def find_blender():
    for pat in (r"C:\Program Files\Blender Foundation\Blender*\blender.exe", r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return shutil.which("blender")


def read_fbx(path, z_up=False, scale=1.0):
    bl = find_blender()
    if not bl:
        raise ModelError("FBX needs Blender to convert it (not found). Install Blender, or export the model as glTF / OBJ.")
    tmp = tempfile.mkdtemp(prefix="n26ts_fbx_")
    out = os.path.join(tmp, "model.glb")
    script = ("import bpy,sys\nbpy.ops.wm.read_factory_settings(use_empty=True)\n"
              f"bpy.ops.import_scene.fbx(filepath={path!r})\n"
              f"bpy.ops.export_scene.gltf(filepath={out!r}, export_format='GLB')\n")
    try:
        r = subprocess.run([bl, "-b", "--factory-startup", "--python-expr", script], capture_output=True, text=True, timeout=600,
                           creationflags=0x08000000 if os.name == "nt" else 0)
        if not os.path.exists(out):
            raise ModelError("Blender could not convert the FBX: " + (r.stderr or r.stdout)[-300:])
        m = read_gltf(out, z_up, scale)
        m.name = os.path.splitext(os.path.basename(path))[0]
        return m
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def read_model(path, z_up=False, scale=1.0):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        return read_obj(path, z_up, scale)
    if ext in (".gltf", ".glb"):
        return read_gltf(path, z_up, scale)
    if ext == ".fbx":
        return read_fbx(path, z_up, scale)
    raise ModelError(f"unsupported model type {ext} (OBJ, glTF / GLB, FBX)")
