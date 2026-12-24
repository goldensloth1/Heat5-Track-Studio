"""CSP's own 3D trees ([TREES] in a track's CSP config) -> the scene (user, 2026-12-23: AC's 3D trees should come over).

[TREES] LIST_n = a text file with one tree per line; each tree names a package next to the list: a zip (.bin) with tree.ini (HEIGHT,
WIDTH, LODs), its textures and one mesh file per LOD. A section with ACTIVE = 0 is switched off by the track's maker and stays off.
Mesh file (little endian): u32 1, u8 flags, u32 number of textures x (u32 hash, u32 length, name); then submeshes: u32 colour texture,
u32 normal texture (0xffffffff = none), u32 n + n x u16 indices, u32 m + m x 44-byte vertices; a first u32 of 0xffffffff ends them.
Positions: y 0..1 of HEIGHT, x and z -1..1 of half the WIDTH.
A tree is a group with one mesh per texture; all trees of a kind share their meshes.
"""
import os
import re
import struct
import zipfile

import numpy as np

from ...core import scene as S
from ...core import teximg as TI
from ...core import tsm

VERT = np.dtype([("pos", "<f4", 3), ("nrm", "<f4", 3), ("uv", "<f4", 2), ("tan", "u1", 4), ("x", "<u4"), ("col", "u1", 4)])
NONE = 0xFFFFFFFF
LEVELS = ((50.0, 6000), (120.0, 3000), (1e9, 1500))          # m from the racing line, triangles a tree may have there
MAX_TREES, MAX_TRIS = 3000, 3_000_000
FAR = 600.0                                                   # m: no tree further away than this


def read_mesh(b):
    """-> (texture names, [(colour texture, normal texture or None, indices (n, 3), vertices)])"""
    o = 0

    def u():
        nonlocal o
        v = struct.unpack_from("<I", b, o)[0]
        o += 4
        return v
    if u() != 1:
        raise ValueError("not a CSP tree mesh")
    o += 1
    tex = []
    for _ in range(u()):
        u()
        n = u()
        tex.append(b[o:o + n].decode("utf-8", "replace"))
        o += n
    subs = []
    while True:
        a = u()
        if a == NONE:
            return tex, subs
        c = u()
        n = u()
        idx = np.frombuffer(b, "<u2", n, o)
        o += 2 * n
        k = u()
        v = np.frombuffer(b, VERT, k, o)
        o += VERT.itemsize * k
        subs.append((a, None if c == NONE else c, idx.reshape(-1, 3).astype(np.uint32), v))


def _ini(text):
    out, cur = [], None
    for line in text.splitlines():
        line = re.split(r";|//", line, maxsplit=1)[0].strip()
        if line.startswith("[") and line.endswith("]"):
            cur = (line[1:-1].strip().upper(), {})
            out.append(cur)
        elif cur and "=" in line:
            k, v = line.split("=", 1)
            cur[1][k.strip().upper()] = v.strip()
    return out


class Package:
    """one kind of tree: size, LODs (finest first) and textures"""

    def __init__(self, path):
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.z = zipfile.ZipFile(path)
        names = {n.replace("\\", "/").lower(): n for n in self.z.namelist()}
        ini = next(n for k, n in names.items() if os.path.basename(k) == "tree.ini")
        self.files = {os.path.basename(k): n for k, n in names.items()}
        secs = _ini(self.z.read(ini).decode("utf-8", "replace"))
        basic = next((v for k, v in secs if k == "BASIC"), {})
        self.height, self.width = float(basic.get("HEIGHT", 10)), float(basic.get("WIDTH", 8))
        self.drop = float(basic.get("VERTICAL_OFFSET", 0) or 0)
        self.lods = []
        for k, v in secs:
            if k.startswith("LOD") and v.get("MODEL"):
                tex, subs = read_mesh(self.data(v["MODEL"]))
                self.lods.append((sum(len(s[2]) for s in subs), tex, subs))
        if not self.lods:
            raise ValueError("no model in the package")
        self.lods.sort(key=lambda x: -x[0])

    def data(self, name):
        return self.z.read(self.files[os.path.basename(name.replace("\\", "/")).lower()])

    def pick(self, limit):
        return next((i for i, x in enumerate(self.lods) if x[0] <= limit), len(self.lods) - 1)


def read_list(text, rng):
    """-> [(package file, position, size, width, angle in degrees)]; "configure:" lines set the spread for the trees that name none"""
    var = {}
    out = []
    for line in text.splitlines():
        line = re.split(r"//|#", line, maxsplit=1)[0].strip()
        m = re.match(r"configure\s*:\s*(\w+) variance\s*=\s*(.+)", line, re.I)
        if m:
            try:
                lo, hi = (float(x) for x in m.group(2).strip(" ;").split(",")[:2])
                var[m.group(1).lower()] = (lo, hi)
            except ValueError:
                pass
            continue
        m = re.match(r"tree\s*:\s*(.+)", line, re.I)
        if not m:
            continue
        f = [x.strip() for x in m.group(1).split(";") if x.strip()]
        kv = {k.strip().lower(): v.strip() for k, v in (x.split("=", 1) for x in f[1:] if "=" in x)}
        pos = kv.get("pos") or kv.get("position") or next((x for x in f[1:] if "=" not in x), "")
        try:
            p = [float(x) for x in pos.split(",")]
            if len(p) != 3 or not np.isfinite(p).all():
                continue

            def val(k, default):
                return float(kv[k]) if k in kv else float(rng.uniform(*var[k])) if k in var else default
            out.append((f[0], p, val("size", 1.0), val("width", 1.0), val("angle", float(rng.uniform(0, 360)))))
        except ValueError:
            continue
    return out


def add(B, store, track_folder, line, sections, search, log=print):
    """sections: the config's [TREES] entries that are on; search: folders their files are looked up in. -> trees added"""
    rng = np.random.default_rng(11)
    trees, packs, bad = [], {}, set()
    for sec in sections:
        for k in sorted(sec):
            if not re.match(r"LIST(_\d+)?$", k):
                continue
            rel = sec[k].strip().strip('"').replace("\\", "/")
            path = next((p for p in (os.path.join(d, rel) for d in search) if os.path.isfile(p)), None)
            if not path:
                log(f"  CSP trees: {rel} is not in the track's folder")
                continue
            with open(path, encoding="utf-8-sig", errors="replace") as f:
                for t in read_list(f.read(), rng):
                    trees.append((next((p for p in (os.path.join(d, t[0].replace("\\", "/")) for d in [os.path.dirname(path)] + list(search))
                                        if os.path.isfile(p)), t[0]),) + t[1:])
    if not trees:
        return 0
    pts = np.array([t[1] for t in trees], np.float64)
    if len(line) > 2:
        from scipy.spatial import cKDTree
        dist = cKDTree(np.asarray(line, np.float64)[:, [0, 2]]).query(pts[:, [0, 2]])[0]
    else:
        dist = np.zeros(len(trees))
    gid = S.stable_id("csptrees")
    top = None
    mats, meshes, n, tris = {}, {}, 0, 0
    for i in np.argsort(dist, kind="stable"):
        path, p, size, width, angle = trees[i]
        if dist[i] > FAR or n >= MAX_TREES or tris > MAX_TRIS:
            break
        if path not in packs and path not in bad:
            try:
                packs[path] = Package(path)
            except Exception as e:                       # one odd package must not stop the import
                bad.add(path)
                log(f"  CSP trees: {os.path.basename(path)} can't be read ({type(e).__name__}: {e})")
        pk = packs.get(path)
        if pk is None:
            continue
        lv = pk.pick(next(x for d, x in LEVELS if dist[i] < d))
        if (path, lv) not in meshes:
            nt, tex, subs = pk.lods[lv]
            per = {}
            for a, c, idx, v in subs:
                per.setdefault((a, c), []).append((idx, v))
            made = []
            for (a, c), L in per.items():
                off = np.cumsum([0] + [len(v) for _, v in L[:-1]])
                v = np.concatenate([v for _, v in L])
                idx = np.concatenate([q + int(o) for (q, _), o in zip(L, off)])
                rec = np.c_[v["pos"], v["nrm"], v["uv"]].astype(np.float32)          # some packages repeat every corner
                rec, inv = np.unique(rec.round(5), axis=0, return_inverse=True)
                idx = inv.ravel()[idx].astype(np.uint32)
                pos = rec[:, :3] * np.array([pk.width / 2, pk.height, pk.width / 2], np.float32)
                pos[:, 1] += pk.drop
                nrm = rec[:, 3:6] * np.array([2 / pk.width, 1 / pk.height, 2 / pk.width], np.float32)
                nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
                ref = store.put_mesh(tsm.Mesh(pos.astype(np.float32), idx, nrm=nrm.astype(np.float32), uv0=rec[:, 6:8].copy()))
                mk = (path, tex[a])
                if mk not in mats:
                    data = pk.data(tex[a])
                    al = np.asarray(TI.open_image(data).convert("RGBA").resize((256, 256)))[..., 3]
                    leaf = bool((al < 100).mean() > 0.02)
                    t = {"diffuse": store.put("tex", data, os.path.splitext(tex[a])[1] or ".dds")}
                    if c is not None:
                        t["normal"] = store.put("tex", pk.data(tex[c]), os.path.splitext(tex[c])[1] or ".dds")
                    mid = S.stable_id("mat", "csptree", pk.name, tex[a])
                    B.add_material(S.material(mid, f"{pk.name}_{os.path.splitext(tex[a])[0]}", blend="cutout" if leaf else "opaque",
                                              shader="ksTree", tex=t, two_sided=leaf, src={"kind": "csptree", "file": os.path.basename(path)}))
                    mats[mk] = mid
                made.append((ref, mats[mk]))
            meshes[path, lv] = (made, nt)
        made, nt = meshes[path, lv]
        if top is None:
            top = B.add(S.node(gid, "CSP trees", kind="group", category="vegetation", src={"kind": "csptree"}))
        h = np.radians(angle) / 2
        tid = S.stable_id("csptree", int(i))
        B.add(S.node(tid, pk.name, kind="group", parent=gid, category="vegetation", t=[float(x) for x in p],
                     r=[0.0, float(np.sin(h)), 0.0, float(np.cos(h))], s=[size * width, size, size * width]))
        for j, (ref, mid) in enumerate(made):
            B.add(S.node(S.stable_id("csptree", int(i), j), pk.name, kind="mesh", parent=tid, mesh=ref, material=mid, category="vegetation"))
        n += 1
        tris += nt
    if n:
        log(f"  CSP trees: {n} of {len(trees)} placed ({len(packs)} kinds, {tris / 1e6:.1f} M triangles; the nearest to the racing line first)")
    return n
