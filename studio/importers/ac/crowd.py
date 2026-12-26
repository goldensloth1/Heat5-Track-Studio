"""AC's own spectators (data/camera_facing.ini) -> the scene (user, 2026-12-25: fans in the seats must come over).

Most AC tracks have no people in their models. [CAMERA_FACING_n] names a hidden mesh (SURFACE, lying over the seats or behind the fences),
how many people stand on it (ELEMENTS), how large one is (SIZE = width, height) and a sheet of people in AC's own folder
(content/texture/people_sit.dds, TEXTURE_ROWS x TEXTURE_COLUMNS); AC strews them over the mesh and turns each to the camera. Heat 5 has
nothing that turns them, so here they stand still and look at the nearest point of the racing line.
"""
import os
import re

import numpy as np

from ...core import scene as S
from ...core import tsm

MAX_PEOPLE = 60_000          # a track (4 vertices each); more are thinned out evenly (Fontana's file asks for 122,000)
CHUNK = 100.0                # m: people this close together share a mesh


def ac_root(*places):
    """<AC>, the folder with content/texture, above one of these places (csp.ac_root_of wants CSP installed as well: people don't need it)"""
    for p in places:
        p = os.path.abspath(p) if p else ""
        for _ in range(6):
            if p and os.path.isdir(os.path.join(p, "content", "texture")):
                return p
            p = os.path.dirname(p)
    return None


def read_ini(path):
    """-> [dict(surface, n, w, h, texture, rows, cols)]"""
    out, cur = [], None
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return out
    secs = []
    for line in lines:
        line = re.split(r";|//", line, maxsplit=1)[0].strip()
        if line.startswith("["):
            cur = {} if line.upper().startswith("[CAMERA_FACING") else None
            if cur is not None:
                secs.append(cur)
        elif cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip().upper()] = v.strip()
    for s in secs:
        try:
            w, h = (float(x) for x in s["SIZE"].split(",")[:2])
            e = dict(surface=s["SURFACE"], n=int(float(s["ELEMENTS"])), w=w, h=h, texture=s["TEXTURE"].strip('"').replace("\\", "/"),
                     rows=max(int(float(s.get("TEXTURE_ROWS", 1))), 1), cols=max(int(float(s.get("TEXTURE_COLUMNS", 1))), 1))
        except (KeyError, ValueError, OverflowError):
            continue
        if e["surface"] and e["n"] > 0 and 0.1 < w < 10 and 0.1 < h < 10:
            out.append(e)
    return out


def strew(tri, n, rng):
    """n points spread evenly over the triangles (k, 3, 3)"""
    a = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not a.sum() > 1e-6:
        return np.zeros((0, 3))
    # equal steps along the summed area instead of dice: no heaps and no empty patches
    c = np.cumsum(a) / a.sum()
    t = np.searchsorted(c, (np.arange(n) + rng.random(n)) / n).clip(0, len(a) - 1)
    r, s = np.sqrt(rng.random(n)), rng.random(n)
    q = tri[t]
    return q[:, 0] * (1 - r)[:, None] + q[:, 1] * (r * (1 - s))[:, None] + q[:, 2] * (r * s)[:, None]


def people(p, w, h, rows, cols, look, rng):
    """one upright card per person, its foot at p, facing look (unit vectors in x, z) -> tsm.Mesh parts"""
    n = len(p)
    side = np.c_[look[:, 1], np.zeros(n), -look[:, 0]] * (w / 2)
    up = np.array([0.0, h, 0.0])
    P = np.stack([p - side, p + side, p + side + up, p - side + up], 1)
    cell = rng.integers(0, rows * cols, n)
    u0, v0 = (cell % cols) / cols, (cell // cols) / rows
    e = 0.004                                                    # a little inside the cell: no feet of the row above
    a, b = u0 + e, u0 + 1 / cols - e
    flip = rng.random(n) < 0.5
    a, b = np.where(flip, b, a), np.where(flip, a, b)
    v0, v1 = v0 + e, v0 + 1 / rows - e
    U = np.stack([np.c_[a, v1], np.c_[b, v1], np.c_[b, v0], np.c_[a, v0]], 1)
    N = np.c_[look[:, 0], np.full(n, 0.8), look[:, 1]]           # lit mostly from above, so that a stand has one brightness
    N = np.repeat((N / np.linalg.norm(N, axis=1, keepdims=True))[:, None], 4, 1)
    I = (np.arange(n)[:, None, None] * 4 + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
    return P.reshape(-1, 3), N.reshape(-1, 3), U.reshape(-1, 2), I


def add(B, store, ini, surfaces, line, root, folder, log=print):
    """surfaces: {mesh name in lower case: [world triangles (k, 3, 3)]}. -> number of people placed"""
    want = read_ini(ini)
    if not want:
        return 0
    from scipy.spatial import cKDTree
    line = np.asarray(line, np.float64).reshape(-1, 3) if len(line) else np.zeros((0, 3))
    tree = cKDTree(line[:, [0, 2]]) if len(line) > 2 else None
    rng = np.random.default_rng(17)
    jobs, lost, nopic = [], [], set()
    for e in want:
        tri = surfaces.get(e["surface"].lower())
        if not tri:
            lost.append(e["surface"])
            continue
        path = next((q for q in (os.path.join(d, e["texture"]) for d in (root, folder) if d) if os.path.isfile(q)), None)
        if path is None:
            nopic.add(e["texture"])
            continue
        jobs.append((e, np.concatenate(tri), path))
    share = min(1.0, MAX_PEOPLE / max(sum(e["n"] for e, _, _ in jobs), 1))
    top, mats, n = None, {}, 0
    for j, (e, tri, path) in enumerate(jobs):
        p = strew(tri, max(int(e["n"] * share), 1), rng)
        if not len(p):
            continue
        if tree is not None:
            d = line[tree.query(p[:, [0, 2]])[1]][:, [0, 2]] - p[:, [0, 2]]
        else:
            d = tri.mean((0, 1))[[0, 2]] - p[:, [0, 2]]
        k = np.linalg.norm(d, axis=1, keepdims=True)
        d = np.where(k > 0.1, d / np.maximum(k, 0.1), [1.0, 0.0])
        if path not in mats:
            with open(path, "rb") as f:
                ref = store.put("tex", f.read(), os.path.splitext(path)[1].lower() or ".dds")
            name = "crowd_" + os.path.splitext(os.path.basename(path))[0]
            mats[path] = f"spectators::{name}"                    # a plain name: the wall rules leave people alone by it
            B.add_material(S.material(mats[path], name, blend="cutout", shader="ksPerPixelAT", tex={"diffuse": ref}, two_sided=False,
                                      src={"kind": "accrowd", "file": os.path.basename(path)}))
        if top is None:
            top = S.stable_id("accrowd")
            B.add(S.node(top, "Spectators", kind="group", category="grandstand", src={"kind": "accrowd"}))
        cell = np.floor((p[:, [0, 2]] - p[:, [0, 2]].min(0)) / CHUNK).astype(int)
        _, cell = np.unique(cell, axis=0, return_inverse=True)
        cell = cell.ravel()
        for c in range(int(cell.max()) + 1):
            for q in np.array_split(np.nonzero(cell == c)[0], 1 + int((cell == c).sum()) // 12000):
                P, N, U, I = people(p[q], e["w"], e["h"], e["rows"], e["cols"], d[q], rng)
                ref = store.put_mesh(tsm.Mesh(P.astype(np.float32), I.astype(np.uint32).reshape(-1), nrm=N.astype(np.float32), uv0=U.astype(np.float32)))
                B.add(S.node(S.stable_id("accrowd", j, c, int(q[0])), f"crowd {e['surface']}", kind="mesh", parent=top, mesh=ref,
                             material=mats[path], category="grandstand"))
        n += len(p)
    if n:
        log(f"  spectators: {n} people on {len(jobs)} stands and banks, as in AC" + (f" (thinned out from {sum(e['n'] for e, _, _ in jobs)})" if share < 1 else ""))
    if nopic:
        log(f"  spectators: left out, AC's own picture of them is not on this PC ({', '.join(sorted(nopic))}); with Assetto Corsa installed "
            "(Settings > folders) they come along")
    if lost:
        log(f"  spectators: {len(lost)} of {len(want)} places are not in the track's models ({', '.join(lost[:4])})")
    return n
