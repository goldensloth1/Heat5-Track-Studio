"""Shared mesh bending: a displacement field D(X) (world points -> world offsets) applied to the scene. Ground-like meshes
are bent into new store meshes (normals follow the height change); rigid objects (buildings, trees, props, NR placements)
move as a whole by the change under their base. Collision is the same mesh, so physics follows. Used by the road tools,
the terrain brush, pit levelling and gap / overlap repair."""
import numpy as np

from . import scene as SC
from . import tsm

RIGID = {"building", "grandstand", "vegetation", "sign", "light", "prop"}
UPRIGHT = {"wall", "barrier", "fence"}          # bend along the ground but keep their height: each vertex moves like its foot


def feet(X, cell=1.0):
    """X with each y replaced by the lowest y in its 1 m column (an upright mesh's foot on the ground)."""
    k = np.floor(X[:, [0, 2]] / cell).astype(np.int64)
    _, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.ravel()
    lo = np.full(inv.max() + 1, np.inf)
    np.minimum.at(lo, inv, X[:, 1])
    F = X.copy()
    F[:, 1] = lo[inv]
    return F
SKIP = {"sky"}


def placement_of(sc, nid):
    n = sc["nodes"][nid]
    top = None
    while n is not None:
        if n["kind"] == "placement":
            top = n["id"]
        n = sc["nodes"].get(n["parent"]) if n["parent"] else None
    return top


def world_mesh(pr, nd, M):
    m = pr.store.mesh(nd["mesh"])
    return m, m.pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]


def put_bent(pr, nd, m, M, Xn, gx=None, gz=None):
    """Store a copy of mesh m with world positions Xn (normals tilted by the height gradient gx / gz if given) -> ref."""
    Minv = np.linalg.inv(M)
    pos = (Xn @ Minv[:3, :3].T + Minv[:3, 3]).astype(np.float32)
    nrm = m.nrm
    if nrm is not None and gx is not None:
        R3 = M[:3, :3]
        Nw = nrm.astype(np.float64) @ np.linalg.inv(R3)
        Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
        Nw[:, 0] -= gx * Nw[:, 1]
        Nw[:, 2] -= gz * Nw[:, 1]
        Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
        nrm = (Nw @ R3).astype(np.float32)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return pr.store.put_mesh(tsm.Mesh(pos, m.idx, nrm=nrm, uv0=m.uv0, uv1=m.uv1, tan=m.tan, col=m.col))


def bend_scene(pr, field, lo, hi, accept=None, rigid=True, normals=True):
    """Apply field (callable (N,3) world -> (N,3) offsets) to every mesh whose world box meets [lo, hi] (xz).
    accept(node) -> bool limits which meshes bend. Returns (changes, report)."""
    sc = pr.scene
    W = SC.world_matrices(sc)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    ch, rep, tops = [], {"bent": 0, "moved": 0, "vertices": 0}, set()
    for nid, nd in sc["nodes"].items():
        if nd.get("deleted") or nd["kind"] != "mesh" or not nd.get("mesh") or nd.get("category") in SKIP:
            continue
        if (nd.get("tags") or {}).get("skinned"):
            continue
        M = W[nid]
        m, X = world_mesh(pr, nd, M)
        if not len(X):
            continue
        bmin, bmax = X.min(0), X.max(0)
        if (bmin[[0, 2]] > hi[[0, 2]]).any() or (bmax[[0, 2]] < lo[[0, 2]]).any():
            continue
        is_rigid = nd.get("category") in RIGID or placement_of(sc, nid) is not None
        if is_rigid:
            if not rigid:
                continue
            base = np.array([[(bmin[0] + bmax[0]) / 2, bmin[1], (bmin[2] + bmax[2]) / 2]])
            dv = field(base)[0]
            if np.abs(dv).max() < 1e-4:
                continue
            top = placement_of(sc, nid) or nid
            if top in tops:
                continue
            tops.add(top)
            tn = sc["nodes"][top]
            pm = W[tn["parent"]] if tn["parent"] else np.eye(4)
            local = np.linalg.inv(pm[:3, :3]) @ dv
            ch.append({"doc": "scene", "path": ["nodes", top, "t"], "old": tn["t"],
                       "new": [round(float(a + b), 6) for a, b in zip(tn["t"], local)]})
            rep["moved"] += 1
            continue
        if accept is not None and not accept(nd):
            continue
        upright = nd.get("category") in UPRIGHT or nd.get("collision") == "WALL"
        Xf = feet(X) if upright else X
        D = field(Xf)
        hit = np.abs(D).max(1) > 1e-5
        if not hit.any():
            continue
        gx = gz = None
        if normals and m.nrm is not None:
            e = 0.05
            gx = (field(Xf + [e, 0, 0])[:, 1] - field(Xf - [e, 0, 0])[:, 1]) / (2 * e)
            gz = (field(Xf + [0, 0, e])[:, 1] - field(Xf - [0, 0, e])[:, 1]) / (2 * e)
        ref = put_bent(pr, nd, m, M, X + D, gx, gz)
        ch.append({"doc": "scene", "path": ["nodes", nid, "mesh"], "old": nd["mesh"], "new": ref})
        rep["bent"] += 1
        rep["vertices"] += int(hit.sum())
    return ch, rep


def track_changes(tr, moved, widths=None):
    """Track data moved by moved(points (N,3)) -> list of [x,y,z]. widths: optional {"left": [...], "right": [...]}."""
    ch = []

    def put(path, old, new):
        if new != old:
            ch.append({"doc": "track", "path": path, "old": old, "new": new})
    line = tr.get("line") or {}
    if line.get("points"):
        put(["line", "points"], line["points"], moved(line["points"]))
    for k, v in (widths or {}).items():
        if v is not None and line.get(k) is not None:
            put(["line", k], line[k], v)
    pit = tr.get("pit") or {}
    if pit.get("lane"):
        put(["pit", "lane"], pit["lane"], moved(pit["lane"]))
    for path, items in ((["pit", "stalls"], pit.get("stalls") or []), (["grid"], tr.get("grid") or []),
                        (["cameras"], tr.get("cameras") or [])):
        if items:
            new = moved([it["p"] for it in items])
            put(path, items, [dict(it, p=q) for it, q in zip(items, new)])
    sf = tr.get("sf") or {}
    if sf.get("l") and sf.get("r"):
        a, b = moved([sf["l"], sf["r"]])
        put(["sf"], sf, dict(sf, l=a, r=b))
    gates = tr.get("gates") or []
    if gates:
        q = moved([x for g in gates for x in (g["a"], g["b"])])
        put(["gates"], gates, [dict(g, a=q[2 * i], b=q[2 * i + 1]) for i, g in enumerate(gates)])
    return ch


def field_mover(field):
    r3 = lambda a: [round(float(x), 3) for x in a]

    def moved(pts):
        X = np.asarray(pts, np.float64)
        return [r3(x) for x in X + field(X)]
    return moved
