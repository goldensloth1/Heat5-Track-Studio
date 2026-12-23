"""Mesh editing (phase 9): vertex / edge / face edits on one mesh object, each one undoable operation that stores a new mesh
file and points the object at it (the old file stays in the store, so undo / restore always work).

Selections arrive in the mesh's own vertex / triangle numbers (the viewport picks them from the same file). Vertices that
sit on the same spot (split at a UV seam or a hard edge) move together: a selection is widened to every vertex at the
same position, so an edit never tears the surface open.

run(pr, body) -> (label, changes, extra). body: {op, id, verts?, faces?, ...}
  move       verts / faces, delta [x, y, z] in world metres
  delete     faces (or verts: every face touching them); unused vertices are dropped
  extrude    faces, distance (along their average normal) or delta; side walls on the region's open edges
  merge      verts -> one vertex at their centre; or distance d: weld every vertex pair closer than d (selection or all)
  normals    mode smooth | flat, faces (none = all)
  flip       faces (none = all): reverse the winding
  separate   faces -> a new object next to this one (same parent, place, material)
  join       ids: other mesh objects merged into this one (same material), the others deleted
"""
import numpy as np

from . import scene as SC
from . import tsm

STREAMS = ("nrm", "uv0", "uv1", "tan", "col")


class MeshEditError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------------------ helpers
def _load(pr, nid):
    n = pr.scene["nodes"].get(nid)
    if not n or n["kind"] != "mesh" or not n.get("mesh") or n.get("deleted"):
        raise MeshEditError("pick one mesh object to edit")
    if (n.get("tags") or {}).get("skinned"):
        raise MeshEditError("skinned meshes can't be edited")
    m = pr.store.mesh(n["mesh"])
    a = {k: (None if getattr(m, k) is None else np.array(getattr(m, k))) for k in STREAMS}
    return n, np.array(m.pos, np.float64), np.array(m.idx, np.int64).reshape(-1, 3), a


def _put(pr, n, pos, tri, a, label, extra=None):
    tri = np.asarray(tri, np.int64).reshape(-1, 3)
    if not len(tri):
        raise MeshEditError("that would leave the object empty (delete the object instead)")
    pos, tri, a = _compact(pos, tri, a)
    m = tsm.Mesh(pos.astype(np.float32), tri.astype(np.uint32).ravel(), **{k: a[k] for k in STREAMS})
    ref = pr.store.put_mesh(m)
    ch = [{"doc": "scene", "path": ["nodes", n["id"], "mesh"], "old": n["mesh"], "new": ref}]
    return label, ch, dict(extra or {}, verts=len(pos), tris=len(tri), mesh=ref)


def _compact(pos, tri, a):
    used = np.unique(tri)
    if len(used) == len(pos):
        return pos, tri, a
    remap = np.full(len(pos), -1, np.int64)
    remap[used] = np.arange(len(used))
    return pos[used], remap[tri], {k: (None if v is None else v[used]) for k, v in a.items()}


def _append(pos, a, src):
    """Copy vertices src (indices) to the end; -> new pos, new streams, the new indices."""
    k0 = len(pos)
    pos = np.vstack([pos, pos[src]])
    a = {k: (None if v is None else np.concatenate([v, v[src]])) for k, v in a.items()}
    return pos, a, np.arange(k0, k0 + len(src))


def weld_ids(pos, tol=1e-4):
    """Vertex -> id shared by every vertex at the same spot."""
    key = np.round(pos / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel()


def _widen(pos, verts):
    w = weld_ids(pos)
    sel = np.zeros(len(pos), bool)
    sel[np.asarray(verts, np.int64)] = True
    return np.isin(w, np.unique(w[sel]))


def _sel_verts(pos, tri, body):
    v = [int(i) for i in body.get("verts") or []]
    f = [int(i) for i in body.get("faces") or []]
    if any(i < 0 or i >= len(pos) for i in v) or any(i < 0 or i >= len(tri) for i in f):
        raise MeshEditError("the selection doesn't match this mesh (it changed: select again)")
    ids = set(v) | set(tri[f].ravel().tolist())
    if not ids:
        raise MeshEditError("select some vertices, edges or faces first")
    return _widen(pos, sorted(ids))


def _sel_faces(tri, body, pos=None, need=True, any_vertex=True):
    f = [int(i) for i in body.get("faces") or []]
    if any(i < 0 or i >= len(tri) for i in f):
        raise MeshEditError("the selection doesn't match this mesh (it changed: select again)")
    mask = np.zeros(len(tri), bool)
    mask[f] = True
    if body.get("verts") and pos is not None:
        vs = _widen(pos, [int(i) for i in body["verts"]])
        hit = vs[tri]
        mask |= hit.any(1) if any_vertex else hit.all(1)
    if need and not mask.any():
        raise MeshEditError("select some faces first")
    return mask


def _world_to_local(pr, n):
    W = SC.world_matrices(pr.scene)[n["id"]]
    return W, np.linalg.inv(W)


def face_normals(pos, tri):
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    return fn          # length = 2 x area


def smooth_normals(pos, tri, only=None):
    """Area-weighted normals shared by vertices at the same spot."""
    w = weld_ids(pos)
    fn = face_normals(pos, tri)
    acc = np.zeros((w.max() + 1, 3))
    for c in range(3):
        np.add.at(acc, w[tri[:, c]], fn)
    N = acc[w]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    return N


def _renormal(a, pos, tri, vs):
    """Smooth normals for vertices vs only (the rest keep theirs, hard edges included)."""
    if not len(vs):
        return
    N = smooth_normals(pos, tri)
    a["nrm"] = np.array(a["nrm"], np.float32)
    a["nrm"][vs] = N[vs]


# ---------------------------------------------------------------------------------------------------------------- ops
def op_move(pr, body):
    n, pos, tri, a = _load(pr, body.get("id"))
    sel = _sel_verts(pos, tri, body)
    W, Wi = _world_to_local(pr, n)
    d = np.asarray(body.get("delta") or [0, 0, 0], np.float64)[:3]
    if not np.any(d):
        raise MeshEditError("move by how much?")
    pos[sel] += Wi[:3, :3] @ d
    if a["nrm"] is not None:                             # faces around the moved part change shape: their normals too
        touched = sel[tri].any(1)
        N = smooth_normals(pos, tri)
        vs = np.unique(tri[touched])
        hard = _has_hard_edges(pos, a["nrm"])
        if not hard:
            a["nrm"][vs] = N[vs]
    return _put(pr, n, pos, tri, a, f"Move {int(sel.sum())} vertices of {n['name']}")


def _has_hard_edges(pos, nrm):
    """True if vertices at one spot carry different normals (flat-shaded edges): keep them as they are."""
    w = weld_ids(pos)
    first = np.full(w.max() + 1, -1)
    first[w[::-1]] = np.arange(len(w))[::-1]
    return bool((np.abs(nrm - nrm[first[w]]).max(1) > 0.05).any()) if len(nrm) else False


def op_delete(pr, body):
    n, pos, tri, a = _load(pr, body.get("id"))
    mask = _sel_faces(tri, body, pos)
    return _put(pr, n, pos, tri[~mask], a, f"Delete {int(mask.sum())} faces of {n['name']}")


def op_extrude(pr, body):
    n, pos, tri, a = _load(pr, body.get("id"))
    mask = _sel_faces(tri, body, pos, any_vertex=False)
    W, Wi = _world_to_local(pr, n)
    sel = tri[mask]
    fn = face_normals(pos, sel).sum(0)
    if body.get("delta"):
        off = Wi[:3, :3] @ np.asarray(body["delta"], np.float64)[:3]
    else:
        dist = float(body.get("distance") or 0)
        if not dist:
            raise MeshEditError("extrude by how much?")
        # distance is in world metres along the faces' world normal
        nw = np.linalg.inv(W[:3, :3]).T @ fn
        nw /= max(np.linalg.norm(nw), 1e-12)
        off = Wi[:3, :3] @ (nw * dist)
    # one new vertex per selected vertex; welded spots stay welded
    vs = np.unique(sel)
    pos, a, new = _append(pos, a, vs)
    pos[new] += off
    remap = {int(v): int(k) for v, k in zip(vs, new)}
    top = np.vectorize(remap.get)(sel)
    # open edges of the region (by spot, so UV seams inside it don't count) get a wall of two triangles each
    w = weld_ids(pos[: len(pos) - len(new)])
    edges = {}
    for t in sel:
        for i in range(3):
            p, q = int(t[i]), int(t[(i + 1) % 3])
            k = (min(w[p], w[q]), max(w[p], w[q]))
            edges.setdefault(k, []).append((p, q))
    walls = []
    for k, lst in edges.items():
        if len(lst) == 1:
            p, q = lst[0]
            walls += [[p, q, remap[q]], [p, remap[q], remap[p]]]
    tri = np.vstack([tri[~mask], top] + ([np.asarray(walls)] if walls else []))
    if a["nrm"] is not None:
        _renormal(a, pos, tri, np.unique(np.concatenate([top.ravel()] + ([np.asarray(walls).ravel()] if walls else []))))
    return _put(pr, n, pos, tri, a, f"Extrude {int(mask.sum())} faces of {n['name']}", {"walls": len(walls)})


def op_merge(pr, body):
    n, pos, tri, a = _load(pr, body.get("id"))
    d = float(body.get("distance") or 0)
    if d > 0:
        if body.get("verts") or body.get("faces"):
            cand = np.nonzero(_sel_verts(pos, tri, body))[0]
        else:
            cand = np.arange(len(pos))
        from scipy.spatial import cKDTree
        pairs = cKDTree(pos[cand]).query_pairs(d, output_type="ndarray")
        parent = np.arange(len(pos))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i, j in cand[pairs] if len(pairs) else []:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
        root = np.array([find(i) for i in range(len(pos))])
        merged = int((root != np.arange(len(pos))).sum())
        if not merged:
            raise MeshEditError(f"no vertices closer than {d} m")
        tri = root[tri]
        label = f"Weld {merged} vertices of {n['name']} (closer than {d} m)"
    else:
        sel = _sel_verts(pos, tri, body)
        ids = np.nonzero(sel)[0]
        if len(ids) < 2:
            raise MeshEditError("select two or more vertices to merge")
        pos[ids[0]] = pos[ids].mean(0)
        root = np.arange(len(pos))
        root[ids] = ids[0]
        tri = root[tri]
        label = f"Merge {len(ids)} vertices of {n['name']}"
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    tri = tri[keep]
    if a["nrm"] is not None:
        _renormal(a, pos, tri, np.unique(root[root != np.arange(len(pos))]))
    return _put(pr, n, pos, tri, a, label, {"removed_faces": int((~keep).sum())})


def op_normals(pr, body):
    n, pos, tri, a = _load(pr, body.get("id"))
    mode = body.get("mode") or "smooth"
    mask = _sel_faces(tri, body, pos, need=False)
    if not mask.any():
        mask[:] = True
    if mode == "smooth":
        N = smooth_normals(pos, tri)
        vs = np.unique(tri[mask])
        nrm = a["nrm"] if a["nrm"] is not None else N.astype(np.float32)
        nrm = np.array(nrm, np.float32)
        nrm[vs] = N[vs]
        a["nrm"] = nrm
    elif mode == "flat":
        f = np.nonzero(mask)[0]
        pos, a, new = _append(pos, a, tri[f].ravel())        # every selected face gets its own three vertices
        tri = tri.copy()
        tri[f] = new.reshape(-1, 3)
        fn = face_normals(pos, tri[f])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        nrm = a["nrm"] if a["nrm"] is not None else smooth_normals(pos, tri).astype(np.float32)
        nrm = np.array(nrm, np.float32)
        nrm[new] = np.repeat(fn, 3, axis=0)
        a["nrm"] = nrm
    else:
        raise MeshEditError(f"unknown normals mode {mode!r}")
    return _put(pr, n, pos, tri, a, f"{mode.capitalize()} normals on {int(mask.sum())} faces of {n['name']}")


def op_flip(pr, body):
    n, pos, tri, a = _load(pr, body.get("id"))
    mask = _sel_faces(tri, body, pos, need=False)
    if not mask.any():
        mask[:] = True
    tri = tri.copy()
    tri[mask] = tri[mask][:, [0, 2, 1]]
    if a["nrm"] is not None:
        only = np.setdiff1d(np.unique(tri[mask]), np.unique(tri[~mask]))   # vertices no unflipped face uses
        a["nrm"] = np.array(a["nrm"])
        a["nrm"][only] *= -1
    return _put(pr, n, pos, tri, a, f"Flip {int(mask.sum())} faces of {n['name']}")


def op_separate(pr, body):
    n, pos, tri, a = _load(pr, body.get("id"))
    mask = _sel_faces(tri, body, pos)
    if mask.all():
        raise MeshEditError("that's every face: nothing would stay behind")
    label, ch, extra = _put(pr, n, pos, tri[~mask], a, "")
    p2, t2, a2 = _compact(pos, tri[mask], a)
    ref = pr.store.put_mesh(tsm.Mesh(p2.astype(np.float32), t2.astype(np.uint32).ravel(), **{k: a2[k] for k in STREAMS}))
    nid = SC.new_id()
    keep = {k: n[k] for k in ("in_game", "shadows", "transparent", "collision", "lod") if k in n}
    new = SC.node(nid, n["name"] + " part", parent=n["parent"], mesh=ref, material=n.get("material"),
                  category=n.get("category"), t=n["t"], r=n["r"], s=n["s"], src={"kind": "separated", "from": n["id"]}, **keep)
    sc = pr.scene
    sib = sc["roots"] if n["parent"] is None else sc["nodes"][n["parent"]]["children"]
    ch += SC.ch_add_node(sc, new, sib.index(n["id"]) + 1 if n["id"] in sib else None)
    return f"Separate {int(mask.sum())} faces of {n['name']}", ch, dict(extra, select=[nid], new=nid)


def op_join(pr, body):
    n, pos, tri, a = _load(pr, body.get("id"))
    others = [i for i in body.get("ids") or [] if i != n["id"]]
    if not others:
        raise MeshEditError("select the objects to join (the first one keeps its name and place)")
    W = SC.world_matrices(pr.scene)
    Wi = np.linalg.inv(W[n["id"]])
    ch, names = [], []
    for oid in others:
        o, p2, t2, a2 = _load(pr, oid)
        if o.get("material") != n.get("material"):
            raise MeshEditError(f"{o['name']} has another material: one object draws one material "
                                f"(give them the same material first)")
        M = Wi @ W[oid]
        p2 = p2 @ M[:3, :3].T + M[:3, 3]
        if np.linalg.det(M[:3, :3]) < 0:
            t2 = t2[:, [0, 2, 1]]
        if a2["nrm"] is not None:
            nn = a2["nrm"].astype(np.float64) @ np.linalg.inv(M[:3, :3])
            a2["nrm"] = (nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        for k in STREAMS:                                  # streams one side lacks: filled so both sides line up
            if (a[k] is None) != (a2[k] is None):
                w = {"nrm": 3, "uv0": 2, "uv1": 2, "tan": 4, "col": 4}[k]
                fill = (lambda m: np.full((m, w), 255, np.uint8)) if k == "col" else (lambda m: np.zeros((m, w), np.float32))
                if a[k] is None:
                    a[k] = fill(len(pos)) if k != "nrm" else smooth_normals(pos, tri).astype(np.float32)
                else:
                    a2[k] = fill(len(p2)) if k != "nrm" else smooth_normals(p2, t2).astype(np.float32)
        t2 = t2 + len(pos)
        pos = np.vstack([pos, p2])
        tri = np.vstack([tri, t2])
        a = {k: (None if a[k] is None else np.concatenate([a[k], a2[k]])) for k in STREAMS}
        ch.append({"doc": "scene", "path": ["nodes", oid, "deleted"], "old": o.get("deleted", False), "new": True})
        names.append(o["name"])
    label, ch0, extra = _put(pr, n, pos, tri, a, "")
    return f"Join {len(others)} object(s) into {n['name']}", ch0 + ch, dict(extra, select=[n["id"]])


OPS = {"move": op_move, "delete": op_delete, "extrude": op_extrude, "merge": op_merge, "normals": op_normals,
       "flip": op_flip, "separate": op_separate, "join": op_join}


def run(pr, body):
    fn = OPS.get(body.get("op"))
    if fn is None:
        raise MeshEditError(f"unknown mesh edit {body.get('op')!r}")
    return fn(pr, body)


# ------------------------------------------------------------------------------------------------------------ split into items
# 2026-12-21 (user: "I want everything like the infield items, poles, walls, pit boxes to be able to be moved"): AC tracks merge
# many items into one mesh (every camper of a field in one object), so a click picked them all. split: the mesh's separate pieces
# (faces joined through shared corners) become their own objects; pieces whose boxes touch or sit within `gap` metres stay
# together (a camper's wheels stay with its body). Each item gets its pivot at its base centre, so the move / rotate gizmo sits on
# it. The original becomes a group of the items (same name, place, parent): one undoable operation.
SPLIT_MAX = 4000          # more pieces than this = grass / tree cards / gravel bits: left as they are


def _pieces(pos, tri):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    w = weld_ids(pos, 1e-3)
    nv = int(w.max()) + 1 if len(w) else 0
    a, b, c = w[tri[:, 0]], w[tri[:, 1]], w[tri[:, 2]]
    rows = np.concatenate([a, b]); cols = np.concatenate([b, c])
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(nv, nv))
    n, lab = connected_components(g, directed=False)
    return n, lab[w[tri[:, 0]]]                    # piece of every face


def _cluster(lo, hi, gap):
    """Union pieces whose boxes are within gap of each other -> group id per piece."""
    n = len(lo)
    par = np.arange(n)

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    order = np.argsort(lo[:, 0])
    los, his = lo[order], hi[order]
    for k in range(n):                             # sweep along x: only boxes overlapping in x (with gap) are compared
        i = order[k]
        j = k + 1
        while j < n and los[j, 0] <= his[k, 0] + gap:
            if np.all(los[j] <= his[k] + gap) and np.all(lo[i] <= hi[order[j]] + gap):
                a, b = find(i), find(order[j])
                if a != b:
                    par[a] = b
            j += 1
    return np.array([find(i) for i in range(n)])


def split_plan(pos, tri, gap=0.3):
    """-> list of face masks, one per item (None when the mesh is one item or too many bits)."""
    n, face_piece = _pieces(pos, tri)
    if n < 2 or n > SPLIT_MAX:
        return None, n
    fl = pos[tri].min(axis=1); fh = pos[tri].max(axis=1)
    lo = np.full((n, 3), np.inf); hi = np.full((n, 3), -np.inf)
    np.minimum.at(lo, face_piece, fl); np.maximum.at(hi, face_piece, fh)
    grp = _cluster(lo, hi, gap)
    _, item = np.unique(grp[face_piece], return_inverse=True)
    k = int(item.max()) + 1
    if k < 2:
        return None, n
    return [item == i for i in range(k)], n


def _split_one(pr, nid, gap, sc_tmp):
    n, pos, tri, a = _load(pr, nid)
    masks, npieces = split_plan(pos, tri, gap)
    if masks is None:
        return [], 0, npieces
    R = SC.quat_to_mat3(n["r"]) * np.asarray(n["s"], float)[None, :]
    keep = {k: n[k] for k in ("in_game", "shadows", "transparent", "collision", "lod", "hidden", "locked") if k in n}
    g = SC.node(SC.new_id(), n["name"], kind="group", parent=n["parent"], category=n.get("category"),
                t=n["t"], r=n["r"], s=n["s"], src={"kind": "split", "from": n["id"]})
    sib = sc_tmp["roots"] if n["parent"] is None else sc_tmp["nodes"][n["parent"]]["children"]
    ch = SC.ch_add_node(sc_tmp, g, sib.index(nid) + 1 if nid in sib else None)
    _apply_tmp(sc_tmp, ch)
    for i, m in enumerate(masks):
        p2, t2, a2 = _compact(pos, tri[m], a)
        lo, hi = p2.min(axis=0), p2.max(axis=0)
        piv = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        ref = pr.store.put_mesh(tsm.Mesh((p2 - piv).astype(np.float32), t2.astype(np.uint32).ravel(), **{k: a2[k] for k in STREAMS}))
        # parts sit in the group, which has the original's place; the part's own t = its pivot (no turn / scale of its own)
        part = SC.node(SC.new_id(), f"{n['name']} {i + 1}", parent=g["id"], mesh=ref, material=n.get("material"),
                       category=n.get("category"), t=piv.tolist(), src={"kind": "split", "from": n["id"]}, **keep)
        c2 = SC.ch_add_node(sc_tmp, part)
        _apply_tmp(sc_tmp, c2)
        ch += c2
    ch.append({"doc": "scene", "path": ["nodes", nid, "deleted"], "old": n.get("deleted", False), "new": True})
    _apply_tmp(sc_tmp, ch[-1:])
    return ch, len(masks), npieces


def _apply_tmp(sc, ch):
    from . import docpath as P
    for c in ch:
        P.put(sc, c["path"], c["new"])


SKIP_SHADERS = ("ksTree", "ksGrass")


def op_split(pr, body):
    """body: ids (selected objects; groups = every mesh below) or all=True (every object that is not a road / ground
    surface, tree or grass); gap metres (default 0.3)."""
    import copy
    gap = float(body.get("gap") or 0.3)
    sc = pr.scene
    nodes = sc["nodes"]
    if body.get("all"):
        ids = [i for i, n in nodes.items() if n["kind"] == "mesh" and n.get("mesh") and not n.get("deleted")
               and n.get("category") not in ("surface", "terrain")
               and not str((sc["materials"].get(n.get("material")) or {}).get("shader", "")).startswith(SKIP_SHADERS)]
    else:
        ids = []
        for i in body.get("ids") or ([body["id"]] if body.get("id") else []):
            for n in SC.walk(sc, i):
                if n["kind"] == "mesh" and n.get("mesh") and not n.get("deleted"):
                    ids.append(n["id"])
    if not ids:
        raise MeshEditError("select the objects to split into items")
    tmp = copy.deepcopy(sc)
    ch, made, done, skipped = [], 0, 0, 0
    for nid in ids:
        if (nodes[nid].get("tags") or {}).get("skinned"):
            continue
        c, k, npieces = _split_one(pr, nid, gap, tmp)
        if c:
            ch += c; made += k; done += 1
        elif npieces > SPLIT_MAX:
            skipped += 1
    if not ch:
        raise MeshEditError("nothing to split: each selected object is already one item"
                            + (f" ({skipped} with thousands of tiny bits left as they are)" if skipped else ""))
    label = f"Split {done} object(s) into {made} items"
    return label, ch, {"split": done, "items": made, "skipped": skipped}


OPS["split"] = op_split


def op_pick_item(pr, body):
    """body: id, face (a triangle of the item, from a double-click) -> that item becomes its own object next to this one,
    pivot at its base centre; the rest stays. -> select the new object."""
    n, pos, tri, a = _load(pr, body.get("id"))
    f = int(body.get("face", -1))
    if not 0 <= f < len(tri):
        raise MeshEditError("double-click right on the item")
    masks, npieces = split_plan(pos, tri, float(body.get("gap") or 0.3))
    if masks is None:
        if npieces > SPLIT_MAX:
            raise MeshEditError(f"{n['name']} is {npieces} tiny bits (grass / gravel cards): use Edit mesh > Separate for it")
        raise MeshEditError(f"{n['name']} is already one item: just move it")
    m = next(x for x in masks if x[f])
    label, ch, extra = _put(pr, n, pos, tri[~m], a, "")
    p2, t2, a2 = _compact(pos, tri[m], a)
    lo, hi = p2.min(axis=0), p2.max(axis=0)
    piv = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    ref = pr.store.put_mesh(tsm.Mesh((p2 - piv).astype(np.float32), t2.astype(np.uint32).ravel(), **{k: a2[k] for k in STREAMS}))
    R = SC.quat_to_mat3(n["r"]) * np.asarray(n["s"], float)[None, :]
    t = (np.asarray(n["t"], float) + R @ piv).tolist()
    keep = {k: n[k] for k in ("in_game", "shadows", "transparent", "collision", "lod") if k in n}
    nid = SC.new_id()
    new = SC.node(nid, n["name"] + " item", parent=n["parent"], mesh=ref, material=n.get("material"),
                  category=n.get("category"), t=t, r=n["r"], s=n["s"], src={"kind": "item", "from": n["id"]}, **keep)
    sc = pr.scene
    sib = sc["roots"] if n["parent"] is None else sc["nodes"][n["parent"]]["children"]
    ch += SC.ch_add_node(sc, new, sib.index(n["id"]) + 1 if n["id"] in sib else None)
    return f"Take an item out of {n['name']}", ch, dict(extra, select=[nid], new=nid)


OPS["pick_item"] = op_pick_item
