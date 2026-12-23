"""Scene tree helpers (docs/PROJECT_FORMAT_V2.md, scene.json): node defaults, ids, transforms, change builders.

Nodes live in scene["nodes"] keyed by id; scene["roots"] and node["children"] give the order. Transforms are local TRS
(t, r = quaternion xyzw, s); world = parent world x local. AC frame: metres, Y up.
"""
import contextlib
import hashlib
import secrets
import threading

import numpy as np

CATEGORIES = ("surface", "terrain", "wall", "barrier", "fence", "grandstand", "building", "vegetation", "sign", "light",
              "pit", "prop", "sky", "other")
KINDS = ("group", "mesh", "placement")


def new_id():
    return "n" + secrets.token_hex(5)


def stable_id(*parts):
    """Deterministic id for imported nodes: the same source object always gets the same id (re-import, compare, migration)."""
    h = hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return "n" + h[:10]


def node(nid, name, kind="mesh", parent=None, mesh=None, material=None, category="other", t=None, r=None, s=None,
         **extra):
    if kind not in KINDS:
        raise ValueError(kind)
    n = {"id": nid, "name": name, "kind": kind, "parent": parent, "children": [],
         "t": list(t) if t is not None else [0.0, 0.0, 0.0],
         "r": list(r) if r is not None else [0.0, 0.0, 0.0, 1.0],
         "s": list(s) if s is not None else [1.0, 1.0, 1.0],
         "mesh": mesh, "material": material, "category": category,
         "hidden": False, "locked": False, "in_game": True, "collision": None, "lod": None,
         "shadows": True, "transparent": False, "deleted": False, "src": None, "tags": {}}
    n.update(extra)
    return n


def material(mid, name, blend="opaque", **extra):
    m = {"id": mid, "name": name, "blend": blend, "two_sided": False, "shader": None,
         "tex": {"diffuse": None}, "props": {}, "ground": None, "glow": False, "src": None}
    m.update(extra)
    return m


class Builder:
    """Used by importers to assemble a scene without the project (then Project.create stores it as the source layer)."""

    def __init__(self):
        self.scene = {"schema": 2, "nodes": {}, "roots": [], "materials": {}}

    def add(self, n):
        nodes = self.scene["nodes"]
        if n["id"] in nodes:
            raise ValueError(f"duplicate node id {n['id']}")
        nodes[n["id"]] = n
        if n["parent"] is None:
            self.scene["roots"].append(n["id"])
        else:
            nodes[n["parent"]]["children"].append(n["id"])
        return n

    def add_material(self, m):
        self.scene["materials"][m["id"]] = m
        return m


# ---- transforms
def quat_to_mat3(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat3_to_quat(m):
    m = np.asarray(m, float)
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return (q / np.linalg.norm(q)).tolist()


def trs_matrix(t, r, s):
    M = np.eye(4)
    M[:3, :3] = quat_to_mat3(r) * np.asarray(s, float)[None, :]
    M[:3, 3] = t
    return M


def decompose(M):
    """4x4 -> (t, r, s); shear is dropped (sources never have any)."""
    M = np.asarray(M, float)
    t = M[:3, 3].tolist()
    A = M[:3, :3]
    s = np.linalg.norm(A, axis=0)
    s = np.where(s > 1e-12, s, 1.0)
    R = A / s[None, :]
    if np.linalg.det(R) < 0:  # mirrored: put the flip in the scale
        s[0] = -s[0]
        R[:, 0] = -R[:, 0]
    return t, mat3_to_quat(R), s.tolist()


def local_matrix(n):
    return trs_matrix(n["t"], n["r"], n["s"])


_HELD = threading.local()                 # .worlds = {id(scene): (scene, its world matrices)} while reading() is open


@contextlib.contextmanager
def reading():
    """While this is open, world_matrices() in this thread works a scene out once and hands the same (read-only) matrices out
    again. For code that only reads the scene: one run of the checks asked eight times (0.4 s of each run on a 4,000-object
    track, 2026-12-23)."""
    outer = getattr(_HELD, "worlds", None)
    _HELD.worlds = {} if outer is None else outer
    try:
        yield
    finally:
        _HELD.worlds = outer


def world_matrices(scene):
    """-> {id: 4x4 world matrix} for every node."""
    held = getattr(_HELD, "worlds", None)
    if held is not None and id(scene) in held:
        return held[id(scene)][1]
    nodes = scene["nodes"]
    out = {}
    stack = [(rid, np.eye(4)) for rid in scene["roots"]]
    while stack:
        nid, pm = stack.pop()
        n = nodes[nid]
        wm = pm @ local_matrix(n)
        out[nid] = wm
        stack.extend((c, wm) for c in n["children"])
    if held is not None:
        for wm in out.values():
            wm.flags.writeable = False
        held[id(scene)] = (scene, out)    # the scene is kept with them, so its id stays its own while this is open
    return out


def walk(scene, start=None):
    nodes = scene["nodes"]
    stack = list(reversed(scene["roots"] if start is None else [start]))
    while stack:
        nid = stack.pop()
        yield nodes[nid]
        stack.extend(reversed(nodes[nid]["children"]))


def check(scene):
    """Structural problems in a scene -> list of strings (empty = sound)."""
    nodes, bad = scene["nodes"], []
    seen = set()
    for nid in scene["roots"]:
        if nid not in nodes:
            bad.append(f"root {nid} missing")
        elif nodes[nid]["parent"] is not None:
            bad.append(f"root {nid} has a parent")
    for nid, n in nodes.items():
        if n["id"] != nid:
            bad.append(f"{nid}: id field {n['id']}")
        for c in n["children"]:
            if c not in nodes:
                bad.append(f"{nid}: child {c} missing")
            elif nodes[c]["parent"] != nid:
                bad.append(f"{nid}: child {c} points to parent {nodes[c]['parent']}")
        if n["material"] is not None and n["material"] not in scene["materials"]:
            bad.append(f"{nid}: material {n['material']} missing")
    for n in walk(scene):
        if n["id"] in seen:
            bad.append(f"{n['id']} reached twice (cycle or shared child)")
            break
        seen.add(n["id"])
    if len(seen) != len(nodes) and not bad:
        bad.append(f"{len(nodes) - len(seen)} nodes not reachable from the roots")
    return bad


def refs_in_scene(d, keep):
    """Collect store refs from a scene document, or any piece of one (used for store clean-up)."""
    if isinstance(d, dict):
        m = d.get("mesh")
        if isinstance(m, str):
            keep["mesh"].add(m)
        tex = d.get("tex")
        if isinstance(tex, dict):
            for v in tex.values():
                for r in (v if isinstance(v, list) else [v]):
                    if isinstance(r, str):
                        keep["tex"].add(r)
                    elif isinstance(r, dict):
                        refs_in_scene(r, keep)
        for v in d.values():
            if isinstance(v, (dict, list)):
                refs_in_scene(v, keep)
    elif isinstance(d, list):
        for v in d:
            refs_in_scene(v, keep)


# ---- change builders (each returns a list of changes for Project.apply)
def ch_set(nid, key, value):
    return {"doc": "scene", "path": ["nodes", nid, key], "new": value}


def ch_add_node(scene, n, index=None):
    """Add a node (and nothing below it) under n["parent"] (None = a root)."""
    if n["id"] in scene["nodes"]:
        raise ValueError(f"node {n['id']} exists")
    ch = [{"doc": "scene", "path": ["nodes", n["id"]], "new": n}]
    if n["parent"] is None:
        lst = list(scene["roots"])
        lst.insert(len(lst) if index is None else index, n["id"])
        ch.append({"doc": "scene", "path": ["roots"], "new": lst})
    else:
        lst = list(scene["nodes"][n["parent"]]["children"])
        lst.insert(len(lst) if index is None else index, n["id"])
        ch.append({"doc": "scene", "path": ["nodes", n["parent"], "children"], "new": lst})
    return ch


def ch_reparent(scene, nid, new_parent, keep_world=True, index=None):
    """Move a node under another parent (None = root). keep_world: the node stays where it is in the world."""
    nodes = scene["nodes"]
    n = nodes[nid]
    p = new_parent
    while p is not None:
        if p == nid:
            raise ValueError("can't move a node under itself")
        p = nodes[p]["parent"]
    ch = []
    old = n["parent"]
    if old is None:
        ch.append({"doc": "scene", "path": ["roots"], "new": [x for x in scene["roots"] if x != nid]})
    else:
        ch.append({"doc": "scene", "path": ["nodes", old, "children"], "new": [x for x in nodes[old]["children"] if x != nid]})
    tgt_list = (scene["roots"] if new_parent is None else nodes[new_parent]["children"])
    tgt = [x for x in tgt_list if x != nid]
    tgt.insert(len(tgt) if index is None else index, nid)
    if new_parent == old:
        ch = []
    ch.append({"doc": "scene", "path": ["roots"] if new_parent is None else ["nodes", new_parent, "children"], "new": tgt})
    ch.append(ch_set(nid, "parent", new_parent))
    if keep_world and new_parent != old:
        W = world_matrices(scene)
        pw = W[new_parent] if new_parent is not None else np.eye(4)
        t, r, s = decompose(np.linalg.inv(pw) @ W[nid])
        ch += [ch_set(nid, "t", t), ch_set(nid, "r", r), ch_set(nid, "s", s)]
    return ch


def ch_group(scene, ids, name, gid=None):
    """Put nodes into a new group (under the first node's parent), keeping their world positions."""
    nodes = scene["nodes"]
    first = nodes[ids[0]]
    parent = first["parent"]
    siblings = scene["roots"] if parent is None else nodes[parent]["children"]
    g = node(gid or new_id(), name, kind="group", parent=parent, category="other")
    ch = ch_add_node(scene, g, index=siblings.index(ids[0]) if ids[0] in siblings else None)
    # apply the add on a scratch copy so the reparent builders see the group
    import copy
    from . import docpath as P
    tmp = copy.deepcopy(scene)
    for c in ch:
        P.put(tmp, c["path"], c["new"])
    for nid in ids:
        sub = ch_reparent(tmp, nid, g["id"], keep_world=True)
        for c in sub:
            P.put(tmp, c["path"], c["new"])
        ch += sub
    return ch, g["id"]


def ch_soft_delete(ids, deleted=True):
    return [ch_set(nid, "deleted", deleted) for nid in ids]
