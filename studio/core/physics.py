"""The project's collision as the v1 helpers want it: drivable-surface height queries (drape) and a v1-shaped view
(`d`, `object_world`) so limits.auto_gates / limits.Ground run on a v2 project unchanged."""
import hashlib
import json
import threading

import numpy as np

from .. import geometry as G
from . import scene as SC

_CACHE = {}
_LOCK = threading.Lock()


def collision_nodes(pr):
    sc = pr.scene
    return [n for n in sc["nodes"].values() if n.get("collision") and n.get("mesh") and not n.get("deleted")]


def _signature(pr, nodes, W):
    h = hashlib.sha1()
    for n in sorted(nodes, key=lambda n: n["id"]):
        h.update(json.dumps([n["id"], n["collision"], n["mesh"]]).encode())
        h.update(np.round(W[n["id"]], 5).tobytes())
    return h.hexdigest()


class PhysView:
    """v1 Project look-alike over a v2 project (read only)."""

    def __init__(self, pr):
        self.pr = pr
        tr = pr.track
        self.W = SC.world_matrices(pr.scene)
        self.nodes = collision_nodes(pr)
        self.d = {"line": tr.get("line") or {"points": []}, "pit": tr.get("pit") or {"lane": [], "stalls": []},
                  "surfaces": tr.get("surfaces") or {}, "sf": tr.get("sf"), "gates": tr.get("gates") or [],
                  "objects": [{"id": n["id"], "physics": n["collision"], "mesh": n["mesh"], "_nid": n["id"]} for n in self.nodes]}

    def object_world(self, obj):
        m = self.pr.store.mesh(obj["mesh"])
        M = self.W[obj["_nid"]]
        p = m.pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
        idx = np.asarray(m.idx, np.int64).reshape(-1, 3)
        if np.linalg.det(M[:3, :3]) < 0:
            idx = idx[:, [0, 2, 1]]
        return p, idx, None, None

    def is_wall(self, key):
        return bool((self.d["surfaces"].get(key) or {}).get("wall")) or key == "WALL"


def surface_grid(pr):
    """SurfaceGrid of every non-wall collision mesh, cached until a collision node changes."""
    view = PhysView(pr)
    sig = _signature(pr, view.nodes, view.W)
    key = pr.folder
    with _LOCK:
        hit = _CACHE.get(key)
        if hit and hit[0] == sig:
            return hit[1]
    tris = []
    for o in view.d["objects"]:
        if view.is_wall(o["physics"]):
            continue
        p, idx, _, _ = view.object_world(o)
        if len(idx):
            tris.append(p[idx])
    g = G.SurfaceGrid(np.concatenate(tris), 6.0) if tris else None
    with _LOCK:
        _CACHE[key] = (sig, g)
    return g


def drape(pr, pts, lift=0.0):
    g = surface_grid(pr)
    if g is None or not len(pts):
        return [list(map(float, p)) for p in pts], 0
    out = g.drape(np.asarray(pts, np.float64), lift)
    moved = int(np.sum(np.abs(out[:, 1] - np.asarray(pts, np.float64)[:, 1]) > 1e-4))
    return np.round(out, 3).tolist(), moved


_GROUND = {}


def ground(pr):
    """limits.Ground (surface key under a point + wall crossings), cached until a collision node changes."""
    from .. import limits as LM
    view = PhysView(pr)
    sig = _signature(pr, view.nodes, view.W)
    hit = _GROUND.get(pr.folder)
    if hit and hit[0] == sig:
        return hit[1], view
    g = LM.Ground(view)
    _GROUND[pr.folder] = (sig, g)
    return g, view


def measure_widths(pr, points, left, right, idx=None, step=0.25, max_w=40.0):
    """Racing-surface width left / right of each line point (the sideways distance to the last RACING-zone surface, stopped by
    a wall). Points that are not on a racing surface keep their old widths and are listed in `off`. idx = only these points."""
    from .. import geometry as G
    g, view = ground(pr)
    P = np.asarray(points, np.float64)
    if len(P) < 3:
        return list(left or []), list(right or []), 0, []
    racing = {k for k, s in view.d["surfaces"].items() if (s or {}).get("zone") == "RACING"} or {"ROAD", "KERB"}
    lft = G.left_of(G.tangents(P, True))
    L = list(left) if left and len(left) == len(P) else [5.0] * len(P)
    R = list(right) if right and len(right) == len(P) else [5.0] * len(P)
    changed, off = 0, []
    for i in (range(len(P)) if idx is None else idx):
        p = P[i]
        k0, y0 = g.at(p[0], p[2], p[1])
        if k0 not in racing:
            off.append(i)
            continue
        out = []
        for sgn in (1.0, -1.0):
            d, last, y = 0.0, 0.0, y0
            while d < max_w:
                d += step
                q = p + sgn * lft[i] * d
                if g.wall_hit((p[0], p[2]), (q[0], q[2])) is not None:
                    break
                k, yy = g.at(q[0], q[2], y)
                if k not in racing:
                    break
                last, y = d, yy
            out.append(round(last, 2))
        if out[0] != L[i] or out[1] != R[i]:
            changed += 1
        L[i], R[i] = out
    return L, R, changed, off
