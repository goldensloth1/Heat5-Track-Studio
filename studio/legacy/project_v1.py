"""Track Studio project: one folder per track.

  <projects>/<id>/project.json   everything editable (info, objects, surfaces, AI line, pits, S/F, grid, gates, cameras,
                                 events, build settings)
  <projects>/<id>/meshes/*.bin   geometry, one file per mesh (objects place meshes with a 4x4 matrix, so NR2003's
                                 trackside objects stay instanced)
  <projects>/<id>/textures/*.png
  <projects>/<id>/build/         export / pipeline output

Frame: the Assetto Corsa frame (metres, Y up, right-handed), the pipeline's input frame. iRacing / NR2003 (Z up) =
AC (x, -z, y); AC = iRacing (x, z, -y).

Mesh file (.bin, little endian): b"TSM1", u32 nverts, u32 ntris, u32 flags (1 normals, 2 uvs), f32 pos[n*3],
[f32 nrm[n*3]], [f32 uv[n*2]], u32 idx[m*3].
"""
import json
import os
import re
import shutil
import struct
import time

import numpy as np

SCHEMA = 1
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def slug(s):
    s = re.sub(r"[^a-z0-9]+", "", s.lower())
    return s or "track"


def write_mesh(path, pos, idx, nrm=None, uv=None):
    pos = np.ascontiguousarray(pos, "<f4").reshape(-1, 3)
    idx = np.ascontiguousarray(idx, "<u4").reshape(-1, 3)
    flags = (1 if nrm is not None else 0) | (2 if uv is not None else 0)
    with open(path, "wb") as f:
        f.write(b"TSM1" + struct.pack("<3I", len(pos), len(idx), flags))
        f.write(pos.tobytes())
        if nrm is not None:
            f.write(np.ascontiguousarray(nrm, "<f4").reshape(-1, 3).tobytes())
        if uv is not None:
            f.write(np.ascontiguousarray(uv, "<f4").reshape(-1, 2).tobytes())
        f.write(idx.tobytes())


def read_mesh(path):
    with open(path, "rb") as f:
        d = f.read()
    assert d[:4] == b"TSM1", path
    n, m, flags = struct.unpack_from("<3I", d, 4)
    o = 16
    pos = np.frombuffer(d, "<f4", n * 3, o).reshape(n, 3); o += n * 12
    nrm = uv = None
    if flags & 1:
        nrm = np.frombuffer(d, "<f4", n * 3, o).reshape(n, 3); o += n * 12
    if flags & 2:
        uv = np.frombuffer(d, "<f4", n * 2, o).reshape(n, 2); o += n * 8
    idx = np.frombuffer(d, "<u4", m * 3, o).reshape(m, 3)
    return pos, idx, nrm, uv


def smooth_normals(pos, idx):
    n = np.zeros_like(pos, dtype=np.float64)
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, idx[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.where(ln > 1e-12, ln, 1.0)).astype(np.float32)


# iRacing physics surface materials / zones (trackport/ac_track.py): code = material << 4 | zone << 10 (| wall bits)
# (iRacing TrackSurfaceMaterial numbers; 28 = the walls' type in stock IRPMs)
SURFACE_MATERIALS = {"ASPHALT1": 1, "ASPHALT2": 2, "ASPHALT3": 3, "CONCRETE1": 5, "CONCRETE2": 6, "PAINT1": 9,
                     "RUMBLE1": 11, "RUMBLE2": 12, "GRASS1": 15, "GRASS2": 16, "DIRT": 19, "SAND": 23, "GRAVEL": 24,
                     "GRASSCRETE": 26, "ASTROTURF": 27, "WALL": 28}
SURFACE_ZONES = {"RACING": 1, "PITROAD": 2, "APRON": 3, "PITSTALL": 4, "APRON_NEAR_PITS": 5}

# default surface keys every project starts with (the editor can add more)
DEFAULT_SURFACES = {
    "ROAD": dict(material="ASPHALT1", zone="RACING", label="Racing surface"),
    "KERB": dict(material="RUMBLE1", zone="RACING", label="Kerb / rumble strip"),
    "APRON": dict(material="ASPHALT1", zone="APRON", label="Apron / run-off asphalt"),
    "APRON_PITS": dict(material="ASPHALT1", zone="APRON_NEAR_PITS", label="Pit entry / exit apron"),
    "PIT": dict(material="ASPHALT1", zone="PITROAD", label="Pit road"),
    "PITSTALL": dict(material="CONCRETE1", zone="PITSTALL", label="Pit stalls"),
    "CONCRETE": dict(material="CONCRETE1", zone="APRON", label="Concrete"),
    "GRASS": dict(material="GRASS2", zone="APRON", label="Grass"),
    "SAND": dict(material="SAND", zone="APRON", label="Sand"),
    "GRAVEL": dict(material="GRAVEL", zone="APRON", label="Gravel"),
    "DIRT": dict(material="DIRT", zone="APRON", label="Dirt"),
    "WALL": dict(material="WALL", zone="APRON", wall=True, label="Wall / barrier"),
}


def new_project(pid, name, source):
    return {
        "schema": SCHEMA, "id": pid, "name": name, "source": source,
        "created": time.strftime("%Y-%m-%d %H:%M"), "modified": time.strftime("%Y-%m-%d %H:%M"),
        "frame": "ac",
        "info": {"name": name, "short": name, "city": "", "state": "", "country": "USA", "kind": "road",
                 "num_turns": 0, "length_mi": 0.0, "latitude": 0.0, "longitude": 0.0, "timezone": -5.0,
                 "clockwise": False},
        "materials": {}, "meshes": {}, "objects": [],
        "surfaces": json.loads(json.dumps(DEFAULT_SURFACES)),
        "line": {"points": [], "speed": [], "left": [], "right": [], "step": 3.0},
        "pit": {"lane": [], "stalls": [], "speed_limit_mph": 45.0, "side": "right"},
        "sf": None, "grid": [], "gates": [], "cameras": [], "notes": [],
        "events": {},
        "settings": {"donor_choice": "", "version": "0.1.0", "ai_pace": 1.0, "line_lap_target": None, "speed_model": {}},
        "history": [],
    }


class Project:
    def __init__(self, folder):
        self.folder = folder
        self.path = os.path.join(folder, "project.json")
        with open(self.path, encoding="utf-8") as f:
            self.d = json.load(f)

    @property
    def id(self):
        return self.d["id"]

    def mesh_path(self, mesh_id):
        return os.path.join(self.folder, self.d["meshes"][mesh_id]["file"])

    def tex_path(self, rel):
        return os.path.join(self.folder, rel)

    def save(self):
        self.d["modified"] = time.strftime("%Y-%m-%d %H:%M")
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.d, f, indent=1)
        os.replace(tmp, self.path)

    def backup(self):
        """Keep the last 20 saves (project.json is small): the editor's safety net."""
        bdir = os.path.join(self.folder, "backups")
        os.makedirs(bdir, exist_ok=True)
        shutil.copy2(self.path, os.path.join(bdir, time.strftime("project_%Y%m%d_%H%M%S.json")))
        old = sorted(os.listdir(bdir))[:-20]
        for o in old:
            os.remove(os.path.join(bdir, o))

    # --- geometry access for exporters / tools ---
    def object_world(self, obj):
        """-> pos (N,3) world, idx, nrm world, uv for one object."""
        pos, idx, nrm, uv = read_mesh(self.mesh_path(obj["mesh"]))
        M = np.asarray(obj.get("matrix") or np.eye(4).reshape(-1).tolist(), np.float64).reshape(4, 4).T   # column-major
        p = pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
        n = None
        if nrm is not None:
            R = np.linalg.inv(M[:3, :3]).T
            n = nrm.astype(np.float64) @ R.T
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        idx2 = idx
        if np.linalg.det(M[:3, :3]) < 0:            # mirrored placement: keep faces in front
            idx2 = idx[:, [0, 2, 1]]
        return p, idx2, n, uv


class Store:
    """The projects folder."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def list(self):
        out = []
        for name in sorted(os.listdir(self.folder)):
            p = os.path.join(self.folder, name, "project.json")
            if os.path.exists(p):
                try:
                    with open(p, encoding="utf-8") as f:
                        d = json.load(f)
                    out.append({"id": d["id"], "name": d["name"], "source": d.get("source", {}),
                                "modified": d.get("modified"), "objects": len(d.get("objects", [])),
                                "kind": d.get("info", {}).get("kind"), "length_mi": d.get("info", {}).get("length_mi")})
                except Exception as e:      # a broken project shouldn't hide the others
                    out.append({"id": name, "name": name, "error": str(e)})
        return out

    def open(self, pid):
        return Project(os.path.join(self.folder, pid))

    def create(self, pid, name, source):
        pid = slug(pid)
        base, k = pid, 2
        while os.path.exists(os.path.join(self.folder, pid)):
            pid = f"{base}{k}"; k += 1
        folder = os.path.join(self.folder, pid)
        for sub in ("meshes", "textures", "build"):
            os.makedirs(os.path.join(folder, sub), exist_ok=True)
        d = new_project(pid, name, source)
        with open(os.path.join(folder, "project.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
        return Project(folder)
