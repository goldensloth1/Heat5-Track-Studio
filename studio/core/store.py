"""Content-addressed store: store/<kind>/<sha1>.<ext>. A file never changes once written (edits make new files), which is
what makes the source layer, versions and undo cheap. Only clean_up() deletes, and only files nothing references."""
import contextlib
import hashlib
import os
import struct
import threading

import numpy as np

from . import tsm
from .fsutil import atomic_write

KINDS = {"mesh": "tsm", "tex": None, "blob": "bin"}


class Store:
    def __init__(self, root):
        self.root = root
        self._boxes = {}                  # mesh ref -> its box (aabb): a store file never changes, so read once
        self._held = threading.local()    # .meshes = {ref: Mesh} while reading() is open in this thread

    def _dir(self, kind):
        if kind not in KINDS:
            raise ValueError(kind)
        return os.path.join(self.root, kind)

    def put(self, kind, data: bytes, ext=None):
        """-> ref "<sha1>.<ext>" (the ref is the file name; ext kept so textures stay png / dds / jpg)."""
        ext = (ext or KINDS[kind] or "bin").lower().lstrip(".")
        h = hashlib.sha1(data).hexdigest()
        ref = f"{h}.{ext}"
        p = os.path.join(self._dir(kind), ref)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            atomic_write(p, data)
        return ref

    def put_file(self, kind, path, ext=None):
        with open(path, "rb") as f:
            data = f.read()
        return self.put(kind, data, ext or os.path.splitext(path)[1])

    def path(self, kind, ref):
        if not ref or "/" in ref or "\\" in ref or ref.startswith("."):
            raise ValueError(f"bad store ref {ref!r}")
        return os.path.join(self._dir(kind), ref)

    def has(self, kind, ref):
        return os.path.exists(self.path(kind, ref))

    def get(self, kind, ref) -> bytes:
        with open(self.path(kind, ref), "rb") as f:
            return f.read()

    # meshes
    def put_mesh(self, mesh: tsm.Mesh):
        return self.put("mesh", tsm.to_bytes(mesh), "tsm")

    def mesh(self, ref) -> tsm.Mesh:
        held = getattr(self._held, "meshes", None)
        if held is None:
            return tsm.from_bytes(self.get("mesh", ref))
        m = held.get(ref)
        if m is None:
            m = held[ref] = tsm.from_bytes(self.get("mesh", ref))
        return m

    @contextlib.contextmanager
    def reading(self):
        """While this is open, mesh() in this thread decodes a file once and hands the same Mesh out again. For code that only
        reads (one run of the checks asked for every collision mesh four to six times: 16 of the 43 s Kentucky's checks took,
        2026-12-23). A Mesh from the store is never changed in place: its arrays are views of the file's bytes."""
        outer = getattr(self._held, "meshes", None)
        self._held.meshes = {} if outer is None else outer
        try:
            yield self
        finally:
            self._held.meshes = outer

    def aabb(self, ref):
        """(min xyz, max xyz) of a mesh as a (2, 3) float64 table (read only), from the 48-byte header of its file. Kept once
        read: every check opened each drawn object's file twice for it (18 of the 53 s Nashville's checks took)."""
        bb = self._boxes.get(ref)
        if bb is None:
            with open(self.path("mesh", ref), "rb") as f:
                hd = f.read(48)
            if hd[:4] == b"TSM2":
                bb = np.array(struct.unpack_from("<6f", hd, 20), np.float64).reshape(2, 3)
            else:
                m = self.mesh(ref)
                bb = np.array([m.pos.min(0), m.pos.max(0)], np.float64)
            bb.flags.writeable = False
            self._boxes[ref] = bb
        return bb

    def verify(self, kind, ref):
        h = hashlib.sha1(self.get(kind, ref)).hexdigest()
        return ref.split(".")[0] == h

    def all_refs(self, kind):
        d = self._dir(kind)
        return set(os.listdir(d)) if os.path.isdir(d) else set()

    def clean_up(self, keep: dict, dry_run=False):
        """keep = {kind: set(refs)}. Deletes every other file; -> list of (kind, ref) removed."""
        gone = []
        for kind in KINDS:
            for ref in self.all_refs(kind) - set(keep.get(kind, ())):
                if ref.endswith(".tmp"):
                    continue
                gone.append((kind, ref))
                if not dry_run:
                    os.remove(os.path.join(self._dir(kind), ref))
        return gone
