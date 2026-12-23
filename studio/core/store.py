"""Content-addressed store: store/<kind>/<sha1>.<ext>. A file never changes once written (edits make new files), which is
what makes the source layer, versions and undo cheap. Only clean_up() deletes, and only files nothing references."""
import hashlib
import os

from . import tsm
from .fsutil import atomic_write

KINDS = {"mesh": "tsm", "tex": None, "blob": "bin"}


class Store:
    def __init__(self, root):
        self.root = root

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
        return tsm.from_bytes(self.get("mesh", ref))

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
