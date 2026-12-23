"""NR2003 (Papyrus) track .dat archive reader.

Layout (found on Detroit, 2026-11-07): u32 checksum-ish, u32 0, u16 0, then entries
  u16 flags (0x0205 = imploded, 0x0005 = stored), u32 size, u32 stored size, u32 offset, u8 name length, name, NUL
until the first entry's offset. Compressed entries are PKWARE DCL implode (blast.py).
"""
import struct
from .blast import blast


class DatArchive:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            self.data = f.read()
        self.entries = {}
        d = self.data
        off = 10
        first = None
        while first is None or off < first:
            flags, usz, csz, ofs, nl = struct.unpack_from("<HIIIB", d, off)
            name = d[off + 15:off + 15 + nl].decode("latin-1")
            self.entries[name.lower()] = (name, flags, usz, csz, ofs)
            off += 16 + nl
            if first is None:
                first = ofs
        self._cache = {}

    def names(self):
        return [e[0] for e in self.entries.values()]

    def read(self, name):
        key = name.lower()
        if key in self._cache:
            return self._cache[key]
        nm, flags, usz, csz, ofs = self.entries[key]
        raw = self.data[ofs:ofs + csz]
        if flags & 0x200:
            out = blast(raw, usz)
        else:
            out = raw
        if len(out) != usz:
            raise ValueError(f"{nm}: got {len(out)} bytes, expected {usz}")
        self._cache[key] = out
        return out

    def extract_all(self, folder):
        import os
        os.makedirs(folder, exist_ok=True)
        for nm in self.names():
            with open(os.path.join(folder, nm), "wb") as f:
                f.write(self.read(nm))
